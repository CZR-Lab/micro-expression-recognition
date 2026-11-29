"""Compare pooled motion and spatial onset-to-apex flow on the fixed short-clip split."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

from summarize_clip import EXTENDED_COLUMNS, REGIONS


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def apex_input(features, valid):
    """Reproduce the delivered ApexNet's per-clip normalization and column order."""
    cols = [i for i in range(18) if i != 9]
    normalized = np.zeros((len(features), 4, len(cols)), dtype=np.float32)
    for roi in range(4):
        for j, col in enumerate(cols):
            x = features[:, roi, col].astype(np.float64)
            mask = valid[:, roi] & np.isfinite(x)
            if mask.sum() >= 10:
                med = np.median(x[mask])
                scale = 1.4826 * np.median(np.abs(x[mask] - med)) + 1e-9
                normalized[mask, roi, j] = np.clip((x[mask] - med) / scale, -6, 6)
    return np.concatenate([normalized.reshape(len(features), -1), valid], axis=1)


def predict_apex(part4, checkpoint, rows, output):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(1)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    result = []
    with torch.inference_mode():
        for row in rows:
            split, label, sid = (row[k] for k in ("split", "label", "sample_id"))
            path = part4 / "part4_short_features" / "classification" / split / label / sid / "features.npz"
            with np.load(path, allow_pickle=False) as data:
                signal = apex_input(data["features"], data["valid_pair"])
            x = torch.from_numpy(signal.T[None])
            x = F.conv1d(x, state["input.weight"], state["input.bias"])
            for layer in range(6):
                dilation = 2 ** layer
                conv, bn = f"trunk.{4 * layer}", f"trunk.{4 * layer + 1}"
                x = F.conv1d(x, state[conv + ".weight"], state[conv + ".bias"],
                             padding=dilation, dilation=dilation)
                x = F.relu(F.batch_norm(x, state[bn + ".running_mean"], state[bn + ".running_var"],
                                        state[bn + ".weight"], state[bn + ".bias"], training=False))
            logits = F.conv1d(x, state["head.weight"], state["head.bias"])
            result.append(dict(sample_id=sid, split=split, label=label, length=len(signal),
                               apex=int(logits.argmax().item())))
    write_rows(output, result)
    print(f"Predicted apex for {len(result)} clips")


BLOCK_STATS = tuple(f"direction_{i}" for i in range(8)) + ("mean_x", "mean_y", "mean_motion", "mean_strain")
FLOW_COLUMNS = tuple(f"{roi}_block{block}_{stat}" for roi in REGIONS for block in range(4) for stat in BLOCK_STATS)


def block_flow(first, last, cv2):
    flow = cv2.calcOpticalFlowFarneback(first, last, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    u, v = flow[:, :, 0], flow[:, :, 1]
    mag = np.hypot(u, v)
    uv_bin = np.floor((np.arctan2(v, u) % (2 * np.pi)) * (8 / (2 * np.pi))).astype(int) % 8
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    strain = np.sqrt(du_dx ** 2 + dv_dy ** 2 + 0.5 * (du_dy + dv_dx) ** 2)
    features = []
    for ys in np.array_split(np.arange(u.shape[0]), 2):
        for xs in np.array_split(np.arange(u.shape[1]), 2):
            block = np.ix_(ys, xs)
            histogram = np.bincount(uv_bin[block].ravel(), weights=mag[block].ravel(), minlength=8)
            features.extend(histogram / mag[block].size)
            features.extend((u[block].mean(), v[block].mean(), mag[block].mean(), strain[block].mean()))
    return features


def extract_flow(archive_path, apex_rows, output):
    import cv2

    result = []
    with zipfile.ZipFile(archive_path) as archive:
        for row in apex_rows:
            folder = "classification/{split}/{label}/{sample_id}".format(**row)
            requested = int(row["apex"])
            length = int(row["length"])
            with archive.open(folder + "/frames.jsonl") as stream:
                records = [json.loads(line) for line in stream]
            if [rec["frame_idx"] for rec in records] != list(range(length)):
                raise ValueError(f"Frame index mismatch in {folder}")

            vector = []
            for roi in REGIONS:
                # Use close valid frames when tracking failed or apex is frame zero.
                usable = [rec["frame_idx"] for rec in records if rec["roi_valid"].get(roi)]
                if len(usable) < 2:
                    vector.extend([""] * (4 * len(BLOCK_STATS)))
                    continue
                start = usable[0]
                end = min(usable[1:], key=lambda i: abs(i - requested))
                images = [
                    cv2.imdecode(np.frombuffer(archive.read(f"{folder}/{roi}/{i:06}.png"), np.uint8),
                                 cv2.IMREAD_GRAYSCALE)
                    for i in (start, end)
                ]
                vector.extend(float(x) for x in block_flow(*images, cv2))
            result.append({**row, **dict(zip(FLOW_COLUMNS, vector))})
    write_rows(output, result)
    print(f"Extracted {len(FLOW_COLUMNS)} motion features for {len(result)} clips")


def compare(baseline_path, flow_path, output):
    import joblib
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from train_classifier import LABELS, load_split, save_matrix

    baseline = read_rows(baseline_path)
    flow = {(r["sample_id"], r["split"], r["label"]): r for r in read_rows(flow_path)}
    rows = [{**r, **flow[(r["sample_id"], r["split"], r["label"])]} for r in baseline]
    if len(flow) != len(baseline):
        raise ValueError("Sample counts differ across representations")
    frozen = joblib.load(baseline_path.with_name("classifier.joblib"))["model"]
    variants = {"pooled": EXTENDED_COLUMNS, "block_flow": FLOW_COLUMNS,
                "combined": EXTENDED_COLUMNS + FLOW_COLUMNS}
    candidates = {}
    for name, columns in variants.items():
        x_train, y_train, _ = load_split(rows, "train", columns)
        x_val, y_val, _ = load_split(rows, "val", columns)
        model = clone(frozen).fit(x_train, y_train)
        score = f1_score(y_val, model.predict(x_val), labels=LABELS, average="macro", zero_division=0)
        candidates[name] = (model, float(score))
    selected = max(("block_flow", "combined"), key=lambda name: candidates[name][1])
    results = {name: {"validation_macro_f1": score} for name, (_, score) in candidates.items()}
    for name in ("pooled", selected):
        model, _ = candidates[name]
        x, truth, ids = load_split(rows, "test", variants[name])
        probs = model.predict_proba(x)
        predicted = model.classes_[probs.argmax(axis=1)]
        matrix = confusion_matrix(truth, predicted, labels=LABELS)
        results[name].update(accuracy=accuracy_score(truth, predicted),
                             macro_f1=f1_score(truth, predicted, average="macro"),
                             correct=int(np.trace(matrix)), samples=len(ids),
                             per_class=classification_report(truth, predicted, labels=LABELS,
                                                             output_dict=True, zero_division=0))
        if name == selected:
            joblib.dump(dict(model=model, feature_columns=variants[name]), output / "classifier.joblib", compress=3)
            save_matrix(matrix, output / "confusion_matrix.png")
            write_rows(output / "test_predictions.csv", [
                dict(sample_id=sid, label=label, predicted=prediction,
                     **{f"p_{c}": p for c, p in zip(model.classes_, score)})
                for sid, label, prediction, score in zip(ids, truth, predicted, probs)
            ])
    summary = dict(selected_new=selected, variants=results)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, result in results.items():
        print(name, {key: value for key, value in result.items() if key != "per_class"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, paths in [
        ("apex", ("part4", "checkpoint", "table", "output")),
        ("flow", ("archive", "apex_predictions", "output")),
        ("compare", ("table", "flow_features", "output")),
    ]:
        command = modes.add_parser(name)
        for path in paths:
            command.add_argument(path, type=Path)
    args = parser.parse_args()
    if args.mode == "apex":
        predict_apex(args.part4, args.checkpoint, read_rows(args.table), args.output)
    elif args.mode == "flow":
        extract_flow(args.archive, read_rows(args.apex_predictions), args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        compare(args.table, args.flow_features, args.output)
