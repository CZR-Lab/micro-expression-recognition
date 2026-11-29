"""Compare fixed probability averages and landmark motion on subject-separated short clips."""
import argparse
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from short_apex_experiment import FLOW_COLUMNS, read_rows, write_rows
from summarize_clip import EXTENDED_COLUMNS
from train_classifier import LABELS, RESULTS, load_split, save_matrix


# Pairs span eyebrow height, eyelid opening, lip width / opening and corner lift.
PAIRS = ((19, 37), (20, 38), (23, 43), (24, 44), (21, 22), (37, 41),
         (38, 40), (43, 47), (44, 46), (48, 54), (51, 57), (62, 66),
         (50, 58), (52, 56), (33, 48), (33, 54))
POINTS = [17, 19, 21, 22, 24, 26, 37, 41, 44, 46, 48, 51, 54, 57]
MEASURES = [f"d{a}_{b}" for a, b in PAIRS] + [f"p{i}_{axis}" for i in POINTS for axis in "xy"]
GEO_COLUMNS = tuple(f"{stat}_{name}" for stat in ("near_apex", "low", "high", "late") for name in MEASURES)


def landmark_motion(frames, apex):
    times, values = [], []
    for frame in frames:
        if not frame["valid"] or frame["track_status"] in ("track_lost", "predicted"):
            continue
        points = np.asarray(frame["aligned_landmarks_xy"], dtype=float)
        if points.shape != (68, 2) or not np.isfinite(points).all():
            continue
        scale = np.linalg.norm(points[45] - points[36])
        if scale < 1:
            continue
        relative = (points - points[27:31].mean(axis=0)) / scale
        lengths = [np.linalg.norm(relative[a] - relative[b]) for a, b in PAIRS]
        values.append(np.r_[lengths, relative[POINTS].ravel()])
        times.append(frame["frame_idx"])
    if len(times) < 2:
        return np.full(len(GEO_COLUMNS), np.nan)
    delta = np.asarray(values) - np.median(values[:min(3, len(values))], axis=0)
    closest = np.argsort(np.abs(np.asarray(times) - apex), kind="stable")[:3]
    return np.concatenate([np.median(delta[closest], axis=0), *np.quantile(delta, [0.1, 0.9], axis=0),
                           np.median(delta[-3:], axis=0)])


def run(archive_path, output):
    pooled_dir, flow_dir = RESULTS / "classification_extended", RESULTS / "classification_apex"
    pooled_rows = read_rows(pooled_dir / "short_clip_features.csv")
    key = lambda r: (r["split"], r["label"], r["sample_id"])
    flow_rows = {key(r): r for r in read_rows(flow_dir / "flow_features.csv")}
    if {key(r) for r in pooled_rows} != set(flow_rows):
        raise ValueError("Clip inventory differs between feature tables")
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        for row in pooled_rows:
            flow = flow_rows[key(row)]
            path = "classification/{split}/{label}/{sample_id}/frames.jsonl".format(**row)
            with archive.open(path) as stream:
                vector = landmark_motion((json.loads(line) for line in stream), int(flow["apex"]))
            rows.append({**row, **flow, **dict(zip(GEO_COLUMNS, vector))})

    subjects = [{r["sample_id"].split("_")[0] for r in rows if r["split"] == split}
                for split in ("train", "val", "test")]
    if any(subjects[i] & subjects[j] for i, j in ((0, 1), (1, 2), (0, 2))):
        raise ValueError("Overlapping subjects")
    columns = dict(pooled=EXTENDED_COLUMNS, flow=FLOW_COLUMNS, shape_tree=GEO_COLUMNS, shape_lda=GEO_COLUMNS)
    models = {name: joblib.load(folder / "classifier.joblib")["model"]
              for name, folder in (("pooled", pooled_dir), ("flow", flow_dir))}
    x, y, _ = load_split(rows, "train", GEO_COLUMNS)
    models["shape_tree"] = clone(models["pooled"]).fit(x, y)
    models["shape_lda"] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.full(6, 1/6))).fit(x, y)
    if any(list(m.classes_) != LABELS for m in models.values()):
        raise ValueError("Class order mismatch")
    choices = [("pooled",), ("flow",), ("pooled", "flow"), ("shape_tree",), ("shape_lda",),
               ("pooled", "shape_tree"), ("pooled", "shape_lda"),
               ("pooled", "flow", "shape_tree"), ("pooled", "flow", "shape_lda")]

    def probabilities(split, members):
        values = {}
        for member in members:
            x, labels, ids = load_split(rows, split, columns[member])
            values[member] = models[member].predict_proba(x)
        return values, labels, ids

    val, truth, _ = probabilities("val", models)
    classes = np.array(LABELS)
    scores = {}
    for group in choices:
        averaged = np.mean([val[m] for m in group], axis=0)
        scores[group] = f1_score(truth, classes[averaged.argmax(axis=1)], average="macro")
    selected = max(scores, key=scores.get)
    test, truth, ids = probabilities("test", selected)
    probs = np.mean(list(test.values()), axis=0)
    predictions = classes[probs.argmax(axis=1)]
    output.mkdir(exist_ok=True, parents=True)
    matrix = confusion_matrix(truth, predictions, labels=LABELS)
    save_matrix(matrix, output / "confusion_matrix.png")
    metrics = dict(selected=selected, validation={"+".join(k): v for k, v in scores.items()},
                   subjects_per_split=list(map(len, subjects)), accuracy=accuracy_score(truth, predictions),
                   macro_f1=f1_score(truth, predictions, average="macro"), correct=int(matrix.trace()),
                   per_class=classification_report(truth, predictions, labels=LABELS, output_dict=True, zero_division=0))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump({m: (columns[m], models[m]) for m in selected}, output / "members.joblib", compress=3)
    write_rows(output / "test_predictions.csv", [
        dict(sample_id=sid, label=l, predicted=p, **dict(zip(["p_"+c for c in classes], scores_row)))
        for sid, l, p, scores_row in zip(ids, truth, predictions, probs)])
    print({k: v for k, v in metrics.items() if k != "per_class"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short_archive", type=Path)
    parser.add_argument("--output", type=Path, default=RESULTS / "classification_landmarks")
    args = parser.parse_args()
    run(args.short_archive, args.output)
