"""Select a short-clip classifier by held-subject macro-F1 within the training split."""
import argparse
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_landmarks import GEO_COLUMNS, landmark_motion
from short_apex_experiment import FLOW_COLUMNS, read_rows, write_rows
from summarize_clip import EXTENDED_COLUMNS
from train_classifier import LABELS, RESULTS, load_split, save_matrix


def run(archive_path, output):
    old_dir = RESULTS / "classification_extended"
    base = read_rows(old_dir / "short_clip_features.csv")
    phases = read_rows(output / "phases.csv")
    old_flow = read_rows(RESULTS / "classification_apex/flow_features.csv")
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        for a, b, c in zip(base, phases, old_flow, strict=True):
            if any(len({a[k], b[k], c[k]}) != 1 for k in ("split", "label", "sample_id")):
                raise ValueError("Mismatched feature inventory")
            folder = "classification/{split}/{label}/{sample_id}".format(**a)
            with archive.open(folder + "/frames.jsonl") as stream:
                records = [json.loads(line) for line in stream]
            shape = landmark_motion(records, int(b["apex"]))
            old_shape = landmark_motion(records, int(c["apex"]))
            rows.append({**a, **b, **dict(zip(GEO_COLUMNS, shape)),
                         **{"old_" + k: c[k] for k in FLOW_COLUMNS},
                         **dict(zip(("old_" + k for k in GEO_COLUMNS), old_shape))})

    release = tuple("release_" + c for c in FLOW_COLUMNS)
    tree = joblib.load(old_dir / "classifier.joblib")["model"]
    lda = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.full(6, 1/6)))
    logistic = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    specs = {"pooled": (EXTENDED_COLUMNS, tree), "onset": (FLOW_COLUMNS, tree),
             "both": (FLOW_COLUMNS + release, tree), "shape": (GEO_COLUMNS, lda),
             "both_linear": (FLOW_COLUMNS + release, logistic),
             "old_flow": (tuple("old_" + c for c in FLOW_COLUMNS), tree),
             "old_shape": (tuple("old_" + c for c in GEO_COLUMNS), lda)}
    # References that use the pretrained ApexNet are scored separately: it saw
    # all training subjects during upstream apex training, including held folds.
    references = [("old_flow",), ("pooled", "old_flow", "old_shape")]
    choices = [("pooled",), ("onset",), ("both",), ("both_linear",), ("shape",),
               ("pooled", "onset", "shape"), ("pooled", "both", "shape"),
               ("pooled", "both_linear", "shape")]
    train_x = {}
    for name, (cols, _) in specs.items():
        train_x[name], y, ids = load_split(rows, "train", cols)
    groups = np.array([sid.split("_")[0] for sid in ids])
    subjects = {s: {r["sample_id"].split("_")[0] for r in rows if r["split"] == s}
                for s in ("train", "val", "test")}
    if any(subjects[a] & subjects[b] for a,b in (("train","val"),("train","test"),("val","test"))):
        raise ValueError("Subject overlap across official splits")
    fold_scores = {group: [] for group in choices + references}
    classes = np.array(LABELS)
    fold_manifest = []
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (fit, hold) in enumerate(splitter.split(train_x["pooled"], y, groups), 1):
        if set(groups[fit]) & set(groups[hold]) or set(y[fit]) != set(LABELS):
            raise ValueError("Invalid training fold")
        fold_manifest.append(dict(fold=fold, held_subjects=sorted(set(groups[hold])), count=len(hold)))
        prob = {}
        for name, (_, template) in specs.items():
            model = clone(template).fit(train_x[name][fit], y[fit])
            prob[name] = model.predict_proba(train_x[name][hold])
        for group in fold_scores:
            pred = classes[np.mean([prob[g] for g in group], axis=0).argmax(axis=1)]
            fold_scores[group].append(f1_score(y[hold], pred, labels=LABELS, average="macro", zero_division=0))
        print(f"Finished fold {fold}", flush=True)
    winner = max(choices, key=lambda g: np.mean(fold_scores[g]))
    models = {g: (specs[g][0], clone(specs[g][1]).fit(train_x[g], y)) for g in winner}
    joblib.dump(models, output / "members.joblib", compress=3)
    metrics = dict(selected=winner, folds=fold_manifest, selection="mean subject-grouped fold macro-F1",
                   fold_macro_f1={"+".join(k): v for k, v in fold_scores.items()},
                   upstream_in_sample_references=["+".join(g) for g in references])
    for split in ("val", "test"):
        probabilities = []
        for cols, model in models.values():
            x, truth, sample_ids = load_split(rows, split, cols)
            probabilities.append(model.predict_proba(x))
        probs = np.mean(probabilities, axis=0)
        pred = classes[probs.argmax(axis=1)]
        metrics[split] = dict(n=len(truth), correct=int(sum(truth == pred)), accuracy=accuracy_score(truth, pred),
                              macro_f1=f1_score(truth, pred, average="macro"),
                              per_class=classification_report(truth, pred, labels=LABELS, output_dict=True, zero_division=0))
        write_rows(output / f"{split}_predictions.csv", [
            dict(sample_id=i, label=t, predicted=p, **dict(zip(["p_"+c for c in classes], ps)))
            for i, t, p, ps in zip(sample_ids, truth, pred, probs)])
        if split == "test":
            save_matrix(confusion_matrix(truth, pred, labels=LABELS), output / "confusion_matrix.png")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(winner, metrics["test"]["correct"], metrics["test"]["macro_f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=RESULTS / "classification_grouped")
    args = parser.parse_args()
    run(args.archive, args.output)
