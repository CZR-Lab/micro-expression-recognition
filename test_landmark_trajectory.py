"""Test a fixed 25% eye/mouth trajectory branch for the existing balanced fusion."""
import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from diagnose_boundaries import geometry
from evaluate_long_fusion import RESULTS, LABELS
from short_apex_experiment import read_rows, write_rows
from train_motion_cnn import measures


def probabilities(row):
    return np.array([float(row["p_"+label]) for label in LABELS])


def vector(row, columns):
    return [float(row[k]) if row[k] not in (None, "") else np.nan for k in columns]


def run(archive):
    rows = read_rows(RESULTS/"classification_extended/short_clip_features.csv")
    with ZipFile(archive) as z:
        for row in rows:
            with z.open("classification/{split}/{label}/{sample_id}/frames.jsonl".format(**row)) as stream:
                row.update(geometry([json.loads(line) for line in stream]))
    columns = [k for k in rows[0] if k.startswith(("left_lid_","right_lid_","mouth_open_","left_corner_","right_corner_"))]
    train = [r for r in rows if r["split"] == "train"]
    classifier = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000))
    classifier.fit([vector(r,columns) for r in train],[r["label"] for r in train])
    assert list(classifier.classes_) == LABELS
    source = RESULTS/"classification_balanced_fusion"
    out = RESULTS/"boundary_diagnostic"
    summaries = {}
    for split in ("val","test"):
        baseline = read_rows(source/f"{split}_predictions.csv")
        lookup = {r["sample_id"]:r for r in rows if r["split"] == split}
        shape = classifier.predict_proba([vector(lookup[r["sample_id"]],columns) for r in baseline])
        blended = 0.75*np.array([probabilities(r) for r in baseline])+0.25*shape
        true = np.array([LABELS.index(r["label"]) for r in baseline])
        summaries[split] = measures(true,blended.argmax(1))
        write_rows(out/f"trajectory_{split}_predictions.csv",[
            dict(sample_id=r["sample_id"],label=r["label"],predicted=LABELS[p.argmax()],
                 **dict(zip(["p_"+c for c in LABELS],p))) for r,p in zip(baseline,blended,strict=True)])
    long = read_rows(out/"landmark_review.csv")
    candidates = read_rows(source/"long_evaluation/long_context_v2_predictions.csv")
    predicted_scores = {(r["sequence_id"],r["onset_jpg"],r["offset_jpg"]):probabilities(r) for r in candidates}
    pairs = {(r["sequence_id"],r["manual_start_jpg"]):r for r in read_rows(out/"paired_predictions.csv")}
    test_rows = [r for r in long if r["cut"] == "predicted"]
    shape = classifier.predict_proba([vector(r,columns) for r in test_rows])
    for r,p in zip(test_rows,shape,strict=True):
        pair = pairs[r["sequence_id"],r["event_start_jpg"]]
        old = predicted_scores[r["sequence_id"],pair["predicted_start_jpg"],pair["predicted_end_jpg"]]
        mixed = .75*old+.25*p
        r["trajectory_prediction"] = LABELS[mixed.argmax()]
    write_rows(out/"trajectory_long_matched.csv",test_rows)
    summaries["long"] = dict(n=len(test_rows),correct=sum(r["trajectory_prediction"]==r["emotion"] for r in test_rows))
    (out/"trajectory_metrics.json").write_text(json.dumps(summaries,indent=2),encoding="utf8")
    joblib.dump({"model":classifier,"columns":columns,"weight":0.25},out/"trajectory_model.joblib")
    print({s:{k:d[k] for k in ("correct","n")} for s,d in summaries.items()})
    print({s:summaries[s]["macro_f1"] for s in ("val","test")})
    print(Counter((r["emotion"],r["trajectory_prediction"]) for r in test_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    run(parser.parse_args().archive)
