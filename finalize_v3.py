"""Connect the phase-five handoff to both frozen classifiers and score the same intervals."""
import argparse
from pathlib import Path
import zipfile

import torch

from classify_candidates import classify
from compare_localizers import evaluate, read_zip_csv
from evaluate_long_fusion import extract_inputs, key, predict_fusion
from short_apex_experiment import read_rows, write_rows
from train_motion_cnn import LABELS, RESULTS


def run(data, handoff, annotations, cv_python):
    out = RESULTS / "final_v3"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(handoff) as archive:
        (out / "intervals.csv").write_bytes(archive.read("handoff/candidates.csv"))
    classify(out / "intervals.csv", data / "part4", RESULTS / "classification_extended/classifier.joblib",
             out / "trees.csv")
    trees = read_rows(out / "trees.csv")
    assert len({r["candidate_id"] for r in trees}) == len(trees) == len({key(r) for r in trees})
    assert all(r["status"] == "ok" for r in trees)
    torch.set_num_threads(2)
    inputs = extract_inputs(data, {key(r) for r in trees}, str(cv_python), sample_times=8)
    pred = predict_fusion(*inputs, RESULTS / "classification_region_queries_8/cnn.pt")
    by_interval = dict(zip((k for k, _ in inputs[0]), pred, strict=True))
    neural = []
    for r in trees:
        p = by_interval[key(r)]
        neural.append(dict(r, predicted=LABELS[p.argmax()], confidence=p.max(),
                           **dict(zip(["p_" + c for c in LABELS], p))))
    with zipfile.ZipFile(annotations) as archive:
        truth = read_zip_csv(archive, "long_events_micro.csv")
    summaries = []
    for model, rows in [("trees", trees), ("fusion8", neural)]:
        for r in rows:
            r.update(predicted_label=r["predicted"], classification_confidence=r["confidence"])
        write_rows(out / f"{model}.csv", rows)
        metrics, matches = evaluate(model, rows, truth)
        for match, r in zip(matches, rows, strict=True):
            match.update(candidate_id=r["candidate_id"], source=r["source"])
        write_rows(out / f"{model}_matches.csv", matches)
        summaries.append(metrics)
        print(metrics, flush=True)
    write_rows(out / "comparison.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "handoff", "annotations", "cv_python"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
