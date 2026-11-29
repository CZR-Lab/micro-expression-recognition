"""Evaluate frozen short-clip fusion on the archived long-video intervals."""
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import torch

from compare_localizers import evaluate, read_zip_csv
from short_apex_experiment import read_rows, write_rows
from summarize_clip import REGIONS, read_motion, summarize_motion
from train_motion_cnn import MotionCNN, RegionQueryCNN, GEO_COLUMNS, landmark_motion, LABELS, RESULTS

ROOT = RESULTS.parent
SOURCES = {
    "original": RESULTS / "classification_extended/part5_v1/candidate_predictions.csv",
    "long_context_v2": RESULTS / "long_context_v2/candidate_predictions.csv",
}


def key(row):
    return (row["sequence_id"], int(row["video_onset_index0"]), int(row["video_offset_index0"]))


def build_inputs(data, intervals, tmp):
    inventory, windows, pooled = [], [], []
    with zipfile.ZipFile(tmp / "windows.zip", "w") as target:
        for source in sorted((data / "part3").glob("*long-*.zip")):
            with zipfile.ZipFile(source) as archive:
                for name in archive.namelist():
                    if not name.startswith("spotting/") or not name.endswith("/frames.jsonl"):
                        continue
                    seq = name.split("/")[1]
                    selected = sorted(k for k in intervals if k[0] == seq)
                    if not selected:
                        continue
                    records = [json.loads(line) for line in archive.read(name).splitlines()]
                    path, = (data / "part4").glob(f"*/spotting/{seq}/features.npz")
                    with np.load(path) as npz:
                        values, valid = read_motion(npz, True)
                        names = npz["jpg_name"]
                    for k in selected:
                        _, start, end = k
                        sid = f"{seq}_{start}_{end}"
                        folder = f"classification/long/candidate/{sid}"
                        frames = []
                        for local, idx in enumerate(range(start, end + 1)):
                            row = records[idx]
                            assert row["frame_idx"] == idx and row["jpg_name"] == names[idx]
                            frames.append(dict(row, frame_idx=local))
                            for roi in REGIONS:
                                if row["valid"] and row["roi_valid"].get(roi) and row["track_status"] not in ("predicted","track_lost"):
                                    target.writestr(f"{folder}/{roi}/{local:06}.png", archive.read(f"spotting/{seq}/{roi}/{idx:06}.png"))
                        target.writestr(folder+"/frames.jsonl", "\n".join(map(json.dumps,frames)))
                        mask = valid[start:end+1].copy()
                        mask[0] = False
                        pooled.append(summarize_motion(values[start:end+1], mask, True))
                        inventory.append(dict(sample_id=sid, split="long", label="candidate"))
                        windows.append((k, frames))
    assert {k for k,_ in windows} == intervals and len(windows) == len(intervals)
    write_rows(tmp/"inventory.csv",inventory)
    return windows, pooled


def run(data, truth_zip, cv_python, checkpoint_path=None):
    torch.set_num_threads(2)
    sources = {name: read_rows(path) for name,path in SOURCES.items()}
    with zipfile.ZipFile(truth_zip) as z:
        truth = read_zip_csv(z,"long_events_micro.csv")
    settings = torch.load(checkpoint_path,map_location="cpu") if checkpoint_path else {}
    windows, pooled, phases, maps = extract_inputs(data, {key(r) for rows in sources.values() for r in rows},
                                                   cv_python, settings.get("sample_times",4),
                                                   settings.get("peak_focused",False),
                                                   settings.get("hybrid_sampling",False),
                                                   settings.get("adjacent_flow",False))
    probabilities = predict_fusion(windows, pooled, phases, maps, checkpoint_path)
    fusion = dict(zip((k for k,_ in windows), probabilities))
    out = Path(checkpoint_path).parent/"long_evaluation" if checkpoint_path else RESULTS/"long_fusion_evaluation"
    summaries = []
    for source,rows in sources.items():
        for model in ("extended","fusion"):
            predictions = [dict(r) for r in rows]
            if model == "fusion":
                for row in predictions:
                    p = fusion[key(row)]
                    row.update(predicted=LABELS[p.argmax()],confidence=p.max(),**dict(zip(["p_"+c for c in LABELS],p)))
                write_rows(out/f"{source}_predictions.csv",predictions)
            metrics,audit = evaluate(source+"_"+model,predictions,truth)
            summaries.append(metrics)
            write_rows(out/(metrics["method"]+"_matches.csv"),audit)
            print(metrics,flush=True)
    write_rows(out/"comparison.csv",summaries)


def extract_inputs(data, intervals, cv_python, sample_times=4, peak_focused=False, hybrid=False,
                   adjacent=False):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        windows, pooled = build_inputs(data, intervals, tmp)
        map_options = ["--sample-times", str(sample_times)]
        if peak_focused:
            map_options.extend(["--peaks", str(tmp/"phases.csv")])
        if hybrid:
            map_options.append("--hybrid")
        if adjacent:
            map_options.append("--adjacent-flow")
        for script, dest, options in [
            ("phase_flow.py", "phases.csv", []),
            ("motion_maps.py", "maps.npz", map_options),
        ]:
            subprocess.run([cv_python, ROOT/script,tmp/"windows.zip",tmp/"inventory.csv",tmp/dest,*options],check=True)
        phases = read_rows(tmp/"phases.csv")
        with np.load(tmp/"maps.npz") as arrays:
            maps = torch.from_numpy(arrays["maps"].astype(np.float32))
            assert list(arrays["sample_id"]) == [p["sample_id"] for p in phases]
    return windows, pooled, phases, maps


def predict_fusion(windows, pooled, phases, maps, checkpoint_path=None):
    models = joblib.load(RESULTS/"classification_grouped/members.joblib")
    probs = []
    for name,(cols, model) in models.items():
        assert list(model.classes_) == LABELS
        vectors = pooled
        if name != "pooled":
            vectors = []
            for (k, frames), phase in zip(windows, phases, strict=True):
                assert phase["sample_id"] == "_".join(map(str,k))
                fields = phase if name != "shape" else dict(zip(GEO_COLUMNS,landmark_motion(frames,int(phase["apex"]))))
                vectors.append([float(fields[c] or "nan") for c in cols])
        probs.append(model.predict_proba(vectors))
    checkpoint = torch.load(checkpoint_path or RESULTS/"classification_motion_maps/cnn.pt",map_location="cpu")
    assert checkpoint["labels"] == LABELS
    cnn = (RegionQueryCNN(checkpoint.get("adjacent_flow",False))
           if checkpoint.get("architecture") == "region_queries" else MotionCNN()).eval()
    cnn.load_state_dict(checkpoint["state_dict"])
    with torch.inference_mode():
        cnn_probs = torch.cat([cnn(batch).softmax(1) for batch in maps.split(64)]).numpy()
    w = checkpoint["cnn_weight"]
    probabilities = w*cnn_probs+(1-w)*np.mean(probs,axis=0)
    if "power" in checkpoint:
        from train_balanced_fusion import adjust
        probabilities = adjust(probabilities, checkpoint["counts"], checkpoint["power"])
    return probabilities


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],*sys.argv[4:])
