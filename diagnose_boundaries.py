"""Compare two cuts of each matched micro-expression using fixed classifiers."""
import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import torch

from compare_localizers import read_zip_csv
from evaluate_long_fusion import RESULTS, LABELS, extract_inputs, key, predict_fusion
from short_apex_experiment import read_rows, write_rows
from summarize_clip import REGIONS


def geometry(frames):
    timeline = np.full((len(frames), 5), np.nan)
    for i, frame in enumerate(frames):
        if not frame["valid"] or frame["track_status"] in ("track_lost", "predicted"):
            continue
        p = np.asarray(frame["aligned_landmarks_xy"], dtype=float)
        if p.shape != (68, 2) or not np.isfinite(p).all():
            continue
        scale = np.linalg.norm(p[45]-p[36])
        if scale < 1:
            continue
        timeline[i, :3] = [np.linalg.norm(p[a]-p[b])/scale for a,b in ((37,41),(43,47),(62,66))]
        timeline[i, 3:] = (p[51,1]-p[[48,54],1])/scale
    stats = {"landmark_valid_fraction": float(np.isfinite(timeline[:,0]).mean())}
    for name, values in zip(("left_lid","right_lid","mouth_open","left_corner","right_corner"), timeline.T):
        usable = values[np.isfinite(values)]
        changes = np.diff(values, n=2)
        changes = changes[np.isfinite(changes)]
        stats[name+"_range_pct"] = float(100*np.ptp(usable)) if len(usable)>1 else None
        stats[name+"_roughness_pct"] = float(100*np.median(np.abs(changes))) if len(changes) else None
        reference = np.median(usable[:min(3,len(usable))]) if len(usable) else np.nan
        for stage, segment in enumerate(np.array_split(values, 3)):
            measured = segment[np.isfinite(segment)]
            stats[f"{name}_stage{stage}_pct"] = (
                float(100*(np.median(measured)-reference)) if len(measured) else None
            )
    return stats


def run(data, bundle, cv_python):
    torch.set_num_threads(2)
    root = RESULTS/"long_fusion_evaluation"
    candidate_rows = read_rows(root/"long_context_v2_predictions.csv")
    candidates = {(r["sequence_id"],r["onset_jpg"],r["offset_jpg"]):r for r in candidate_rows}
    with ZipFile(bundle) as archive:
        truth = {(r["sequence_id"],r["onset_frame"],r["offset_frame"]):r
                 for r in read_zip_csv(archive,"long_events_micro.csv")}
    pairs = []
    for m in read_rows(root/"long_context_v2_fusion_matches.csv"):
        if not m["emotion"]:
            continue
        p = candidates[m["sequence_id"],m["onset_jpg"],m["offset_jpg"]]
        t = truth[m["sequence_id"],m["matched_onset_jpg"],m["matched_offset_jpg"]]
        assert t["emotion"] == m["emotion"]
        pairs.append((p,t,m))
    manual_key = lambda t: (t["sequence_id"],int(t["onset_index0"]),int(t["offset_index0"]))
    intervals = {k for p,t,_ in pairs for k in (key(p),manual_key(t))}
    windows, pooled, phases, maps = extract_inputs(data, intervals, cv_python)
    ck = RESULTS/"classification_balanced_fusion/cnn.pt"
    tree = joblib.load(RESULTS/"classification_extended/classifier.joblib")["model"]
    scores = {"tree": tree.predict_proba(pooled),
              "cnn_fusion": predict_fusion(windows, pooled, phases, maps),
              "balanced_fusion": predict_fusion(windows, pooled, phases, maps, ck)}
    lookup = {k:i for i,(k,_) in enumerate(windows)}
    out = RESULTS/"boundary_diagnostic"
    audit, quality = [], []
    for p,t,m in pairs:
        actual = t["emotion"]
        pred, manual = key(p),manual_key(t)
        row = dict(sequence_id=pred[0], emotion=actual, predicted_start_jpg=p["onset_jpg"],
                   predicted_end_jpg=p["offset_jpg"],manual_start_jpg=t["onset_frame"],
                   manual_end_jpg=t["offset_frame"],iou=m["matched_iou"],
                   start_delta=pred[1]-manual[1],end_delta=pred[2]-manual[2])
        for cut,k in (("predicted",pred),("manual",manual)):
            i = lookup[k]
            for model, probs in scores.items():
                row[f"{model}_{cut}"] = LABELS[probs[i].argmax()]
                row[f"{model}_{cut}_true_score"] = float(probs[i,LABELS.index(actual)])
            _,frames = windows[i]
            flow = maps[i].numpy()
            quality.append(dict(sequence_id=pred[0],event_start_jpg=t["onset_frame"],
                           emotion=actual,cut=cut,frames=len(frames),prediction=row[f"cnn_fusion_{cut}"],
                           balanced_prediction=row[f"balanced_fusion_{cut}"],**geometry(frames),
                           **{roi+"_usable_maps":int(flow[:,j*3+2,0,0].sum()) for j,roi in enumerate(REGIONS)}))
        assert row["cnn_fusion_predicted"] == p["predicted"]
        audit.append(row)
    write_rows(out/"paired_predictions.csv",audit)
    write_rows(out/"landmark_review.csv",quality)
    for model in scores:
        print(model,Counter((r[f"{model}_predicted"]==r["emotion"],r[f"{model}_manual"]==r["emotion"]) for r in audit))
    print("classes",Counter(r["emotion"] for r in audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("cv_python")
    args = parser.parse_args()
    run(args.data,args.bundle,args.cv_python)
