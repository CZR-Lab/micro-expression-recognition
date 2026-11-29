"""Compare delivered candidates on the annotated Part 4 sequences."""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from classify_candidates import classify


RESULTS = Path(__file__).resolve().parent / "results"


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_zip_csv(archive, name):
    with archive.open("deliverables/" + name) as raw:
        return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def evaluate(name, candidates, truth):
    # Greedy one-to-one matching by descending inclusive temporal IoU.
    edges = []
    for i, row in enumerate(candidates):
        start, end = int(row["video_onset_index0"]), int(row["video_offset_index0"])
        for j, event in enumerate(truth):
            if row["sequence_id"] != event["sequence_id"]:
                continue
            left, right = int(event["onset_index0"]), int(event["offset_index0"])
            overlap = max(0, min(end, right) - max(start, left) + 1)
            iou = overlap / (end - start + right - left + 2 - overlap)
            if iou >= 0.5:
                edges.append((-iou, i, j))
    matches, used = {}, set()
    for neg_iou, i, j in sorted(edges):
        if i not in matches and j not in used:
            matches[i] = (truth[j], -neg_iou)
            used.add(j)
    audit = []
    for i, row in enumerate(candidates):
        event, iou = matches.get(i, ({}, 0))
        audit.append(dict(method=name, sequence_id=row["sequence_id"], onset_jpg=row["onset_jpg"],
                          offset_jpg=row["offset_jpg"], predicted=row["predicted"],
                          matched_onset_jpg=event.get("onset_frame", ""), matched_offset_jpg=event.get("offset_frame", ""),
                          emotion=event.get("emotion", ""), matched_iou=iou if event else "",
                          correct=bool(event and row["predicted"] == event["emotion"])))
    hits, n, gt = len(matches), len(candidates), len(truth)
    correct = sum(row["correct"] for row in audit)
    return dict(method=name, candidates=n, annotated=gt, matched=hits, false_positives=n-hits,
                missed=gt-hits, localization_f1=2*hits/(n+gt), joint_hits=correct,
                joint_precision=correct/n, joint_recall=correct/gt, joint_f1=2*correct/(n+gt)), audit


def compare(bundle, part4):
    folder = RESULTS / "part5_v2_au"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        truth = read_zip_csv(archive, "long_events_micro.csv")
        candidates = read_zip_csv(archive, "au_aligned_candidates.csv")
        sequences = json.loads(archive.read("deliverables/au_aligned_candidates.json"))["sequences"]
    paths = {p.parent.name: p for p in part4.glob("*/spotting/*/features.npz")}
    if not {r["sequence_id"] for r in truth} <= paths.keys() <= sequences.keys():
        raise ValueError("视频清单与标注或 AU 交付不一致")
    if any(not r["emotion"] for r in truth):
        raise ValueError("存在缺少表情类别的人工标注")
    for seq, path in paths.items():
        with np.load(path, allow_pickle=False) as data:
            names = data["jpg_name"]
        if sequences[seq]["T"] != len(names):
            raise ValueError(f"{seq} 时间轴长度不一致")
        for r in truth:
            if r["sequence_id"] == seq:
                for k in ("onset", "apex", "offset"):
                    if int(Path(str(names[int(r[k + "_index0"])])).stem) != int(r[k + "_frame"]):
                        raise ValueError(f"{seq} 人工标注帧号不一致")
    normalized = [dict(sequence_id=r["sequence_id"], localizer="AU full model", au_source=r["source"],
                       au_peak_probability=r["max_prob"], video_onset_index0=r["onset_index0"],
                       video_offset_index0=r["offset_index0"])
                  for r in candidates if r["sequence_id"] in paths]
    # Legacy AU frame fields contain array indices. Recover JPG names from Part 4.
    for row in normalized:
        row.update(onset_jpg=None, offset_jpg=None)
    source = folder / "input_intervals.csv"
    save_rows(source, normalized)
    au_predictions = folder / "candidate_predictions.csv"
    classify(source, part4, RESULTS / "classification/classifier.joblib", au_predictions)
    summaries, details = [], []
    for name, file in [("V1", RESULTS / "part5_v1/candidate_predictions.csv"),
                       ("DiffCNN", RESULTS / "part5_v2/candidate_predictions.csv"),
                       ("AU demo", au_predictions)]:
        with file.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if any(r["sequence_id"] not in paths for r in rows):
            raise ValueError(f"{name} 含评估范围外视频")
        summary, audit = evaluate(name, rows, truth)
        summaries.append(summary)
        details.extend(audit)
    save_rows(RESULTS / "localizer_comparison.csv", summaries)
    save_rows(RESULTS / "candidate_matches.csv", details)
    for summary in summaries:
        print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("part4", type=Path)
    args = parser.parse_args()
    compare(args.bundle, args.part4)
