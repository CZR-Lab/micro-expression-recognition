"""Classify Part 5 candidates with the frozen short-clip model."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path

import joblib
import numpy as np

from summarize_clip import EXTENDED_COLUMNS, FEATURE_COLUMNS, NoValidFramePairs, read_motion, summarize_motion


BOUNDARIES = ("onset", "offset")
V2_FIELDS = [
    "sequence_id", "localizer", "onset_jpg", "offset_jpg",
    "video_onset_index0", "video_offset_index0",
]


def read_candidates(source):
    if source.suffix.lower() == ".json":
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        rows = [
            dict(sequence_id=sequence, localizer=data["model"],
                 video_onset_index0=start, video_offset_index0=end)
            for sequence, intervals in data["predictions"].items()
            for start, end in intervals
        ]
        return V2_FIELDS, rows
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def classify(source, part4, model_path, destination):
    bundle = joblib.load(model_path)
    schema = tuple(bundle["feature_columns"])
    if schema not in (FEATURE_COLUMNS, EXTENDED_COLUMNS):
        raise ValueError("分类模型与当前特征列不一致")
    extended = schema == EXTENDED_COLUMNS
    model = bundle["model"]
    fields, rows = read_candidates(source)
    rows.sort(key=lambda row: row["sequence_id"])

    prob_fields = ["p_" + name for name in model.classes_]
    for sequence, group in groupby(rows, key=lambda row: row["sequence_id"]):
        paths = list(part4.glob(f"*/spotting/{sequence}/features.npz"))
        if len(paths) != 1:
            raise ValueError(f"{sequence} 对应 {len(paths)} 份长视频特征")
        with np.load(paths[0], allow_pickle=False) as data:
            values, valid = read_motion(data, extended)
            names = data["jpg_name"]
            indices = data["frame_index"]
        for row in group:
            keys = ("onset", "apex", "offset") if row.get("video_apex_index0") else BOUNDARIES
            frames = [int(row[f"video_{key}_index0"]) for key in keys]
            start, end = frames[0], frames[-1]
            if not (0 <= start <= end < len(names)) or frames != sorted(frames):
                raise ValueError(f"{sequence} 帧区间越界 {frames}")
            for i, key in zip(frames, keys):
                jpg = int(Path(str(names[i])).stem)
                expected = row.get(key + "_jpg")
                if indices[i] != i or (expected not in (None, "") and jpg != int(expected)):
                    raise ValueError(f"{sequence} 第 {i} 帧的编号不一致")
                row[key + "_jpg"] = jpg
            window = slice(start, end + 1)
            mask = valid[window].copy()
            mask[0] = False  # The first motion pair starts outside this candidate.
            row["candidate_source"] = str(source.resolve())
            try:
                vector = summarize_motion(values[window], mask, extended)
            except NoValidFramePairs as error:
                row["status"] = str(error)
                continue
            probs = model.predict_proba(vector.reshape(1, -1))[0]
            row.update(zip(prob_fields, probs))
            row.update(status="ok", predicted=model.classes_[probs.argmax()], confidence=probs.max())

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + ["candidate_source", "status", "predicted", "confidence", *prob_fields])
        writer.writeheader()
        writer.writerows(rows)
    print("Classified:", sum(row["status"] == "ok" for row in rows), "/", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("part4", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "results/classification/classifier.joblib")
    args = parser.parse_args()
    classify(args.source, args.part4, args.model, args.destination)
