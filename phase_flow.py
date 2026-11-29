"""Extract two phases of block flow with a label-free apex for subject-wise evaluation."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from short_apex_experiment import BLOCK_STATS, FLOW_COLUMNS, block_flow, read_rows, write_rows
from summarize_clip import REGIONS


def gray(archive, folder, roi, index, cv2):
    raw = archive.read(f"{folder}/{roi}/{index:06}.png")
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)


def extract(archive_path, inventory, output):
    import cv2

    cv2.setNumThreads(1)
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        for sample in read_rows(inventory):
            meta = {name: sample[name] for name in ("sample_id", "split", "label")}
            folder = "classification/{split}/{label}/{sample_id}".format(**meta)
            with archive.open(folder + "/frames.jsonl") as stream:
                records = [json.loads(line) for line in stream]
            score = np.full((len(records), len(REGIONS)), np.nan)
            endpoints = {}
            for j, roi in enumerate(REGIONS):
                usable = [r["frame_idx"] for r in records if r["valid"] and
                          r["track_status"] not in ("predicted", "track_lost") and r["roi_valid"].get(roi)]
                if len(usable) < 3:
                    continue
                endpoints[roi] = usable
                # At most nine interior positions per region. Rank by onset-relative
                # appearance change after subtracting the median illumination change.
                reference = gray(archive, folder, roi, usable[0], cv2).astype(np.float32)
                positions = np.unique(np.linspace(1, len(usable)-2, min(9, len(usable)-2)).round().astype(int))
                times = [usable[k] for k in positions]
                signal = []
                for t in times:
                    delta = gray(archive, folder, roi, t, cv2) - reference
                    signal.append(np.quantile(np.abs(delta - np.median(delta)), 0.85))
                score[usable[1:-1], j] = np.interp(usable[1:-1], times, signal)
            supported = np.isfinite(score).any(axis=1)
            apex = int(np.flatnonzero(supported)[np.argmax(np.nanmean(score[supported], axis=1))]) if supported.any() else -1
            first, second = [], []
            for roi in REGIONS:
                if roi not in endpoints:
                    for vector in (first, second):
                        vector.extend([""] * (4 * len(BLOCK_STATS)))
                    continue
                usable = endpoints[roi]
                peak = min(usable[1:-1], key=lambda i: abs(i-apex))
                images = [gray(archive, folder, roi, i, cv2) for i in (usable[0], peak, usable[-1])]
                first.extend(block_flow(images[0], images[1], cv2))
                second.extend(block_flow(images[1], images[2], cv2))
            rows.append({**meta, "apex": apex, **dict(zip(FLOW_COLUMNS, first)),
                         **dict(zip(("release_" + c for c in FLOW_COLUMNS), second))})
    write_rows(output, rows)
    print(f"Extracted phase descriptors for {len(rows)} clips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inventory", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    extract(args.archive, args.inventory, args.output)
