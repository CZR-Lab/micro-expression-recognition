"""Prepare compact spatial flow maps at uniform or peak-focused times."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from phase_flow import gray
from short_apex_experiment import read_rows
from summarize_clip import REGIONS


def sampling_targets(last, sample_times, peak=None, hybrid=False):
    if peak is None or not 0 < peak < last:
        return np.linspace(0, last, sample_times + 1)[1:]
    before = peak - min(last * 0.2, peak * 0.75)
    after = peak + min(last * 0.2, (last - peak) * 0.75)
    if hybrid:
        targets = list(np.linspace(0, last, 5)[1:])
        for limit in (before, after):
            local = np.linspace(peak, limit, 17)[1:]
            for fraction in (0.35, 0.85):
                preferred = peak + fraction * (limit - peak)
                occupied = {int(np.floor(t + 0.5)) for t in targets}
                available = [t for t in local if not np.isclose(t, targets).any()]
                targets.append(min(available, key=lambda t: (
                    int(np.floor(t + 0.5)) in occupied, abs(t - preferred)
                )))
        return np.sort(targets)
    return np.interp(np.arange(1, 9), [0, 2, 4, 6, 8], [0, before, peak, after, last])


def store_flow(target, first, last, cv2):
    flow = cv2.calcOpticalFlowFarneback(first, last, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    small = cv2.resize(flow, (12, 12), interpolation=cv2.INTER_AREA)
    target[:2] = np.arcsinh(small.transpose(2, 0, 1))
    target[2] = 1


def extract(archive_path, inventory, output, sample_times=4, peaks_path=None, hybrid=False,
            adjacent=False):
    import cv2

    cv2.setNumThreads(1)
    rows = read_rows(inventory)
    peaks = None
    if hybrid and peaks_path is None:
        raise ValueError("Hybrid sampling requires a peak table")
    if peaks_path is not None:
        if sample_times != 8:
            raise ValueError("Peak-focused sampling requires eight time points")
        peaks = {r["sample_id"]: int(r["apex"]) for r in read_rows(peaks_path)}
    # Each ROI has signed horizontal/vertical flow and an explicit validity mask.
    channels = len(REGIONS) * 3
    maps = np.zeros((len(rows), sample_times, channels * (2 if adjacent else 1), 12, 12), dtype=np.float32)
    with zipfile.ZipFile(archive_path) as archive:
        for i, row in enumerate(rows):
            folder = "classification/{split}/{label}/{sample_id}".format(**row)
            with archive.open(folder + "/frames.jsonl") as stream:
                records = [json.loads(line) for line in stream]
            peak = peaks[row["sample_id"]] if peaks is not None else None
            times = sampling_targets(len(records)-1, sample_times, peak, hybrid)
            for j, roi in enumerate(REGIONS):
                usable = [r["frame_idx"] for r in records if r["valid"] and r["roi_valid"].get(roi)
                          and r["track_status"] not in ("track_lost", "predicted")]
                if len(usable) < 2:
                    continue
                start = usable[0]
                first = gray(archive, folder, roi, start, cv2)
                previous_index, previous_image = start, first
                for t, target in enumerate(times):
                    index = min(usable[1:], key=lambda k: abs(k-target))
                    if abs(index-target) > max(1, len(records)*0.1):
                        previous_image = None
                        continue
                    last = gray(archive, folder, roi, index, cv2)
                    cumulative = maps[i, t, j*3:j*3+3]
                    store_flow(cumulative, first, last, cv2)
                    if adjacent and previous_image is not None and index > previous_index:
                        local = maps[i, t, channels+j*3:channels+j*3+3]
                        if previous_index == start:
                            local[:] = cumulative
                        else:
                            store_flow(local, previous_image, last, cv2)
                    previous_index, previous_image = index, last
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, maps=maps.astype(np.float16), peak_focused=peaks is not None,
                        hybrid_sampling=hybrid, adjacent_flow=adjacent,
                        **{key: np.array([r[key] for r in rows]) for key in ("sample_id", "label", "split")})
    print(f"Prepared {len(rows)} clips", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inventory", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sample-times", type=int, choices=(4, 8), default=4)
    parser.add_argument("--peaks", type=Path, help="Phase-flow descriptors containing estimated peaks")
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--adjacent-flow", action="store_true")
    args = parser.parse_args()
    extract(args.archive, args.inventory, args.output, args.sample_times, args.peaks, args.hybrid,
            args.adjacent_flow)
