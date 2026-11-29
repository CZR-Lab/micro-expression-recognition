"""Member 4: frame/ROI sequences -> motion features; no event decisions."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

FEATURE_NAMES = [
    "mag_mean", "mag_std", "mag_p95", "mag_max", "flow_x_mean", "flow_y_mean",
    "active_fraction", "frame_diff_mean", "laplacian_diff_mean", "speed_mean",
] + [f"direction_bin_{i}" for i in range(8)]
FLOW_PARAMS = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3,
                   poly_n=5, poly_sigma=1.2, flags=0)


@dataclass
class Frame:
    index: int
    time_sec: float
    gray: np.ndarray


def read_image(path: Path) -> np.ndarray:
    # imdecode + fromfile supports Chinese Windows paths.
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise ValueError(f"Cannot decode image: {path}")
    return frame


def positive_fps(fps: float | None) -> float:
    if fps is None or not math.isfinite(fps) or fps <= 0:
        raise ValueError("A finite positive fps is required.")
    return fps


def iter_frames(source: Path, fps: float | None = None,
                first_frame_index: int = 0, image_index_base: int | None = None) -> Iterator[Frame]:
    if not source.exists():
        raise ValueError(f"Input does not exist: {source}")
    if source.is_dir():
        rate = positive_fps(fps)
        if image_index_base not in (0, 1):
            raise ValueError("Image directory requires --image-index-base 0 or 1.")
        paths = [p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
        if not paths or any(not p.stem.isascii() or not p.stem.isdigit() for p in paths):
            raise ValueError("Use numeric image names (e.g. 000001.png), or a manifest CSV.")
        for path in sorted(paths, key=lambda p: int(p.stem)):
            index = int(path.stem) - image_index_base
            yield Frame(index, index / rate, read_image(path))
    elif source.suffix.lower() == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"image_path", "frame_index", "time_sec"}.issubset(reader.fieldnames or []):
                raise ValueError("Manifest needs image_path,frame_index,time_sec columns.")
            for row in reader:
                path = Path(row["image_path"])
                if not path.is_absolute():
                    path = source.parent / path
                yield Frame(int(row["frame_index"]), float(row["time_sec"]), read_image(path))
    else:
        if first_frame_index < 0:
            raise ValueError("--first-frame-index must be >= 0.")
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open video: {source}")
            rate = positive_fps(fps if fps is not None else capture.get(cv2.CAP_PROP_FPS))
            declared_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            count = 0
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                index = first_frame_index + count
                yield Frame(index, index / rate, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                count += 1
            if math.isfinite(declared_count) and declared_count > 0 and count < round(declared_count):
                raise ValueError(f"Video ended early: decoded {count}, metadata says {declared_count}. Check corruption/decoder or export a manifest.")
        finally:
            capture.release()


def load_rois(config: Path | None, shape: tuple[int, int]) -> dict[str, tuple[int, int, int, int]]:
    height, width = shape
    raw = json.loads(config.read_text(encoding="utf-8-sig")) if config else {"whole_frame": [0, 0, width, height]}
    if not isinstance(raw, dict) or not raw:
        raise ValueError("ROI JSON must be a nonempty object: name -> [x,y,width,height].")
    rois = {}
    for name, rect in raw.items():
        if not name or not isinstance(rect, list) or len(rect) != 4 or any(type(v) is not int for v in rect):
            raise ValueError(f"Invalid ROI: {name!r}")
        x, y, w, h = rect
        if min(x, y) < 0 or min(w, h) < 32 or x + w > width or y + h > height:
            raise ValueError(f"ROI {name!r} is out of bounds or smaller than 32x32.")
        rois[name] = (x, y, w, h)
    return rois


def pair_features(previous: np.ndarray, current: np.ndarray,
                  dt: float, active_threshold: float = 0.05) -> np.ndarray:
    if previous.shape != current.shape or previous.dtype != np.uint8 or current.dtype != np.uint8:
        raise ValueError("Pair must contain equally sized uint8 grayscale images.")
    if previous.ndim != 2 or min(previous.shape) < 32:
        raise ValueError("Pair must contain grayscale images of at least 32x32.")
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(active_threshold) or active_threshold < 0:
        raise ValueError("dt must be positive; active_threshold must be finite and nonnegative.")
    # Identical frames have no measurable motion; avoid solver round-off residuals.
    if np.array_equal(previous, current):
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, **FLOW_PARAMS)
    mag, angle = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1], angleInDegrees=False)
    angle = np.remainder(angle, 2 * np.pi)
    hist = np.histogram(angle, bins=8, range=(0, 2 * np.pi), weights=mag)[0].astype(np.float64)
    total = float(hist.sum())
    hist = hist / total if total > 1e-8 else np.zeros(8, dtype=np.float64)
    a, b = previous.astype(np.float32) / 255, current.astype(np.float32) / 255
    texture_delta = np.mean(np.abs(cv2.Laplacian(b, cv2.CV_32F) - cv2.Laplacian(a, cv2.CV_32F)))
    values = [mag.mean(), mag.std(), np.percentile(mag, 95), mag.max(),
              flow[:, :, 0].mean(), flow[:, :, 1].mean(), (mag > active_threshold).mean(),
              np.abs(b - a).mean(), texture_delta, mag.mean() / dt]
    return np.asarray([*values, *hist], dtype=np.float32)


def extract(frames: Iterator[Frame], roi_config: Path | None = None,
            active_threshold: float = 0.05) -> dict:
    if not math.isfinite(active_threshold) or active_threshold < 0:
        raise ValueError("active_threshold must be finite and nonnegative.")
    indices, times, sequence, valid, deltas = [], [], [], [], []
    previous = None
    rois = None
    for frame in frames:
        if type(frame.index) is not int or frame.index < 0 or not math.isfinite(frame.time_sec) or frame.time_sec < 0:
            raise ValueError("Frame indices must be nonnegative integers; timestamps must be finite and >= 0.")
        if frame.gray.dtype != np.uint8 or frame.gray.ndim != 2:
            raise ValueError("Frames must be uint8 grayscale images.")
        if previous is None:
            rois = load_rois(roi_config, frame.gray.shape)
            values = np.full((len(rois), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
            dt = float("nan")
        else:
            if frame.index != previous.index + 1:
                raise ValueError(f"Nonconsecutive frame indices: {previous.index} -> {frame.index}. Do not hide gaps or duplicates.")
            if frame.gray.shape != previous.gray.shape:
                raise ValueError("Frame size changed. Align/crop upstream; implicit resize is disabled.")
            dt = frame.time_sec - previous.time_sec
            if dt <= 0:
                raise ValueError("Timestamps must increase strictly.")
            values = np.stack([pair_features(previous.gray[y:y+h, x:x+w], frame.gray[y:y+h, x:x+w],
                                             dt, active_threshold) for x, y, w, h in rois.values()])
        indices.append(frame.index)
        times.append(frame.time_sec)
        sequence.append(values)
        valid.append(previous is not None)
        deltas.append(dt)
        previous = frame
    if len(indices) < 2:
        raise ValueError("At least two consecutive frames are required.")
    return dict(frame_index=np.asarray(indices, dtype=np.int64), time_sec=np.asarray(times),
                dt_sec=np.asarray(deltas), valid_pair=np.asarray(valid, dtype=bool),
                features=np.stack(sequence), roi_names=np.asarray(list(rois)),
                feature_names=np.asarray(FEATURE_NAMES), rois=rois)


def save_results(result: dict, output: Path, provenance: dict) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty; choose a new path: {output}")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "features.npz", **{k: v for k, v in result.items() if k != "rois"})
    with (output / "features.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "time_sec", "prev_frame_index", "dt_sec", "valid_pair", "roi_name", *FEATURE_NAMES])
        for i, index in enumerate(result["frame_index"]):
            for r, name in enumerate(result["roi_names"]):
                values = result["features"][i, r]
                writer.writerow([index, result["time_sec"][i], result["frame_index"][i-1] if i else "",
                                 result["dt_sec"][i] if i else "", int(result["valid_pair"][i]), name,
                                 *[float(v) if np.isfinite(v) else "" for v in values]])
    dt = result["dt_sec"][1:]
    metadata = dict(schema_version="1.0", frame_count=len(result["frame_index"]),
                    roi_names=result["roi_names"].tolist(), rois=result["rois"],
                    feature_names=FEATURE_NAMES, feature_shape=list(result["features"].shape),
                    first_frame_index=int(result["frame_index"][0]), last_frame_index=int(result["frame_index"][-1]),
                    dt_min_sec=float(dt.min()), dt_max_sec=float(dt.max()),
                    farneback_parameters=FLOW_PARAMS, numpy_version=np.__version__, opencv_version=cv2.__version__,
                    notes=["Baseline features, not micro-expression predictions or accuracy metrics.",
                           "First row is invalid (NaN in NPZ, blank feature cells in CSV).",
                           "Flow describes previous frame -> current frame, in pixels per pair.",
                           "Use original frame_index; do not replace it with the row number."], **provenance)
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(result, output / "motion_curves.png", bool(provenance.get("synthetic_demo")))


def plot_results(result: dict, path: Path, synthetic: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    for ax, key, label in zip(axes, ["mag_mean", "speed_mean", "frame_diff_mean"],
                              ["Mean displacement (px/pair)", "Mean speed (px/s)", "Mean intensity change (0-1)"]):
        j = FEATURE_NAMES.index(key)
        for r, name in enumerate(result["roi_names"]):
            ax.plot(result["frame_index"], result["features"][:, r, j], label=name)
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[0].set_title("SYNTHETIC DEMO - pipeline check only" if synthetic else "ROI motion features - baseline")
    axes[-1].set_xlabel("Original frame index (0-based)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Video, image directory, or manifest CSV")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--rois", type=Path, help="JSON: ROI name -> [x,y,width,height]")
    parser.add_argument("--fps", type=float, help="Required for image directories; overrides video fps")
    parser.add_argument("--first-frame-index", type=int, default=0, help="Original 0-based index of first frame in video")
    parser.add_argument("--image-index-base", type=int, choices=(0, 1), help="Numeric image filenames are 0-based or 1-based")
    parser.add_argument("--active-threshold", type=float, default=0.05, help="Displacement threshold in px/pair; not an expression threshold")
    args = parser.parse_args()
    try:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise ValueError("Output must be a new or empty directory.")
        result = extract(iter_frames(args.input, args.fps, args.first_frame_index, args.image_index_base),
                         args.rois, args.active_threshold)
        save_results(result, args.output, dict(source=str(args.input.resolve()),
                     roi_config=str(args.rois.resolve()) if args.rois else None,
                     fps_override=args.fps, first_frame_index_option=args.first_frame_index,
                     image_index_base=args.image_index_base, active_threshold_px_per_pair=args.active_threshold,
                     synthetic_demo=False))
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Saved {result['features'].shape} features to {args.output.resolve()}")


if __name__ == "__main__":
    main()
