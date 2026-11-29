"""Retrieve observable movements from aligned 68-point face tracks."""
import numpy as np


ACTIONS = {
    "brow_up": "眉部上抬",
    "brow_in": "眉头靠拢",
    "corner_up": "嘴角相对上提",
    "corner_down": "嘴角相对下移",
    "lid_close": "眼睑开度减小",
}


def geometry(row):
    if not row["valid"] or row["track_status"] in ("predicted", "track_lost"):
        return None
    p = np.asarray(row["aligned_landmarks_xy"], dtype=float)
    if p.shape != (68, 2) or not np.isfinite(p).all():
        return None
    scale = np.linalg.norm(p[45] - p[36])
    if scale < 1:
        return None
    x, y = p.T / scale
    brow_height = y[[36,39,42,45]].mean() - y[17:27].mean()
    corner_height = y[[51,57]].mean() - y[[48,54]].mean()
    eye_gap = y[[40,41,46,47]].mean() - y[[37,38,43,44]].mean()
    measurements = np.array([brow_height, x[21]-x[22], corner_height, -corner_height, -eye_gap])
    valid = row["roi_valid"]
    eyes = valid.get("left_brow_eye") and valid.get("right_brow_eye")
    measurements[np.logical_not([eyes, eyes, valid.get("mouth"), valid.get("mouth"), eyes])] = np.nan
    return measurements


def retrieve(frames, onset, offset):
    ids = range(max(0, onset-6), offset+1)
    values = []
    for idx in ids:
        value = geometry(frames[idx])
        values.append(np.full(5, np.nan) if value is None else value)
    t = np.asarray(list(ids))
    series = np.asarray(values)
    hits, unavailable = {}, []
    for column, action in enumerate(ACTIONS):
        signal = series[:, column]
        baseline = signal[(t < onset) & np.isfinite(signal)]
        inside = signal[t >= onset]
        pair_ok = np.isfinite(inside[:-1]) & np.isfinite(inside[1:])
        if len(baseline) < 3 or not pair_ok.any():
            unavailable.append(action)
            continue
        center = np.median(baseline)
        mad = np.median(np.abs(baseline - center))
        threshold = max(0.012, 3 * 1.4826 * mad)
        change = inside - center
        paired = np.minimum(change[:-1], change[1:])
        idx = int(np.argmax(np.where(pair_ok, paired, -np.inf)))
        if paired[idx] >= threshold:
            peak = onset + idx + int(change[idx+1] > change[idx])
            hits[action] = dict(frame=peak, jpg=int(frames[peak]["jpg_name"].split(".")[0]),
                                amplitude=round(float(change[peak-onset])*100, 2),
                                threshold=round(float(threshold)*100, 2))
    return dict(hits=hits, unavailable=unavailable)
