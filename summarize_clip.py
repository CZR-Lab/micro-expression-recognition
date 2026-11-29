import argparse

import numpy as np


SEGMENTS = ("early", "middle", "late")
REGIONS = ("left_brow_eye", "right_brow_eye", "nose", "mouth")
MOTION_COLUMNS = ("mag_mean", "flow_x_mean", "flow_y_mean", "frame_diff_mean")
FEATURE_COLUMNS = tuple(
    f"{segment}_{region}_{column}"
    for segment in SEGMENTS
    for region in REGIONS
    for column in MOTION_COLUMNS
)
EXTENDED_MOTION = MOTION_COLUMNS + ("mag_p95", "active_fraction", "laplacian_diff_mean") + tuple(
    f"direction_bin_{i}" for i in range(8)
)
PEAK_COLUMNS = ("mag_mean", "mag_p95", "frame_diff_mean")
EXTENDED_COLUMNS = tuple(
    f"{segment}_{region}_{column}"
    for segment in SEGMENTS for region in REGIONS
    for column in EXTENDED_MOTION + tuple(f"{c}_q90" for c in PEAK_COLUMNS)
)


class NoValidFramePairs(ValueError):
    pass


def summarize_clip(path, extended=False):
    with np.load(path, allow_pickle=False) as data:
        values, valid = read_motion(data, extended)
    return summarize_motion(values, valid, extended)


def read_motion(data, extended=False):
    names = data["feature_names"].tolist()
    columns = [names.index(name) for name in (EXTENDED_MOTION if extended else MOTION_COLUMNS)]
    if not data["feature_available"][columns].all():
        raise ValueError("缺少汇总所需的运动特征")
    region_names = data["roi_names"].tolist()
    regions = [region_names.index(name) for name in REGIONS]
    return data["features"][:, regions, :][:, :, columns], data["valid_pair"][:, regions]


def summarize_motion(values, valid, extended=False):
    if not valid.any():
        raise NoValidFramePairs("这段短片没有有效帧对")

    result = []
    for rows in np.array_split(np.arange(len(values)), len(SEGMENTS)):
        for region in range(values.shape[1]):
            valid_rows = rows[valid[rows, region]]
            block = values[valid_rows, region, :]
            means = block.mean(axis=0) if len(block) else [np.nan] * values.shape[-1]
            result.extend(means)
            if extended:
                peak_indices = [EXTENDED_MOTION.index(c) for c in PEAK_COLUMNS]
                peaks = np.quantile(block[:, peak_indices], 0.9, axis=0) if len(block) else [np.nan] * len(peak_indices)
                result.extend(peaks)

    return np.array(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="把逐帧运动特征汇总成一段短片的特征向量")
    parser.add_argument("path", help="features.npz 的路径")
    args = parser.parse_args()
    try:
        vector = summarize_clip(args.path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print("特征形状", vector.shape)
    print("前 4 项", vector[:4])
