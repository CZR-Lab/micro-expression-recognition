import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from summarize_clip import EXTENDED_COLUMNS, FEATURE_COLUMNS, NoValidFramePairs, summarize_clip


METADATA_COLUMNS = ("sample_id", "split", "label")


def build_clip_table(part4_root, output_dir, extended=False):
    columns = EXTENDED_COLUMNS if extended else FEATURE_COLUMNS
    index_path = part4_root / "part4_code_and_summary" / "results" / "sample_index.csv"
    feature_root = part4_root / "part4_short_features"
    rows = []
    skipped = []

    with index_path.open(encoding="utf-8-sig", newline="") as index_file:
        for sample in csv.DictReader(index_file):
            if sample["dataset_group"] != "classification":
                continue
            metadata = (sample["sample_id"], sample["split"], sample["label_from_folder"])
            path = feature_root / sample["source_relative_path"] / "features.npz"
            try:
                vector = summarize_clip(path, extended)
            except NoValidFramePairs as error:
                skipped.append((*metadata, str(error)))
                continue
            except (OSError, ValueError, KeyError) as error:
                raise ValueError(f"{path}: {error}") from error

            values = ["" if np.isnan(value) else float(value) for value in vector]
            rows.append((*metadata, *values))

    if not rows:
        raise ValueError(f"{index_path} 没有可用的分类样本")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "short_clip_features.csv").open("w", encoding="utf-8-sig", newline="") as feature_file:
        writer = csv.writer(feature_file)
        writer.writerow((*METADATA_COLUMNS, *columns))
        writer.writerows(rows)

    with (output_dir / "skipped_short_clips.csv").open("w", encoding="utf-8-sig", newline="") as skipped_file:
        writer = csv.writer(skipped_file)
        writer.writerow((*METADATA_COLUMNS, "reason"))
        writer.writerows(skipped)

    counts = Counter(row[1] for row in rows)
    print("各划分样本数", dict(counts))
    print(f"共 {len(rows)} 条可用样本，每条 {len(columns)} 项特征，跳过 {len(skipped)} 条")
    print("输出目录", output_dir.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="汇总第 4 部分的分类短片")
    parser.add_argument("part4_root", type=Path, help="part4 目录的路径")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--extended", action="store_true", help="汇总方向直方图与分段峰值等 216 项特征")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "results"
    if args.extended:
        folder = folder / "classification_extended"
    build_clip_table(args.part4_root, args.output_dir or folder, args.extended)
