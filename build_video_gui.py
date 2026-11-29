"""Build a portable offline GUI from the final predictions and tracked ROI frames."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from PIL import Image

from build_candidate_viewer import LABELS
from facial_actions import ACTIONS, retrieve
from short_apex_experiment import read_rows

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/final_v3"


def render_candidate(archive, seq, event, frames, boxes, folder, total, padding=6):
    lo = max(0, event["onset"] - padding)
    hi = min(total - 1, event["offset"] + padding)
    sheet = Image.new("RGB", (256 * (hi - lo + 1), 256), "#1b252c")
    points, names = [], []
    for slot, index in enumerate(range(lo, hi + 1)):
        row = frames[index]
        assert row["frame_idx"] == index
        names.append(int(Path(row["jpg_name"]).stem))
        pts = row.get("aligned_landmarks_xy") if row["valid"] else []
        points.append([[round(x), round(y)] for x, y in (pts or [])])
        for region, (x, y, right, bottom) in boxes.items():
            name = f"spotting/{seq}/{region}/{index:06}.png"
            if row["roi_valid"].get(region) and name in archive.NameToInfo:
                with archive.open(name) as stream, Image.open(stream) as image:
                    sheet.paste(image.resize((right - x, bottom - y)), (slot * 256 + x, y))
    sheet.save(folder / (event["id"] + ".jpg"), quality=93)
    event.update(first=lo, names=names, points=points)


def build(data, cv_python):
    folder = OUT / "media"
    folder.mkdir(exist_ok=True)
    events = {}
    for model in ("fusion8", "trees"):
        matches = {r["candidate_id"]: r for r in read_rows(OUT / f"{model}_matches.csv")}
        for r in read_rows(OUT / f"{model}.csv"):
            cid = r["candidate_id"]
            m = matches[cid]
            e = events.setdefault(cid, dict(id=cid, seq=r["sequence_id"], source=r["source"],
                onset=int(r["video_onset_index0"]), apex=int(r["video_apex_index0"]),
                offset=int(r["video_offset_index0"]), truth=m["emotion"], iou=m["matched_iou"],
                human=[m["matched_onset_jpg"], m["matched_offset_jpg"]], models={}))
            e["models"][model] = [float(r["p_" + c]) for c in LABELS]
    grouped = defaultdict(list)
    for e in events.values():
        grouped[e["seq"]].append(e)
    sequences = {}
    for path in sorted(data.glob("*long-*.zip")):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.startswith("spotting/") or not name.endswith("/summary.json"):
                    continue
                seq = name.split("/")[1]
                info = json.loads(archive.read(name))
                total = info["frames"]
                boxes = info["roi_xyxy"]
                sequences[seq] = dict(total=total, fps=info["fps"], boxes=boxes)
                wanted = {i for e in grouped[seq] for i in range(max(0,e["onset"]-6), min(total,e["offset"]+7))}
                if not wanted:
                    with archive.open(f"spotting/{seq}/frames.jsonl") as stream:
                        for line in stream:
                            row = json.loads(line)
                            if row["valid"] and all(row["roi_valid"].values()):
                                index = row["frame_idx"]
                                preview = dict(id="preview_" + seq, onset=index, offset=index)
                                render_candidate(archive, seq, preview, {index: row}, boxes, folder, index+1,
                                                 padding=0)
                                sequences[seq]["preview"] = preview["names"][0]
                                break
                if wanted:
                    with archive.open(f"spotting/{seq}/frames.jsonl") as stream:
                        frames = {i: json.loads(line) for i, line in enumerate(stream) if i in wanted}
                    for e in grouped[seq]:
                        render_candidate(archive, seq, e, frames, boxes, folder, total)
                        e["actions"] = retrieve(frames, e["onset"], e["offset"])
    assert all("points" in e for e in events.values())
    with zipfile.ZipFile(data / "part4-roi-samples.zip") as archive, tempfile.TemporaryDirectory() as tmp:
        seq = "spNO.160_a"
        video = Path(tmp) / "overlay.mp4"
        video.write_bytes(archive.read(seq + "/overlay.mp4"))
        # JPEG atlases also work offline in browsers without an MPEG-4 Part 2 decoder.
        subprocess.run([str(cv_python), str(ROOT / "build_video_gui.py"), "--atlas", str(video),
                        str(folder), str(sequences[seq]["total"])], check=True)
    matrix = {}
    for model, sub in [("fusion8","classification_region_queries_8"), ("trees","classification_extended")]:
        rows = read_rows(OUT.parent / sub / "test_predictions.csv")
        matrix[model] = [[sum(r["label"] == a and r["predicted"] == b for r in rows)
                          for b in LABELS] for a in LABELS]
    payload = dict(labels=LABELS, actionNames=ACTIONS, sequences=sequences, events=list(events.values()),
                   metrics=read_rows(OUT / "comparison.csv"), matrix=matrix, fullSeq=seq)
    (OUT / "analysis.js").write_text("const data = " + json.dumps(payload, ensure_ascii=False,
        separators=(",", ":")) + ";", encoding="utf-8")
    shutil.copyfile(ROOT / "video_analysis.html", OUT / "index.html")
    shutil.copyfile(ROOT / "import.html", OUT / "import.html")


def atlas(video, folder, expected):
    import cv2
    cap = cv2.VideoCapture(str(video))
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if count % 24 == 0:
            w = 400
            h = round(frame.shape[0] * w / frame.shape[1])
            sheet = Image.new("RGB", (w*6,h*4))
        rgb = cv2.cvtColor(cv2.resize(frame,(w,h)), cv2.COLOR_BGR2RGB)
        sheet.paste(Image.fromarray(rgb), ((count%6)*w, ((count%24)//6)*h))
        count += 1
        if count % 24 == 0 or count == expected:
            sheet.save(folder / f"full_{(count-1)//24}.jpg", quality=82)
    cap.release()
    assert count == expected


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "--atlas":
        atlas(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("data", type=Path)
        parser.add_argument("cv_python", type=Path)
        build(**vars(parser.parse_args()))
