"""Build an offline viewer of candidate keyframes and classifier outputs."""
import argparse
import base64
from collections import defaultdict
import csv
from html import escape
import io
import json
from pathlib import Path
import zipfile

from PIL import Image

from summarize_clip import REGIONS


LABELS = {"anger": "愤怒", "disgust": "厌恶", "fear": "恐惧", "happy": "高兴",
          "sad": "悲伤", "surprise": "惊讶"}
STAGES = (("onset", "起始"), ("apex", "顶点"), ("offset", "结束"))


def keyframe(archive, sequence, frame):
    # A two-by-two contact sheet preserves the aspect ratio of each ROI.
    canvas = Image.new("RGB", (192, 150), "#20282e")
    for slot, region in enumerate(REGIONS):
        path = f"spotting/{sequence}/{region}/{frame:06}.png"
        if path not in archive.NameToInfo:
            continue
        with archive.open(path) as file, Image.open(file) as img:
            img.thumbnail((94, 73))
            x = 96 * (slot % 2) + (96 - img.width) // 2
            y = 75 * (slot // 2) + (75 - img.height) // 2
            canvas.paste(img, (x, y))
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=89)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def candidate_card(row, archive):
    frames = []
    for key, name in STAGES:
        if not row.get(key + "_jpg"):
            continue
        jpg = int(row[key + "_jpg"])
        index = int(row[f"video_{key}_index0"])
        img = keyframe(archive, row["sequence_id"], index)
        frames.append(f'<figure><figcaption>{name}帧 · JPG {jpg}</figcaption>'
                      f'<img alt="{name}帧的四个面部区域" src="data:image/jpeg;base64,{img}"></figure>')
    if row["status"] == "ok":
        result = LABELS[row["predicted"]] + f' · {float(row["confidence"]):.1%}'
        scores = sorted(LABELS, key=lambda c: float(row["p_" + c]), reverse=True)
        bars = "".join(f'<li>{LABELS[c]} <meter max="1" value="{float(row["p_"+c])}"></meter> '
                       f'{float(row["p_"+c]):.1%}</li>' for c in scores)
    else:
        result, bars = escape(row["status"]), ""
    if row.get("score"):
        localization = f'定位区域 {escape(row["roi"])}　定位峰评分 {float(row["score"]):.2f}'
    else:
        localization = f'{escape(row.get("localizer", ""))} · 此候选只包含起止帧'
    return (f'<section hidden data-seq="{escape(row["sequence_id"], quote=True)}" '
            f'data-range="{int(row["onset_jpg"])}–{int(row["offset_jpg"])}">'
            f'<h2>候选表情预测　{result}</h2><div class="frames">{"".join(frames)}</div>'
            '<p>每帧从左到右、从上到下依次为左眉眼、右眉眼、鼻部、嘴部。空格表示缺少该区域图像。</p>'
            f'<ul>{bars}</ul><small>{localization}</small></section>')


def overlay_examples(path):
    if path is None:
        return ""
    examples = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith("/overlay.mp4"):
                continue
            folder = name.rsplit("/", 1)[0]
            metadata = json.loads(archive.read(folder + "/summary.json"))
            fps = float(metadata["fps"])
            video = base64.b64encode(archive.read(name)).decode("ascii")
            examples.append(
                f'<div data-fps="{fps}"><h3>{escape(metadata["sample_id"])}</h3>'
                f'<video controls preload="metadata" src="data:video/mp4;base64,{video}"></video>'
                '<div><button type="button" data-step="-1">上一帧</button> '
                '<button type="button" data-step="1">下一帧</button> '
                '<output aria-live="polite"></output></div></div>'
            )
    if not examples:
        raise ValueError(f"未找到叠加示例 {path}")
    return '<details id="overlays"><summary>逐帧关键点与面部区域示例</summary>' + "".join(examples) + '</details>'


def build(predictions, archive_dir, destination, overlays=None):
    grouped = defaultdict(list)
    with predictions.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            grouped[row["sequence_id"]].append(row)
    cards = []
    for path in sorted(archive_dir.glob("*long*.zip")):
        with zipfile.ZipFile(path) as archive:
            for seq in list(grouped):
                if f"spotting/{seq}/summary.json" in archive.NameToInfo:
                    cards.extend(candidate_card(row, archive) for row in grouped.pop(seq))
    if grouped or not cards:
        raise ValueError(f"缺少用于展示的候选或 ROI 压缩包 {list(grouped)}")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>微表情候选复核</title><style>
*{box-sizing:border-box}body{font:16px/1.55 "Microsoft YaHei",sans-serif;background:#edf2f3;color:#152f36;margin:0}
main{max-width:920px;margin:32px auto;padding:24px}h1{margin:0 0 20px}label{display:inline-block;margin:0 18px 12px 0}
select{font:inherit;padding:5px 10px}section{background:white;padding:24px;border-radius:12px}h2{margin-top:0}
.frames{display:flex;gap:14px;flex-wrap:wrap}figure{margin:0}figcaption{font-weight:600;margin-bottom:6px}
img{width:192px;max-width:100%}ul{padding:0;list-style:none}li{display:flex;align-items:center;gap:12px}
meter{width:min(55%,300px);accent-color:#197462}small,p{color:#425a60}
details{margin-top:24px}video{display:block;width:min(100%,640px);margin-bottom:8px}</style>
<main><h1>微表情候选复核</h1><label>长视频 <select id="seq"></select></label>
<label>候选区间（原 JPG 帧号） <select id="event"></select></label>
""" + "".join(cards) + overlay_examples(overlays) + """
</main><script>
const cards = Array.from(document.querySelectorAll('section'));
const seq = document.querySelector('#seq'), eventBox = document.querySelector('#event');
const sequences = [...new Set(cards.map(card => card.dataset.seq))].sort();
for (const id of sequences) seq.add(new Option(id, id));
function showEvent() {
  for (const card of cards) card.hidden = card !== cards[Number(eventBox.value)];
}
function showSequence() {
  eventBox.replaceChildren();
  cards.forEach((card,i) => {
    if (card.dataset.seq === seq.value) eventBox.add(new Option(card.dataset.range, i));
  });
  showEvent();
}
seq.onchange = showSequence;
eventBox.onchange = showEvent;
showSequence();
for (const example of document.querySelectorAll('#overlays [data-fps]')) {
  const video = example.querySelector('video');
  const fps = Number(example.dataset.fps);
  const output = example.querySelector('output');
  const frame = () => Math.floor(video.currentTime * fps + 1e-6);
  const update = () => {
    if (Number.isFinite(video.duration)) output.value = '第 ' + (frame() + 1) + ' 帧';
  };
  for (const event of ['loadedmetadata', 'seeked', 'timeupdate']) video.addEventListener(event, update);
  for (const button of example.querySelectorAll('button')) button.onclick = () => {
    if (!Number.isFinite(video.duration)) return;
    video.pause();
    const last = Math.max(0, Math.round(video.duration * fps) - 1);
    const next = Math.min(last, Math.max(0, frame() + Number(button.dataset.step)));
    video.currentTime = Math.min((next + 0.5) / fps, video.duration);
  };
  update();
}
</script></html>"""
    destination.write_text(page, encoding="utf-8")
    print(f"Viewer: {len(cards)} candidates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("--overlays", type=Path, help="含逐帧叠加 MP4 的示例压缩包")
    args = parser.parse_args()
    build(args.predictions, args.archive_dir, args.predictions.with_name("viewer.html"), args.overlays)
