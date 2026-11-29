"""Decode a local single-face video, spot motion peaks and classify each interval."""
from pathlib import Path
import base64
import json
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "video_runtime"
sys.path.insert(0, str(RUNTIME))

import cv2
import dlib
import joblib
import numpy as np
import torch
from scipy.signal import find_peaks, peak_widths

import motion_maps
import phase_flow
from evaluate_long_fusion import predict_fusion
from facial_actions import ACTIONS, retrieve
from part4_feature_extractor import FEATURE_NAMES, pair_features
from short_apex_experiment import read_rows, write_rows
from summarize_clip import REGIONS, EXTENDED_MOTION, summarize_motion
from train_motion_cnn import LABELS, RESULTS

BOXES = dict(zip(REGIONS, [(37,59,123,126), (133,59,219,126), (94,105,162,168), (66,155,190,220)]))
COLS = [FEATURE_NAMES.index(c) for c in EXTENDED_MOTION]


def align(frame, detector, predictor):
    h, w = frame.shape[:2]
    factor = min(1, 640 / max(h,w))
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=factor, fy=factor), cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)
    if len(faces) != 1:
        return cv2.resize(frame,(256,256)), None
    points = np.array([(p.x,p.y) for p in predictor(gray,faces[0]).parts()], np.float32)/factor
    left, right = points[36:42].mean(0), points[42:48].mean(0)
    dx, dy = right-left
    scale = np.hypot(dx,dy)
    if scale < 5:
        return cv2.resize(frame,(256,256)), None
    transform = cv2.getRotationMatrix2D(tuple(map(float,left)), np.degrees(np.arctan2(dy,dx)), 96/scale)
    transform[:,2] += np.array([80,100])-left
    aligned = cv2.warpAffine(frame, transform,(256,256))
    return aligned, cv2.transform(points[None],transform)[0]


def intervals(features, fps):
    # Use consecutive valid frame pairs; gaps break a run and cannot form an event.
    signal = features[:,:,0].max(1)
    valid = np.isfinite(signal)
    cuts = np.flatnonzero(np.diff(np.r_[False,valid,False]))
    events = []
    for a,b in cuts.reshape(-1,2):
        if b-a < 3:
            continue
        s = np.convolve(np.pad(signal[a:b],1,mode="edge"), [0.2,0.6,0.2], mode="valid")
        noise = np.median(np.abs(np.diff(s)))
        peaks, props = find_peaks(s, prominence=max(.12,2.5*noise), distance=max(2,round(.12*fps)))
        if not len(peaks):
            continue
        _,_,left,right = peak_widths(s,peaks,rel_height=.7)
        occupied = []
        for j in np.argsort(-props["prominences"]):
            start, peak, end = a+int(np.floor(left[j])), a+int(peaks[j]), a+int(np.ceil(right[j]))
            if end-start+1 > max(3,round(.5*fps)) or any(start<=hi and end>=lo for lo,hi in occupied):
                continue
            occupied.append((start,end))
            events.append((int(start),int(peak),int(end)))
    return sorted(events)


def analyze(path):
    torch.set_num_threads(2)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("video_runtime/face_recognition_models/models/shape_predictor_68_face_landmarks.dat")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    records, previews, values, crops = [], [], [], []
    try:
        if not cap.isOpened() or not np.isfinite(fps) or fps<=0:
            raise ValueError("视频无法解码或缺少有效帧率")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i = len(records)
            if i >= 3000:
                raise ValueError("短视频入口每次最多支持 3000 帧")
            aligned, points = align(frame, detector, predictor)
            good = points is not None
            records.append(dict(frame_idx=i,jpg_name=f"{i+1}.jpg", valid=good,
                track_status="detected" if good else "track_lost", aligned_landmarks_xy=points.tolist() if good else [],
                roi_valid=dict.fromkeys(REGIONS,good)))
            previews.append(base64.b64encode(cv2.imencode(".jpg",aligned,[cv2.IMWRITE_JPEG_QUALITY,78])[1]).decode("ascii"))
            gray = cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)
            regions = [gray[y:v,x:u].copy() for x,y,u,v in BOXES.values()] if good else []
            motion = np.full((4,len(COLS)),np.nan)
            if regions and crops and crops[-1]:
                for j,roi in enumerate(regions):
                    motion[j] = pair_features(crops[-1][j],roi,1/fps)[COLS]
            crops.append(regions)
            values.append(motion)
        declared = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if declared > 0 and len(records)+1 < round(declared):
            raise ValueError("视频提前结束，请检查源文件")
    finally:
        cap.release()
    if len(records)<2:
        raise ValueError("至少需要两个可解码的视频帧")
    values = np.asarray(values)
    events = intervals(values, fps)
    output = []
    if events:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            windows, pooled, inventory = [], [], []
            with zipfile.ZipFile(dest/"clips.zip","w") as z:
                for start, peak, end in events:
                    k = ("video",start,end)
                    sid = "_".join(map(str,k))
                    folder = f"classification/import/candidate/{sid}"
                    rows = []
                    for local, idx in enumerate(range(start,end+1)):
                        rows.append(dict(records[idx],frame_idx=local))
                        for region,img in zip(REGIONS,crops[idx],strict=True):
                            z.writestr(f"{folder}/{region}/{local:06}.png",cv2.imencode(".png",img)[1].tobytes())
                    z.writestr(folder+"/frames.jsonl","\n".join(map(json.dumps,rows)))
                    windows.append((k,rows))
                    inventory.append(dict(sample_id=sid,split="import",label="candidate"))
                    block = values[start:end+1]
                    valid = np.isfinite(block).all(2)
                    valid[0] = False
                    pooled.append(summarize_motion(block,valid,True))
                    output.append(dict(start=start,peak=peak,end=end,actions=retrieve(records,start,end)))
            write_rows(dest/"samples.csv",inventory)
            phase_flow.extract(dest/"clips.zip",dest/"samples.csv",dest/"phase.csv")
            motion_maps.extract(dest/"clips.zip",dest/"samples.csv",dest/"maps.npz",sample_times=8)
            with np.load(dest/"maps.npz") as npz:
                maps = torch.from_numpy(npz["maps"].astype(np.float32))
            probs = predict_fusion(windows,pooled,read_rows(dest/"phase.csv"),maps,RESULTS/"classification_region_queries_8/cnn.pt")
            trees = joblib.load(RESULTS/"classification_extended/classifier.joblib")["model"]
            assert list(trees.classes_) == LABELS
            for e,p,q in zip(output,probs,trees.predict_proba(pooled),strict=True):
                e.update(fusion8=p.tolist(),trees=q.tolist())
    return dict(fps=fps,frames=previews,points=[np.round(r["aligned_landmarks_xy"]).astype(int).tolist() for r in records],
                boxes=BOXES,events=output,valid=sum(r["valid"] for r in records),actionNames=ACTIONS)
