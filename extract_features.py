"""
FORM / ReleasePoint — Free Throw Feature Extraction Pipeline
============================================================
Compatible with mediapipe 0.10.30+

Requirements:
    pip install mediapipe==0.10.35 opencv-python numpy pandas scipy

Usage:
    python extract_features.py --manifest shots_manifest.csv \
                               --video_dir clips \
                               --output features.csv
"""

import argparse
import os
import warnings
from dataclasses import dataclass, asdict
import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

warnings.filterwarnings("ignore")

# ── MediaPipe new API ──────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Download pose landmarker model if not present
MODEL_PATH = "pose_landmarker.task"
if not os.path.exists(MODEL_PATH):
    import urllib.request
    print("Downloading pose model (~30MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Done.\n")

# ── Landmark indices ───────────────────────────────────────
LM = {
    "nose":        0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow":    13, "r_elbow":    14,
    "l_wrist":    15, "r_wrist":    16,
    "l_hip":      23, "r_hip":      24,
    "l_knee":     25, "r_knee":     26,
    "l_ankle":    27, "r_ankle":    28,
    "l_index":    19, "r_index":    20,
}

# ── Feature container ──────────────────────────────────────
@dataclass
class ShotFeatures:
    video_file:              str   = ""
    shooter_id:              str   = ""
    outcome:                 int   = -1
    elbow_angle_setpoint:    float = float('nan')
    elbow_angle_release:     float = float('nan')
    elbow_vertical_offset:   float = float('nan')
    wrist_snap_magnitude:    float = float('nan')
    release_height_norm:     float = float('nan')
    knee_angle_r_setpoint:   float = float('nan')
    knee_angle_l_setpoint:   float = float('nan')
    leg_drive_symmetry:      float = float('nan')
    shoulder_levelness:      float = float('nan')
    hip_sway_range:          float = float('nan')
    stance_width_norm:       float = float('nan')
    shot_duration_frames:    int   = -1
    velocity_smoothness:     float = float('nan')
    release_angle_deg:       float = float('nan')
    mean_visibility:         float = float('nan')
    low_confidence:          bool  = False

# ── Geometry helpers ───────────────────────────────────────
def joint_angle(a, b, c):
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return float('nan')
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1, 1))))

def lm_xy(landmark):
    return (landmark.x, landmark.y)

def body_height(lms):
    nose_y  = lms[LM["nose"]].y
    ankle_y = (lms[LM["l_ankle"]].y + lms[LM["r_ankle"]].y) / 2
    h = abs(ankle_y - nose_y)
    return h if h > 0.01 else 1.0

def hip_mid_x(lms):
    return (lms[LM["l_hip"]].x + lms[LM["r_hip"]].x) / 2

def mean_vis(lms, keys):
    return float(np.mean([lms[LM[k]].visibility for k in keys]))

# ── Shooting side ──────────────────────────────────────────
def detect_shooting_side(all_lms):
    mid = all_lms[len(all_lms)//3 : 2*len(all_lms)//3]
    r_y = np.mean([lm[LM["r_wrist"]].y for lm in mid])
    l_y = np.mean([lm[LM["l_wrist"]].y for lm in mid])
    return "r" if r_y < l_y else "l"

# ── Key frame detection ────────────────────────────────────
def detect_setpoint(all_lms, side):
    wrist_y = np.array([lm[LM[f"{side}_wrist"]].y for lm in all_lms])
    if len(wrist_y) > 11:
        wrist_y = savgol_filter(wrist_y, 11, 2)
    end = int(len(wrist_y) * 0.6)
    for i in range(1, end - 1):
        if wrist_y[i] >= wrist_y[i-1] and wrist_y[i] >= wrist_y[i+1]:
            return i
    return 0

def detect_release(all_lms, side, setpoint):
    wrist_y = np.array([lm[LM[f"{side}_wrist"]].y for lm in all_lms])
    if len(wrist_y) > 11:
        wrist_y = savgol_filter(wrist_y, 11, 2)
    search = wrist_y[setpoint:]
    if len(search) == 0:
        return len(all_lms) - 1
    return int(setpoint + np.argmin(search))

def velocity_smoothness(all_lms, side, setpoint, release):
    xs = np.array([lm[LM[f"{side}_wrist"]].x for lm in all_lms[setpoint:release+1]])
    ys = np.array([lm[LM[f"{side}_wrist"]].y for lm in all_lms[setpoint:release+1]])
    if len(xs) < 4:
        return float('nan')
    if len(xs) > 9:
        xs = savgol_filter(xs, 9, 2)
        ys = savgol_filter(ys, 9, 2)
    speed = np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)
    accel = np.diff(speed)
    mean_spd = np.mean(speed)
    if mean_spd < 1e-6:
        return float('nan')
    return float(1.0 - (np.std(accel) / mean_spd))

def release_angle(all_lms, side, release):
    start = max(0, release - 2)
    end   = min(len(all_lms) - 1, release + 1)
    x1, y1 = all_lms[start][LM[f"{side}_wrist"]].x, all_lms[start][LM[f"{side}_wrist"]].y
    x2, y2 = all_lms[end][LM[f"{side}_wrist"]].x,   all_lms[end][LM[f"{side}_wrist"]].y
    dx, dy = x2 - x1, y1 - y2
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return float('nan')
    return float(np.degrees(np.arctan2(dy, dx)))

# ── Per-video extractor ────────────────────────────────────
def extract_features(video_path, shooter_id, outcome, detector):
    feat = ShotFeatures(video_file=os.path.basename(video_path),
                        shooter_id=shooter_id, outcome=outcome)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARN] Cannot open {video_path}")
        feat.low_confidence = True
        return feat

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    all_lms = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp_ms = int(frame_idx * (1000.0 / fps))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_image, timestamp_ms)
        frame_idx += 1
        if result.pose_landmarks:
            all_lms.append(result.pose_landmarks[0])
    cap.release()

    if len(all_lms) < 10:
        print(f"  [WARN] Too few valid frames ({len(all_lms)})")
        feat.low_confidence = True
        return feat

    # visibility check
    key_joints = ["r_shoulder","r_elbow","r_wrist","r_knee","r_ankle",
                  "l_shoulder","l_elbow","l_wrist","l_knee","l_ankle"]
    feat.mean_visibility = float(np.mean([mean_vis(lm, key_joints) for lm in all_lms]))
    if feat.mean_visibility < 0.6:
        feat.low_confidence = True

    side    = detect_shooting_side(all_lms)
    setpt   = detect_setpoint(all_lms, side)
    rel     = detect_release(all_lms, side, setpt)
    feat.shot_duration_frames = rel - setpt

    lm_s = all_lms[setpt]
    lm_r = all_lms[rel]
    h    = body_height(lm_r)

    # elbow angles
    feat.elbow_angle_setpoint = joint_angle(
        lm_xy(lm_s[LM[f"{side}_shoulder"]]),
        lm_xy(lm_s[LM[f"{side}_elbow"]]),
        lm_xy(lm_s[LM[f"{side}_wrist"]]))
    feat.elbow_angle_release = joint_angle(
        lm_xy(lm_r[LM[f"{side}_shoulder"]]),
        lm_xy(lm_r[LM[f"{side}_elbow"]]),
        lm_xy(lm_r[LM[f"{side}_wrist"]]))

    # elbow vertical offset
    feat.elbow_vertical_offset = abs(
        lm_r[LM[f"{side}_wrist"]].x - lm_r[LM[f"{side}_elbow"]].x) / h

    # wrist snap
    snap_start = max(0, rel - 5)
    if snap_start < rel:
        lm_snap = all_lms[snap_start]
        a_before = joint_angle(
            lm_xy(lm_snap[LM[f"{side}_elbow"]]),
            lm_xy(lm_snap[LM[f"{side}_wrist"]]),
            lm_xy(lm_snap[LM[f"{side}_index"]]))
        a_after = joint_angle(
            lm_xy(lm_r[LM[f"{side}_elbow"]]),
            lm_xy(lm_r[LM[f"{side}_wrist"]]),
            lm_xy(lm_r[LM[f"{side}_index"]]))
        if not (np.isnan(a_before) or np.isnan(a_after)):
            feat.wrist_snap_magnitude = a_before - a_after

    # release height
    ankle_y = (lm_r[LM["l_ankle"]].y + lm_r[LM["r_ankle"]].y) / 2
    feat.release_height_norm = abs(ankle_y - lm_r[LM[f"{side}_wrist"]].y) / h

    # knee angles
    feat.knee_angle_r_setpoint = joint_angle(
        lm_xy(lm_s[LM["r_hip"]]), lm_xy(lm_s[LM["r_knee"]]), lm_xy(lm_s[LM["r_ankle"]]))
    feat.knee_angle_l_setpoint = joint_angle(
        lm_xy(lm_s[LM["l_hip"]]), lm_xy(lm_s[LM["l_knee"]]), lm_xy(lm_s[LM["l_ankle"]]))

    # leg drive symmetry
    r_rel = joint_angle(lm_xy(lm_r[LM["r_hip"]]), lm_xy(lm_r[LM["r_knee"]]), lm_xy(lm_r[LM["r_ankle"]]))
    l_rel = joint_angle(lm_xy(lm_r[LM["l_hip"]]), lm_xy(lm_r[LM["l_knee"]]), lm_xy(lm_r[LM["l_ankle"]]))
    r_d = (r_rel or 0) - (feat.knee_angle_r_setpoint or 0)
    l_d = (l_rel or 0) - (feat.knee_angle_l_setpoint or 0)
    if not (np.isnan(r_d) or np.isnan(l_d)):
        feat.leg_drive_symmetry = abs(r_d - l_d)

    # shoulder levelness
    feat.shoulder_levelness = abs(
        lm_r[LM["r_shoulder"]].y - lm_r[LM["l_shoulder"]].y) / h

    # hip sway
    hip_xs = [hip_mid_x(lm) for lm in all_lms[setpt:rel+1]]
    if len(hip_xs) > 1:
        feat.hip_sway_range = (max(hip_xs) - min(hip_xs)) / h

    # stance width
    ankle_sep = abs(lm_s[LM["r_ankle"]].x - lm_s[LM["l_ankle"]].x)
    hip_sep   = abs(lm_s[LM["r_hip"]].x   - lm_s[LM["l_hip"]].x)
    if hip_sep > 1e-4:
        feat.stance_width_norm = ankle_sep / hip_sep

    # temporal features
    feat.velocity_smoothness = velocity_smoothness(all_lms, side, setpt, rel)
    feat.release_angle_deg   = release_angle(all_lms, side, rel)

    return feat

# ── Pipeline ───────────────────────────────────────────────
def run_pipeline(manifest_path, video_dir, output_path):
    manifest = pd.read_csv(manifest_path)
    required = {"video_file", "outcome", "shooter_id"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest must contain columns: {required}")

    print(f"Processing {len(manifest)} shots...\n")

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    all_feats = []
    for i, row in manifest.iterrows():
        video_path = os.path.join(video_dir, row["video_file"])
        print(f"  [{i+1}/{len(manifest)}] {row['video_file']} "
              f"(shooter={row['shooter_id']}, outcome={row['outcome']})")
        if not os.path.exists(video_path):
            print(f"    [SKIP] File not found")
            continue
        # fresh detector per video so timestamps always start from 0
        with vision.PoseLandmarker.create_from_options(options) as detector:
            feat = extract_features(video_path, str(row["shooter_id"]),
                                     int(row["outcome"]), detector)
        all_feats.append(asdict(feat))

    df = pd.DataFrame(all_feats)
    id_cols    = ["video_file", "shooter_id"]
    flag_cols  = ["mean_visibility", "low_confidence"]
    label_col  = ["outcome"]
    feat_cols  = [c for c in df.columns if c not in id_cols + flag_cols + label_col]
    df = df[id_cols + feat_cols + flag_cols + label_col]
    df.to_csv(output_path, index=False)

    total   = len(df)
    flagged = int(df["low_confidence"].sum())
    makes   = int((df["outcome"] == 1).sum())
    misses  = int((df["outcome"] == 0).sum())

    print(f"\n✓ Saved {total} shots → {output_path}")
    print(f"  Makes: {makes}  |  Misses: {misses}  |  Low-confidence: {flagged}")

# ── CLI ────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",  required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output",    default="features.csv")
    args = parser.parse_args()
    run_pipeline(args.manifest, args.video_dir, args.output)
