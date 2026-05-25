"""
FORM / ReleasePoint — Live Free Throw Prediction App
=====================================================
Streams webcam, runs pose estimation in real time,
and displays predicted make probability live.

Requirements:
    pip install streamlit opencv-python mediapipe numpy pandas scipy scikit-learn

Usage:
    streamlit run app.py
"""

import pickle
import time
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import savgol_filter

# ── MediaPipe ──────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="ReleasePoint · Live",
    page_icon="🏀",
    layout="wide",
)

# ── Styling ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, .stApp {
        background-color: #FFFFFF;
        color: #111111;
        font-family: 'Inter', sans-serif;
    }

    /* Sidebar / top bar overrides */
    header[data-testid="stHeader"] { background: #FFFFFF; border-bottom: 1px solid #E5E5E5; }

    /* Title */
    .rp-title {
        font-size: 22px;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #111111;
        margin-bottom: 2px;
    }
    .rp-sub {
        font-size: 13px;
        color: #888888;
        margin-bottom: 24px;
    }

    /* Probability card */
    .prob-box {
        background: #F7F7F7;
        border: 1px solid #E5E5E5;
        border-radius: 0px;
        padding: 36px 24px 28px;
        text-align: center;
    }
    .prob-number {
        font-size: 80px;
        font-weight: 800;
        line-height: 1;
        letter-spacing: -2px;
    }
    .prob-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 4px;
        color: #888888;
        margin-top: 10px;
        text-transform: uppercase;
    }
    .prob-verdict {
        font-size: 13px;
        font-weight: 600;
        margin-top: 8px;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    /* Divider */
    .rp-divider {
        border: none;
        border-top: 1px solid #E5E5E5;
        margin: 20px 0;
    }

    /* Section label */
    .rp-section-label {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 3px;
        color: #AAAAAA;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    /* Feature rows */
    .feature-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 9px 0;
        border-bottom: 1px solid #F0F0F0;
        font-size: 13px;
    }
    .feature-name { color: #555555; font-weight: 500; }
    .good  { color: #1A8A52; font-weight: 600; }
    .bad   { color: #C0392B; font-weight: 600; }
    .neutral { color: #888888; }

    /* Buttons — flat, sharp, monochrome */
    .stButton > button {
        background-color: #111111 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 0px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 12px !important;
        font-weight: 700 !important;
        letter-spacing: 2px !important;
        text-transform: uppercase !important;
        padding: 10px 0 !important;
        width: 100% !important;
        transition: background 0.15s;
    }
    .stButton > button:hover {
        background-color: #333333 !important;
    }

    /* Progress bar */
    .prob-bar-track {
        background: #EEEEEE;
        height: 6px;
        width: 100%;
        margin-top: 20px;
    }
    .prob-bar-fill {
        height: 6px;
        transition: width 0.3s ease;
    }

    /* Shot history */
    .hist-row {
        display: flex;
        justify-content: space-between;
        padding: 7px 0;
        border-bottom: 1px solid #F0F0F0;
        font-size: 12px;
        color: #555555;
    }
    .hist-make { color: #1A8A52; font-weight: 700; }
    .hist-miss { color: #C0392B; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ── Landmark indices ───────────────────────────────────────
LM = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13,    "r_elbow": 14,
    "l_wrist": 15,    "r_wrist": 16,
    "l_hip": 23,      "r_hip": 24,
    "l_knee": 25,     "r_knee": 26,
    "l_ankle": 27,    "r_ankle": 28,
    "l_index": 19,    "r_index": 20,
}

MODEL_PATH = "pose_landmarker.task"
FEATURE_COLS = [
    "elbow_angle_setpoint", "elbow_angle_release", "elbow_vertical_offset",
    "wrist_snap_magnitude", "release_height_norm",
    "knee_angle_r_setpoint", "knee_angle_l_setpoint", "leg_drive_symmetry",
    "shoulder_levelness", "hip_sway_range", "stance_width_norm",
    "shot_duration_frames", "velocity_smoothness", "release_angle_deg",
]

# ── Geometry helpers ───────────────────────────────────────
def joint_angle(a, b, c):
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1, 1))))

def lm_xy(lm): return (lm.x, lm.y)
def body_height(lms):
    h = abs((lms[LM["l_ankle"]].y + lms[LM["r_ankle"]].y)/2 - lms[LM["nose"]].y)
    return h if h > 0.01 else 1.0

# ── Shot buffer ────────────────────────────────────────────
class ShotBuffer:
    """Accumulates landmarks for the current shot window."""
    def __init__(self, maxlen=90):
        self.maxlen  = maxlen
        self.frames  = []
        self.active  = False

    def reset(self):
        self.frames = []
        self.active = False

    def add(self, lms):
        self.frames.append(lms)
        if len(self.frames) > self.maxlen:
            self.frames.pop(0)

    def detect_shooting_side(self):
        mid = self.frames[len(self.frames)//3 : 2*len(self.frames)//3]
        if not mid:
            return "r"
        r_y = np.mean([lm[LM["r_wrist"]].y for lm in mid])
        l_y = np.mean([lm[LM["l_wrist"]].y for lm in mid])
        return "r" if r_y < l_y else "l"

    def _avg_angle(self, frames, a_key, b_key, c_key, window=3):
        """Average joint angle over a window of frames for stability."""
        angles = []
        for lm in frames[-window:]:
            a = joint_angle(lm_xy(lm[LM[a_key]]), lm_xy(lm[LM[b_key]]), lm_xy(lm[LM[c_key]]))
            if not np.isnan(a):
                angles.append(a)
        return float(np.median(angles)) if angles else np.nan

    def extract_features(self):
        """
        Extract features matching side-profile camera view,
        consistent with how training data was recorded.

        Side profile key differences vs front view:
        - x-axis = depth (forward/backward movement)
        - Elbow angle is most accurate from side view
        - Release angle uses wrist Y trajectory (vertical arc, clearly visible)
        - Hip sway measures forward lean (x-axis) not lateral
        - Shoulder levelness replaced with forward body lean
        - Stance width uses z-depth proxy (less reliable, use median across frames)
        """
        if len(self.frames) < 8:
            return None

        side    = self.detect_shooting_side()
        lms_all = self.frames

        # ── Smooth wrist trajectory ──
        wrist_y = np.array([lm[LM[f"{side}_wrist"]].y for lm in lms_all])
        win = min(15, len(wrist_y) - 1 if len(wrist_y) % 2 == 0 else len(wrist_y))
        win = win if win % 2 == 1 else win - 1
        wrist_y_s = savgol_filter(wrist_y, max(5, win), 2) if len(wrist_y) > 5 else wrist_y

        # setpoint = first local wrist minimum in first 60%
        end = int(len(wrist_y_s) * 0.6)
        setpt = 0
        for i in range(1, max(2, end - 1)):
            if wrist_y_s[i] >= wrist_y_s[i-1] and wrist_y_s[i] >= wrist_y_s[i+1]:
                setpt = i
                break

        rel = int(setpt + np.argmin(wrist_y_s[setpt:]))
        if rel - setpt < 5:
            return None

        lm_s = lms_all[setpt]
        lm_r = lms_all[rel]
        h    = body_height(lm_r)

        setpt_window = lms_all[max(0, setpt-2) : setpt+3]
        rel_window   = lms_all[max(0, rel-2)   : rel+3]

        def avg_angle_window(frames_w, a_key, b_key, c_key):
            angles = [joint_angle(lm_xy(lm[LM[a_key]]), lm_xy(lm[LM[b_key]]), lm_xy(lm[LM[c_key]])) for lm in frames_w]
            valid  = [a for a in angles if not np.isnan(a)]
            return float(np.median(valid)) if valid else np.nan

        feats = {}

        # ── Elbow angles (most accurate from side profile) ──
        feats["elbow_angle_setpoint"] = avg_angle_window(
            setpt_window, f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
        feats["elbow_angle_release"] = avg_angle_window(
            rel_window, f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")

        # ── Elbow vertical offset: y-axis from side = up/down alignment ──
        feats["elbow_vertical_offset"] = abs(
            lm_r[LM[f"{side}_wrist"]].y - lm_r[LM[f"{side}_elbow"]].y) / h

        # ── Wrist snap ──
        snap_start = max(0, rel - 8)
        a_before = avg_angle_window(
            lms_all[snap_start:snap_start+3], f"{side}_elbow", f"{side}_wrist", f"{side}_index")
        a_after = avg_angle_window(
            rel_window, f"{side}_elbow", f"{side}_wrist", f"{side}_index")
        feats["wrist_snap_magnitude"] = (a_before - a_after) if not (
            np.isnan(a_before) or np.isnan(a_after)) else np.nan

        # ── Release height ──
        ankle_y = (lm_r[LM["l_ankle"]].y + lm_r[LM["r_ankle"]].y) / 2
        feats["release_height_norm"] = abs(ankle_y - lm_r[LM[f"{side}_wrist"]].y) / h

        # ── Knee angles ──
        feats["knee_angle_r_setpoint"] = avg_angle_window(setpt_window, "r_hip", "r_knee", "r_ankle")
        feats["knee_angle_l_setpoint"] = avg_angle_window(setpt_window, "l_hip", "l_knee", "l_ankle")

        r_rel = avg_angle_window(rel_window, "r_hip", "r_knee", "r_ankle")
        l_rel = avg_angle_window(rel_window, "l_hip", "l_knee", "l_ankle")
        r_d = (r_rel or 0) - (feats["knee_angle_r_setpoint"] or 0)
        l_d = (l_rel or 0) - (feats["knee_angle_l_setpoint"] or 0)
        feats["leg_drive_symmetry"] = abs(r_d - l_d) if not (np.isnan(r_d) or np.isnan(l_d)) else np.nan

        # ── Shoulder levelness: from side profile use y-difference of shoulders ──
        # From the side, both shoulders are stacked — small y-diff = upright posture
        sh_diffs = [abs(lm[LM["r_shoulder"]].y - lm[LM["l_shoulder"]].y) / h for lm in rel_window]
        feats["shoulder_levelness"] = float(np.median(sh_diffs)) if sh_diffs else np.nan

        # ── Hip sway: from side profile, x-axis = forward/backward lean ──
        # Measures how much the hips shift forward through the shot
        hip_xs = [(lm[LM["l_hip"]].x + lm[LM["r_hip"]].x)/2 for lm in lms_all[setpt:rel+1]]
        feats["hip_sway_range"] = (max(hip_xs) - min(hip_xs)) / h if len(hip_xs) > 1 else np.nan

        # ── Stance width: from side profile, ankles are stacked so use y-diff ──
        ankle_sep = abs(lm_s[LM["r_ankle"]].y - lm_s[LM["l_ankle"]].y)
        hip_sep   = abs(lm_s[LM["r_hip"]].y   - lm_s[LM["l_hip"]].y)
        feats["stance_width_norm"] = ankle_sep / hip_sep if hip_sep > 1e-4 else np.nan

        # ── Shot duration ──
        feats["shot_duration_frames"] = rel - setpt

        # ── Velocity smoothness ──
        xs = np.array([lm[LM[f"{side}_wrist"]].x for lm in lms_all[setpt:rel+1]])
        ys = np.array([lm[LM[f"{side}_wrist"]].y for lm in lms_all[setpt:rel+1]])
        if len(xs) >= 6:
            win_sg = min(9, len(xs) - 1 if len(xs) % 2 == 0 else len(xs))
            win_sg = win_sg if win_sg % 2 == 1 else win_sg - 1
            xs_s = savgol_filter(xs, max(5, win_sg), 2)
            ys_s = savgol_filter(ys, max(5, win_sg), 2)
            speed    = np.sqrt(np.diff(xs_s)**2 + np.diff(ys_s)**2)
            accel    = np.diff(speed)
            mean_spd = np.mean(speed)
            feats["velocity_smoothness"] = float(1.0 - np.std(accel)/mean_spd) if mean_spd > 1e-6 else np.nan
        else:
            feats["velocity_smoothness"] = np.nan

        # ── Release angle: from side profile, purely vertical arc (y-trajectory) ──
        # Use wrist y-velocity at release — cleaner than x/y ratio from front view
        ra_start = max(0, rel - 5)
        ra_end   = min(len(lms_all) - 1, rel + 5)
        dy = lms_all[ra_start][LM[f"{side}_wrist"]].y - lms_all[ra_end][LM[f"{side}_wrist"]].y  # upward = positive
        dx = lms_all[ra_end][LM[f"{side}_wrist"]].x   - lms_all[ra_start][LM[f"{side}_wrist"]].x  # forward = positive
        feats["release_angle_deg"] = float(np.degrees(np.arctan2(dy, dx))) if (abs(dx)+abs(dy)) > 1e-6 else np.nan

        return feats, side, setpt, rel, lm_s, lm_r


# ── Draw skeleton overlay ──────────────────────────────────
CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),
    (25,27),(26,28),(15,19),(16,20),
]

def draw_skeleton(frame, landmarks, side, feats=None):
    h, w = frame.shape[:2]
    pts = {i: (int(lm.x*w), int(lm.y*h)) for i, lm in enumerate(landmarks)}

    # bones
    for a, b in CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)

    # joints — shooting arm in black, rest in white
    shoot_lms = {
        LM[f"{side}_shoulder"], LM[f"{side}_elbow"],
        LM[f"{side}_wrist"],    LM[f"{side}_index"],
    }
    for idx, pt in pts.items():
        color = (30, 30, 30) if idx in shoot_lms else (255, 255, 255)
        cv2.circle(frame, pt, 6, color, -1)
        cv2.circle(frame, pt, 6, (255, 255, 255), 1)

    return frame


# ── Feature feedback labels (side profile calibrated) ─────
def feature_feedback(feats):
    tips = []

    # Elbow angle — same range applies from side view
    ea = feats.get("elbow_angle_setpoint", np.nan)
    if not np.isnan(ea):
        if 80 <= ea <= 105:
            tips.append(("Elbow angle", f"{ea:.0f}°", "good", "✓ Ideal range"))
        elif ea < 80:
            tips.append(("Elbow angle", f"{ea:.0f}°", "bad", "Too tucked in"))
        else:
            tips.append(("Elbow angle", f"{ea:.0f}°", "bad", "Elbow flaring out"))

    # Release angle — from side, 45–65° is the visible arc range
    ra = feats.get("release_angle_deg", np.nan)
    if not np.isnan(ra):
        if 45 <= ra <= 65:
            tips.append(("Release angle", f"{ra:.0f}°", "good", "✓ Good arc"))
        elif ra < 45:
            tips.append(("Release angle", f"{ra:.0f}°", "bad", "Arc too flat"))
        else:
            tips.append(("Release angle", f"{ra:.0f}°", "bad", "Arc too steep"))

    # Velocity smoothness
    vs = feats.get("velocity_smoothness", np.nan)
    if not np.isnan(vs):
        if vs > 0.7:
            tips.append(("Shot rhythm", f"{vs:.2f}", "good", "✓ Smooth release"))
        else:
            tips.append(("Shot rhythm", f"{vs:.2f}", "bad", "Hitch in motion"))

    # Hip forward lean (x-sway from side = forward drive)
    hs = feats.get("hip_sway_range", np.nan)
    if not np.isnan(hs):
        if 0.01 <= hs <= 0.08:
            tips.append(("Hip drive", f"{hs:.3f}", "good", "✓ Good forward lean"))
        elif hs < 0.01:
            tips.append(("Hip drive", f"{hs:.3f}", "bad", "No hip drive"))
        else:
            tips.append(("Hip drive", f"{hs:.3f}", "bad", "Leaning too far"))

    # Knee bend
    kr = feats.get("knee_angle_r_setpoint", np.nan)
    if not np.isnan(kr):
        if 110 <= kr <= 150:
            tips.append(("Knee bend", f"{kr:.0f}°", "good", "✓ Good leg load"))
        elif kr > 150:
            tips.append(("Knee bend", f"{kr:.0f}°", "bad", "Not enough bend"))
        else:
            tips.append(("Knee bend", f"{kr:.0f}°", "bad", "Too deep"))

    return tips


# ── Load model ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open("model.pkl", "rb") as f:
            data = pickle.load(f)
        return data["model"], data["feature_cols"]
    except FileNotFoundError:
        return None, None

@st.cache_resource
def load_detector():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=lambda result, img, ts: None,
    )
    return vision.PoseLandmarker.create_from_options(options)


# ── Main app ───────────────────────────────────────────────
def main():
    # Header
    st.markdown('''
    <div class="rp-title">RELEASEPOINT</div>
    <div class="rp-sub">Live free throw form analysis · Point camera at shooter and press Start</div>
    ''', unsafe_allow_html=True)

    model, feat_cols = load_model()
    if model is None:
        st.error("model.pkl not found. Run train_model.py first.")
        return

    # Layout
    col_cam, col_stats = st.columns([3, 2])

    with col_cam:
        frame_placeholder = st.empty()

    with col_stats:
        prob_placeholder    = st.empty()
        feedback_placeholder = st.empty()
        history_placeholder  = st.empty()

    # Controls
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
    with ctrl_col1:
        start = st.button("▶  Start Camera")
    with ctrl_col2:
        stop  = st.button("⏹  Stop")
    with ctrl_col3:
        reset_btn = st.button("↺  Reset Shot")

    if "running"       not in st.session_state: st.session_state.running       = False
    if "history"       not in st.session_state: st.session_state.history       = []
    if "last_prob"     not in st.session_state: st.session_state.last_prob     = None
    if "smoothed_prob" not in st.session_state: st.session_state.smoothed_prob = None
    if "buffer"        not in st.session_state: st.session_state.buffer        = ShotBuffer(maxlen=90)
    if "timestamp_ms"  not in st.session_state: st.session_state.timestamp_ms  = 0

    if start: st.session_state.running = True
    if stop:  st.session_state.running = False
    if reset_btn:
        st.session_state.buffer.reset()
        st.session_state.last_prob     = None
        st.session_state.smoothed_prob = None
        st.session_state.prob_history  = []

    if not st.session_state.running:
        prob_placeholder.markdown("""
        <div class="prob-box">
            <div class="prob-number" style="color:#CCCCCC">--</div>
            <div class="prob-label">P(MAKE)</div>
            <div class="prob-verdict" style="color:#CCCCCC">WAITING FOR CAMERA</div>
        </div>""", unsafe_allow_html=True)
        return

    # ── Pose detector (IMAGE mode so we can call per-frame) ──
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    img_options  = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not open webcam. Make sure it's connected.")
        return

    buffer = st.session_state.buffer

    with vision.PoseLandmarker.create_from_options(img_options) as detector:
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)

            current_prob  = st.session_state.last_prob
            current_feats = None
            current_side  = "r"

            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                buffer.add(lms)

                # Try to extract features and predict
                if len(buffer.frames) >= 8:
                    extracted = buffer.extract_features()
                    if extracted:
                        feats, side, setpt, rel, lm_s, lm_r = extracted
                        current_feats = feats
                        current_side  = side

                        # Build feature vector
                        row = {}
                        for c in feat_cols:
                            row[c] = feats.get(c, np.nan)
                        X = pd.DataFrame([row])
                        for c in X.columns:
                            X[c] = X[c].fillna(0)

                        raw_prob = model.predict_proba(X)[0][1]

                        # Rolling median over last 7 predictions — 
                        # reacts faster than EMA and can't get stuck at extremes
                        if "prob_history" not in st.session_state:
                            st.session_state.prob_history = []
                        st.session_state.prob_history.append(raw_prob)
                        if len(st.session_state.prob_history) > 7:
                            st.session_state.prob_history.pop(0)

                        smoothed = float(np.median(st.session_state.prob_history))
                        st.session_state.last_prob    = smoothed
                        st.session_state.smoothed_prob = smoothed
                        current_prob = smoothed

                # Draw skeleton
                frame = draw_skeleton(frame, lms, current_side)

            # Overlay probability on frame
            if current_prob is not None:
                color = (60, 180, 100) if current_prob >= 0.6 else \
                        (255, 255, 255) if current_prob >= 0.4 else (60, 60, 200)
                pct_text = f"{current_prob*100:.0f}%"
                cv2.putText(frame, pct_text, (20, 65),
                            cv2.FONT_HERSHEY_DUPLEX, 2.2, color, 3)
                cv2.putText(frame, "P(MAKE)", (20, 96),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

            frame_placeholder.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                channels="RGB", use_container_width=True
            )

            # ── Right panel ────────────────────────────
            if current_prob is not None:
                pct   = int(current_prob * 100)
                color   = "#1A8A52" if pct >= 60 else "#C0392B" if pct < 40 else "#111111"
                verdict = "LIKELY MAKE" if pct >= 60 else "LIKELY MISS" if pct < 40 else "UNCERTAIN"
                bar_color = "#1A8A52" if pct >= 60 else "#C0392B" if pct < 40 else "#AAAAAA"
                prob_placeholder.markdown(f"""
                <div class="prob-box">
                    <div class="prob-number" style="color:{color}">{pct}%</div>
                    <div class="prob-label">P(MAKE)</div>
                    <div class="prob-verdict" style="color:{color}">{verdict}</div>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill" style="width:{pct}%; background:{bar_color}"></div>
                    </div>
                </div>""", unsafe_allow_html=True)

            # Feature feedback
            if current_feats:
                tips = feature_feedback(current_feats)
                rows = f'''<div class="rp-section-label" style="margin-top:24px">Form Analysis</div>'''
                for name, val, status, hint in tips:
                    rows += f"""
                    <div class="feature-row">
                        <span class="feature-name">{name}</span>
                        <span class="{status}">{hint}</span>
                    </div>"""
                feedback_placeholder.markdown(rows, unsafe_allow_html=True)

            # Shot history
            if st.session_state.history:
                rows = '<div class="rp-section-label" style="margin-top:24px">Recent Shots</div>'
                for h_prob, h_label in st.session_state.history[-5:][::-1]:
                    cls  = "hist-make" if h_prob >= 0.6 else "hist-miss"
                    tag  = "MAKE" if h_prob >= 0.6 else "MISS"
                    rows += f'''<div class="hist-row">
                        <span class="{cls}">{tag}</span>
                        <span>{h_prob*100:.0f}%</span>
                    </div>'''
                history_placeholder.markdown(rows, unsafe_allow_html=True)

            time.sleep(0.03)

    cap.release()

if __name__ == "__main__":
    main()
