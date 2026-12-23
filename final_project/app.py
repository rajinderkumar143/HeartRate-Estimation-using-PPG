"""Streamlit dashboard for the video-based rPPG heart-rate project.

Run from this folder with: streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import convolve1d
from scipy.signal import butter, detrend, filtfilt
from sklearn.decomposition import PCA


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hr_model_self_attention_best.pth"
DEEP_RESULTS_PATH = BASE_DIR / "evaluation_results.csv"
CLASSICAL_RESULTS_PATH = BASE_DIR / "classical_rppg_results.csv"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"
MAX_FRAMES = 600

st.set_page_config(page_title="PulseSight | rPPG Analytics", page_icon="♥", layout="wide")


class CNNBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        )

    def forward(self, x):
        return self.conv(x)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.query = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        self.key = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        self.value = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)

    def forward(self, x):
        q = self.query(x).permute(0, 2, 1)
        k = self.key(x)
        v = self.value(x).permute(0, 2, 1)
        weights = F.softmax(torch.bmm(q, k) / (x.size(1) ** 0.5), dim=-1)
        return torch.bmm(weights, v).permute(0, 2, 1)


class HRPredictionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNNBlock()
        self.attn = SelfAttention(128)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        x = self.attn(self.cnn(x))
        return self.fc(self.global_pool(x).squeeze(-1)).squeeze(1)


@st.cache_resource(show_spinner=False)
def load_deep_model():
    if not MODEL_PATH.exists():
        return None, "Model checkpoint not found."
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HRPredictionModel().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    except TypeError:  # compatible with older PyTorch
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return (model, device), None


@st.cache_data(show_spinner=False)
def read_results(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.sort_values("Video", key=lambda s: s.str.extract(r"(\d+)")[0].astype(int))


def model_metrics(df: pd.DataFrame) -> dict[str, float]:
    errors = df["Absolute_Error_BPM"]
    return {
        "mae": float(errors.mean()),
        "rmse": float(np.sqrt(np.mean((df.Predicted_BPM - df.Actual_BPM) ** 2))),
        "within_5": float((errors <= 5).mean() * 100),
        "n": len(df),
    }


def get_roi(frame: np.ndarray) -> np.ndarray:
    """Use the training ROI where possible; otherwise use a safely clipped centre ROI."""
    h, w = frame.shape[:2]
    if h >= 200 and w >= 250:
        roi = frame[100:200, 150:250]
    else:
        size = max(20, min(h, w) // 3)
        y, x = (h - size) // 2, (w - size) // 2
        roi = frame[y:y + size, x:x + size]
    if roi.size == 0:
        raise ValueError("Could not identify a usable region in the video frames.")
    return roi


def inspect_video(video_path: str) -> tuple[dict, np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("The uploaded file could not be read as a video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    brightness, motion, greens, rgb_values = [], [], [], []
    previous_gray = None
    frames = 0
    while frames < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi = get_roi(frame)
        brightness.append(float(gray.mean()))
        greens.append(float(roi[:, :, 1].mean()))
        rgb_values.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).reshape(-1, 3).mean(axis=0))
        if previous_gray is not None:
            motion.append(float(np.abs(gray.astype(np.float32) - previous_gray.astype(np.float32)).mean()))
        previous_gray = gray
        frames += 1
    cap.release()
    if frames == 0:
        raise ValueError("No readable frames were found in this video.")
    avg_brightness, avg_motion = float(np.mean(brightness)), float(np.mean(motion or [0]))
    quality = "Low" if frames < 100 or not 30 <= avg_brightness <= 230 or avg_motion > 20 else "Medium" if avg_motion > 10 else "Good"
    details = {"fps": fps, "frames": frames, "duration": frames / fps, "brightness": avg_brightness, "motion": avg_motion, "quality": quality}
    return details, np.asarray(greens), np.asarray(rgb_values)


def pad_and_standardize(signal: np.ndarray) -> np.ndarray:
    if len(signal) == 0:
        raise ValueError("No signal could be extracted from the video.")
    signal = np.pad(signal, (0, max(0, MAX_FRAMES - len(signal))), mode="edge")[:MAX_FRAMES]
    return (signal - signal.mean()) / (signal.std() + 1e-8)


def deep_prediction(video_path: str, model_device, green: np.ndarray) -> float:
    cap = cv2.VideoCapture(video_path)
    motion, previous_roi, count = [], None, 0
    while count < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        roi = get_roi(frame)
        motion.append(0.0 if previous_roi is None else float(np.abs(roi.astype(np.float32) - previous_roi.astype(np.float32)).mean()))
        previous_roi, count = roi, count + 1
    cap.release()
    model, device = model_device
    sample = np.stack([pad_and_standardize(green), pad_and_standardize(np.asarray(motion))])
    with torch.no_grad():
        return float(model(torch.tensor(sample, dtype=torch.float32).unsqueeze(0).to(device)).cpu().item())


def classical_prediction(rgb: np.ndarray, fps: float) -> tuple[float, np.ndarray]:
    if len(rgb) < 30:
        raise ValueError("At least 30 frames are required for the classical rPPG method.")
    normalized = []
    for channel in rgb.T:
        value = detrend(channel)
        normalized.append(value / (np.max(np.abs(value)) + 1e-8))
    matrix = np.vstack([convolve1d(x, np.ones(3) / 3, mode="nearest") for x in normalized]).T
    signal = PCA(n_components=3).fit_transform(matrix)[:, 0]
    nyquist = fps / 2
    low, high = 0.67 / nyquist, min(3.0 / nyquist, 0.99)
    b, a = butter(4, [low, high], btype="band")
    filtered = filtfilt(b, a, signal) if len(signal) > 30 else signal
    frequencies = np.fft.rfftfreq(len(filtered), d=1 / fps)
    magnitude = np.abs(np.fft.rfft(filtered - filtered.mean()))
    valid = (frequencies >= 40 / 60) & (frequencies <= 180 / 60)
    bpm = float(frequencies[valid][np.argmax(magnitude[valid])] * 60)
    return bpm, filtered


def save_history(record: dict):
    pd.DataFrame([record]).to_csv(HISTORY_PATH, mode="a", header=not HISTORY_PATH.exists(), index=False)


st.markdown("""<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1400px;}
    [data-testid="stMetric"] {background: #f7fafc; border: 1px solid #e4edf3; border-radius: 12px; padding: 14px;}
    .hero {padding: 1.4rem 1.7rem; border-radius: 16px; color: white; background: linear-gradient(110deg,#073b4c,#0b7285); margin-bottom: 1.4rem;}
    .hero h1 {margin: 0; font-size: 2rem;} .hero p {margin: .35rem 0 0; opacity: .88;}
    .warning {background:#fff4e5; padding: .9rem 1rem; border-radius:10px; border-left:4px solid #f59e0b;}
</style>""", unsafe_allow_html=True)

st.markdown("""<div class='hero'><h1>PulseSight</h1><p>Video-based heart-rate estimation • clinical decision support dashboard</p></div>""", unsafe_allow_html=True)

deep_df = read_results(str(DEEP_RESULTS_PATH)) if DEEP_RESULTS_PATH.exists() else pd.DataFrame()
classical_df = read_results(str(CLASSICAL_RESULTS_PATH)) if CLASSICAL_RESULTS_PATH.exists() else pd.DataFrame()

with st.sidebar:
    st.header("Workspace")
    page = st.radio("Navigate", ["Overview", "Analyze video", "Model performance", "Data & history"])
    st.divider()
    st.caption("Research prototype. Not a medical device; do not use for diagnosis or treatment decisions.")

if page == "Overview":
    st.subheader("Evaluation snapshot")
    if not deep_df.empty and not classical_df.empty:
        dm, cm = model_metrics(deep_df), model_metrics(classical_df)
        cols = st.columns(4)
        cols[0].metric("Videos evaluated", dm["n"])
        cols[1].metric("CNN + attention MAE", f"{dm['mae']:.1f} BPM")
        cols[2].metric("Classical rPPG MAE", f"{cm['mae']:.1f} BPM")
        cols[3].metric("Deep model within ±5 BPM", f"{dm['within_5']:.0f}%")
        st.subheader("Model comparison")
        comparison = pd.DataFrame({"Model": ["CNN + Self-Attention", "Classical PCA + FFT"], "MAE (BPM)": [dm["mae"], cm["mae"]], "RMSE (BPM)": [dm["rmse"], cm["rmse"]]})
        st.bar_chart(comparison.set_index("Model")[["MAE (BPM)", "RMSE (BPM)"]])
    else:
        st.info("Add the evaluation CSV files to see the evaluation summary.")
    st.subheader("Recommended capture protocol")
    st.write("Use a steady camera, even lighting, a visible facial/fingertip region, and at least 20 seconds of video. Treat low-quality assessments as inconclusive.")

elif page == "Analyze video":
    st.subheader("Analyze a recorded video")
    upload = st.file_uploader("MP4 or AVI video", type=["mp4", "avi", "mov"])
    patient, chosen_model = st.columns([2, 2])
    patient_name = patient.text_input("Subject ID (optional)", placeholder="e.g., P-001")
    method = chosen_model.selectbox("Estimation method", ["CNN + Self-Attention", "Classical PCA + FFT", "Compare both"])
    if upload:
        st.video(upload)
        if st.button("Run analysis", type="primary", width="stretch"):
            suffix = Path(upload.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                temp.write(upload.getbuffer())
                temp_path = temp.name
            try:
                with st.spinner("Extracting signal and assessing video quality…"):
                    quality, green, rgb = inspect_video(temp_path)
                    outputs, classical_signal = {}, None
                    if method in ("CNN + Self-Attention", "Compare both"):
                        loaded, error = load_deep_model()
                        if error:
                            st.error(error)
                        else:
                            outputs["CNN + Self-Attention"] = deep_prediction(temp_path, loaded, green)
                    if method in ("Classical PCA + FFT", "Compare both"):
                        outputs["Classical PCA + FFT"], classical_signal = classical_prediction(rgb, quality["fps"])
                st.session_state.analysis = {"name": upload.name, "subject": patient_name, "quality": quality, "green": green, "classical_signal": classical_signal, "outputs": outputs}
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")
            finally:
                os.unlink(temp_path)
    result = st.session_state.get("analysis")
    if result:
        quality, outputs = result["quality"], result["outputs"]
        if quality["quality"] == "Low":
            st.markdown("<div class='warning'>Low signal quality detected. Re-record with steadier framing and more even lighting before relying on this estimate.</div>", unsafe_allow_html=True)
        st.markdown("#### Result")
        metrics = st.columns(max(1, len(outputs) + 1))
        for col, (label, bpm) in zip(metrics, outputs.items()):
            col.metric(label, f"{bpm:.1f} BPM")
        metrics[-1].metric("Signal quality", quality["quality"])
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Duration", f"{quality['duration']:.1f} s")
        q2.metric("Frame rate", f"{quality['fps']:.1f} fps")
        q3.metric("Brightness", f"{quality['brightness']:.1f}")
        q4.metric("Motion score", f"{quality['motion']:.2f}")
        st.line_chart(pd.DataFrame({"Green-channel rPPG signal": result["green"]}))
        record = {"timestamp": datetime.now().isoformat(timespec="seconds"), "subject_id": result["subject"], "video": result["name"], "signal_quality": quality["quality"], **{f"{k}_BPM": round(v, 2) for k, v in outputs.items()}}
        csv = pd.DataFrame([record]).to_csv(index=False).encode()
        st.download_button("Download analysis result (CSV)", csv, file_name="heart_rate_analysis.csv", mime="text/csv")
        if st.button("Save result to local history"):
            save_history(record)
            st.success("Saved to prediction_history.csv")

elif page == "Model performance":
    st.subheader("Evaluation and error analysis")
    source = st.selectbox("Model", ["CNN + Self-Attention", "Classical PCA + FFT"])
    df = deep_df if source.startswith("CNN") else classical_df
    if df.empty:
        st.warning("Evaluation results are not available for this model.")
    else:
        m = model_metrics(df)
        a, b, c, d = st.columns(4)
        a.metric("MAE", f"{m['mae']:.2f} BPM"); b.metric("RMSE", f"{m['rmse']:.2f} BPM"); c.metric("Within ±5 BPM", f"{m['within_5']:.1f}%"); d.metric("Samples", m["n"])
        left, right = st.columns(2)
        with left:
            st.caption("Predicted vs actual")
            st.scatter_chart(df, x="Actual_BPM", y="Predicted_BPM")
        with right:
            st.caption("Absolute error by video")
            st.bar_chart(df.set_index("Video")["Absolute_Error_BPM"])
        threshold = st.slider("Maximum absolute error (BPM)", 0.0, float(df.Absolute_Error_BPM.max()), 15.0)
        filtered = df[df.Absolute_Error_BPM <= threshold]
        st.dataframe(filtered.style.format({"Predicted_BPM": "{:.2f}", "Actual_BPM": "{:.2f}", "Absolute_Error_BPM": "{:.2f}"}), hide_index=True)
        st.download_button("Download displayed evaluation data", filtered.to_csv(index=False).encode(), "filtered_evaluation_results.csv", "text/csv")

else:
    st.subheader("Dataset and inference history")
    left, right = st.columns(2)
    with left:
        st.metric("Bundled video samples", len(list((BASE_DIR / "DatasetVideoFiles").glob("*.mp4"))) if (BASE_DIR / "DatasetVideoFiles").exists() else 0)
        st.write("The training/evaluation labels and source videos remain local to this project folder.")
    with right:
        checkpoint = "Available" if MODEL_PATH.exists() else "Missing"
        st.metric("Deep model checkpoint", checkpoint)
        st.caption("CNN + self-attention checkpoint used for deep-learning estimates.")
    if HISTORY_PATH.exists():
        history = pd.read_csv(HISTORY_PATH)
        st.dataframe(history, hide_index=True)
        st.download_button("Download prediction history", history.to_csv(index=False).encode(), "prediction_history.csv", "text/csv")
    else:
        st.info("No local inference history yet. Saved analyses will appear here.")
