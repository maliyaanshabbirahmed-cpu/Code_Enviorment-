from __future__ import annotations

import csv
import io
import time
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from rapidocr import RapidOCR

st.set_page_config(page_title="VISIONCARE AI", page_icon="👁️", layout="wide")

GOLD = "#D6AE55"
MODEL_DIR = Path(".model_cache")
CFG = MODEL_DIR / "yolov4-tiny.cfg"
WEIGHTS = MODEL_DIR / "yolov4-tiny.weights"
NAMES = MODEL_DIR / "coco.names"

MODEL_URLS = {
    CFG: "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
    WEIGHTS: "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
    NAMES: "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names",
}

st.markdown("""
<style>
.stApp {background:#090909;color:#F3F0E8}
[data-testid="stSidebar"] {background:#11110F;border-right:1px solid #5B4825}
h1,h2,h3 {color:#E0BC68}
div[data-testid="stMetric"] {background:#151410;border:1px solid #5B4825;padding:14px;border-radius:12px}
.stButton>button {background:#D6AE55;color:#111;border:0;border-radius:8px;font-weight:700}
.stButton>button:hover {background:#E8C875;color:#111}
</style>
""", unsafe_allow_html=True)

def download_file(path: Path, url: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1000:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "VISIONCARE-AI/1.0"})
    temporary_path = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=90) as response, open(temporary_path, "wb") as out:
            out.write(response.read())
        if temporary_path.stat().st_size <= 1000:
            raise RuntimeError(f"Downloaded model file is unexpectedly small: {path.name}")
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

@st.cache_resource(show_spinner="Loading the object-detection model…")
def load_detector():
    for path, url in MODEL_URLS.items():
        download_file(path, url)
    net = cv2.dnn.readNetFromDarknet(str(CFG), str(WEIGHTS))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    labels = NAMES.read_text(encoding="utf-8").splitlines()
    return net, labels

@st.cache_resource(show_spinner="Loading English OCR…")
def load_ocr():
    return RapidOCR()

def detect_objects(image: Image.Image, threshold: float = 0.35):
    net, labels = load_detector()
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    blob = cv2.dnn.blobFromImage(rgb, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(net.getUnconnectedOutLayersNames())
    boxes, scores, class_ids = [], [], []
    for output in outputs:
        for detection in output:
            probabilities = detection[5:]
            class_id = int(np.argmax(probabilities))
            confidence = float(probabilities[class_id])
            if confidence < threshold:
                continue
            cx, cy, bw, bh = detection[:4]
            x = int((cx - bw / 2) * w)
            y = int((cy - bh / 2) * h)
            boxes.append([x, y, int(bw * w), int(bh * h)])
            scores.append(confidence)
            class_ids.append(class_id)
    indices = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.4)
    result = rgb.copy()
    rows = []
    if len(indices):
        for idx in np.array(indices).flatten():
            x, y, bw, bh = boxes[int(idx)]
            name = labels[class_ids[int(idx)]] if class_ids[int(idx)] < len(labels) else str(class_ids[int(idx)])
            confidence = scores[int(idx)]
            cv2.rectangle(result, (x, y), (x + bw, y + bh), (214, 174, 85), 2)
            cv2.putText(result, f"{name} {confidence:.0%}", (x, max(20, y - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (214, 174, 85), 2)
            rows.append({"Object": name, "Confidence": round(confidence, 3)})
    return Image.fromarray(result), rows

def read_text(image: Image.Image):
    # RapidOCR 3.x returns a RapidOCROutput object with a .txts attribute.
    result = load_ocr()(np.array(image.convert("RGB")))
    if result is None or not getattr(result, "txts", None):
        return "", []
    lines = [line.strip() for line in result.txts if line and line.strip()]
    return "\n".join(lines), result

def add_history(task: str, detail: str):
    st.session_state.history.insert(0, {
        "Time (UTC)": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "Task": task, "Result": detail
    })
    st.session_state.history = st.session_state.history[:100]

if "history" not in st.session_state:
    st.session_state.history = []

st.sidebar.markdown("# VISIONCARE AI")
st.sidebar.caption("Computer vision • OCR • Assistive technology")
page = st.sidebar.radio("WORKSPACE", ["Dashboard", "Image Analysis", "Text Reader", "Video Analysis", "History", "About"])
st.sidebar.markdown("---")
st.sidebar.caption("Cloud edition · Processing runs on the Streamlit server")

st.markdown("# VISIONCARE AI")
st.caption("An AI-assisted vision workspace for object detection and English text extraction.")

if page == "Dashboard":
    a, b, c = st.columns(3)
    a.metric("Vision model", "YOLOv4-tiny")
    b.metric("Text engine", "RapidOCR")
    c.metric("History entries", len(st.session_state.history))
    st.markdown("### Choose a workspace")
    x, y = st.columns(2)
    with x:
        st.markdown("#### Object detection")
        st.write("Upload an image and identify common objects from the COCO 80-class dataset.")
    with y:
        st.markdown("#### Text extraction")
        st.write("Extract visible English text from clear images and download the result.")
    st.info("This is an assistive analysis prototype, not a certified mobility or medical device.")

elif page == "Image Analysis":
    st.subheader("Image object detection")
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
    threshold = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)
    if upload:
        image = Image.open(upload).convert("RGB")
        with st.spinner("Analysing image…"):
            annotated, rows = detect_objects(image, threshold)
        left, right = st.columns(2)
        with left:
            st.image(image, caption="Original image", use_container_width=True)
        with right:
            st.image(annotated, caption="Detected objects", use_container_width=True)
        st.metric("Objects detected", len(rows))
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            add_history("Image detection", f"{len(rows)} objects: " + ", ".join(r["Object"] for r in rows))
        else:
            st.warning("No objects were detected above this confidence threshold.")
        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        st.download_button("Download annotated image", buf.getvalue(), "visioncare_detection.png", "image/png")

elif page == "Text Reader":
    st.subheader("English OCR text reader")
    upload = st.file_uploader("Upload an image containing text", type=["png", "jpg", "jpeg", "webp"], key="ocr_upload")
    if upload:
        image = Image.open(upload).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        with st.spinner("Extracting text…"):
            text, _ = read_text(image)
        if text.strip():
            st.text_area("Extracted text", text, height=220)
            st.download_button("Download text file", text, "visioncare_extracted_text.txt", "text/plain")
            add_history("OCR", f"Extracted {len(text)} characters")
        else:
            st.warning("No readable text was found. Try a sharper, well-lit image.")

elif page == "Video Analysis":
    st.subheader("Video object detection")
    st.caption("The cloud server processes selected frames. Long videos are capped to keep resource use reasonable.")
    upload = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "m4v"])
    threshold = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05, key="video_threshold")
    if upload:
        if len(upload.getvalue()) > 50 * 1024 * 1024:
            st.error("This video exceeds the 50 MB cloud upload limit. Please use a shorter or smaller video.")
        elif st.button("Analyse video"):
            suffix = Path(upload.name).suffix or ".mp4"
            temp_path = None
            cap = None
            try:
                with tempfile.NamedTemporaryFile(prefix="visioncare_", suffix=suffix, delete=False) as temp_file:
                    temp_file.write(upload.getvalue())
                    temp_path = Path(temp_file.name)

                cap = cv2.VideoCapture(str(temp_path))
                if not cap.isOpened():
                    st.error("The uploaded video could not be opened. Try MP4 (H.264) format.")
                else:
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    duration = total / fps if fps else 0
                    st.write(f"Duration: {duration:.1f}s · Frames: {total}")
                    if total <= 0:
                        st.error("The video contains no readable frames.")
                    else:
                        max_samples = min(12, total)
                        sample_indices = np.linspace(0, total - 1, num=max_samples, dtype=int)
                        frames, all_rows = [], []
                        progress = st.progress(0)
                        for sample_number, frame_index in enumerate(sample_indices, start=1):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                            ok, frame = cap.read()
                            if not ok:
                                continue
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            annotated, rows = detect_objects(Image.fromarray(rgb), threshold)
                            frames.append((float(frame_index) / fps, annotated))
                            all_rows.extend(rows)
                            progress.progress(sample_number / max_samples)

                        if frames:
                            cols = st.columns(2)
                            for frame_number, (timestamp, frame_image) in enumerate(frames):
                                with cols[frame_number % 2]:
                                    st.image(frame_image, caption=f"Sample at {timestamp:.1f}s", use_container_width=True)
                            st.metric("Objects found across sampled frames", len(all_rows))
                            if all_rows:
                                st.dataframe(pd.DataFrame(all_rows), use_container_width=True, hide_index=True)
                            add_history("Video analysis", f"{len(frames)} frames sampled; {len(all_rows)} detections")
                        else:
                            st.error("No frames could be decoded from this video.")
            except Exception as exc:
                st.error(f"Video analysis failed: {exc}")
            finally:
                if cap is not None:
                    cap.release()
                if temp_path is not None and temp_path.exists():
                    temp_path.unlink(missing_ok=True)

elif page == "History":
    st.subheader("Session history")
    st.caption("Cloud session history is temporary and may disappear when the app restarts or your session expires.")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Export history CSV", df.to_csv(index=False).encode("utf-8"), "visioncare_history.csv", "text/csv")
        if st.button("Clear session history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No analyses recorded in this session yet.")

elif page == "About":
    st.subheader("About this cloud edition")
    st.markdown("""
- **Object detection:** YOLOv4-tiny, pretrained on the COCO dataset (80 common classes).
- **OCR:** RapidOCR for printed text; handwriting and Urdu are not supported in this edition.
- **Video:** Processes up to 12 sampled frames per upload.
- **Storage:** Session-only history; it is not permanent.
- **Camera:** Live webcam access is not included because the app runs on a remote server.
- **Speech:** Local text-to-speech is not included in this cloud edition.
""")
    st.warning("Do not rely on detections for navigation, road crossing, medical decisions, or other safety-critical tasks.")

st.markdown("---")
st.caption("VISIONCARE AI · Cloud prototype · Results can be incorrect or incomplete.")
