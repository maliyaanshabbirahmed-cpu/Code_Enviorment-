from __future__ import annotations

import threading
import urllib.request
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

st.set_page_config(page_title="VISIONCARE LIVE", page_icon="👁️", layout="wide")

GOLD = (85, 174, 214)  # OpenCV uses BGR
MODEL_DIR = Path(__file__).parent / ".model_cache"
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
h1,h2,h3 {color:#E0BC68}
[data-testid="stMetric"] {background:#151410;border:1px solid #5B4825;padding:12px;border-radius:12px}
.stButton>button {background:#D6AE55;color:#111;border:0;border-radius:8px;font-weight:700}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Downloading and loading YOLOv4-tiny model…")
def load_detector():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for path, url in MODEL_URLS.items():
        if path.exists() and path.stat().st_size > 1000:
            continue
        temp = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "VISIONCARE-LIVE/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, open(temp, "wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if temp.stat().st_size <= 1000:
                raise RuntimeError(f"Model download incomplete: {path.name}")
            temp.replace(path)
        finally:
            if temp.exists():
                temp.unlink()
    net = cv2.dnn.readNetFromDarknet(str(CFG), str(WEIGHTS))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    labels = NAMES.read_text(encoding="utf-8").splitlines()
    return net, labels

class ObjectDetectionProcessor(VideoProcessorBase):
    def __init__(self):
        self.net, self.labels = load_detector()
        self.lock = threading.Lock()
        self.confidence = 0.35

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (416, 416), swapRB=True, crop=False)
        with self.lock:
            self.net.setInput(blob)
            outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        boxes, scores, class_ids = [], [], []
        for output in outputs:
            for detection in output:
                probabilities = detection[5:]
                class_id = int(np.argmax(probabilities))
                score = float(probabilities[class_id])
                if score < self.confidence:
                    continue
                cx, cy, bw, bh = detection[:4]
                x = int((cx - bw / 2) * width)
                y = int((cy - bh / 2) * height)
                boxes.append([max(0, x), max(0, y), int(bw * width), int(bh * height)])
                scores.append(score)
                class_ids.append(class_id)
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.confidence, 0.4)
        count = 0
        if len(indices):
            for idx in np.array(indices).flatten():
                x, y, bw, bh = boxes[int(idx)]
                label = self.labels[class_ids[int(idx)]] if class_ids[int(idx)] < len(self.labels) else "object"
                score = scores[int(idx)]
                cv2.rectangle(image, (x, y), (x + bw, y + bh), GOLD, 2)
                cv2.putText(image, f"{label} {score:.0%}", (x, max(22, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, GOLD, 2, cv2.LINE_AA)
                count += 1
        cv2.putText(image, f"VISIONCARE LIVE | {count} objects", (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, GOLD, 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

st.title("VISIONCARE LIVE")
st.caption("Real-time object detection · YOLOv4-tiny · 80 COCO object categories")
st.info("Allow camera access when your browser asks. Keep this page open while the camera is running.")
st.markdown("### Live camera")
webrtc_streamer(
    key="visioncare-live-camera",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=ObjectDetectionProcessor,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

st.caption("Beta v0.1 · Camera video is processed in the Streamlit session. No video recording or permanent history is stored.")
st.warning("Experimental demo only. Object detection can miss or misidentify objects. Do not rely on it for navigation, road crossing, or other safety-critical decisions.")
