# VISIONCARE LIVE — Streamlit Beta

Real-time webcam object detection using Streamlit, streamlit-webrtc, OpenCV DNN and YOLOv4-tiny.

## Deploy on Streamlit Community Cloud

1. In Streamlit Community Cloud, choose this GitHub repository.
2. Set the **Main file path** to `visioncare_live_streamlit/app.py`.
3. Set the Python version to **3.11** in Advanced settings if the option is shown.
4. Deploy. The dependencies are in this same folder's `requirements.txt`.
5. On first startup, the app downloads the YOLOv4-tiny model files. This requires outbound internet access.

## Camera / networking

The browser asks the visitor for camera permission. Camera access requires HTTPS (Streamlit Cloud provides HTTPS). WebRTC connectivity can depend on the visitor's network and firewall; this configuration uses Google's public STUN server. Some restrictive networks may require a TURN service, which is not bundled.

## Limitations

- CPU inference; performance depends on Streamlit Cloud resources and network latency.
- No recording, OCR, tracking, persistent history, or audio.
- Experimental beta only; not for navigation, road crossing, medical decisions, or safety-critical use.
