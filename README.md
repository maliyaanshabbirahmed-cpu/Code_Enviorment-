# VISIONCARE AI — Streamlit Cloud Edition

A cloud-hosted computer-vision prototype with a premium dark interface and gold accents.

## Features
- YOLOv4-tiny object detection for uploaded images (80 COCO classes)
- English printed-text OCR using RapidOCR 3.x with ONNX Runtime CPU
- Sampled-frame video analysis (up to 12 frames per upload)
- Session history and CSV export
- Download annotated images and extracted text

## Deploy to Streamlit Community Cloud
1. Push this repository to GitHub.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Create an app using this repository, branch `main`, and main file `app.py`.
4. Deploy. The app downloads its YOLO config/labels and approximately 24 MB of pretrained weights on first startup. RapidOCR 3.x and ONNX Runtime CPU are installed from requirements; OCR model files may download on first use.

## Important limitations
- The app runs on a remote server, not on the visitor's computer.
- Live webcam capture is not included; browser-to-server camera streaming is not enabled.
- Session history is temporary and is not a permanent database.
- Urdu OCR, reliable handwriting recognition, speech output, pose estimation, and tracking are not included. The app uses RapidOCR 3.x, whose current server installation uses headless OpenCV.
- Streamlit Community Cloud has finite CPU/RAM and may restart or sleep. Large images/videos or concurrent use can fail or be slow.
- This is an educational prototype, not a certified assistive navigation or medical device. Never rely on it for road crossing or safety-critical decisions.

## Model sources
- YOLOv4-tiny config and pretrained weights: AlexeyAB/darknet (COCO pretrained model).
- COCO class names: AlexeyAB/darknet.

## Local run
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The cloud app is a separate deployment-oriented edition. It does not replace the original local-only architecture.
