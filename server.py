# server.py
import io
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware
from PIL import Image

from hmra.model_io import load_model, load_meanings
from hmra.feature_extractor import get_contour_features, get_landmark_features

# --- Optional: Disable TensorFlow oneDNN logs for cleaner output ---
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# --- FastAPI setup ---
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# --- Model and meaning paths ---
MODEL_PATH = "models/hmra_rf.joblib"
MEANING_PATH = "models/mudra_meanings.json"

# --- Load model and meanings once at startup ---
clf, mudra_classes = load_model(MODEL_PATH)
mudra_meanings = load_meanings(MEANING_PATH)

# --- Preprocessing helper ---
def preprocess_image_bytes(image_bytes):
    """Convert image bytes to resized RGB numpy array."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = np.array(img)
    # Smaller resize = faster inference with minimal accuracy loss
    img = cv2.resize(img, (128, 128))
    return img

# --- Prediction function ---
def predict_image(img):
    """Extract features and predict mudra label."""
    contour = get_contour_features(img)
    lm = get_landmark_features(img)
    features = np.concatenate([contour, lm]).reshape(1, -1)

    pred = clf.predict(features)[0]
    conf = clf.predict_proba(features).max() if hasattr(clf, "predict_proba") else 0.0
    return int(pred), float(conf)

# --- Predict a single frame ---
@app.post("/predict_frame")
async def predict_frame(file: UploadFile = File(...)):
    data = await file.read()
    img = preprocess_image_bytes(data)
    pred_class_idx, conf = predict_image(img)
    label = mudra_classes[pred_class_idx]
    meaning = mudra_meanings.get(label, "Meaning not found")
    return {"label": label, "meaning": meaning, "confidence": conf}

# --- Predict uploaded video ---
@app.post("/predict_video")
async def predict_video(file: UploadFile = File(...), fps_sample: float = 1.0):
    tmp = "tmp_upload.mp4"
    with open(tmp, "wb") as f:
        f.write(await file.read())

    cap = cv2.VideoCapture(tmp)
    if not cap.isOpened():
        return JSONResponse({"error": "Cannot open video"}, status_code=400)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    sample_interval = int(max(1, round(fps / fps_sample)))
    results = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Sample fewer frames for speed
        if frame_idx % sample_interval == 0:
            frame_small = cv2.resize(frame, (128, 128))
            pred_idx, conf = predict_image(frame_small)
            label = mudra_classes[pred_idx]
            label_clean = label.replace("(1)", "").replace("_1", "").replace("_2", "").replace("_3", "")

            results.append({
                "frame": frame_idx,
                "label": label_clean,
                "meaning": mudra_meanings.get(label, "Meaning not found"),
                "confidence": conf
            })
        frame_idx += 1

    cap.release()
    return {"timeline": results}

# --- Return all meanings ---
@app.get("/meanings")
async def meanings():
    return mudra_meanings
