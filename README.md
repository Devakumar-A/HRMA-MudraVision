# 🎭 HRMA-MudraVision
### *Hand Mudra Recognition Architecture for Bharatanatyam Classical Dance*

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.24%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-007ACC.svg)](https://developers.google.com/mediapipe)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**HRMA-MudraVision** is an intelligent, real-time computer vision and machine learning system engineered to detect, classify, and explain **Bharatanatyam Mudras (hand gestures)**. Combining shape contour descriptors (Hu Moments) with MediaPipe 3D skeletal hand landmarks, HRMA-MudraVision provides high-accuracy gesture recognition, video sequence timeline tracking, and live Text-to-Speech (TTS) narration of cultural and spiritual meanings.

---

## 📌 Features

- 🖐️ **Hybrid Feature Engineering (70-D Feature Vector)**:
  - **7 Hu Moments**: Scale- and rotation-invariant shape and boundary contours extracted with OpenCV.
  - **63 3D Hand Landmarks**: Precise $(x, y, z)$ spatial coordinates across 21 hand joints extracted via Google MediaPipe.
- ⚡ **Machine Learning Classifier**:
  - High-performance Random Forest classification tuned for real-time inference with sub-second response times.
- 🎥 **Real-time Webcam Recognition**:
  - Live interactive streaming via Streamlit with dynamic visual feedback and confidence scores.
- 🔊 **Voice Narration (Text-to-Speech)**:
  - Integrated with `gTTS` to automatically speak the classical significance and meaning of the mudra whenever a transition is recognized.
- 🎞️ **Video Timeline Analysis**:
  - Upload recorded Bharatanatyam performance videos (`.mp4`, `.mov`, `.avi`) to receive sampled frame-by-frame mudra classification and choreography breakdown.
- 🚀 **RESTful Microservice Architecture**:
  - Decoupled FastAPI backend and Streamlit frontend communicating asynchronously over REST endpoints.
- 📖 **Digital Mudra Dictionary**:
  - Built-in reference catalog documenting mudra names, categories, and interpretations.

---

## 🏗️ System Architecture

```
                    ┌─────────────────────────┐
                    │    Input Video/Camera   │
                    └────────────┬────────────┘
                                 │
                                 ▼
                     OpenCV Frame Preprocessing
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       Contour Extraction               MediaPipe Hands
         (7 Hu Moments)             (21 Joints x 3D Coords)
                 │                               │
                 └───────────────┬───────────────┘
                                 ▼
                    Combined 70-D Feature Vector
                                 │
                                 ▼
                     Random Forest Classifier
                                 │
                                 ▼
                    Prediction & Confidence Score
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       Mudra Meaning Lookup            FastAPI JSON Response
                 │                               │
                 ▼                               ▼
      Streamlit Live Dashboard        gTTS Audio Synthesis
```

---

## 📂 Project Structure

```
HRMA-MudraVision/
│
├── models/                     # Trained models & label mappings
│   ├── hmra_rf.joblib          # Serialized Random Forest model & classes
│   └── mudra_meanings.json     # Mudra name-to-meaning mapping dictionary
│
├── hmra/                       # Core helper package
│   ├── feature_extractor.py    # Hu moments & MediaPipe landmark extractors
│   └── model_io.py             # Model and JSON loading utilities
│
├── build_model.py              # Full feature extraction and RF training script
├── hmra_train.py               # Standalone training & evaluation pipeline (metrics & confusion matrix)
├── create_models_folder.py     # Scaffold utility to generate dummy models for testing
├── server.py                   # FastAPI backend server with /predict_frame & /predict_video
├── dashboard.py                # Streamlit dashboard (Webcam, Video upload, Mudra dictionary)
├── setup.py                    # Package setup script
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 📊 Dataset & Supported Mudras

The model is trained on Bharatanatyam hand gestures covering both **Asamyukta Hastas** (single-hand gestures) and **Samyukta Hastas** (double-hand gestures):

### 1. Asamyukta Hastas (Single Hand Gestures)
*Pathaka, Tripathaka, Ardhapathaka, Mayura, Katrimukha, Ardhachandran, Aralam, Shukatundam, Mushti, Sikharam, Kapith, Katakamukha, Suchi, Chandrakala, Padmakosha, Sarpasirsha, Mrigasirsha, Simhamukham, Kangulam, Alapadmam, Mukulam, Chaturam, Bramaram, Hamsasyam, Hamsapaksham, Tamarachudam, Trishulam.*

### 2. Samyukta Hastas (Double Hand Gestures)
*Anjali, Kapotham, Karkatta, Swastikam, Pushpaputam, Shivalinga, Katakavardhana, Kartariaswastika, Sakata, Shanka, Chakra, Samputa, Pasha, Kilaka, Matsya, Kurma, Varaha, Garuda, Nagabandha, Khatva, Berunda.*

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Devakumar-A/HRMA-MudraVision.git
cd HRMA-MudraVision
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## 🚀 Usage Guide

### Step 1: Initialize Models
If you want to quickly test the application without training from scratch, run the dummy model creator:
```bash
python create_models_folder.py
```
To train the model on your dataset:
```bash
python build_model.py
```

### Step 2: Launch the FastAPI Backend
Start the prediction server (runs on `http://localhost:8000`):
```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

### Step 3: Launch the Streamlit Dashboard
In a separate terminal (with the virtual environment activated), start the user interface:
```bash
streamlit run dashboard.py
```
The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## 📡 API Reference

The FastAPI server provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict_frame` | Accepts an image frame (`multipart/form-data`) and returns predicted mudra, meaning, and confidence. |
| `POST` | `/predict_video` | Accepts a video file and sampling rate (`fps_sample`) and returns a temporal timeline of detected mudras. |
| `GET` | `/meanings` | Returns a JSON dictionary of all recognized mudras and their cultural descriptions. |

#### Example Request (`/predict_frame`):
```bash
curl -X POST "http://localhost:8000/predict_frame" \
     -F "file=@sample_frame.jpg"
```

#### Example Response:
```json
{
  "label": "Alapadmam",
  "meaning": "Represents a fully bloomed lotus, beauty, or offering of flowers.",
  "confidence": 0.96
}
```

---

## 🛠️ Tech Stack

- **Computer Vision:** [OpenCV](https://opencv.org/), [Google MediaPipe](https://developers.google.com/mediapipe)
- **Machine Learning:** [scikit-learn](https://scikit-learn.org/) (Random Forest)
- **Backend API:** [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/)
- **Frontend Dashboard:** [Streamlit](https://streamlit.io/)
- **Audio Synthesis:** [gTTS](https://pypi.org/project/gTTS/) (Google Text-to-Speech)

---

## 🤝 Contributing

Contributions are warmly welcome!
1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/NewFeature`.
3. Commit your changes: `git commit -m 'Add new feature'`.
4. Push to your branch: `git push origin feature/NewFeature`.
5. Open a Pull Request.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 🌟 Acknowledgments

- Research guidance and dataset curation for Bharatanatyam mudra gestures.
- Built with Google MediaPipe and OpenCV for real-time computer vision.
