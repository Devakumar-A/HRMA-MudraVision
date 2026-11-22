import streamlit as st
import cv2
import requests
import time
from PIL import Image
from gtts import gTTS
import base64
import tempfile

API_URL = "http://localhost:8000"
PREDICTION_INTERVAL = 0.3

st.set_page_config(page_title="HMRA Dashboard", layout="wide")
st.title("HMRA — Bharatanatyam Mudra Dashboard")

if 'run_webcam' not in st.session_state:
    st.session_state.run_webcam = False
if 'last_prediction_time' not in st.session_state:
    st.session_state.last_prediction_time = 0

def start_webcam():
    st.session_state.run_webcam = True

def stop_webcam():
    st.session_state.run_webcam = False

tab1, tab2, tab3 = st.tabs(["Real-time Recognition", "Video Analysis", "Mudra Meanings"])

with tab1:
    st.header("Real-time Webcam Recognition")
    st.write("Click 'Start Webcam' to begin automatic real-time mudra recognition.")

    col1, col2 = st.columns(2)
    with col1:
        st.button("Start Webcam", on_click=start_webcam, use_container_width=True)
    with col2:
        st.button("Stop Webcam", on_click=stop_webcam, use_container_width=True)

    if st.session_state.run_webcam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot access the webcam. Check permissions.")
        else:
            frame_placeholder = st.image([], channels="BGR", use_container_width=True)
            results_placeholder = st.empty()

            while st.session_state.run_webcam and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to grab frame. Stopping.")
                    st.session_state.run_webcam = False
                    break

                small_frame = cv2.resize(frame, (320, 240))
                frame_placeholder.image(small_frame, channels="BGR", use_container_width=True)

                current_time = time.time()
                if current_time - st.session_state.last_prediction_time > PREDICTION_INTERVAL:
                    st.session_state.last_prediction_time = current_time
                    _, img_jpg = cv2.imencode('.jpg', cv2.resize(frame, (128, 128)))

                    files = {"file": ("frame.jpg", img_jpg.tobytes(), "image/jpeg")}
                    try:
                        resp = requests.post(f"{API_URL}/predict_frame", files=files, timeout=5)
                        if resp.ok:
                            j = resp.json()
                            conf = j.get('confidence', 0) or 0
                            with results_placeholder.container():
                                st.success(f"**Prediction: {j['label']}** (Confidence: {conf:.2f})")
                                st.info(f"**Meaning:** {j['meaning']}")

                                # 🧩 Optional: Control Repetition (speak only when mudra changes)
                                if "last_label" not in st.session_state:
                                    st.session_state.last_label = ""

                                if st.session_state.last_label != j['label']:
                                    st.session_state.last_label = j['label']

                                    # ---- TEXT TO SPEECH ----
                                    try:
                                        tts = gTTS(text=j['meaning'], lang='en')
                                        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
                                            tts.save(tmp_file.name)
                                            with open(tmp_file.name, "rb") as audio_file:
                                                audio_bytes = audio_file.read()
                                            b64_audio = base64.b64encode(audio_bytes).decode()
                                            st.markdown(
                                                f"""
                                                <audio controls autoplay>
                                                    <source src="data:audio/mp3;base64,{b64_audio}" type="audio/mp3">
                                                </audio>
                                                """,
                                                unsafe_allow_html=True,
                                            )
                                    except Exception as e:
                                        st.warning("Could not generate speech for this meaning.")
                                        print(e)

                        else:
                            with results_placeholder.container():
                                st.error(f"Prediction failed. Status {resp.status_code}.")
                    except requests.exceptions.RequestException as e:
                        print(e)
                        with results_placeholder.container():
                            st.error("Connection to API failed.")
                        st.session_state.run_webcam = False

            cap.release()
            frame_placeholder.empty()
            results_placeholder.empty()
            st.info("Webcam stopped.")

with tab2:
    st.header("Upload a Video for Analysis")
    vid = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi"])
    sample_rate = st.slider("Frames per second to sample", 0.5, 5.0, 1.0, 0.5)

    if vid and st.button("Analyze Video"):
        with st.spinner("Uploading and analyzing..."):
            try:
                files = {"file": (vid.name, vid.getvalue(), "video/mp4")}
                resp = requests.post(f"{API_URL}/predict_video", files=files, data={"fps_sample": sample_rate}, timeout=300)
                if resp.ok:
                    out = resp.json()
                    st.write("Predicted Timeline (Sampled Frames):")
                    st.dataframe(out.get("timeline", []))
                else:
                    st.error(f"Server error: {resp.status_code}")
            except requests.exceptions.RequestException as e:
                print(e)
                st.error("Connection to API failed.")

with tab3:
    st.header("Mudra Meanings")
    try:
        with st.spinner("Fetching meanings..."):
            resp = requests.get(f"{API_URL}/meanings", timeout=10)
            if resp.ok:
                st.json(resp.json())
            else:
                st.error(f"Could not fetch meanings. Status {resp.status_code}.")
    except requests.exceptions.RequestException as e:
        print(e)
        st.error("Connection to API failed.")
