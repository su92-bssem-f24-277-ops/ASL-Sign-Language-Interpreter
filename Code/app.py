"""
ASL Sign Language Interpreter - Single Page Professional UI
Clean, simple design that fits in one screen - no scrolling needed
"""
import streamlit as st
import cv2
import numpy as np
from keras.models import load_model
import pickle
from collections import deque, Counter
import time
import os
import warnings

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
import logging
logging.getLogger('asyncio').setLevel(logging.ERROR)

# Page config
st.set_page_config(
    page_title="ASL Interpreter",
    page_icon="👋",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional CSS - Simple, clean, no AI look
st.markdown("""
<style>
    /* Clean professional styling */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Remove scrolling */
    .main {
        background: #f8f9fa;
        padding: 1.5rem 2rem;
        overflow: hidden;
        height: 100vh;
    }
    
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 100% !important;
    }
    
    /* Header */
    .header {
        background: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    
    .header h1 {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1a1a1a;
        margin: 0;
        display: inline-block;
    }
    
    .status-badge {
        display: inline-block;
        background: #10b981;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-left: 1rem;
    }
    
    /* Cards */
    .card {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        height: 100%;
    }
    
    .card-title {
        font-size: 0.875rem;
        font-weight: 600;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.75rem;
    }
    
    /* Camera container */
    .camera-box {
        border-radius: 8px;
        overflow: hidden;
        background: #000;
        aspect-ratio: 4/3;
    }
    
    /* Buttons - Simple colors, hover effect */
    .stButton>button {
        background: #3b82f6;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        font-size: 0.875rem;
        transition: background 0.2s;
        width: 100%;
    }
    
    .stButton>button:hover {
        background: #2563eb;
    }
    
    .stButton>button:active {
        background: #1d4ed8;
    }
    
    /* Prediction items */
    .pred-item {
        display: flex;
        justify-content: space-between;
        padding: 0.5rem 0.75rem;
        background: #f9fafb;
        border-radius: 6px;
        margin: 0.25rem 0;
    }
    
    .pred-item.top {
        background: #dbeafe;
        font-weight: 600;
    }
    
    .pred-letter {
        font-size: 1.25rem;
        color: #1a1a1a;
    }
    
    .pred-conf {
        color: #6b7280;
        font-size: 0.875rem;
    }
    
    /* Word display */
    .word-box {
        background: #3b82f6;
        color: white;
        border-radius: 8px;
        padding: 1.25rem;
        text-align: center;
        font-size: 1.75rem;
        font-weight: 600;
        min-height: 70px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    
    /* Stats */
    .stat-item {
        text-align: center;
        padding: 0.75rem;
        background: #f9fafb;
        border-radius: 8px;
    }
    
    .stat-value {
        font-size: 1.5rem;
        font-weight: 600;
        color: #3b82f6;
    }
    
    .stat-label {
        font-size: 0.75rem;
        color: #6b7280;
        margin-top: 0.25rem;
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background-color: #3b82f6;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display:none;}
    header {visibility: hidden;}
    
    /* Remove extra padding */
    .element-container {
        margin-bottom: 0.5rem !important;
    }
    
    /* Compact spacing */
    .row-widget {
        margin-bottom: 0.5rem !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'word' not in st.session_state:
    st.session_state.word = ""
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = deque(maxlen=20)
if 'last_add_time' not in st.session_state:
    st.session_state.last_add_time = 0

# Load model - with progress
@st.cache_resource(show_spinner="Loading model...")
def load_asl_model():
    try:
        model = load_model('cnn_model_kaggle_best.h5', compile=False)
        model.predict(np.zeros((1, 50, 50, 1)), verbose=0)
        with open("label_map.pkl", "rb") as f:
            label_map = pickle.load(f)
        index_to_class = {v: k for k, v in label_map.items()}
        return model, index_to_class, True
    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None, None, False

def preprocess_frame(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (50, 50), interpolation=cv2.INTER_AREA)
    normalized = resized.astype('float32') / 255.0
    return np.reshape(normalized, (1, 50, 50, 1))

# Header
st.markdown("""
<div class="header">
    <h1>👋 ASL Sign Language Interpreter</h1>
    <span class="status-badge">● READY</span>
</div>
""", unsafe_allow_html=True)

# Load model
model, index_to_class, model_status = load_asl_model()

if not model_status:
    st.error("Model not found")
    st.stop()

# Main layout - Single page, no scroll
col1, col2 = st.columns([2.5, 1.5], gap="medium")

with col1:
    # Camera section
    st.markdown('<div class="card"><div class="card-title">Camera Feed</div>', unsafe_allow_html=True)
    
    camera_placeholder = st.empty()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Controls
    col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
    with col_btn1:
        if st.button("▶ Start", key="start"):
            st.session_state.camera_active = True
            st.rerun()
    with col_btn2:
        if st.button("⏸ Pause", key="stop"):
            st.session_state.camera_active = False
            st.rerun()
    with col_btn3:
        if st.button("🗑 Clear", key="clear"):
            st.session_state.word = ""
            st.session_state.prediction_history.clear()
            st.rerun()
    with col_btn4:
        if st.button("␣ Space", key="space"):
            st.session_state.word += " "
            st.rerun()

with col2:
    # Word display
    st.markdown('<div class="card"><div class="card-title">Detected Text</div>', unsafe_allow_html=True)
    word_text = st.session_state.word if st.session_state.word else "..."
    st.markdown(f'<div class="word-box">{word_text}</div></div>', unsafe_allow_html=True)
    
    # Predictions
    st.markdown('<div class="card"><div class="card-title">Predictions</div>', unsafe_allow_html=True)
    predictions_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Stats
    st.markdown('<div class="card"><div class="card-title">Statistics</div>', unsafe_allow_html=True)
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.markdown(f"""<div class="stat-item">
            <div class="stat-value">{len(st.session_state.word)}</div>
            <div class="stat-label">CHARS</div>
        </div>""", unsafe_allow_html=True)
    with col_s2:
        buffer = len(st.session_state.prediction_history)
        st.markdown(f"""<div class="stat-item">
            <div class="stat-value">{buffer}</div>
            <div class="stat-label">BUFFER</div>
        </div>""", unsafe_allow_html=True)
    with col_s3:
        status = "ON" if st.session_state.camera_active else "OFF"
        st.markdown(f"""<div class="stat-item">
            <div class="stat-value">{'●' if st.session_state.camera_active else '○'}</div>
            <div class="stat-label">{status}</div>
        </div>""", unsafe_allow_html=True)
    
    stability_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

# Camera loop
if st.session_state.camera_active:
    try:
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DirectShow for Windows
    except:
        cam = cv2.VideoCapture(0)
    
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    
    if not cam.read()[0]:
        st.error("Cannot access camera")
        st.stop()
    
    x, y, w, h = 170, 90, 300, 300
    frame_count = 0
    current_top5 = []
    stability_pct = 0
    process_rate = 12
    confidence_threshold = 25
    stability_threshold = 70
    
    while st.session_state.camera_active:
        ret, frame = cam.read()
        if not ret:
            cam.grab()  # Try to grab next frame
            time.sleep(0.01)
            continue
        
        frame = cv2.flip(frame, 1)
        frame_count += 1
        
        roi = frame[y:y+h, x:x+w].copy()
        
        if frame_count % process_rate == 0:
            processed = preprocess_frame(roi)
            pred = model.predict(processed, verbose=0)
            pred_array = pred[0]
            
            top_indices = pred_array.argsort()[-5:][::-1]
            current_top5 = [(index_to_class.get(idx, "?"), pred_array[idx] * 100) 
                           for idx in top_indices]
            
            best_letter, best_conf = current_top5[0]
            
            if best_conf > confidence_threshold:
                st.session_state.prediction_history.append(best_letter)
        
        if len(st.session_state.prediction_history) >= 15:
            counts = Counter(st.session_state.prediction_history)
            most_common, count = counts.most_common(1)[0]
            stability_pct = (count / len(st.session_state.prediction_history)) * 100
            
            if stability_pct > stability_threshold:
                curr_time = time.time()
                if curr_time - st.session_state.last_add_time > 2.0:
                    if most_common not in ["nothing", "del", "space"]:
                        st.session_state.word += most_common
                        st.session_state.last_add_time = curr_time
                        st.session_state.prediction_history.clear()
                    elif most_common == "del" and st.session_state.word:
                        st.session_state.word = st.session_state.word[:-1]
                        st.session_state.last_add_time = curr_time
                        st.session_state.prediction_history.clear()
        
        # Draw frame
        cv2.rectangle(frame, (x, y), (x+w, y+h), (59, 130, 246), 3)
        cv2.putText(frame, "Position hand here", (x+45, y-15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (59, 130, 246), 2)
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        camera_placeholder.image(frame_rgb, channels="RGB", width="stretch")
        
        # Update predictions
        with predictions_placeholder.container():
            for i, (letter, conf) in enumerate(current_top5[:5]):
                if i == 0:
                    st.markdown(f"""<div class="pred-item top">
                        <span class="pred-letter">{letter}</span>
                        <span class="pred-conf">{conf:.1f}%</span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="pred-item">
                        <span>{letter}</span>
                        <span class="pred-conf">{conf:.1f}%</span>
                    </div>""", unsafe_allow_html=True)
        
        # Update stability
        stability_placeholder.progress(int(stability_pct) / 100, text=f"Stability: {stability_pct:.0f}%")
        
        time.sleep(0.03)
        
        if not st.session_state.camera_active:
            break
    
    try:
        cam.release()
        cv2.destroyAllWindows()
    except:
        pass
else:
    camera_placeholder.info("📷 Camera is off. Click 'Start' to begin.")
    
    with predictions_placeholder.container():
        st.markdown('<div class="pred-item"><span>Waiting...</span><span class="pred-conf">0%</span></div>', unsafe_allow_html=True)
    
    stability_placeholder.progress(0, text="Waiting for camera...")
