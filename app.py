"""
DEEPFAKE DETECTION - STREAMLIT APPLICATION
==========================================
Web UI for single & batch image deepfake detection.

Quick start:
  pip install -U streamlit tensorflow pillow numpy pandas plotly
  streamlit run app.py
"""

import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image

# --- EfficientNet preprocessing (matches training) ---
try:
    from tensorflow.keras.applications.efficientnet import preprocess_input
except Exception:
    # Fallback (shouldn't happen if TF >= 2.9)
    def preprocess_input(x):  # identity
        return x

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="AI Deepfake Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================
# CSS (light polish)
# ============================================

st.markdown("""
<style>
    .main { padding: 1.25rem 1rem 3rem; }
    .header {
        background: radial-gradient(1000px 400px at 10% -10%, #8da4ff 0%, #6f76ff 30%, #7847b8 60%, #2c2c54 100%);
        border-radius: 16px;
        padding: 28px 22px;
        color: #fff;
        box-shadow: 0 10px 25px rgba(0,0,0,.25);
        margin-bottom: 1rem;
    }
    .header h1 {
        margin: 0; font-weight: 800; letter-spacing: .3px; font-size: 2.1rem;
    }
    .sub { opacity: .9; margin-top: .25rem; font-size: .98rem; }
    .card {
        padding: 1rem 1.25rem; border-radius: 12px; background: #fff; box-shadow: 0 4px 14px rgba(0,0,0,.08);
    }
    .result-card { padding: 1.25rem; border-radius: 12px; margin-top: .75rem; color: #1b1f24; }
    .real { background: linear-gradient(120deg, #d7f7e5, #e0f7ff); border-left: 6px solid #12b886; }
    .fake { background: linear-gradient(120deg, #ffe1e6, #fff3d6); border-left: 6px solid #ff6b6b; }
    .result-title { font-size: 1.3rem; font-weight: 800; margin-bottom: .25rem; }
    .confidence { font-weight: 600; opacity: .9; }
    .stat { text-align:center; padding:.9rem; border-radius:10px; background:#fff; box-shadow:0 2px 10px rgba(0,0,0,.06); }
    .stat .n { font-size: 1.6rem; font-weight: 800; color: #4c5fff; }
    .stat .l { font-size:.9rem; opacity:.7; margin-top:.25rem; }
    .info { background:#eef6ff; border-left:4px solid #2b7fff; padding:.9rem 1rem; border-radius:8px; }
    .warn { background:#fff7e6; border-left:4px solid #ffb020; padding:.9rem 1rem; border-radius:8px; }
    .ok   { background:#e8fbef; border-left:4px solid #17c964; padding:.9rem 1rem; border-radius:8px; }
    #MainMenu, footer {visibility: hidden;}
    .stButton>button {
        width:100%; font-weight:700; border-radius:10px;
        background:linear-gradient(135deg,#667eea,#764ba2); border:0; color:#fff;
        padding:.7rem 1.2rem;
        box-shadow: 0 6px 16px rgba(102,126,234,.35);
        transition: all .15s ease;
    }
    .stButton>button:hover { transform: translateY(-2px); }
</style>
""", unsafe_allow_html=True)

# ============================================
# CONFIG
# ============================================

class Config:
    MODEL_PATHS = [
        "models/deepfake_detector.keras",  # native Keras (preferred)
        "deepfake_detector.keras",
        "models/deepfake_detector.h5",     # legacy fallback
        "deepfake_detector.h5",
    ]
    METADATA_PATH = "model_metadata.json"
    IMG_SIZE = (224, 224)
    DEFAULT_THRESHOLD = 0.5    # will be overridden by metadata if available

# ============================================
# UTILS
# ============================================

def detect_architecture(model) -> str:
    # Best effort: look at base layer name
    try:
        name = model.layers[0].name.lower()
        if "efficientnet" in name:
            return "EfficientNetB4"
        if "mobilenet" in name:
            return "MobileNetV2"
    except Exception:
        pass
    # Fallback to model name
    return getattr(model, "name", "Unknown")

def model_param_count(model) -> int:
    try:
        return model.count_params()
    except Exception:
        return 0

def preprocess_image(image: Image.Image, target_size) -> np.ndarray:
    """Match training: RGB → resize → preprocess_input (no /255)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    x = np.array(image).astype("float32")  # [0..255]
    x = np.expand_dims(x, axis=0)          # NHWC
    x = preprocess_input(x)                # EfficientNet normalization
    return x

def preprocess_batch(images, target_size) -> np.ndarray:
    arrs = []
    for img in images:
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize(target_size)
        x = np.array(img).astype("float32")
        arrs.append(x)
    x = np.stack(arrs, axis=0)             # NHWC
    x = preprocess_input(x)
    return x

# ============================================
# MODEL LOADING
# ============================================

@st.cache_resource(show_spinner=True)
def load_model_and_metadata():
    model, used_path, err = None, None, None
    for p in Config.MODEL_PATHS:
        if not os.path.exists(p):
            continue
        try:
            model = keras.models.load_model(p)
            used_path = p
            break
        except Exception as e:
            err = e

    if model is None:
        st.error(f"❌ Could not load model. Last error: {err}")
        st.info("Make sure a .keras (preferred) or .h5 model exists in ./models or current dir.")
        return None, {}, None

    # Metadata (optional)
    meta = {}
    if os.path.exists(Config.METADATA_PATH):
        try:
            with open(Config.METADATA_PATH, "r") as f:
                meta = json.load(f) or {}
        except Exception:
            pass

    return model, meta, used_path

# ============================================
# PREDICTION
# ============================================

def infer_threshold(meta: dict) -> float:
    # Prefer decision_threshold from training (val-optimized)
    thr = float(meta.get("decision_threshold", Config.DEFAULT_THRESHOLD))
    return min(max(thr, 0.0), 1.0)

def predict_single(model, image: Image.Image, target_size, threshold: float):
    x = preprocess_image(image, target_size)
    prob_fake = float(model.predict(x, verbose=0)[0][0])
    is_fake = prob_fake >= threshold
    confidence = prob_fake if is_fake else (1.0 - prob_fake)
    return {
        "label": "FAKE" if is_fake else "REAL",
        "confidence": confidence,
        "raw_score": prob_fake,
    }

def predict_batch(model, images_w_names, target_size, threshold: float):
    images = [img for (img, _) in images_w_names]
    names  = [nm  for (_, nm) in images_w_names]
    x = preprocess_batch(images, target_size)
    probs = model.predict(x, verbose=0).ravel().tolist()

    results = []
    for prob_fake, nm in zip(probs, names):
        is_fake = prob_fake >= threshold
        confidence = prob_fake if is_fake else (1.0 - prob_fake)
        results.append({
            "filename": nm,
            "label": "FAKE" if is_fake else "REAL",
            "confidence": confidence,
            "raw_score": prob_fake,
        })
    return results

# ============================================
# UI HELPERS
# ============================================

def header():
    st.markdown("""
    <div class="header">
        <h1>🔍 AI Deepfake Detector</h1>
        <div class="sub">EfficientNetB4-based CNN • Validation-optimized threshold • Single & Batch analysis</div>
    </div>
    """, unsafe_allow_html=True)

def model_info(model, meta, used_path, current_thr, img_size):
    arch_meta = meta.get("architecture")
    arch_guess = detect_architecture(model)
    arch = arch_meta if arch_meta else arch_guess

    # sync Config.IMG_SIZE if metadata provided
    in_size = tuple(meta.get("input_size", img_size))
    params = model_param_count(model)

    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        mode = st.radio("Detection Mode", ["Single Image", "Batch Upload"], index=0)

        st.markdown("---")
        st.markdown("## 🧠 Model")
        st.markdown(
            f"""
            <div class="card">
                <div><b>Path:</b> <code>{used_path}</code></div>
                <div><b>Architecture:</b> {arch}</div>
                <div><b>Input Size:</b> {in_size[0]}×{in_size[1]}</div>
                <div><b>Params:</b> {params:,}</div>
                <div><b>Decision Threshold:</b> {current_thr:.2f}</div>
            </div>
            """, unsafe_allow_html=True
        )
        st.caption("Architecture/threshold are inferred from training metadata when available.")

        st.markdown("---")
        with st.expander("💡 Tips for Best Results"):
            st.markdown(
                "- Use clear, well-lit images\n"
                "- Face visible and centered\n"
                "- Higher resolution improves accuracy\n"
                "- Avoid heavily compressed images"
            )

        # Added credit line in sidebar
        st.markdown("---")
        st.markdown("**Developed by:** Afifah")

    return mode, in_size

def result_card(image: Image.Image, result: dict, threshold: float):
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(image, caption="Uploaded Image", use_container_width=True)
    with c2:
        css = "real" if result["label"] == "REAL" else "fake"
        icon = "✅" if css == "real" else "⚠️"
        title = "REAL IMAGE" if css == "real" else "POTENTIAL DEEPFAKE"
        st.markdown(
            f"""
            <div class="result-card {css}">
              <div class="result-title">{icon} {title}</div>
              <div class="confidence">Confidence: {result['confidence']*100:.2f}%</div>
              <div style="margin-top:.5rem;opacity:.85;">
                {'Looks authentic.' if css=='real' else 'Model detected manipulation patterns. Please verify source.'}
              </div>
            </div>
            """, unsafe_allow_html=True
        )
        st.markdown("##### Technical")
        m1, m2 = st.columns(2)
        with m1: st.metric("Raw Fake Probability", f"{result['raw_score']:.4f}")
        with m2: st.metric("Decision Threshold", f"{threshold:.2f}")

def batch_table(results):
    st.markdown("### 📈 Batch Summary")
    total = len(results)
    fake_count = sum(r["label"] == "FAKE" for r in results)
    real_count = total - fake_count
    avg_conf = float(np.mean([r["confidence"] for r in results])) if total else 0.0

    a, b, c, d = st.columns(4)
    with a: st.markdown(f'<div class="stat"><div class="n">{total}</div><div class="l">Total Images</div></div>', unsafe_allow_html=True)
    with b: st.markdown(f'<div class="stat"><div class="n" style="color:#12b886">{real_count}</div><div class="l">Real</div></div>', unsafe_allow_html=True)
    with c: st.markdown(f'<div class="stat"><div class="n" style="color:#ff6b6b">{fake_count}</div><div class="l">Fake</div></div>', unsafe_allow_html=True)
    with d: st.markdown(f'<div class="stat"><div class="n">{avg_conf*100:.1f}%</div><div class="l">Avg Confidence</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📋 Detailed Results")

    df = pd.DataFrame([{
        "Filename": r["filename"],
        "Prediction": r["label"],
        "Confidence": f"{r['confidence']*100:.2f}%",
        "Raw Fake Prob": f"{r['raw_score']:.4f}",
    } for r in results])

    # simple color map
    def _style(s):
        return [("background-color", "#eafaf1; color:#14532d") if v == "REAL" else ("background-color", "#fdecec; color:#7f1d1d") for v in s]

    if not df.empty:
        styled = df.style.apply(_style, subset=["Prediction"])
        st.dataframe(styled, use_container_width=True)
        st.download_button("📥 Download CSV", df.to_csv(index=False), "deepfake_detection_results.csv", "text/csv")

    st.markdown("---")
    try:
        import plotly.graph_objects as go
        fig = go.Figure(data=[go.Pie(labels=["Real", "Fake"], values=[real_count, fake_count], hole=0.42)])
        fig.update_traces(textinfo="label+percent", hovertemplate="%{label}: %{value}<extra></extra>")
        fig.update_layout(title="Real vs Fake Distribution", height=360)
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        pass

    if fake_count > 0:
        st.markdown('<div class="warn">⚠️ Deepfakes detected. Please verify suspicious images.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="ok">✅ No deepfakes detected in this batch.</div>', unsafe_allow_html=True)

# ============================================
# MAIN
# ============================================

def main():
    header()

    model, meta, used_path = load_model_and_metadata()
    if model is None:
        st.stop()

    # Threshold & input size from training metadata (if present)
    threshold = infer_threshold(meta)
    img_size = tuple(meta.get("input_size", Config.IMG_SIZE))

    # Sidebar info + mode
    mode, img_size = model_info(model, meta, used_path, threshold, img_size)

    # Main panels
    if mode == "Single Image":
        st.markdown("### 📤 Upload Image")
        st.markdown('<div class="info">Single image mode: upload an image to check if it is real or deepfake.</div>', unsafe_allow_html=True)

        file = st.file_uploader("Choose an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if file is not None:
            try:
                img = Image.open(file)
                c1, c2, c3 = st.columns(3)
                with c1: st.metric("Format", img.format if img.format else "N/A")
                with c2: st.metric("Size", f"{img.size[0]}×{img.size[1]}")
                with c3: st.metric("Mode", img.mode)

                st.markdown("---")
                if st.button("🔍 Analyze Image"):
                    with st.spinner("Analyzing..."):
                        res = predict_single(model, img, img_size, threshold)
                    st.markdown("## 🎯 Result")
                    result_card(img, res, threshold)
                    if res["label"] == "FAKE":
                        st.markdown('<div class="warn" style="margin-top:.75rem;">⚠️ This image appears manipulated. Consider verifying the source.</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error: {e}")

    else:
        st.markdown("### 📤 Upload Multiple Images")
        st.markdown('<div class="info">Batch mode: analyze several images at once.</div>', unsafe_allow_html=True)

        files = st.file_uploader("Choose images (JPG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if files:
            st.success(f"✅ {len(files)} image(s) uploaded")
            if st.checkbox("👁️ Show previews (first 8)"):
                cols = st.columns(4)
                for i, f in enumerate(files[:8]):
                    with cols[i % 4]:
                        try:
                            st.image(Image.open(f), caption=f.name, use_container_width=True)
                        except Exception:
                            pass
                if len(files) > 8:
                    st.caption(f"Showing 8 of {len(files)}")

            st.markdown("---")
            if st.button("🔍 Analyze All"):
                with st.spinner(f"Analyzing {len(files)} images..."):
                    imgs = []
                    for f in files:
                        try:
                            imgs.append((Image.open(f), f.name))
                        except Exception:
                            pass
                    results = predict_batch(model, imgs, img_size, threshold)
                st.markdown("## 🎯 Batch Results")
                batch_table(results)

    st.markdown("---")
    # Centered footer credit
    st.markdown('<div style="text-align:center; opacity:.75; font-weight:600;">Developed by Afifah</div>', unsafe_allow_html=True)
    st.caption("🔒 Your images are processed locally and are not stored.")

if __name__ == "__main__":
    main()
