"""
Handwritten Digit Recognition — Streamlit Application
Author: Nasir Jawed | MCA Portfolio Project
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Project root on path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessor import preprocess_uploaded_image

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.1rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-digit {
        font-size: 5rem;
        font-weight: 900;
        line-height: 1;
    }
    .prediction-label {
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #dee2e6;
    }
    .stProgress .st-bo { background-color: #667eea; }
</style>
""", unsafe_allow_html=True)

# ── Model loading (cached) ────────────────────────────────────────────────────
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, "notebooks")


@st.cache_resource(show_spinner="Loading KNN model...")
def load_knn_model():
    import joblib
    path = os.path.join(MODELS_DIR, "knn_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_resource(show_spinner="Loading Random Forest model...")
def load_rf_model():
    import joblib
    path = os.path.join(MODELS_DIR, "rf_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_resource(show_spinner="Loading CNN model...")
def load_cnn_model():
    import tensorflow as tf
    path = os.path.join(MODELS_DIR, "cnn_model.keras")
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)


@st.cache_data
def load_metrics():
    path = os.path.join(MODELS_DIR, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✍️ Digit Recognition")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🔍 Digit Recognition", "📊 Model Comparison", "ℹ️ About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**MCA Portfolio Project**")
    st.markdown("👨‍💻 Nasir Jawed")
    st.markdown("📌 MNIST Dataset | 3 Models")

# ═══════════════════════════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown('<div class="main-title">✍️ Handwritten Digit Recognition</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Recognising digits 0–9 using KNN, Random Forest, and CNN</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Images", "60,000")
    with col2:
        st.metric("Testing Images", "10,000")
    with col3:
        st.metric("Digit Classes", "10 (0–9)")

    st.markdown("---")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("### 📌 Project Overview")
        st.markdown("""
        This application demonstrates **handwritten digit recognition** using three
        machine learning approaches trained on the MNIST benchmark dataset:

        | Model | Type | Strength |
        |-------|------|----------|
        | 🔵 K-Nearest Neighbours | Instance-based | Simple & interpretable |
        | 🌲 Random Forest | Ensemble | Robust & fast inference |
        | 🧠 CNN | Deep Learning | Highest accuracy |

        **You can:**
        - Upload a photo of a handwritten digit
        - Draw a digit on the interactive canvas
        - See predictions from all three models
        - Compare model accuracy, precision, recall & F1
        """)

    with col_right:
        st.markdown("### 🛠️ Technology Stack")
        tech_data = {
            "Library": ["TensorFlow/Keras", "Scikit-learn", "Streamlit", "OpenCV", "NumPy", "Pandas", "Matplotlib", "Seaborn"],
            "Purpose": ["CNN training & inference", "KNN & RF classifiers", "Web application", "Image preprocessing", "Numerical computing", "Data analysis", "Visualisation", "Statistical plots"]
        }
        st.dataframe(pd.DataFrame(tech_data), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 📊 MNIST Dataset at a Glance")
    img_path = os.path.join(NOTEBOOKS_DIR, "sample_digits.png")
    dist_path = os.path.join(NOTEBOOKS_DIR, "class_distribution.png")

    if os.path.exists(img_path):
        col1, col2 = st.columns(2)
        with col1:
            st.image(img_path, caption="Sample MNIST digits (5 per class)", use_container_width=True)
        with col2:
            if os.path.exists(dist_path):
                st.image(dist_path, caption="Class distribution: train & test", use_container_width=True)
    else:
        st.info("📌 Run `python train_all.py` to generate EDA plots.")

# ═══════════════════════════════════════════════════════════════
# PAGE: DIGIT RECOGNITION
# ═══════════════════════════════════════════════════════════════
elif page == "🔍 Digit Recognition":
    st.markdown("## 🔍 Digit Recognition")
    st.markdown("Upload an image or draw a digit, then click **Predict**.")

    # Load models
    knn_model = load_knn_model()
    rf_model = load_rf_model()
    cnn_model = load_cnn_model()

    models_ready = knn_model is not None and rf_model is not None and cnn_model is not None
    if not models_ready:
        st.warning("⚠️ One or more models are not trained yet. Run `python train_all.py` first.")
        missing = []
        if knn_model is None: missing.append("KNN")
        if rf_model is None: missing.append("Random Forest")
        if cnn_model is None: missing.append("CNN")
        st.error(f"Missing: {', '.join(missing)}")

    tab1, tab2 = st.tabs(["📁 Upload Image", "✏️ Draw Digit"])

    # ── Tab 1: Upload Image ───────────────────────────────────────────────────
    with tab1:
        col1, col2 = st.columns([1, 1])
        with col1:
            uploaded_file = st.file_uploader(
                "Upload a handwritten digit image",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
                help="Upload a clear image of a single handwritten digit (0-9)"
            )

            if uploaded_file:
                pil_img = Image.open(uploaded_file)
                st.image(pil_img, caption="Uploaded Image", width=200)

                select_model = st.selectbox(
                    "Select model for prediction",
                    ["CNN (Recommended)", "KNN", "Random Forest", "All Models"],
                    key="upload_model"
                )

                if st.button("🔮 Predict Digit", key="predict_upload", type="primary"):
                    if models_ready:
                        with st.spinner("Processing image..."):
                            img_flat, img_cnn, img_norm = preprocess_uploaded_image(pil_img)

                        with col2:
                            st.markdown("### Preprocessed Image (28×28)")
                            fig, ax = plt.subplots(figsize=(3, 3))
                            ax.imshow(img_norm, cmap='gray')
                            ax.axis('off')
                            ax.set_title("MNIST Format", fontsize=10)
                            st.pyplot(fig)
                            plt.close()

                            if select_model == "CNN (Recommended)":
                                proba = cnn_model.predict(img_cnn, verbose=0)[0]
                                pred = int(np.argmax(proba))
                                probas = {"CNN": proba.tolist()}
                            elif select_model == "KNN":
                                pred = int(knn_model.predict(img_flat)[0])
                                proba = knn_model.predict_proba(img_flat)[0]
                                probas = {"KNN": proba.tolist()}
                            elif select_model == "Random Forest":
                                pred = int(rf_model.predict(img_flat)[0])
                                proba = rf_model.predict_proba(img_flat)[0]
                                probas = {"Random Forest": proba.tolist()}
                            else:
                                # All models
                                cnn_proba = cnn_model.predict(img_cnn, verbose=0)[0]
                                pred = int(np.argmax(cnn_proba))
                                proba = cnn_proba
                                probas = {
                                    "CNN": cnn_proba.tolist(),
                                    "KNN": knn_model.predict_proba(img_flat)[0].tolist(),
                                    "Random Forest": rf_model.predict_proba(img_flat)[0].tolist(),
                                }

                            # Display prediction
                            st.markdown(f"""
                            <div class="prediction-box">
                                <div class="prediction-digit">{pred}</div>
                                <div class="prediction-label">Predicted Digit</div>
                                <div style="margin-top: 0.5rem; font-size: 1rem;">
                                    Confidence: {max(proba)*100:.1f}%
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            st.markdown("### 📊 Probability Distribution")
                            for model_name, model_proba in probas.items():
                                st.markdown(f"**{model_name}**")
                                proba_df = pd.DataFrame({
                                    "Digit": list(range(10)),
                                    "Probability": model_proba
                                })
                                st.bar_chart(proba_df.set_index("Digit"), use_container_width=True)
                    else:
                        st.error("Models not loaded. Please train them first.")

    # ── Tab 2: Draw Digit ─────────────────────────────────────────────────────
    with tab2:
        try:
            from streamlit_drawable_canvas import st_canvas

            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown("**Draw a digit below (white on black, like MNIST):**")
                canvas_result = st_canvas(
                    fill_color="white",
                    stroke_width=18,
                    stroke_color="white",
                    background_color="#000000",
                    height=280,
                    width=280,
                    drawing_mode="freedraw",
                    return_image_data=True,
                    key="canvas",
                )

                draw_model = st.selectbox(
                    "Select model",
                    ["CNN (Recommended)", "KNN", "Random Forest", "All Models"],
                    key="draw_model"
                )

                if st.button("🔮 Predict Drawn Digit", key="predict_draw", type="primary"):
                    if canvas_result.image_data is not None and models_ready:
                        with col2:
                            canvas_array = canvas_result.image_data.astype(np.uint8)
                            pil_canvas = Image.fromarray(canvas_array)
                            img_flat, img_cnn, img_norm = preprocess_uploaded_image(pil_canvas)

                            st.markdown("### Preprocessed (28×28)")
                            fig, ax = plt.subplots(figsize=(3, 3))
                            ax.imshow(img_norm, cmap='gray')
                            ax.axis('off')
                            st.pyplot(fig)
                            plt.close()

                            if draw_model == "CNN (Recommended)":
                                proba = cnn_model.predict(img_cnn, verbose=0)[0]
                                pred = int(np.argmax(proba))
                                probas = {"CNN": proba.tolist()}
                            elif draw_model == "KNN":
                                pred = int(knn_model.predict(img_flat)[0])
                                proba = knn_model.predict_proba(img_flat)[0]
                                probas = {"KNN": proba.tolist()}
                            elif draw_model == "Random Forest":
                                pred = int(rf_model.predict(img_flat)[0])
                                proba = rf_model.predict_proba(img_flat)[0]
                                probas = {"Random Forest": proba.tolist()}
                            else:
                                cnn_proba = cnn_model.predict(img_cnn, verbose=0)[0]
                                pred = int(np.argmax(cnn_proba))
                                proba = cnn_proba
                                probas = {
                                    "CNN": cnn_proba.tolist(),
                                    "KNN": knn_model.predict_proba(img_flat)[0].tolist(),
                                    "Random Forest": rf_model.predict_proba(img_flat)[0].tolist(),
                                }

                            st.markdown(f"""
                            <div class="prediction-box">
                                <div class="prediction-digit">{pred}</div>
                                <div class="prediction-label">Predicted Digit</div>
                                <div style="margin-top: 0.5rem; font-size: 1rem;">
                                    Confidence: {max(proba)*100:.1f}%
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            st.markdown("### 📊 Probability Distribution")
                            for model_name, model_proba in probas.items():
                                st.markdown(f"**{model_name}**")
                                proba_df = pd.DataFrame({
                                    "Digit": list(range(10)),
                                    "Probability": model_proba
                                })
                                st.bar_chart(proba_df.set_index("Digit"), use_container_width=True)
                    elif canvas_result.image_data is None:
                        st.warning("Please draw a digit first.")
                    else:
                        st.error("Models not loaded. Please train them first.")
        except ImportError:
            st.error("streamlit-drawable-canvas not installed. Run: pip install streamlit-drawable-canvas")

# ═══════════════════════════════════════════════════════════════
# PAGE: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════
elif page == "📊 Model Comparison":
    st.markdown("## 📊 Model Comparison")
    metrics = load_metrics()

    if metrics is None:
        st.warning("No metrics found. Please run `python train_all.py` first.")
    else:
        # ── Summary table ──────────────────────────────────────────────────────
        st.markdown("### 🏆 Performance Summary")
        rows = []
        for m in metrics.get("models", []):
            rows.append({
                "Model": m["model_name"],
                "Accuracy": f"{m['accuracy']*100:.2f}%",
                "Precision": f"{m['precision']*100:.2f}%",
                "Recall": f"{m['recall']*100:.2f}%",
                "F1-Score": f"{m['f1_score']*100:.2f}%",
            })
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

        # ── Bar chart comparison ───────────────────────────────────────────────
        st.markdown("### 📈 Accuracy Comparison")
        if rows:
            acc_data = {r["Model"]: float(r["Accuracy"].strip("%")) for r in rows}
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = ['#4c72b0', '#55a868', '#c44e52']
            bars = ax.bar(acc_data.keys(), acc_data.values(), color=colors[:len(acc_data)], edgecolor='black')
            ax.set_ylabel("Accuracy (%)", fontsize=12)
            ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight='bold')
            ax.set_ylim(80, 100)
            for bar, (name, val) in zip(bars, acc_data.items()):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                        f"{val:.2f}%", ha='center', va='bottom', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # ── Confusion matrices ─────────────────────────────────────────────────
        st.markdown("### 🔢 Confusion Matrices")
        cm_files = {
            "KNN": os.path.join(NOTEBOOKS_DIR, "confusion_matrix_knn.png"),
            "Random Forest": os.path.join(NOTEBOOKS_DIR, "confusion_matrix_random_forest.png"),
            "CNN": os.path.join(NOTEBOOKS_DIR, "confusion_matrix_cnn.png"),
        }
        cols = st.columns(3)
        for col, (name, path) in zip(cols, cm_files.items()):
            with col:
                if os.path.exists(path):
                    st.image(path, caption=f"{name} Confusion Matrix", use_container_width=True)
                else:
                    st.info(f"{name} CM not found. Train models first.")

        # ── CNN training history ───────────────────────────────────────────────
        st.markdown("### 📉 CNN Training History")
        hist_path = os.path.join(NOTEBOOKS_DIR, "cnn_training_history.png")
        if os.path.exists(hist_path):
            st.image(hist_path, caption="CNN Training & Validation Accuracy/Loss", use_container_width=True)

        # ── K experiment ──────────────────────────────────────────────────────
        st.markdown("### 🔵 KNN — K Value Experiments")
        knn_info = metrics.get("knn_info", {})
        if "k_experiments" in knn_info:
            k_data = knn_info["k_experiments"]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(list(k_data.keys()), [v*100 for v in k_data.values()],
                    marker='o', color='steelblue', linewidth=2, markersize=8)
            ax.set_xlabel("K value", fontsize=12)
            ax.set_ylabel("Accuracy (%)", fontsize=12)
            ax.set_title("KNN: Accuracy vs K Value (sample subset)", fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xticks(list(k_data.keys()))
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            st.info(f"Best K = {knn_info.get('best_k')} selected for final model.")

# ═══════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ═══════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("## ℹ️ About This Project")

    with st.expander("📌 How Does Handwritten Digit Recognition Work?", expanded=True):
        st.markdown("""
        Handwritten digit recognition is an **image classification** task. Each 28×28 grayscale image
        contains 784 pixels. The goal is to map these pixel values to one of 10 digit classes (0–9).

        **Pipeline:**
        1. **Data Collection** — Use MNIST: 60,000 labelled training images
        2. **Preprocessing** — Normalise pixels to [0,1], reshape for model type
        3. **Training** — Fit model on training data
        4. **Evaluation** — Measure accuracy, F1, confusion matrix on test data
        5. **Inference** — Preprocess new image → model → predicted digit + confidence
        """)

    with st.expander("🧠 Role of Convolutional Neural Networks (CNN)"):
        st.markdown("""
        CNNs are designed specifically for image data. Unlike flat classifiers, they learn **spatial features**:

        | Layer | Purpose |
        |-------|---------|
        | `Conv2D` | Detects local patterns (edges, curves) using learnable filters |
        | `ReLU` | Non-linear activation — introduces non-linearity |
        | `MaxPooling2D` | Downsamples feature maps, reducing spatial dimensions |
        | `Dropout` | Randomly zeroes neurons during training to prevent overfitting |
        | `Flatten` | Converts 2D feature maps to 1D vector |
        | `Dense` | Fully-connected layer for high-level reasoning |
        | `Softmax` | Outputs a probability distribution over 10 digit classes |

        **Architecture used:**
        ```
        Input (28×28×1)
         → Conv2D(32) → Conv2D(32) → MaxPool → Dropout(0.25)
         → Conv2D(64) → Conv2D(64) → MaxPool → Dropout(0.25)
         → Flatten → Dense(256) → Dropout(0.5)
         → Dense(10, softmax)
        ```
        """)

    with st.expander("🖼️ Image Preprocessing Pipeline"):
        st.markdown("""
        For user-uploaded images to match MNIST's format:

        1. **Grayscale conversion** — Remove colour channels
        2. **Resize to 28×28** — Match MNIST dimensions using `cv2.INTER_AREA`
        3. **Inversion check** — MNIST has white digits on black background.
           If uploaded image has bright background (mean > 127), pixels are inverted.
        4. **Thresholding** — Binary threshold at 50 to remove noise
        5. **Normalisation** — Divide by 255 to scale to [0.0, 1.0]
        6. **Reshape** — Flat (1×784) for KNN/RF; (1×28×28×1) for CNN
        """)

    with st.expander("🔵 K-Nearest Neighbours (KNN)"):
        st.markdown("""
        KNN is a **non-parametric, instance-based** classifier:
        - Stores all training examples (no explicit training phase)
        - For a new image, finds the K closest training examples (by Euclidean distance)
        - Assigns the majority class among K neighbours

        **Pros:** Simple, no training time, works well for small K  
        **Cons:** Slow inference on large datasets (must compare with all 60,000 images)
        """)

    with st.expander("🌲 Random Forest"):
        st.markdown("""
        Random Forest is an **ensemble method** using multiple decision trees:
        - Builds N decision trees, each trained on a random bootstrap sample
        - Each tree uses a random subset of features at each split (feature bagging)
        - Final prediction: majority vote of all trees

        **Pros:** Fast inference, resistant to overfitting, handles high-dimensional data  
        **Cons:** Less accurate than CNN for image data; doesn't exploit spatial structure
        """)

    st.markdown("---")
    st.markdown("### 👨‍💻 Project Details")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        - **Student:** Nasir Jawed
        - **Program:** MCA (Master of Computer Applications)
        - **Project:** ML Portfolio — Digit Recognition
        """)
    with col2:
        st.markdown("""
        - **Dataset:** MNIST (LeCun et al., 1998)
        - **Framework:** TensorFlow 2.x / Keras
        - **Interface:** Streamlit
        """)
