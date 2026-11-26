"""
Streamlit app entry point for Handwritten Digit Recognition.
Run with: streamlit run app.py
"""
import streamlit as st
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✏️",
    layout="wide",
)

st.title("✏️ Handwritten Digit Recognition")
st.markdown(
    "Upload a handwritten digit image (0–9) and compare predictions from **KNN**, "
    "**Random Forest**, and **CNN** models."
)

st.sidebar.header("Model Selection")
models_to_use = st.sidebar.multiselect(
    "Choose models to run inference with:",
    options=["KNN", "Random Forest", "CNN"],
    default=["KNN", "Random Forest", "CNN"],
)

uploaded_file = st.file_uploader(
    "Upload a digit image (PNG/JPG, ideally 28×28 or larger):",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=200)

    from src.preprocessor import preprocess_uploaded_image
    img_flat, img_cnn, img_norm = preprocess_uploaded_image(image)

    st.subheader("Preprocessed (28×28 grayscale)")
    st.image(img_norm, width=140, clamp=True)

    results = {}

    if "KNN" in models_to_use:
        try:
            from src.train_knn import load_knn
            knn_model = load_knn()
            from src.predict import predict_knn
            pred, proba = predict_knn(knn_model, img_flat)
            results["KNN"] = {"prediction": pred, "probabilities": proba}
        except FileNotFoundError:
            st.warning("KNN model not found. Train it first: `python -m src.train_knn`")

    if "Random Forest" in models_to_use:
        try:
            from src.train_rf import load_rf
            rf_model = load_rf()
            from src.predict import predict_rf
            pred, proba = predict_rf(rf_model, img_flat)
            results["Random Forest"] = {"prediction": pred, "probabilities": proba}
        except FileNotFoundError:
            st.warning("Random Forest model not found. Train it first: `python -m src.train_rf`")

    if "CNN" in models_to_use:
        try:
            from src.train_cnn import load_cnn
            cnn_model = load_cnn()
            from src.predict import predict_cnn
            pred, proba = predict_cnn(cnn_model, img_cnn)
            results["CNN"] = {"prediction": pred, "probabilities": proba}
        except FileNotFoundError:
            st.warning("CNN model not found. Train it first: `python -m src.train_cnn`")

    if results:
        st.subheader("Predictions")
        cols = st.columns(len(results))
        for col, (model_name, res) in zip(cols, results.items()):
            with col:
                st.metric(label=model_name, value=f"Digit: {res['prediction']}")
                proba_arr = np.array(res["probabilities"])
                import pandas as pd
                df = pd.DataFrame({
                    "Digit": list(range(10)),
                    "Probability": proba_arr,
                })
                st.bar_chart(df.set_index("Digit"))
else:
    st.info("👆 Upload an image to get started.")

st.markdown("---")
st.markdown(
    "**How to train models:**\n"
    "```bash\n"
    "python -m src.train_knn\n"
    "python -m src.train_rf\n"
    "python -m src.train_cnn\n"
    "```"
)
