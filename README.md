# ✍️ Handwritten Digit Recognition

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.65-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**A complete machine learning and deep learning application for recognising handwritten digits (0–9) using the MNIST dataset.**

*MCA Portfolio Project | Nasir Jawed*

</div>

---

## 📌 Project Overview

This project implements and compares **three machine learning approaches** to classify handwritten digits from the MNIST benchmark dataset:

| Approach | Model | Test Accuracy |
|----------|-------|---------------|
| Instance-based Learning | K-Nearest Neighbours (KNN, `K=5`) | **96.88%** |
| Ensemble Learning | Random Forest (`200` trees, `max_depth=30`) | **97.08%** |
| Deep Learning | Convolutional Neural Network (CNN) | **99.41%** |

It also provides an interactive **Streamlit web application** where users can:
- Upload an image of a handwritten digit
- Draw a digit directly on an interactive canvas
- View predicted digits, confidence scores, and 10-class probability distributions
- Compare all three models side by side

---

## 🎯 Problem Statement

Handwritten digit recognition is a classic computer vision problem with practical applications in:
- Postal code sorting
- Bank cheque processing
- Automated form digitisation
- Assistive and accessibility tools

Because handwriting varies widely in stroke thickness, slant, scale, and position, models must generalise beyond memorised pixel templates. This project demonstrates why spatial feature extraction (CNN) outperforms flat pixel-vector classifiers (KNN and Random Forest).

---

## 📊 Dataset Description

**MNIST (Modified National Institute of Standards and Technology)** loaded via `tensorflow.keras.datasets.mnist`:

| Property | Value |
|----------|-------|
| Training images | 60,000 |
| Testing images | 10,000 |
| Image dimensions | 28 × 28 pixels |
| Colour channels | 1 (Grayscale) |
| Classes | 10 (digits 0–9) |
| Pixel intensity | `0–255` (`uint8`), normalised to `0.0–1.0` (`float32`) |
| Class balance | Approximately balanced (~5,421–6,742 per digit in train) |

![Sample MNIST Digits](notebooks/sample_digits.png)
![MNIST Class Distribution](notebooks/class_distribution.png)

---

## 🧠 Algorithms Used

### 1. K-Nearest Neighbours (KNN)
- Flattens each 28×28 image into a 784-dimensional vector.
- Evaluates `K ∈ {1, 3, 5, 7, 9}` on a 10,000-sample subset (`K=5` achieved the highest subset accuracy at **95.05%**).
- Trains the final `K=5` Euclidean-distance classifier on all 60,000 training images (**96.88%** test accuracy).

### 2. Random Forest
- Ensemble of decision trees trained on bootstrap samples with random feature subsets at each split.
- Evaluated two configurations on the full dataset:
  - `n_estimators=100, max_depth=None` → **97.04%**
  - `n_estimators=200, max_depth=30` → **97.08%** (selected)

### 3. Convolutional Neural Network (CNN)
- Preserves 2D spatial structure `(28, 28, 1)` to learn local edges, curves, and digit shapes.
- Achieves **99.41%** accuracy on the 10,000-image MNIST test set.

---

## 🏗️ CNN Architecture

```
Input: (28, 28, 1)
   ↓
Conv2D(32, 3×3, ReLU, same) → Conv2D(32, 3×3, ReLU, same) → MaxPool(2×2) → Dropout(0.25)
   ↓
Conv2D(64, 3×3, ReLU, same) → Conv2D(64, 3×3, ReLU, same) → MaxPool(2×2) → Dropout(0.25)
   ↓
Flatten → Dense(256, ReLU) → Dropout(0.50)
   ↓
Dense(10, Softmax)
```

**Training Configuration:**
- Optimiser: `Adam`
- Loss: `categorical_crossentropy`
- Batch size: `128`
- Epochs: Up to `15` with `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`
- Validation split: `10%` of training data (6,000 images)

![CNN Training History](notebooks/cnn_training_history.png)

---

## 🛠️ Preprocessing Methodology

### Training & Evaluation
- **Normalisation:** Pixel values scaled from `[0, 255]` to `[0.0, 1.0]`.
- **KNN & Random Forest:** Images flattened from `(N, 28, 28)` to `(N, 784)`.
- **CNN:** Channel dimension added `(N, 28, 28, 1)`; labels one-hot encoded to 10 classes.

### User-Uploaded & Canvas Images (`src/preprocessor.py`)
1. **Grayscale conversion** (handles RGB, RGBA, and grayscale inputs).
2. **Background inversion** (if mean pixel intensity > 127, inverts dark-on-white strokes to white-on-black MNIST format).
3. **Noise thresholding** (`cv2.THRESH_TOZERO` at 30).
4. **Bounding-box cropping & centering:** Crops the digit, scales the larger dimension to `20px` preserving aspect ratio, centres it in a `28×28` canvas, and shifts by centre of mass.
5. **Normalisation & reshaping** into both `(1, 784)` and `(1, 28, 28, 1)`.

---

## 📈 Model Evaluation Results

Actual evaluation results on the **10,000 MNIST test images** (saved in `models/metrics.json` and `models/comparison_table.csv`):

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
|-------|----------|----------------------|-------------------|---------------------|
| **KNN (`K=5`)** | 96.88% | 96.90% | 96.88% | 96.87% |
| **Random Forest (`200` trees)** | 97.08% | 97.08% | 97.08% | 97.08% |
| **CNN** | **99.41%** | **99.41%** | **99.41%** | **99.41%** |

### Confusion Matrices
| KNN | Random Forest | CNN |
|-----|---------------|-----|
| ![KNN CM](notebooks/confusion_matrix_knn.png) | ![RF CM](notebooks/confusion_matrix_random_forest.png) | ![CNN CM](notebooks/confusion_matrix_cnn.png) |

---

## 📁 Project Structure

```
handwritten-digit-recognition/
├── data/                        # Dataset directory (MNIST auto-downloaded by Keras)
├── models/                      # Trained model binaries (.pkl, .keras excluded from Git)
│   ├── comparison_table.csv     # Model comparison summary
│   └── metrics.json             # Full evaluation metrics & confusion matrices
├── notebooks/
│   ├── eda_mnist.ipynb          # Exploratory Data Analysis notebook
│   └── *.png                    # EDA, training history, and confusion matrix plots
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # MNIST loading & dataset stats
│   ├── preprocessor.py          # Normalisation, reshaping & real-image centering
│   ├── train_knn.py             # KNN K-value search & training
│   ├── train_rf.py              # Random Forest hyperparameter search & training
│   ├── train_cnn.py             # Keras CNN architecture & training
│   ├── predict.py               # Unified inference helpers
│   ├── evaluate.py              # Accuracy, precision, recall, F1 & CM utilities
│   └── eda.py                   # Matplotlib/Seaborn visualisation generators
├── app.py                       # Streamlit multi-page web application
├── train_all.py                 # End-to-end training & evaluation pipeline
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

> **Note on Excluded Model Binaries:** Trained model files (`models/*.pkl`, `models/*.keras`) are excluded in `.gitignore` to respect GitHub repository size limits. Run `python train_all.py` locally to regenerate all three trained models in `models/`.

---

## ⚙️ Installation & Execution

```bash
# 1. Clone the repository
git clone https://github.com/nasir-j/handwritten-digit-recognition.git
cd handwritten-digit-recognition

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train all three models and generate metrics/plots
python train_all.py

# 5. Launch the Streamlit web app
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📸 Screenshots

![Streamlit Digit Recognition Demo](notebooks/streamlit_prediction_demo.png)

---

## 🔮 Future Improvements

1. **Data Augmentation** — Random rotations, shifts, and zoom during CNN training to improve real-world handwriting generalisation.
2. **Multi-Digit Segmentation** — Contour detection with OpenCV to recognise full numbers and ZIP codes.
3. **Grad-CAM Visualisation** — Highlight the regions of the input image that influenced the CNN's prediction.
4. **FastAPI Backend** — Expose a REST API endpoint alongside the Streamlit UI.
5. **TensorFlow Lite Export** — Quantised model for mobile and edge deployment.

---

## 👨‍💻 Author

**Nasir Jawed** — MCA Portfolio Project  
GitHub: [@nasir-j](https://github.com/nasir-j)

## 📄 License

Licensed under the MIT License — see [LICENSE](LICENSE).
