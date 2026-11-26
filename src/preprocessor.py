"""
Image preprocessing utilities for MNIST and user-uploaded images.
"""
import numpy as np
import cv2
from PIL import Image


def normalize(images):
    """Normalize pixel values from [0,255] to [0.0,1.0]."""
    return images.astype("float32") / 255.0


def flatten(images):
    """Flatten (N,28,28) -> (N,784) for classical ML models."""
    return images.reshape(images.shape[0], -1)


def reshape_for_cnn(images):
    """Add channel dim: (N,28,28) -> (N,28,28,1) for CNN."""
    return images[..., np.newaxis]


def preprocess_for_classical(X_train, X_test):
    """Full preprocessing pipeline for KNN / Random Forest."""
    X_train = normalize(X_train)
    X_test = normalize(X_test)
    X_train_flat = flatten(X_train)
    X_test_flat = flatten(X_test)
    return X_train_flat, X_test_flat


def preprocess_for_cnn(X_train, X_test):
    """Full preprocessing pipeline for CNN."""
    X_train = normalize(X_train)
    X_test = normalize(X_test)
    X_train_cnn = reshape_for_cnn(X_train)
    X_test_cnn = reshape_for_cnn(X_test)
    return X_train_cnn, X_test_cnn


def preprocess_uploaded_image(image_input):
    """
    Preprocess a user-uploaded image (PIL Image or numpy array) for model inference.
    Steps:
      1. Convert to grayscale
      2. Resize to 28x28
      3. Invert if background is light (MNIST has dark background, light strokes)
      4. Normalize to [0,1]
      5. Return both flat (784,) and CNN (28,28,1) versions
    """
    # Accept PIL Image or numpy array
    if isinstance(image_input, Image.Image):
        img = np.array(image_input)
    else:
        img = np.array(image_input)

    # Convert to grayscale
    if len(img.shape) == 3:
        if img.shape[2] == 4:  # RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Resize to 28x28
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # If background is bright (mean > 127), invert so digit is white on black (like MNIST)
    if np.mean(img) > 127:
        img = 255 - img

    # Apply threshold to clean up noise
    _, img = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)

    # Normalize
    img_norm = img.astype("float32") / 255.0

    # Flatten for classical ML
    img_flat = img_norm.flatten().reshape(1, -1)

    # CNN shape
    img_cnn = img_norm.reshape(1, 28, 28, 1)

    return img_flat, img_cnn, img_norm
