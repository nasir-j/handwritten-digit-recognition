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
      2. Invert if background is light (MNIST has dark background, light strokes)
      3. Threshold to remove background noise
      4. Crop to digit bounding box, resize preserving aspect ratio to 20x20,
         and centre inside a 28x28 canvas (matching MNIST centering)
      5. Normalize to [0.0, 1.0]
      6. Return flat (1, 784), CNN (1, 28, 28, 1), and 2D (28, 28) arrays
    """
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

    # If background is bright (mean > 127), invert so digit is white on black
    if np.mean(img) > 127:
        img = 255 - img

    # Remove faint background noise while preserving anti-aliased stroke edges
    _, thresh = cv2.threshold(img, 30, 255, cv2.THRESH_TOZERO)

    # Locate bounding box of the digit to centre it
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit = thresh[y:y + h, x:x + w]

        # Scale so the larger dimension is 20 pixels (MNIST standard)
        if w > h:
            new_w = 20
            new_h = max(1, int(round(h * (20.0 / w))))
        else:
            new_h = 20
            new_w = max(1, int(round(w * (20.0 / h))))

        resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Place centred in a 28x28 black canvas
        canvas = np.zeros((28, 28), dtype=np.uint8)
        y_offset = (28 - new_h) // 2
        x_offset = (28 - new_w) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        # Fine-tune centering using center of mass
        moments = cv2.moments(canvas)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            shift_x = int(round(14.0 - cx))
            shift_y = int(round(14.0 - cy))
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(canvas, M, (28, 28))
        img = canvas
    else:
        img = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize to [0.0, 1.0]
    img_norm = img.astype("float32") / 255.0

    # Flatten for classical ML
    img_flat = img_norm.flatten().reshape(1, -1)

    # CNN shape
    img_cnn = img_norm.reshape(1, 28, 28, 1)

    return img_flat, img_cnn, img_norm
