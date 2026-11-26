"""
Data loader module for MNIST dataset.
Loads and prepares training/testing data.
"""
import numpy as np
from tensorflow.keras.datasets import mnist

def load_mnist():
    """
    Load MNIST dataset from Keras.
    Returns:
        (X_train, y_train), (X_test, y_test): Raw pixel arrays and labels.
        X shapes: (N, 28, 28), dtype uint8, values 0-255
        y shapes: (N,), dtype uint8, values 0-9
    """
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    return (X_train, y_train), (X_test, y_test)


def get_dataset_info(X_train, y_train, X_test, y_test):
    """Return a dict of dataset statistics."""
    return {
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "image_shape": X_train.shape[1:],
        "num_classes": len(np.unique(y_train)),
        "classes": sorted(np.unique(y_train).tolist()),
        "train_class_distribution": {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "test_class_distribution": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
    }
