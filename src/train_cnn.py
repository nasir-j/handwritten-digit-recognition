"""
CNN training for MNIST digit recognition using Keras.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.data_loader import load_mnist
from src.preprocessor import preprocess_for_cnn

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def build_cnn(input_shape=(28, 28, 1), num_classes=10):
    """
    Build the CNN architecture:
      - Conv2D(32) + ReLU + MaxPool
      - Conv2D(64) + ReLU + MaxPool
      - Dropout(0.25)
      - Flatten
      - Dense(128) + ReLU + Dropout(0.5)
      - Dense(10) + Softmax
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1'),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        layers.Dropout(0.25, name='dropout1'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv3'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv4'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        layers.Dropout(0.25, name='dropout2'),
        layers.Flatten(name='flatten'),
        layers.Dense(256, activation='relu', name='fc1'),
        layers.Dropout(0.5, name='dropout3'),
        layers.Dense(num_classes, activation='softmax', name='output'),
    ], name='DigitCNN')

    return model


def train_cnn(X_train, y_train, X_test, y_test, epochs=15, batch_size=128):
    """Train the CNN model. Returns: model, history"""
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    model = build_cnn()
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    os.makedirs(MODELS_DIR, exist_ok=True)
    checkpoint_path = os.path.join(MODELS_DIR, "cnn_best.keras")

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
        ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', verbose=1),
    ]

    history = model.fit(
        X_train, y_train_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    return model, history


def save_cnn(model):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, "cnn_model.keras")
    model.save(path)
    print(f"[CNN] Model saved to {path}")
    return path


def load_cnn():
    path = os.path.join(MODELS_DIR, "cnn_model.keras")
    return tf.keras.models.load_model(path)


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = load_mnist()
    X_train_cnn, X_test_cnn = preprocess_for_cnn(X_train, X_test)
    model, history = train_cnn(X_train_cnn, y_train, X_test_cnn, y_test)
    save_cnn(model)
    print("[CNN] Training complete.")
