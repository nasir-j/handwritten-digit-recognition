"""
KNN Classifier training for MNIST digit recognition.
Experiments with multiple K values and saves the best model.
"""
import os
import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from src.data_loader import load_mnist
from src.preprocessor import preprocess_for_classical

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def train_knn(X_train, y_train, X_test, y_test, k_values=None, sample_size=10000):
    """
    Train KNN classifiers with different K values.
    Uses a subset for K-search due to computational constraints, then trains final on full data.
    """
    if k_values is None:
        k_values = [1, 3, 5, 7, 9]

    print(f"[KNN] Sampling {sample_size} training examples for K experiments...")
    idx = np.random.choice(len(X_train), size=sample_size, replace=False)
    X_sample = X_train[idx]
    y_sample = y_train[idx]

    test_idx = np.random.choice(len(X_test), size=min(2000, len(X_test)), replace=False)
    X_test_sample = X_test[test_idx]
    y_test_sample = y_test[test_idx]

    best_k = k_values[0]
    best_acc = 0.0
    k_results = {}

    for k in k_values:
        print(f"[KNN] Training with K={k}...")
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1, metric='euclidean')
        knn.fit(X_sample, y_sample)
        acc = accuracy_score(y_test_sample, knn.predict(X_test_sample))
        k_results[k] = acc
        print(f"[KNN]   K={k} -> Accuracy on sample: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_k = k

    print(f"[KNN] Best K={best_k}. Training on full data...")
    best_model = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1, metric='euclidean')
    best_model.fit(X_train, y_train)

    return best_model, {"best_k": best_k, "k_experiments": k_results}


def save_knn(model):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, "knn_model.pkl")
    joblib.dump(model, path)
    print(f"[KNN] Model saved to {path}")
    return path


def load_knn():
    path = os.path.join(MODELS_DIR, "knn_model.pkl")
    return joblib.load(path)


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = load_mnist()
    X_train_flat, X_test_flat = preprocess_for_classical(X_train, X_test)
    model, info = train_knn(X_train_flat, y_train, X_test_flat, y_test)
    save_knn(model)
    print("KNN training complete:", info)
