"""
Random Forest Classifier training for MNIST digit recognition.
"""
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from src.data_loader import load_mnist
from src.preprocessor import preprocess_for_classical

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def train_rf(X_train, y_train, X_test, y_test, params_list=None):
    """
    Train Random Forest with different hyperparameters.
    Returns best model and results dict.
    """
    if params_list is None:
        params_list = [
            {"n_estimators": 100, "max_depth": None, "min_samples_split": 2},
            {"n_estimators": 200, "max_depth": 30, "min_samples_split": 2},
        ]

    best_model = None
    best_acc = 0.0
    results = []

    for params in params_list:
        print(f"[RF] Training with params: {params}")
        rf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            n_jobs=-1,
            random_state=42
        )
        rf.fit(X_train, y_train)
        acc = accuracy_score(y_test, rf.predict(X_test))
        results.append({**params, "accuracy": acc})
        print(f"[RF]   Accuracy: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_model = rf

    return best_model, {"experiments": results, "best_accuracy": best_acc}


def save_rf(model):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, "rf_model.pkl")
    joblib.dump(model, path)
    print(f"[RF] Model saved to {path}")
    return path


def load_rf():
    path = os.path.join(MODELS_DIR, "rf_model.pkl")
    return joblib.load(path)


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = load_mnist()
    X_train_flat, X_test_flat = preprocess_for_classical(X_train, X_test)
    model, info = train_rf(X_train_flat, y_train, X_test_flat, y_test)
    save_rf(model)
    print("RF training complete:", info)
