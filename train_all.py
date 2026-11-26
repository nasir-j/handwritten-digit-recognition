"""
Master training script for Handwritten Digit Recognition.
Trains KNN, Random Forest, and CNN models in sequence.
Evaluates all models and saves metrics to models/metrics.json
"""
import os
import sys
import json
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_mnist, get_dataset_info
from src.preprocessor import preprocess_for_classical, preprocess_for_cnn
from src.train_knn import train_knn, save_knn
from src.train_rf import train_rf, save_rf
from src.train_cnn import train_cnn, save_cnn
from src.evaluate import evaluate_model, build_comparison_table
from src.eda import (plot_sample_digits, plot_class_distribution,
                     plot_training_history, plot_confusion_matrix,
                     plot_pixel_intensity)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def main():
    print("=" * 60)
    print("  Handwritten Digit Recognition — Training Pipeline")
    print("=" * 60)

    # ── Load data ────────────────────────────────────────────────
    print("\n[1/6] Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = load_mnist()
    info = get_dataset_info(X_train, y_train, X_test, y_test)
    print(f"      Train: {info['train_samples']} samples | Test: {info['test_samples']} samples")

    # ── EDA plots ────────────────────────────────────────────────
    print("\n[2/6] Generating EDA plots...")
    plot_sample_digits(X_train, y_train)
    plot_class_distribution(y_train, y_test)
    plot_pixel_intensity(X_train)
    print("      EDA plots saved to notebooks/")

    # ── Preprocess ───────────────────────────────────────────────
    print("\n[3/6] Preprocessing data...")
    X_train_flat, X_test_flat = preprocess_for_classical(X_train, X_test)
    X_train_cnn, X_test_cnn = preprocess_for_cnn(X_train, X_test)
    print(f"      Flat shape: {X_train_flat.shape} | CNN shape: {X_train_cnn.shape}")

    all_results = []

    # ── KNN ──────────────────────────────────────────────────────
    print("\n[4a/6] Training KNN...")
    knn_model, knn_info = train_knn(X_train_flat, y_train, X_test_flat, y_test,
                                     k_values=[1, 3, 5, 7, 9], sample_size=10000)
    save_knn(knn_model)
    knn_preds = knn_model.predict(X_test_flat)
    knn_results = evaluate_model(y_test, knn_preds, "KNN")
    all_results.append(knn_results)
    print(f"      KNN Test Accuracy: {knn_results['accuracy']*100:.2f}%")
    plot_confusion_matrix(np.array(knn_results['confusion_matrix']), "KNN")

    # ── Random Forest ────────────────────────────────────────────
    print("\n[4b/6] Training Random Forest...")
    rf_model, rf_info = train_rf(X_train_flat, y_train, X_test_flat, y_test)
    save_rf(rf_model)
    rf_preds = rf_model.predict(X_test_flat)
    rf_results = evaluate_model(y_test, rf_preds, "Random Forest")
    all_results.append(rf_results)
    print(f"      RF Test Accuracy: {rf_results['accuracy']*100:.2f}%")
    plot_confusion_matrix(np.array(rf_results['confusion_matrix']), "Random Forest")

    # ── CNN ──────────────────────────────────────────────────────
    print("\n[4c/6] Training CNN...")
    cnn_model, history = train_cnn(X_train_cnn, y_train, X_test_cnn, y_test,
                                    epochs=15, batch_size=128)
    save_cnn(cnn_model)
    cnn_preds = cnn_model.predict(X_test_cnn, verbose=0)
    cnn_preds_labels = np.argmax(cnn_preds, axis=1)
    cnn_results = evaluate_model(y_test, cnn_preds_labels, "CNN")
    all_results.append(cnn_results)
    print(f"      CNN Test Accuracy: {cnn_results['accuracy']*100:.2f}%")
    plot_confusion_matrix(np.array(cnn_results['confusion_matrix']), "CNN")
    plot_training_history(history.history)

    # ── Save metrics ──────────────────────────────────────────────
    print("\n[5/6] Saving metrics...")
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")

    # Convert numpy types for JSON serialization
    def to_serializable(obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    serializable_results = json.loads(json.dumps(all_results, default=to_serializable))

    with open(metrics_path, "w") as f:
        json.dump({
            "dataset_info": {k: (v if not isinstance(v, tuple) else list(v))
                             for k, v in info.items()},
            "knn_info": knn_info,
            "rf_info": {k: ([{kk: (float(vv) if isinstance(vv, (np.integer, np.floating)) else vv)
                               for kk, vv in e.items()} for e in v] if isinstance(v, list) else v)
                        for k, v in rf_info.items()},
            "models": serializable_results
        }, f, indent=2)
    print(f"      Metrics saved to {metrics_path}")

    # ── Comparison table ──────────────────────────────────────────
    print("\n[6/6] Model Comparison Table:")
    comparison = build_comparison_table(all_results)
    print(comparison.to_string(index=False))

    comparison.to_csv(os.path.join(MODELS_DIR, "comparison_table.csv"), index=False)
    print("\nAll training complete!")
    print(f"Models saved to: {MODELS_DIR}")
    print(f"Plots saved to: notebooks/")

if __name__ == "__main__":
    main()
