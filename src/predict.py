"""
Prediction utilities for all three models.
"""
import numpy as np


def predict_knn(model, img_flat):
    pred = model.predict(img_flat)[0]
    proba = model.predict_proba(img_flat)[0]
    return int(pred), proba.tolist()


def predict_rf(model, img_flat):
    pred = model.predict(img_flat)[0]
    proba = model.predict_proba(img_flat)[0]
    return int(pred), proba.tolist()


def predict_cnn(model, img_cnn):
    proba = model.predict(img_cnn, verbose=0)[0]
    pred = int(np.argmax(proba))
    return pred, proba.tolist()


def predict_all(knn_model, rf_model, cnn_model, img_flat, img_cnn):
    knn_pred, knn_proba = predict_knn(knn_model, img_flat)
    rf_pred, rf_proba = predict_rf(rf_model, img_flat)
    cnn_pred, cnn_proba = predict_cnn(cnn_model, img_cnn)
    return {
        "KNN": {"prediction": knn_pred, "probabilities": knn_proba},
        "Random Forest": {"prediction": rf_pred, "probabilities": rf_proba},
        "CNN": {"prediction": cnn_pred, "probabilities": cnn_proba},
    }
