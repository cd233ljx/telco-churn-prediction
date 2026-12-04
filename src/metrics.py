"""Binary classification metrics with explicit positive class and decision rule."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def positive_probability(estimator, X):
    classes = np.asarray(estimator.classes_)
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError(f"Expected binary class labels 0/1, got {classes!r}")
    positive_col = np.flatnonzero(classes == 1).item()
    return estimator.predict_proba(X)[:, positive_col]


def scores(y, p, threshold=0.5):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or set(y) != {0, 1}:
        raise ValueError("Metrics require aligned 1-D arrays and both binary labels")
    if not (np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() and 0 <= threshold <= 1):
        raise ValueError("Invalid probabilities or decision threshold")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"ap": float(average_precision_score(y, p)), "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
