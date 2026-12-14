from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    min_thresh: float = 0.30,
    max_thresh: float = 0.70,
) -> Tuple[float, float]:
    """
    Select the threshold maximizing Balanced Accuracy (0.5 * (TPR + TNR))
    within [min_thresh, max_thresh] so small validation sets do not collapse
    all predictions into a single class.
    """
    best_thresh = 0.50
    best_bal_acc = -1.0
    for thresh in np.linspace(min_thresh, max_thresh, 41):
        preds = (y_scores >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bal_acc = 0.5 * (tpr + tnr)
        if bal_acc > best_bal_acc:
            best_bal_acc = float(bal_acc)
            best_thresh = float(round(thresh, 2))
    return best_thresh, best_bal_acc


def compute_classification_metrics(
    y_true: np.ndarray, y_scores: np.ndarray, threshold: float = 0.50
) -> Dict[str, object]:
    preds = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    auc = float(roc_auc_score(y_true, y_scores)) if len(np.unique(y_true)) > 1 else None
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision_manipulated": float(precision_score(y_true, preds, zero_division=0)),
        "recall_manipulated": float(recall_score(y_true, preds, zero_division=0)),
        "f1_manipulated": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": cm,
    }