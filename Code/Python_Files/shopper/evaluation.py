"""Evaluation utilities: metrics, threshold selection, bootstrap CIs, McNemar test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, make_scorer,
                             matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

# Scorers used in cross-validation (all computed on validation folds only).
# zero_division=0: the Dummy baseline never predicts a purchase, so its precision
# is defined as 0 instead of raising an "ill-defined" warning.
CV_SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
}


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """All classification metrics for one model at a given decision threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Acc.": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Brier": brier_score_loss(y_true, proba),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 on the given (training out-of-fold) predictions.

    It is chosen on training data only and then frozen before touching the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def bootstrap_ci(y_true, proba, threshold: float, n_boot: int = 1000,
                 random_state: int = 42, alpha: float = 0.05) -> dict:
    """Percentile bootstrap confidence intervals for key test-set metrics."""
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    samples = {"F1": [], "Recall": [], "Precision": [], "ROC-AUC": [], "PR-AUC": []}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp, pr = y_true[idx], y_pred[idx], proba[idx]
        if yt.min() == yt.max():          # resample with a single class -> skip
            continue
        samples["F1"].append(f1_score(yt, yp, zero_division=0))
        samples["Recall"].append(recall_score(yt, yp, zero_division=0))
        samples["Precision"].append(precision_score(yt, yp, zero_division=0))
        samples["ROC-AUC"].append(roc_auc_score(yt, pr))
        samples["PR-AUC"].append(average_precision_score(yt, pr))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {f"{k} CI": (float(np.percentile(v, lo)), float(np.percentile(v, hi)))
            for k, v in samples.items()}


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: do two classifiers make significantly different errors?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_right = pred_a == y_true
    b_right = pred_b == y_true
    only_a = int(np.sum(a_right & ~b_right))   # A correct, B wrong
    only_b = int(np.sum(~a_right & b_right))   # B correct, A wrong
    n_discordant = only_a + only_b
    p_value = binomtest(only_a, n_discordant, 0.5).pvalue if n_discordant else 1.0
    return {"A correct / B wrong": only_a, "B correct / A wrong": only_b, "p-value": p_value}


def metrics_table(results: dict, order: list[str]) -> pd.DataFrame:
    """Turn {model: metrics-dict} into a tidy, ordered DataFrame."""
    table = pd.DataFrame(results).T
    return table.loc[[m for m in order if m in table.index]]
