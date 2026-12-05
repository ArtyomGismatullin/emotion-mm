"""Метрики и статистические сравнения моделей.

Основная метрика — macro-F1; дополнительно UAR (средняя полнота по классам)
и accuracy для сравнения со статьями.
"""

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def evaluate(y_true, y_pred, labels) -> dict:
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "uar": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "n": len(y_true),
    }


def confusion(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels)


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Тест Макнемара (с поправкой на непрерывность): различаются ли ошибки двух моделей.

    b = A верно, B ошибся; c = A ошибся, B верно.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return {"b": b, "c": c, "stat": 0.0, "p_value": 1.0}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "stat": float(stat), "p_value": float(chi2.sf(stat, df=1))}


def bootstrap_ci(y_true, y_pred, labels, metric="macro_f1", n_boot=1000, seed=0, alpha=0.05) -> dict:
    """Бутстреп-интервал для метрики на тестовом наборе."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(evaluate(y_true[idx], y_pred[idx], labels)[metric])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"metric": metric, "point": evaluate(y_true, y_pred, labels)[metric], "low": float(lo), "high": float(hi)}
