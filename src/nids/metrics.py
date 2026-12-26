"""Chỉ số đánh giá, ngưỡng cảnh báo, bootstrap ghép cặp và kiểm định McNemar.

macro-F1 và recall từng lớp được tính từ ma trận nhầm lẫn (np.bincount) nên bootstrap 2.000 lần rất rẻ.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom, rankdata
from sklearn.metrics import roc_curve

from .data import NORMAL_ID


# ----------------------------------------------------------------------------- ma trận nhầm lẫn
def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """cm[i, j] = số mẫu thuộc lớp i được dự đoán là lớp j."""
    return np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    support = cm.sum(axis=1)
    return np.divide(np.diag(cm), support, out=np.zeros(len(cm)), where=support > 0)


def per_class_precision(cm: np.ndarray) -> np.ndarray:
    predicted = cm.sum(axis=0)
    return np.divide(np.diag(cm), predicted, out=np.zeros(len(cm)), where=predicted > 0)


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    return np.divide(2.0 * np.diag(cm), denom, out=np.zeros(len(cm)), where=denom > 0)


def macro_f1(cm: np.ndarray) -> float:
    """Trung bình không trọng số của F1 từng lớp: lớp hiếm nặng ngang lớp lớn."""
    return float(per_class_f1(cm).mean())


def accuracy(cm: np.ndarray) -> float:
    return float(np.trace(cm) / cm.sum())


def balanced_accuracy(cm: np.ndarray) -> float:
    return float(per_class_recall(cm).mean())


# ----------------------------------------------------------------------------- ROC-AUC đa lớp
def _binary_auc(score: np.ndarray, positive: np.ndarray) -> float:
    """AUC = xác suất một mẫu dương được chấm điểm cao hơn một mẫu âm (Mann-Whitney, xử lý hòa)."""
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_auc_ovr(y_true: np.ndarray, P: np.ndarray) -> tuple[float, np.ndarray]:
    """ROC-AUC một-với-phần-còn-lại (OvR) từng lớp và trung bình macro (không trọng số)."""
    per_class = np.array([_binary_auc(P[:, k], y_true == k) for k in range(P.shape[1])])
    return float(np.nanmean(per_class)), per_class


# ----------------------------------------------------------------------------- cảnh báo nhị phân
def attack_probability(P: np.ndarray) -> np.ndarray:
    """p_attack = 1 - P(Normal): xác suất luồng thuộc MỘT họ tấn công bất kỳ."""
    return 1.0 - P[:, NORMAL_ID]


def choose_threshold_youden(y_true: np.ndarray, P: np.ndarray) -> float:
    """tau* = ngưỡng tối đa hóa TPR - FPR trên VALIDATION (không phụ thuộc tỷ lệ tấn công)."""
    is_attack = (y_true != NORMAL_ID).astype(int)
    fpr, tpr, thr = roc_curve(is_attack, attack_probability(P))
    best = int(np.argmax(tpr - fpr))
    return float(min(max(thr[best], 0.0), 1.0))


def alert_metrics(y_true: np.ndarray, P: np.ndarray, tau: float) -> dict[str, float]:
    is_attack = y_true != NORMAL_ID
    alert = attack_probability(P) >= tau
    tp = int(np.sum(alert & is_attack)); fn = int(np.sum(~alert & is_attack))
    fp = int(np.sum(alert & ~is_attack)); tn = int(np.sum(~alert & ~is_attack))
    return {
        "tau": float(tau),
        "detection_rate": tp / max(tp + fn, 1),          # TPR: tỷ lệ tấn công được cảnh báo
        "false_alarm_rate": fp / max(fp + tn, 1),        # FPR: tỷ lệ luồng bình thường bị cảnh báo nhầm
        "alert_precision": tp / max(tp + fp, 1),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


# ----------------------------------------------------------------------------- tổng hợp một lần chạy
def summarise(y_true: np.ndarray, P: np.ndarray, class_names: list[str]) -> dict:
    k = P.shape[1]
    y_pred = P.argmax(axis=1)
    cm = confusion(y_true, y_pred, k)
    auc_macro, auc_pc = roc_auc_ovr(y_true, P)
    rec = per_class_recall(cm)
    return {
        "accuracy": accuracy(cm),
        "balanced_accuracy": balanced_accuracy(cm),
        "macro_f1": macro_f1(cm),
        "macro_precision": float(per_class_precision(cm).mean()),
        "roc_auc_ovr_macro": auc_macro,
        "per_class_recall": {c: float(r) for c, r in zip(class_names, rec)},
        "per_class_precision": {c: float(r) for c, r in zip(class_names, per_class_precision(cm))},
        "per_class_f1": {c: float(r) for c, r in zip(class_names, per_class_f1(cm))},
        "per_class_auc": {c: float(r) for c, r in zip(class_names, auc_pc)},
        "attack_missed_as_normal": {      # tỷ lệ mẫu tấn công bị xếp nhầm thành Normal (bỏ sót hoàn toàn)
            c: float(cm[i, NORMAL_ID] / max(cm[i].sum(), 1)) for i, c in enumerate(class_names) if i != NORMAL_ID
        },
        "confusion_matrix": cm.tolist(),
    }


# ----------------------------------------------------------------------------- bootstrap & kiểm định
def stratified_bootstrap_indices(y_true: np.ndarray, n_resamples: int, seed: int):
    """Sinh chỉ số lấy mẫu lại CÓ PHÂN TẦNG theo lớp thật (giữ nguyên số mẫu mỗi lớp, kể cả lớp hiếm)."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y_true == k) for k in np.unique(y_true)]
    for _ in range(n_resamples):
        yield np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in by_class])


def bootstrap_metric_matrix(y_true: np.ndarray, preds: dict[str, np.ndarray], n_classes: int,
                            n_resamples: int, seed: int) -> dict[str, np.ndarray]:
    """Với mỗi hệ dự đoán, trả về mảng [n_resamples, 2 + n_classes] = (macro-F1, accuracy, recall từng lớp).

    Mọi hệ dùng CHUNG các bộ chỉ số lấy mẫu lại, nên hiệu giữa hai hàng cùng vị trí là so sánh ghép cặp.
    """
    out = {name: np.empty((n_resamples, 2 + n_classes)) for name in preds}
    for b, idx in enumerate(stratified_bootstrap_indices(y_true, n_resamples, seed)):
        yt = y_true[idx]
        for name, yp in preds.items():
            cm = confusion(yt, yp[idx], n_classes)
            out[name][b, 0] = macro_f1(cm)
            out[name][b, 1] = accuracy(cm)
            out[name][b, 2:] = per_class_recall(cm)
    return out


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_bootstrap_pvalue(delta: np.ndarray) -> float:
    """p hai phía cho H0: chênh lệch = 0, từ phân phối bootstrap của hiệu ghép cặp."""
    p = 2.0 * min(np.mean(delta <= 0), np.mean(delta >= 0))
    return float(min(max(p, 1.0 / len(delta)), 1.0))      # không báo p = 0 khi chỉ có B lần lấy mẫu


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """McNemar chính xác cho hai bộ phân loại trên cùng tập test (so sánh tỷ lệ đúng/sai ghép cặp)."""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    n_a_only = int(np.sum(a_ok & ~b_ok))       # A đúng, B sai
    n_b_only = int(np.sum(~a_ok & b_ok))       # A sai, B đúng
    n = n_a_only + n_b_only
    p = 1.0 if n == 0 else float(min(1.0, 2.0 * binom.cdf(min(n_a_only, n_b_only), n, 0.5)))
    return {"a_only_correct": n_a_only, "b_only_correct": n_b_only, "p_value": p}
