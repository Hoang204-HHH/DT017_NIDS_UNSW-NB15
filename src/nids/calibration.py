"""Hiệu chuẩn xác suất đa lớp và các thước đo độ tin cậy (ECE, Brier, NLL).

Ý nghĩa vận hành: sau hiệu chuẩn, trong số các cảnh báo được gán độ tin cậy ~0,9 thì khoảng 90% là đúng.
Tham số hiệu chuẩn chỉ học trên VALIDATION; tập test không tham gia.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

EPS = 1e-12


def nll(P: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood trung bình (log-loss)."""
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], EPS, 1.0))))


def brier_multiclass(P: np.ndarray, y: np.ndarray) -> float:
    """Brier đa lớp: trung bình của tổng bình phương sai lệch giữa xác suất và one-hot (0 = hoàn hảo, tối đa 2)."""
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))


def reliability_bins(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict[str, np.ndarray]:
    """Gom theo độ tin cậy của lớp được dự đoán (top-label) thành các khoảng đều nhau."""
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.bincount(idx, weights=conf, minlength=n_bins) / count
        mean_acc = np.bincount(idx, weights=correct, minlength=n_bins) / count
    return {"edges": edges, "count": count, "confidence": mean_conf, "accuracy": mean_acc}


def ece_top_label(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error: trung bình có trọng số của |độ chính xác - độ tin cậy| theo khoảng."""
    b = reliability_bins(P, y, n_bins)
    mask = b["count"] > 0
    gap = np.abs(b["accuracy"][mask] - b["confidence"][mask])
    return float(np.sum(gap * b["count"][mask]) / b["count"].sum())


class TemperatureScaler:
    """p_k' ∝ p_k^(1/T). Một tham số, không đổi thứ hạng lớp => không đổi nhãn dự đoán, macro-F1 hay recall."""

    def __init__(self) -> None:
        self.temperature_: float = 1.0

    def fit(self, P_val: np.ndarray, y_val: np.ndarray) -> "TemperatureScaler":
        logp = np.log(np.clip(P_val, EPS, 1.0))

        def loss(log_t: float) -> float:
            return nll(_softmax(logp / np.exp(log_t)), y_val)

        res = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
        self.temperature_ = float(np.exp(res.x))
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        return _softmax(np.log(np.clip(P, EPS, 1.0)) / self.temperature_)


class IsotonicOvR:
    """Hiệu chuẩn isotonic từng lớp (một-với-phần-còn-lại) rồi chuẩn hóa lại tổng = 1. Có thể đổi nhãn dự đoán."""

    def fit(self, P_val: np.ndarray, y_val: np.ndarray) -> "IsotonicOvR":
        self.models_ = []
        for k in range(P_val.shape[1]):
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(P_val[:, k], (y_val == k).astype(np.float64))
            self.models_.append(iso)
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        Q = np.column_stack([m.predict(P[:, k]) for k, m in enumerate(self.models_)])
        s = Q.sum(axis=1, keepdims=True)
        # Hàng có tổng 0 (mọi lớp bị kéo về 0) quay về xác suất gốc để vẫn là phân phối hợp lệ.
        return np.where(s > 0, Q / np.where(s > 0, s, 1.0), P)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def calibration_summary(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    return {"ece": ece_top_label(P, y, n_bins), "brier": brier_multiclass(P, y), "nll": nll(P, y)}
