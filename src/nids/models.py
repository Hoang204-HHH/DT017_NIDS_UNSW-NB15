"""Ba bộ phân loại đa lớp của đề tài, biến thể có trọng số lớp và nhóm mô hình đối chứng.

Nhóm đối chứng (REFERENCE_MODELS) là các họ mô hình xuất hiện trong Bảng 4 của bài báo nền (cây quyết định kiểu
C4.5, Naive Bayes, k-NN, AdaBoost, mạng nơ-ron) - chạy trên CÙNG pipeline và CÙNG các tập đã làm sạch để so sánh công bằng.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from .features import make_preprocessor

MODEL_NAMES = ("lr", "rf", "xgb")
REFERENCE_MODELS = ("dt", "nb", "knn", "ada", "mlp")
ALL_MODELS = MODEL_NAMES + REFERENCE_MODELS
MODEL_LABELS = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost",
                "dt": "Decision Tree (entropy)", "nb": "Gaussian Naive Bayes", "knn": "k-NN (k = 5)",
                "ada": "AdaBoost", "mlp": "MLP (mạng nơ-ron)"}


def make_classifier(name: str, params: dict, seed: int, class_weight: str | None, n_jobs: int, n_classes: int):
    if name == "lr":
        return LogisticRegression(
            C=params["C"], max_iter=params["max_iter"], solver="lbfgs",
            class_weight=class_weight, random_state=seed,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"], min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"], class_weight=class_weight,
            n_jobs=n_jobs, random_state=seed,
        )
    if name == "xgb":
        from xgboost import XGBClassifier  # nhập trễ để các mô-đun khác không phụ thuộc xgboost

        return XGBClassifier(
            objective="multi:softprob", num_class=n_classes, tree_method="hist", device="cpu",
            n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
            max_depth=params["max_depth"], subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"], min_child_weight=params["min_child_weight"],
            n_jobs=n_jobs, random_state=seed, verbosity=0,
        )
    if name in REFERENCE_MODELS and class_weight is not None:
        raise ValueError("Mô hình đối chứng chỉ chạy ở biến thể gốc (không trọng số lớp).")
    if name == "dt":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(criterion=params["criterion"], min_samples_leaf=params["min_samples_leaf"], random_state=seed)
    if name == "nb":
        from sklearn.naive_bayes import GaussianNB

        return GaussianNB(var_smoothing=params["var_smoothing"])
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(n_neighbors=params["n_neighbors"], n_jobs=n_jobs)
    if name == "ada":
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier

        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=params["max_depth"], random_state=seed),
                                  n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
                                  algorithm="SAMME", random_state=seed)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(hidden_layer_sizes=tuple(params["hidden_layer_sizes"]), alpha=params["alpha"],
                             early_stopping=True, max_iter=params["max_iter"], random_state=seed)
    raise ValueError(f"Mô hình không hỗ trợ: {name!r} (chọn một trong {ALL_MODELS})")


def build_pipeline(name: str, cfg: dict, seed: int, class_weight: str | None, n_classes: int,
                   numeric: list[str] | None = None, categorical: list[str] | None = None) -> Pipeline:
    prep = make_preprocessor(
        numeric=numeric, categorical=categorical,
        use_log=cfg["preprocess"]["signed_log1p"],
        min_frequency=cfg["preprocess"]["min_category_frequency"],
    )
    params = cfg["models"][name] if name in cfg["models"] else cfg["reference_models"][name]
    clf = make_classifier(name, params, seed, class_weight, cfg.get("n_jobs", 1), n_classes)
    return Pipeline([("prep", prep), ("clf", clf)])


def fit_pipeline(pipe: Pipeline, X, y: np.ndarray, name: str, class_weight: str | None) -> Pipeline:
    """Huấn luyện. XGBoost không có tham số class_weight nên trọng số 'balanced' được truyền theo mẫu."""
    fit_params = {}
    if name == "xgb" and class_weight == "balanced":
        fit_params["clf__sample_weight"] = compute_sample_weight("balanced", y)
    # Bản XGBoost cho Windows được biên dịch kèm CUDA: khi GPU của máy đang bận, lời gọi kiểm tra CUDA có thể báo lỗi
    # thoáng qua dù huấn luyện trên CPU. Thử lại tối đa 3 lần; seed cố định nên mô hình thu được không đổi.
    for attempt in range(3):
        try:
            pipe.fit(X, y, **fit_params)
            break
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ != "XGBoostError" or "cuda" not in str(exc).lower() or attempt == 2:
                raise
            time.sleep(2.0)
    return pipe


def set_inference_threads(pipe: Pipeline, threads: int) -> None:
    """Giới hạn số luồng khi đo độ trễ suy luận (mô phỏng thiết bị biên)."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "n_jobs"):
        clf.set_params(n_jobs=threads)
