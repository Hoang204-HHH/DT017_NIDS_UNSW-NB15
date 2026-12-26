"""Dữ liệu tổng hợp nhỏ có cùng schema UNSW-NB15 để kiểm thử chạy được cả khi chưa tải dữ liệu thật."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nids.data import CATEGORICAL, CLASSES, FEATURES, NUMERIC  # noqa: E402


def make_synthetic(n_per_class: int = 60, seed: int = 0, states=("FIN", "INT", "CON")) -> pd.DataFrame:
    """Mỗi lớp là một cụm Gauss lệch nhau ở vài đặc trưng số + phân phối proto/service riêng."""
    rng = np.random.default_rng(seed)
    frames = []
    for k, cls in enumerate(CLASSES):
        df = pd.DataFrame(np.abs(rng.normal(loc=5.0, scale=1.0, size=(n_per_class, len(NUMERIC)))), columns=NUMERIC)
        df["sbytes"] = np.abs(rng.normal(200 + 400 * k, 30, n_per_class))
        df["sttl"] = np.abs(rng.normal(30 + 20 * k, 2, n_per_class))
        df["dur"] = np.abs(rng.normal(0.1 + 0.3 * k, 0.02, n_per_class))
        df["proto"] = rng.choice(["tcp", "udp"], n_per_class, p=[0.7, 0.3] if k % 2 else [0.3, 0.7])
        df["service"] = rng.choice(["-", "http", "dns"], n_per_class)
        df["state"] = rng.choice(list(states), n_per_class)
        df["attack_cat"] = cls
        df["label"] = int(cls != "Normal")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out.insert(0, "id", np.arange(1, len(out) + 1))
    return out[["id"] + FEATURES + ["attack_cat", "label"]]


@pytest.fixture
def synthetic() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture
def tiny_cfg() -> dict:
    return {
        "preprocess": {"signed_log1p": True, "min_category_frequency": 5},
        "models": {
            "lr": {"C": 1.0, "max_iter": 300},
            "rf": {"n_estimators": 20, "min_samples_leaf": 1, "max_features": "sqrt"},
            "xgb": {"n_estimators": 20, "learning_rate": 0.3, "max_depth": 3, "subsample": 1.0,
                    "colsample_bytree": 1.0, "min_child_weight": 1},
        },
        "n_jobs": 1,
    }


REAL_TRAIN = ROOT / "data" / "raw" / "UNSW_NB15_training-set.csv"
REAL_TEST = ROOT / "data" / "raw" / "UNSW_NB15_testing-set.csv"
needs_real_data = pytest.mark.skipif(not (REAL_TRAIN.exists() and REAL_TEST.exists()),
                                     reason="chưa tải UNSW-NB15 (python scripts/download_data.py)")
