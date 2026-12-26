"""Chẩn đoán lệch phân phối giữa tệp train và tệp test chính thức ("adversarial validation").

Ý tưởng: gán nhãn 0 cho bản ghi thuộc train (đã làm sạch), 1 cho bản ghi thuộc test, rồi huấn luyện một bộ phân loại
phân biệt hai nguồn bằng 42 đặc trưng. Nếu hai tệp cùng phân phối, AUC (kiểm định chéo) phải xấp xỉ 0,5. AUC càng gần 1
thì train và test càng khác nhau - đây là lý do macro-F1 trên validation (tách từ train) cao hơn trên test.

Đo cho toàn bộ dữ liệu và cho riêng từng lớp (để biết lớp nào "trôi" nhiều nhất). Mốc so sánh: fit so với validation
(tách ngẫu nhiên theo nhóm từ cùng tệp train) - kỳ vọng AUC ~ 0,5.

    python -m nids.shift                # ghi results/tables/shift.csv
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .config import ROOT, load_config
from .data import CATEGORICAL, CLASSES, FEATURES, NUMERIC, TARGET, clean_partitions, load_csv, split_train_val
from .features import make_preprocessor
from .metrics import _binary_auc


def domain_auc(a: pd.DataFrame, b: pd.DataFrame, cfg: dict, seed: int, max_rows: int = 30_000) -> tuple[float, list[tuple[str, float]]]:
    """AUC kiểm định chéo 5 phần của bộ phân loại "bản ghi này thuộc a hay b?" + 5 đặc trưng tách hai nguồn mạnh nhất."""
    rng = np.random.default_rng(seed)
    a = a.iloc[rng.permutation(len(a))[:max_rows]]
    b = b.iloc[rng.permutation(len(b))[:max_rows]]
    X = pd.concat([a[FEATURES], b[FEATURES]], ignore_index=True)
    y = np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)]
    pipe = Pipeline([
        ("prep", make_preprocessor(NUMERIC, CATEGORICAL, cfg["preprocess"]["signed_log1p"], cfg["preprocess"]["min_category_frequency"])),
        ("clf", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=cfg.get("n_jobs", 4), random_state=seed)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    score = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    pipe.fit(X, y)
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
    imp.index = [n.split("__", 1)[-1] for n in imp.index]
    return _binary_auc(score, y == 1), [(k, float(v)) for k, v in imp.sort_values(ascending=False).head(5).items()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--min-class-rows", type=int, default=300, help="bỏ qua lớp có ít hơn số bản ghi này ở một trong hai tệp")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    d = cfg["data"]
    seed = cfg["primary_seed"]
    train, test, _ = clean_partitions(load_csv(ROOT / d["raw_dir"] / d["train_file"]), load_csv(ROOT / d["raw_dir"] / d["test_file"]))
    fit, val = split_train_val(train, seed=seed, val_fraction=d["val_fraction"])

    rows = []
    auc, top = domain_auc(fit, val, cfg, seed)
    rows.append({"comparison": "fit vs validation (mốc)", "class": "tất cả", "n_a": len(fit), "n_b": len(val), "domain_auc": auc,
                 "top_features": "; ".join(f"{k} ({v:.3f})" for k, v in top)})
    auc, top = domain_auc(train, test, cfg, seed)
    rows.append({"comparison": "train vs test", "class": "tất cả", "n_a": len(train), "n_b": len(test), "domain_auc": auc,
                 "top_features": "; ".join(f"{k} ({v:.3f})" for k, v in top)})
    for c in CLASSES:
        a, b = train[train[TARGET] == c], test[test[TARGET] == c]
        if min(len(a), len(b)) < args.min_class_rows:
            continue
        auc, top = domain_auc(a, b, cfg, seed)
        rows.append({"comparison": "train vs test", "class": c, "n_a": len(a), "n_b": len(b), "domain_auc": auc,
                     "top_features": "; ".join(f"{k} ({v:.3f})" for k, v in top)})
        va, vb = fit[fit[TARGET] == c], val[val[TARGET] == c]
        if min(len(va), len(vb)) >= args.min_class_rows:
            auc_ref, _ = domain_auc(va, vb, cfg, seed)
            rows[-1]["domain_auc_fit_vs_val"] = auc_ref

    out = ROOT / cfg["results_dir"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "shift.csv", index=False)
    print(df.drop(columns="top_features").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
