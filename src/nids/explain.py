"""Giải thích hậu kiểm: permutation importance trên tập test cho mô hình của seed chính.

Xáo trộn từng đặc trưng GỐC (trước one-hot) rồi đo mức giảm macro-F1: đặc trưng nào làm chỉ số tụt mạnh
là đặc trưng mô hình thật sự dựa vào. Dùng để soi các đặc trưng "quá mạnh" có thể là dấu vết của môi
trường mô phỏng (vd. TTL) thay vì hành vi tấn công.

    python -m nids.explain              # ghi results/tables/permutation_importance.csv
"""
from __future__ import annotations

import argparse
import sys

import joblib
import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .data import CLASSES, FEATURES, clean_partitions, get_xy, load_csv
from .metrics import confusion, macro_f1
from .models import MODEL_NAMES


def permutation_importance_macro_f1(pipe, X: pd.DataFrame, y: np.ndarray, n_repeats: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    k = len(CLASSES)
    base = macro_f1(confusion(y, pipe.predict_proba(X).argmax(axis=1), k))
    rows = []
    for feature in FEATURES:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[feature] = Xp[feature].to_numpy()[rng.permutation(len(Xp))]
            drops.append(base - macro_f1(confusion(y, pipe.predict_proba(Xp).argmax(axis=1), k)))
        rows.append({"feature": feature, "importance_mean": float(np.mean(drops)),
                     "importance_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0, "baseline_macro_f1": base})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sample", type=int, default=20000, help="số bản ghi test lấy mẫu phân tầng")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    d = cfg["data"]
    _, test, _ = clean_partitions(load_csv(ROOT / d["raw_dir"] / d["train_file"]), load_csv(ROOT / d["raw_dir"] / d["test_file"]))
    if len(test) > args.sample:
        frac = args.sample / len(test)
        test = test.groupby("attack_cat", group_keys=False).sample(frac=frac, random_state=cfg["primary_seed"])
    X, y = get_xy(test)

    frames = []
    for model in MODEL_NAMES:
        path = ROOT / cfg["results_dir"] / "raw" / f"{model}-base-s{cfg['primary_seed']}" / "model.joblib"
        if not path.exists():
            print(f"[thiếu] {path.name} của {model} - hãy chạy python -m nids.experiment trước")
            continue
        pipe = joblib.load(path)["pipeline"]
        imp = permutation_importance_macro_f1(pipe, X, y, args.repeats, cfg["primary_seed"])
        imp.insert(0, "model", model)
        frames.append(imp)
        top = imp.sort_values("importance_mean", ascending=False).head(5)
        print(model, "->", ", ".join(f"{f} ({v:.3f})" for f, v in zip(top.feature, top.importance_mean)))
    if frames:
        out = ROOT / cfg["results_dir"] / "tables" / "permutation_importance.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
