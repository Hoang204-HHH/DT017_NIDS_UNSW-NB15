"""Kiểm tra tính phân biệt của đặc trưng và đo lại ablation TTL trên các mẫu chưa thấy.

Chạy python -m nids.audit sau khi đã có kết quả main và no_ttl.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .data import FEATURES, CLASSES, clean_partitions, load_csv, split_train_val
from .metrics import confusion, macro_f1


def keys(data, cols):
    return pd.util.hash_pandas_object(data[cols], index=False)


def score(path, keep):
    with np.load(path / "preds.npz") as z:
        return macro_f1(confusion(z["y_test"][keep], z["P_test"][keep].argmax(axis=1), len(CLASSES)))


def main():
    cfg = load_config()
    d = cfg["data"]
    src = ROOT / d["raw_dir"]
    res = ROOT / cfg["results_dir"]
    out = res / "tables"
    out.mkdir(parents=True, exist_ok=True)
    train, test, _ = clean_partitions(load_csv(src / d["train_file"]), load_csv(src / d["test_file"]))
    stats = []
    for name, data in [("train", train), ("test", test)]:
        counts = keys(data, FEATURES).value_counts()
        stats.append(dict(split=name, rows=len(data), distinct=len(counts),
                          conflicting_vectors=int((counts > 1).sum()),
                          conflicting_rows=int(counts[counts > 1].sum()),
                          accuracy_upper_bound=len(counts) / len(data)))
    pd.DataFrame(stats).to_csv(out / "vector_conflicts.csv", index=False)
    cols = [c for c in FEATURES if c not in {"sttl", "dttl", "ct_state_ttl"}]
    h, k = keys(train, cols), keys(test, cols)
    keep = (~k.isin(h)).to_numpy()
    records = []
    for seed in cfg["seeds"][:3]:
        fit, val = split_train_val(train, seed, d["val_fraction"])
        a, b = set(keys(fit, cols)), set(keys(val, cols))
        for model in cfg["models"]:
            name = f"{model}-base-s{seed}"
            orig = score(res / "raw" / name, keep)
            reduced = score(res / "raw" / ("no_ttl-" + name), keep)
            records.append(dict(seed=seed, model=model, fit_val=len(a & b), fit_test=len(a & set(k)),
                                val_test=len(b & set(k)), train_test=len(set(h) & set(k)),
                                test_unseen=int(keep.sum()), f1_all=orig, f1_no_ttl=reduced, delta=reduced-orig))
    df = pd.DataFrame(records)
    df.to_csv(out / "ttl_unseen.csv", index=False)
    print(pd.DataFrame(stats).to_string(index=False))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
