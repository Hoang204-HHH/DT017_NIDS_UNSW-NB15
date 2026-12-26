"""Thí nghiệm phụ 2 - dữ liệu bổ sung: bộ UNSW-NB15 ĐẦY ĐỦ (4 tệp CSV, 2.540.044 bản ghi, 49 cột).

Mục đích: tái lập có chọn lọc con số Accuracy 99,98% (Random Forest, lành tính/độc hại) của bài báo nền.
Bảng 5 của bài báo liệt kê đúng số bản ghi từng lớp của bộ đầy đủ, và phần "feature engineering" nêu địa
chỉ IP, số cổng là đặc trưng. Ta kiểm tra: con số gần 100% phụ thuộc bao nhiêu vào (a) các cột định danh
và (b) cách chia ngẫu nhiên?

    A  chia ngẫu nhiên 80/20, GIỮ định danh (srcip, sport, dstip, dsport, stime, ltime)   <- cấu hình "dễ" nhất
    B  chia ngẫu nhiên 80/20, BỎ định danh
    C  chia THEO THỜI GIAN (70% luồng sớm nhất để học, 30% muộn nhất để chấm), bỏ định danh
    D  như C nhưng bỏ thêm bản ghi trùng và vector đặc trưng đã thấy lúc học

Mỗi cấu hình: Random Forest nhị phân, báo Accuracy/Precision/Recall/F1 (như Bảng 4 của bài báo) và tỷ lệ phát hiện
theo từng loại tấn công (như Bảng 3 của bài báo).

    python scripts/download_data.py --full
    python -m nids.fulldata             # ghi results/fulldata/fulldata_runs.json, fulldata_stats.json
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time

import numpy as np
import pandas as pd
from pandas.api.types import union_categoricals
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .config import ROOT, load_config
from .data import CLASSES, normalise_labels
from .protocols import binary_scores

RAW_FILES = [f"UNSW-NB15_{i}.csv" for i in (1, 2, 3, 4)]
FEATURE_SPEC = "NUSW-NB15_features.csv"
IDENTIFIERS = ["srcip", "sport", "dstip", "dsport", "stime", "ltime"]
NOMINAL = ["srcip", "dstip", "proto", "state", "service"]


def column_names(raw_dir) -> list[str]:
    spec = pd.read_csv(raw_dir / FEATURE_SPEC, encoding="latin-1")
    return [str(c).strip().lower() for c in spec["Name"]]


def _port(series: pd.Series) -> np.ndarray:
    """Cổng trong tệp gốc có cả dạng thập lục ('0x000b') và '-'. Chuyển về số; không đọc được -> -1."""
    s = series.astype(str).str.strip()
    is_hex = s.str.startswith("0x").to_numpy()
    out = pd.to_numeric(s.where(~is_hex), errors="coerce").to_numpy(dtype=np.float64)
    if is_hex.any():
        out[is_hex] = [int(v, 16) for v in s[is_hex]]
    return np.nan_to_num(out, nan=-1.0).astype(np.int32)


def _read_one(path, names: list[str]) -> pd.DataFrame:
    """Đọc một tệp và thu gọn kiểu dữ liệu ngay (float32 / int32 / category) để cả bộ vừa 8 GB RAM."""
    df = pd.read_csv(path, header=None, names=names, low_memory=False, encoding="latin-1",
                     dtype={c: str for c in NOMINAL + ["sport", "dsport", "attack_cat", "ct_ftp_cmd"]})
    df["attack_cat"] = normalise_labels(df["attack_cat"]).astype("category")   # rỗng -> Normal, 'Backdoors' -> 'Backdoor'
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(np.int8)
    df["sport"], df["dsport"] = _port(df["sport"]), _port(df["dsport"])
    for c in NOMINAL:
        # Tệp đầu có ký hiệu BOM ở ô đầu tiên (đọc theo latin-1 thành "ï»¿"): gỡ để không sinh địa chỉ IP giả.
        df[c] = df[c].fillna("-").astype(str).str.replace("ï»¿", "", regex=False).str.strip().str.lower().astype("category")
    for c in df.columns:
        if c in NOMINAL or c in ("attack_cat", "label", "sport", "dsport"):
            continue
        col = pd.to_numeric(df[c], errors="coerce").fillna(0)
        # stime/ltime là giây Unix (~1,4 tỷ): float32 không đủ chính xác, giữ int64.
        df[c] = col.astype(np.int64) if c in ("stime", "ltime") else col.astype(np.float32)
    return df


def load_full(raw_dir) -> pd.DataFrame:
    names = column_names(raw_dir)
    frames = []
    for name in RAW_FILES:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}. Hãy chạy: python scripts/download_data.py --full")
        frames.append(_read_one(path, names))
    cat_cols = NOMINAL + ["attack_cat"]
    df = pd.concat([f.drop(columns=cat_cols) for f in frames], ignore_index=True)
    for c in cat_cols:
        df[c] = union_categoricals([f[c] for f in frames])
    del frames
    gc.collect()
    return df[names]


def to_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Thay cột danh nghĩa bằng mã số nguyên (bảng mã toàn cục chỉ là đổi tên giá trị, không dùng nhãn)."""
    out = df.copy()
    for c in NOMINAL:
        out[c] = out[c].cat.codes.astype(np.int32)
    return out


def encode(fit: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Ma trận đặc trưng float32; giá trị danh nghĩa KHÔNG xuất hiện trong phần huấn luyện được thay bằng -1 ở phần chấm."""
    Xf = fit[features].to_numpy(np.float32)
    Xt = test[features].to_numpy(np.float32)
    for j, c in enumerate(features):
        if c in NOMINAL:
            seen = np.unique(fit[c].to_numpy())
            Xt[~np.isin(test[c].to_numpy(), seen), j] = -1.0
    return Xf, Xt


def evaluate(fit: pd.DataFrame, test: pd.DataFrame, features: list[str], seed: int, n_jobs: int, trees: int) -> dict:
    Xf, Xt = encode(fit, test, features)
    rf = RandomForestClassifier(n_estimators=trees, min_samples_leaf=2, max_features="sqrt", n_jobs=n_jobs, random_state=seed)
    rf.fit(Xf, fit["label"].to_numpy())
    alert = rf.predict(Xt) == 1
    is_attack = test["label"].to_numpy() == 1
    res = binary_scores(is_attack, alert)
    cats = test["attack_cat"].to_numpy()
    res["detection_rate_by_category"] = {c: float(alert[cats == c].mean()) for c in CLASSES if c != "Normal" and (cats == c).any()}
    res["test_count_by_category"] = {c: int((cats == c).sum()) for c in CLASSES}
    imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    res["top_features"] = {k: round(float(v), 4) for k, v in imp.head(6).items()}
    res["identifier_importance_share"] = float(imp[[f for f in features if f in IDENTIFIERS]].sum())
    del rf, Xf, Xt
    gc.collect()
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    ap.add_argument("--train-cap", type=int, default=400_000, help="số bản ghi huấn luyện tối đa (lấy mẫu phân tầng) cho vừa RAM")
    ap.add_argument("--trees", type=int, default=100)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    out_dir = ROOT / cfg["results_dir"] / "fulldata"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    raw = load_full(raw_dir)
    all_features = [c for c in raw.columns if c not in ("attack_cat", "label")]
    no_id = [c for c in all_features if c not in IDENTIFIERS]
    counts = raw["attack_cat"].value_counts()
    by_ip = raw.groupby("srcip", observed=True)["label"].agg(["mean", "size"]).sort_values("size", ascending=False)
    attack_ips = by_ip[by_ip["mean"] > 0.5]
    df = to_codes(raw)
    df["attack_cat"] = raw["attack_cat"].astype(str).to_numpy()
    del raw
    gc.collect()
    stats = {
        "rows": int(len(df)), "columns": int(df.shape[1]), "load_seconds": time.perf_counter() - t0,
        "class_counts": {c: int(counts.get(c, 0)) for c in CLASSES},
        "normal_share": float((df["label"] == 0).mean()),
        "duplicate_rows_without_identifiers": int(df.duplicated(subset=no_id + ["attack_cat"]).sum()),
        "distinct_srcip": int(len(by_ip)), "distinct_dstip": int(df["dstip"].nunique()),
        "srcip_mostly_attack": {"n_ips": int(len(attack_ips)), "rows": int(attack_ips["size"].sum()),
                                "share_of_all_attack_rows": float((attack_ips["mean"] * attack_ips["size"]).sum() / (df["label"] == 1).sum())},
        "attack_share_by_srcip_top": [{"srcip": str(i), "attack_share": round(float(r["mean"]), 4), "rows": int(r["size"])}
                                      for i, r in by_ip.head(10).iterrows()],
        "n_features_with_identifiers": len(all_features), "n_features_without_identifiers": len(no_id),
        "train_cap": args.train_cap, "trees": args.trees,
    }
    (out_dir / "fulldata_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã nạp {len(df):,} bản ghi trong {stats['load_seconds']:.0f}s; Normal = {stats['normal_share']:.2%}; "
          f"trùng (không tính định danh) = {stats['duplicate_rows_without_identifiers']:,}", flush=True)

    order = np.argsort(df["stime"].to_numpy(), kind="stable")
    cut = int(len(df) * 0.7)
    early, late = df.iloc[order[:cut]], df.iloc[order[cut:]]
    dedup_early = early.drop_duplicates(subset=no_id + ["attack_cat"])
    seen = set(pd.util.hash_pandas_object(dedup_early[no_id], index=False))
    late_new = late.loc[~pd.util.hash_pandas_object(late[no_id], index=False).isin(seen).to_numpy()]
    dedup_late = late_new.drop_duplicates(subset=no_id + ["attack_cat"])
    del seen, late_new
    gc.collect()

    def cap(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
        if len(frame) <= args.train_cap:
            return frame
        return train_test_split(frame, train_size=args.train_cap, stratify=frame["attack_cat"], random_state=seed)[0]

    out_path = out_dir / "fulldata_runs.json"
    runs = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done = {(r["setting"], r["seed"]) for r in runs}
    for seed in args.seeds:
        rand_fit, rand_test = train_test_split(df, test_size=0.2, stratify=df["attack_cat"], random_state=seed)
        rand_fit = cap(rand_fit, seed)
        settings = [
            ("A", "chia ngẫu nhiên, giữ IP/cổng/thời gian", rand_fit, rand_test, all_features),
            ("B", "chia ngẫu nhiên, bỏ định danh", rand_fit, rand_test, no_id),
            ("C", "chia theo thời gian, bỏ định danh", cap(early, seed), late, no_id),
            ("D", "như C + loại trùng và vector đã thấy", cap(dedup_early, seed), dedup_late, no_id),
        ]
        for key, name, fit, test, feats in settings:
            if (key, seed) in done:
                continue
            t0 = time.perf_counter()
            res = evaluate(fit, test, feats, seed, cfg.get("n_jobs", 4), args.trees)
            runs.append({"setting": key, "setting_name": name, "seed": seed, "n_fit": int(len(fit)), "n_test": int(len(test)),
                         "n_features": len(feats), "seconds": time.perf_counter() - t0, **res})
            out_path.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"seed={seed} {key} · {name}: acc={res['accuracy']:.4%} P={res['precision']:.4%} R={res['recall']:.4%} "
                  f"F1={res['f1']:.4%} FAR={res['false_alarm_rate']:.4%}", flush=True)
        del rand_fit, rand_test
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
