"""Bộ dữ liệu thứ hai: TON_IoT (tệp mạng train_test_network.csv, 211.043 luồng, 10 lớp).

Mục đích: kiểm tra kết luận của đề tài có lặp lại trên một bộ dữ liệu KHÁC (testbed IoT/IIoT, đặc trưng Zeek) hay không,
bằng đúng pipeline của UNSW-NB15: bỏ định danh, loại trùng, tách theo nhóm vector đặc trưng, tiền xử lý trong Pipeline,
hiệu chuẩn trên validation, chấm một lần trên test.

Tệp này không có phân hoạch train/test chính thức, nên mỗi seed chia 60/20/20 (fit/validation/test) có phân tầng và theo nhóm.

    sạch   : bỏ src_ip, src_port, dst_ip, dst_port và các chuỗi đặc thù testbed; loại trùng; tách theo nhóm   <- giao thức đề tài
    ngây thơ: giữ mọi cột (kể cả IP/cổng), không loại trùng, chia ngẫu nhiên theo dòng 80/20 (chỉ Random Forest) <- để đối chiếu

    python scripts/download_data.py --toniot
    python -m nids.toniot               # ghi results/toniot/toniot_runs.json, toniot_stats.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .calibration import TemperatureScaler, calibration_summary
from .config import ROOT, load_config
from .metrics import alert_metrics, choose_threshold_youden, confusion, macro_f1, summarise
from .models import MODEL_NAMES, build_pipeline, fit_pipeline

FILE = "toniot/train_test_network.csv"
TARGET = "type"
# "normal" đứng đầu để chỉ số lớp 0 = lưu lượng bình thường (giống NORMAL_ID của UNSW-NB15).
CLASSES = ["normal", "scanning", "dos", "ddos", "injection", "password", "xss", "backdoor", "ransomware", "mitm"]
IDENTIFIERS = ["src_ip", "src_port", "dst_ip", "dst_port"]
TESTBED_STRINGS = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent"]
NUMERIC = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
           "http_request_body_len", "http_response_body_len"]
CATEGORICAL = ["proto", "service", "conn_state", "dns_qclass", "dns_qtype", "dns_rcode", "dns_AA", "dns_RD", "dns_RA",
               "dns_rejected", "ssl_version", "ssl_cipher", "ssl_resumed", "ssl_established", "http_trans_depth",
               "http_method", "http_version", "http_status_code", "http_orig_mime_types", "http_resp_mime_types",
               "weird_name", "weird_addl", "weird_notice"]
FEATURES = NUMERIC + CATEGORICAL


def load(raw_dir) -> pd.DataFrame:
    path = raw_dir / FILE
    if not path.exists():
        raise FileNotFoundError(f"Thiếu {path}. Hãy chạy: python scripts/download_data.py --toniot")
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in FEATURES + IDENTIFIERS + TESTBED_STRINGS + [TARGET, "label"] if c not in df.columns]
    if missing:
        raise ValueError(f"Tệp TON_IoT thiếu cột: {missing}")
    unknown = sorted(set(df[TARGET]) - set(CLASSES))
    if unknown:
        raise ValueError(f"Nhãn lạ trong TON_IoT: {unknown}")
    for c in CATEGORICAL + IDENTIFIERS + TESTBED_STRINGS:
        df[c] = df[c].astype(str).str.strip()
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Bỏ định danh, loại trùng theo (đặc trưng, nhãn); trả về dữ liệu sạch + thống kê."""
    key = FEATURES + [TARGET]
    dedup = df.drop_duplicates(subset=key).reset_index(drop=True)
    groups = pd.util.hash_pandas_object(dedup[FEATURES], index=False)
    labels_per_vector = dedup.groupby(groups.to_numpy())[TARGET].nunique()
    raw_counts, fin_counts = df[TARGET].value_counts(), dedup[TARGET].value_counts()
    stats = {
        "raw_rows": int(len(df)), "columns": int(df.shape[1]), "final_rows": int(len(dedup)),
        "duplicate_rows_removed": int(len(df) - len(dedup)),
        "duplicate_share": float(1 - len(dedup) / len(df)),
        "conflicting_feature_vectors": int((labels_per_vector > 1).sum()),
        "n_features": len(FEATURES), "n_numeric": len(NUMERIC), "n_categorical": len(CATEGORICAL),
        "dropped_identifiers": IDENTIFIERS, "dropped_testbed_strings": TESTBED_STRINGS,
        "class_counts_raw": {c: int(raw_counts.get(c, 0)) for c in CLASSES},
        "class_counts_final": {c: int(fin_counts.get(c, 0)) for c in CLASSES},
        "distinct_src_ip": int(df["src_ip"].nunique()),
        "attack_share_by_src_ip_top": (df.groupby("src_ip")["label"].agg(["mean", "size"]).sort_values("size", ascending=False)
                                       .head(8).round(4).reset_index().to_dict("records")),
    }
    return dedup, stats


def split_60_20_20(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tách fit/validation/test có phân tầng theo lớp và theo nhóm vector đặc trưng (không vector nào nằm ở hai phần)."""
    y = df[TARGET].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    g = pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy()
    rest_idx, test_idx = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(df, y, g))
    fit_rel, val_rel = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed).split(rest_idx, y[rest_idx], g[rest_idx]))
    fit_idx, val_idx = rest_idx[fit_rel], rest_idx[val_rel]
    parts = df.iloc[fit_idx], df.iloc[val_idx], df.iloc[test_idx]
    hashes = [set(g[i]) for i in (fit_idx, val_idx, test_idx)]
    if hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2]:
        raise RuntimeError("Rò rỉ: có vector đặc trưng nằm ở hai phần của TON_IoT")
    return parts


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return df[FEATURES], df[TARGET].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


def run_clean(cfg: dict, splits, model: str, variant: dict, seed: int) -> dict:
    (X_fit, y_fit), (X_val, y_val), (X_test, y_test) = (xy(p) for p in splits)
    pipe = build_pipeline(model, cfg, seed, variant["class_weight"], len(CLASSES), NUMERIC, CATEGORICAL)
    t0 = time.perf_counter()
    fit_pipeline(pipe, X_fit, y_fit, model, variant["class_weight"])
    train_seconds = time.perf_counter() - t0
    P_val, P_test = pipe.predict_proba(X_val), pipe.predict_proba(X_test)
    bins = cfg["calibration"]["ece_bins"]
    temp = TemperatureScaler().fit(P_val, y_val)
    P_test_temp, P_val_temp = temp.transform(P_test), temp.transform(P_val)
    tau = choose_threshold_youden(y_val, P_val_temp)
    return {
        "protocol": "clean", "model": model, "variant": variant["name"], "seed": seed,
        "n_fit": len(y_fit), "n_val": len(y_val), "n_test": len(y_test), "train_seconds": train_seconds,
        "val_macro_f1": macro_f1(confusion(y_val, P_val.argmax(1), len(CLASSES))),
        "temperature": temp.temperature_,
        "ece_raw": calibration_summary(P_test, y_test, bins)["ece"],
        "ece_temperature": calibration_summary(P_test_temp, y_test, bins)["ece"],
        "alert": alert_metrics(y_test, P_test_temp, tau),
        "test": summarise(y_test, P_test_temp, CLASSES),
    }


def run_naive_rf(cfg: dict, df: pd.DataFrame, seed: int) -> dict:
    """Giao thức "ngây thơ": mọi cột làm đặc trưng (kể cả IP/cổng), không loại trùng, chia ngẫu nhiên theo dòng."""
    cols = IDENTIFIERS + TESTBED_STRINGS + FEATURES
    fit, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=seed)
    Xf, Xt = fit[cols].copy(), test[cols].copy()
    for c in cols:
        if Xf[c].dtype == object:
            codes = {v: i for i, v in enumerate(pd.unique(Xf[c]))}
            Xf[c] = Xf[c].map(codes).astype(np.int32)
            Xt[c] = Xt[c].map(codes).fillna(-1).astype(np.int32)
    y_map = {c: i for i, c in enumerate(CLASSES)}
    p = cfg["models"]["rf"]
    rf = RandomForestClassifier(n_estimators=p["n_estimators"], min_samples_leaf=p["min_samples_leaf"],
                                max_features=p["max_features"], n_jobs=cfg.get("n_jobs", 4), random_state=seed)
    t0 = time.perf_counter()
    rf.fit(Xf.to_numpy(np.float64), fit[TARGET].map(y_map).to_numpy())
    P = np.zeros((len(test), len(CLASSES)))
    P[:, rf.classes_] = rf.predict_proba(Xt.to_numpy(np.float64))
    seen = float(pd.util.hash_pandas_object(test[FEATURES], index=False)
                 .isin(set(pd.util.hash_pandas_object(fit[FEATURES], index=False))).mean())
    imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False)
    return {
        "protocol": "naive", "model": "rf", "variant": "base", "seed": seed, "n_fit": len(fit), "n_test": len(test),
        "train_seconds": time.perf_counter() - t0, "test_rows_seen_in_fit": seen,
        "top_features": {k: round(float(v), 4) for k, v in imp.head(6).items()},
        "test": summarise(test[TARGET].map(y_map).to_numpy(), P, CLASSES),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    ap.add_argument("--variants", nargs="+", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out_dir = ROOT / cfg["results_dir"] / "toniot"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load(ROOT / cfg["data"]["raw_dir"])
    data, stats = clean(df)
    (out_dir / "toniot_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TON_IoT: {stats['raw_rows']:,} bản ghi -> {stats['final_rows']:,} sau loại trùng "
          f"({stats['duplicate_share']:.1%} là bản sao khi bỏ định danh)")

    out_path = out_dir / "toniot_runs.json"
    runs = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done = {(r["protocol"], r["model"], r["variant"], r["seed"]) for r in runs}
    variants = [v for v in cfg["variants"] if args.variants is None or v["name"] in args.variants]

    for seed in args.seeds:
        splits = split_60_20_20(data, seed)
        jobs = [("clean", m, v) for m in args.models for v in variants] + [("naive", "rf", {"name": "base", "class_weight": None})]
        for protocol, model, variant in jobs:
            if (protocol, model, variant["name"], seed) in done:
                continue
            res = run_naive_rf(cfg, df, seed) if protocol == "naive" else run_clean(cfg, splits, model, variant, seed)
            runs.append(res)
            out_path.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{protocol:5s}] seed={seed} {model:3s} {variant['name']:8s} macro-F1={res['test']['macro_f1']:.4f} "
                  f"acc={res['test']['accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
