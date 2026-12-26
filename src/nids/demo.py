"""Demo dòng lệnh: nạp mô hình đã huấn luyện (seed chính) và phân loại các luồng mạng.

    python -m nids.demo                           # 12 luồng ngẫu nhiên của tập test, mô hình XGBoost
    python -m nids.demo --model rf --n 20 --seed 3
    python -m nids.demo --csv duong_dan.csv       # tệp CSV bất kỳ có 42 cột đặc trưng UNSW-NB15

Mỗi dòng in: lớp thật (nếu có), lớp dự đoán, độ tin cậy đã hiệu chuẩn, p_attack = 1 - P(Normal) và quyết
định CẢNH BÁO theo ngưỡng tau* đã khóa từ validation.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .calibration import TemperatureScaler
from .config import ROOT, load_config
from .data import CLASSES, FEATURES, NORMAL_ID, TARGET, load_csv


def load_bundle(cfg: dict, model: str, variant: str = "base") -> dict:
    path = ROOT / cfg["results_dir"] / "raw" / f"{model}-{variant}-s{cfg['primary_seed']}" / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có mô hình {path}. Hãy chạy: python -m nids.experiment --seeds {cfg['primary_seed']}")
    return joblib.load(path)


def predict_flows(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Trả về bảng dự đoán đã hiệu chuẩn cho các luồng trong X (42 đặc trưng)."""
    scaler = TemperatureScaler()
    scaler.temperature_ = bundle["temperature"]
    P = scaler.transform(bundle["pipeline"].predict_proba(X[FEATURES]))
    pred = P.argmax(axis=1)
    p_attack = 1.0 - P[:, NORMAL_ID]
    return pd.DataFrame({
        "du_doan": [CLASSES[i] for i in pred],
        "do_tin_cay": P.max(axis=1),
        "p_attack": p_attack,
        "canh_bao": np.where(p_attack >= bundle["tau"], "CẢNH BÁO", "-"),
    }, index=X.index)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="xgb", choices=("lr", "rf", "xgb"))
    ap.add_argument("--variant", default="base", choices=("base", "weighted"))
    ap.add_argument("--csv", default=None, help="CSV đầu vào; mặc định là tập test chính thức")
    ap.add_argument("--n", type=int, default=12, help="số luồng lấy ngẫu nhiên (0 = tất cả)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    bundle = load_bundle(cfg, args.model, args.variant)
    csv = Path(args.csv) if args.csv else ROOT / cfg["data"]["raw_dir"] / cfg["data"]["test_file"]
    has_target = TARGET in pd.read_csv(csv, nrows=1).columns
    df = load_csv(csv, require_target=has_target)
    if args.n and len(df) > args.n:
        df = df.sample(n=args.n, random_state=args.seed)

    t0 = time.perf_counter()
    out = predict_flows(bundle, df)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    table = pd.concat([df[["proto", "service", "state", "sbytes", "dbytes"]], out], axis=1)
    if has_target:
        table.insert(0, "lop_that", df[TARGET])
        table["dung"] = np.where(table["lop_that"] == table["du_doan"], "✓", "✗")
    pd.set_option("display.width", 200)
    print(f"Mô hình: {bundle['run_id']}  |  T = {bundle['temperature']:.3f}  |  tau* = {bundle['tau']:.3f}")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n{len(df)} luồng trong {elapsed_ms:.1f} ms ({elapsed_ms / len(df):.3f} ms/luồng, gồm tiền xử lý + hiệu chuẩn)")
    if has_target:
        print(f"Đúng lớp: {(table['dung'] == '✓').mean():.1%}  |  cảnh báo: {(out['canh_bao'] != '-').sum()}/{len(df)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
