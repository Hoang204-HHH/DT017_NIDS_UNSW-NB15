"""Thí nghiệm phụ 1 - "Giao thức đánh giá làm thay đổi con số bao nhiêu?"

Cùng một mô hình, cùng siêu tham số, chỉ đổi CÁCH CHIA / LÀM SẠCH dữ liệu:

    clean    : giao thức của đề tài (loại trùng, cắt trùng chéo, tách validation theo nhóm) - lấy từ kết quả chính
    raw      : huấn luyện trên tệp train nguyên bản, chấm trên tệp test nguyên bản (giữ bản ghi trùng)
    pooled   : gộp hai tệp rồi chia ngẫu nhiên 80/20 có phân tầng (cách làm phổ biến; bản ghi trùng nằm cả hai phía)

Đồng thời tái lập có chọn lọc bài báo nền (Ali, 2025): Random Forest NHỊ PHÂN (lành tính / độc hại),
báo Accuracy / Precision / Recall / F1 như Bảng 4 của bài báo, dưới từng giao thức.

    python -m nids.protocols            # ghi results/protocols/protocol_runs.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ROOT, load_config
from .data import CLASSES, NORMAL_ID, TARGET, clean_partitions, feature_hash, get_xy, load_csv, split_train_val
from .metrics import accuracy, confusion, macro_f1, per_class_recall
from .models import MODEL_NAMES, build_pipeline, fit_pipeline


def binary_scores(is_attack: np.ndarray, alert: np.ndarray) -> dict[str, float]:
    """Accuracy / Precision / Recall / F1 với lớp dương = tấn công (đúng định nghĩa trong bài báo nền)."""
    tp = int(np.sum(alert & is_attack)); fp = int(np.sum(alert & ~is_attack))
    fn = int(np.sum(~alert & is_attack)); tn = int(np.sum(~alert & ~is_attack))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def make_protocol_splits(name: str, train_raw: pd.DataFrame, test_raw: pd.DataFrame, seed: int):
    """Trả về (fit, test, thông tin trùng lặp) cho một giao thức."""
    if name == "clean":
        train, test, _ = clean_partitions(train_raw, test_raw)
        fit, _ = split_train_val(train, seed=seed)
    elif name == "raw":
        fit, test = train_raw, test_raw
    elif name == "pooled":
        pool = pd.concat([train_raw, test_raw], ignore_index=True)
        fit, test = train_test_split(pool, test_size=0.2, stratify=pool[TARGET], random_state=seed)
    else:
        raise ValueError(name)
    seen = float(feature_hash(test).isin(set(feature_hash(fit))).mean())
    return fit.reset_index(drop=True), test.reset_index(drop=True), seen


def run_multiclass(cfg, model, fit, test, seed) -> dict:
    X_fit, y_fit = get_xy(fit)
    X_test, y_test = get_xy(test)
    pipe = fit_pipeline(build_pipeline(model, cfg, seed, None, len(CLASSES)), X_fit, y_fit, model, None)
    pred = pipe.predict_proba(X_test).argmax(axis=1)
    cm = confusion(y_test, pred, len(CLASSES))
    return {
        "macro_f1": macro_f1(cm), "accuracy": accuracy(cm),
        "per_class_recall": dict(zip(CLASSES, per_class_recall(cm).round(6).tolist())),
        # Nhị phân suy ra từ mô hình đa lớp: mọi lớp khác Normal đều là "tấn công".
        "binary_from_multiclass": binary_scores(y_test != NORMAL_ID, pred != NORMAL_ID),
    }


def run_binary_rf(cfg, fit, test, seed) -> dict:
    """Bài toán của bài báo nền: RF phân biệt lành tính / độc hại (nhãn 'label' suy từ attack_cat)."""
    X_fit, y_fit = get_xy(fit)
    X_test, y_test = get_xy(test)
    pipe = build_pipeline("rf", cfg, seed, None, 2)
    pipe.fit(X_fit, (y_fit != NORMAL_ID).astype(int))
    return binary_scores(y_test != NORMAL_ID, pipe.predict(X_test) == 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    ap.add_argument("--protocols", nargs="+", default=["clean", "raw", "pooled"])
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    d = cfg["data"]
    train_raw = load_csv(ROOT / d["raw_dir"] / d["train_file"])
    test_raw = load_csv(ROOT / d["raw_dir"] / d["test_file"])
    out_dir = ROOT / cfg["results_dir"] / "protocols"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "protocol_runs.json"
    runs = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done = {(r["protocol"], r["task"], r["model"], r["seed"]) for r in runs}

    for protocol in args.protocols:
        for seed in args.seeds:
            fit, test, seen = make_protocol_splits(protocol, train_raw, test_raw, seed)
            base = {"protocol": protocol, "seed": seed, "n_fit": len(fit), "n_test": len(test),
                    "test_rows_seen_in_fit": seen}
            jobs = [("multiclass", m) for m in args.models] + [("binary", "rf")]
            for task, model in jobs:
                if (protocol, task, model, seed) in done:
                    continue
                t0 = time.perf_counter()
                res = run_binary_rf(cfg, fit, test, seed) if task == "binary" else run_multiclass(cfg, model, fit, test, seed)
                runs.append({**base, "task": task, "model": model, "seconds": time.perf_counter() - t0, **res})
                out_path.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
                head = res["accuracy"] if task == "binary" else res["macro_f1"]
                print(f"[{protocol:6s}] seed={seed} {task:10s} {model:3s} "
                      f"{'acc' if task == 'binary' else 'macro-F1'}={head:.4f} (test đã thấy trong train: {seen:.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
