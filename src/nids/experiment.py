"""Chạy ma trận thí nghiệm có kiểm soát: mô hình x biến thể x seed.

Mỗi lần chạy ghi vào ``results/raw/<run_id>/``:
    result.json   cấu hình, seed, số mẫu, thời gian, tài nguyên và MỌI chỉ số (không lọc bớt)
    preds.npz     xác suất gốc trên validation/test (để dựng lại bảng, hình, kiểm định mà không cần huấn luyện lại)
và ghi song song vào MLflow (``results/mlruns``) nếu thư viện có sẵn.

Ví dụ:
    python -m nids.experiment                          # toàn bộ ma trận trong configs/default.yaml
    python -m nids.experiment --models lr --seeds 11   # một ô của ma trận
    python -m nids.experiment --tag no_ttl --drop-features sttl dttl ct_state_ttl --variants base
    python -m nids.experiment --tag ref --models dt nb knn ada mlp --variants base --seeds 11 22 33
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import psutil

from . import __version__
from .calibration import IsotonicOvR, TemperatureScaler, calibration_summary
from .config import ROOT, load_config
from .data import CATEGORICAL, CLASSES, NUMERIC, clean_partitions, get_xy, load_csv, split_train_val, assert_no_leakage
from .latency import measure_latency
from .metrics import alert_metrics, choose_threshold_youden, macro_f1, confusion, summarise
from .models import ALL_MODELS, MODEL_NAMES, build_pipeline, fit_pipeline, set_inference_threads


def environment_info() -> dict:
    import sklearn, pandas, scipy  # noqa: E401

    info = {
        "nids_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "numpy": np.__version__, "pandas": pandas.__version__, "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__, "joblib": joblib.__version__,
    }
    try:
        import xgboost
        info["xgboost"] = xgboost.__version__
    except ImportError:
        info["xgboost"] = None
    try:
        import mlflow
        info["mlflow"] = mlflow.__version__
    except ImportError:
        info["mlflow"] = None
    return info


def run_id_of(model: str, variant: str, seed: int, tag: str | None) -> str:
    base = f"{model}-{variant}-s{seed}"
    return f"{tag}-{base}" if tag else base


def _mlflow_log(cfg: dict, run_id: str, result: dict, result_path: Path, enabled: bool) -> None:
    if not enabled:
        return
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri((ROOT / cfg["results_dir"] / "mlruns").as_uri())
    mlflow.set_experiment("DT017-NIDS-UNSW-NB15")
    with mlflow.start_run(run_name=run_id):
        mlflow.log_params({
            "model": result["model"], "variant": result["variant"], "seed": result["seed"],
            "class_weight": str(result["class_weight"]), "tag": str(result["tag"]),
            "dropped_features": ",".join(result["dropped_features"]) or "-",
            **{f"hp_{k}": v for k, v in result["hyperparameters"].items()},
            "n_fit": result["n_fit"], "n_val": result["n_val"], "n_test": result["n_test"],
        })
        t, lat, cal = result["test"], result["latency"], result["calibration"]
        mlflow.log_metrics({
            "test_macro_f1": t["macro_f1"], "test_accuracy": t["accuracy"],
            "test_balanced_accuracy": t["balanced_accuracy"], "test_roc_auc_ovr_macro": t["roc_auc_ovr_macro"],
            "val_macro_f1": result["val_macro_f1"],
            "ece_raw": cal["raw"]["ece"], "ece_temperature": cal["temperature"]["ece"],
            "brier_temperature": cal["temperature"]["brier"], "temperature": cal["temperature_value"],
            "alert_detection_rate": result["alert"]["detection_rate"],
            "alert_false_alarm_rate": result["alert"]["false_alarm_rate"],
            "latency_single_median_ms": lat["single_median_ms"], "latency_batch_us_per_flow": lat["batch_us_per_flow"],
            "train_seconds": result["train_seconds"], "model_size_mb": result["model_size_mb"],
            **{f"recall_{c}": v for c, v in t["per_class_recall"].items()},
        })
        mlflow.log_artifact(str(result_path))


def run_one(cfg: dict, splits: dict, model: str, variant: dict, seed: int, tag: str | None,
            drop_features: list[str], out_root: Path, save_model: bool, use_mlflow: bool, force: bool) -> dict | None:
    run_id = run_id_of(model, variant["name"], seed, tag)
    out_dir = out_root / run_id
    result_path = out_dir / "result.json"
    if result_path.exists() and not force:
        print(f"[bỏ qua] {run_id} (đã có kết quả)")
        return None
    out_dir.mkdir(parents=True, exist_ok=True)

    X_fit, y_fit = get_xy(splits["fit"])
    X_val, y_val = get_xy(splits["val"])
    X_test, y_test = get_xy(splits["test"])
    numeric = [c for c in NUMERIC if c not in drop_features]
    categorical = [c for c in CATEGORICAL if c not in drop_features]
    n_classes = len(CLASSES)

    pipe = build_pipeline(model, cfg, seed, variant["class_weight"], n_classes, numeric, categorical)
    proc = psutil.Process(os.getpid())
    t0 = time.perf_counter()
    fit_pipeline(pipe, X_fit, y_fit, model, variant["class_weight"])
    train_seconds = time.perf_counter() - t0
    rss_after_fit_mb = proc.memory_info().rss / 2**20

    P_val = pipe.predict_proba(X_val)
    t0 = time.perf_counter()
    P_test = pipe.predict_proba(X_test)
    test_inference_seconds = time.perf_counter() - t0

    # Hiệu chuẩn: tham số chỉ học trên validation.
    bins = cfg["calibration"]["ece_bins"]
    temp = TemperatureScaler().fit(P_val, y_val)
    iso = IsotonicOvR().fit(P_val, y_val)
    P_test_temp, P_val_temp = temp.transform(P_test), temp.transform(P_val)
    P_test_iso = iso.transform(P_test)
    calibration = {
        "temperature_value": temp.temperature_,
        "raw": calibration_summary(P_test, y_test, bins),
        "temperature": calibration_summary(P_test_temp, y_test, bins),
        "isotonic": calibration_summary(P_test_iso, y_test, bins),
        "isotonic_macro_f1": macro_f1(confusion(y_test, P_test_iso.argmax(1), n_classes)),
    }

    # Ngưỡng cảnh báo: chọn trên validation, KHÓA rồi mới chấm test.
    tau = choose_threshold_youden(y_val, P_val_temp)
    alert = alert_metrics(y_test, P_test_temp, tau)
    alert["val"] = alert_metrics(y_val, P_val_temp, tau)

    # Độ trễ: đo cả pipeline + hiệu chuẩn, với số luồng cố định (mặc định 1 lõi).
    lat_cfg = cfg["evaluation"]["latency"]
    set_inference_threads(pipe, lat_cfg["threads"])
    latency = measure_latency(lambda X: temp.transform(pipe.predict_proba(X)), X_test,
                              single_repeats=lat_cfg["single_flow_repeats"], batch_size=lat_cfg["batch_size"], seed=seed)
    latency["threads"] = lat_cfg["threads"]

    model_path = out_dir / "model.joblib"
    joblib.dump({"pipeline": pipe, "temperature": temp.temperature_, "tau": tau, "classes": CLASSES,
                 "run_id": run_id}, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / 2**20
    if not save_model:
        model_path.unlink()

    np.savez_compressed(out_dir / "preds.npz", P_val=P_val.astype(np.float32), P_test=P_test.astype(np.float32),
                        y_val=y_val.astype(np.int8), y_test=y_test.astype(np.int8))

    result = {
        "run_id": run_id, "model": model, "variant": variant["name"], "class_weight": variant["class_weight"],
        "seed": seed, "tag": tag, "dropped_features": drop_features,
        "hyperparameters": cfg["models"][model] if model in cfg["models"] else cfg["reference_models"][model],
        "n_fit": len(y_fit), "n_val": len(y_val), "n_test": len(y_test),
        "n_transformed_features": int(pipe.named_steps["prep"].transform(X_fit.iloc[:5]).shape[1]),
        "leakage_overlaps": splits["overlaps"],
        "train_seconds": train_seconds, "test_inference_seconds": test_inference_seconds,
        "rss_after_fit_mb": rss_after_fit_mb, "model_size_mb": model_size_mb,
        "val_macro_f1": macro_f1(confusion(y_val, P_val.argmax(1), n_classes)),
        "test": summarise(y_test, P_test_temp, CLASSES),
        "calibration": calibration, "alert": alert, "latency": latency,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _mlflow_log(cfg, run_id, result, result_path, use_mlflow)
    print(f"[xong  ] {run_id}: macro-F1={result['test']['macro_f1']:.4f} acc={result['test']['accuracy']:.4f} "
          f"AUC={result['test']['roc_auc_ovr_macro']:.4f} ECE {calibration['raw']['ece']:.3f}->{calibration['temperature']['ece']:.3f} "
          f"train={train_seconds:.0f}s lat1={latency['single_median_ms']:.2f}ms")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=ALL_MODELS,
                    help="mặc định: lr rf xgb; mô hình đối chứng: dt nb knn ada mlp (dùng kèm --tag ref --variants base)")
    ap.add_argument("--variants", nargs="+", default=None, help="tên biến thể trong cấu hình (base, weighted)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--tag", default=None, help="tiền tố run_id cho thí nghiệm phụ (ablation)")
    ap.add_argument("--drop-features", nargs="*", default=[], help="bỏ các đặc trưng này khỏi đầu vào (ablation)")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--force", action="store_true", help="chạy lại dù đã có kết quả")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seeds = args.seeds or cfg["seeds"]
    variants = [v for v in cfg["variants"] if args.variants is None or v["name"] in args.variants]
    out_root = ROOT / cfg["results_dir"] / "raw"
    out_root.mkdir(parents=True, exist_ok=True)
    (ROOT / cfg["results_dir"] / "environment.json").write_text(
        json.dumps(environment_info(), ensure_ascii=False, indent=2), encoding="utf-8")

    d = cfg["data"]
    train_raw = load_csv(ROOT / d["raw_dir"] / d["train_file"])
    test_raw = load_csv(ROOT / d["raw_dir"] / d["test_file"])
    train, test, report = clean_partitions(train_raw, test_raw, dedup=d["deduplicate"],
                                           remove_cross_overlap=d["remove_cross_split_overlap"])
    del train_raw, test_raw
    (ROOT / cfg["results_dir"] / "data_cleaning_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    for seed in seeds:
        fit, val = split_train_val(train, seed=seed, val_fraction=d["val_fraction"])
        splits = {"fit": fit, "val": val, "test": test, "overlaps": assert_no_leakage(fit=fit, val=val, test=test)}
        for model in args.models:
            for variant in variants:
                run_one(cfg, splits, model, variant, seed, args.tag, list(args.drop_features), out_root,
                        save_model=(seed == cfg["primary_seed"] and args.tag is None),
                        use_mlflow=not args.no_mlflow, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
