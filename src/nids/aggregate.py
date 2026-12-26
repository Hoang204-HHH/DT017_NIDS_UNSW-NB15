"""Gom MỌI lần chạy trong results/raw thành bảng tổng hợp + thống kê suy luận.

Không có bước "chọn lần chạy đẹp": mọi seed đều vào trung bình ± độ lệch chuẩn; bảng runs.csv giữ từng lần.

    python -m nids.aggregate            # ghi results/tables/*.csv và results/summary.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import TemperatureScaler, calibration_summary, reliability_bins
from .config import ROOT, load_config
from .data import CLASSES, NORMAL_ID
from .metrics import (bootstrap_metric_matrix, confusion, mcnemar_exact, paired_bootstrap_pvalue, percentile_ci,
                      roc_auc_ovr, stratified_bootstrap_indices)
from .models import ALL_MODELS, MODEL_LABELS

CONFIG_ORDER = [("lr", "base"), ("lr", "weighted"), ("rf", "base"), ("rf", "weighted"), ("xgb", "base"), ("xgb", "weighted")]
VARIANT_LABELS = {"base": "gốc", "weighted": "có trọng số lớp"}
RARE_CLASSES = ["Analysis", "Backdoor", "Shellcode", "Worms"]          # bốn lớp ít mẫu nhất (giả thuyết H2)
BOOT_NAMES = ["macro_f1", "accuracy"] + [f"recall_{c}" for c in CLASSES] + ["recall_rare4"]


def config_label(model: str, variant: str) -> str:
    return f"{MODEL_LABELS[model]} ({VARIANT_LABELS[variant]})"


def load_runs(raw_dir: Path, tag: str | None = None) -> list[dict]:
    runs = []
    for path in sorted(raw_dir.glob("*/result.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("tag") == tag:
            r["_dir"] = path.parent
            runs.append(r)
    return runs


def load_preds(run: dict) -> dict[str, np.ndarray]:
    z = np.load(run["_dir"] / "preds.npz")
    return {k: z[k].astype(np.float64) if k.startswith("P_") else z[k].astype(np.int64) for k in z.files}


def mean_std(values) -> tuple[float, float]:
    a = np.asarray(list(values), dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def runs_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        t, c, a, lat = r["test"], r["calibration"], r["alert"], r["latency"]
        row = {
            "run_id": r["run_id"], "model": r["model"], "variant": r["variant"], "seed": r["seed"],
            "n_fit": r["n_fit"], "n_val": r["n_val"], "n_test": r["n_test"],
            "val_macro_f1": r["val_macro_f1"], "macro_f1": t["macro_f1"], "accuracy": t["accuracy"],
            "balanced_accuracy": t["balanced_accuracy"], "macro_precision": t["macro_precision"],
            "roc_auc_ovr_macro": t["roc_auc_ovr_macro"],
            "temperature": c["temperature_value"],
            "ece_raw": c["raw"]["ece"], "ece_temperature": c["temperature"]["ece"], "ece_isotonic": c["isotonic"]["ece"],
            "brier_raw": c["raw"]["brier"], "brier_temperature": c["temperature"]["brier"], "brier_isotonic": c["isotonic"]["brier"],
            "nll_raw": c["raw"]["nll"], "nll_temperature": c["temperature"]["nll"], "nll_isotonic": c["isotonic"]["nll"],
            "isotonic_macro_f1": c["isotonic_macro_f1"],
            "tau": a["tau"], "detection_rate": a["detection_rate"], "false_alarm_rate": a["false_alarm_rate"],
            "alert_precision": a["alert_precision"],
            "val_detection_rate": a["val"]["detection_rate"], "val_false_alarm_rate": a["val"]["false_alarm_rate"],
            "train_seconds": r["train_seconds"], "test_inference_seconds": r["test_inference_seconds"],
            "latency_single_median_ms": lat["single_median_ms"], "latency_single_p95_ms": lat["single_p95_ms"],
            "latency_batch_us_per_flow": lat["batch_us_per_flow"], "throughput_flows_per_s": lat["batch_flows_per_s"],
            "model_size_mb": r["model_size_mb"], "rss_after_fit_mb": r["rss_after_fit_mb"],
        }
        row.update({f"recall_{k}": v for k, v in t["per_class_recall"].items()})
        row.update({f"precision_{k}": v for k, v in t["per_class_precision"].items()})
        row.update({f"f1_{k}": v for k, v in t["per_class_f1"].items()})
        row["recall_rare4"] = float(np.mean([t["per_class_recall"][c] for c in RARE_CLASSES]))
        row.update({f"auc_{k}": v for k, v in t["per_class_auc"].items()})
        row.update({f"missed_{k}": v for k, v in t["attack_missed_as_normal"].items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "variant", "seed"]).reset_index(drop=True)


def summary_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Trung bình và độ lệch chuẩn (ddof = 1) qua các seed cho từng cấu hình."""
    rows = []
    for model, variant in CONFIG_ORDER:
        g = df[(df.model == model) & (df.variant == variant)]
        if g.empty:
            continue
        row = {"model": model, "variant": variant, "config": config_label(model, variant), "n_seeds": len(g)}
        for c in columns:
            row[f"{c}_mean"], row[f"{c}_std"] = mean_std(g[c])
        rows.append(row)
    return pd.DataFrame(rows)


def cross_fitted_val_calibration(runs: list[dict], n_bins: int) -> pd.DataFrame:
    """ECE trên validation đo "chéo": học T trên một nửa, chấm trên nửa còn lại (và ngược lại).

    Cho biết hiệu chuẩn có tác dụng KHI dữ liệu cùng phân phối với lúc học - mốc so với kết quả trên test.
    """
    rows = []
    for r in runs:
        p = load_preds(r)
        idx = np.arange(len(p["y_val"]))
        halves = (idx % 2 == 0, idx % 2 == 1)
        raw, cal = [], []
        for fit_mask, eval_mask in (halves, halves[::-1]):
            ts = TemperatureScaler().fit(p["P_val"][fit_mask], p["y_val"][fit_mask])
            raw.append(calibration_summary(p["P_val"][eval_mask], p["y_val"][eval_mask], n_bins)["ece"])
            cal.append(calibration_summary(ts.transform(p["P_val"][eval_mask]), p["y_val"][eval_mask], n_bins)["ece"])
        rows.append({"model": r["model"], "variant": r["variant"], "seed": r["seed"],
                     "val_ece_raw": float(np.mean(raw)), "val_ece_temperature": float(np.mean(cal))})
    return pd.DataFrame(rows)


def bootstrap_analysis(runs: list[dict], n_resamples: int, seed: int) -> dict:
    """Khoảng tin cậy 95% của chỉ số trung bình-theo-seed và so sánh ghép cặp giữa các cấu hình."""
    y_test = load_preds(runs[0])["y_test"]
    preds = {r["run_id"]: load_preds(r)["P_test"].argmax(axis=1) for r in runs}
    boot = bootstrap_metric_matrix(y_test, preds, len(CLASSES), n_resamples, seed)
    rare_cols = [2 + CLASSES.index(c) for c in RARE_CLASSES]
    boot = {k: np.column_stack([m, m[:, rare_cols].mean(axis=1)]) for k, m in boot.items()}

    by_config: dict[tuple[str, str], np.ndarray] = {}
    for key in CONFIG_ORDER:
        ids = [r["run_id"] for r in runs if (r["model"], r["variant"]) == key]
        if ids:
            by_config[key] = np.mean([boot[i] for i in ids], axis=0)      # trung bình qua seed, từng lần lấy mẫu lại

    ci_rows = []
    for key, m in by_config.items():
        row = {"model": key[0], "variant": key[1], "config": config_label(*key)}
        for j, name in enumerate(BOOT_NAMES):
            row[f"{name}_mean"] = float(m[:, j].mean())
            row[f"{name}_lo"], row[f"{name}_hi"] = percentile_ci(m[:, j])
        ci_rows.append(row)

    # So sánh: (mô hình sau - mô hình trước) trong cùng biến thể, và (có trọng số - gốc) trong cùng mô hình.
    pairs = []
    for variant in ("base", "weighted"):
        keys = [k for k in CONFIG_ORDER if k in by_config and k[1] == variant]
        pairs += [(b, a) for a, b in itertools.combinations(keys, 2)]
    pairs += [((m, "weighted"), (m, "base")) for m in ("lr", "rf", "xgb") if (m, "weighted") in by_config and (m, "base") in by_config]
    pair_rows = []
    for a, b in pairs:
        delta = by_config[a] - by_config[b]
        row = {"a": config_label(*a), "b": config_label(*b), "a_key": "-".join(a), "b_key": "-".join(b)}
        for j, name in enumerate(BOOT_NAMES):
            lo, hi = percentile_ci(delta[:, j])
            row[f"d_{name}"] = float(delta[:, j].mean())
            row[f"d_{name}_lo"], row[f"d_{name}_hi"] = lo, hi
            row[f"p_{name}"] = paired_bootstrap_pvalue(delta[:, j])
        pair_rows.append(row)
    return {"ci": pd.DataFrame(ci_rows), "pairs": pd.DataFrame(pair_rows), "n_resamples": n_resamples}


def mcnemar_table(runs: list[dict], primary_seed: int) -> pd.DataFrame:
    sel = {(r["model"], r["variant"]): r for r in runs if r["seed"] == primary_seed}
    y = load_preds(next(iter(sel.values())))["y_test"]
    pred = {k: load_preds(r)["P_test"].argmax(axis=1) for k, r in sel.items()}
    pairs = []
    for variant in ("base", "weighted"):
        keys = [k for k in CONFIG_ORDER if k in sel and k[1] == variant]
        pairs += [(b, a) for a, b in itertools.combinations(keys, 2)]
    pairs += [((m, "weighted"), (m, "base")) for m in ("lr", "rf", "xgb") if (m, "weighted") in sel and (m, "base") in sel]
    rows = []
    for a, b in pairs:
        res = mcnemar_exact(y, pred[a], pred[b])
        rows.append({"a": config_label(*a), "b": config_label(*b), "seed": primary_seed, **res})
    return pd.DataFrame(rows)


def auc_bootstrap(runs: list[dict], primary_seed: int, n_resamples: int, seed: int) -> pd.DataFrame:
    """Khoảng tin cậy của ROC-AUC macro (OvR) cho seed chính - tốn kém hơn nên dùng ít lần lấy mẫu lại hơn."""
    sel = [r for r in runs if r["seed"] == primary_seed]
    y = load_preds(sel[0])["y_test"]
    P = {r["run_id"]: load_preds(r)["P_test"] for r in sel}
    samples = {k: [] for k in P}
    for idx in stratified_bootstrap_indices(y, n_resamples, seed):
        for k, p in P.items():
            samples[k].append(roc_auc_ovr(y[idx], p[idx])[0])
    rows = []
    for r in sel:
        lo, hi = percentile_ci(np.array(samples[r["run_id"]]))
        rows.append({"model": r["model"], "variant": r["variant"], "config": config_label(r["model"], r["variant"]),
                     "seed": primary_seed, "auc": r["test"]["roc_auc_ovr_macro"], "auc_lo": lo, "auc_hi": hi})
    return pd.DataFrame(rows)


def ablation_table(main_df: pd.DataFrame, tagged: list[dict], tag: str) -> pd.DataFrame:
    """So sánh từng lần chạy ablation (tag) với lần chạy chính cùng mô hình/biến thể/seed."""
    if not tagged:
        return pd.DataFrame()
    ab = runs_table(tagged)
    cols = ["macro_f1", "accuracy", "roc_auc_ovr_macro", "recall_Normal", "detection_rate", "false_alarm_rate"] + \
           [f"recall_{c}" for c in CLASSES if c != "Normal"]
    merged = ab.merge(main_df, on=["model", "variant", "seed"], suffixes=("_ablation", "_main"))
    rows = []
    for (model, variant), g in merged.groupby(["model", "variant"]):
        row = {"tag": tag, "model": model, "variant": variant, "config": config_label(model, variant), "n_seeds": len(g),
               "dropped_features": ",".join(tagged[0]["dropped_features"])}
        for c in cols:
            row[f"{c}_main"] = float(g[f"{c}_main"].mean())
            row[f"{c}_ablation"] = float(g[f"{c}_ablation"].mean())
            row[f"{c}_delta"] = float((g[f"{c}_ablation"] - g[f"{c}_main"]).mean())
            row[f"{c}_delta_min"] = float((g[f"{c}_ablation"] - g[f"{c}_main"]).min())
            row[f"{c}_delta_max"] = float((g[f"{c}_ablation"] - g[f"{c}_main"]).max())
        rows.append(row)
    order = {m: i for i, m in enumerate(["lr", "rf", "xgb"])}
    return pd.DataFrame(rows).sort_values("model", key=lambda s: s.map(order)).reset_index(drop=True)


def reference_table(main_df: pd.DataFrame, ref_runs: list[dict]) -> pd.DataFrame:
    """Bảng so sánh 3 mô hình chính (biến thể gốc) với nhóm mô hình đối chứng (tag "ref") trên cùng tập test."""
    frames = [main_df[main_df.variant == "base"].assign(group="chính")]
    if ref_runs:
        frames.append(runs_table(ref_runs).assign(group="đối chứng"))
    df = pd.concat(frames, ignore_index=True)
    cols = ["macro_f1", "accuracy", "balanced_accuracy", "roc_auc_ovr_macro", "recall_rare4", "recall_Normal",
            "ece_temperature", "train_seconds", "latency_single_median_ms", "latency_batch_us_per_flow", "model_size_mb"]
    rows = []
    for model in ALL_MODELS:
        g = df[df.model == model]
        if g.empty:
            continue
        row = {"model": model, "label": MODEL_LABELS[model], "group": g["group"].iloc[0], "n_seeds": len(g),
               "seeds": " ".join(str(s) for s in sorted(g.seed))}
        for c in cols:
            row[f"{c}_mean"], row[f"{c}_std"] = mean_std(g[c])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def confusion_tables(runs: list[dict]) -> dict[str, np.ndarray]:
    """Ma trận nhầm lẫn cộng dồn qua mọi seed cho từng cấu hình."""
    out: dict[str, np.ndarray] = {}
    for r in runs:
        key = f"{r['model']}-{r['variant']}"
        out[key] = out.get(key, 0) + np.array(r["test"]["confusion_matrix"])
    return out


def top_confusions(cm: np.ndarray, k: int = 12) -> pd.DataFrame:
    rows = []
    support = cm.sum(axis=1)
    for i, j in itertools.product(range(len(CLASSES)), repeat=2):
        if i != j and cm[i, j] > 0:
            rows.append({"true": CLASSES[i], "predicted": CLASSES[j], "count": int(cm[i, j]),
                         "share_of_true_class": float(cm[i, j] / support[i])})
    cols = ["true", "predicted", "count", "share_of_true_class"]      # giữ đủ cột cả khi mô hình không nhầm mẫu nào
    return pd.DataFrame(rows, columns=cols).sort_values("count", ascending=False).head(k).reset_index(drop=True)


def subgroup_table(runs: list[dict], test_df: pd.DataFrame, primary_seed: int) -> pd.DataFrame:
    """Phân tích theo nhóm mẫu: độ chính xác và tỷ lệ bỏ sót tấn công theo giao thức / dịch vụ (seed chính)."""
    proto_group = test_df["proto"].where(test_df["proto"].isin(["tcp", "udp"]), "khác")
    service_group = test_df["service"].where(test_df["service"].isin(["-", "dns", "http", "ftp", "smtp", "ftp-data"]), "khác")
    rows = []
    for r in runs:
        if r["seed"] != primary_seed or r["variant"] != "base":
            continue
        p = load_preds(r)
        pred, y = p["P_test"].argmax(axis=1), p["y_test"]
        for kind, groups in (("proto", proto_group), ("service", service_group)):
            for g in sorted(groups.unique()):
                m = (groups == g).to_numpy()
                attack = m & (y != NORMAL_ID)
                normal = m & (y == NORMAL_ID)
                rows.append({
                    "model": r["model"], "group_by": kind, "group": g, "n": int(m.sum()),
                    "n_attack": int(attack.sum()), "accuracy": float((pred[m] == y[m]).mean()),
                    "attack_missed_as_normal": float((pred[attack] == NORMAL_ID).mean()) if attack.any() else np.nan,
                    "normal_flagged_as_attack": float((pred[normal] != NORMAL_ID).mean()) if normal.any() else np.nan,
                })
    return pd.DataFrame(rows)


def reliability_table(runs: list[dict], primary_seed: int, n_bins: int) -> dict:
    out = {}
    for r in runs:
        if r["seed"] != primary_seed:
            continue
        p = load_preds(r)
        ts = TemperatureScaler().fit(p["P_val"], p["y_val"])
        out[f"{r['model']}-{r['variant']}"] = {
            kind: {k: np.nan_to_num(v).tolist() for k, v in reliability_bins(P, p["y_test"], n_bins).items()}
            for kind, P in (("raw", p["P_test"]), ("temperature", ts.transform(p["P_test"])))
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--auc-resamples", type=int, default=500)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    res_dir = ROOT / cfg["results_dir"]
    tab_dir = res_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(res_dir / "raw")
    if not runs:
        print("Chưa có kết quả trong results/raw - hãy chạy: python -m nids.experiment")
        return 1

    df = runs_table(runs)
    df.to_csv(tab_dir / "runs.csv", index=False)

    metric_cols = ["val_macro_f1", "macro_f1", "accuracy", "balanced_accuracy", "macro_precision", "roc_auc_ovr_macro"]
    recall_cols = [f"recall_{c}" for c in CLASSES]
    calib_cols = ["temperature", "ece_raw", "ece_temperature", "ece_isotonic", "brier_raw", "brier_temperature",
                  "brier_isotonic", "nll_raw", "nll_temperature", "nll_isotonic", "isotonic_macro_f1"]
    alert_cols = ["tau", "detection_rate", "false_alarm_rate", "alert_precision", "val_detection_rate", "val_false_alarm_rate"]
    cost_cols = ["train_seconds", "latency_single_median_ms", "latency_single_p95_ms", "latency_batch_us_per_flow",
                 "throughput_flows_per_s", "model_size_mb", "rss_after_fit_mb"]
    missed_cols = [f"missed_{c}" for c in CLASSES if c != "Normal"]

    summary_table(df, metric_cols).to_csv(tab_dir / "main_metrics.csv", index=False)
    summary_table(df, recall_cols + ["recall_rare4"]).to_csv(tab_dir / "per_class_recall.csv", index=False)
    summary_table(df, [f"precision_{c}" for c in CLASSES]).to_csv(tab_dir / "per_class_precision.csv", index=False)
    summary_table(df, [f"f1_{c}" for c in CLASSES]).to_csv(tab_dir / "per_class_f1.csv", index=False)
    reference_table(df, load_runs(res_dir / "raw", tag="ref")).to_csv(tab_dir / "reference_models.csv", index=False)
    no_ttl = ablation_table(df, load_runs(res_dir / "raw", tag="no_ttl"), "no_ttl")
    if not no_ttl.empty:
        no_ttl.to_csv(tab_dir / "ablation_no_ttl.csv", index=False)
    summary_table(df, calib_cols).to_csv(tab_dir / "calibration.csv", index=False)
    summary_table(df, alert_cols).to_csv(tab_dir / "alert.csv", index=False)
    # Chi phí: ưu tiên lượt đo riêng trên máy rảnh (tag "bench"); nếu chưa có thì dùng số đo kèm lần chạy chính.
    bench = load_runs(res_dir / "raw", tag="bench")
    cost_df = runs_table(bench) if bench else df
    summary_table(cost_df, cost_cols).to_csv(tab_dir / "cost.csv", index=False)
    summary_table(df, missed_cols).to_csv(tab_dir / "missed_as_normal.csv", index=False)

    n_bins = cfg["calibration"]["ece_bins"]
    val_cal = cross_fitted_val_calibration(runs, n_bins)
    val_cal.to_csv(tab_dir / "calibration_val_crossfit_runs.csv", index=False)
    summary_table(val_cal.assign(run_id=""), ["val_ece_raw", "val_ece_temperature"]).to_csv(
        tab_dir / "calibration_val_crossfit.csv", index=False)

    ev = cfg["evaluation"]
    boot = bootstrap_analysis(runs, ev["bootstrap_resamples"], ev["bootstrap_seed"])
    boot["ci"].to_csv(tab_dir / "bootstrap_ci.csv", index=False)
    boot["pairs"].to_csv(tab_dir / "paired_bootstrap.csv", index=False)
    mcnemar_table(runs, cfg["primary_seed"]).to_csv(tab_dir / "mcnemar.csv", index=False)
    auc_bootstrap(runs, cfg["primary_seed"], args.auc_resamples, ev["bootstrap_seed"]).to_csv(tab_dir / "auc_ci.csv", index=False)

    cms = confusion_tables(runs)
    np.savez(tab_dir / "confusion_matrices.npz", **cms)
    for key, cm in cms.items():
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(tab_dir / f"confusion_{key}.csv")
        top_confusions(cm).to_csv(tab_dir / f"top_confusions_{key}.csv", index=False)

    from .data import clean_partitions, load_csv
    d = cfg["data"]
    _, test_df, _ = clean_partitions(load_csv(ROOT / d["raw_dir"] / d["train_file"]), load_csv(ROOT / d["raw_dir"] / d["test_file"]))
    subgroup_table(runs, test_df, cfg["primary_seed"]).to_csv(tab_dir / "subgroups.csv", index=False)

    (tab_dir / "reliability.json").write_text(
        json.dumps(reliability_table(runs, cfg["primary_seed"], n_bins)), encoding="utf-8")

    summary = {
        "n_runs": len(runs), "seeds": sorted({r["seed"] for r in runs}),
        "bootstrap_resamples": boot["n_resamples"], "auc_resamples": args.auc_resamples,
        "n_test": int(df["n_test"].iloc[0]),
        "cost_source": "bench" if bench else "main",
        "cost_runs": len(cost_df),
        "macro_f1_std_max": float(summary_table(df, ["macro_f1"])["macro_f1_std"].max()),
        "ablation_no_ttl_runs": int(len(load_runs(res_dir / "raw", tag="no_ttl"))),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    main_tab = summary_table(df, metric_cols)
    print(main_tab[["config", "n_seeds", "macro_f1_mean", "macro_f1_std", "accuracy_mean", "roc_auc_ovr_macro_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
