"""AUPRC (diện tích dưới đường Precision-Recall) và phân tích đường cong quyết định (DCA) - không huấn luyện lại.

Đọc preds.npz của mọi lần chạy, học nhiệt độ hiệu chuẩn trên validation đúng như experiment.py, rồi chấm trên test.

  * AUPRC từng lớp (một-với-phần-còn-lại), AUPRC macro (trung bình không trọng số 10 lớp) và AUPRC của cảnh báo
    nhị phân p_attack = 1 - P(Normal). Mốc của bộ phân loại ngẫu nhiên là tỷ lệ của lớp đó trong test.
  * DCA cho cảnh báo nhị phân: lợi ích ròng NB(pt) = TP/N - FP/N * pt / (1 - pt) khi cảnh báo mọi luồng có
    p_attack >= pt, so với hai chiến lược mặc định "cảnh báo tất cả" (NB = π - (1 - π) * pt / (1 - pt), π là tỷ lệ
    tấn công) và "không cảnh báo" (NB = 0). Tỷ số pt / (1 - pt) là giá của một cảnh báo nhầm so với lợi ích của
    một lần bắt đúng tấn công.

    python -m nids.curves        # ghi results/tables/auprc*.csv, decision_curve.csv, dca_summary.csv
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .aggregate import CONFIG_ORDER, config_label, load_preds, load_runs, mean_std
from .calibration import TemperatureScaler
from .config import ROOT, load_config
from .data import CLASSES, NORMAL_ID
from .metrics import attack_probability, percentile_ci, stratified_bootstrap_indices
from .models import ALL_MODELS, MODEL_LABELS

PT_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
PT_REPORT = (0.1, 0.2, 0.3, 0.5, 0.7)


# ----------------------------------------------------------------------------- AUPRC
def average_precision(positive: np.ndarray, score: np.ndarray) -> float:
    """AP = Σ (R_n - R_{n-1}) P_n trên các ngưỡng phân biệt (cùng định nghĩa với sklearn.average_precision_score)."""
    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], positive[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]       # vị trí cuối của mỗi nhóm điểm bằng nhau
    tp = np.cumsum(y)[last]
    precision = tp / (last + 1)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def calibrated_test(run: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = load_preds(run)
    ts = TemperatureScaler().fit(p["P_val"], p["y_val"])
    return ts.transform(p["P_test"]), p["y_test"], ts.transform(p["P_val"]), p["y_val"]


def auprc_of(P: np.ndarray, y: np.ndarray) -> dict[str, float]:
    row = {f"auprc_{c}": average_precision(y == k, P[:, k]) for k, c in enumerate(CLASSES)}
    row["auprc_macro"] = float(np.nanmean([row[f"auprc_{c}"] for c in CLASSES]))
    row["auprc_alert"] = average_precision(y != NORMAL_ID, attack_probability(P))
    return row


def auprc_runs(runs: list[dict], group: str) -> pd.DataFrame:
    rows = []
    for r in runs:
        P, y, _, _ = calibrated_test(r)
        rows.append({"group": group, "run_id": r["run_id"], "model": r["model"], "variant": r["variant"], "seed": r["seed"],
                     "roc_auc_ovr_macro": r["test"]["roc_auc_ovr_macro"], **auprc_of(P, y)})
    return pd.DataFrame(rows)


def auprc_summary(per_run: pd.DataFrame, y_test: np.ndarray) -> pd.DataFrame:
    cols = ["auprc_macro", "auprc_alert", "roc_auc_ovr_macro"] + [f"auprc_{c}" for c in CLASSES]
    prevalence = {f"prevalence_{c}": float(np.mean(y_test == k)) for k, c in enumerate(CLASSES)}
    prevalence["prevalence_attack"] = float(np.mean(y_test != NORMAL_ID))
    rows = []
    order = {m: i for i, m in enumerate(ALL_MODELS)}
    for (group, model, variant), g in per_run.groupby(["group", "model", "variant"]):
        label = config_label(model, variant) if group == "chính" else MODEL_LABELS[model]
        row = {"group": group, "model": model, "variant": variant, "config": label, "n_seeds": len(g),
               "seeds": " ".join(str(s) for s in sorted(g.seed))}
        for c in cols:
            row[f"{c}_mean"], row[f"{c}_std"] = mean_std(g[c])
        rows.append({**row, **prevalence})
    out = pd.DataFrame(rows)
    out["_g"] = (out.group != "chính").astype(int)
    out["_m"] = out.model.map(order)
    return out.sort_values(["_g", "_m", "variant"]).drop(columns=["_g", "_m"]).reset_index(drop=True)


def auprc_bootstrap(runs: list[dict], primary_seed: int, n_resamples: int, seed: int) -> pd.DataFrame:
    """Khoảng tin cậy 95% (bootstrap phân tầng) của AUPRC macro và AUPRC cảnh báo cho seed chính."""
    sel = [r for r in runs if r["seed"] == primary_seed]
    data = {r["run_id"]: calibrated_test(r)[:2] for r in sel}
    y = next(iter(data.values()))[1]
    samples = {k: {"macro": [], "alert": []} for k in data}
    for idx in stratified_bootstrap_indices(y, n_resamples, seed):
        yb = y[idx]
        for k, (P, _) in data.items():
            Pb = P[idx]
            samples[k]["macro"].append(np.mean([average_precision(yb == j, Pb[:, j]) for j in range(len(CLASSES))]))
            samples[k]["alert"].append(average_precision(yb != NORMAL_ID, attack_probability(Pb)))
    rows = []
    for r in sel:
        P, _ = data[r["run_id"]]
        point = auprc_of(P, y)
        m_lo, m_hi = percentile_ci(np.array(samples[r["run_id"]]["macro"]))
        a_lo, a_hi = percentile_ci(np.array(samples[r["run_id"]]["alert"]))
        rows.append({"model": r["model"], "variant": r["variant"], "config": config_label(r["model"], r["variant"]),
                     "seed": primary_seed, "n_resamples": n_resamples,
                     "auprc_macro": point["auprc_macro"], "auprc_macro_lo": m_lo, "auprc_macro_hi": m_hi,
                     "auprc_alert": point["auprc_alert"], "auprc_alert_lo": a_lo, "auprc_alert_hi": a_hi})
    order = {k: i for i, k in enumerate(CONFIG_ORDER)}
    rows.sort(key=lambda row: order[(row["model"], row["variant"])])
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- DCA
def net_benefit(is_attack: np.ndarray, p_attack: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """NB(pt) của quy tắc "cảnh báo khi p_attack >= pt", tính cho cả lưới pt một lần."""
    n = len(is_attack)
    alert = p_attack[None, :] >= pt[:, None]
    tp = (alert & is_attack[None, :]).sum(1) / n
    fp = (alert & ~is_attack[None, :]).sum(1) / n
    return tp - fp * pt / (1 - pt)


def net_benefit_fixed(is_attack: np.ndarray, p_attack: np.ndarray, tau: float, pt: np.ndarray) -> np.ndarray:
    """NB của quy tắc đã khóa "cảnh báo khi p_attack >= τ*", chấm theo mọi mức ưu tiên pt."""
    n = len(is_attack)
    alert = p_attack >= tau
    tp = np.sum(alert & is_attack) / n
    fp = np.sum(alert & ~is_attack) / n
    return tp - fp * pt / (1 - pt)


def decision_curves(runs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, summary = [], []
    by_cfg: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        by_cfg.setdefault((r["model"], r["variant"]), []).append(r)
    prevalence = None
    for key in [k for k in CONFIG_ORDER if k in by_cfg]:
        nb_all, nb_tau, taus, accs = [], [], [], []
        for r in by_cfg[key]:
            P, y, _, _ = calibrated_test(r)
            is_attack, p_attack = y != NORMAL_ID, attack_probability(P)
            prevalence = float(is_attack.mean())
            nb_all.append(net_benefit(is_attack, p_attack, PT_GRID))
            nb_tau.append(net_benefit_fixed(is_attack, p_attack, r["alert"]["tau"], PT_GRID))
            taus.append(r["alert"]["tau"])
            a = r["alert"]                                           # Accuracy nhị phân tại τ* (ACC@τ*)
            accs.append((a["tp"] + a["tn"]) / (a["tp"] + a["tn"] + a["fp"] + a["fn"]))
        nb_all, nb_tau = np.array(nb_all), np.array(nb_tau)
        treat_all = prevalence - (1 - prevalence) * PT_GRID / (1 - PT_GRID)
        best_default = np.maximum(treat_all, 0.0)
        mean_nb = nb_all.mean(0)
        for i, pt in enumerate(PT_GRID):
            curves.append({"model": key[0], "variant": key[1], "config": config_label(*key), "n_seeds": len(nb_all),
                           "pt": float(pt), "nb_mean": float(mean_nb[i]), "nb_std": float(nb_all[:, i].std(ddof=1)),
                           "nb_fixed_tau_mean": float(nb_tau[:, i].mean()), "treat_all": float(treat_all[i]),
                           "treat_none": 0.0, "prevalence": prevalence})
        useful = PT_GRID[mean_nb > best_default + 1e-12]
        row = {"model": key[0], "variant": key[1], "config": config_label(*key), "n_seeds": len(nb_all),
               "prevalence": prevalence, "tau_mean": float(np.mean(taus)),
               "acc_tau_mean": float(np.mean(accs)), "acc_tau_std": float(np.std(accs, ddof=1)),
               "useful_pt_min": float(useful.min()) if len(useful) else np.nan,
               "useful_pt_max": float(useful.max()) if len(useful) else np.nan,
               "useful_share": float(len(useful) / len(PT_GRID)),
               "useful_contiguous": bool(len(useful) == 0 or len(useful) == round((useful.max() - useful.min()) / 0.01) + 1)}
        for pt in PT_REPORT:
            i = int(np.flatnonzero(np.isclose(PT_GRID, pt))[0])
            row[f"nb_{pt:.1f}"] = float(mean_nb[i])
            row[f"nb_{pt:.1f}_std"] = float(nb_all[:, i].std(ddof=1))
            row[f"nb_fixed_tau_{pt:.1f}"] = float(nb_tau[:, i].mean())
            row[f"treat_all_{pt:.1f}"] = float(treat_all[i])
        summary.append(row)
    return pd.DataFrame(curves), pd.DataFrame(summary)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--resamples", type=int, default=500, help="số lần bootstrap cho KTC của AUPRC (0 = bỏ qua)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res = ROOT / cfg["results_dir"]
    tab = res / "tables"
    runs = load_runs(res / "raw")
    if not runs:
        print("Chưa có kết quả trong results/raw - hãy chạy: python -m nids.experiment")
        return 1
    ref = load_runs(res / "raw", tag="ref")

    per_run = pd.concat([auprc_runs(runs, "chính"), auprc_runs(ref, "đối chứng")], ignore_index=True)
    per_run.to_csv(tab / "auprc_runs.csv", index=False)
    y_test = load_preds(runs[0])["y_test"]
    summ = auprc_summary(per_run, y_test)
    summ.to_csv(tab / "auprc.csv", index=False)
    print(summ[["config", "n_seeds", "auprc_macro_mean", "auprc_macro_std", "auprc_alert_mean", "roc_auc_ovr_macro_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    curves, dca = decision_curves(runs)
    curves.to_csv(tab / "decision_curve.csv", index=False)
    dca.to_csv(tab / "dca_summary.csv", index=False)
    print(dca[["config", "prevalence", "tau_mean", "useful_pt_min", "useful_pt_max", "useful_contiguous", "nb_0.1", "nb_0.3", "nb_0.5"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.resamples > 0:                                       # --resamples 0: giữ auprc_ci.csv đã có
        ci = auprc_bootstrap(runs, cfg["primary_seed"], args.resamples, cfg["evaluation"]["bootstrap_seed"])
        ci.to_csv(tab / "auprc_ci.csv", index=False)
        print(ci.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
