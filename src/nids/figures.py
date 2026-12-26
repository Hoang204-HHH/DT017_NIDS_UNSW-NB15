"""Vẽ biểu đồ thực nghiệm từ results/tables và results/raw (không huấn luyện lại).

    python -m nids.figures              # ghi results/figures/*.png

Quy ước: màu đi theo MÔ HÌNH (LR xanh dương, RF cam, XGBoost xanh ngọc) ở mọi hình; thang tuần tự một màu
cho ma trận nhầm lẫn; cặp xanh-đỏ quanh mốc xám cho chênh lệch có dấu; lưới mảnh, không trục kép.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from .aggregate import CONFIG_ORDER, config_label, load_preds, load_runs
from .calibration import TemperatureScaler
from .config import ROOT, load_config
from .data import CATEGORICAL, CLASSES, NORMAL_ID, NUMERIC
from .metrics import attack_probability
from .models import MODEL_LABELS

MODEL_COLOR = {"lr": "#257de0", "rf": "#f47230", "xgb": "#00b894"}
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
POS, NEG = "#257de0", "#ec4647"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
SHORT = {"lr": "LR", "rf": "RF", "xgb": "XGBoost"}
VARIANT_VI = {"base": "gốc", "weighted": "có trọng số lớp"}
CLASS_SHORT = {"Reconnaissance": "Recon."}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": 220,
        "savefig.bbox": "tight", "savefig.facecolor": "white", "lines.linewidth": 1.8,
    })


class CommaFormatter(ScalarFormatter):
    """Nhãn trục số kiểu Việt Nam (dấu phẩy thập phân)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def save(fig, out_dir: Path, name: str) -> None:
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(CommaFormatter())
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)
    print(f"  {name}.png")


def cls(c: str) -> str:
    return CLASS_SHORT.get(c, c)


# ----------------------------------------------------------------------------- dữ liệu
class Diagram:
    """Kích thước tính bằng điểm in, gốc tọa độ ở góc trên bên trái."""

    def __init__(self, height: int):
        families = {font.name for font in fontManager.ttflist}
        self.serif = next(name for name in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if name in families)
        self.fig = plt.figure(figsize=(456 / 72, height / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(-1, 457), ylim=(height + 1, -1))
        self.ax.set_axis_off()

    def box(self, x, y, width, height, title, *lines):
        self.ax.add_patch(Rectangle((x, y), width, height, fc="white", ec="black", lw=0.8))
        for i, label in enumerate((title, *lines)):
            center = y + height / 2 + (i - len(lines) / 2) * 14.2
            self.ax.text(x + width / 2, center, label, ha="center", va="center",
                         color="black", fontfamily=self.serif,
                         fontsize=11.6 if i == 0 else 10.7, weight="bold" if i == 0 else "normal")

    def line(self, x1, y1, x2, y2, dashed=False):
        self.ax.plot([x1, x2], [y1, y2], lw=0.8, color="black", ls="--" if dashed else "-")

    def arrow(self, x1, y1, x2, y2, dashed=False):
        self.ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                         arrowprops=dict(arrowstyle="-|>", color="black", lw=0.85, mutation_scale=10,
                                         ls="--" if dashed else "-", shrinkA=0, shrinkB=0.45))

    def split(self, x, y, xs, bottom):
        mid = (y + bottom) / 2
        self.line(x, y, x, mid)
        self.line(xs[0], mid, xs[-1], mid)
        for column in xs:
            self.arrow(column, mid, column, bottom)

    def write(self, out_dir, name):
        with plt.rc_context({"savefig.pad_inches": 0.025, "savefig.dpi": 320}):
            save(self.fig, out_dir, name)


def fig_architecture(cfg: dict, runs: list[dict], out_dir: Path) -> None:
    """Ba nhánh huấn luyện độc lập, mỗi nhánh có hai đầu ra."""
    num, cat = len(NUMERIC), len(CATEGORICAL)
    seed = cfg["primary_seed"]
    n = next((r["n_transformed_features"] for r in runs
              if r["seed"] == seed and r.get("n_transformed_features")), None)
    m = cfg["models"]
    d = Diagram(266)
    d.box(0, 0, 153, 56, f"{num + cat} đặc trưng đầu vào", f"{num} thuộc tính số",
          f"{cat} thuộc tính phân loại")
    d.arrow(153, 28, 183, 28)
    d.box(183, 0, 273, 56, "Tiền xử lý trên tập huấn luyện",
          "Điền giá trị thiếu, biến đổi log và chuẩn hóa",
          "Mã hóa one-hot" + (f", thu được {n} chiều ở seed {seed}" if n else ""))
    d.split(319.5, 56, [72, 228, 384], 80)
    d.box(0, 80, 144, 55, "Logistic Regression", "Hàm softmax",
          f"Phạt L2, C = {m['lr']['C']:g}")
    d.box(156, 80, 144, 55, "Random Forest", f"{m['rf']['n_estimators']} cây quyết định", "Lấy mẫu có hoàn lại")
    d.box(312, 80, 144, 55, "XGBoost", f"{m['xgb']['n_estimators']} vòng tăng cường",
          f"Độ sâu tối đa {m['xgb']['max_depth']}")
    for x in (72, 228, 384):
        d.arrow(x, 135, x, 154)
    d.box(0, 154, 456, 43, "Hiệu chuẩn riêng cho từng mô hình",
          "Ước lượng nhiệt độ và chọn ngưỡng cảnh báo trên tập xác thực")
    d.split(228, 197, [111, 345], 222)
    d.box(0, 222, 222, 44, f"Phân loại vào một trong {len(CLASSES)} lớp", "Chọn lớp có xác suất cao nhất")
    d.box(234, 222, 222, 44, "Cảnh báo xâm nhập", "Khi xác suất tấn công đạt ngưỡng")
    d.write(out_dir, "fig_architecture")


def fig_class_distribution(report: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    y = np.arange(len(CLASSES))
    for ax, split, title in zip(axes, ("train", "test"), ("Tập train chính thức", "Tập test chính thức")):
        raw = [report["class_counts_raw"][split][c] for c in CLASSES]
        fin = [report["class_counts_final"][split][c] for c in CLASSES]
        ax.barh(y - 0.19, raw, height=0.34, color=NEUTRAL, label="Nguyên bản")
        ax.barh(y + 0.19, fin, height=0.34, color=MODEL_COLOR["lr"], label="Sau làm sạch")
        for yi, (r, f) in enumerate(zip(raw, fin)):
            ax.text(r * 1.12, yi - 0.19, f"{r:,}".replace(",", "."), va="center", fontsize=6.5, color=MUTED)
            ax.text(f * 1.12, yi + 0.19, f"{f:,}".replace(",", "."), va="center", fontsize=6.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(20, 400000)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Số bản ghi (thang log)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [cls(c) for c in CLASSES])
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    save(fig, out_dir, "fig_class_distribution")


def fig_pipeline(report: dict, runs: list[dict], out_dir: Path, seed: int = 11) -> None:
    """Mũi tên nét đứt biểu thị đối chiếu đặc trưng, không chuyển mẫu kiểm tra vào tập học."""
    def fmt(value):
        return f"{value:,}".replace(",", ".")

    run = next((r for r in runs if r["seed"] == seed), None)
    raw, dup, final = report["raw_rows"], report["duplicate_rows_removed"], report["final_rows"]
    overlap = report["cross_overlap_train_rows_removed"]
    d = Diagram(258)
    d.box(0, 0, 292, 40, "Tệp huấn luyện", f"{fmt(raw['train'])} bản ghi")
    d.box(316, 0, 140, 40, "Tệp kiểm tra", f"{fmt(raw['test'])} bản ghi")
    for x in (146, 386):
        d.arrow(x, 40, x, 56)
        d.arrow(x, 98, x, 115)
    d.box(0, 56, 292, 42, f"Loại {fmt(dup['train'])} bản ghi trùng",
          f"Còn {fmt(raw['train'] - dup['train'])} bản ghi")
    d.box(316, 56, 140, 42, f"Loại {fmt(dup['test'])} dòng trùng", f"Còn {fmt(final['test'])} bản ghi")
    d.box(0, 115, 292, 56, "Loại giao nhau với tập kiểm tra",
          f"Bỏ {fmt(overlap)} dòng có cùng véc-tơ đặc trưng",
          f"Chia {fmt(final['train'])} dòng theo nhóm" + (f" ở seed {seed}" if run else ""))
    d.box(316, 115, 140, 56, "Đối chiếu đặc trưng", "Chỉ dùng các véc-tơ", "không kèm nhãn")
    d.arrow(316, 143, 292, 143, dashed=True)
    d.split(146, 171, [70, 222], 195)
    d.arrow(386, 171, 386, 195)
    d.box(0, 195, 140, 63, "Huấn luyện", f"{fmt(run['n_fit'])} bản ghi" if run else "Khoảng 80%",
          "Khớp mô hình")
    d.box(152, 195, 140, 63, "Xác thực", f"{fmt(run['n_val'])} bản ghi" if run else "Khoảng 20%",
          "Hiệu chuẩn, chọn ngưỡng")
    d.box(316, 195, 140, 63, "Kiểm tra", f"{fmt(final['test'])} bản ghi", "Dùng ngưỡng đã chọn")
    d.write(out_dir, "fig_pipeline")


# ----------------------------------------------------------------------------- kết quả chính
def fig_seed_stability(df: pd.DataFrame, ci: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    panels = [("macro_f1", "macro-F1 trên test"), ("roc_auc_ovr_macro", "ROC-AUC macro (OvR) trên test")]
    labels = []
    for ax, (col, title) in zip(axes, panels):
        for i, (m, v) in enumerate(CONFIG_ORDER):
            g = df[(df.model == m) & (df.variant == v)]
            if g.empty:
                continue
            ax.scatter(g[col], np.full(len(g), i), s=22, color=MODEL_COLOR[m], alpha=0.55, linewidths=0, zorder=3)
            ax.scatter([g[col].mean()], [i], s=70, marker="D", color=MODEL_COLOR[m], edgecolors="white", linewidths=1.5, zorder=4)
            ax.text(g[col].max() + 0.008 * (1 if col == "macro_f1" else 0.3), i, f"{g[col].mean():.3f}".replace(".", ","), va="center", fontsize=7.5, color=INK)
            if col == "macro_f1" and not ci.empty:
                row = ci[(ci.model == m) & (ci.variant == v)].iloc[0]
                ax.plot([row["macro_f1_lo"], row["macro_f1_hi"]], [i + 0.3, i + 0.3], color=MUTED, lw=1)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.14)
    labels = [f"{SHORT[m]} · {VARIANT_VI[v]}" for m, v in CONFIG_ORDER]
    axes[0].set_yticks(range(len(CONFIG_ORDER)), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("● từng seed   ◆ trung bình   ─ KTC 95% bootstrap")
    fig.tight_layout()
    save(fig, out_dir, "fig_seed_stability")


def fig_recall_heatmap(recall: pd.DataFrame, out_dir: Path) -> None:
    mat = np.array([[row[f"recall_{c}_mean"] for c in CLASSES] for _, row in recall.iterrows()])
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    im = ax.imshow(mat, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CLASSES)), [cls(c) for c in CLASSES], rotation=30, ha="right")
    ax.set_yticks(range(len(recall)), [f"{SHORT[m]} · {VARIANT_VI[v]}" for m, v in zip(recall.model, recall.variant)])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=7.5,
                    color="white" if mat[i, j] > 0.6 else INK)
    ax.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True); ax.set_yticks(np.arange(-0.5, len(recall)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2); ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Recall (trung bình 5 seed)", fontsize=8); cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, out_dir, "fig_recall_heatmap")


def fig_confusion(cms: dict[str, np.ndarray], out_dir: Path, variant: str = "base") -> None:
    models = [m for m in ("lr", "rf", "xgb") if f"{m}-{variant}" in cms]
    fig, axes = plt.subplots(1, len(models), figsize=(7.6, 3.15), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        cm = cms[f"{m}-{variant}"].astype(float)
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if norm[i, j] >= 0.03:
                    ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.6 else INK)
        ax.set_title(MODEL_LABELS[m], loc="left", color=MODEL_COLOR[m])
        ax.set_xticks(range(len(CLASSES)), [cls(c) for c in CLASSES], rotation=90, fontsize=6.5)
        ax.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True); ax.set_yticks(np.arange(-0.5, len(CLASSES)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1); ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("Lớp dự đoán")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(CLASSES)), [cls(c) for c in CLASSES], fontsize=6.5)
    ax0.set_ylabel("Lớp thật")
    fig.tight_layout(w_pad=0.6)
    save(fig, out_dir, f"fig_confusion_{variant}")


def fig_reliability(rel: dict, cal: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
    for ax, m in zip(axes, ("lr", "rf", "xgb")):
        key = f"{m}-base"
        if key not in rel:
            continue
        ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.8)
        for kind, color, label in (("raw", NEUTRAL, "Trước hiệu chuẩn"), ("temperature", MODEL_COLOR[m], "Sau temperature scaling")):
            b = rel[key][kind]
            keep = np.array(b["count"]) >= 30                     # bỏ khoảng quá ít mẫu
            ax.plot(np.array(b["confidence"])[keep], np.array(b["accuracy"])[keep], color=color, marker="o", ms=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=label)
        row = cal[(cal.model == m) & (cal.variant == "base")].iloc[0]
        ax.set_title(MODEL_LABELS[m], loc="left", color=MODEL_COLOR[m])
        ax.text(0.03, 0.97, f"ECE {row['ece_raw_mean']:.3f} - {row['ece_temperature_mean']:.3f}\nT = {row['temperature_mean']:.2f}".replace(".", ","),
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("Độ tin cậy của dự đoán")
        ax.legend(loc="lower right", fontsize=6.5, handlelength=1.4)
    axes[0].set_ylabel("Tỷ lệ dự đoán đúng")
    fig.tight_layout()
    save(fig, out_dir, "fig_reliability")


def fig_weight_tradeoff(pairs: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    y = np.arange(len(CLASSES))
    for ax, m in zip(axes, ("lr", "rf", "xgb")):
        sel = pairs[(pairs.a_key == f"{m}-weighted") & (pairs.b_key == f"{m}-base")]
        if sel.empty:
            continue
        row = sel.iloc[0]
        d = np.array([row[f"d_recall_{c}"] for c in CLASSES])
        lo = np.array([row[f"d_recall_{c}_lo"] for c in CLASSES]); hi = np.array([row[f"d_recall_{c}_hi"] for c in CLASSES])
        ax.barh(y, d, height=0.62, color=np.where(d >= 0, POS, NEG))
        ax.hlines(y, lo, hi, color=INK, lw=0.9)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{MODEL_LABELS[m]}", loc="left", color=MODEL_COLOR[m])
        ax.set_xlabel(f"Δ recall  (Δ macro-F1 = {row['d_macro_f1']:+.3f})".replace(".", ","))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [cls(c) for c in CLASSES]); axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, out_dir, "fig_weight_tradeoff")


def fig_cost(cost: pd.DataFrame, out_dir: Path) -> None:
    base = cost[cost.variant == "base"].set_index("model")
    panels = [("latency_single_median_ms", "Độ trễ 1 luồng (ms)", "{:.2f}"),
              ("latency_batch_us_per_flow", "Lô 1.024 (µs/luồng)", "{:.1f}"),
              ("train_seconds", "Huấn luyện (giây)", "{:.0f}"),
              ("model_size_mb", "Mô hình nén (MiB)", "{:.2f}")]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.0), sharey=True)
    models = [m for m in ("lr", "rf", "xgb") if m in base.index]
    for ax, (col, title, fmt) in zip(axes, panels):
        vals = [base.loc[m, f"{col}_mean"] for m in models]
        ax.barh(range(len(models)), vals, height=0.5, color=[MODEL_COLOR[m] for m in models])
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.03, i, fmt.format(v).replace(".", ","), va="center", fontsize=7.5, color=INK)
        ax.set_xlim(0, max(vals) * 1.32)
        ax.set_title(title, loc="left", fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(models)), [SHORT[m] for m in models]); axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.5)
    save(fig, out_dir, "fig_cost")


def fig_roc_small_multiples(runs: list[dict], primary_seed: int, out_dir: Path) -> None:
    sel = {r["model"]: r for r in runs if r["seed"] == primary_seed and r["variant"] == "base"}
    probs = {}
    for model, run in sel.items():
        data = load_preds(run)
        scaler = TemperatureScaler()
        scaler.temperature_ = run["calibration"]["temperature_value"]
        probs[model] = (data["y_test"], scaler.transform(data["P_test"]))
    fig, axes = plt.subplots(2, 5, figsize=(7.6, 3.5), sharex=True, sharey=True)
    for k, (ax, c) in enumerate(zip(axes.ravel(), CLASSES)):
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
        for m in ("lr", "rf", "xgb"):
            if m not in sel:
                continue
            y, scores = probs[m]
            fpr, tpr, _ = roc_curve(y == k, scores[:, k])
            ax.plot(fpr, tpr, color=MODEL_COLOR[m], lw=1.4, label=f"{SHORT[m]}")
        aucs = " / ".join(f"{sel[m]['test']['per_class_auc'][c]:.2f}" for m in ("lr", "rf", "xgb") if m in sel).replace(".", ",")
        ax.set_title(cls(c), loc="left", fontsize=8)
        ax.text(0.97, 0.05, aucs, transform=ax.transAxes, ha="right", fontsize=6.5, color=MUTED)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    axes[0, 0].legend(loc="center right", fontsize=6.5, handlelength=1.2)
    fig.supxlabel("Tỷ lệ dương tính giả (FPR)   ·   số ở góc: AUC của LR / RF / XGBoost", fontsize=8, color=MUTED)
    fig.supylabel("Tỷ lệ phát hiện (TPR)", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, out_dir, "fig_roc_per_class")


def fig_alert_roc(runs: list[dict], primary_seed: int, out_dir: Path) -> None:
    """ROC của cảnh báo nhị phân p_attack = 1 - P(Normal), kèm điểm vận hành tau* đã khóa từ validation."""
    sel = {r["model"]: r for r in runs if r["seed"] == primary_seed and r["variant"] == "base"}
    fig, ax = plt.subplots(figsize=(3.9, 3.5))
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
    for m in ("lr", "rf", "xgb"):
        if m not in sel:
            continue
        p = load_preds(sel[m])
        ts = TemperatureScaler().fit(p["P_val"], p["y_val"])
        fpr, tpr, _ = roc_curve(p["y_test"] != NORMAL_ID, attack_probability(ts.transform(p["P_test"])))
        a = sel[m]["alert"]
        ax.plot(fpr, tpr, color=MODEL_COLOR[m], label=f"{SHORT[m]}  (τ* = {a['tau']:.2f})".replace(".", ","))
        ax.scatter([a["false_alarm_rate"]], [a["detection_rate"]], s=55, color=MODEL_COLOR[m], edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_xlim(0, 0.6); ax.set_ylim(0.4, 1.01)
    ax.set_xlabel("Tỷ lệ cảnh báo nhầm trên Normal (FPR)"); ax.set_ylabel("Tỷ lệ phát hiện tấn công (TPR)")
    ax.set_title("Cảnh báo nhị phân trên test · ● điểm vận hành τ*", loc="left", fontsize=8.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, out_dir, "fig_alert_roc")


def fig_pr(runs: list[dict], auprc: pd.DataFrame, primary_seed: int, out_dir: Path) -> None:
    """(a) Đường Precision-Recall của cảnh báo nhị phân + điểm τ*; (b) AUPRC từng lớp so với mốc ngẫu nhiên."""
    sel = {r["model"]: r for r in runs if r["seed"] == primary_seed and r["variant"] == "base"}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    prev = None
    for m in ("lr", "rf", "xgb"):
        if m not in sel:
            continue
        p = load_preds(sel[m])
        ts = TemperatureScaler().fit(p["P_val"], p["y_val"])
        is_attack = p["y_test"] != NORMAL_ID
        prec, rec, _ = precision_recall_curve(is_attack, attack_probability(ts.transform(p["P_test"])))
        prev = float(is_attack.mean())
        ap = auprc[(auprc.group == "chính") & (auprc.model == m) & (auprc.variant == "base")]["auprc_alert_mean"].iloc[0]
        ax.plot(rec, prec, color=MODEL_COLOR[m], lw=1.5, label=f"{SHORT[m]}  (AUPRC {ap:.3f})".replace(".", ","))
        a = sel[m]["alert"]
        ax.scatter([a["detection_rate"]], [a["alert_precision"]], s=55, color=MODEL_COLOR[m], edgecolors="white",
                   linewidths=1.5, zorder=5)
    if prev is not None:
        ax.axhline(prev, color=NEUTRAL, lw=0.9, ls="--")
        ax.text(0.02, prev + 0.015, f"mốc ngẫu nhiên = tỷ lệ tấn công {prev:.2f}".replace(".", ","), fontsize=7, color=MUTED)
    ax.set_xlim(0, 1.01); ax.set_ylim(0.3, 1.01)
    ax.set_xlabel("Recall (tỷ lệ phát hiện)"); ax.set_ylabel("Precision của cảnh báo")
    ax.set_title("(a) Cảnh báo nhị phân · ● điểm τ*", loc="left", fontsize=8.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17), fontsize=7)

    ax = axes[1]
    base = auprc[(auprc.group == "chính") & (auprc.variant == "base")].set_index("model")
    order = sorted(CLASSES, key=lambda c: base[f"prevalence_{c}"].iloc[0])
    y = np.arange(len(order))
    for i, m in enumerate(m for m in ("lr", "rf", "xgb") if m in base.index):
        vals = [base.loc[m, f"auprc_{c}_mean"] for c in order]
        ax.scatter(vals, y + (i - 1) * 0.22, s=22, color=MODEL_COLOR[m], label=SHORT[m], zorder=3)
    prevs = [base[f"prevalence_{c}"].iloc[0] for c in order]
    ax.scatter(prevs, y, marker="|", s=90, color=INK, lw=1.4, label="mốc ngẫu nhiên (tỷ lệ lớp)", zorder=4)
    ax.set_yticks(y, [cls(c) for c in order], fontsize=7.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("AUPRC trên test (trung bình 5 seed)")
    ax.set_title("(b) AUPRC từng lớp (mô hình gốc)", loc="left", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=4, fontsize=6.8, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    save(fig, out_dir, "fig_pr")


def fig_decision_curve(curves: pd.DataFrame, out_dir: Path) -> None:
    """Lợi ích ròng của cảnh báo nhị phân theo ngưỡng xác suất pt (DCA), gốc và có trọng số lớp."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
    ref = curves.groupby("pt")[["treat_all", "prevalence"]].first()
    prev = float(ref["prevalence"].iloc[0])
    for ax, variant in zip(axes, ("base", "weighted")):
        ax.axhline(0, color=INK, lw=0.9, label="Không cảnh báo")
        ax.plot(ref.index, ref["treat_all"], color=NEUTRAL, lw=1.2, ls="--", label="Cảnh báo tất cả")
        for m in ("lr", "rf", "xgb"):
            g = curves[(curves.model == m) & (curves.variant == variant)]
            if g.empty:
                continue
            ax.plot(g.pt, g.nb_mean, color=MODEL_COLOR[m], lw=1.6, label=SHORT[m])
            ax.fill_between(g.pt, g.nb_mean - g.nb_std, g.nb_mean + g.nb_std, color=MODEL_COLOR[m], alpha=0.15, lw=0)
        ax.set_xlim(0, 1); ax.set_ylim(-0.25, prev + 0.03)
        ax.set_title(f"Biến thể {VARIANT_VI[variant]}", loc="left", fontsize=8.5)
    axes[0].set_ylabel("Lợi ích ròng NB (trên mỗi luồng)")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.supxlabel("Ngưỡng xác suất pt   ·   giá một cảnh báo nhầm : lợi ích một lần bắt đúng = pt : (1 − pt)   ·   dải mờ: ±1 độ lệch chuẩn qua 5 seed",
                  fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, out_dir, "fig_decision_curve")


def fig_protocols(proto: pd.DataFrame, out_dir: Path) -> None:
    order = ["clean", "raw", "pooled"]
    names = {"clean": "Đề tài\n(sạch, không rò rỉ)", "raw": "Tệp chia sẵn\nnguyên bản", "pooled": "Gộp rồi chia\nngẫu nhiên 80/20"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    multi = proto[proto.task == "multiclass"].groupby(["protocol", "model"])["macro_f1"].mean().unstack()
    x = np.arange(len(order)); w = 0.25
    for i, m in enumerate([m for m in ("lr", "rf", "xgb") if m in multi.columns]):
        vals = [multi.loc[p, m] if p in multi.index else np.nan for p in order]
        axes[0].bar(x + (i - 1) * w, vals, width=w - 0.03, color=MODEL_COLOR[m], label=SHORT[m])
        for xi, v in zip(x + (i - 1) * w, vals):
            if np.isfinite(v):
                axes[0].text(xi, v + 0.012, f"{v:.2f}".replace(".", ","), ha="center", fontsize=6.8, color=INK)
    axes[0].set_xticks(x, [names[p] for p in order], fontsize=7.5)
    axes[0].set_ylim(0, 1); axes[0].set_title("macro-F1 đa lớp (10 lớp)", loc="left"); axes[0].legend(loc="upper left", ncol=3)
    axes[0].grid(axis="x", visible=False)

    binary = proto[proto.task == "binary"].groupby("protocol")["accuracy"].mean()
    vals = [binary.get(p, np.nan) for p in order]
    axes[1].bar(x, vals, width=0.42, color=MODEL_COLOR["rf"])
    for xi, v in zip(x, vals):
        if np.isfinite(v):
            axes[1].text(xi, v + 0.004, f"{v * 100:.2f}%".replace(".", ","), ha="center", fontsize=7.5, color=INK)
    axes[1].axhline(0.9998, color=INK, lw=1)
    axes[1].text(len(order) - 0.52, 0.9998 + 0.004, "Bài báo nền công bố: 99,98%", ha="right", fontsize=7.5, color=INK)
    axes[1].set_xticks(x, [names[p] for p in order], fontsize=7.5)
    axes[1].set_ylim(0.75, 1.03); axes[1].set_title("Accuracy nhị phân của Random Forest", loc="left")
    axes[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out_dir, "fig_protocols")


def fig_importance(imp: pd.DataFrame, out_dir: Path, top: int = 12) -> None:
    models = [m for m in ("lr", "rf", "xgb") if m in set(imp.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(7.6, 3.1))
    for ax, m in zip(np.atleast_1d(axes), models):
        g = imp[imp.model == m].sort_values("importance_mean", ascending=False).head(top).iloc[::-1]
        ax.barh(g.feature, g.importance_mean, xerr=g.importance_std, height=0.6, color=MODEL_COLOR[m],
                error_kw={"ecolor": INK, "elinewidth": 0.8})
        ax.set_title(MODEL_LABELS[m], loc="left", color=MODEL_COLOR[m])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=7)
    fig.supxlabel("Mức giảm macro-F1 trên mẫu test khi xáo trộn một đặc trưng (vạch: độ lệch chuẩn giữa các lần xáo trộn)", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, out_dir, "fig_importance")


def fig_fulldata(full: pd.DataFrame, out_dir: Path) -> None:
    """RF nhị phân trên bộ đầy đủ theo bốn thiết lập A-D: Accuracy và F1 của lớp tấn công (trung bình, min-max giữa các seed)."""
    keys = ["setting", "setting_name"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, col, title in zip(axes, ("accuracy", "f1"), ("Accuracy nhị phân", "F1 của lớp tấn công")):
        g = full.groupby(keys, sort=True)[col].agg(["mean", "min", "max"]).reset_index()
        y = np.arange(len(g))
        ax.hlines(y, g["min"], g["max"], color=INK, lw=1.0, zorder=2)
        ax.scatter(g["mean"], y, s=42, color=MODEL_COLOR["rf"], zorder=3, edgecolor="white", linewidth=0.8)
        lo = float(g["min"].min())
        span = 1.0 - lo
        for yi, v, hi in zip(y, g["mean"], g["max"]):
            ax.text(hi + span * 0.06, yi, f"{v * 100:.2f}%".replace(".", ","), va="center", fontsize=8, color=INK)
        ax.set_xlim(lo - span * 0.25, 1.0 + span * 0.42)
        ax.set_xticks([t for t in ax.get_xticks() if lo - span * 0.25 <= t <= 1.0 + 1e-9])
        ax.set_xlim(lo - span * 0.25, 1.0 + span * 0.42)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.1f}".replace(".", ",")))
        ax.set_title(title + " (%)", loc="left")
        ax.grid(axis="y", visible=False)
        if col == "accuracy":
            ax.axvline(0.9998, color=INK, lw=1, ls="--")
            ax.text(0.9998 + span * 0.03, len(g) - 0.62, "Bài báo nền:\n99,98%", ha="left", va="center", fontsize=7, color=INK)
            ax.set_yticks(y, [f"{k}. {n}" for k, n in zip(g["setting"], g["setting_name"])], fontsize=7.5)
            ax.set_ylim(len(g) - 0.35, -0.6)
    fig.text(0.01, 0.005, "Random Forest, bộ đầy đủ 2,54 triệu bản ghi. Chấm: trung bình các seed; vạch: min–max. Hai trục hoành có thang khác nhau.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out_dir, "fig_fulldata")


# Số liệu trích nguyên văn từ tóm tắt/bảng của chính các bài báo (đã đối chiếu nguồn).
PUBLISHED_ACCURACY = [
    # (nhãn hàng, [(accuracy %, chú thích trên điểm)])
    ("2020 · Kasongo & Sun\nUNSW-NB15, nhị phân, cây quyết định", [(88.13, "88,13"), (90.85, "90,85 (sau chọn đặc trưng)")]),
    ("2023 · Rashid và cs.\nEdge-IIoTset, học liên kết", [(92.49, "92,49"), (93.92, "93,92 (tập trung)")]),
    ("2025 · Ali (bài báo nền)\nUNSW-NB15, nhị phân, 8 mô hình",
     [(86.0, "86,0 (Naive Bayes)"), (95.1, ""), (95.5, ""), (96.6, "~95,1–98,1"), (95.7, ""), (98.0, ""), (98.1, ""), (99.97, ""), (99.98, "99,98 (RF)")]),
]


def fig_literature(main: pd.DataFrame, proto: pd.DataFrame | None, out_dir: Path, full: pd.DataFrame | None = None) -> None:
    """Accuracy công bố qua các năm và kết quả của đề tài (không so sánh trực tiếp được)."""
    rows = [(label, pts, NEUTRAL) for label, pts in PUBLISHED_ACCURACY]
    fmt = lambda v: f"{v:.1f}".replace(".", ",")  # noqa: E731
    if full is not None and not full.empty:
        acc = (full.groupby("setting")["accuracy"].mean() * 100).sort_values()
        pts = [(float(v), "") for v in acc]
        pts[0] = (pts[0][0], f"{fmt(acc.min())}–{fmt(acc.max())} (4 thiết lập)")
        rows.append(("2026 · Đề tài này\nRF nhị phân, bộ đầy đủ 2,54 triệu", pts, MODEL_COLOR["lr"]))
    if proto is not None and not proto.empty:
        b = proto[proto.task == "binary"].groupby("protocol")["accuracy"].mean() * 100
        if "raw" in b:
            rows.append(("2026 · Đề tài này\nRF nhị phân, tệp chia sẵn nguyên bản", [(float(b["raw"]), fmt(b["raw"]))], MODEL_COLOR["lr"]))
        if "clean" in b:
            rows.append(("2026 · Đề tài này\nRF nhị phân, đã chặn rò rỉ", [(float(b["clean"]), fmt(b["clean"]))], MODEL_COLOR["lr"]))
    x10 = float(main[(main.model == "xgb") & (main.variant == "base")].accuracy_mean.iloc[0] * 100)
    rows.append(("2026 · Đề tài này\nXGBoost 10 lớp, đã chặn rò rỉ", [(x10, fmt(x10))], MODEL_COLOR["lr"]))

    fig, ax = plt.subplots(figsize=(7.2, 3.5 + 0.38 * max(0, len(rows) - 6)))
    for yi, (_, pts, color) in enumerate(rows):
        xs = [p[0] for p in pts if not p[1].startswith("~")]
        ax.hlines(yi, min(xs), max(xs), color=color, lw=1.2, alpha=0.5)
        ax.scatter(xs, [yi] * len(xs), s=46, color=color, edgecolors="white", linewidths=1.2, zorder=3)
        real = [(x, n) for x, n in pts if not n.startswith("~")]
        for k, (x, note) in enumerate(pts):
            if not note:
                continue
            if note.startswith("~"):  # nhãn cho cả cụm điểm, đặt phía dưới đường nối
                ax.text(x, yi + 0.2, note[1:], ha="center", va="top", fontsize=7.2, color=INK)
            elif len(real) == 1:
                ax.text(x, yi - 0.24, note, ha="center", va="bottom", fontsize=7.2, color=INK)
            else:  # điểm trái: nhãn kết thúc tại điểm; điểm phải: nhãn bắt đầu từ điểm (tránh chồng chữ)
                left = x == min(v for v, _ in real)
                right_edge = x > 97
                ax.text(x, yi - 0.24, note, ha="right" if (left or right_edge) else "left", va="bottom", fontsize=7.2, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.5, -0.75)
    ax.set_xlim(70, 101.5)
    ax.set_xlabel("Accuracy (%)")
    ax.scatter([], [], s=46, color=NEUTRAL, label="Số công bố trong bài báo")
    ax.scatter([], [], s=46, color=MODEL_COLOR["lr"], label="Kết quả của đề tài")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out_dir, "fig_literature")


def fig_reference_models(ref: pd.DataFrame, out_dir: Path) -> None:
    """macro-F1 và Accuracy của 3 mô hình chính + 5 mô hình đối chứng trên cùng tập test đã làm sạch."""
    ref = ref.sort_values("macro_f1_mean", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    y = np.arange(len(ref))
    colors = [MODEL_COLOR.get(m, NEUTRAL) for m in ref.model]
    for ax, col, title in zip(axes, ("macro_f1", "accuracy"), ("macro-F1 (10 lớp)", "Accuracy (10 lớp)")):
        vals, sd = ref[f"{col}_mean"].to_numpy(), ref[f"{col}_std"].fillna(0).to_numpy()
        ax.barh(y, vals, height=0.58, color=colors)
        ax.hlines(y, vals - sd, vals + sd, color=INK, lw=0.9)
        for yi, v, e in zip(y, vals, sd):
            ax.text(v + e + 0.015, yi, f"{v:.3f}".replace(".", ","), va="center", fontsize=7.5, color=INK)
        ax.set_xlim(0, 1); ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, ref.label, fontsize=7.8)
    fig.text(0.01, 0.005, "Màu: ba mô hình chính của đề tài; xám: mô hình đối chứng. Vạch đen: ± độ lệch chuẩn giữa các seed.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out_dir, "fig_reference_models")


def fig_toniot(ton: pd.DataFrame, out_dir: Path) -> None:
    """Bộ dữ liệu thứ hai: macro-F1 theo mô hình/biến thể (giao thức sạch) và Random Forest dưới hai giao thức."""
    ton = ton.copy()
    ton["macro_f1"] = [x["macro_f1"] for x in ton.test]
    ton["accuracy"] = [x["accuracy"] for x in ton.test]
    clean, naive = ton[ton.protocol == "clean"], ton[ton.protocol == "naive"]
    g = clean.groupby(["model", "variant"])["macro_f1"].mean()
    fmt = lambda v: f"{v:.3f}".replace(".", ",")  # noqa: E731
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.55, 1]})
    x = np.arange(3); w = 0.38
    for i, variant in enumerate(("base", "weighted")):
        vals = [g.get((m, variant), np.nan) for m in ("lr", "rf", "xgb")]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w - 0.04, color=[MODEL_COLOR[m] for m in ("lr", "rf", "xgb")],
                      alpha=1.0 if variant == "base" else 0.55)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, fmt(v), ha="center", fontsize=7.2, color=INK)
    ax.set_xticks(x, [SHORT[m] for m in ("lr", "rf", "xgb")])
    ax.set_ylim(0, 1.12); ax.set_ylabel("macro-F1 trên test")
    ax.set_title("Giao thức sạch (đậm: gốc · nhạt: có trọng số lớp)", loc="left", fontsize=8.2)
    ax.grid(axis="x", visible=False)

    rf_clean = clean[(clean.model == "rf") & (clean.variant == "base")]
    pairs = [("macro-F1", rf_clean.macro_f1.mean(), naive.macro_f1.mean()), ("Accuracy", rf_clean.accuracy.mean(), naive.accuracy.mean())]
    x2 = np.arange(len(pairs))
    for i, (name, alpha) in enumerate((("sạch", 1.0), ("“ngây thơ”", 0.55))):
        vals = [p[i + 1] for p in pairs]
        bars = ax2.bar(x2 + (i - 0.5) * w, vals, width=w - 0.04, color=MODEL_COLOR["rf"], alpha=alpha, label=name)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.004, fmt(v), ha="center", fontsize=7.2, color=INK)
    ax2.set_xticks(x2, [p[0] for p in pairs])
    ax2.set_ylim(0.9, 1.008)
    ax2.set_title("Random Forest: hai giao thức", loc="left", fontsize=8.2)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left", ncols=2, handlelength=1.2, columnspacing=1.0)
    ax2.grid(axis="x", visible=False)
    fig.text(0.99, 0.01, "Trục phải bắt đầu từ 0,9", ha="right", fontsize=6.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out_dir, "fig_toniot")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res = ROOT / cfg["results_dir"]
    tab, out_dir = res / "tables", res / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    runs = load_runs(res / "raw")
    report = json.loads((res / "data_cleaning_report.json").read_text(encoding="utf-8"))
    print("Đang vẽ:")
    fig_class_distribution(report, out_dir)
    fig_pipeline(report, runs, out_dir, cfg["primary_seed"])
    fig_architecture(cfg, runs, out_dir)

    if (tab / "runs.csv").exists():
        df = pd.read_csv(tab / "runs.csv")
        ci = pd.read_csv(tab / "bootstrap_ci.csv")
        fig_seed_stability(df, ci, out_dir)
        fig_recall_heatmap(pd.read_csv(tab / "per_class_recall.csv"), out_dir)
        cms = dict(np.load(tab / "confusion_matrices.npz"))
        fig_confusion(cms, out_dir, "base")
        if any(k.endswith("-weighted") for k in cms):
            fig_confusion(cms, out_dir, "weighted")
        fig_reliability(json.loads((tab / "reliability.json").read_text(encoding="utf-8")), pd.read_csv(tab / "calibration.csv"), out_dir)
        fig_weight_tradeoff(pd.read_csv(tab / "paired_bootstrap.csv"), out_dir)
        fig_cost(pd.read_csv(tab / "cost.csv"), out_dir)
        fig_roc_small_multiples(runs, cfg["primary_seed"], out_dir)
        fig_alert_roc(runs, cfg["primary_seed"], out_dir)
        if (tab / "auprc.csv").exists():
            fig_pr(runs, pd.read_csv(tab / "auprc.csv"), cfg["primary_seed"], out_dir)
        if (tab / "decision_curve.csv").exists():
            fig_decision_curve(pd.read_csv(tab / "decision_curve.csv"), out_dir)
    proto_path = res / "protocols" / "protocol_runs.json"
    if proto_path.exists():
        fig_protocols(pd.DataFrame(json.loads(proto_path.read_text(encoding="utf-8"))), out_dir)
    imp_path = tab / "permutation_importance.csv"
    if imp_path.exists():
        fig_importance(pd.read_csv(imp_path), out_dir)
    full_path = res / "fulldata" / "fulldata_runs.json"
    if full_path.exists():
        fig_fulldata(pd.DataFrame(json.loads(full_path.read_text(encoding="utf-8"))), out_dir)
    if (tab / "main_metrics.csv").exists():
        proto = pd.DataFrame(json.loads(proto_path.read_text(encoding="utf-8"))) if proto_path.exists() else None
        full = pd.DataFrame(json.loads(full_path.read_text(encoding="utf-8"))) if full_path.exists() else None
        fig_literature(pd.read_csv(tab / "main_metrics.csv"), proto, out_dir, full)
    ref_path = tab / "reference_models.csv"
    if ref_path.exists() and len(pd.read_csv(ref_path)) > 3:
        fig_reference_models(pd.read_csv(ref_path), out_dir)
    ton_path = res / "toniot" / "toniot_runs.json"
    if ton_path.exists():
        fig_toniot(pd.DataFrame(json.loads(ton_path.read_text(encoding="utf-8"))), out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
