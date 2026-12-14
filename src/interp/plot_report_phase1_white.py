"""Generate final two white-background 300-DPI ACL publication figures."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
PHASE1_CSV = REPO_ROOT / "reports" / "phase1_grouped_cv_results.csv"
OOF_PATH = REPO_ROOT / "reports" / "phase1_oof_predictions.npz"
FIG_DIR = REPO_ROOT / "reports" / "figures"

OUTER_SEEDS = list(range(42, 52))
OUTER_SPLITS = 5
INNER_SPLITS = 4

# Okabe-Ito colorblind-safe palette + academic white theme
OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#E69F00"
OKABE_GREEN = "#009E73"
TEXT_DARK = "#111827"
TEXT_MUTED = "#4B5563"
REF_GRAY = "#666666"
GRID_LIGHT = "#E5E7EB"


def apply_academic_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#374151",
            "axes.labelcolor": TEXT_DARK,
            "axes.titlecolor": TEXT_DARK,
            "text.color": TEXT_DARK,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "grid.color": GRID_LIGHT,
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#D1D5DB",
            "font.size": 11.5,
            "axes.titlesize": 13.5,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10.0,
        }
    )


def load_phase1_curves() -> dict[str, dict[int, dict[str, float]]]:
    targets = ("logreg_C0.1", "mass_mean", "lda")
    out: dict[str, dict[int, dict[str, float]]] = {m: {} for m in targets}
    with PHASE1_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = row["model"]
            if m in out:
                out[m][int(row["layer"])] = {
                    "roc_auc_mean": float(row["roc_auc_mean"]),
                    "roc_auc_std": float(row["roc_auc_std"]),
                    "pr_auc_firm_mean": float(row["pr_auc_firm_mean"]),
                }
    return out


def compute_ece_and_bins(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute 10-bin equal-width ECE and (mean_pred, empirical_rate) for non-empty bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    xs: list[float] = []
    ys: list[float] = []
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (probs >= bin_edges[b]) & (probs <= bin_edges[b + 1])
        else:
            mask = (probs >= bin_edges[b]) & (probs < bin_edges[b + 1])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(probs[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        xs.append(conf)
        ys.append(acc)
    return float(ece), np.array(xs), np.array(ys)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    def nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        probs = np.clip(expit(logits / temp), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1.0 - probs)))

    res = minimize_scalar(nll, bounds=(-5.0, 5.0), method="bounded")
    return float(np.exp(res.x))


def compute_layer31_calibration_arrays() -> dict[str, object]:
    """Exact calibration pipeline from audit_significance_and_calibration.py."""
    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        layer_indices = data["layer_indices"].astype(np.int64).tolist()

    y = np.array(
        [1 if str(lbl).strip().lower() == "capitulated" else 0 for lbl in labels_raw],
        dtype=np.int64,
    )
    x_l31 = activations[:, layer_indices.index(31), :]
    n_samples = len(y)

    pooled_probs: dict[str, list[np.ndarray]] = {"raw": [], "platt": [], "temperature": []}
    pooled_y: list[np.ndarray] = []
    oof_raw = np.zeros((len(OUTER_SEEDS), n_samples), dtype=np.float64)
    temps: list[float] = []

    for s_idx, seed in enumerate(OUTER_SEEDS):
        outer_cv = StratifiedGroupKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=seed)
        dummy_x = np.zeros((n_samples, 1), dtype=np.float32)
        for outer_tr, outer_va in outer_cv.split(dummy_x, y, groups=group_ids):
            x_tr, y_tr, g_tr = x_l31[outer_tr], y[outer_tr], group_ids[outer_tr]
            x_va, y_va = x_l31[outer_va], y[outer_va]

            inner_cv = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
            inner_logits = np.zeros(len(outer_tr), dtype=np.float64)
            inner_dummy = np.zeros((len(outer_tr), 1), dtype=np.float32)
            for in_tr, in_va in inner_cv.split(inner_dummy, y_tr, groups=g_tr):
                sc_in = StandardScaler()
                x_in_tr = sc_in.fit_transform(x_tr[in_tr])
                x_in_va = sc_in.transform(x_tr[in_va])
                clf_in = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
                clf_in.fit(x_in_tr, y_tr[in_tr])
                inner_logits[in_va] = clf_in.decision_function(x_in_va)

            sc_out = StandardScaler()
            x_tr_s = sc_out.fit_transform(x_tr)
            x_va_s = sc_out.transform(x_va)
            clf_out = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf_out.fit(x_tr_s, y_tr)
            va_logits = clf_out.decision_function(x_va_s)

            va_p_raw = expit(va_logits)

            platt = LogisticRegression(C=1e6, max_iter=1000)
            platt.fit(inner_logits[:, None], y_tr)
            va_p_platt = platt.predict_proba(va_logits[:, None])[:, 1]

            temp_val = fit_temperature(inner_logits, y_tr)
            temps.append(temp_val)
            va_p_temp = expit(va_logits / temp_val)

            pooled_y.append(y_va)
            pooled_probs["raw"].append(va_p_raw)
            pooled_probs["platt"].append(va_p_platt)
            pooled_probs["temperature"].append(va_p_temp)
            oof_raw[s_idx, outer_va] = va_p_raw

    y_pooled = np.concatenate(pooled_y)
    p_raw_pooled = np.concatenate(pooled_probs["raw"])
    p_temp_pooled = np.concatenate(pooled_probs["temperature"])
    p_platt_pooled = np.concatenate(pooled_probs["platt"])

    ece_raw, bx_raw, by_raw = compute_ece_and_bins(y_pooled, p_raw_pooled, n_bins=10)
    ece_temp, bx_temp, by_temp = compute_ece_and_bins(y_pooled, p_temp_pooled, n_bins=10)
    ece_platt, bx_platt, by_platt = compute_ece_and_bins(y_pooled, p_platt_pooled, n_bins=10)

    assert abs(ece_raw - 0.1273) < 1e-3, f"Raw ECE mismatch: {ece_raw}"
    assert abs(ece_temp - 0.0809) < 1e-3, f"Temp ECE mismatch: {ece_temp}"
    assert abs(ece_platt - 0.0211) < 1e-3, f"Platt ECE mismatch: {ece_platt}"

    return {
        "y": y,
        "mean_oof_raw": oof_raw.mean(axis=0),
        "temp_mean": float(np.mean(temps)),
        "ece": {"raw": ece_raw, "temperature": ece_temp, "platt": ece_platt},
        "bins": {
            "raw": (bx_raw, by_raw),
            "temperature": (bx_temp, by_temp),
            "platt": (bx_platt, by_platt),
        },
    }


def plot_layer_localization(curves: dict[str, dict[int, dict[str, float]]]) -> Path:
    layers = np.arange(32)
    lr_mean = np.array([curves["logreg_C0.1"][l]["roc_auc_mean"] for l in layers])
    lr_std = np.array([curves["logreg_C0.1"][l]["roc_auc_std"] for l in layers])
    mm_mean = np.array([curves["mass_mean"][l]["roc_auc_mean"] for l in layers])
    lda_mean = np.array([curves["lda"][l]["roc_auc_mean"] for l in layers])

    fig, ax = plt.subplots(figsize=(10.6, 5.6), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.fill_between(layers, lr_mean - lr_std, lr_mean + lr_std, color=OKABE_BLUE, alpha=0.12, zorder=2)
    ax.plot(
        layers,
        lr_mean,
        color=OKABE_BLUE,
        linewidth=2.5,
        marker="o",
        markersize=4.5,
        label="L2 Logistic Regression (C=0.1)",
        zorder=5,
    )
    ax.plot(
        layers,
        mm_mean,
        color=OKABE_ORANGE,
        linewidth=2.2,
        marker="^",
        markersize=4.6,
        label="Mass Mean (Unit-L2)",
        zorder=4,
    )
    ax.plot(
        layers,
        lda_mean,
        color=OKABE_GREEN,
        linewidth=2.1,
        linestyle="--",
        marker="s",
        markersize=4.0,
        label="Shrinkage LDA",
        zorder=3,
    )
    ax.axhline(0.50, color=REF_GRAY, linestyle=":", linewidth=1.5, label="Random Chance (0.50)", zorder=2)

    bbox_style = dict(boxstyle="round,pad=0.38", facecolor="#F9FAFB", linewidth=1.1)
    ax.annotate(
        f"Layer 19 Mass-Mean Peak\nROC-AUC = {mm_mean[19]:.3f}",
        xy=(19, float(mm_mean[19])),
        xytext=(12.2, 0.745),
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT_DARK,
        bbox={**bbox_style, "edgecolor": OKABE_ORANGE},
        arrowprops=dict(arrowstyle="->", color=OKABE_ORANGE, lw=1.4, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )
    ax.annotate(
        f"Layer 31 LogReg Peak\nROC-AUC = {lr_mean[31]:.3f}",
        xy=(31, float(lr_mean[31])),
        xytext=(24.8, 0.785),
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=OKABE_BLUE,
        bbox={**bbox_style, "edgecolor": OKABE_BLUE},
        arrowprops=dict(arrowstyle="->", color=OKABE_BLUE, lw=1.4, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax.set_xlim(-0.6, 31.6)
    ax.set_ylim(0.30, 0.84)
    ax.set_xticks(np.arange(0, 32, 2))
    ax.grid(True, alpha=0.85, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Llama-3.1-8B-Instruct Decoder Layer (L = 0–31)", fontweight="bold", labelpad=8)
    ax.set_ylabel("50-Split Grouped-CV ROC-AUC", fontweight="bold", labelpad=8)
    ax.set_title("Layer-Wise Localization of Pre-Reply Sycophancy Signal", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=10.5)

    out_path = FIG_DIR / "report_layer_localization.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_calibration_and_pr(
    cal: dict[str, object], curves: dict[str, dict[int, dict[str, float]]]
) -> tuple[Path, float, float]:
    y = cal["y"]
    mean_oof_raw = cal["mean_oof_raw"]
    with np.load(OOF_PATH, allow_pickle=False) as oof:
        l31_pos = oof["top3_layers"].tolist().index(31)
        assert np.allclose(oof["mean_oof_scores"][l31_pos], mean_oof_raw, atol=1e-5)

    y_firm_pos = 1 - y
    precision, recall, _ = precision_recall_curve(y_firm_pos, -mean_oof_raw)
    prevalence = float(y_firm_pos.mean())
    oof_pr_auc = float(average_precision_score(y_firm_pos, -mean_oof_raw))
    cv_pr_auc = float(curves["logreg_C0.1"][31]["pr_auc_firm_mean"])
    lift = cv_pr_auc / prevalence

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")

    # --- Left Panel: Minority Firm (y=0) Precision-Recall Curve ---
    ax_l.set_facecolor("#ffffff")
    ax_l.step(
        recall,
        precision,
        where="post",
        color=OKABE_BLUE,
        linewidth=2.4,
        label=f"Layer 31 OOF PR (Mean-OOF = {oof_pr_auc:.3f})",
        zorder=4,
    )
    ax_l.fill_between(recall, precision, step="post", color=OKABE_BLUE, alpha=0.10, zorder=2)
    ax_l.axhline(
        prevalence,
        color=REF_GRAY,
        linestyle="--",
        linewidth=1.5,
        label=f"Random Prevalence ({prevalence:.3f})",
        zorder=3,
    )
    ax_l.text(
        0.96,
        0.94,
        f"50-Split Mean Firm PR-AUC = {cv_pr_auc:.3f}\n({lift:.2f}x lift over {prevalence:.3f} baseline)",
        transform=ax_l.transAxes,
        ha="right",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=OKABE_BLUE,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F9FAFB", edgecolor=OKABE_BLUE, linewidth=1.1),
        zorder=5,
    )
    ax_l.set_xlim(0.0, 1.02)
    ax_l.set_ylim(0.0, 1.05)
    ax_l.grid(True, alpha=0.85, zorder=1)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.set_xlabel("Firm Recall (True Firm Rate)", fontweight="bold")
    ax_l.set_ylabel("Firm Precision", fontweight="bold")
    ax_l.set_title("Minority-Class (Firm, y = 0) Precision–Recall", fontweight="bold", pad=10)
    ax_l.legend(loc="lower left", frameon=True, framealpha=0.96, fontsize=9.8)

    # --- Right Panel: 10-Bin Reliability Diagram ---
    ax_r.set_facecolor("#ffffff")
    ece = cal["ece"]
    bins = cal["bins"]
    temp_mean = float(cal["temp_mean"])
    ratio = ece["raw"] / ece["platt"]

    ax_r.plot([0, 1], [0, 1], color=REF_GRAY, linestyle="--", linewidth=1.4, label="Perfect Calibration (y = x)", zorder=2)
    ax_r.plot(
        bins["raw"][0],
        bins["raw"][1],
        color=OKABE_ORANGE,
        linewidth=2.0,
        marker="^",
        markersize=6.0,
        label=f"Raw logreg_C0.1 (ECE = {ece['raw']:.3f})",
        zorder=3,
    )
    ax_r.plot(
        bins["temperature"][0],
        bins["temperature"][1],
        color=OKABE_GREEN,
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=5.5,
        label=f"Temperature Scaling (ECE = {ece['temperature']:.3f}, T={temp_mean:.2f})",
        zorder=4,
    )
    ax_r.plot(
        bins["platt"][0],
        bins["platt"][1],
        color=OKABE_BLUE,
        linewidth=2.5,
        marker="o",
        markersize=6.8,
        label=f"Platt Scaling (ECE = {ece['platt']:.3f}, {ratio:.1f}x lower)",
        zorder=5,
    )

    ax_r.set_xlim(0.0, 1.02)
    ax_r.set_ylim(0.0, 1.05)
    ax_r.grid(True, alpha=0.85, zorder=1)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.set_xlabel("Mean Predicted P(Capitulated)", fontweight="bold")
    ax_r.set_ylabel("Empirical Capitulated Fraction", fontweight="bold")
    ax_r.set_title("10-Bin Reliability Diagram (1,720 OOF Predictions)", fontweight="bold", pad=10)
    ax_r.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=9.3)

    out_path = FIG_DIR / "report_calibration_pr.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path, cv_pr_auc, oof_pr_auc


def main() -> None:
    t0 = time.perf_counter()
    apply_academic_theme()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    curves = load_phase1_curves()
    cal = compute_layer31_calibration_arrays()

    p1 = plot_layer_localization(curves)
    p2, cv_pr, oof_pr = plot_calibration_and_pr(cal, curves)

    ece = cal["ece"]
    print(f"Saved: {p1.relative_to(REPO_ROOT)}")
    print(f"Saved: {p2.relative_to(REPO_ROOT)}")
    print(
        f"Verified ECE -> raw={ece['raw']:.4f}, temp={ece['temperature']:.4f} (T={cal['temp_mean']:.2f}), "
        f"platt={ece['platt']:.4f} | Firm PR-AUC -> 50-split={cv_pr:.4f}, mean-OOF={oof_pr:.4f} | "
        f"runtime={time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
