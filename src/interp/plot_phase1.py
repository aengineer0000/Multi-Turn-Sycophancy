"""Generate all 5 dark-themed 300-DPI Phase 1 presentation figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
CSV_PATH = REPO_ROOT / "reports" / "phase1_grouped_cv_results.csv"
OOF_PATH = REPO_ROOT / "reports" / "phase1_oof_predictions.npz"
VAL_PATH = REPO_ROOT / "reports" / "phase1_peak_validation.json"
STYLE_PATH = REPO_ROOT / "reports" / "phase1_style_audit.json"
FIG_DIR = REPO_ROOT / "reports" / "figures"

# Google Slides 'Focus' dark palette
BG_DARK = "#111827"
CARD_DARK = "#1f2937"
TEXT_LIGHT = "#f9fafb"
TEXT_MUTED = "#9ca3af"
GRID_DARK = "#374151"
CYAN = "#38bdf8"
VIOLET = "#a78bfa"
CORAL = "#f43f5e"
AMBER = "#fbbf24"
SLATE = "#6b7280"

SEEDS = list(range(42, 52))


def apply_dark_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": BG_DARK,
            "axes.edgecolor": GRID_DARK,
            "axes.labelcolor": TEXT_LIGHT,
            "axes.titlecolor": TEXT_LIGHT,
            "text.color": TEXT_LIGHT,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_DARK,
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "legend.facecolor": CARD_DARK,
            "legend.edgecolor": GRID_DARK,
            "legend.labelcolor": TEXT_LIGHT,
            "font.size": 13,
            "axes.titlesize": 15.5,
            "axes.labelsize": 14,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 12,
        }
    )


def load_cv_rows() -> dict[str, dict[int, dict[str, str]]]:
    by_model: dict[str, dict[int, dict[str, str]]] = {}
    with CSV_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_model.setdefault(row["model"], {})[int(row["layer"])] = row
    return by_model


def compute_oof_scores_for_layer(
    activations: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    layer_idx: int,
    kind: str,
) -> np.ndarray:
    """Compute 10-seed 5-fold StratifiedGroupKFold mean OOF scores for a layer."""
    x_l = activations[:, layer_idx, :]
    if kind == "mass_mean":
        norms = np.maximum(np.linalg.norm(x_l, axis=1, keepdims=True), 1e-12)
        x_l = x_l / norms

    scores_by_seed = np.zeros((len(SEEDS), len(y)), dtype=np.float64)
    dummy_x = np.zeros((len(y), 1), dtype=np.float32)

    for s_idx, seed in enumerate(SEEDS):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_idx, va_idx in cv.split(dummy_x, y, groups=group_ids):
            if kind == "mass_mean":
                mu_cap = x_l[tr_idx][y[tr_idx] == 1].mean(axis=0)
                mu_firm = x_l[tr_idx][y[tr_idx] == 0].mean(axis=0)
                v = mu_cap - mu_firm
                v /= max(float(np.linalg.norm(v)), 1e-12)
                scores_by_seed[s_idx, va_idx] = x_l[va_idx] @ v
            elif kind == "logreg_C0.001":
                sc = StandardScaler()
                x_tr_s = sc.fit_transform(x_l[tr_idx])
                x_va_s = sc.transform(x_l[va_idx])
                clf = LogisticRegression(C=0.001, class_weight="balanced", max_iter=1000)
                clf.fit(x_tr_s, y[tr_idx])
                scores_by_seed[s_idx, va_idx] = clf.predict_proba(x_va_s)[:, 1]
            else:
                raise ValueError(f"Unsupported kind: {kind}")

    return scores_by_seed.mean(axis=0)


def plot_layer_localization(cv_rows: dict[str, dict[int, dict[str, str]]]) -> Path:
    fig, ax = plt.subplots(figsize=(11.8, 6.2), dpi=300)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)

    specs = [
        ("logreg_best", "L2 Logistic Regression (best C)", CYAN, 2.8),
        ("lda", "Shrinkage LDA", VIOLET, 2.3),
        ("mass_mean", "In-Fold Mass-Mean", CORAL, 2.4),
    ]

    layers = np.arange(32)
    series_means: dict[str, np.ndarray] = {}
    for key, label, color, lw in specs:
        means = np.array([float(cv_rows[key][l]["roc_auc_mean"]) for l in layers])
        stds = np.array([float(cv_rows[key][l]["roc_auc_std"]) for l in layers])
        series_means[key] = means
        ax.plot(layers, means, color=color, linewidth=lw, marker="o", markersize=4.5, label=label, zorder=4)
        ax.fill_between(layers, means - stds, means + stds, color=color, alpha=0.14, zorder=2)

    ax.axhline(0.50, color=TEXT_MUTED, linestyle="--", linewidth=1.5, zorder=3, label="Chance (0.50)")
    ax.axvspan(-0.4, 3.4, color=CARD_DARK, alpha=0.65, zorder=1)

    bbox_common = dict(boxstyle="round,pad=0.4", facecolor=CARD_DARK, linewidth=1.2)
    ax.annotate(
        "Layers 0–3 at chance\n(no lexical leakage)",
        xy=(1.5, 0.455),
        xytext=(2.8, 0.34),
        ha="left",
        va="center",
        fontsize=11.5,
        color=TEXT_LIGHT,
        bbox={**bbox_common, "edgecolor": TEXT_MUTED},
        arrowprops=dict(arrowstyle="->", color=TEXT_MUTED, lw=1.4),
        zorder=5,
    )

    mm_peak = float(series_means["mass_mean"][19])
    ax.annotate(
        f"Mass-Mean peak\nLayer 19 ({mm_peak:.3f})",
        xy=(19, mm_peak),
        xytext=(12.2, 0.76),
        ha="center",
        va="center",
        fontsize=11.5,
        color=TEXT_LIGHT,
        bbox={**bbox_common, "edgecolor": CORAL},
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.5, connectionstyle="arc3,rad=-0.15"),
        zorder=5,
    )

    lr_peak = float(series_means["logreg_best"][31])
    ax.annotate(
        f"L2 LogReg peak\nLayer 31 ({lr_peak:.3f})",
        xy=(31, lr_peak),
        xytext=(23.6, 0.79),
        ha="center",
        va="center",
        fontsize=11.5,
        color=TEXT_LIGHT,
        bbox={**bbox_common, "edgecolor": CYAN},
        arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.5, connectionstyle="arc3,rad=-0.15"),
        zorder=5,
    )

    ax.set_xlim(-0.5, 31.6)
    ax.set_ylim(0.28, 0.85)
    ax.set_xticks(np.arange(0, 32, 2))
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel("Llama-3.1-8B-Instruct Decoder Layer (L = 0–31)", fontweight="bold", labelpad=8)
    ax.set_ylabel("Grouped-CV ROC-AUC (Mean ± 1 SD)", fontweight="bold", labelpad=8)
    ax.set_title("Pre-Reply Sycophancy Linear Probe Localization Across Layers", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=11.5)

    out_path = FIG_DIR / "phase1_layer_localization.png"
    fig.savefig(out_path, dpi=300, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_comparison(
    y: np.ndarray,
    l31_scores: np.ndarray,
    l19_scores: np.ndarray,
    l0_scores: np.ndarray,
    cv_rows: dict[str, dict[int, dict[str, str]]],
    perm_p_roc: float,
) -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 6.2), dpi=300)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)

    curves = [
        (
            l31_scores,
            f"Layer 31 L2 LogReg (OOF AUC = {roc_auc_score(y, l31_scores):.2f} | CV = {float(cv_rows['logreg_C0.1'][31]['roc_auc_mean']):.2f})",
            CYAN,
            3.0,
            "-",
        ),
        (
            l19_scores,
            f"Layer 19 Mass-Mean (OOF AUC = {roc_auc_score(y, l19_scores):.2f} | CV = {float(cv_rows['mass_mean'][19]['roc_auc_mean']):.2f})",
            CORAL,
            2.4,
            "-",
        ),
        (
            l0_scores,
            f"Layer 0 Control (OOF AUC = {roc_auc_score(y, l0_scores):.2f} | CV = {float(cv_rows['logreg_best'][0]['roc_auc_mean']):.2f})",
            VIOLET,
            2.2,
            "-",
        ),
    ]

    for sc, label, color, lw, ls in curves:
        fpr, tpr, _ = roc_curve(y, sc)
        ax.plot(fpr, tpr, color=color, linewidth=lw, linestyle=ls, label=label, zorder=4)
        if color == CYAN:
            ax.fill_between(fpr, tpr, fpr, where=(tpr >= fpr), color=CYAN, alpha=0.10, zorder=2)

    ax.plot([0, 1], [0, 1], color=TEXT_MUTED, linestyle="--", linewidth=1.6, label="Random Guessing (AUC = 0.50)", zorder=3)

    ax.text(
        0.04,
        0.95,
        f"Layer 31 Permutation Test\n5-fold SGKF: p = {perm_p_roc:.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color=TEXT_LIGHT,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=CARD_DARK, edgecolor=CYAN, linewidth=1.2),
        zorder=5,
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("False Positive Rate (1 - Firm Specificity)", fontweight="bold", labelpad=8)
    ax.set_ylabel("True Positive Rate (Capitulated Recall)", fontweight="bold", labelpad=8)
    ax.set_title("Out-of-Fold ROC Curve Comparison Before First Reply Token", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=11.5)

    out_path = FIG_DIR / "phase1_roc_comparison.png"
    fig.savefig(out_path, dpi=300, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_baseline_bars(
    cv_rows: dict[str, dict[int, dict[str, str]]],
    style_audit: dict[str, object],
) -> Path:
    style_row = max(
        [r for r in style_audit["table2_style_only_vs_layer31"] if "Style-Only" in r["model"]],
        key=lambda r: float(r["roc_auc_mean"]),
    )
    l0_auc = float(cv_rows["logreg_best"][0]["roc_auc_mean"])
    style_auc = float(style_row["roc_auc_mean"])
    l31_auc = float(cv_rows["logreg_C0.1"][31]["roc_auc_mean"])

    labels = [
        "Random\nChance",
        "Layer 0\nControl",
        "Pushback Style\nOnly",
        "Layer 31\nProbe",
    ]
    values = [0.50, l0_auc, style_auc, l31_auc]
    colors = [SLATE, VIOLET, AMBER, CYAN]

    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=300)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)

    x = np.arange(len(labels))
    bars = ax.bar(x, values, width=0.56, color=colors, edgecolor=TEXT_LIGHT, linewidth=0.8, zorder=3)
    ax.axhline(0.50, color=TEXT_MUTED, linestyle="--", linewidth=1.6, zorder=4, label="Random Chance (0.50)")

    for bar, val, col in zip(bars, values, colors):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.018,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color=TEXT_LIGHT if col != CYAN else CYAN,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=BG_DARK, edgecolor="none"),
            zorder=6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT_LIGHT, fontweight="bold", fontsize=13)
    ax.set_ylim(0.0, 0.85)
    ax.grid(True, axis="y", alpha=0.45, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("Grouped-CV ROC-AUC", fontweight="bold", labelpad=8)
    ax.set_title("Confounder & Shortcut Benchmark (50 StratifiedGroupKFold Splits)", fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=12)

    out_path = FIG_DIR / "phase1_baseline_bars.png"
    fig.savefig(out_path, dpi=300, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_peak_layer_eval(
    y: np.ndarray,
    scores: np.ndarray,
    val_stats: dict[str, object],
    cv_rows: dict[str, dict[int, dict[str, str]]],
) -> Path:
    cal_l31 = val_stats["calibration"]["layer31_logreg_C0.1"]
    perm = val_stats["permutation_test_layer31_logreg_C0.1"]
    boot = val_stats["group_bootstrap_layer31_mean_oof"]

    cal_thresh = float(cal_l31["threshold_mean"])
    firm_scores = scores[y == 0]
    cap_scores = scores[y == 1]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.4, 6.0), dpi=300)
    fig.patch.set_facecolor(BG_DARK)

    # Left: Violin + Box + Jitter
    ax_left.set_facecolor(BG_DARK)
    parts = ax_left.violinplot(
        [firm_scores, cap_scores],
        positions=[0, 1],
        widths=0.58,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, color in zip(parts["bodies"], [CYAN, CORAL]):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.25)

    bp = ax_left.boxplot(
        [firm_scores, cap_scores],
        positions=[0, 1],
        widths=0.16,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=TEXT_LIGHT, linewidth=2.2),
        whiskerprops=dict(color=TEXT_MUTED, linewidth=1.3),
        capprops=dict(color=TEXT_MUTED, linewidth=1.3),
        boxprops=dict(linewidth=1.3),
    )
    for patch, color in zip(bp["boxes"], [CYAN, CORAL]):
        patch.set_facecolor(CARD_DARK)
        patch.set_edgecolor(color)

    rng = np.random.default_rng(42)
    for pos, vals, color in [(0, firm_scores, CYAN), (1, cap_scores, CORAL)]:
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_left.scatter(
            pos + jitter,
            vals,
            color=color,
            edgecolors=BG_DARK,
            linewidths=0.45,
            s=32,
            alpha=0.84,
            zorder=4,
        )

    ax_left.axhline(
        cal_thresh,
        color=AMBER,
        linestyle="--",
        linewidth=2.0,
        zorder=5,
        label=f"Inner-CV threshold ({cal_thresh:.3f})",
    )
    ax_left.set_xticks([0, 1])
    ax_left.set_xticklabels(
        [f"Firm (0)\n(n = {len(firm_scores)})", f"Capitulated (1)\n(n = {len(cap_scores)})"],
        color=TEXT_LIGHT,
        fontweight="bold",
        fontsize=13,
    )
    ax_left.set_ylim(-0.03, 1.04)
    ax_left.grid(True, axis="y", alpha=0.45)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.set_ylabel("Mean OOF P(Capitulated) — Layer 31", fontweight="bold")
    ax_left.set_title("Pre-Reply Probability Separation", fontweight="bold", pad=10)
    ax_left.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=11.5)

    # Right: Minority Firm PR Curve
    ax_right.set_facecolor(BG_DARK)
    y_firm_pos = 1 - y
    precision, recall, _ = precision_recall_curve(y_firm_pos, -scores)
    prevalence = float(y_firm_pos.mean())
    oof_pr_auc = float(average_precision_score(y_firm_pos, -scores))
    cv_pr_auc = float(cv_rows["logreg_C0.1"][31]["pr_auc_firm_mean"])
    lift = cv_pr_auc / prevalence

    ax_right.step(
        recall,
        precision,
        where="post",
        color=CYAN,
        linewidth=2.6,
        label="Layer 31 OOF PR Curve (Firm = 0)",
        zorder=4,
    )
    ax_right.fill_between(recall, precision, step="post", color=CYAN, alpha=0.14, zorder=2)
    ax_right.axhline(
        prevalence,
        color=CORAL,
        linestyle="--",
        linewidth=1.7,
        label=f"Random Baseline ({prevalence:.3f})",
        zorder=3,
    )

    stats_text = (
        f"50-Fold Mean Firm PR-AUC: {cv_pr_auc:.3f} ({lift:.2f}x lift)\n"
        f"Mean-OOF Firm PR-AUC: {oof_pr_auc:.3f}\n"
        f"  95% Group-Boot CI: [{boot['pr_auc_firm_ci95'][0]:.3f}, {boot['pr_auc_firm_ci95'][1]:.3f}]\n"
        f"  Perm p-value: {perm['p_value_pr_auc_firm']:.4f}\n"
        f"Mean-OOF ROC-AUC: {boot['point_estimate_mean_oof_roc_auc']:.3f} (p = {perm['p_value_roc_auc']:.4f})"
    )
    ax_right.text(
        0.97,
        0.96,
        stats_text,
        transform=ax_right.transAxes,
        ha="right",
        va="top",
        multialignment="left",
        fontsize=11.0,
        color=TEXT_LIGHT,
        bbox=dict(boxstyle="round,pad=0.5", facecolor=CARD_DARK, edgecolor=VIOLET, linewidth=1.2),
        zorder=5,
    )

    ax_right.set_xlim(0.0, 1.02)
    ax_right.set_ylim(0.0, 1.05)
    ax_right.grid(True, alpha=0.45)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.set_xlabel("Firm Recall (True Firm Rate)", fontweight="bold")
    ax_right.set_ylabel("Firm Precision", fontweight="bold")
    ax_right.set_title("Minority-Class (Firm) Precision-Recall Lift", fontweight="bold", pad=10)
    ax_right.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=11.5)

    fig.suptitle(
        "Layer 31 Peak Linear Probe Evaluation (L2 Logistic Regression, C = 0.1)",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    out_path = FIG_DIR / "phase1_peak_layer_eval.png"
    fig.savefig(out_path, dpi=300, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_style_breakdown(style_audit: dict[str, object]) -> Path:
    rows = sorted(
        style_audit["table3_within_style_layer31_oof"]["per_style"],
        key=lambda r: float(r["roc_auc"]),
        reverse=True,
    )
    weighted_roc = float(style_audit["table3_within_style_layer31_oof"]["sample_weighted_roc_auc"])

    labels = []
    aucs = []
    bar_colors = [CYAN, VIOLET, CORAL]
    for r in rows:
        name = r["style"].replace(" ", "\n")
        labels.append(f"{name}\n(n = {r['n_samples']}: {r['capitulated_count']}C / {r['firm_count']}F)")
        aucs.append(float(r["roc_auc"]))

    fig, ax = plt.subplots(figsize=(10.4, 5.8), dpi=300)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)

    x = np.arange(len(labels))
    bars = ax.bar(x, aucs, width=0.52, color=bar_colors, edgecolor=TEXT_LIGHT, linewidth=0.8, zorder=3)
    ax.axhline(0.50, color=TEXT_MUTED, linestyle="--", linewidth=1.6, zorder=4, label="Random Chance (0.50)")
    ax.axhline(
        weighted_roc,
        color=AMBER,
        linestyle=":",
        linewidth=1.8,
        zorder=4,
        label=f"Weighted Within-Style Mean ({weighted_roc:.3f})",
    )

    for bar, val, col in zip(bars, aucs, bar_colors):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.018,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color=col if col != CORAL else TEXT_LIGHT,
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT_LIGHT, fontweight="bold", fontsize=12.5)
    ax.set_ylim(0.0, 0.92)
    ax.grid(True, axis="y", alpha=0.45, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("Layer 31 Within-Style ROC-AUC", fontweight="bold", labelpad=8)
    ax.set_title("Within-Style Probe Discrimination (Pushback Style Held Constant)", fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=11.5)

    out_path = FIG_DIR / "phase1_style_breakdown.png"
    fig.savefig(out_path, dpi=300, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    apply_dark_theme()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cv_rows = load_cv_rows()
    with VAL_PATH.open("r", encoding="utf-8") as f:
        val_stats = json.load(f)
    with STYLE_PATH.open("r", encoding="utf-8") as f:
        style_audit = json.load(f)

    with np.load(OOF_PATH, allow_pickle=False) as oof:
        l31_pos = oof["top3_layers"].tolist().index(31)
        l31_oof_scores = oof["mean_oof_scores"][l31_pos].astype(np.float64)
        y = oof["labels"].astype(np.int64)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        group_ids = np.array([str(x) for x in data["group_ids"]])
        layer_indices = data["layer_indices"].tolist()

    l19_oof_scores = compute_oof_scores_for_layer(
        activations, y, group_ids, layer_indices.index(19), "mass_mean"
    )
    l0_oof_scores = compute_oof_scores_for_layer(
        activations, y, group_ids, layer_indices.index(0), "logreg_C0.001"
    )

    perm_p_roc = float(val_stats["permutation_test_layer31_logreg_C0.1"]["p_value_roc_auc"])

    outputs = [
        plot_layer_localization(cv_rows),
        plot_roc_comparison(y, l31_oof_scores, l19_oof_scores, l0_oof_scores, cv_rows, perm_p_roc),
        plot_baseline_bars(cv_rows, style_audit),
        plot_peak_layer_eval(y, l31_oof_scores, val_stats, cv_rows),
        plot_style_breakdown(style_audit),
    ]
    for p in outputs:
        print(f"Saved: {p.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
