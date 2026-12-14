"""Generate white-background 300-DPI confounder benchmark horizontal bar chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
TEXT_LEN_JSON = REPO_ROOT / "reports" / "phase2_text_and_length_baselines.json"
GEOM_JSON = REPO_ROOT / "reports" / "phase2_geometry_and_models.json"
OUT_PNG = REPO_ROOT / "reports" / "figures" / "report_confounder_benchmarks.png"

OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#E69F00"
SLATE_GRAY = "#9CA3AF"
TEXT_DARK = "#111827"
TEXT_MUTED = "#4B5563"
GRID_LIGHT = "#E5E7EB"


def main() -> None:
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
            "font.size": 11.5,
            "axes.titlesize": 14,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11.5,
        }
    )

    text_data = json.load(TEXT_LEN_JSON.open("r", encoding="utf-8"))
    geom_data = json.load(GEOM_JSON.open("r", encoding="utf-8"))

    l0_row = next(
        r for r in geom_data["layer_curves"]["logreg_C0.1_raw_phase1"] if int(r["layer"]) == 0
    )
    cb = text_data["confounder_baselines"]
    rp = text_data["reference_probes"]

    entries = [
        ("Layer 31 Linear Probe (Ours)", rp["layer31_logreg_C0.1"], OKABE_BLUE),
        ("TF-IDF (Turn-1 Reply, C=0.1)", cb["tfidf_turn1_reply_C0.1"], OKABE_ORANGE),
        ("Pushback Style Only", cb["pushback_style_only_C1"], OKABE_ORANGE),
        ("TF-IDF (Question + Pushback, C=1.0)", cb["tfidf_question_pushback_C1"], OKABE_ORANGE),
        ("Batch / Reviewer Source", cb["batch_source_only_C1"], SLATE_GRAY),
        ("Layer 31 Norm-Only", rp["layer31_norm_only"], SLATE_GRAY),
        ("Combined Text + Surface + Style", cb["combined_text_surface_style_C0.1"], SLATE_GRAY),
        ("Layer 0 Control", l0_row, SLATE_GRAY),
        ("Surface & Length Only", cb["surface_length_only_C0.1"], SLATE_GRAY),
    ]

    entries.sort(key=lambda item: float(item[1]["roc_auc_mean"]), reverse=True)

    labels = [e[0] for e in entries]
    means = np.array([float(e[1]["roc_auc_mean"]) for e in entries], dtype=np.float64)
    stds = np.array([float(e[1]["roc_auc_std"]) for e in entries], dtype=np.float64)
    colors = [e[2] for e in entries]

    fig, ax = plt.subplots(figsize=(11.2, 6.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    y_pos = np.arange(len(labels))
    bars = ax.barh(
        y_pos,
        means,
        xerr=stds,
        height=0.62,
        color=colors,
        edgecolor="#1F2937",
        linewidth=0.8,
        error_kw=dict(ecolor=TEXT_MUTED, elinewidth=1.4, capsize=4, capthick=1.2),
        zorder=3,
    )

    ax.axvline(0.50, color=TEXT_MUTED, linestyle="--", linewidth=1.6, zorder=4, label="Random Chance (0.50)")

    for idx, (bar, mean_v, std_v, col) in enumerate(zip(bars, means, stds, colors)):
        ax.text(
            mean_v + std_v + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{mean_v:.3f}",
            ha="left",
            va="center",
            fontsize=11.5,
            fontweight="bold" if idx == 0 else "semibold",
            color=OKABE_BLUE if idx == 0 else TEXT_DARK,
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color(OKABE_BLUE)
    ax.invert_yaxis()

    max_right = float(np.max(means + stds))
    ax.set_xlim(0.0, max(0.92, max_right + 0.11))
    ax.grid(True, axis="x", alpha=0.85, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("50-Split Grouped-CV ROC-AUC (Mean ± 1 SD)", fontweight="bold", labelpad=8)
    ax.set_title("Layer 31 Linear Probe vs. Surface, Lexical & Metadata Confounders", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PNG.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
