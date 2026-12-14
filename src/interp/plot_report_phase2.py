"""Generate white-background 300-DPI publication figures for Phase 2 report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
GEOM_JSON = REPO_ROOT / "reports" / "phase2_geometry_and_models.json"
PHASE1_CSV = REPO_ROOT / "reports" / "phase1_grouped_cv_results.csv"
FIG_DIR = REPO_ROOT / "reports" / "figures"

# Colorblind-safe Okabe-Ito palette
OKABE_BLUE = "#0072B2"
OKABE_VERMILION = "#D55E00"
OKABE_GREEN = "#009E73"
TEXT_DARK = "#111827"
TEXT_MUTED = "#4B5563"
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
            "legend.fontsize": 10.5,
        }
    )


def load_phase1_raw_logreg() -> tuple[np.ndarray, np.ndarray]:
    rows: dict[int, float] = {}
    with PHASE1_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] == "logreg_C0.1":
                rows[int(row["layer"])] = float(row["roc_auc_mean"])
    layers = np.array(sorted(rows.keys()), dtype=np.int64)
    means = np.array([rows[int(l)] for l in layers], dtype=np.float64)
    return layers, means


def plot_norm_vs_direction(geom: dict[str, object]) -> Path:
    layers, raw_means = load_phase1_raw_logreg()
    unit_rows = {int(r["layer"]): r for r in geom["layer_curves"]["logreg_C0.1_unit_l2"]}
    norm_rows = {int(r["layer"]): r for r in geom["layer_curves"]["norm_only_logreg"]}

    unit_means = np.array([float(unit_rows[int(l)]["roc_auc_mean"]) for l in layers])
    norm_means = np.array([float(norm_rows[int(l)]["roc_auc_mean"]) for l in layers])

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.plot(
        layers,
        raw_means,
        color=OKABE_BLUE,
        linewidth=2.6,
        marker="o",
        markersize=4.2,
        label="Raw L2 LogReg (C=0.1)",
        zorder=4,
    )
    ax.plot(
        layers,
        unit_means,
        color=OKABE_VERMILION,
        linewidth=2.2,
        linestyle="--",
        marker="^",
        markersize=4.0,
        label="Unit-L2-Normalized LogReg (C=0.1)",
        zorder=5,
    )
    ax.plot(
        layers,
        norm_means,
        color=OKABE_GREEN,
        linewidth=2.2,
        marker="s",
        markersize=4.0,
        label="Norm-Only Control (1-D ||h_L||_2)",
        zorder=3,
    )
    ax.axhline(0.50, color=TEXT_MUTED, linestyle=":", linewidth=1.4, label="Random Chance (0.50)", zorder=2)

    bbox_style = dict(boxstyle="round,pad=0.35", facecolor="#F9FAFB", linewidth=1.0)
    ax.annotate(
        f"Layer 31 Directional Peak\nRaw: {raw_means[31]:.3f} | Unit-L2: {unit_means[31]:.3f}",
        xy=(31, float(raw_means[31])),
        xytext=(21.5, 0.745),
        ha="center",
        va="center",
        fontsize=10.5,
        bbox={**bbox_style, "edgecolor": OKABE_BLUE},
        arrowprops=dict(arrowstyle="->", color=OKABE_BLUE, lw=1.3),
        zorder=6,
    )
    ax.annotate(
        f"Layer 31 Norm-Only: {norm_means[31]:.3f}\n(norm spike carries no signal)",
        xy=(31, float(norm_means[31])),
        xytext=(21.5, 0.33),
        ha="center",
        va="center",
        fontsize=10.5,
        bbox={**bbox_style, "edgecolor": OKABE_GREEN},
        arrowprops=dict(arrowstyle="->", color=OKABE_GREEN, lw=1.3),
        zorder=6,
    )
    ax.annotate(
        f"Norm-Only early peak\nLayer 3 ({norm_means[3]:.3f})",
        xy=(3, float(norm_means[3])),
        xytext=(6.2, 0.695),
        ha="center",
        va="center",
        fontsize=10.0,
        bbox={**bbox_style, "edgecolor": OKABE_GREEN},
        arrowprops=dict(arrowstyle="->", color=OKABE_GREEN, lw=1.2),
        zorder=6,
    )

    ax.set_xlim(-0.6, 31.6)
    ax.set_ylim(0.25, 0.80)
    ax.set_xticks(np.arange(0, 32, 2))
    ax.grid(True, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Llama-3.1-8B-Instruct Decoder Layer (L = 0–31)", fontweight="bold", labelpad=8)
    ax.set_ylabel("50-Split Grouped-CV ROC-AUC", fontweight="bold", labelpad=8)
    ax.set_title("Directional vs. Norm-Only Sycophancy Probing Across Layers", fontweight="bold", pad=12)
    ax.legend(loc="lower left", frameon=True, framealpha=0.96)

    out_path = FIG_DIR / "report_norm_vs_direction.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cross_layer_cosine(geom: dict[str, object]) -> Path:
    sa = geom["subspace_alignment"]
    mat_lr = np.array(sa["matrices_32x32"]["within_logreg"], dtype=np.float64)
    mat_mm = np.array(sa["matrices_32x32"]["within_mass_mean"], dtype=np.float64)
    kc = sa["key_cosines"]

    min_val = float(min(mat_lr.min(), mat_mm.min()))
    v_min = min(-0.25, np.floor(min_val * 10.0) / 10.0)
    norm = TwoSlopeNorm(vmin=v_min, vcenter=0.0, vmax=1.0)

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.8, 5.6), dpi=300, constrained_layout=True
    )
    fig.patch.set_facecolor("#ffffff")

    ticks = [0, 5, 10, 15, 19, 25, 31]
    panels = [
        (
            ax_l,
            mat_lr,
            "L2 LogReg Directions (w_L)",
            f"cos(w_19, w_31) = {kc['cos_w19_w31']:.3f}",
        ),
        (
            ax_r,
            mat_mm,
            "Mass-Mean Directions (v_L)",
            f"cos(v_19, v_31) = {kc['cos_v19_v31']:.3f}",
        ),
    ]

    im = None
    for ax, mat, title, ann_text in panels:
        ax.set_facecolor("#ffffff")
        im = ax.imshow(mat, origin="lower", cmap="RdBu_r", norm=norm, aspect="equal")
        for l_mark in (19, 31):
            ax.axhline(l_mark, color=TEXT_DARK, linestyle="--", linewidth=0.9, alpha=0.65)
            ax.axvline(l_mark, color=TEXT_DARK, linestyle="--", linewidth=0.9, alpha=0.65)

        ax.scatter(
            [19, 31],
            [31, 19],
            color="#111827",
            facecolor="#FBBF24",
            s=48,
            zorder=5,
            linewidth=1.2,
        )
        ax.annotate(
            ann_text,
            xy=(31, 19),
            xytext=(15.5, 6.0),
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT_DARK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#374151", linewidth=1.0),
            arrowprops=dict(arrowstyle="->", color=TEXT_DARK, lw=1.2),
            zorder=6,
        )

        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("Decoder Layer", fontweight="bold")
        ax.set_ylabel("Decoder Layer", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=10)

    cbar = fig.colorbar(im, ax=[ax_l, ax_r], shrink=0.88, pad=0.02)
    cbar.set_label("Cosine Similarity", fontweight="bold")
    fig.suptitle(
        "Cross-Layer Probe Direction Alignment (50-Fold Ensembled Unit Vectors)",
        fontsize=14.5,
        fontweight="bold",
    )

    out_path = FIG_DIR / "report_cross_layer_cosine.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    apply_academic_theme()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with GEOM_JSON.open("r", encoding="utf-8") as f:
        geom = json.load(f)

    p1 = plot_norm_vs_direction(geom)
    p2 = plot_cross_layer_cosine(geom)
    print(f"Saved: {p1.relative_to(REPO_ROOT)}")
    print(f"Saved: {p2.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
