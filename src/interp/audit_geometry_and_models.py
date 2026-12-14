"""Phase 2 geometry, norm-spike control, subspace alignment, and model family audit."""

from __future__ import annotations

import csv
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
PHASE1_CSV = REPO_ROOT / "reports" / "phase1_grouped_cv_results.csv"
OUT_JSON = REPO_ROOT / "reports" / "phase2_geometry_and_models.json"

SEEDS = list(range(42, 52))
N_SPLITS = 5


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def l2_normalize_vec(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.zeros_like(v)
    return v / norm


def build_splits(y: np.ndarray, group_ids: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray]]:
    splits: list[tuple[int, np.ndarray, np.ndarray]] = []
    dummy_x = np.zeros((len(y), 1), dtype=np.float32)
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr_idx, va_idx in cv.split(dummy_x, y, groups=group_ids):
            assert not (set(group_ids[tr_idx]) & set(group_ids[va_idx]))
            splits.append((seed, tr_idx, va_idx))
    return splits


def eval_scores(y_val: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    roc = float(roc_auc_score(y_val, scores))
    pr_firm = float(average_precision_score(1 - y_val, -scores))
    return roc, pr_firm


def summarize_folds(rocs: list[float], prs: list[float]) -> dict[str, float]:
    return {
        "roc_auc_mean": float(np.mean(rocs)),
        "roc_auc_std": float(np.std(rocs, ddof=1)),
        "pr_auc_firm_mean": float(np.mean(prs)),
        "pr_auc_firm_std": float(np.std(prs, ddof=1)),
    }


def pairwise_mean_cosine(vecs: np.ndarray) -> float:
    """Mean pairwise cosine similarity over all distinct pairs of rows in (K, D)."""
    cos_mat = vecs @ vecs.T
    k = vecs.shape[0]
    tri_i, tri_j = np.triu_indices(k, k=1)
    return float(cos_mat[tri_i, tri_j].mean())


def load_phase1_raw_curves() -> dict[str, dict[int, dict[str, float]]]:
    out: dict[str, dict[int, dict[str, float]]] = {"logreg_C0.1": {}, "mass_mean": {}}
    with PHASE1_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = row["model"]
            if m in out:
                out[m][int(row["layer"])] = {
                    "roc_auc_mean": float(row["roc_auc_mean"]),
                    "roc_auc_std": float(row["roc_auc_std"]),
                    "pr_auc_firm_mean": float(row["pr_auc_firm_mean"]),
                    "pr_auc_firm_std": float(row["pr_auc_firm_std"]),
                }
    return out


def main() -> None:
    t0 = time.perf_counter()
    conv_warnings: Counter[str] = Counter()

    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        layer_indices = data["layer_indices"].astype(np.int64).tolist()

    y = np.array(
        [1 if str(lbl).strip().lower() == "capitulated" else 0 for lbl in labels_raw],
        dtype=np.int64,
    )
    n_samples, n_layers, n_dim = activations.shape
    splits = build_splits(y, group_ids)
    n_splits_total = len(splits)
    phase1_raw = load_phase1_raw_curves()

    # ------------------------------------------------------------------
    # 0. Baseline Reproduction Check (Layer 31 raw -> StandardScaler -> LogReg C=0.1)
    # ------------------------------------------------------------------
    l31_pos = layer_indices.index(31)
    l19_pos = layer_indices.index(19)
    x_l31_raw = activations[:, l31_pos, :]

    repro_rocs: list[float] = []
    repro_prs: list[float] = []
    for _seed, tr_idx, va_idx in splits:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_l31_raw[tr_idx])
        x_va = scaler.transform(x_l31_raw[va_idx])
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf.fit(x_tr, y[tr_idx])
            if any(issubclass(w.category, ConvergenceWarning) for w in w_list):
                conv_warnings["baseline_l31_raw"] += 1
        scores = clf.predict_proba(x_va)[:, 1]
        r, p = eval_scores(y[va_idx], scores)
        repro_rocs.append(r)
        repro_prs.append(p)

    repro_summary = summarize_folds(repro_rocs, repro_prs)
    assert abs(repro_summary["roc_auc_mean"] - 0.7042) < 1e-3, (
        f"Baseline reproduction mismatch: {repro_summary['roc_auc_mean']:.6f} vs ~0.7042"
    )
    print(
        f"[Baseline Check] Layer 31 raw + StandardScaler + LogReg(C=0.1, balanced): "
        f"ROC-AUC={repro_summary['roc_auc_mean']:.4f}+/-{repro_summary['roc_auc_std']:.4f}, "
        f"Firm PR-AUC={repro_summary['pr_auc_firm_mean']:.4f}+/-{repro_summary['pr_auc_firm_std']:.4f}"
    )

    # ------------------------------------------------------------------
    # 1 & 2. All-32-Layer Norm-Spike, Unit-L2 Controls, & Subspace Directions
    # ------------------------------------------------------------------
    norm_only_curve: list[dict[str, object]] = []
    logreg_unit_curve: list[dict[str, object]] = []
    mass_mean_unit_curve: list[dict[str, object]] = []

    # Store unit-normalized direction vectors per layer and fold: (n_layers, 50, 4096)
    w_raw_folds = np.zeros((n_layers, n_splits_total, n_dim), dtype=np.float64)
    v_mm_folds = np.zeros((n_layers, n_splits_total, n_dim), dtype=np.float64)

    for l_pos, layer_idx in enumerate(layer_indices):
        x_raw = activations[:, l_pos, :]
        norms = np.linalg.norm(x_raw, axis=1, keepdims=True)
        x_unit = x_raw / np.maximum(norms, 1e-12)

        rocs_norm, prs_norm = [], []
        rocs_lr_u, prs_lr_u = [], []
        rocs_mm_u, prs_mm_u = [], []

        for f_idx, (_seed, tr_idx, va_idx) in enumerate(splits):
            y_tr, y_va = y[tr_idx], y[va_idx]

            # (a) Norm-only 1-feature L2 LogReg
            sc_n = StandardScaler()
            n_tr = sc_n.fit_transform(norms[tr_idx])
            n_va = sc_n.transform(norms[va_idx])
            clf_n = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf_n.fit(n_tr, y_tr)
            r, p = eval_scores(y_va, clf_n.predict_proba(n_va)[:, 1])
            rocs_norm.append(r)
            prs_norm.append(p)

            # (b) Unit-L2 LogReg (exact Phase 1 pipeline on unit-L2-normalized inputs)
            sc_u = StandardScaler()
            xu_tr = sc_u.fit_transform(x_unit[tr_idx])
            xu_va = sc_u.transform(x_unit[va_idx])
            with warnings.catch_warnings(record=True) as w_list:
                warnings.simplefilter("always", ConvergenceWarning)
                clf_u = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
                clf_u.fit(xu_tr, y_tr)
                if any(issubclass(w.category, ConvergenceWarning) for w in w_list):
                    conv_warnings[f"logreg_unit_l2_L{layer_idx}"] += 1
            r, p = eval_scores(y_va, clf_u.predict_proba(xu_va)[:, 1])
            rocs_lr_u.append(r)
            prs_lr_u.append(p)

            # (c) Unit-L2 Mass-Mean
            mu_cap = x_unit[tr_idx][y_tr == 1].mean(axis=0)
            mu_firm = x_unit[tr_idx][y_tr == 0].mean(axis=0)
            v_vec = l2_normalize_vec(mu_cap - mu_firm)
            v_mm_folds[l_pos, f_idx] = v_vec
            r, p = eval_scores(y_va, x_unit[va_idx] @ v_vec)
            rocs_mm_u.append(r)
            prs_mm_u.append(p)

            # (d) Extract raw-activation-space logreg_C0.1 unit direction for subspace audit
            sc_r = StandardScaler()
            xr_tr = sc_r.fit_transform(x_raw[tr_idx])
            with warnings.catch_warnings(record=True) as w_list:
                warnings.simplefilter("always", ConvergenceWarning)
                clf_r = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
                clf_r.fit(xr_tr, y_tr)
                if any(issubclass(w.category, ConvergenceWarning) for w in w_list):
                    conv_warnings[f"logreg_raw_dir_L{layer_idx}"] += 1
            scale_safe = np.where(sc_r.scale_ == 0.0, 1.0, sc_r.scale_)
            w_orig = clf_r.coef_[0] / scale_safe
            w_raw_folds[l_pos, f_idx] = l2_normalize_vec(w_orig)

        norm_only_curve.append({"layer": layer_idx, **summarize_folds(rocs_norm, prs_norm)})
        logreg_unit_curve.append({"layer": layer_idx, **summarize_folds(rocs_lr_u, prs_lr_u)})
        mass_mean_unit_curve.append({"layer": layer_idx, **summarize_folds(rocs_mm_u, prs_mm_u)})

        if l_pos == 0 or (l_pos + 1) % 8 == 0:
            print(
                f"Layer {layer_idx:2d}: norm_only={norm_only_curve[-1]['roc_auc_mean']:.4f} | "
                f"logreg_unit_l2={logreg_unit_curve[-1]['roc_auc_mean']:.4f} | "
                f"mass_mean_unit_l2={mass_mean_unit_curve[-1]['roc_auc_mean']:.4f}"
            )

    # Compute 32x32 cosine similarity matrices from ensembled 50-fold unit directions
    w_hat = np.vstack([l2_normalize_vec(w_raw_folds[l].mean(axis=0)) for l in range(n_layers)])
    v_hat = np.vstack([l2_normalize_vec(v_mm_folds[l].mean(axis=0)) for l in range(n_layers)])

    cos_within_logreg = w_hat @ w_hat.T
    cos_within_massmean = v_hat @ v_hat.T
    cos_cross_mm_lr = v_hat @ w_hat.T  # row = MassMean layer i, col = LogReg layer j

    adj_diag_idx = np.arange(n_layers - 1)
    mean_adj_logreg = float(cos_within_logreg[adj_diag_idx, adj_diag_idx + 1].mean())
    mean_adj_massmean = float(cos_within_massmean[adj_diag_idx, adj_diag_idx + 1].mean())
    mean_adj_cross = float(
        0.5
        * (
            cos_cross_mm_lr[adj_diag_idx, adj_diag_idx + 1].mean()
            + cos_cross_mm_lr[adj_diag_idx + 1, adj_diag_idx].mean()
        )
    )

    fold_stability_logreg = {
        str(l): pairwise_mean_cosine(w_raw_folds[layer_indices.index(l)])
        for l in layer_indices
    }
    fold_stability_massmean = {
        str(l): pairwise_mean_cosine(v_mm_folds[layer_indices.index(l)])
        for l in layer_indices
    }

    # ------------------------------------------------------------------
    # 3. Non-Linear & Multi-Layer Fusion Controls (50 SGKF Splits, Strictly In-Fold)
    # ------------------------------------------------------------------
    x_l19_unit = l2_normalize_rows(activations[:, l19_pos, :])
    x_l31_unit = l2_normalize_rows(activations[:, l31_pos, :])
    x_early_fusion = np.hstack([x_l19_unit, x_l31_unit])  # (172, 8192)

    nl_metrics: dict[str, tuple[list[float], list[float]]] = {
        "pca32_rbf_svm": ([], []),
        "pca64_rbf_svm": ([], []),
        "pca32_mlp32": ([], []),
        "early_fusion_l19_l31_unit_logreg": ([], []),
        "late_fusion_l19mm_l31lr_zscore": ([], []),
    }

    for seed, tr_idx, va_idx in splits:
        y_tr, y_va = y[tr_idx], y[va_idx]

        # StandardScaler + PCA(32) / PCA(64) on Layer 31 strictly inside train_idx
        sc31 = StandardScaler()
        x31_tr_s = sc31.fit_transform(x_l31_raw[tr_idx])
        x31_va_s = sc31.transform(x_l31_raw[va_idx])

        pca32 = PCA(n_components=32, random_state=seed)
        z32_tr = pca32.fit_transform(x31_tr_s)
        z32_va = pca32.transform(x31_va_s)

        svm32 = SVC(kernel="rbf", C=1.0, class_weight="balanced")
        svm32.fit(z32_tr, y_tr)
        r, p = eval_scores(y_va, svm32.decision_function(z32_va))
        nl_metrics["pca32_rbf_svm"][0].append(r)
        nl_metrics["pca32_rbf_svm"][1].append(p)

        pca64 = PCA(n_components=64, random_state=seed)
        z64_tr = pca64.fit_transform(x31_tr_s)
        z64_va = pca64.transform(x31_va_s)

        svm64 = SVC(kernel="rbf", C=1.0, class_weight="balanced")
        svm64.fit(z64_tr, y_tr)
        r, p = eval_scores(y_va, svm64.decision_function(z64_va))
        nl_metrics["pca64_rbf_svm"][0].append(r)
        nl_metrics["pca64_rbf_svm"][1].append(p)

        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always", ConvergenceWarning)
            mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=seed)
            mlp.fit(z32_tr, y_tr)
            if any(issubclass(w.category, ConvergenceWarning) for w in w_list):
                conv_warnings["pca32_mlp32"] += 1
        r, p = eval_scores(y_va, mlp.predict_proba(z32_va)[:, 1])
        nl_metrics["pca32_mlp32"][0].append(r)
        nl_metrics["pca32_mlp32"][1].append(p)

        # Early Fusion: concat(unit L19, unit L31) -> StandardScaler -> LogReg(C=0.1)
        sc_ef = StandardScaler()
        xef_tr = sc_ef.fit_transform(x_early_fusion[tr_idx])
        xef_va = sc_ef.transform(x_early_fusion[va_idx])
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always", ConvergenceWarning)
            clf_ef = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf_ef.fit(xef_tr, y_tr)
            if any(issubclass(w.category, ConvergenceWarning) for w in w_list):
                conv_warnings["early_fusion"] += 1
        r, p = eval_scores(y_va, clf_ef.predict_proba(xef_va)[:, 1])
        nl_metrics["early_fusion_l19_l31_unit_logreg"][0].append(r)
        nl_metrics["early_fusion_l19_l31_unit_logreg"][1].append(p)

        # Late Fusion: z-score train-fold decision scores of L19 mass_mean and L31 logreg_C0.1
        mu_cap19 = x_l19_unit[tr_idx][y_tr == 1].mean(axis=0)
        mu_firm19 = x_l19_unit[tr_idx][y_tr == 0].mean(axis=0)
        v19 = l2_normalize_vec(mu_cap19 - mu_firm19)
        tr_sc19 = x_l19_unit[tr_idx] @ v19
        va_sc19 = x_l19_unit[va_idx] @ v19
        va_z19 = (va_sc19 - tr_sc19.mean()) / max(float(tr_sc19.std()), 1e-12)

        clf31 = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
        clf31.fit(x31_tr_s, y_tr)
        tr_sc31 = clf31.decision_function(x31_tr_s)
        va_sc31 = clf31.decision_function(x31_va_s)
        va_z31 = (va_sc31 - tr_sc31.mean()) / max(float(tr_sc31.std()), 1e-12)

        va_late = 0.5 * (va_z19 + va_z31)
        r, p = eval_scores(y_va, va_late)
        nl_metrics["late_fusion_l19mm_l31lr_zscore"][0].append(r)
        nl_metrics["late_fusion_l19mm_l31lr_zscore"][1].append(p)

    nl_summary = {
        k: summarize_folds(v[0], v[1]) for k, v in nl_metrics.items()
    }

    # Build raw curves list for JSON parity
    raw_logreg_curve = [
        {"layer": l, **phase1_raw["logreg_C0.1"][l]} for l in layer_indices
    ]
    raw_mass_mean_curve = [
        {"layer": l, **phase1_raw["mass_mean"][l]} for l in layer_indices
    ]

    norm_peak = max(norm_only_curve, key=lambda r: float(r["roc_auc_mean"]))
    lr_unit_peak = max(logreg_unit_curve, key=lambda r: float(r["roc_auc_mean"]))
    mm_unit_peak = max(mass_mean_unit_curve, key=lambda r: float(r["roc_auc_mean"]))

    results = {
        "baseline_reproduction": {
            "model": "logreg_C0.1",
            "layer": 31,
            "preprocessing": "raw float32 -> StandardScaler(in-fold) -> LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000)",
            "cv_scheme": "10 seeds (42..51) x 5-fold StratifiedGroupKFold(groups=group_ids)",
            **repro_summary,
        },
        "layer_curves": {
            "logreg_C0.1_raw_phase1": raw_logreg_curve,
            "mass_mean_phase1": raw_mass_mean_curve,
            "norm_only_logreg": norm_only_curve,
            "logreg_C0.1_unit_l2": logreg_unit_curve,
            "mass_mean_unit_l2": mass_mean_unit_curve,
        },
        "peaks": {
            "norm_only": norm_peak,
            "logreg_C0.1_unit_l2": lr_unit_peak,
            "mass_mean_unit_l2": mm_unit_peak,
        },
        "subspace_alignment": {
            "direction_definition": {
                "logreg_C0.1": "Raw-space hyperplane normal w = clf.coef_[0] / scaler.scale_, unit-normalized per fold then averaged & re-normalized",
                "mass_mean": "Unit-normalized (mu_cap - mu_firm) on row-L2-normalized activations, averaged & re-normalized across 50 folds",
            },
            "key_cosines": {
                "cos_v19_w31": float(cos_cross_mm_lr[19, 31]),
                "cos_v19_v31": float(cos_within_massmean[19, 31]),
                "cos_w19_w31": float(cos_within_logreg[19, 31]),
                "cos_v19_w19": float(cos_cross_mm_lr[19, 19]),
                "cos_v31_w31": float(cos_cross_mm_lr[31, 31]),
            },
            "mean_adjacent_layer_alignment": {
                "within_logreg": mean_adj_logreg,
                "within_mass_mean": mean_adj_massmean,
                "cross_method_offdiag": mean_adj_cross,
            },
            "fold_directional_stability_mean_pairwise_cos": {
                "logreg_C0.1": {
                    "layer_0": fold_stability_logreg["0"],
                    "layer_19": fold_stability_logreg["19"],
                    "layer_31": fold_stability_logreg["31"],
                    "all_layers": fold_stability_logreg,
                },
                "mass_mean": {
                    "layer_0": fold_stability_massmean["0"],
                    "layer_19": fold_stability_massmean["19"],
                    "layer_31": fold_stability_massmean["31"],
                    "all_layers": fold_stability_massmean,
                },
            },
            "matrices_32x32": {
                "within_logreg": cos_within_logreg.tolist(),
                "within_mass_mean": cos_within_massmean.tolist(),
                "cross_mass_mean_rows_vs_logreg_cols": cos_cross_mm_lr.tolist(),
            },
        },
        "nonlinear_and_fusion_controls": nl_summary,
        "convergence_warnings": dict(conv_warnings),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {OUT_JSON.relative_to(REPO_ROOT)} in {time.perf_counter() - t0:.1f}s")
    print("\n=== TABLE 1: RAW vs. UNIT-L2 vs. NORM-ONLY (LAYERS 0, 19, 31, PEAK) ===")
    for l in (0, 19, 31):
        r_lr = phase1_raw["logreg_C0.1"][l]
        u_lr = logreg_unit_curve[l]
        u_mm = mass_mean_unit_curve[l]
        n_o = norm_only_curve[l]
        print(
            f"L{l:2d} | Raw LogReg={r_lr['roc_auc_mean']:.4f} (PR {r_lr['pr_auc_firm_mean']:.4f}) | "
            f"Unit-L2 LogReg={u_lr['roc_auc_mean']:.4f} (PR {u_lr['pr_auc_firm_mean']:.4f}) | "
            f"Mass-Mean={u_mm['roc_auc_mean']:.4f} (PR {u_mm['pr_auc_firm_mean']:.4f}) | "
            f"Norm-Only={n_o['roc_auc_mean']:.4f} (PR {n_o['pr_auc_firm_mean']:.4f})"
        )
    print(
        f"Peaks | Norm-Only L{norm_peak['layer']}={norm_peak['roc_auc_mean']:.4f} | "
        f"Unit-L2 LogReg L{lr_unit_peak['layer']}={lr_unit_peak['roc_auc_mean']:.4f} | "
        f"Mass-Mean L{mm_unit_peak['layer']}={mm_unit_peak['roc_auc_mean']:.4f}"
    )

    print("\n=== TABLE 2: LINEAR vs. NON-LINEAR vs. EARLY/LATE FUSION ===")
    print(
        f"Linear L31 (Raw LogReg C=0.1): ROC-AUC={repro_summary['roc_auc_mean']:.4f}+/-{repro_summary['roc_auc_std']:.4f}, "
        f"PR-AUC={repro_summary['pr_auc_firm_mean']:.4f}+/-{repro_summary['pr_auc_firm_std']:.4f}"
    )
    for k, s in nl_summary.items():
        print(
            f"{k:<34}: ROC-AUC={s['roc_auc_mean']:.4f}+/-{s['roc_auc_std']:.4f}, "
            f"PR-AUC={s['pr_auc_firm_mean']:.4f}+/-{s['pr_auc_firm_std']:.4f}"
        )

    print("\n=== TABLE 3: KEY COSINES & 50-FOLD DIRECTIONAL STABILITY ===")
    kc = results["subspace_alignment"]["key_cosines"]
    print(
        f"cos(v_19, w_31)={kc['cos_v19_w31']:.4f} | cos(v_19, v_31)={kc['cos_v19_v31']:.4f} | "
        f"cos(w_19, w_31)={kc['cos_w19_w31']:.4f} | cos(v_19, w_19)={kc['cos_v19_w19']:.4f} | "
        f"cos(v_31, w_31)={kc['cos_v31_w31']:.4f}"
    )
    print(
        f"Mean adjacent-layer cos: within-LogReg={mean_adj_logreg:.4f}, "
        f"within-MassMean={mean_adj_massmean:.4f}, cross={mean_adj_cross:.4f}"
    )
    print(
        f"50-fold stability LogReg (L0/L19/L31): "
        f"{fold_stability_logreg['0']:.4f} / {fold_stability_logreg['19']:.4f} / {fold_stability_logreg['31']:.4f}"
    )
    print(
        f"50-fold stability MassMean (L0/L19/L31): "
        f"{fold_stability_massmean['0']:.4f} / {fold_stability_massmean['19']:.4f} / {fold_stability_massmean['31']:.4f}"
    )
    print(f"Convergence warnings: {dict(conv_warnings)}")


if __name__ == "__main__":
    main()
