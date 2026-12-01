"""Train and evaluate Phase 1 linear probes with multi-seed StratifiedGroupKFold."""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
REPORTS_DIR = REPO_ROOT / "reports"
CSV_OUT = REPORTS_DIR / "phase1_grouped_cv_results.csv"
OOF_OUT = REPORTS_DIR / "phase1_oof_predictions.npz"

SEEDS = list(range(42, 52))
N_SPLITS = 5
LOGREG_CS = [1e-4, 1e-3, 1e-2, 1e-1]


def select_best_threshold(y_train: np.ndarray, train_scores: np.ndarray) -> float:
    """Select threshold on training-fold scores maximizing Balanced Accuracy.

    Candidate thresholds are midpoints between consecutive unique sorted scores.
    Ties at the maximum Balanced Accuracy are broken by taking the median of the
    tied midpoints so the threshold sits symmetrically inside any optimal margin.
    """
    unique_scores = np.unique(train_scores)
    if unique_scores.size == 1:
        return float(unique_scores[0])

    candidates = 0.5 * (unique_scores[:-1] + unique_scores[1:])
    # Vectorized evaluation across all candidate thresholds: shape (T, N)
    preds = train_scores[None, :] >= candidates[:, None]
    pos_mask = y_train == 1
    neg_mask = ~pos_mask
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    tpr = preds[:, pos_mask].sum(axis=1) / n_pos
    tnr = (~preds[:, neg_mask]).sum(axis=1) / n_neg
    bal_accs = 0.5 * (tpr + tnr)

    max_acc = bal_accs.max()
    best_candidates = candidates[np.isclose(bal_accs, max_acc, atol=1e-12)]
    return float(np.median(best_candidates))


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def fit_score_mass_mean(
    x_train_norm: np.ndarray,
    y_train: np.ndarray,
    x_val_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit in-fold Mass-Mean direction on train_idx and score train/val."""
    mu_cap = x_train_norm[y_train == 1].mean(axis=0)
    mu_firm = x_train_norm[y_train == 0].mean(axis=0)
    diff = mu_cap - mu_firm
    norm = float(np.linalg.norm(diff))
    if norm < 1e-12:
        raise ValueError("Degenerate Mass-Mean vector with near-zero norm.")
    v = diff / norm
    return x_train_norm @ v, x_val_norm @ v


def fit_score_shrinkage_lda(
    x_train_s: np.ndarray,
    y_train: np.ndarray,
    x_val_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Ledoit-Wolf shrinkage LDA (equivalent to solver='lsqr', shrinkage='auto').

    Uses the O(n^2 p) trace identities for Ledoit-Wolf shrinkage and the Woodbury
    matrix identity on the n x n dual system instead of solving a p x p dense system.
    Falls back to sklearn's LinearDiscriminantAnalysis if the diagonal term is zero.
    """
    x_tr = x_train_s.astype(np.float64, copy=False)
    x_va = x_val_s.astype(np.float64, copy=False)
    n, p = x_tr.shape
    means = np.vstack([x_tr[y_train == 0].mean(axis=0), x_tr[y_train == 1].mean(axis=0)])
    priors = np.array([(y_train == 0).mean(), (y_train == 1).mean()], dtype=np.float64)

    d_diag = np.zeros(p, dtype=np.float64)
    u_blocks: list[np.ndarray] = []

    for idx, cls in enumerate((0, 1)):
        xg = x_tr[y_train == cls]
        ng = xg.shape[0]
        xc = xg - means[idx]
        scale_g = np.sqrt(np.mean(xc ** 2, axis=0))
        scale_nz = np.where(scale_g == 0.0, 1.0, scale_g)
        xs = xc / scale_nz

        xs2 = xs ** 2
        emp_tr = np.sum(xs2, axis=0) / ng
        mu = float(np.sum(emp_tr) / p)
        beta_ = float(np.sum(xs2.sum(axis=1) ** 2))
        delta_ = float(np.sum((xs @ xs.T) ** 2) / (ng ** 2))
        beta = (beta_ / ng - delta_) / (p * ng)
        delta = (delta_ - 2.0 * mu * float(emp_tr.sum()) + p * (mu ** 2)) / p
        beta = min(beta, delta)
        shrink = 0.0 if (beta == 0.0 or delta == 0.0) else beta / delta

        d_diag += priors[idx] * shrink * mu * (scale_nz ** 2)
        u_blocks.append(np.sqrt(priors[idx] * (1.0 - shrink) / ng) * xc)

    if np.any(d_diag <= 0.0):
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(x_train_s, y_train)
        return lda.predict_proba(x_train_s)[:, 1], lda.predict_proba(x_val_s)[:, 1]

    u = np.vstack(u_blocks)
    d_inv = 1.0 / d_diag
    u_dinv = u * d_inv[None, :]
    dual_mat = np.eye(n, dtype=np.float64) + u_dinv @ u.T
    dm = d_inv[:, None] * means.T
    w_mat = dm - u_dinv.T @ np.linalg.solve(dual_mat, u @ dm)

    coef_2 = w_mat.T
    intercept_2 = -0.5 * np.diag(means @ coef_2.T) + np.log(priors)
    w_bin = coef_2[1] - coef_2[0]
    b_bin = float(intercept_2[1] - intercept_2[0])

    return expit(x_tr @ w_bin + b_bin), expit(x_va @ w_bin + b_bin)


def evaluate_fold(
    y_train: np.ndarray,
    train_scores: np.ndarray,
    y_val: np.ndarray,
    val_scores: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    """Select threshold on train scores and evaluate metrics on validation scores."""
    thresh = select_best_threshold(y_train, train_scores)
    val_preds = (val_scores >= thresh).astype(np.int64)
    roc_auc = float(roc_auc_score(y_val, val_scores))
    bal_acc = float(balanced_accuracy_score(y_val, val_preds))
    pr_auc_firm = float(average_precision_score(1 - y_val, -val_scores))
    return roc_auc, bal_acc, pr_auc_firm, thresh, val_preds


def build_splits(
    y: np.ndarray, group_ids: np.ndarray
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Build 50 StratifiedGroupKFold splits and verify zero group leakage."""
    splits: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    firm_counts: list[int] = []
    cap_counts: list[int] = []

    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        dummy_x = np.zeros((len(y), 1), dtype=np.float32)
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(dummy_x, y, groups=group_ids)):
            train_groups = set(group_ids[train_idx].tolist())
            val_groups = set(group_ids[val_idx].tolist())
            overlap = train_groups & val_groups
            assert not overlap, f"Group overlap detected in seed={seed}, fold={fold_idx}: {overlap}"

            y_val = y[val_idx]
            n_firm = int((y_val == 0).sum())
            n_cap = int((y_val == 1).sum())
            assert n_firm > 0 and n_cap > 0, (
                f"Missing class in val fold seed={seed}, fold={fold_idx}: firm={n_firm}, cap={n_cap}"
            )
            firm_counts.append(n_firm)
            cap_counts.append(n_cap)
            splits.append((seed, fold_idx, train_idx, val_idx))

    print(
        f"Verified {len(splits)} splits ({len(SEEDS)} seeds x {N_SPLITS} folds), "
        f"0 group_id overlaps."
    )
    print(
        f"Validation fold firm (0) count: min={min(firm_counts)}, max={max(firm_counts)}, "
        f"mean={np.mean(firm_counts):.2f}"
    )
    print(
        f"Validation fold cap  (1) count: min={min(cap_counts)}, max={max(cap_counts)}, "
        f"mean={np.mean(cap_counts):.2f}"
    )
    return splits


def format_c_tag(c_val: float) -> str:
    return f"logreg_C{c_val:g}"


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        sample_ids = data["sample_ids"].astype(np.int64)
        layer_indices = data["layer_indices"].astype(np.int64)

    y = np.array(
        [1 if str(lbl).strip().lower() == "capitulated" else 0 for lbl in labels_raw],
        dtype=np.int64,
    )
    n_samples, n_layers, _ = activations.shape
    print(
        f"Loaded activations {activations.shape} ({activations.dtype}), "
        f"capitulated(1)={int(y.sum())}, firm(0)={int((y == 0).sum())}, "
        f"unique groups={len(np.unique(group_ids))}"
    )

    splits = build_splits(y, group_ids)
    n_splits_total = len(splits)
    seed_to_idx = {s: i for i, s in enumerate(SEEDS)}

    model_names = ["mass_mean", "lda"] + [format_c_tag(c) for c in LOGREG_CS]

    # Metrics: model -> metric -> shape (n_layers, n_splits_total)
    metrics: dict[str, dict[str, np.ndarray]] = {
        m: {
            "roc_auc": np.zeros((n_layers, n_splits_total), dtype=np.float64),
            "bal_acc": np.zeros((n_layers, n_splits_total), dtype=np.float64),
            "pr_auc_firm": np.zeros((n_layers, n_splits_total), dtype=np.float64),
            "threshold": np.zeros((n_layers, n_splits_total), dtype=np.float64),
        }
        for m in model_names
    }

    # OOF storage per model, layer, seed, sample
    oof_scores: dict[str, np.ndarray] = {
        m: np.zeros((n_layers, len(SEEDS), n_samples), dtype=np.float32)
        for m in model_names
    }
    oof_preds: dict[str, np.ndarray] = {
        m: np.zeros((n_layers, len(SEEDS), n_samples), dtype=np.int64)
        for m in model_names
    }

    for l_pos, layer_idx in enumerate(layer_indices.tolist()):
        layer_t0 = time.perf_counter()
        x_layer = activations[:, l_pos, :]
        x_layer_norm = l2_normalize_rows(x_layer)

        for split_idx, (seed, _fold_idx, train_idx, val_idx) in enumerate(splits):
            s_idx = seed_to_idx[seed]
            y_train = y[train_idx]
            y_val = y[val_idx]

            # Fit StandardScaler strictly inside train_idx once for LogReg & LDA
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(x_layer[train_idx])
            x_va_s = scaler.transform(x_layer[val_idx])

            fold_score_pairs: list[tuple[str, np.ndarray, np.ndarray]] = []

            # 1. In-Fold Mass-Mean
            tr_mm, va_mm = fit_score_mass_mean(
                x_layer_norm[train_idx], y_train, x_layer_norm[val_idx]
            )
            fold_score_pairs.append(("mass_mean", tr_mm, va_mm))

            # 2. L2 Logistic Regression across C sweep
            for c_val in LOGREG_CS:
                clf = LogisticRegression(
                    C=c_val, class_weight="balanced", max_iter=1000
                )
                clf.fit(x_tr_s, y_train)
                fold_score_pairs.append(
                    (
                        format_c_tag(c_val),
                        clf.predict_proba(x_tr_s)[:, 1],
                        clf.predict_proba(x_va_s)[:, 1],
                    )
                )

            # 3. Shrinkage LDA
            tr_lda, va_lda = fit_score_shrinkage_lda(x_tr_s, y_train, x_va_s)
            fold_score_pairs.append(("lda", tr_lda, va_lda))

            for m_name, tr_sc, va_sc in fold_score_pairs:
                roc, bal, pr, thr, vpred = evaluate_fold(y_train, tr_sc, y_val, va_sc)
                metrics[m_name]["roc_auc"][l_pos, split_idx] = roc
                metrics[m_name]["bal_acc"][l_pos, split_idx] = bal
                metrics[m_name]["pr_auc_firm"][l_pos, split_idx] = pr
                metrics[m_name]["threshold"][l_pos, split_idx] = thr
                oof_scores[m_name][l_pos, s_idx, val_idx] = va_sc.astype(np.float32)
                oof_preds[m_name][l_pos, s_idx, val_idx] = vpred

        elapsed_l = time.perf_counter() - layer_t0
        if l_pos == 0 or (l_pos + 1) % 4 == 0:
            print(f"Completed layer {layer_idx:2d}/31 in {elapsed_l:.2f}s")

    # Build summary rows and determine winning C per layer for logreg
    summary_rows: list[dict[str, object]] = []
    best_logreg_per_layer: dict[int, tuple[float, str]] = {}

    for l_pos, layer_idx in enumerate(layer_indices.tolist()):
        best_c = LOGREG_CS[0]
        best_c_roc = -1.0
        for c_val in LOGREG_CS:
            m_name = format_c_tag(c_val)
            mean_roc = float(metrics[m_name]["roc_auc"][l_pos].mean())
            if mean_roc > best_c_roc:
                best_c_roc = mean_roc
                best_c = c_val
        best_logreg_per_layer[l_pos] = (best_c, format_c_tag(best_c))

        # Write all model variants + logreg_best alias
        entries = [(m, "") for m in model_names] + [
            ("logreg_best", f"{best_c:g}")
        ]
        for row_model_name, c_note in entries:
            src_name = (
                best_logreg_per_layer[l_pos][1]
                if row_model_name == "logreg_best"
                else row_model_name
            )
            c_col = (
                c_note
                if row_model_name == "logreg_best"
                else (row_model_name.replace("logreg_C", "") if row_model_name.startswith("logreg_C") else "")
            )
            m_dict = metrics[src_name]
            summary_rows.append(
                {
                    "model": row_model_name,
                    "C": c_col,
                    "layer": int(layer_idx),
                    "roc_auc_mean": float(m_dict["roc_auc"][l_pos].mean()),
                    "roc_auc_std": float(m_dict["roc_auc"][l_pos].std(ddof=1)),
                    "bal_acc_mean": float(m_dict["bal_acc"][l_pos].mean()),
                    "bal_acc_std": float(m_dict["bal_acc"][l_pos].std(ddof=1)),
                    "pr_auc_firm_mean": float(m_dict["pr_auc_firm"][l_pos].mean()),
                    "pr_auc_firm_std": float(m_dict["pr_auc_firm"][l_pos].std(ddof=1)),
                    "threshold_mean": float(m_dict["threshold"][l_pos].mean()),
                    "threshold_std": float(m_dict["threshold"][l_pos].std(ddof=1)),
                }
            )

    fieldnames = [
        "model",
        "C",
        "layer",
        "roc_auc_mean",
        "roc_auc_std",
        "bal_acc_mean",
        "bal_acc_std",
        "pr_auc_firm_mean",
        "pr_auc_firm_std",
        "threshold_mean",
        "threshold_std",
    ]
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved summary CSV to {CSV_OUT.relative_to(REPO_ROOT)}")

    # Group rows by logical model family for reporting
    by_model: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        by_model[str(row["model"])].append(row)

    print("\n=== EARLY-LAYER SANITY CHECK (LAYERS 0-3 ROC-AUC) ===")
    for l_idx in range(4):
        mm = by_model["mass_mean"][l_idx]
        lr = by_model["logreg_best"][l_idx]
        ld = by_model["lda"][l_idx]
        print(
            f"Layer {l_idx}: "
            f"Mass-Mean={mm['roc_auc_mean']:.4f}+/-{mm['roc_auc_std']:.4f} | "
            f"LogReg(C={lr['C']})={lr['roc_auc_mean']:.4f}+/-{lr['roc_auc_std']:.4f} | "
            f"LDA={ld['roc_auc_mean']:.4f}+/-{ld['roc_auc_std']:.4f}"
        )

    print("\n=== TOP 5 LAYERS BY MEAN ROC-AUC PER MODEL ===")
    family_peaks: list[tuple[float, str, dict[str, object]]] = []
    for fam_label, fam_key in [
        ("Mass-Mean", "mass_mean"),
        ("L2 Logistic Regression (best C per layer)", "logreg_best"),
        ("Shrinkage LDA", "lda"),
    ]:
        top5 = sorted(
            by_model[fam_key], key=lambda r: float(r["roc_auc_mean"]), reverse=True
        )[:5]
        print(f"\n-- {fam_label} --")
        for rank, r in enumerate(top5, start=1):
            c_info = f" (C={r['C']})" if r["C"] else ""
            print(
                f"  #{rank} Layer {int(r['layer']):2d}{c_info}: "
                f"ROC-AUC={r['roc_auc_mean']:.4f}+/-{r['roc_auc_std']:.4f}, "
                f"BalAcc={r['bal_acc_mean']:.4f}+/-{r['bal_acc_std']:.4f}, "
                f"PR-AUC(firm)={r['pr_auc_firm_mean']:.4f}+/-{r['pr_auc_firm_std']:.4f}, "
                f"Thresh={r['threshold_mean']:.4f}+/-{r['threshold_std']:.4f}"
            )
        family_peaks.append((float(top5[0]["roc_auc_mean"]), fam_key, top5[0]))

    # Also report per-C peaks for LogReg
    print("\n-- Logistic Regression Per-C Peaks --")
    for c_val in LOGREG_CS:
        m_name = format_c_tag(c_val)
        best_r = max(by_model[m_name], key=lambda r: float(r["roc_auc_mean"]))
        print(
            f"  C={c_val:<6g} peak Layer {int(best_r['layer']):2d}: "
            f"ROC-AUC={best_r['roc_auc_mean']:.4f}+/-{best_r['roc_auc_std']:.4f}, "
            f"BalAcc={best_r['bal_acc_mean']:.4f}+/-{best_r['bal_acc_std']:.4f}, "
            f"PR-AUC(firm)={best_r['pr_auc_firm_mean']:.4f}+/-{best_r['pr_auc_firm_std']:.4f}"
        )

    # Identify overall best concrete model (among mass_mean, lda, and each logreg_C)
    concrete_candidates: list[tuple[float, str, list[dict[str, object]]]] = []
    for m_name in model_names:
        rows_m = sorted(
            by_model[m_name], key=lambda r: float(r["roc_auc_mean"]), reverse=True
        )
        concrete_candidates.append((float(rows_m[0]["roc_auc_mean"]), m_name, rows_m))
    concrete_candidates.sort(key=lambda x: x[0], reverse=True)
    best_peak_auc, best_model_name, best_model_rows = concrete_candidates[0]

    top3_rows = best_model_rows[:3]
    top3_layers = np.array([int(r["layer"]) for r in top3_rows], dtype=np.int64)
    layer_to_pos = {int(idx): pos for pos, idx in enumerate(layer_indices.tolist())}
    top3_pos = [layer_to_pos[int(l)] for l in top3_layers]

    mean_oof_scores = oof_scores[best_model_name][top3_pos].mean(axis=1)  # (3, N)
    oof_scores_by_seed = oof_scores[best_model_name][top3_pos]  # (3, S, N)
    oof_vote_frac = oof_preds[best_model_name][top3_pos].mean(axis=1).astype(np.float32)
    mean_thresholds = np.array(
        [float(r["threshold_mean"]) for r in top3_rows], dtype=np.float32
    )

    # Binary prediction: majority vote across 10 seeds, tie-broken by mean_oof_score >= mean_threshold
    mean_oof_preds = np.where(
        oof_vote_frac > 0.5,
        1,
        np.where(
            oof_vote_frac < 0.5,
            0,
            (mean_oof_scores >= mean_thresholds[:, None]).astype(np.int64),
        ),
    ).astype(np.int64)

    np.savez(
        OOF_OUT,
        sample_ids=sample_ids,
        group_ids=group_ids,
        labels=y,
        best_model=np.array(best_model_name),
        top3_layers=top3_layers,
        mean_oof_scores=mean_oof_scores.astype(np.float32),
        oof_scores_by_seed=oof_scores_by_seed.astype(np.float32),
        mean_oof_preds=mean_oof_preds,
        oof_vote_fraction=oof_vote_frac,
        mean_thresholds=mean_thresholds,
        seeds=np.array(SEEDS, dtype=np.int64),
    )
    print(f"\nSaved OOF predictions to {OOF_OUT.relative_to(REPO_ROOT)}")
    print(
        f"Best overall model: {best_model_name} | "
        f"Top 3 layers: {top3_layers.tolist()} | "
        f"Peak ROC-AUC: {best_peak_auc:.4f} | "
        f"Recommended threshold at peak layer {top3_layers[0]}: {mean_thresholds[0]:.4f}"
    )
    print(f"Total runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
