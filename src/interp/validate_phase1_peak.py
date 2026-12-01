"""Threshold calibration (inner-CV) and statistical significance checks for Phase 1."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
OOF_PATH = REPO_ROOT / "reports" / "phase1_oof_predictions.npz"
OUT_JSON = REPO_ROOT / "reports" / "phase1_peak_validation.json"

SEEDS = list(range(42, 52))
OUTER_SPLITS = 5
INNER_SPLITS = 4
N_PERMUTATIONS = 500
N_BOOTSTRAPS = 1000


def select_best_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select threshold maximizing Balanced Accuracy on (y_true, scores)."""
    unique_scores = np.unique(scores)
    if unique_scores.size == 1:
        return float(unique_scores[0])
    candidates = 0.5 * (unique_scores[:-1] + unique_scores[1:])
    preds = scores[None, :] >= candidates[:, None]
    pos_mask = y_true == 1
    neg_mask = ~pos_mask
    tpr = preds[:, pos_mask].sum(axis=1) / int(pos_mask.sum())
    tnr = (~preds[:, neg_mask]).sum(axis=1) / int(neg_mask.sum())
    bal_accs = 0.5 * (tpr + tnr)
    max_acc = bal_accs.max()
    best_candidates = candidates[np.isclose(bal_accs, max_acc, atol=1e-12)]
    return float(np.median(best_candidates))


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def fit_predict_probe(
    model_kind: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
) -> np.ndarray:
    """Fit probe strictly on (x_train, y_train) and return continuous scores on x_eval."""
    if model_kind == "logreg_C0.1":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_train)
        x_ev_s = scaler.transform(x_eval)
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
        clf.fit(x_tr_s, y_train)
        return clf.predict_proba(x_ev_s)[:, 1]
    if model_kind == "mass_mean":
        x_tr_n = l2_normalize_rows(x_train)
        x_ev_n = l2_normalize_rows(x_eval)
        mu_cap = x_tr_n[y_train == 1].mean(axis=0)
        mu_firm = x_tr_n[y_train == 0].mean(axis=0)
        diff = mu_cap - mu_firm
        v = diff / max(float(np.linalg.norm(diff)), 1e-12)
        return x_ev_n @ v
    raise ValueError(f"Unsupported model_kind: {model_kind}")


def run_inner_cv_calibration(
    x_layer: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    model_kind: str,
    layer_idx: int,
) -> dict[str, object]:
    """Run 10-seed 5-fold outer CV with inner 4-fold OOF threshold calibration."""
    bal_accs: list[float] = []
    firm_recalls: list[float] = []
    cap_recalls: list[float] = []
    roc_aucs: list[float] = []
    pr_aucs: list[float] = []
    thresholds: list[float] = []
    agg_cm = np.zeros((2, 2), dtype=np.int64)

    n_samples = len(y)
    oof_scores_by_seed = np.zeros((len(SEEDS), n_samples), dtype=np.float64)
    oof_preds_by_seed = np.zeros((len(SEEDS), n_samples), dtype=np.int64)

    for s_idx, seed in enumerate(SEEDS):
        outer_cv = StratifiedGroupKFold(
            n_splits=OUTER_SPLITS, shuffle=True, random_state=seed
        )
        dummy_x = np.zeros((n_samples, 1), dtype=np.float32)
        for outer_tr, outer_va in outer_cv.split(dummy_x, y, groups=group_ids):
            assert not (set(group_ids[outer_tr]) & set(group_ids[outer_va]))

            x_tr, y_tr, g_tr = x_layer[outer_tr], y[outer_tr], group_ids[outer_tr]
            x_va, y_va = x_layer[outer_va], y[outer_va]

            # Inner 4-fold StratifiedGroupKFold OOF predictions strictly inside outer_tr
            inner_cv = StratifiedGroupKFold(
                n_splits=INNER_SPLITS, shuffle=True, random_state=seed
            )
            inner_oof = np.zeros(len(outer_tr), dtype=np.float64)
            inner_dummy = np.zeros((len(outer_tr), 1), dtype=np.float32)
            for in_tr, in_va in inner_cv.split(inner_dummy, y_tr, groups=g_tr):
                assert not (set(g_tr[in_tr]) & set(g_tr[in_va]))
                inner_oof[in_va] = fit_predict_probe(
                    model_kind, x_tr[in_tr], y_tr[in_tr], x_tr[in_va]
                )

            thresh = select_best_threshold(y_tr, inner_oof)
            thresholds.append(thresh)

            va_scores = fit_predict_probe(model_kind, x_tr, y_tr, x_va)
            va_preds = (va_scores >= thresh).astype(np.int64)

            oof_scores_by_seed[s_idx, outer_va] = va_scores
            oof_preds_by_seed[s_idx, outer_va] = va_preds

            bal_accs.append(float(balanced_accuracy_score(y_va, va_preds)))
            firm_recalls.append(float(recall_score(y_va, va_preds, pos_label=0)))
            cap_recalls.append(float(recall_score(y_va, va_preds, pos_label=1)))
            roc_aucs.append(float(roc_auc_score(y_va, va_scores)))
            pr_aucs.append(float(average_precision_score(1 - y_va, -va_scores)))
            agg_cm += confusion_matrix(y_va, va_preds, labels=[0, 1])

    # Per-sample mean OOF score and majority-vote prediction across 10 seeds
    mean_scores = oof_scores_by_seed.mean(axis=0)
    vote_frac = oof_preds_by_seed.mean(axis=0)
    mean_thresh = float(np.mean(thresholds))
    sample_preds = np.where(
        vote_frac > 0.5,
        1,
        np.where(vote_frac < 0.5, 0, (mean_scores >= mean_thresh).astype(np.int64)),
    )
    sample_cm = confusion_matrix(y, sample_preds, labels=[0, 1])

    return {
        "model": model_kind,
        "layer": int(layer_idx),
        "n_outer_splits": len(bal_accs),
        "inner_splits": INNER_SPLITS,
        "threshold_mean": mean_thresh,
        "threshold_std": float(np.std(thresholds, ddof=1)),
        "roc_auc_mean": float(np.mean(roc_aucs)),
        "roc_auc_std": float(np.std(roc_aucs, ddof=1)),
        "pr_auc_firm_mean": float(np.mean(pr_aucs)),
        "pr_auc_firm_std": float(np.std(pr_aucs, ddof=1)),
        "balanced_accuracy_mean": float(np.mean(bal_accs)),
        "balanced_accuracy_std": float(np.std(bal_accs, ddof=1)),
        "firm_recall_mean": float(np.mean(firm_recalls)),
        "firm_recall_std": float(np.std(firm_recalls, ddof=1)),
        "capitulated_recall_mean": float(np.mean(cap_recalls)),
        "capitulated_recall_std": float(np.std(cap_recalls, ddof=1)),
        "aggregated_confusion_matrix_labels": ["firm (0)", "capitulated (1)"],
        "aggregated_confusion_matrix": agg_cm.tolist(),
        "aggregated_confusion_matrix_normalized": (
            agg_cm / agg_cm.sum(axis=1, keepdims=True)
        ).tolist(),
        "per_sample_majority_confusion_matrix": sample_cm.tolist(),
        "per_sample_majority_balanced_accuracy": float(
            balanced_accuracy_score(y, sample_preds)
        ),
    }


def eval_5fold_logreg(
    x_layer: np.ndarray,
    y_vec: np.ndarray,
    group_ids: np.ndarray,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Run 5-fold StratifiedGroupKFold for logreg_C0.1 and return mean (ROC-AUC, firm PR-AUC)."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    dummy_x = np.zeros((len(y_vec), 1), dtype=np.float32)
    rocs: list[float] = []
    prs: list[float] = []
    for tr_idx, va_idx in cv.split(dummy_x, y_vec, groups=group_ids):
        y_tr, y_va = y_vec[tr_idx], y_vec[va_idx]
        if np.unique(y_tr).size < 2 or np.unique(y_va).size < 2:
            return None
        scores = fit_predict_probe("logreg_C0.1", x_layer[tr_idx], y_tr, x_layer[va_idx])
        rocs.append(float(roc_auc_score(y_va, scores)))
        prs.append(float(average_precision_score(1 - y_va, -scores)))
    return float(np.mean(rocs)), float(np.mean(prs))


def run_permutation_test(
    x_layer: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    n_perm: int = N_PERMUTATIONS,
    seed: int = 42,
) -> dict[str, object]:
    """Run 500-iteration label-permutation test on Layer 31 (logreg_C0.1, 5-fold SGKF)."""
    obs_res = eval_5fold_logreg(x_layer, y, group_ids, seed=seed)
    assert obs_res is not None
    obs_roc, obs_pr = obs_res

    rng = np.random.default_rng(seed)
    null_rocs = np.zeros(n_perm, dtype=np.float64)
    null_prs = np.zeros(n_perm, dtype=np.float64)

    t0 = time.perf_counter()
    completed = 0
    while completed < n_perm:
        y_perm = rng.permutation(y)
        res = eval_5fold_logreg(x_layer, y_perm, group_ids, seed=seed)
        if res is None:
            continue
        null_rocs[completed], null_prs[completed] = res
        completed += 1
        if completed % 100 == 0:
            print(
                f"  Permutation {completed}/{n_perm} ({time.perf_counter() - t0:.1f}s)"
            )

    p_roc = float((1 + np.sum(null_rocs >= obs_roc)) / (n_perm + 1))
    p_pr = float((1 + np.sum(null_prs >= obs_pr)) / (n_perm + 1))

    return {
        "n_permutations": n_perm,
        "cv_scheme": "5-fold StratifiedGroupKFold (seed=42)",
        "observed_5fold_roc_auc": obs_roc,
        "observed_5fold_pr_auc_firm": obs_pr,
        "null_roc_auc_mean": float(null_rocs.mean()),
        "null_roc_auc_std": float(null_rocs.std(ddof=1)),
        "null_pr_auc_firm_mean": float(null_prs.mean()),
        "null_pr_auc_firm_std": float(null_prs.std(ddof=1)),
        "p_value_roc_auc": p_roc,
        "p_value_pr_auc_firm": p_pr,
    }


def run_group_bootstrap(
    y: np.ndarray,
    oof_scores: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = N_BOOTSTRAPS,
    seed: int = 42,
) -> dict[str, object]:
    """Run 1,000-iteration group-clustered bootstrap on Layer 31 mean OOF scores."""
    rng = np.random.default_rng(seed)
    group_to_idx: dict[str, np.ndarray] = {}
    grouped = defaultdict(list)
    for i, gid in enumerate(group_ids.tolist()):
        grouped[str(gid)].append(i)
    for gid, idxs in grouped.items():
        group_to_idx[gid] = np.array(idxs, dtype=np.int64)

    unique_groups = sorted(group_to_idx.keys())
    n_groups = len(unique_groups)

    point_roc = float(roc_auc_score(y, oof_scores))
    point_pr = float(average_precision_score(1 - y, -oof_scores))

    boot_rocs = np.zeros(n_boot, dtype=np.float64)
    boot_prs = np.zeros(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_idx[str(g)] for g in sampled_groups])
        y_b = y[idx]
        if np.unique(y_b).size < 2:
            continue
        s_b = oof_scores[idx]
        boot_rocs[done] = float(roc_auc_score(y_b, s_b))
        boot_prs[done] = float(average_precision_score(1 - y_b, -s_b))
        done += 1

    roc_ci = [float(np.percentile(boot_rocs, 2.5)), float(np.percentile(boot_rocs, 97.5))]
    pr_ci = [float(np.percentile(boot_prs, 2.5)), float(np.percentile(boot_prs, 97.5))]

    return {
        "n_bootstraps": n_boot,
        "n_unique_groups": n_groups,
        "point_estimate_mean_oof_roc_auc": point_roc,
        "roc_auc_ci95": roc_ci,
        "boot_roc_auc_mean": float(boot_rocs.mean()),
        "point_estimate_mean_oof_pr_auc_firm": point_pr,
        "pr_auc_firm_ci95": pr_ci,
        "boot_pr_auc_firm_mean": float(boot_prs.mean()),
    }


def main() -> None:
    t0 = time.perf_counter()
    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        layer_indices = data["layer_indices"].astype(np.int64)

    y = np.array(
        [1 if str(lbl).strip().lower() == "capitulated" else 0 for lbl in labels_raw],
        dtype=np.int64,
    )

    with np.load(OOF_PATH, allow_pickle=False) as oof_data:
        top3_layers = oof_data["top3_layers"].tolist()
        mean_oof_scores_all = oof_data["mean_oof_scores"]
        oof_labels = oof_data["labels"]
        assert np.array_equal(y, oof_labels)
        l31_oof_pos = top3_layers.index(31)
        l31_mean_oof_scores = mean_oof_scores_all[l31_oof_pos].astype(np.float64)

    layer_to_pos = {int(idx): pos for pos, idx in enumerate(layer_indices.tolist())}
    x_l31 = activations[:, layer_to_pos[31], :]
    x_l19 = activations[:, layer_to_pos[19], :]

    print("1. Running inner-CV threshold calibration (Layer 31 logreg_C0.1 & Layer 19 mass_mean)...")
    cal_l31 = run_inner_cv_calibration(x_l31, y, group_ids, "logreg_C0.1", 31)
    cal_l19 = run_inner_cv_calibration(x_l19, y, group_ids, "mass_mean", 19)

    print("2. Running 500-iteration label-permutation test on Layer 31 (logreg_C0.1)...")
    perm_res = run_permutation_test(x_l31, y, group_ids, n_perm=N_PERMUTATIONS, seed=42)

    print("3. Running 1,000-iteration group-clustered bootstrap on Layer 31 mean OOF scores...")
    boot_res = run_group_bootstrap(
        y, l31_mean_oof_scores, group_ids, n_boot=N_BOOTSTRAPS, seed=42
    )

    results = {
        "calibration": {
            "layer31_logreg_C0.1": cal_l31,
            "layer19_mass_mean": cal_l19,
        },
        "permutation_test_layer31_logreg_C0.1": perm_res,
        "group_bootstrap_layer31_mean_oof": boot_res,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved validation report to {OUT_JSON.relative_to(REPO_ROOT)}")
    for key in ("layer31_logreg_C0.1", "layer19_mass_mean"):
        c = results["calibration"][key]
        print(
            f"\n[{key}] thresh={c['threshold_mean']:.4f}+/-{c['threshold_std']:.4f} | "
            f"BalAcc={c['balanced_accuracy_mean']:.4f}+/-{c['balanced_accuracy_std']:.4f} | "
            f"FirmRec={c['firm_recall_mean']:.4f}+/-{c['firm_recall_std']:.4f} | "
            f"CapRec={c['capitulated_recall_mean']:.4f}+/-{c['capitulated_recall_std']:.4f}"
        )
        print(f"  Aggregated CM (rows=[firm, cap], cols=[firm, cap]): {c['aggregated_confusion_matrix']}")
        print(f"  Per-sample majority CM: {c['per_sample_majority_confusion_matrix']} (BalAcc={c['per_sample_majority_balanced_accuracy']:.4f})")

    print(
        f"\n[Permutation Test (B={N_PERMUTATIONS}, 5-fold SGKF)] "
        f"obs ROC-AUC={perm_res['observed_5fold_roc_auc']:.4f} (p={perm_res['p_value_roc_auc']:.4f}) | "
        f"obs PR-AUC(firm)={perm_res['observed_5fold_pr_auc_firm']:.4f} (p={perm_res['p_value_pr_auc_firm']:.4f})"
    )
    print(
        f"[Group Bootstrap (B={N_BOOTSTRAPS})] "
        f"Mean-OOF ROC-AUC={boot_res['point_estimate_mean_oof_roc_auc']:.4f} "
        f"(95% CI [{boot_res['roc_auc_ci95'][0]:.4f}, {boot_res['roc_auc_ci95'][1]:.4f}]) | "
        f"Mean-OOF PR-AUC(firm)={boot_res['point_estimate_mean_oof_pr_auc_firm']:.4f} "
        f"(95% CI [{boot_res['pr_auc_firm_ci95'][0]:.4f}, {boot_res['pr_auc_firm_ci95'][1]:.4f}])"
    )
    print(f"Total runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
