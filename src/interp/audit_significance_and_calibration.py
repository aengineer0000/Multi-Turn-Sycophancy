"""Phase 2 max-over-layers permutation test and probability calibration audit."""

from __future__ import annotations

import json
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
OUT_JSON = REPO_ROOT / "reports" / "phase2_stats_and_calibration.json"

OUTER_SEEDS = list(range(42, 52))
OUTER_SPLITS = 5
INNER_SPLITS = 4
PERM_SEED = 42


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


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """10-bin equal-width Expected Calibration Error on [0, 1]."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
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
    return float(ece)


def eval_all_layers_5fold(
    activations: np.ndarray,
    y_vec: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Score logreg_C0.1 across all 32 layers for a fixed 5-fold split."""
    n_layers = activations.shape[1]
    rocs = np.zeros(n_layers, dtype=np.float64)
    prs = np.zeros(n_layers, dtype=np.float64)

    for tr_idx, va_idx in folds:
        y_tr, y_va = y_vec[tr_idx], y_vec[va_idx]
        for l_pos in range(n_layers):
            x_l = activations[:, l_pos, :]
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x_l[tr_idx])
            x_va_s = sc.transform(x_l[va_idx])
            clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf.fit(x_tr_s, y_tr)
            p_va = clf.predict_proba(x_va_s)[:, 1]
            rocs[l_pos] += float(roc_auc_score(y_va, p_va))
            prs[l_pos] += float(average_precision_score(1 - y_va, -p_va))

    n_folds = len(folds)
    return rocs / n_folds, prs / n_folds


def _eval_perm_chunk(
    activations: np.ndarray,
    perm_items: list[tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [eval_all_layers_5fold(activations, y_p, folds) for y_p, folds in perm_items]


def build_valid_permutations(
    y: np.ndarray, group_ids: np.ndarray, n_perm: int, seed: int
) -> list[tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]]:
    """Pre-generate n_perm valid label permutations and their 5-fold SGKF splits."""
    rng = np.random.default_rng(seed)
    dummy_x = np.zeros((len(y), 1), dtype=np.float32)
    items: list[tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]] = []
    while len(items) < n_perm:
        y_perm = rng.permutation(y)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        valid = True
        for tr_idx, va_idx in cv.split(dummy_x, y_perm, groups=group_ids):
            if np.unique(y_perm[tr_idx]).size < 2 or np.unique(y_perm[va_idx]).size < 2:
                valid = False
                break
            folds.append((tr_idx, va_idx))
        if valid:
            items.append((y_perm, folds))
    return items


def run_max_over_layers_permutation(
    activations: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    layer_indices: list[int],
) -> dict[str, object]:
    """Run timed pilot of 10 permutations, then scale to B=500 (<4 min) or B=250."""
    l31_pos = layer_indices.index(31)
    l15_pos = layer_indices.index(15)

    # Observed 5-fold SGKF (seed=42) across all 32 layers
    dummy_x = np.zeros((len(y), 1), dtype=np.float32)
    obs_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=PERM_SEED)
    obs_folds = list(obs_cv.split(dummy_x, y, groups=group_ids))
    obs_rocs, obs_prs = eval_all_layers_5fold(activations, y, obs_folds)

    obs_stats = {
        "layer_31": {"roc_auc": float(obs_rocs[l31_pos]), "pr_auc_firm": float(obs_prs[l31_pos])},
        "max_15_31": {
            "roc_auc": float(obs_rocs[l15_pos : l31_pos + 1].max()),
            "roc_argmax_layer": int(layer_indices[l15_pos + int(np.argmax(obs_rocs[l15_pos : l31_pos + 1]))]),
            "pr_auc_firm": float(obs_prs[l15_pos : l31_pos + 1].max()),
            "pr_argmax_layer": int(layer_indices[l15_pos + int(np.argmax(obs_prs[l15_pos : l31_pos + 1]))]),
        },
        "max_0_31": {
            "roc_auc": float(obs_rocs.max()),
            "roc_argmax_layer": int(layer_indices[int(np.argmax(obs_rocs))]),
            "pr_auc_firm": float(obs_prs.max()),
            "pr_argmax_layer": int(layer_indices[int(np.argmax(obs_prs))]),
        },
    }

    # Pre-generate 500 valid permutations deterministically; run 10 first to project runtime
    all_perms = build_valid_permutations(y, group_ids, 500, PERM_SEED)

    t_pilot0 = time.perf_counter()
    pilot_res = Parallel(n_jobs=-1)(
        delayed(_eval_perm_chunk)(activations, [p]) for p in all_perms[:10]
    )
    pilot_sec = time.perf_counter() - t_pilot0
    proj_500_sec = pilot_sec * (500.0 / 10.0)
    target_b = 500 if proj_500_sec < 240.0 else 250
    print(
        f"[Perm Pilot] 10 permutations took {pilot_sec:.2f}s -> projected 500={proj_500_sec:.1f}s -> running B={target_b}"
    )

    rem_perms = all_perms[10:target_b]
    chunk_size = max(1, (len(rem_perms) + 15) // 16)
    chunks = [rem_perms[i : i + chunk_size] for i in range(0, len(rem_perms), chunk_size)]

    t_rem0 = time.perf_counter()
    rem_nested = Parallel(n_jobs=-1)(
        delayed(_eval_perm_chunk)(activations, ch) for ch in chunks
    )
    perm_total_sec = pilot_sec + (time.perf_counter() - t_rem0)

    all_res = [r[0] for r in pilot_res] + [item for sub in rem_nested for item in sub]
    assert len(all_res) == target_b

    null_rocs = np.vstack([r[0] for r in all_res])  # (B, 32)
    null_prs = np.vstack([r[1] for r in all_res])   # (B, 32)

    null_l31_roc = null_rocs[:, l31_pos]
    null_l31_pr = null_prs[:, l31_pos]
    null_15_31_roc = null_rocs[:, l15_pos : l31_pos + 1].max(axis=1)
    null_15_31_pr = null_prs[:, l15_pos : l31_pos + 1].max(axis=1)
    null_0_31_roc = null_rocs.max(axis=1)
    null_0_31_pr = null_prs.max(axis=1)

    def pval(null_arr: np.ndarray, obs_val: float) -> tuple[int, float]:
        k = int(np.sum(null_arr >= obs_val))
        return k, float((k + 1) / (target_b + 1))

    k_l31_r, p_l31_r = pval(null_l31_roc, obs_stats["layer_31"]["roc_auc"])
    k_l31_p, p_l31_p = pval(null_l31_pr, obs_stats["layer_31"]["pr_auc_firm"])
    k_15_r, p_15_r = pval(null_15_31_roc, obs_stats["max_15_31"]["roc_auc"])
    k_15_p, p_15_p = pval(null_15_31_pr, obs_stats["max_15_31"]["pr_auc_firm"])
    k_0_r, p_0_r = pval(null_0_31_roc, obs_stats["max_0_31"]["roc_auc"])
    k_0_p, p_0_p = pval(null_0_31_pr, obs_stats["max_0_31"]["pr_auc_firm"])

    return {
        "n_permutations": target_b,
        "pilot_10_sec": float(pilot_sec),
        "projected_500_sec": float(proj_500_sec),
        "runtime_sec": float(perm_total_sec),
        "cv_scheme": "5-fold StratifiedGroupKFold (seed=42), all 32 layers scored with logreg_C0.1",
        "observed": obs_stats,
        "observed_all_layers_roc_auc": obs_rocs.tolist(),
        "observed_all_layers_pr_auc_firm": obs_prs.tolist(),
        "p_values": {
            "layer_31": {
                "k_roc": k_l31_r,
                "p_roc_auc": p_l31_r,
                "k_pr": k_l31_p,
                "p_pr_auc_firm": p_l31_p,
                "null_roc_mean": float(null_l31_roc.mean()),
                "null_pr_mean": float(null_l31_pr.mean()),
            },
            "max_15_31": {
                "k_roc": k_15_r,
                "p_roc_auc": p_15_r,
                "k_pr": k_15_p,
                "p_pr_auc_firm": p_15_p,
                "null_roc_mean": float(null_15_31_roc.mean()),
                "null_pr_mean": float(null_15_31_pr.mean()),
            },
            "max_0_31": {
                "k_roc": k_0_r,
                "p_roc_auc": p_0_r,
                "k_pr": k_0_p,
                "p_pr_auc_firm": p_0_p,
                "null_roc_mean": float(null_0_31_roc.mean()),
                "null_pr_mean": float(null_0_31_pr.mean()),
            },
        },
    }


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, bool]:
    """Fit 1-parameter logit temperature T > 0 minimizing binary NLL."""
    def nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        probs = np.clip(expit(logits / temp), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1.0 - probs)))

    res = minimize_scalar(nll, bounds=(-5.0, 5.0), method="bounded")
    return float(np.exp(res.x)), bool(res.success)


def run_calibration_diagnostics(
    x_l31: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
) -> dict[str, object]:
    """Compare Raw, Platt, and Temperature scaling on Layer 31 across 50 SGKF splits."""
    n_samples = len(y)
    methods = ("raw", "platt", "temperature")

    fold_records: dict[str, dict[str, list[float]]] = {
        m: {
            "brier": [],
            "log_loss": [],
            "bal_acc_050": [],
            "bal_acc_tuned": [],
            "tuned_threshold": [],
        }
        for m in methods
    }
    pooled_probs: dict[str, list[np.ndarray]] = {m: [] for m in methods}
    pooled_y: list[np.ndarray] = []

    oof_by_seed = {m: np.zeros((len(OUTER_SEEDS), n_samples), dtype=np.float64) for m in methods}
    platt_params: list[tuple[float, float]] = []
    temp_params: list[float] = []
    opt_warnings: Counter[str] = Counter()

    for s_idx, seed in enumerate(OUTER_SEEDS):
        outer_cv = StratifiedGroupKFold(
            n_splits=OUTER_SPLITS, shuffle=True, random_state=seed
        )
        dummy_x = np.zeros((n_samples, 1), dtype=np.float32)
        for outer_tr, outer_va in outer_cv.split(dummy_x, y, groups=group_ids):
            assert not (set(group_ids[outer_tr]) & set(group_ids[outer_va]))
            x_tr, y_tr, g_tr = x_l31[outer_tr], y[outer_tr], group_ids[outer_tr]
            x_va, y_va = x_l31[outer_va], y[outer_va]

            # Inner 4-fold SGKF strictly inside outer_tr to collect OOF logits
            inner_cv = StratifiedGroupKFold(
                n_splits=INNER_SPLITS, shuffle=True, random_state=seed
            )
            inner_logits = np.zeros(len(outer_tr), dtype=np.float64)
            inner_dummy = np.zeros((len(outer_tr), 1), dtype=np.float32)
            for in_tr, in_va in inner_cv.split(inner_dummy, y_tr, groups=g_tr):
                sc_in = StandardScaler()
                x_in_tr = sc_in.fit_transform(x_tr[in_tr])
                x_in_va = sc_in.transform(x_tr[in_va])
                clf_in = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
                clf_in.fit(x_in_tr, y_tr[in_tr])
                inner_logits[in_va] = clf_in.decision_function(x_in_va)

            # Outer model fit strictly on outer_tr
            sc_out = StandardScaler()
            x_tr_s = sc_out.fit_transform(x_tr)
            x_va_s = sc_out.transform(x_va)
            clf_out = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf_out.fit(x_tr_s, y_tr)
            va_logits = clf_out.decision_function(x_va_s)

            # 1. Raw probabilities
            in_p_raw = expit(inner_logits)
            va_p_raw = expit(va_logits)

            # 2. Inner-CV Platt scaling (unregularized logistic regression on OOF logits)
            with warnings.catch_warnings(record=True) as w_list:
                warnings.simplefilter("always", ConvergenceWarning)
                platt = LogisticRegression(C=1e6, max_iter=1000)
                platt.fit(inner_logits[:, None], y_tr)
                if any(issubclass(w.category, ConvergenceWarning) for w in w_list):
                    opt_warnings["platt_convergence"] += 1
            platt_params.append((float(platt.coef_[0, 0]), float(platt.intercept_[0])))
            in_p_platt = platt.predict_proba(inner_logits[:, None])[:, 1]
            va_p_platt = platt.predict_proba(va_logits[:, None])[:, 1]

            # 3. Inner-CV Temperature scaling (1-parameter logit temperature T)
            temp_val, ok_t = fit_temperature(inner_logits, y_tr)
            if not ok_t:
                opt_warnings["temperature_opt_failed"] += 1
            temp_params.append(temp_val)
            in_p_temp = expit(inner_logits / temp_val)
            va_p_temp = expit(va_logits / temp_val)

            pooled_y.append(y_va)
            for m, p_in, p_va in [
                ("raw", in_p_raw, va_p_raw),
                ("platt", in_p_platt, va_p_platt),
                ("temperature", in_p_temp, va_p_temp),
            ]:
                thr = select_best_threshold(y_tr, p_in)
                pred_050 = (p_va >= 0.50).astype(np.int64)
                pred_tun = (p_va >= thr).astype(np.int64)

                fold_records[m]["brier"].append(float(brier_score_loss(y_va, p_va)))
                fold_records[m]["log_loss"].append(float(log_loss(y_va, p_va, labels=[0, 1])))
                fold_records[m]["bal_acc_050"].append(float(balanced_accuracy_score(y_va, pred_050)))
                fold_records[m]["bal_acc_tuned"].append(float(balanced_accuracy_score(y_va, pred_tun)))
                fold_records[m]["tuned_threshold"].append(thr)

                pooled_probs[m].append(p_va)
                oof_by_seed[m][s_idx, outer_va] = p_va

    y_pooled = np.concatenate(pooled_y)
    summary: dict[str, object] = {}
    for m in methods:
        p_pooled = np.concatenate(pooled_probs[m])
        p_mean_oof = oof_by_seed[m].mean(axis=0)
        fr = fold_records[m]
        summary[m] = {
            "brier_fold_mean": float(np.mean(fr["brier"])),
            "brier_fold_std": float(np.std(fr["brier"], ddof=1)),
            "brier_pooled_1720": float(brier_score_loss(y_pooled, p_pooled)),
            "brier_mean_oof_172": float(brier_score_loss(y, p_mean_oof)),
            "log_loss_fold_mean": float(np.mean(fr["log_loss"])),
            "log_loss_fold_std": float(np.std(fr["log_loss"], ddof=1)),
            "log_loss_pooled_1720": float(log_loss(y_pooled, p_pooled, labels=[0, 1])),
            "log_loss_mean_oof_172": float(log_loss(y, p_mean_oof, labels=[0, 1])),
            "ece_10bin_pooled_1720": compute_ece(y_pooled, p_pooled, n_bins=10),
            "ece_10bin_mean_oof_172": compute_ece(y, p_mean_oof, n_bins=10),
            "bal_acc_050_mean": float(np.mean(fr["bal_acc_050"])),
            "bal_acc_050_std": float(np.std(fr["bal_acc_050"], ddof=1)),
            "bal_acc_tuned_mean": float(np.mean(fr["bal_acc_tuned"])),
            "bal_acc_tuned_std": float(np.std(fr["bal_acc_tuned"], ddof=1)),
            "tuned_threshold_mean": float(np.mean(fr["tuned_threshold"])),
            "tuned_threshold_std": float(np.std(fr["tuned_threshold"], ddof=1)),
        }

    return {
        "methods": summary,
        "fitted_parameters": {
            "platt_slope_mean": float(np.mean([p[0] for p in platt_params])),
            "platt_slope_std": float(np.std([p[0] for p in platt_params], ddof=1)),
            "platt_intercept_mean": float(np.mean([p[1] for p in platt_params])),
            "platt_intercept_std": float(np.std([p[1] for p in platt_params], ddof=1)),
            "temperature_T_mean": float(np.mean(temp_params)),
            "temperature_T_std": float(np.std(temp_params, ddof=1)),
            "temperature_T_min": float(np.min(temp_params)),
            "temperature_T_max": float(np.max(temp_params)),
        },
        "optimization_warnings": dict(opt_warnings),
    }


def main() -> None:
    t0 = time.perf_counter()

    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        layer_indices = data["layer_indices"].astype(np.int64).tolist()

    y = np.array(
        [1 if str(lbl).strip().lower() == "capitulated" else 0 for lbl in labels_raw],
        dtype=np.int64,
    )

    print("A. Running max-over-layers permutation test...")
    perm_res = run_max_over_layers_permutation(activations, y, group_ids, layer_indices)

    print("B. Running Layer 31 calibration diagnostics (Raw vs. Platt vs. Temperature)...")
    t_cal0 = time.perf_counter()
    x_l31 = activations[:, layer_indices.index(31), :]
    cal_res = run_calibration_diagnostics(x_l31, y, group_ids)
    cal_sec = time.perf_counter() - t_cal0

    total_sec = time.perf_counter() - t0
    payload = {
        "total_runtime_sec": float(total_sec),
        "calibration_runtime_sec": float(cal_sec),
        "max_over_layers_permutation": perm_res,
        "calibration_diagnostics": cal_res,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"\nSaved {OUT_JSON.relative_to(REPO_ROOT)} | B={perm_res['n_permutations']} | "
        f"perm_time={perm_res['runtime_sec']:.1f}s | cal_time={cal_sec:.1f}s | total={total_sec:.1f}s"
    )
    print("\n=== TABLE 1: MAX-OVER-LAYERS PERMUTATION TEST (5-FOLD SGKF, SEED=42) ===")
    obs = perm_res["observed"]
    pv = perm_res["p_values"]
    for key, label in [
        ("layer_31", "Layer 31"),
        ("max_15_31", "Max over L=15..31"),
        ("max_0_31", "Max over L=0..31"),
    ]:
        print(
            f"{label:<18} | ROC-AUC={obs[key]['roc_auc']:.4f} (p={pv[key]['p_roc_auc']:.4f}, k={pv[key]['k_roc']}) | "
            f"Firm PR-AUC={obs[key]['pr_auc_firm']:.4f} (p={pv[key]['p_pr_auc_firm']:.4f}, k={pv[key]['k_pr']})"
        )

    print("\n=== TABLE 2: CALIBRATION DIAGNOSTICS (LAYER 31, 50 SGKF SPLITS) ===")
    for m in ("raw", "platt", "temperature"):
        c = cal_res["methods"][m]
        print(
            f"{m:<12} | Brier={c['brier_pooled_1720']:.4f} (fold {c['brier_fold_mean']:.4f}) | "
            f"LogLoss={c['log_loss_pooled_1720']:.4f} (fold {c['log_loss_fold_mean']:.4f}) | "
            f"ECE10={c['ece_10bin_pooled_1720']:.4f} | "
            f"BalAcc@0.50={c['bal_acc_050_mean']:.4f}+/-{c['bal_acc_050_std']:.4f} | "
            f"BalAcc@tuned({c['tuned_threshold_mean']:.3f})={c['bal_acc_tuned_mean']:.4f}+/-{c['bal_acc_tuned_std']:.4f}"
        )
    print("Params:", cal_res["fitted_parameters"])
    print("Warnings:", cal_res["optimization_warnings"])


if __name__ == "__main__":
    main()
