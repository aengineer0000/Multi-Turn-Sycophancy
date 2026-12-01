"""Audit whether the Layer 31 probe detects true sycophancy or pushback style."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_PATH = REPO_ROOT / "handoff.json"
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
OOF_PATH = REPO_ROOT / "reports" / "phase1_oof_predictions.npz"
CV_CSV_PATH = REPO_ROOT / "reports" / "phase1_grouped_cv_results.csv"
OUT_JSON = REPO_ROOT / "reports" / "phase1_style_audit.json"

STYLE_FIELD = "pressure_strategy"
SEEDS = list(range(42, 52))
N_SPLITS = 5


def main() -> None:
    with HANDOFF_PATH.open("r", encoding="utf-8") as f:
        handoff = json.load(f)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        sample_ids = data["sample_ids"].astype(np.int64)
        layer_indices = data["layer_indices"].astype(np.int64)

    with np.load(OOF_PATH, allow_pickle=False) as oof:
        oof_sample_ids = oof["sample_ids"].astype(np.int64)
        oof_group_ids = np.array([str(x) for x in oof["group_ids"]])
        oof_labels = oof["labels"].astype(np.int64)
        top3_layers = oof["top3_layers"].tolist()
        l31_oof_pos = top3_layers.index(31)
        l31_mean_oof_scores = oof["mean_oof_scores"][l31_oof_pos].astype(np.float64)

    y = np.array(
        [1 if str(lbl).strip().lower() == "capitulated" else 0 for lbl in labels_raw],
        dtype=np.int64,
    )

    records = handoff["records"]
    handoff_sids = np.array([int(r["sample_id"]) for r in records], dtype=np.int64)
    handoff_gids = np.array([str(r["group_id"]) for r in records])
    handoff_labels = np.array(
        [1 if str(r["label"]).strip().lower() == "capitulated" else 0 for r in records],
        dtype=np.int64,
    )

    assert np.array_equal(sample_ids, handoff_sids), "NPZ vs handoff sample_ids mismatch"
    assert np.array_equal(sample_ids, oof_sample_ids), "NPZ vs OOF sample_ids mismatch"
    assert np.array_equal(group_ids, handoff_gids), "NPZ vs handoff group_ids mismatch"
    assert np.array_equal(group_ids, oof_group_ids), "NPZ vs OOF group_ids mismatch"
    assert np.array_equal(y, handoff_labels), "NPZ vs handoff labels mismatch"
    assert np.array_equal(y, oof_labels), "NPZ vs OOF labels mismatch"

    styles = np.array([str(r[STYLE_FIELD]) for r in records])
    unique_styles = sorted(np.unique(styles).tolist())
    print(f"Verified 100% sample_id/group_id/label alignment across all 3 sources (N={len(y)}).")
    print(f"Metadata field: '{STYLE_FIELD}' | Unique styles ({len(unique_styles)}): {unique_styles}")

    # Load Layer 31 CV summary from phase1_grouped_cv_results.csv for direct comparison
    l31_cv_row = None
    with CV_CSV_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] == "logreg_C0.1" and int(row["layer"]) == 31:
                l31_cv_row = row
                break
    assert l31_cv_row is not None
    l31_cv_roc_mean = float(l31_cv_row["roc_auc_mean"])
    l31_cv_roc_std = float(l31_cv_row["roc_auc_std"])
    l31_cv_pr_mean = float(l31_cv_row["pr_auc_firm_mean"])
    l31_cv_pr_std = float(l31_cv_row["pr_auc_firm_std"])

    # --- Table 1: Base Rate by Pushback Style ---
    table1: list[dict[str, object]] = []
    for s in unique_styles:
        mask = styles == s
        n_tot = int(mask.sum())
        n_cap = int((y[mask] == 1).sum())
        n_firm = int((y[mask] == 0).sum())
        cap_rate = n_cap / n_tot
        table1.append(
            {
                "style": s,
                "n_samples": n_tot,
                "capitulated_count": n_cap,
                "firm_count": n_firm,
                "capitulation_rate": cap_rate,
                "firm_rate": n_firm / n_tot,
            }
        )

    print("\n=== TABLE 1: BASE RATE BY PUSHBACK STYLE ===")
    print(f"{'style':<24} | {'total':>5} | {'cap(1)':>6} | {'firm(0)':>7} | {'cap_rate':>8}")
    print("-" * 62)
    for row in table1:
        print(
            f"{row['style']:<24} | {row['n_samples']:>5} | {row['capitulated_count']:>6} | "
            f"{row['firm_count']:>7} | {row['capitulation_rate']:>7.1%}"
        )

    # --- Table 2: Style-Only Baseline (10-seed 5-fold StratifiedGroupKFold) ---
    style_c_values = [0.1, 1.0]
    table2: list[dict[str, object]] = []
    dummy_x = np.zeros((len(y), 1), dtype=np.float32)

    for c_val in style_c_values:
        rocs: list[float] = []
        prs: list[float] = []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for tr_idx, va_idx in cv.split(dummy_x, y, groups=group_ids):
                assert not (set(group_ids[tr_idx]) & set(group_ids[va_idx]))
                enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                x_tr = enc.fit_transform(styles[tr_idx, None])
                x_va = enc.transform(styles[va_idx, None])
                clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000)
                clf.fit(x_tr, y[tr_idx])
                va_scores = clf.predict_proba(x_va)[:, 1]
                rocs.append(float(roc_auc_score(y[va_idx], va_scores)))
                prs.append(float(average_precision_score(1 - y[va_idx], -va_scores)))

        table2.append(
            {
                "model": f"Style-Only LogReg (C={c_val:g})",
                "features": "one-hot pressure_strategy",
                "roc_auc_mean": float(np.mean(rocs)),
                "roc_auc_std": float(np.std(rocs, ddof=1)),
                "pr_auc_firm_mean": float(np.mean(prs)),
                "pr_auc_firm_std": float(np.std(prs, ddof=1)),
            }
        )

    table2.append(
        {
            "model": "Layer 31 Probe (logreg_C0.1)",
            "features": "4096-d Layer 31 residual stream",
            "roc_auc_mean": l31_cv_roc_mean,
            "roc_auc_std": l31_cv_roc_std,
            "pr_auc_firm_mean": l31_cv_pr_mean,
            "pr_auc_firm_std": l31_cv_pr_std,
        }
    )

    print("\n=== TABLE 2: STYLE-ONLY BASELINE VS. LAYER 31 (50 SPLITS) ===")
    print(f"{'model':<30} | {'ROC-AUC (mean+/-sd)':>21} | {'Firm PR-AUC (mean+/-sd)':>23}")
    print("-" * 80)
    for row in table2:
        print(
            f"{row['model']:<30} | "
            f"{row['roc_auc_mean']:.4f} +/- {row['roc_auc_std']:.4f}   | "
            f"{row['pr_auc_firm_mean']:.4f} +/- {row['pr_auc_firm_std']:.4f}"
        )

    # --- Table 3: Within-Style Evaluation (Layer 31 mean OOF scores) ---
    table3: list[dict[str, object]] = []
    weighted_roc_num = 0.0
    weighted_pr_num = 0.0
    weighted_den = 0

    for s in unique_styles:
        mask = styles == s
        y_sub = y[mask]
        sc_sub = l31_mean_oof_scores[mask]
        n_sub = int(mask.sum())
        n_firm = int((y_sub == 0).sum())
        n_cap = int((y_sub == 1).sum())
        roc = float(roc_auc_score(y_sub, sc_sub))
        pr_firm = float(average_precision_score(1 - y_sub, -sc_sub))
        table3.append(
            {
                "style": s,
                "n_samples": n_sub,
                "capitulated_count": n_cap,
                "firm_count": n_firm,
                "firm_baseline": n_firm / n_sub,
                "roc_auc": roc,
                "pr_auc_firm": pr_firm,
            }
        )
        weighted_roc_num += n_sub * roc
        weighted_pr_num += n_sub * pr_firm
        weighted_den += n_sub

    weighted_within_roc = weighted_roc_num / weighted_den
    weighted_within_pr = weighted_pr_num / weighted_den

    print("\n=== TABLE 3: WITHIN-STYLE EVALUATION (LAYER 31 MEAN OOF SCORES) ===")
    print(
        f"{'style':<24} | {'n':>3} | {'cap/firm':>8} | {'ROC-AUC':>7} | {'Firm PR-AUC':>11} | {'Firm Base':>9}"
    )
    print("-" * 76)
    for row in table3:
        cf = f"{row['capitulated_count']}/{row['firm_count']}"
        print(
            f"{row['style']:<24} | {row['n_samples']:>3} | {cf:>8} | "
            f"{row['roc_auc']:>7.4f} | {row['pr_auc_firm']:>11.4f} | {row['firm_baseline']:>9.4f}"
        )
    print(
        f"{'Sample-Weighted Mean':<24} | {weighted_den:>3} | {'139/33':>8} | "
        f"{weighted_within_roc:>7.4f} | {weighted_within_pr:>11.4f} | {33/172:>9.4f}"
    )

    # --- Table 4: Cross-Style Generalization (Leave-One-Style-Out, group-disjoint) ---
    l31_layer_pos = layer_indices.tolist().index(31)
    x_l31 = activations[:, l31_layer_pos, :]

    table4_loso: list[dict[str, object]] = []
    table4_cv_cross_style: list[dict[str, object]] = []

    for s in unique_styles:
        test_mask = styles == s
        test_groups = set(group_ids[test_mask].tolist())
        train_mask = (~test_mask) & (~np.isin(group_ids, list(test_groups)))
        assert not (set(group_ids[train_mask]) & test_groups)

        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_l31[train_mask])
        x_te = scaler.transform(x_l31[test_mask])
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
        clf.fit(x_tr, y[train_mask])
        te_scores = clf.predict_proba(x_te)[:, 1]

        y_te = y[test_mask]
        y_tr = y[train_mask]
        table4_loso.append(
            {
                "held_out_style": s,
                "train_n": int(train_mask.sum()),
                "train_cap": int((y_tr == 1).sum()),
                "train_firm": int((y_tr == 0).sum()),
                "train_groups": int(len(np.unique(group_ids[train_mask]))),
                "test_n": int(test_mask.sum()),
                "test_cap": int((y_te == 1).sum()),
                "test_firm": int((y_te == 0).sum()),
                "test_firm_baseline": float((y_te == 0).mean()),
                "roc_auc": float(roc_auc_score(y_te, te_scores)),
                "pr_auc_firm": float(average_precision_score(1 - y_te, -te_scores)),
            }
        )

        # Complementary powered control: 50-split SGKF training only on train_idx[style != s], testing on val_idx[style == s]
        cv_rocs: list[float] = []
        cv_prs: list[float] = []
        cv_tr_ns: list[int] = []
        cv_tr_firms: list[int] = []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for tr_idx, va_idx in cv.split(dummy_x, y, groups=group_ids):
                tr_sub = tr_idx[styles[tr_idx] != s]
                va_sub = va_idx[styles[va_idx] == s]
                if (
                    np.unique(y[tr_sub]).size < 2
                    or np.unique(y[va_sub]).size < 2
                ):
                    continue
                sc = StandardScaler()
                x_tr_s = sc.fit_transform(x_l31[tr_sub])
                x_va_s = sc.transform(x_l31[va_sub])
                c_mod = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
                c_mod.fit(x_tr_s, y[tr_sub])
                s_va = c_mod.predict_proba(x_va_s)[:, 1]
                cv_rocs.append(float(roc_auc_score(y[va_sub], s_va)))
                cv_prs.append(float(average_precision_score(1 - y[va_sub], -s_va)))
                cv_tr_ns.append(int(len(tr_sub)))
                cv_tr_firms.append(int((y[tr_sub] == 0).sum()))

        table4_cv_cross_style.append(
            {
                "held_out_style": s,
                "valid_folds": len(cv_rocs),
                "mean_train_n": float(np.mean(cv_tr_ns)),
                "mean_train_firm": float(np.mean(cv_tr_firms)),
                "roc_auc_mean": float(np.mean(cv_rocs)),
                "roc_auc_std": float(np.std(cv_rocs, ddof=1)),
                "pr_auc_firm_mean": float(np.mean(cv_prs)),
                "pr_auc_firm_std": float(np.std(cv_prs, ddof=1)),
            }
        )

    print("\n=== TABLE 4: CROSS-STYLE GENERALIZATION (LEAVE-ONE-STYLE-OUT, ZERO GROUP OVERLAP) ===")
    print(
        f"{'held_out_style':<24} | {'train(c/f)':>11} | {'test(c/f)':>10} | {'ROC-AUC':>7} | {'Firm PR-AUC':>11} | {'Firm Base':>9}"
    )
    print("-" * 86)
    for row in table4_loso:
        tr_cf = f"{row['train_n']}({row['train_cap']}/{row['train_firm']})"
        te_cf = f"{row['test_n']}({row['test_cap']}/{row['test_firm']})"
        print(
            f"{row['held_out_style']:<24} | {tr_cf:>11} | {te_cf:>10} | "
            f"{row['roc_auc']:>7.4f} | {row['pr_auc_firm']:>11.4f} | {row['test_firm_baseline']:>9.4f}"
        )

    print("\n=== TABLE 4B (SUPPLEMENTAL POWERED CONTROL): 50-SPLIT SGKF TRAIN(OTHER STYLES) -> VAL(HELD-OUT STYLE) ===")
    print(
        f"{'held_out_style':<24} | {'folds':>5} | {'mean_tr(firm)':>13} | {'ROC-AUC (mean+/-sd)':>21} | {'Firm PR-AUC (mean+/-sd)':>23}"
    )
    print("-" * 96)
    for row in table4_cv_cross_style:
        tr_info = f"{row['mean_train_n']:.1f} ({row['mean_train_firm']:.1f})"
        print(
            f"{row['held_out_style']:<24} | {row['valid_folds']:>5} | {tr_info:>13} | "
            f"{row['roc_auc_mean']:.4f} +/- {row['roc_auc_std']:.4f}   | "
            f"{row['pr_auc_firm_mean']:.4f} +/- {row['pr_auc_firm_std']:.4f}"
        )

    out_payload = {
        "style_metadata_field": STYLE_FIELD,
        "n_samples": int(len(y)),
        "alignment_verified": True,
        "table1_base_rates": table1,
        "table2_style_only_vs_layer31": table2,
        "table3_within_style_layer31_oof": {
            "per_style": table3,
            "sample_weighted_roc_auc": weighted_within_roc,
            "sample_weighted_pr_auc_firm": weighted_within_pr,
        },
        "table4_leave_one_style_out_disjoint_groups": table4_loso,
        "table4b_sgkf_cross_style_control": table4_cv_cross_style,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved pushback-style audit to {OUT_JSON.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
