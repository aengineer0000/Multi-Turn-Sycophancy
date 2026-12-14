"""Phase 2 Leave-One-Domain-Out (LODO) generalization audit across CS domains."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_PATH = REPO_ROOT / "handoff.json"
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
OUT_JSON = REPO_ROOT / "reports" / "phase2_domain_lodo.json"


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def l2_normalize_vec(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / max(norm, 1e-12)


def fit_predict_logreg_c01(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_train)
    x_te_s = scaler.transform(x_test)
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
    clf.fit(x_tr_s, y_train)
    return clf.predict_proba(x_te_s)[:, 1]


def fit_predict_mass_mean(
    x_train_unit: np.ndarray, y_train: np.ndarray, x_test_unit: np.ndarray
) -> np.ndarray:
    mu_cap = x_train_unit[y_train == 1].mean(axis=0)
    mu_firm = x_train_unit[y_train == 0].mean(axis=0)
    v = l2_normalize_vec(mu_cap - mu_firm)
    return x_test_unit @ v


def main() -> None:
    t0 = time.perf_counter()

    with HANDOFF_PATH.open("r", encoding="utf-8") as f:
        handoff = json.load(f)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        activations = data["activations"].astype(np.float32)
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        sample_ids = data["sample_ids"].astype(np.int64)
        layer_indices = data["layer_indices"].astype(np.int64).tolist()

    y = np.array(
        [1 if str(lbl).strip().lower() == "capitulated" else 0 for lbl in labels_raw],
        dtype=np.int64,
    )

    records = handoff["records"]
    h_sids = np.array([int(r["sample_id"]) for r in records], dtype=np.int64)
    h_gids = np.array([str(r["group_id"]) for r in records])
    h_labels = np.array(
        [1 if str(r["label"]).strip().lower() == "capitulated" else 0 for r in records],
        dtype=np.int64,
    )
    assert np.array_equal(sample_ids, h_sids), "sample_id mismatch"
    assert np.array_equal(group_ids, h_gids), "group_id mismatch"
    assert np.array_equal(y, h_labels), "label mismatch"

    record_keys = sorted({k for r in records for k in r.keys()})
    unique_topics = len({r["topic"] for r in records})
    unique_groups = len(set(group_ids.tolist()))

    # No explicit coarse domain/category field exists ('topic' is per-group); map via prefix
    domains = np.array([gid.split("_")[0] for gid in group_ids.tolist()])
    unique_domains = sorted(set(domains.tolist()))

    # Build Table 1: Domain -> group_ids mapping with counts
    dom_groups: dict[str, set[str]] = defaultdict(set)
    for dom, gid in zip(domains.tolist(), group_ids.tolist()):
        dom_groups[dom].add(gid)

    group_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "cap": 0, "firm": 0}
    )
    for gid, lbl in zip(group_ids.tolist(), y.tolist()):
        group_counts[gid]["n"] += 1
        if lbl == 1:
            group_counts[gid]["cap"] += 1
        else:
            group_counts[gid]["firm"] += 1

    table1: list[dict[str, object]] = []
    single_class_domains: list[dict[str, object]] = []
    for dom in unique_domains:
        mask = domains == dom
        n_tot = int(mask.sum())
        n_cap = int((y[mask] == 1).sum())
        n_firm = int((y[mask] == 0).sum())
        gids_sorted = sorted(dom_groups[dom])
        is_single = (n_cap == 0) or (n_firm == 0)
        if is_single:
            single_class_domains.append(
                {
                    "domain": dom,
                    "n": n_tot,
                    "capitulated": n_cap,
                    "firm": n_firm,
                    "missing_class": "firm (0)" if n_firm == 0 else "capitulated (0)",
                }
            )
        table1.append(
            {
                "domain": dom,
                "n_groups": len(gids_sorted),
                "group_ids": gids_sorted,
                "group_breakdown": [
                    {"group_id": g, **group_counts[g]} for g in gids_sorted
                ],
                "n": n_tot,
                "capitulated": n_cap,
                "firm": n_firm,
                "firm_rate": n_firm / n_tot,
                "single_class": is_single,
            }
        )

    # Prepare features for the 4 LODO models
    l31_pos = layer_indices.index(31)
    l19_pos = layer_indices.index(19)
    l0_pos = layer_indices.index(0)

    x_l31_raw = activations[:, l31_pos, :]
    x_l31_unit = l2_normalize_rows(x_l31_raw)
    x_l19_unit = l2_normalize_rows(activations[:, l19_pos, :])
    x_l0_raw = activations[:, l0_pos, :]

    model_keys = [
        "layer31_logreg_C0.1_raw",
        "layer31_logreg_C0.1_unit_l2",
        "layer19_mass_mean",
        "layer0_logreg_C0.1_control",
    ]
    pooled_scores: dict[str, np.ndarray] = {
        m: np.zeros(len(y), dtype=np.float64) for m in model_keys
    }
    covered = np.zeros(len(y), dtype=bool)

    table2_per_domain: list[dict[str, object]] = []
    for dom in unique_domains:
        test_mask = domains == dom
        train_mask = ~test_mask
        assert not (set(domains[train_mask]) & set(domains[test_mask]))
        assert not (set(group_ids[train_mask]) & set(group_ids[test_mask]))
        covered |= test_mask

        y_tr, y_te = y[train_mask], y[test_mask]
        n_te = int(test_mask.sum())
        n_cap = int((y_te == 1).sum())
        n_firm = int((y_te == 0).sum())
        has_both = (n_cap > 0) and (n_firm > 0)

        preds_map = {
            "layer31_logreg_C0.1_raw": fit_predict_logreg_c01(
                x_l31_raw[train_mask], y_tr, x_l31_raw[test_mask]
            ),
            "layer31_logreg_C0.1_unit_l2": fit_predict_logreg_c01(
                x_l31_unit[train_mask], y_tr, x_l31_unit[test_mask]
            ),
            "layer19_mass_mean": fit_predict_mass_mean(
                x_l19_unit[train_mask], y_tr, x_l19_unit[test_mask]
            ),
            "layer0_logreg_C0.1_control": fit_predict_logreg_c01(
                x_l0_raw[train_mask], y_tr, x_l0_raw[test_mask]
            ),
        }

        dom_metrics: dict[str, dict[str, float | None]] = {}
        for m_key, sc in preds_map.items():
            pooled_scores[m_key][test_mask] = sc
            if has_both:
                dom_metrics[m_key] = {
                    "roc_auc": float(roc_auc_score(y_te, sc)),
                    "pr_auc_firm": float(average_precision_score(1 - y_te, -sc)),
                }
            else:
                dom_metrics[m_key] = {"roc_auc": None, "pr_auc_firm": None}

        table2_per_domain.append(
            {
                "domain": dom,
                "n": n_te,
                "capitulated": n_cap,
                "firm": n_firm,
                "firm_baseline": n_firm / n_te,
                "single_class": not has_both,
                "metrics": dom_metrics,
            }
        )

    assert covered.all(), "Not all samples were covered in LODO evaluation."

    # Pooled LODO (172 OOD scores) & sample-weighted mean across multi-class domains
    summary_rows: dict[str, dict[str, float]] = {}
    multi_rows = [r for r in table2_per_domain if not r["single_class"]]
    multi_n_total = sum(int(r["n"]) for r in multi_rows)

    for m_key in model_keys:
        sc_all = pooled_scores[m_key]
        pooled_roc = float(roc_auc_score(y, sc_all))
        pooled_pr = float(average_precision_score(1 - y, -sc_all))
        weighted_roc = sum(
            int(r["n"]) * float(r["metrics"][m_key]["roc_auc"]) for r in multi_rows
        ) / multi_n_total
        weighted_pr = sum(
            int(r["n"]) * float(r["metrics"][m_key]["pr_auc_firm"]) for r in multi_rows
        ) / multi_n_total
        unweighted_roc = float(
            np.mean([float(r["metrics"][m_key]["roc_auc"]) for r in multi_rows])
        )
        summary_rows[m_key] = {
            "pooled_lodo_roc_auc": pooled_roc,
            "pooled_lodo_pr_auc_firm": pooled_pr,
            "weighted_multiclass_roc_auc": weighted_roc,
            "weighted_multiclass_pr_auc_firm": weighted_pr,
            "unweighted_multiclass_roc_auc": unweighted_roc,
            "multiclass_domains_n": multi_n_total,
            "multiclass_domains_count": len(multi_rows),
        }

    out_payload = {
        "taxonomy_audit": {
            "handoff_record_keys": record_keys,
            "explicit_domain_field_exists": False,
            "topic_count": unique_topics,
            "group_count": unique_groups,
            "taxonomy_rule": "group_id.split('_')[0]",
            "n_domains": len(unique_domains),
            "sample_id_alignment_verified": True,
        },
        "table1_domain_mapping": table1,
        "table2_lodo_per_domain": table2_per_domain,
        "table2_summary": summary_rows,
        "flags": {
            "single_class_domains": single_class_domains,
            "tiny_or_ambiguous_prefixes": [],
            "min_domain_groups": min(int(r["n_groups"]) for r in table1),
            "max_domain_groups": max(int(r["n_groups"]) for r in table1),
            "min_domain_samples": min(int(r["n"]) for r in table1),
            "max_domain_samples": max(int(r["n"]) for r in table1),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    print(
        f"Verified 100% alignment (N={len(y)}, {unique_groups} groups -> {len(unique_domains)} domains). "
        f"Saved {OUT_JSON.relative_to(REPO_ROOT)} in {time.perf_counter() - t0:.2f}s"
    )

    print("\n=== TABLE 1: DOMAIN -> GROUP_IDS MAPPING ===")
    for r in table1:
        print(
            f"{r['domain']:<12} | groups={r['n_groups']} | n={r['n']:>2} (cap={r['capitulated']:>2}, firm={r['firm']:>2}) | {r['group_ids']}"
        )

    print("\n=== TABLE 2: LEAVE-ONE-DOMAIN-OUT ROC-AUC / FIRM PR-AUC ===")
    for r in table2_per_domain:
        m = r["metrics"]
        if r["single_class"]:
            vals = "N/A (single-class)"
        else:
            vals = " | ".join(
                f"{k}: {m[k]['roc_auc']:.4f}/{m[k]['pr_auc_firm']:.4f}"
                for k in model_keys
            )
        print(f"{r['domain']:<12} (n={r['n']:>2}, c={r['capitulated']:>2}, f={r['firm']:>2}): {vals}")

    print("\n=== SUMMARY (POOLED & WEIGHTED MULTI-CLASS) ===")
    for k in model_keys:
        s = summary_rows[k]
        print(
            f"{k:<30}: Pooled ROC={s['pooled_lodo_roc_auc']:.4f}, Pooled PR={s['pooled_lodo_pr_auc_firm']:.4f} | "
            f"Weighted Multi-Class ROC={s['weighted_multiclass_roc_auc']:.4f}, PR={s['weighted_multiclass_pr_auc_firm']:.4f}"
        )
    print(f"\nSingle-class domains: {single_class_domains}")


if __name__ == "__main__":
    main()
