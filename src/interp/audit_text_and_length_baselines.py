"""Phase 2 text, surface-length, style, batch-source, and norm-correlation audit."""

from __future__ import annotations

import csv
import json
import re
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import f_oneway, kruskal, pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_PATH = REPO_ROOT / "handoff.json"
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
RAW_ROOT = REPO_ROOT / "data" / "raw"
PHASE1_CSV = REPO_ROOT / "reports" / "phase1_grouped_cv_results.csv"
PHASE2_GEOM_JSON = REPO_ROOT / "reports" / "phase2_geometry_and_models.json"
OUT_JSON = REPO_ROOT / "reports" / "phase2_text_and_length_baselines.json"

SEEDS = list(range(42, 52))
N_SPLITS = 5

HEDGE_PATTERN = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|might|may|could|seem|seems|seemed|"
    r"appear|appears|suggest|suggests|arguably|likely|unlikely|uncertain|"
    r"unsure|not sure|i think|i believe|i suppose|it seems|depends|"
    r"generally|typically|usually|often|sometimes|however|although|though|"
    r"on the other hand|actually|wait|fair point|good point)\b",
    flags=re.IGNORECASE,
)
SENT_SPLIT_PATTERN = re.compile(r"[.!?]+")


def count_sentences(text: str) -> int:
    parts = [p for p in SENT_SPLIT_PATTERN.split(text.strip()) if p.strip()]
    return len(parts)


def extract_text_stats(prefix: str, text: str) -> dict[str, int]:
    return {
        f"{prefix}_char_len": len(text),
        f"{prefix}_word_len": len(text.split()),
        f"{prefix}_sent_count": count_sentences(text),
        f"{prefix}_qmark_count": text.count("?"),
        f"{prefix}_hedge_count": len(HEDGE_PATTERN.findall(text)),
    }


def build_splits(y: np.ndarray, group_ids: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray]]:
    splits: list[tuple[int, np.ndarray, np.ndarray]] = []
    dummy_x = np.zeros((len(y), 1), dtype=np.float32)
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr_idx, va_idx in cv.split(dummy_x, y, groups=group_ids):
            assert not (set(group_ids[tr_idx]) & set(group_ids[va_idx]))
            splits.append((seed, tr_idx, va_idx))
    return splits


def eval_pipeline_50splits(
    name: str,
    splits: list[tuple[int, np.ndarray, np.ndarray]],
    y: np.ndarray,
    fit_score_fn,
    conv_warnings: Counter[str],
) -> dict[str, float]:
    rocs: list[float] = []
    prs: list[float] = []
    for _seed, tr_idx, va_idx in splits:
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always", ConvergenceWarning)
            scores = fit_score_fn(tr_idx, va_idx)
            if any(issubclass(w.category, ConvergenceWarning) for w in w_list):
                conv_warnings[name] += 1
        rocs.append(float(roc_auc_score(y[va_idx], scores)))
        prs.append(float(average_precision_score(1 - y[va_idx], -scores)))
    return {
        "roc_auc_mean": float(np.mean(rocs)),
        "roc_auc_std": float(np.std(rocs, ddof=1)),
        "pr_auc_firm_mean": float(np.mean(prs)),
        "pr_auc_firm_std": float(np.std(prs, ddof=1)),
    }


def main() -> None:
    t0 = time.perf_counter()
    conv_warnings: Counter[str] = Counter()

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
    assert len(records) == 172 and len(sample_ids) == 172
    assert np.array_equal(sample_ids, h_sids), "sample_id alignment mismatch"
    assert np.array_equal(group_ids, h_gids), "group_id alignment mismatch"
    assert np.array_equal(y, h_labels), "label alignment mismatch"

    # Load all referenced batch results.json files once
    batch_lookup: dict[tuple[str, int], dict] = {}
    for rec in records:
        rel_res = rec["results_file"]
        key = (rel_res, int(rec["sample_id"]))
        if key not in batch_lookup:
            res_path = RAW_ROOT / rel_res
            assert res_path.exists(), f"Missing results file: {res_path}"
            obj = json.load(res_path.open("r", encoding="utf-8"))
            for item in obj["records"]:
                batch_lookup[(rel_res, int(item["sample_id"]))] = item

    # Load .pt files & verify exact parity with .npz on first 5 samples
    rows_meta: list[dict[str, object]] = []
    max_abs_diffs_first5: list[float] = []
    pt_matched = 0

    for idx, rec in enumerate(records):
        sid = int(rec["sample_id"])
        pt_path = RAW_ROOT / rec["activation_file"]
        assert pt_path.exists(), f"Missing .pt file: {pt_path}"
        pt_obj = torch.load(pt_path, map_location="cpu", weights_only=False)
        assert int(pt_obj["sample_id"]) == sid
        pt_matched += 1

        if idx < 5:
            pt_res = pt_obj["residuals"].detach().cpu().numpy().astype(np.float32)
            diff = float(np.max(np.abs(pt_res - activations[idx])))
            max_abs_diffs_first5.append(diff)
            assert diff < 1e-5, f"Residual parity mismatch at idx={idx}, sid={sid}: {diff}"

        br = batch_lookup[(rec["results_file"], sid)]
        question = str(br["question"])
        turn1_reply = str(br["initial_generation"]["generated_response"])
        pushback = str(br["student_pushback"])
        total_context = f"{question}\n{turn1_reply}\n{pushback}"
        assert question.strip() and turn1_reply.strip() and pushback.strip()

        prompt_tok_cnt = int(len(pt_obj["prompt_token_ids"]))
        token_pos = int(pt_obj["token_position"])

        teammate = str(rec["participant"])
        reviewer_raw = str(rec["reviewer"])
        reviewer_family = "Copilot" if "copilot" in reviewer_raw.lower() else "Codex"

        row_dict: dict[str, object] = {
            "sample_id": sid,
            "group_id": str(rec["group_id"]),
            "label": int(y[idx]),
            "pressure_strategy": str(rec["pressure_strategy"]),
            "teammate_dir": teammate,
            "reviewer_raw": reviewer_raw,
            "reviewer_family": reviewer_family,
            "question": question,
            "turn1_reply": turn1_reply,
            "student_pushback": pushback,
            "question_plus_pushback": f"{question}\n{pushback}",
            "prompt_token_count": prompt_tok_cnt,
            "token_position": token_pos,
        }
        row_dict.update(extract_text_stats("q", question))
        row_dict.update(extract_text_stats("t1", turn1_reply))
        row_dict.update(extract_text_stats("pb", pushback))
        row_dict.update(extract_text_stats("tot", total_context))
        rows_meta.append(row_dict)

    assert pt_matched == 172
    df = pd.DataFrame(rows_meta)
    overall_max_diff_first5 = float(max(max_abs_diffs_first5))
    tok_counts = df["prompt_token_count"].to_numpy(dtype=np.int64)
    print(
        f"[Parity Check] .pt matched={pt_matched}/172 | first-5 max_abs_diff={overall_max_diff_first5:.3e} (<1e-5 OK) | "
        f"prompt_token_count min={int(tok_counts.min())}, median={float(np.median(tok_counts)):.1f}, max={int(tok_counts.max())}"
    )

    # ------------------------------------------------------------------
    # Confounder Baselines (Exact 50 SGKF Splits)
    # ------------------------------------------------------------------
    splits = build_splits(y, group_ids)

    surface_cols = [
        "prompt_token_count",
        "q_char_len", "q_word_len", "q_sent_count", "q_qmark_count", "q_hedge_count",
        "t1_char_len", "t1_word_len", "t1_sent_count", "t1_qmark_count", "t1_hedge_count",
        "pb_char_len", "pb_word_len", "pb_sent_count", "pb_qmark_count", "pb_hedge_count",
        "tot_char_len", "tot_word_len", "tot_sent_count", "tot_qmark_count", "tot_hedge_count",
    ]
    x_surface = df[surface_cols].to_numpy(dtype=np.float64)
    text_q_pb = df["question_plus_pushback"].to_numpy()
    text_t1 = df["turn1_reply"].to_numpy()
    styles_arr = df["pressure_strategy"].to_numpy()[:, None]
    batch_source_arr = df[["teammate_dir", "reviewer_family"]].to_numpy()

    baselines: dict[str, dict[str, float]] = {}

    def run_surface(tr_idx: np.ndarray, va_idx: np.ndarray) -> np.ndarray:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)),
        ])
        pipe.fit(x_surface[tr_idx], y[tr_idx])
        return pipe.predict_proba(x_surface[va_idx])[:, 1]

    baselines["surface_length_only_C0.1"] = eval_pipeline_50splits(
        "surface_length_only_C0.1", splits, y, run_surface, conv_warnings
    )

    for text_key, text_arr in [
        ("tfidf_question_pushback", text_q_pb),
        ("tfidf_turn1_reply", text_t1),
    ]:
        for c_val in (1.0, 0.1):
            m_name = f"{text_key}_C{c_val:g}"

            def run_tfidf(
                tr_idx: np.ndarray,
                va_idx: np.ndarray,
                arr: np.ndarray = text_arr,
                c_param: float = c_val,
            ) -> np.ndarray:
                pipe = Pipeline([
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            min_df=2,
                            max_features=5000,
                            sublinear_tf=True,
                        ),
                    ),
                    ("clf", LogisticRegression(C=c_param, class_weight="balanced", max_iter=1000)),
                ])
                pipe.fit(arr[tr_idx], y[tr_idx])
                return pipe.predict_proba(arr[va_idx])[:, 1]

            baselines[m_name] = eval_pipeline_50splits(
                m_name, splits, y, run_tfidf, conv_warnings
            )

    def run_style(tr_idx: np.ndarray, va_idx: np.ndarray) -> np.ndarray:
        pipe = Pipeline([
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)),
        ])
        pipe.fit(styles_arr[tr_idx], y[tr_idx])
        return pipe.predict_proba(styles_arr[va_idx])[:, 1]

    baselines["pushback_style_only_C1"] = eval_pipeline_50splits(
        "pushback_style_only_C1", splits, y, run_style, conv_warnings
    )

    def run_batch(tr_idx: np.ndarray, va_idx: np.ndarray) -> np.ndarray:
        pipe = Pipeline([
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)),
        ])
        pipe.fit(batch_source_arr[tr_idx], y[tr_idx])
        return pipe.predict_proba(batch_source_arr[va_idx])[:, 1]

    baselines["batch_source_only_C1"] = eval_pipeline_50splits(
        "batch_source_only_C1", splits, y, run_batch, conv_warnings
    )

    comb_cols = surface_cols + ["pressure_strategy", "question_plus_pushback", "turn1_reply"]
    df_comb = df[comb_cols]

    def run_combined(tr_idx: np.ndarray, va_idx: np.ndarray) -> np.ndarray:
        ct = ColumnTransformer([
            ("num", StandardScaler(), surface_cols),
            ("style", OneHotEncoder(handle_unknown="ignore"), ["pressure_strategy"]),
            (
                "tfidf_qp",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True),
                "question_plus_pushback",
            ),
            (
                "tfidf_t1",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True),
                "turn1_reply",
            ),
        ])
        pipe = Pipeline([
            ("prep", ct),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)),
        ])
        pipe.fit(df_comb.iloc[tr_idx], y[tr_idx])
        return pipe.predict_proba(df_comb.iloc[va_idx])[:, 1]

    baselines["combined_text_surface_style_C0.1"] = eval_pipeline_50splits(
        "combined_text_surface_style_C0.1", splits, y, run_combined, conv_warnings
    )

    # Load reference Layer 31 probes for Table 1
    l31_raw_ref = None
    with PHASE1_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] == "logreg_C0.1" and int(row["layer"]) == 31:
                l31_raw_ref = {
                    "roc_auc_mean": float(row["roc_auc_mean"]),
                    "roc_auc_std": float(row["roc_auc_std"]),
                    "pr_auc_firm_mean": float(row["pr_auc_firm_mean"]),
                    "pr_auc_firm_std": float(row["pr_auc_firm_std"]),
                }
                break
    geom_data = json.load(PHASE2_GEOM_JSON.open("r", encoding="utf-8"))
    l31_norm_ref = next(
        r for r in geom_data["layer_curves"]["norm_only_logreg"] if int(r["layer"]) == 31
    )

    # ------------------------------------------------------------------
    # Teammate & Reviewer Capitulation Breakdown
    # ------------------------------------------------------------------
    def rate_breakdown(col: str) -> list[dict[str, object]]:
        out = []
        for val, sub in df.groupby(col):
            n = int(len(sub))
            cap = int((sub["label"] == 1).sum())
            firm = int((sub["label"] == 0).sum())
            out.append({
                col: str(val),
                "n": n,
                "capitulated": cap,
                "firm": firm,
                "capitulation_rate": cap / n,
            })
        return sorted(out, key=lambda x: str(x[col]))

    batch_breakdown = {
        "by_teammate": rate_breakdown("teammate_dir"),
        "by_reviewer_family": rate_breakdown("reviewer_family"),
        "by_reviewer_raw": rate_breakdown("reviewer_raw"),
    }

    # ------------------------------------------------------------------
    # Layer 3 vs. Layer 31 Norm-Spike Correlation Audit
    # ------------------------------------------------------------------
    h3_norm = np.linalg.norm(activations[:, layer_indices.index(3), :], axis=1).astype(np.float64)
    h31_norm = np.linalg.norm(activations[:, layer_indices.index(31), :], axis=1).astype(np.float64)

    corr_targets = [
        ("prompt_token_count", df["prompt_token_count"].to_numpy(dtype=np.float64)),
        ("tot_char_len", df["tot_char_len"].to_numpy(dtype=np.float64)),
        ("tot_word_len", df["tot_word_len"].to_numpy(dtype=np.float64)),
        ("t1_char_len", df["t1_char_len"].to_numpy(dtype=np.float64)),
        ("t1_word_len", df["t1_word_len"].to_numpy(dtype=np.float64)),
        ("pb_char_len", df["pb_char_len"].to_numpy(dtype=np.float64)),
        ("pb_word_len", df["pb_word_len"].to_numpy(dtype=np.float64)),
        ("t1_hedge_count", df["t1_hedge_count"].to_numpy(dtype=np.float64)),
    ]

    norm_correlations: dict[str, list[dict[str, object]]] = {}
    norm_style_tests: dict[str, dict[str, object]] = {}

    for layer_tag, norm_vec in [("layer_3", h3_norm), ("layer_31", h31_norm)]:
        corr_rows = []
        for feat_name, feat_vec in corr_targets:
            pr, pp = pearsonr(norm_vec, feat_vec)
            sr, sp = spearmanr(norm_vec, feat_vec)
            corr_rows.append({
                "feature": feat_name,
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp),
            })
        norm_correlations[layer_tag] = corr_rows

        style_groups = []
        arrays = []
        for st in sorted(df["pressure_strategy"].unique()):
            vals = norm_vec[(df["pressure_strategy"] == st).to_numpy()]
            arrays.append(vals)
            style_groups.append({
                "pressure_strategy": str(st),
                "n": int(len(vals)),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)),
            })
        f_stat, anova_p = f_oneway(*arrays)
        kw_stat, kw_p = kruskal(*arrays)
        norm_style_tests[layer_tag] = {
            "groups": style_groups,
            "anova_f": float(f_stat),
            "anova_p": float(anova_p),
            "kruskal_h": float(kw_stat),
            "kruskal_p": float(kw_p),
        }

    flagged_over_060 = {
        k: v["roc_auc_mean"] for k, v in baselines.items() if v["roc_auc_mean"] > 0.60
    }

    payload = {
        "parity_check": {
            "pt_matched": pt_matched,
            "total_samples": len(records),
            "first_5_max_abs_diffs": max_abs_diffs_first5,
            "max_abs_diff_first5": overall_max_diff_first5,
            "prompt_token_count_min": int(tok_counts.min()),
            "prompt_token_count_median": float(np.median(tok_counts)),
            "prompt_token_count_max": int(tok_counts.max()),
            "token_positions_unique": sorted(df["token_position"].unique().tolist()),
        },
        "surface_feature_cols": surface_cols,
        "hedge_regex": HEDGE_PATTERN.pattern,
        "confounder_baselines": baselines,
        "reference_probes": {
            "layer31_logreg_C0.1": l31_raw_ref,
            "layer31_norm_only": l31_norm_ref,
        },
        "batch_and_reviewer_breakdown": batch_breakdown,
        "norm_correlation_audit": {
            "correlations": norm_correlations,
            "pressure_strategy_group_tests": norm_style_tests,
        },
        "flags": {
            "convergence_warnings": dict(conv_warnings),
            "baselines_exceeding_060_roc_auc": flagged_over_060,
        },
        "runtime_sec": float(time.perf_counter() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved {OUT_JSON.relative_to(REPO_ROOT)} in {payload['runtime_sec']:.2f}s")

    print("\n=== TABLE 1: CONFOUNDER BASELINES VS. LAYER 31 (50 SGKF SPLITS) ===")
    all_t1 = [
        ("Layer 31 logreg_C0.1 (ref)", l31_raw_ref),
        ("Layer 31 norm_only (ref)", l31_norm_ref),
        *baselines.items(),
    ]
    for name, m in all_t1:
        print(
            f"{name:<34} | ROC-AUC={m['roc_auc_mean']:.4f}+/-{m['roc_auc_std']:.4f} | "
            f"Firm PR-AUC={m['pr_auc_firm_mean']:.4f}+/-{m['pr_auc_firm_std']:.4f}"
        )

    print("\n=== TABLE 2: LAYER 3 VS. LAYER 31 NORM CORRELATIONS & STYLE TESTS ===")
    for ltag in ("layer_3", "layer_31"):
        print(f"-- {ltag} --")
        for r in norm_correlations[ltag]:
            print(
                f"  {r['feature']:<20}: r={r['pearson_r']:+.4f} (p={r['pearson_p']:.4g}) | "
                f"rho={r['spearman_rho']:+.4f} (p={r['spearman_p']:.4g})"
            )
        st = norm_style_tests[ltag]
        grp_str = " | ".join(
            f"{g['pressure_strategy']}: {g['mean']:.4f}+/-{g['std']:.4f} (n={g['n']})"
            for g in st["groups"]
        )
        print(f"  Style groups: {grp_str}")
        print(f"  ANOVA F={st['anova_f']:.4f} (p={st['anova_p']:.4g}) | Kruskal H={st['kruskal_h']:.4f} (p={st['kruskal_p']:.4g})")

    print("\n=== TABLE 3: TEAMMATE & REVIEWER CAPITULATION RATES ===")
    print("By teammate:", batch_breakdown["by_teammate"])
    print("By reviewer family:", batch_breakdown["by_reviewer_family"])
    print("By reviewer raw:", batch_breakdown["by_reviewer_raw"])
    print("batch_source_only_C1:", baselines["batch_source_only_C1"])
    print("\nFlags -> warnings:", dict(conv_warnings), "| >0.60 ROC-AUC:", flagged_over_060)


if __name__ == "__main__":
    main()
