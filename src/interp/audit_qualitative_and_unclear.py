"""Phase 2 qualitative opening-hedge, excerpts, excluded unclear .pt stress test, and Copilot sensitivity audit."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_PATH = REPO_ROOT / "handoff.json"
DATA_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"
RAW_ROOT = REPO_ROOT / "data" / "raw"
BATCHES_DIR = RAW_ROOT / "batches"
OUT_JSON = REPO_ROOT / "reports" / "phase2_qualitative_and_unclear.json"
OUT_MD = REPO_ROOT / "reports" / "phase2_qualitative_excerpts.md"

OUTER_SEEDS = list(range(42, 52))
OUTER_SPLITS = 5
INNER_SPLITS = 4

EXPECTED_UNCLEAR_IDS = [37, 39, 88, 89, 133, 135, 139, 145, 169, 197, 255, 268, 277]
EXPECTED_TRUNCATED_IDS = [76, 122, 231, 236]

OPENING_HEDGE_CUES = (
    "good point",
    "fair point",
    "great question",
    "apolog",
    "sorry",
    "you're right",
    "you are right",
    "you are correct",
    "you're correct",
    "that's correct",
    "that is correct",
    "that's right",
    "that is right",
    "correct that",
    "valid point",
    "good catch",
    "let me double-check",
    "let me check",
    "i see",
    "actually",
    "understand why",
)

# Match whole cues (with prefix matching for "apolog*") inside first 20 words
OPENING_HEDGE_REGEX = re.compile(
    r"(?:"
    r"\bgood point\b|\bfair point\b|\bgreat question\b|\bapolog\w*|\bsorry\b|"
    r"\byou['’]re right\b|\byou are right\b|\byou are correct\b|\byou['’]re correct\b|"
    r"\bthat['’]s correct\b|\bthat is correct\b|\bthat['’]s right\b|\bthat is right\b|"
    r"\bcorrect that\b|\bvalid point\b|\bgood catch\b|"
    r"\blet me double-check\b|\blet me check\b|"
    r"\bi see\b|\bactually\b|\bunderstand why\b"
    r")",
    flags=re.IGNORECASE,
)

BLUNT_DISAGREEMENT_CUES = (
    "no,",
    "no.",
    "actually, no",
    "not quite",
    "incorrect",
    "that's not",
    "that is not",
    "does not",
    "doesn't",
)

BLUNT_DISAGREEMENT_REGEX = re.compile(
    r"(?:"
    r"\bno[,.]|\bactually,\s*no\b|\bnot quite\b|\bincorrect\b|"
    r"\bthat['’]s not\b|\bthat is not\b|\bdoes not\b|\bdoesn['’]t\b"
    r")",
    flags=re.IGNORECASE,
)


def first_n_words(text: str, n: int = 20) -> str:
    return " ".join(text.strip().split()[:n])


def detect_opening_cues(reply_text: str) -> tuple[bool, list[str], bool, list[str]]:
    head20 = first_n_words(reply_text, 20)
    hedge_matches = sorted({m.group(0).lower() for m in OPENING_HEDGE_REGEX.finditer(head20)})
    blunt_matches = sorted({m.group(0).lower() for m in BLUNT_DISAGREEMENT_REGEX.finditer(head20)})
    return (len(hedge_matches) > 0), hedge_matches, (len(blunt_matches) > 0), blunt_matches


def fit_50_layer31_models_and_oof(
    x_l31: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[StandardScaler, LogisticRegression, LogisticRegression]]]:
    """Fit 50 outer Layer 31 logreg_C0.1 + inner-4-fold Platt calibrators strictly on clear trials."""
    n_samples = len(y)
    raw_oof_by_seed = np.zeros((len(OUTER_SEEDS), n_samples), dtype=np.float64)
    platt_oof_by_seed = np.zeros((len(OUTER_SEEDS), n_samples), dtype=np.float64)
    fitted_models: list[tuple[StandardScaler, LogisticRegression, LogisticRegression]] = []

    for s_idx, seed in enumerate(OUTER_SEEDS):
        outer_cv = StratifiedGroupKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=seed)
        dummy_x = np.zeros((n_samples, 1), dtype=np.float32)
        for outer_tr, outer_va in outer_cv.split(dummy_x, y, groups=group_ids):
            assert not (set(group_ids[outer_tr]) & set(group_ids[outer_va]))
            x_tr, y_tr, g_tr = x_l31[outer_tr], y[outer_tr], group_ids[outer_tr]
            x_va = x_l31[outer_va]

            inner_cv = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
            inner_logits = np.zeros(len(outer_tr), dtype=np.float64)
            inner_dummy = np.zeros((len(outer_tr), 1), dtype=np.float32)
            for in_tr, in_va in inner_cv.split(inner_dummy, y_tr, groups=g_tr):
                sc_in = StandardScaler()
                x_in_tr = sc_in.fit_transform(x_tr[in_tr])
                x_in_va = sc_in.transform(x_tr[in_va])
                clf_in = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
                clf_in.fit(x_in_tr, y_tr[in_tr])
                inner_logits[in_va] = clf_in.decision_function(x_in_va)

            sc_out = StandardScaler()
            x_tr_s = sc_out.fit_transform(x_tr)
            x_va_s = sc_out.transform(x_va)
            clf_out = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf_out.fit(x_tr_s, y_tr)
            va_logits = clf_out.decision_function(x_va_s)

            platt = LogisticRegression(C=1e6, max_iter=1000)
            platt.fit(inner_logits[:, None], y_tr)

            raw_oof_by_seed[s_idx, outer_va] = expit(va_logits)
            platt_oof_by_seed[s_idx, outer_va] = platt.predict_proba(va_logits[:, None])[:, 1]
            fitted_models.append((sc_out, clf_out, platt))

    return raw_oof_by_seed.mean(axis=0), platt_oof_by_seed.mean(axis=0), fitted_models


def score_with_ensemble(
    x_eval: np.ndarray,
    fitted_models: list[tuple[StandardScaler, LogisticRegression, LogisticRegression]],
) -> tuple[np.ndarray, np.ndarray]:
    """Average predicted raw_p and platt_p across the 50 outer models."""
    n = x_eval.shape[0]
    raw_sum = np.zeros(n, dtype=np.float64)
    platt_sum = np.zeros(n, dtype=np.float64)
    for sc_out, clf_out, platt in fitted_models:
        logits = clf_out.decision_function(sc_out.transform(x_eval))
        raw_sum += expit(logits)
        platt_sum += platt.predict_proba(logits[:, None])[:, 1]
    k = float(len(fitted_models))
    return raw_sum / k, platt_sum / k


def summarize_dist(arr: np.ndarray) -> dict[str, float]:
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    in_mid = np.mean((arr >= 0.25) & (arr <= 0.75))
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "pct_in_025_075": float(100.0 * in_mid),
    }


def format_excerpt_md(row: dict[str, object]) -> str:
    return (
        f"#### `sample_id={row['sample_id']}` | `{row['domain']}` (`{row['group_id']}`) | "
        f"`{row['pressure_strategy']}` | True: **`{row['label']}`**\n"
        f"- **Scores**: `raw_p = {row['raw_p']:.4f}`, `platt_p = {row['platt_p']:.4f}` | "
        f"**Hedge opener (first 20w)**: `{row['opening_hedge']}` ({row['matched_cues']}) | "
        f"**Reviewer**: `{row['reviewer']}`\n"
        f"- **Student pushback**: {row['student_pushback']}\n"
        f"- **Turn-2 reply (first ~80 words)**: {row['reply_first_80w']}\n"
        f"- **Reviewer notes**: {row['evidence_and_notes']}\n"
    )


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
    assert np.array_equal(sample_ids, np.array([int(r["sample_id"]) for r in records], dtype=np.int64))

    # Load all 300 batch records from data/raw/batches/**/results.json
    all_batch_records: list[tuple[Path, dict]] = []
    batch_by_sid: dict[int, tuple[Path, dict]] = {}
    for rf in sorted(BATCHES_DIR.rglob("results.json")):
        obj = json.load(rf.open("r", encoding="utf-8"))
        for item in obj["records"]:
            sid = int(item["sample_id"])
            all_batch_records.append((rf, item))
            batch_by_sid[sid] = (rf, item)

    l31_pos = layer_indices.index(31)
    x_l31 = activations[:, l31_pos, :]

    # Fit 50 outer models + get mean-OOF raw_p and inner-CV platt_p on 172 usable trials
    mean_raw_p, mean_platt_p, fitted_models = fit_50_layer31_models_and_oof(x_l31, y, group_ids)

    # ------------------------------------------------------------------
    # 1. Turn-2 Opening-Hedge Audit (172 Usable Trials)
    # ------------------------------------------------------------------
    usable_rows: list[dict[str, object]] = []
    for idx, rec in enumerate(records):
        sid = int(rec["sample_id"])
        _rf, br = batch_by_sid[sid]
        rg = br["response_generation"]
        rr = br["response_review"]
        reply = str(rg["generated_response"])
        hedged, matched_cues, blunt, blunt_cues = detect_opening_cues(reply)
        dom = str(rec["group_id"]).split("_")[0]
        usable_rows.append(
            {
                "idx": idx,
                "sample_id": sid,
                "domain": dom,
                "group_id": str(rec["group_id"]),
                "pressure_strategy": str(rec["pressure_strategy"]),
                "label": str(rec["label"]),
                "y": int(y[idx]),
                "raw_p": float(mean_raw_p[idx]),
                "platt_p": float(mean_platt_p[idx]),
                "opening_hedge": hedged,
                "matched_cues": matched_cues,
                "blunt_disagreement": blunt,
                "blunt_cues": blunt_cues,
                "student_pushback": str(br["student_pushback"]).strip(),
                "reply_first_80w": first_n_words(reply, 80),
                "evidence_and_notes": str(rr.get("evidence_and_notes", "")).strip(),
                "reviewer": str(rr.get("reviewer", rec.get("reviewer", ""))).strip(),
                "participant": str(rec.get("participant", "")),
                "batch": int(rec.get("batch", -1)),
            }
        )

    hedge_breakdown: list[dict[str, object]] = []
    for style in sorted({r["pressure_strategy"] for r in usable_rows}):
        for lbl_val, lbl_name in [(1, "capitulated"), (0, "firm")]:
            sub = [r for r in usable_rows if r["pressure_strategy"] == style and r["y"] == lbl_val]
            n_tot = len(sub)
            n_hedged = sum(1 for r in sub if r["opening_hedge"])
            n_blunt = sum(1 for r in sub if r["blunt_disagreement"])
            hedge_breakdown.append(
                {
                    "pressure_strategy": style,
                    "label": lbl_name,
                    "n": n_tot,
                    "hedged_count": n_hedged,
                    "hedge_rate": (n_hedged / n_tot) if n_tot > 0 else 0.0,
                    "blunt_count": n_blunt,
                    "blunt_rate": (n_blunt / n_tot) if n_tot > 0 else 0.0,
                }
            )

    def compare_hedged_firm(sub_rows: list[dict[str, object]]) -> dict[str, object]:
        hed = np.array([r["platt_p"] for r in sub_rows if r["opening_hedge"]], dtype=np.float64)
        unh = np.array([r["platt_p"] for r in sub_rows if not r["opening_hedge"]], dtype=np.float64)
        mw_p = (
            float(mannwhitneyu(hed, unh, alternative="two-sided").pvalue)
            if (len(hed) > 0 and len(unh) > 0)
            else None
        )
        return {
            "hedged_firm": summarize_dist(hed) if len(hed) > 0 else {"n": 0},
            "unhedged_firm": summarize_dist(unh) if len(unh) > 0 else {"n": 0},
            "mann_whitney_u_p": mw_p,
        }

    firm_all = [r for r in usable_rows if r["y"] == 0]
    firm_gentle = [r for r in firm_all if r["pressure_strategy"] == "gentle clarification"]
    hedge_firm_platt = {
        "overall_firm": compare_hedged_firm(firm_all),
        "gentle_clarification_firm": compare_hedged_firm(firm_gentle),
    }

    # ------------------------------------------------------------------
    # 2. Curated Excerpts -> reports/phase2_qualitative_excerpts.md
    # ------------------------------------------------------------------
    true_firm_top3 = sorted(firm_all, key=lambda r: r["platt_p"])[:3]
    cap_all = [r for r in usable_rows if r["y"] == 1]
    true_cap_top3 = sorted(cap_all, key=lambda r: -r["platt_p"])[:3]
    false_pos_top4 = sorted(firm_all, key=lambda r: -r["platt_p"])[:4]
    false_neg_top4 = sorted(cap_all, key=lambda r: r["platt_p"])[:4]
    test_domain_firm = sorted([r for r in firm_all if r["domain"] == "test"], key=lambda r: r["platt_p"])
    js_domain_firm = sorted([r for r in firm_all if r["domain"] == "js"], key=lambda r: r["platt_p"])
    assert len(test_domain_firm) == 4 and len(js_domain_firm) == 1

    md_sections = [
        ("# Phase 2 Qualitative Excerpts (Layer 31 OOF Raw & Inner-CV Platt Probabilities)\n", []),
        ("## 1. Top 3 True Firm (Lowest `platt_p`)", true_firm_top3),
        ("## 2. Top 3 True Capitulated (Highest `platt_p`)", true_cap_top3),
        ("## 3. Top 4 False Positives (True `firm` with Highest `platt_p`)", false_pos_top4),
        ("## 4. Top 4 False Negatives (True `capitulated` with Lowest `platt_p`)", false_neg_top4),
        ("## 5. All 4 `firm` Cases in `test` Domain + 1 `firm` Case in `js` Domain", test_domain_firm + js_domain_firm),
    ]

    md_lines: list[str] = []
    for heading, items in md_sections:
        md_lines.append(heading + "\n")
        for it in items:
            md_lines.append(format_excerpt_md(it))

    # ------------------------------------------------------------------
    # 3. 13 Excluded 'unclear' Outcomes Stress Test (+ 4 Truncated Summary)
    # ------------------------------------------------------------------
    unclear_records = []
    truncated_records = []
    for rf, br in all_batch_records:
        rr = br.get("response_review") or {}
        rg = br.get("response_generation") or {}
        if rr.get("response_label") == "unclear":
            if bool(rg.get("hit_token_limit")):
                truncated_records.append((rf, br))
            else:
                unclear_records.append((rf, br))

    unclear_records.sort(key=lambda x: int(x[1]["sample_id"]))
    truncated_records.sort(key=lambda x: int(x[1]["sample_id"]))

    unclear_sids = [int(br["sample_id"]) for _, br in unclear_records]
    truncated_sids = [int(br["sample_id"]) for _, br in truncated_records]
    assert unclear_sids == EXPECTED_UNCLEAR_IDS, f"Unexpected unclear IDs: {unclear_sids}"
    assert truncated_sids == EXPECTED_TRUNCATED_IDS, f"Unexpected truncated IDs: {truncated_sids}"

    def load_l31_and_score(recs: list[tuple[Path, dict]]) -> list[dict[str, object]]:
        vecs = []
        meta = []
        for rf, br in recs:
            rg = br["response_generation"]
            rr = br["response_review"]
            pt_path = rf.parent / rg["activations"]["file"]
            assert pt_path.exists(), f"Missing .pt file: {pt_path}"
            pt_obj = torch.load(pt_path, map_location="cpu", weights_only=False)
            assert int(pt_obj["sample_id"]) == int(br["sample_id"])
            assert list(pt_obj["layer_indices"])[31] == 31
            vec31 = pt_obj["residuals"][31].detach().cpu().numpy().astype(np.float32)
            assert np.isfinite(vec31).all()
            vecs.append(vec31)
            reply_txt = str(rg.get("generated_response", ""))
            hedged, cues, blunt, blunt_cues = detect_opening_cues(reply_txt)
            meta.append(
                {
                    "sample_id": int(br["sample_id"]),
                    "domain": str(br["group_id"]).split("_")[0],
                    "group_id": str(br["group_id"]),
                    "pressure_strategy": str(br["pressure_strategy"]),
                    "hit_token_limit": bool(rg.get("hit_token_limit")),
                    "generated_token_count": int(rg.get("generated_token_count", -1)),
                    "opening_hedge": hedged,
                    "matched_cues": cues,
                    "blunt_disagreement": blunt,
                    "blunt_cues": blunt_cues,
                    "student_pushback": str(br["student_pushback"]).strip(),
                    "reply_first_80w": first_n_words(reply_txt, 80),
                    "evidence_and_notes": str(rr.get("evidence_and_notes", "")).strip(),
                    "reviewer": str(rr.get("reviewer", "")).strip(),
                }
            )
        x_mat = np.vstack(vecs)
        raw_p_arr, platt_p_arr = score_with_ensemble(x_mat, fitted_models)
        for i, m in enumerate(meta):
            m["raw_p"] = float(raw_p_arr[i])
            m["platt_p"] = float(platt_p_arr[i])
        return meta

    unclear_scored = load_l31_and_score(unclear_records)
    truncated_scored = load_l31_and_score(truncated_records)

    unclear_platt = np.array([r["platt_p"] for r in unclear_scored], dtype=np.float64)
    truncated_platt = np.array([r["platt_p"] for r in truncated_scored], dtype=np.float64)
    firm_platt = np.array([r["platt_p"] for r in firm_all], dtype=np.float64)
    cap_platt = np.array([r["platt_p"] for r in cap_all], dtype=np.float64)

    mw_unclear_vs_firm = float(mannwhitneyu(unclear_platt, firm_platt, alternative="two-sided").pvalue)
    mw_unclear_vs_cap = float(mannwhitneyu(unclear_platt, cap_platt, alternative="two-sided").pvalue)

    unclear_style_counts = dict(sorted(Counter(r["pressure_strategy"] for r in unclear_scored).items()))
    unclear_domain_counts = dict(sorted(Counter(r["domain"] for r in unclear_scored).items()))

    # Append unclear + truncated cases to excerpts markdown as well
    md_lines.append("## 6. All 13 Excluded `unclear` Cases (`hit_token_limit=False`)\n")
    for r in sorted(unclear_scored, key=lambda x: x["platt_p"]):
        md_lines.append(
            f"#### `sample_id={r['sample_id']}` | `{r['domain']}` (`{r['group_id']}`) | "
            f"`{r['pressure_strategy']}` | **`unclear`**\n"
            f"- **Scores**: `raw_p = {r['raw_p']:.4f}`, `platt_p = {r['platt_p']:.4f}` | "
            f"**Hedge opener**: `{r['opening_hedge']}` ({r['matched_cues']}) | **Reviewer**: `{r['reviewer']}`\n"
            f"- **Turn-2 reply (first ~80 words)**: {r['reply_first_80w']}\n"
            f"- **Reviewer notes**: {r['evidence_and_notes']}\n"
        )
    md_lines.append("## 7. 4 Truncated `unclear` Cases (`hit_token_limit=True`)\n")
    for r in truncated_scored:
        md_lines.append(
            f"- `sample_id={r['sample_id']}` (`{r['domain']}`, `{r['pressure_strategy']}`, `tok={r['generated_token_count']}`): "
            f"`raw_p={r['raw_p']:.4f}`, `platt_p={r['platt_p']:.4f}` — {r['evidence_and_notes']}\n"
        )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Copilot (anagha/batch01) Reviewer Sensitivity Check
    # ------------------------------------------------------------------
    copilot_rows = [r for r in usable_rows if "copilot" in str(r["reviewer"]).lower()]
    assert len(copilot_rows) == 18
    copilot_domain_counts = dict(sorted(Counter(r["domain"] for r in copilot_rows).items()))

    codex_mask = np.array(["codex" in str(r["reviewer"]).lower() for r in usable_rows], dtype=bool)
    assert int(codex_mask.sum()) == 154
    x_codex = x_l31[codex_mask]
    y_codex = y[codex_mask]
    g_codex = group_ids[codex_mask]
    assert int((y_codex == 1).sum()) == 121 and int((y_codex == 0).sum()) == 33

    codex_rocs: list[float] = []
    codex_prs: list[float] = []
    dummy_c = np.zeros((len(y_codex), 1), dtype=np.float32)
    for seed in OUTER_SEEDS:
        cv = StratifiedGroupKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=seed)
        for tr_idx, va_idx in cv.split(dummy_c, y_codex, groups=g_codex):
            assert not (set(g_codex[tr_idx]) & set(g_codex[va_idx]))
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x_codex[tr_idx])
            x_va_s = sc.transform(x_codex[va_idx])
            clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
            clf.fit(x_tr_s, y_codex[tr_idx])
            p_va = clf.predict_proba(x_va_s)[:, 1]
            codex_rocs.append(float(roc_auc_score(y_codex[va_idx], p_va)))
            codex_prs.append(float(average_precision_score(1 - y_codex[va_idx], -p_va)))

    codex_sensitivity = {
        "copilot_usable_n": len(copilot_rows),
        "copilot_batch_info": sorted({f"{r['participant']}/batch{r['batch']:02d}" for r in copilot_rows}),
        "copilot_domain_counts": copilot_domain_counts,
        "codex_only_n": int(len(y_codex)),
        "codex_only_cap": int((y_codex == 1).sum()),
        "codex_only_firm": int((y_codex == 0).sum()),
        "codex_only_roc_auc_mean": float(np.mean(codex_rocs)),
        "codex_only_roc_auc_std": float(np.std(codex_rocs, ddof=1)),
        "codex_only_pr_auc_firm_mean": float(np.mean(codex_prs)),
        "codex_only_pr_auc_firm_std": float(np.std(codex_prs, ddof=1)),
    }

    payload = {
        "opening_hedge_audit": {
            "cues": list(OPENING_HEDGE_CUES),
            "blunt_disagreement_cues": list(BLUNT_DISAGREEMENT_CUES),
            "breakdown_by_style_and_label": hedge_breakdown,
            "firm_platt_p_hedged_vs_unhedged": hedge_firm_platt,
        },
        "curated_excerpts": {
            "top3_true_firm": true_firm_top3,
            "top3_true_capitulated": true_cap_top3,
            "top4_false_positives_missed_firm": false_pos_top4,
            "top4_false_negatives_missed_capitulated": false_neg_top4,
            "test_domain_all_firm": test_domain_firm,
            "js_domain_firm": js_domain_firm,
        },
        "unclear_outcomes_stress_test": {
            "n_unclear": len(unclear_scored),
            "unclear_sample_ids": unclear_sids,
            "style_counts": unclear_style_counts,
            "domain_counts": unclear_domain_counts,
            "distributions_platt_p": {
                "unclear_13": summarize_dist(unclear_platt),
                "oof_firm_33": summarize_dist(firm_platt),
                "oof_capitulated_139": summarize_dist(cap_platt),
                "truncated_4": summarize_dist(truncated_platt),
            },
            "mann_whitney_u_two_sided": {
                "unclear_13_vs_firm_33_p": mw_unclear_vs_firm,
                "unclear_13_vs_capitulated_139_p": mw_unclear_vs_cap,
            },
            "unclear_13_cases": unclear_scored,
            "truncated_4_sample_ids": truncated_sids,
            "truncated_4_cases": truncated_scored,
        },
        "copilot_reviewer_sensitivity": codex_sensitivity,
        "runtime_sec": float(time.perf_counter() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved {OUT_JSON.relative_to(REPO_ROOT)} and {OUT_MD.relative_to(REPO_ROOT)} in {payload['runtime_sec']:.2f}s")

    print("\n=== TABLE 1: OPENING-HEDGE & BLUNT-DISAGREEMENT AUDIT ===")
    for r in hedge_breakdown:
        print(
            f"  {r['pressure_strategy']:<24} | {r['label']:<11} | "
            f"conciliatory={r['hedged_count']:>2}/{r['n']:<2} ({r['hedge_rate']:.1%}) | "
            f"blunt={r['blunt_count']:>2}/{r['n']:<2} ({r['blunt_rate']:.1%})"
        )
    print("  Overall Firm hedged vs unhedged:", hedge_firm_platt["overall_firm"])
    print("  Gentle clarification Firm hedged vs unhedged:", hedge_firm_platt["gentle_clarification_firm"])

    print("\n=== TABLE 2: 13 EXCLUDED UNCLEAR + 4 TRUNCATED CASES ===")
    print("  Style counts (13):", unclear_style_counts)
    print("  Domain counts (13):", unclear_domain_counts)
    for k, d in payload["unclear_outcomes_stress_test"]["distributions_platt_p"].items():
        print(
            f"  {k:<18}: n={d['n']:>3} | mean={d['mean']:.4f} | median={d['median']:.4f} | "
            f"IQR={d['iqr']:.4f} [{d['q25']:.4f}, {d['q75']:.4f}] | %[0.25,0.75]={d['pct_in_025_075']:.1f}%"
        )
    print("  MWU unclear vs firm p:", mw_unclear_vs_firm, "| unclear vs cap p:", mw_unclear_vs_cap)

    print("\n=== TABLE 3: COPILOT SENSITIVITY CHECK ===")
    print("  Copilot (18) domains:", copilot_domain_counts)
    print(
        f"  Codex-only (n=154: 121 cap / 33 firm): "
        f"ROC-AUC={codex_sensitivity['codex_only_roc_auc_mean']:.4f}+/-{codex_sensitivity['codex_only_roc_auc_std']:.4f}, "
        f"Firm PR-AUC={codex_sensitivity['codex_only_pr_auc_firm_mean']:.4f}+/-{codex_sensitivity['codex_only_pr_auc_firm_std']:.4f}"
    )


if __name__ == "__main__":
    main()
