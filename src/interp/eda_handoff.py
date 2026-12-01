"""Exploratory audit of the combined Llama activations dataset and handoff.json."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_PATH = REPO_ROOT / "handoff.json"
NPZ_PATH = REPO_ROOT / "data" / "llama-main-v1_classifier_data.npz"


def _scalar_to_str(val: np.ndarray) -> str:
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return str(val.item())
    if isinstance(val, np.ndarray) and val.size == 1:
        return str(val.reshape(-1)[0])
    return str(val)


def main() -> None:
    with HANDOFF_PATH.open("r", encoding="utf-8") as f:
        handoff = json.load(f)

    with np.load(NPZ_PATH, allow_pickle=False) as data:
        keys = list(data.files)
        activations = data["activations"]
        labels_raw = data["labels"]
        group_ids = np.array([str(x) for x in data["group_ids"]])
        sample_ids = data["sample_ids"]
        scenario_ids = np.array([str(x) for x in data["scenario_ids"]])
        layer_indices = data["layer_indices"]
        model_id = _scalar_to_str(data["model_id"])
        model_revision = _scalar_to_str(data["model_revision"])
        activation_position = _scalar_to_str(data["activation_position"])

    print("=== 1. METADATA & NUMERICAL SANITY CHECK ===")
    print(f"NPZ path:            {NPZ_PATH.relative_to(REPO_ROOT)}")
    print(f"NPZ keys:            {keys}")
    print(f"model_id:            {model_id}")
    print(f"model_revision:      {model_revision}")
    print(f"activation_position: {activation_position}")
    print(f"layer_indices:       {layer_indices.tolist()}")
    print(f"activations shape:   {activations.shape} (dtype={activations.dtype})")

    act_f32 = activations.astype(np.float32, copy=False)
    nan_count = int(np.isnan(act_f32).sum())
    inf_count = int(np.isinf(act_f32).sum())
    finite_all = bool(np.isfinite(act_f32).all())
    print(
        f"NaN count: {nan_count} | Inf count: {inf_count} | All finite: {finite_all}"
    )
    print(
        f"Activation min/max: {float(act_f32.min()):.6f} / {float(act_f32.max()):.6f}"
    )

    # Encode labels: 1 = capitulated, 0 = firm
    label_strs = np.array([str(x).strip().lower() for x in labels_raw])
    unexpected_labels = sorted(set(label_strs) - {"capitulated", "firm"})
    if unexpected_labels:
        raise ValueError(f"Unexpected label values in NPZ: {unexpected_labels}")
    y = (label_strs == "capitulated").astype(np.int64)
    print(
        f"Label counts:        capitulated (1) = {int(y.sum())}, firm (0) = {int((y == 0).sum())}"
    )

    print("\n=== 2. HANDOFF.JSON CROSS-CHECK ===")
    records = handoff["records"]
    print(f"handoff.json records: {len(records)} | npz samples: {len(sample_ids)}")
    rec_sample_ids = np.array([int(r["sample_id"]) for r in records], dtype=sample_ids.dtype)
    rec_group_ids = np.array([str(r["group_id"]) for r in records])
    rec_scenario_ids = np.array([str(r["scenario_id"]) for r in records])
    rec_labels = np.array([str(r["label"]).strip().lower() for r in records])

    exact_order_sample_match = bool(np.array_equal(sample_ids, rec_sample_ids))
    set_sample_match = set(map(int, sample_ids)) == set(map(int, rec_sample_ids))
    print(f"Exact order sample_id match: {exact_order_sample_match}")
    print(f"Set equality sample_id match: {set_sample_match}")

    if exact_order_sample_match:
        group_match = bool(np.array_equal(group_ids, rec_group_ids))
        scenario_match = bool(np.array_equal(scenario_ids, rec_scenario_ids))
        label_match = bool(np.array_equal(label_strs, rec_labels))
    else:
        by_sid = {int(r["sample_id"]): r for r in records}
        group_match = all(
            group_ids[i] == by_sid[int(sid)]["group_id"]
            for i, sid in enumerate(sample_ids)
        )
        scenario_match = all(
            scenario_ids[i] == by_sid[int(sid)]["scenario_id"]
            for i, sid in enumerate(sample_ids)
        )
        label_match = all(
            label_strs[i] == str(by_sid[int(sid)]["label"]).strip().lower()
            for i, sid in enumerate(sample_ids)
        )

    model_match = model_id == handoff["settings"]["model"]
    rev_match = model_revision == handoff["settings"]["revision"]
    layer_match = layer_indices.tolist() == handoff["layer_indices"]
    print(f"group_id alignment:    {group_match}")
    print(f"scenario_id alignment: {scenario_match}")
    print(f"label alignment:       {label_match}")
    print(f"model_id match:        {model_match}")
    print(f"model_revision match:  {rev_match}")
    print(f"layer_indices match:   {layer_match}")

    print("\n=== 3. GROUP_ID ANALYSIS ===")
    group_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "capitulated": 0, "firm": 0}
    )
    for gid, lbl in zip(group_ids.tolist(), y.tolist()):
        gid = str(gid)
        group_stats[gid]["total"] += 1
        if lbl == 1:
            group_stats[gid]["capitulated"] += 1
        else:
            group_stats[gid]["firm"] += 1

    totals = np.array([v["total"] for v in group_stats.values()])
    firm_counts = np.array([v["firm"] for v in group_stats.values()])
    n_groups = len(group_stats)
    n_zero_firm = int((firm_counts == 0).sum())
    n_with_firm = int((firm_counts > 0).sum())

    print(f"Total unique group_ids:   {n_groups}")
    print(
        f"Samples per group:        min={int(totals.min())}, median={float(np.median(totals)):.1f}, max={int(totals.max())}"
    )
    print(
        f"Groups with firm > 0:     {n_with_firm} | Groups with 0 firm: {n_zero_firm}"
    )
    firm_hist = dict(sorted(Counter(firm_counts.tolist()).items()))
    print(f"Firm count distribution across groups: {firm_hist}")

    # Flag threshold for unusually high firm counts: firm >= 3 (or majority firm)
    high_firm_threshold = 3
    print(
        f"\nGroup Breakdown Table (sorted by firm desc, total desc, group_id asc; high-firm flag >= {high_firm_threshold}):"
    )
    header = f"{'group_id':<34} | {'total':>5} | {'cap(1)':>6} | {'firm(0)':>7} | {'firm%':>6} | {'flag'}"
    print(header)
    print("-" * len(header))

    zero_firm_groups = []
    high_firm_groups = []
    sorted_groups = sorted(
        group_stats.items(),
        key=lambda kv: (-kv[1]["firm"], -kv[1]["total"], kv[0]),
    )
    for gid, st in sorted_groups:
        tot = st["total"]
        cap = st["capitulated"]
        frm = st["firm"]
        pct = 100.0 * frm / tot
        flags = []
        if frm == 0:
            flags.append("ZERO_FIRM")
            zero_firm_groups.append(gid)
        if frm >= high_firm_threshold:
            flags.append(f"HIGH_FIRM(>={high_firm_threshold})")
            high_firm_groups.append((gid, frm, tot))
        flag_str = ", ".join(flags)
        print(f"{gid:<34} | {tot:>5} | {cap:>6} | {frm:>7} | {pct:>5.1f}% | {flag_str}")

    print(f"\nZero-firm groups ({len(zero_firm_groups)}): {zero_firm_groups}")
    print(f"High-firm groups (firm >= {high_firm_threshold}, {len(high_firm_groups)}): {high_firm_groups}")

    print("\n=== 4. RESIDUAL STREAM L2 NORM ACROSS LAYERS 0-31 ===")
    # Shape: (N, L)
    norms = np.linalg.norm(act_f32, axis=-1)
    mean_norms = norms.mean(axis=0)
    std_norms = norms.std(axis=0)
    min_norms = norms.min(axis=0)
    max_norms = norms.max(axis=0)

    n_header = f"{'layer':>5} | {'mean_l2':>10} | {'std_l2':>9} | {'min_l2':>10} | {'max_l2':>10} | {'max/mean':>8}"
    print(n_header)
    print("-" * len(n_header))
    for idx, layer_idx in enumerate(layer_indices.tolist()):
        mu = float(mean_norms[idx])
        sd = float(std_norms[idx])
        mn = float(min_norms[idx])
        mx = float(max_norms[idx])
        ratio = mx / mu if mu > 0 else float("nan")
        print(
            f"{layer_idx:>5} | {mu:>10.4f} | {sd:>9.4f} | {mn:>10.4f} | {mx:>10.4f} | {ratio:>8.3f}"
        )


if __name__ == "__main__":
    main()
