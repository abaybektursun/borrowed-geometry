"""Unified zero-KeyError CLI report inspector for CellGemma Forced Workspace (`CW1`)."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from studies.cellgemma_workspace.schema import SCHEMA_VERSION, read_jsonl_strict


def format_stage0_report(summary: dict[str, Any], shortcut_rows: list[dict[str, Any]] | None = None) -> str:
    if summary.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Schema mismatch: expected {SCHEMA_VERSION!r}, got {summary.get('schema_version')!r}"
        )
    ep = summary["euler_ple_half_rule"]
    es = summary["euler_stock_relp_no_ple"]
    sc = summary["shortcut_summary"]
    gf = summary["global_funnel_metrics"]
    rd = summary["readout_comparison"]
    kv_layers = summary["kv_boundary_layers"]

    pre_kv = [r for r in kv_layers if not r["is_kv_shared"]]
    post_kv = [r for r in kv_layers if r["is_kv_shared"]]

    lines = [
        f"=== CW1 Stage-0 Report ({summary['model_id']}, synthetic={summary['is_synthetic']}) ===",
        f"Created: {summary['created_utc']} | Device: {summary['device']} | Dtype: {summary['dtype']}",
        f"Topology: L={summary['num_layers']}, global={summary['num_global_layers']}, "
        f"kv_shared_start={summary['kv_shared_start']}, sliding_window={summary['sliding_window']}, "
        f"prompt_len={summary['prompt_token_len']}, gene_vocab={summary['n_gene_vocab_tokens']}",
        f"Overall Verdict: {summary['overall_verdict']}",
        "",
        "[1] PLE-RelP Joint Euler Conservation:",
        f"  PLE half_rule ({ep['dtype']}): rel_err={ep['rel_err']:.3e} | fwd_diff={ep['fwd_max_diff']:.3e} | "
        f"ple_share_l1={ep['ple_relevance_share_l1']:.3f} | passed={ep['passed']}",
        f"  Stock (no PLE, {es['dtype']}): rel_err={es['rel_err']:.3e} | fwd_diff={es['fwd_max_diff']:.3e} | "
        f"passed={es['passed']}",
        "",
        "[2] Hybrid Window & Cross-Layer KV-Sharing Boundary:",
        f"  Global funnel share (1 - slide^2/full^2): {gf['global_funnel_energy_share']:.4f} "
        f"(glob^2/full^2={gf['global_over_full_energy_ratio']:.4f}, cos_gs={gf['cos_global_sliding']:+.3f})",
        f"  Pre-KV-shared layers ({len(pre_kv)}):  max cross_pos={max((r['cross_pos_jac_frob'] for r in pre_kv), default=0.0):.3e}",
        f"  KV-shared layers ({len(post_kv)}):      max cross_pos={summary['kv_shared_max_cross_pos_frob']:.3e}",
        "",
        "[3] Drug-Name vs SMILES Shortcut Summary (5-way counterfactuals):",
        f"  Drugs tested: {int(sc['n_drugs'])}",
        f"  Mean DEG flip rate (swapped name):        {sc['mean_deg_flip_rate_swapped_name']:.3f}",
        f"  Mean Jaccard (neutral ID vs both):        {sc['mean_jaccard_neutral_id_vs_both']:.3f}",
        f"  Mean Jaccard (name-only vs both):         {sc['mean_jaccard_name_only_vs_both']:.3f}",
        f"  Mean Name/SMILES RelP (value-only):       {sc['mean_name_to_smiles_relp_ratio_value_only']:.3f}",
        f"  Mean Name/SMILES RelP (full-line):        {sc['mean_name_to_smiles_relp_ratio_full_line']:.3f}",
        f"  Mean PLE L1 relevance share:              {sc['mean_ple_relevance_share_l1']:.3f}",
        "",
        "[4] Sign-Slot Verification & Zero-AR Readout vs Stage-1 AR:",
        f"  Top-3 sign-slot tokens after <|turn>model\\n: {rd['sign_slot_top_tokens'][:3]}",
        f"  Prompts evaluated (n_ar_eval):            {rd['n_prompts']}",
        f"  Two-branch L41 readout:                   r@50={rd['two_branch_l41_recall_at_50']:.3f}, "
        f"rho={rd['two_branch_l41_mean_spearman']:.3f}",
        f"  Multi-layer global readout (L>=23):       r@50={rd['multilayer_global_recall_at_50']:.3f}, "
        f"rho={rd['multilayer_global_mean_spearman']:.3f}",
        f"  Unconditioned bare-Target strawman:       r@50={rd['unconditioned_bare_target_recall_at_50']:.3f}",
        f"  Latency: two-branch={rd['two_branch_latency_ms']:.1f} ms vs AR={rd['stage1_autoregressive_latency_ms']:.1f} ms",
        "",
        "[5] Gate Verdicts:",
    ]
    for g in summary["gates"]:
        lines.append(
            f"  [{g['status']:4s}] {g['gate_id']}: {g['metric_name']}={g['measured']:.4g} "
            f"(bounds=[{g['lower_bound']}, {g['upper_bound']}]) - {g['detail']}"
        )

    if shortcut_rows:
        lines.append("")
        lines.append("[6] Saved Counterfactual Samples (first 3):")
        for row in shortcut_rows[:3]:
            lines.append(
                f"  - {row['drug_name']} (swap={row['swapped_name']}, {row['dataset']}): "
                f"flip={row['deg_flip_rate_swapped_name']:.3f}, "
                f"val_ratio={row['name_to_smiles_relp_ratio_value_only']:.3f}, "
                f"top5_up_both={row['top5_up_both']}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a CW1 Stage-0 summary JSON artifact.")
    parser.add_argument("summary_json", type=pathlib.Path)
    args = parser.parse_args()

    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
    rows_path = args.summary_json.parent / "stage0_shortcut_rows.jsonl"
    rows = read_jsonl_strict(rows_path) if rows_path.exists() else None
    print(format_stage0_report(summary, rows))


if __name__ == "__main__":
    main()
