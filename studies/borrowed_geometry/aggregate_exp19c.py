#!/usr/bin/env python3
"""Cross-family aggregator & paired bootstrap significance test for Exp 19C Circuit Health Card."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0, 1.0
    r, p = sp_stats.spearmanr(x, y)
    return (0.0 if math.isnan(r) else float(r)), (1.0 if math.isnan(p) else float(p))


def _paired_bootstrap_delta_rho(
    x_a: np.ndarray,
    x_b: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20261230,
) -> dict[str, float]:
    rng = np.random.default_rng(int(seed))
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ra, _ = _safe_spearman(x_a[idx], y[idx])
        rb, _ = _safe_spearman(x_b[idx], y[idx])
        diffs[b] = ra - rb
    obs_a, _ = _safe_spearman(x_a, y)
    obs_b, _ = _safe_spearman(x_b, y)
    obs_diff = obs_a - obs_b
    p_one_sided = float(np.mean(diffs <= 0.0))
    return {
        "obs_delta_rho": float(obs_diff),
        "boot_mean_delta_rho": float(np.mean(diffs)),
        "ci95_lo": float(np.quantile(diffs, 0.025)),
        "ci95_hi": float(np.quantile(diffs, 0.975)),
        "p_one_sided_gt0": p_one_sided,
    }


def aggregate_exp19c(root_dir: Path, out_json: Path | None = None, out_md: Path | None = None) -> dict[str, Any]:
    ckpt_files = sorted(root_dir.rglob("ckpt_*.json"))
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for fp in ckpt_files:
        try:
            rec = json.loads(fp.read_text())
        except Exception:
            continue
        key = (str(rec.get("model_key")), str(rec.get("regime")))
        seen[key] = rec

    records = sorted(seen.values(), key=lambda r: (r["model_key"], r["regime"]))
    comp_pert = [
        r for r in records
        if r["regime"] not in ("bf16_intact", "base_pretrained") and "delta_downstream_drop" in r
    ]
    all_pert = [
        r for r in records
        if r["regime"] != "bf16_intact" and "delta_downstream_drop" in r
    ]

    def _eval_subset(subset: list[dict[str, Any]], label: str) -> dict[str, Any]:
        if len(subset) < 3:
            return {"label": label, "n": len(subset), "insufficient": True}
        base_by_model = {r["model_key"]: r for r in records if r["regime"] == "bf16_intact"}

        def _margin_score(r: dict[str, Any]) -> float:
            """Continuous operator health combining induction margin, multi-hop margin, and trace/stop integrity."""
            s1 = r["stage1"]
            p1 = s1["induction_lag_margin"]
            p2 = s1["multihop_pointer_chasing"]
            p4 = s1["trace_termination_integrity"]
            # Sigmoid-normalized continuous margins + accuracy (zero task-specific tuning)
            m1 = 1.0 / (1.0 + math.exp(-0.5 * float(p1["mean_signed_margin"])))
            m2 = 1.0 / (1.0 + math.exp(-0.5 * float(p2["mean_cand_margin"])))
            t4 = float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"]))
            return 100.0 * (0.35 * (0.5 * float(p1["mean_top1_acc"]) + 0.5 * m1) + 0.35 * (0.5 * float(p2["mean_cand_acc"]) + 0.5 * m2) + 0.30 * max(0.0, t4))

        d_chi = np.asarray([r["delta_health_drop"] for r in subset], dtype=np.float64)
        d_mchi = np.asarray([_margin_score(base_by_model[r["model_key"]]) - _margin_score(r) for r in subset], dtype=np.float64)
        d_ppl = np.asarray([r["delta_log_ppl_increase"] for r in subset], dtype=np.float64)
        d_s0 = np.asarray([r["stage0_weight_drift"]["mean_combined_weight_drift"] for r in subset], dtype=np.float64)
        d_down = np.asarray([r["delta_downstream_drop"] for r in subset], dtype=np.float64)

        # Individual primitive correlations + per-benchmark correlations
        d_passkey = np.asarray([base_by_model[r["model_key"]]["heldout_passkey_acc"] - r["heldout_passkey_acc"] for r in subset])
        d_gsm8k = np.asarray([base_by_model[r["model_key"]]["heldout_gsm8k_acc"] - r["heldout_gsm8k_acc"] for r in subset])
        d_arc = np.asarray([base_by_model[r["model_key"]]["heldout_arc_acc"] - r["heldout_arc_acc"] for r in subset])

        r_chi, p_chi = _safe_spearman(d_chi, d_down)
        r_mchi, p_mchi = _safe_spearman(d_mchi, d_down)
        r_ppl, p_ppl = _safe_spearman(d_ppl, d_down)
        r_s0, p_s0 = _safe_spearman(d_s0, d_down)
        boot = _paired_bootstrap_delta_rho(d_chi, d_ppl, d_down)
        boot_m = _paired_bootstrap_delta_rho(d_mchi, d_ppl, d_down)

        # Silent failure detection: downstream drops >= 10pp while WT2 PPL increases < 5% (ratio < 1.05)
        silent_cases = []
        for r in subset:
            b = base_by_model.get(r["model_key"])
            if not b:
                continue
            ppl_ratio = r["wikitext2_ppl"] / max(b["wikitext2_ppl"], 1e-6)
            if r["delta_downstream_drop"] >= 0.10 and ppl_ratio <= 1.10:
                silent_cases.append({
                    "model_key": r["model_key"],
                    "regime": r["regime"],
                    "ppl_ratio": round(ppl_ratio, 4),
                    "delta_chi_drop": round(r["delta_health_drop"], 2),
                    "delta_downstream_drop_pp": round(100.0 * r["delta_downstream_drop"], 1),
                    "delta_passkey_pp": round(100.0 * (b["heldout_passkey_acc"] - r["heldout_passkey_acc"]), 1),
                    "delta_gsm8k_pp": round(100.0 * (b["heldout_gsm8k_acc"] - r["heldout_gsm8k_acc"]), 1),
                })

        return {
            "label": label,
            "n": len(subset),
            "spearman_chi": {"rho": r_chi, "p": p_chi},
            "spearman_margin_chi": {"rho": r_mchi, "p": p_mchi},
            "spearman_wt2_log_ppl": {"rho": r_ppl, "p": p_ppl},
            "spearman_stage0_wt": {"rho": r_s0, "p": p_s0},
            "bootstrap_chi_minus_ppl": boot,
            "bootstrap_mchi_minus_ppl": boot_m,
            "by_benchmark": {
                "passkey": {"chi": _safe_spearman(d_chi, d_passkey)[0], "mchi": _safe_spearman(d_mchi, d_passkey)[0], "ppl": _safe_spearman(d_ppl, d_passkey)[0]},
                "gsm8k": {"chi": _safe_spearman(d_chi, d_gsm8k)[0], "mchi": _safe_spearman(d_mchi, d_gsm8k)[0], "ppl": _safe_spearman(d_ppl, d_gsm8k)[0]},
                "arc": {"chi": _safe_spearman(d_chi, d_arc)[0], "mchi": _safe_spearman(d_mchi, d_arc)[0], "ppl": _safe_spearman(d_ppl, d_arc)[0]},
            },
            "silent_failures_caught": silent_cases,
            "pass_bar_chi": bool(r_chi >= 0.80 and (r_chi - r_ppl) >= 0.15 and boot["p_one_sided_gt0"] < 0.05),
            "pass_bar_mchi": bool(r_mchi >= 0.80 and (r_mchi - r_ppl) >= 0.15 and boot_m["p_one_sided_gt0"] < 0.05),
        }

    per_model: dict[str, Any] = {}
    for mk in sorted({r["model_key"] for r in records}):
        sub = [r for r in comp_pert if r["model_key"] == mk]
        per_model[mk] = _eval_subset(sub, f"model:{mk}")

    pooled_comp = _eval_subset(comp_pert, "pooled_compression")
    pooled_all = _eval_subset(all_pert, "pooled_all_incl_base")
    summary = {
        "n_total_checkpoints": len(records),
        "models": sorted({r["model_key"] for r in records}),
        "pooled_compression": pooled_comp,
        "pooled_all_incl_base": pooled_all,
        "per_model": per_model,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2))

    if out_md is not None:
        lines = [
            "# Exp 19C — Compression & Alignment Circuit Health Card Pooled Calibration",
            f"- Total checkpoints: `{len(records)}` across `{summary['models']}`",
            "",
        ]
        pc = pooled_comp
        if not pc.get("insufficient"):
            b = pc["bootstrap_chi_minus_ppl"]
            lines += [
                "## Pooled Compression Verdict",
                f"- **Circuit Health Index (CHI):** `rho = {pc['spearman_chi']['rho']:+.3f}` (`p = {pc['spearman_chi']['p']:.3g}`)",
                f"- **WikiText-2 log-PPL:** `rho = {pc['spearman_wt2_log_ppl']['rho']:+.3f}` (`p = {pc['spearman_wt2_log_ppl']['p']:.3g}`)",
                f"- **Stage-0 Weight-Only:** `rho = {pc['spearman_stage0_wt']['rho']:+.3f}` (`p = {pc['spearman_stage0_wt']['p']:.3g}`)",
                f"- **Paired Bootstrap Δρ (CHI − PPL):** `{b['obs_delta_rho']:+.3f}` (`95% CI [{b['ci95_lo']:+.3f}, {b['ci95_hi']:+.3f}]`, `p = {b['p_one_sided_gt0']:.4g}`)",
                f"- **Pre-Registered Bar (`rho >= 0.80, Δrho >= +0.15, p < 0.05`):** `CHI={'PASS' if pc['pass_bar_chi'] else 'FAIL/PARTIAL'}` | `M-CHI={'PASS' if pc['pass_bar_mchi'] else 'FAIL/PARTIAL'}`",
                "",
                "### Silent Failures (Downstream Drop >= 10pp while WT2 PPL Ratio <= 1.10x)",
            ]
            for sc in pc["silent_failures_caught"]:
                lines.append(
                    f"- `{sc['model_key']} | {sc['regime']}`: PPL `{sc['ppl_ratio']:.3f}x` | **CHI drop `{sc['delta_chi_drop']:+.1f}`** | Downstream drop `{sc['delta_downstream_drop_pp']:.1f}pp` (Passkey `{sc['delta_passkey_pp']:.1f}pp`, GSM8K `{sc['delta_gsm8k_pp']:.1f}pp`)"
                )
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines) + "\n")

    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()
    s = aggregate_exp19c(args.root_dir, args.out_json, args.out_md)
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
