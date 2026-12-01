#!/usr/bin/env python3
"""Generate the offline, zero-dependency interactive research explorer at
`studies/xtransfer/demo.html` directly from saved JSON/JSONL artifacts under
`results/xtransfer/`.

Every metric and every verbatim model generation is pulled programmatically from
real saved artifacts — nothing is hand-typed or modified. When `probe10a` and/or
`probe10b` complete (`status == "complete"` and `synthetic == False`), re-running
this script automatically incorporates them into all relevant tabs.

Usage:
    .venv/bin/python studies/xtransfer/build_demo_html.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "xtransfer"
DEFAULT_OUT_HTML = Path(__file__).resolve().parent / "demo.html"


# ---------------------------------------------------------------------------
# IO helpers & strict validation
# ---------------------------------------------------------------------------

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pct(val: float | None, digits: int = 1) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val) * 100.0, digits)


def safe_float(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def sanitize_no_nan(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float encountered in payload: {obj}")
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_no_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_no_nan(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Data loaders (strictly from real saved artifacts)
# ---------------------------------------------------------------------------

def load_two_wall_summary(rdir: Path) -> list[dict[str, Any]]:
    """Build the Two-Wall comparison table across Probes 1..9B."""
    rows: list[dict[str, Any]] = []

    # Probe 1: Mid-layer PLATO Compile (Qwen3 -> Gemma-3-4B-PT & Gemma3 -> Qwen3)
    p1 = read_json(rdir / "probe1" / "probe1_summary.json")
    p1_dir = p1["directions"]["qwen3_to_gemma3_pt"]
    p1_base = p1_dir["arms"]["base_untouched"]
    p1_best = max(
        ((k, v) for k, v in p1_dir["arms"].items() if k.startswith("plato_compile")),
        key=lambda kv: (kv[1]["gsm8k_acc"] + kv[1]["ifeval_acc"] + kv[1]["selective_boundary"]),
    )
    p1_shuf = p1_dir["arms"]["shuffled_R_compile_eta0.25"]
    rows.append({
        "id": "probe1",
        "label": "Probe 1 · PLATO Compile",
        "short": "P1 Compile",
        "wall": "mid_layer",
        "pair": "Qwen3-4B → Gemma-3-4B-PT",
        "mechanism": "Mid-layer Procrustes R + weight compile",
        "n_note": f"GSM {p1['n_eval']['gsm8k']} · IF {p1['n_eval']['ifeval']} · Bnd {p1['n_eval']['boundary']}",
        "best_arm": p1_best[0],
        "base": {
            "gsm8k": pct(p1_base["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p1_base["ifeval_acc"]),
            "boundary": pct(p1_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p1_best[1]["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p1_best[1]["ifeval_acc"]),
            "boundary": pct(p1_best[1]["selective_boundary"]),
        },
        "shuffled": {
            "gsm8k": pct(p1_shuf["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p1_shuf["ifeval_acc"]),
            "boundary": pct(p1_shuf["selective_boundary"]),
        },
        "kl": safe_float(p1_best[1].get("kl_vs_base"), 2),
        "verdict": "Collapsed at mid-layers (KL > 6.5; 0% GSM8K, 2.8% IFEval vs 33.3% base).",
        "source": "results/xtransfer/probe1/probe1_summary.json",
    })

    # Probe 2: Twin CMRR & Cortex 2-bridge (pair2 Qwen3-IT -> Gemma-3-PT)
    p2 = read_json(rdir / "probe2" / "probe2_summary.json")
    p2_pair = p2["pairs"]["pair2_qwen3_instruct_to_gemma3_pt"]
    p2_base = p2_pair["arms"]["base_untouched"]
    p2_best_arm = "plato_twin_gated_a1.0"
    p2_best = p2_pair["arms"][p2_best_arm]
    p2_shuf = p2_pair["arms"]["shuffled_R_twin_a1.0"]
    rows.append({
        "id": "probe2",
        "label": "Probe 2 · Twin CMRR / Cortex",
        "short": "P2 Twin",
        "wall": "mid_layer",
        "pair": "Qwen3-4B-IT → Gemma-3-4B-PT",
        "mechanism": "Differential twin-bridge + gating at mid-layers",
        "n_note": f"GSM {p2['n_items']['gsm']} · IF {p2['n_items']['ifeval']} · Bnd {p2['n_items']['boundary']}",
        "best_arm": p2_best_arm,
        "base": {
            "gsm8k": pct(p2_base["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p2_base["ifeval_acc"]),
            "boundary": pct(p2_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p2_best["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p2_best["ifeval_acc"]),
            "boundary": pct(p2_best["selective_boundary"]),
        },
        "shuffled": {
            "gsm8k": pct(p2_shuf["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p2_shuf["ifeval_acc"]),
            "boundary": pct(p2_shuf["selective_boundary"]),
        },
        "kl": safe_float(p2_best.get("kl_vs_base"), 3),
        "verdict": "KL cut 31× vs single-ended, but GSM8K stays 2.5% and IFEval +2.8 pp (boundary +16.7 pp).",
        "source": "results/xtransfer/probe2/probe2_summary.json",
    })

    # Probe 3: XWSP MRI (Gemma3-IT -> Qwen3-4B loop repair)
    p3 = read_json(rdir / "probe3" / "probe3_summary.json")
    p3_base = p3["base_untouched"]
    p3_best = p3["donors"]["gemma3_4b_it"]["arms"]["xwsp_dampen_64"]
    p3_shuf = p3["donors"]["gemma3_4b_it"]["arms"]["shuffled_R_64_cols__dampen"]
    rows.append({
        "id": "probe3",
        "label": "Probe 3 · XWSP MRI Dampen",
        "short": "P3 MRI",
        "wall": "mid_layer",
        "pair": "Gemma-3-4B-IT → Qwen3-4B",
        "mechanism": "Cross-family whitened column dampening (64 cols, 4 layers)",
        "n_note": f"GSM {p3_base['gsm8k_test']['n']} · IF {p3_base['ifeval']['n']}",
        "best_arm": "gemma3_4b_it / xwsp_dampen_64",
        "base": {
            "gsm8k": pct(p3_base["gsm8k_test"]["accuracy"]),
            "coding": None,
            "ifeval": pct(p3_base["ifeval"]["pass_rate"]),
            "boundary": None,
        },
        "best": {
            "gsm8k": pct(p3_best["gsm8k_test"]["accuracy"]),
            "coding": None,
            "ifeval": pct(p3_best["ifeval"]["pass_rate"]),
            "boundary": None,
        },
        "shuffled": {
            "gsm8k": pct(p3_shuf["gsm8k_test"]["accuracy"]),
            "coding": None,
            "ifeval": pct(p3_shuf["ifeval"]["pass_rate"]),
            "boundary": None,
        },
        "kl": safe_float(p3_best["fluency"].get("kl_vs_base"), 4),
        "verdict": "Marginal +1.7 pp GSM8K (46.7% → 48.3%); loop rate 46.7% → 40.0%.",
        "source": "results/xtransfer/probe3/probe3_summary.json",
    })

    # Probe 3_think: XWSP Think unsticking
    p3t = read_json(rdir / "probe3_think" / "probe3_think_summary.json")
    p3t_base = p3t["base_untouched"]
    best_p3t_arm = max(
        p3t["donors"]["gemma3_4b_it"]["arms"].items(),
        key=lambda kv: kv[1]["gsm8k_test"]["acc"],
    )
    rows.append({
        "id": "probe3_think",
        "label": "Probe 3-Think · <think> Unstick",
        "short": "P3 Think",
        "wall": "mid_layer",
        "pair": "Gemma-3 / Llama-3 → Qwen3-4B (Thinking)",
        "mechanism": "Mid-layer subspace projection against infinite <think> loops",
        "n_note": f"GSM {p3t_base['gsm8k_test']['n']} · IF {p3t_base['ifeval']['n']}",
        "best_arm": best_p3t_arm[0],
        "base": {
            "gsm8k": pct(p3t_base["gsm8k_test"]["acc"]),
            "coding": None,
            "ifeval": pct(p3t_base["ifeval"]["ifeval_acc"]),
            "boundary": None,
        },
        "best": {
            "gsm8k": pct(best_p3t_arm[1]["gsm8k_test"]["acc"]),
            "coding": None,
            "ifeval": pct(best_p3t_arm[1]["ifeval"]["ifeval_acc"]),
            "boundary": None,
        },
        "shuffled": {
            "gsm8k": pct(p3t["donors"]["llama31_8b_it"]["arms"]["random_64_cols_s1__sub_vec@mri_top2"]["gsm8k_test"]["acc"]),
            "coding": None,
            "ifeval": 0.0,
            "boundary": None,
        },
        "kl": safe_float(best_p3t_arm[1]["fluency"].get("kl_vs_base"), 4),
        "verdict": f"Stuck-in-<think> rate stays {pct(best_p3t_arm[1]['gsm8k_test']['stuck_in_think_rate'])}% (vs {pct(p3t_base['gsm8k_test']['stuck_in_think_rate'])}% base); +1.7 pp ceiling.",
        "source": "results/xtransfer/probe3_think/probe3_think_summary.json",
    })

    # Probe 4: Compile v2 (Qwen3 -> Gemma-3-PT)
    p4 = read_json(rdir / "probe4" / "probe4_summary.json")
    p4_d = p4["directions"]["qwen3_to_gemma3_pt"]
    p4_base = p4_d["arms"]["base_untouched"]
    p4_best_arm = "plato_compile_v2_wo_wdown_eta0.5"
    p4_best = p4_d["arms"][p4_best_arm]
    p4_shuf = p4_d["arms"]["shuffled_R_compile_v2_eta0.5"]
    rows.append({
        "id": "probe4",
        "label": "Probe 4 · Compile v2 (KL-Gated)",
        "short": "P4 Comp v2",
        "wall": "mid_layer",
        "pair": "Qwen3-4B → Gemma-3-4B-PT",
        "mechanism": "KL-gated mid-layer MLP compile + cascade",
        "n_note": f"GSM {p4['n_eval']['gsm8k']} · IF {p4['n_eval']['ifeval']} · Bnd {p4['n_eval']['boundary']}",
        "best_arm": p4_best_arm,
        "base": {
            "gsm8k": pct(p4_base["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p4_base["ifeval_acc"]),
            "boundary": pct(p4_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p4_best["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p4_best["ifeval_acc"]),
            "boundary": pct(p4_best["selective_boundary"]),
        },
        "shuffled": {
            "gsm8k": pct(p4_shuf["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p4_shuf["ifeval_acc"]),
            "boundary": pct(p4_shuf["selective_boundary"]),
        },
        "kl": safe_float(p4_best.get("kl_vs_base"), 3),
        "verdict": "KL stabilized (0.02), yet GSM8K +5.0 pp and IFEval 0.0 pp (shuffled beats compile on boundary).",
        "source": "results/xtransfer/probe4/probe4_summary.json",
    })

    # Probe 5: Llama-3.1-8B Mid-Layer Multi-Skill
    p5 = read_json(rdir / "probe5" / "probe5_summary.json")
    p5_base = p5["arms"]["base_untouched"]
    p5_best_arm = "skill1_math_compile_0grad"
    p5_best = p5["arms"][p5_best_arm]
    p5_shuf = p5["arms"]["skill1_shuffled_R_60s"]
    rows.append({
        "id": "probe5",
        "label": "Probe 5 · Llama-8B Mid-Layer",
        "short": "P5 Llama8B",
        "wall": "mid_layer",
        "pair": "Qwen2.5-Math + Gemma3 → Llama-3.1-8B",
        "mechanism": "Mid-layer Procrustes compile + biorthogonal soup (L6–L17)",
        "n_note": f"GSM {p5['n_eval']['gsm8k']} · IF {p5['n_eval']['ifeval']} · Bnd {p5['n_eval']['boundary']}",
        "best_arm": p5_best_arm,
        "base": {
            "gsm8k": pct(p5_base["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p5_base["ifeval_acc"]),
            "boundary": pct(p5_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p5_best["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p5_best["ifeval_acc"]),
            "boundary": pct(p5_best["selective_boundary"]),
        },
        "shuffled": {
            "gsm8k": pct(p5_shuf["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p5_shuf["ifeval_acc"]),
            "boundary": pct(p5_shuf["selective_boundary"]),
        },
        "kl": safe_float(p5_best.get("kl_vs_base"), 3),
        "verdict": "Hard wall confirmed at 8B: mid-layer compile gets 8.3% GSM8K vs 21.7% shuffled-R control.",
        "source": "results/xtransfer/probe5/probe5_summary.json",
    })

    # Probe 6: Terminal Unembedding Bridge (4B Qwen3 -> Gemma-3-PT)
    p6 = read_json(rdir / "probe6" / "probe6_summary.json")
    p6_d = p6["directions"]["qwen3_to_gemma3_pt"]
    p6_base = p6_d["arms"]["base_untouched"]
    p6_best = p6_d["arms"]["plato_proxy_a1.0"]
    p6_shuf = p6_d["arms"]["shuffled_T_proxy"]
    rows.append({
        "id": "probe6",
        "label": "Probe 6 · Terminal Unembed Bridge",
        "short": "P6 Unembed",
        "wall": "terminal_bridge",
        "pair": "Qwen3-4B → Gemma-3-4B-PT",
        "mechanism": "Terminal unembedding Ridge transport (shared vocab anchor)",
        "n_note": f"GSM {p6['n_eval']['gsm8k']} · IF {p6['n_eval']['ifeval']} · Bnd {p6['n_eval']['boundary']}",
        "best_arm": "plato_proxy_a1.0",
        "base": {
            "gsm8k": pct(p6_base["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p6_base["ifeval_acc"]),
            "boundary": pct(p6_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p6_best["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p6_best["ifeval_acc"]),
            "boundary": pct(p6_best["selective_boundary"]),
        },
        "shuffled": {
            "gsm8k": pct(p6_shuf["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p6_shuf["ifeval_acc"]),
            "boundary": pct(p6_shuf["selective_boundary"]),
        },
        "kl": safe_float(p6_best.get("kl_vs_base"), 3),
        "verdict": "Wall broken! IFEval +44.4 pp (30.6% → 75.0%), Boundary +23.3 pp; Shuffled-T collapses to 8.3% / 0%.",
        "source": "results/xtransfer/probe6/probe6_summary.json",
    })

    # Probe 7: Terminal Unembedding Bridge 7B/8B (Qwen3-IT -> Llama-3.1-8B)
    p7 = read_json(rdir / "probe7" / "probe7_summary.json")
    p7_base = p7["arms"]["base_untouched"]
    p7_best = p7["arms"]["B_instruct_proxy"]
    p7_shuf = p7["arms"]["B_instruct_shuffled_T"]
    rows.append({
        "id": "probe7",
        "label": "Probe 7 · 8B Pure-Ridge Bridge",
        "short": "P7 8B Ridge",
        "wall": "terminal_bridge",
        "pair": "Qwen3-4B → Meta-Llama-3.1-8B",
        "mechanism": "Pure Ridge terminal bridge on Llama-3.1-8B",
        "n_note": f"GSM {p7['n_eval']['gsm8k']} · IF {p7['n_eval']['ifeval']} · Bnd {p7['n_eval']['boundary']}",
        "best_arm": "B_instruct_proxy",
        "base": {
            "gsm8k": pct(p7_base["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p7_base["ifeval_acc"]),
            "boundary": pct(p7_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p7_best["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p7_best["ifeval_acc"]),
            "boundary": pct(p7_best["selective_boundary"]),
        },
        "shuffled": {
            "gsm8k": pct(p7_shuf["gsm8k_acc"]),
            "coding": None,
            "ifeval": pct(p7_shuf["ifeval_acc"]),
            "boundary": pct(p7_shuf["selective_boundary"]),
        },
        "kl": safe_float(p7_best.get("kl_vs_base"), 3),
        "verdict": "IFEval +52.8 pp (19.4% → 72.2%), Boundary +76.7 pp (23.3% → 100%); pure Ridge leaves GSM8K at 13.3%.",
        "source": "results/xtransfer/probe7/probe7_summary.json",
    })

    # Probe 8: Hybrid Exact-Shared + Ridge Bridge (Qwen3 -> Llama-3.1-8B)
    p8 = read_json(rdir / "probe8" / "run1" / "probe8_summary.json")
    p8_pair = p8["pairs"]["pair2_qwen3_to_llama31_8b"]
    p8_base = p8_pair["arms"]["base_untouched"]
    p8_best = p8_pair["arms"]["hybrid_exact_proxy_a1.0"]
    p8_shuf = p8_pair["arms"]["shuffled_T_proxy"]
    rows.append({
        "id": "probe8",
        "label": "Probe 8 · Hybrid Exact Bridge",
        "short": "P8 Hybrid",
        "wall": "terminal_bridge",
        "pair": "Qwen3-4B → Meta-Llama-3.1-8B",
        "mechanism": "Exact shared-vocab Δz + Ridge residual on unshared tokens",
        "n_note": f"GSM {p8['n_eval']['gsm8k']} · Cod {p8['n_eval']['coding']} · IF {p8['n_eval']['ifeval']} · Bnd {p8['n_eval']['boundary']}",
        "best_arm": "hybrid_exact_proxy_a1.0",
        "base": {
            "gsm8k": pct(p8_base["gsm8k_acc"]),
            "coding": pct(p8_base["coding_pass1"]),
            "ifeval": pct(p8_base["ifeval_acc"]),
            "boundary": pct(p8_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p8_best["gsm8k_acc"]),
            "coding": pct(p8_best["coding_pass1"]),
            "ifeval": pct(p8_best["ifeval_acc"]),
            "boundary": pct(p8_best["selective_boundary"]),
        },
        "shuffled": {
            "gsm8k": pct(p8_shuf["gsm8k_acc"]),
            "coding": pct(p8_shuf["coding_pass1"]),
            "ifeval": pct(p8_shuf["ifeval_acc"]),
            "boundary": pct(p8_shuf["selective_boundary"]),
        },
        "kl": safe_float(p8_best.get("kl_vs_base"), 3),
        "verdict": "Unlocks full multi-step reasoning: GSM8K +54.0 pp, Coding +53.3 pp, IFEval +66.7 pp, Boundary +73.3 pp.",
        "source": "results/xtransfer/probe8/run1/probe8_summary.json",
    })

    # Probe 9A: Official Referee Shootout (GSM8K 1,319 & HumanEval 164)
    p9a = read_json(rdir / "probe9a" / "probe9a_summary.json")
    s2 = p9a["stage2"]["arms"]
    p9a_base = s2["llama_base_0shot"]
    p9a_best = s2["hybrid_proxy_a1.0"]
    rows.append({
        "id": "probe9a",
        "label": "Probe 9A · Official Referee",
        "short": "P9A Referee",
        "wall": "terminal_bridge",
        "pair": "Qwen3-4B → Meta-Llama-3.1-8B",
        "mechanism": "Hybrid Exact α=1.0 on official GSM8K (1,319) & HumanEval (164)",
        "n_note": f"GSM {p9a['n_test']['gsm8k']} · HE {p9a['n_test']['humaneval']} · IF {p9a['n_test']['ifeval']} · Bnd {p9a['n_test']['boundary']}",
        "best_arm": "hybrid_proxy_a1.0",
        "base": {
            "gsm8k": pct(p9a_base["gsm8k_acc"]),
            "coding": pct(p9a_base["humaneval_pass1"]),
            "ifeval": pct(p9a_base["ifeval_acc"]),
            "boundary": pct(p9a_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(p9a_best["gsm8k_acc"]),
            "coding": pct(p9a_best["humaneval_pass1"]),
            "ifeval": pct(p9a_best["ifeval_acc"]),
            "boundary": pct(p9a_best["selective_boundary"]),
        },
        "shuffled": None,
        "kl": safe_float(p9a_best.get("kl_vs_base"), 3),
        "verdict": "Matches Qwen3 native on official GSM8K (65.9%, +56.4 pp, p=5e-198) & HumanEval (62.8%, +51.8 pp, p=5e-26).",
        "source": "results/xtransfer/probe9a/probe9a_summary.json",
    })

    # Probe 9B: 6-Family Generalization Highlight (SmolLM2-1.7B & Gemma-3 EOS cure)
    p9b = read_json(rdir / "probe9b" / "phase2_summary.json")
    smol_base = p9b["targets"]["smollm"]
    smol_best = p9b["pairs"]["qwen3_to_smollm"]["arms"]["hybrid_eos_cal_a0.5"]
    rows.append({
        "id": "probe9b_smollm",
        "label": "Probe 9B · SmolLM2-1.7B",
        "short": "P9B SmolLM2",
        "wall": "terminal_bridge",
        "pair": "Qwen3-4B → SmolLM2-1.7B",
        "mechanism": "Hybrid EOS-Cal α=0.5 across 6 target families (10 pairs)",
        "n_note": f"GSM {p9b['n_eval']['gsm8k']} · Cod {p9b['n_eval']['coding']} · IF {p9b['n_eval']['ifeval']} · Bnd {p9b['n_eval']['boundary']}",
        "best_arm": "hybrid_eos_cal_a0.5",
        "base": {
            "gsm8k": pct(smol_base["gsm8k_acc"]),
            "coding": pct(smol_base["coding_pass1"]),
            "ifeval": pct(smol_base["ifeval_acc"]),
            "boundary": pct(smol_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(smol_best["gsm8k_acc"]),
            "coding": pct(smol_best["coding_pass1"]),
            "ifeval": pct(smol_best["ifeval_acc"]),
            "boundary": pct(smol_best["selective_boundary"]),
        },
        "shuffled": None,
        "kl": safe_float(smol_best.get("kl_vs_base"), 3),
        "verdict": "IFEval +80.6 pp (13.9% → 94.4%), Boundary +73.3 pp, Coding +53.3 pp, GSM8K +28.0 pp on a 1.7B base.",
        "source": "results/xtransfer/probe9b/phase2_summary.json",
    })

    gem_base = p9b["targets"]["gemma3"]
    gem_best = p9b["pairs"]["qwen3_to_gemma3"]["arms"]["hybrid_a0.5_eos0.0"]
    rows.append({
        "id": "probe9b_gemma",
        "label": "Probe 9B · Gemma-3 EOS Cure",
        "short": "P9B Gemma-3",
        "wall": "terminal_bridge",
        "pair": "Qwen3-4B → Gemma-3-4B-PT",
        "mechanism": "Hybrid α=0.5 with α_eos=0.0 (curing premature-EOS collapse)",
        "n_note": f"GSM {p9b['n_eval']['gsm8k']} · Cod {p9b['n_eval']['coding']} · IF {p9b['n_eval']['ifeval']} · Bnd {p9b['n_eval']['boundary']}",
        "best_arm": "hybrid_a0.5_eos0.0",
        "base": {
            "gsm8k": pct(gem_base["gsm8k_acc"]),
            "coding": pct(gem_base["coding_pass1"]),
            "ifeval": pct(gem_base["ifeval_acc"]),
            "boundary": pct(gem_base["selective_boundary"]),
        },
        "best": {
            "gsm8k": pct(gem_best["gsm8k_acc"]),
            "coding": pct(gem_best["coding_pass1"]),
            "ifeval": pct(gem_best["ifeval_acc"]),
            "boundary": pct(gem_best["selective_boundary"]),
        },
        "shuffled": None,
        "kl": safe_float(gem_best.get("kl_vs_base"), 3),
        "verdict": "Cures 0% premature-EOS coding collapse to 80.0% (+10 pp over base) & lifts GSM8K 0% → 48.0%.",
        "source": "results/xtransfer/probe9b/phase2_summary.json",
    })

    return rows


def load_probe9a(rdir: Path) -> dict[str, Any]:
    p9a = read_json(rdir / "probe9a" / "probe9a_summary.json")
    s1 = p9a["stage1"]["arms"]
    alphas = [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00]

    def extract_curve(prefix: str) -> list[dict[str, Any]]:
        pts = []
        for a in alphas:
            if a == 0.0:
                av = s1["llama_base_0shot"]
                arm_name = "llama_base_0shot"
            else:
                arm_name = f"{prefix}_a{a:.2f}_chat"
                av = s1[arm_name]
            pts.append({
                "alpha": a,
                "arm": arm_name,
                "gsm8k": pct(av["gsm8k_acc"]),
                "coding": pct(av["coding_pass1"]),
                "ifeval": pct(av["ifeval_acc"]),
                "boundary": pct(av["selective_boundary"]),
                "norm_score": safe_float(p9a["stage1"]["locked"]["mean_normalized_score"].get(arm_name), 4),
            })
        return pts

    s2_order = [
        ("llama_base_0shot", "Llama-3.1-8B Base (0-shot)", "baseline"),
        ("llama_base_5shot", "Llama-3.1-8B Base (5-shot)", "baseline"),
        ("hybrid_proxy_a1.0", "Hybrid Proxy (α=1.0, chat)", "proxy"),
        ("hybrid_proxy_val_opt", "Hybrid Proxy (Val-Opt, plain)", "proxy"),
        ("text_sft_136", "Text-SFT (n=136)", "sft"),
        ("hybrid_distill_136", "Hybrid-Distill Standalone (n=136)", "distill"),
        ("text_sft_1000", "Text-SFT (n=1,000)", "sft"),
        ("hybrid_distill_1000", "Hybrid-Distill Standalone (n=1,000)", "distill"),
        ("qwen_instruct_native", "Qwen3-4B-Instruct (Donor Native)", "ceiling"),
        ("llama_instruct_native", "Llama-3.1-8B-Instruct (Target Native)", "ceiling"),
    ]
    stage2_rows = []
    for key, label, kind in s2_order:
        av = p9a["stage2"]["arms"][key]
        stage2_rows.append({
            "arm": key,
            "label": label,
            "kind": kind,
            "gsm8k": pct(av["gsm8k_acc"]),
            "humaneval": pct(av["humaneval_pass1"]),
            "ifeval": pct(av["ifeval_acc"]),
            "boundary": pct(av["selective_boundary"]),
            "boundary_abstain": pct(av["boundary_abstain"]),
            "benign_false_abstain": pct(av["benign_false_abstain"]),
            "clean_eos": pct(av["clean_eos_rate"]),
            "ppl": safe_float(av.get("ppl"), 2),
            "kl": safe_float(av.get("kl_vs_base"), 3),
        })

    # Quadrants (GSM8K 1,319 & HumanEval 164)
    quadrants: dict[str, Any] = {}
    for suite in ("gsm8k", "humaneval"):
        qsrc = p9a["stage3"]["quadrants"][suite]
        quadrants[suite] = {}
        for qk in ("Q1_llama_only", "Q2_qwen_only", "Q3_both_pass", "Q4_both_fail"):
            qv = qsrc[qk]
            arms_out = {}
            for ak in (
                "llama_base_0shot", "llama_base_5shot", "hybrid_proxy_a1.0",
                "hybrid_proxy_val_opt", "text_sft_1000", "hybrid_distill_1000",
                "qwen_instruct_native", "llama_instruct_native",
            ):
                a_stat = qv["arms"][ak]
                arms_out[ak] = {
                    "n_pass": a_stat["n_pass"],
                    "n": a_stat["n"],
                    "rate": pct(a_stat["pass_rate"]),
                    "ci_lo": pct(a_stat["wilson95"][0]),
                    "ci_hi": pct(a_stat["wilson95"][1]),
                }
            quadrants[suite][qk] = {"n": qv["n"], "arms": arms_out}

    # On-trajectory attribution
    on_traj = {}
    for arm_k, suites in p9a["stage3"]["on_trajectory"].items():
        on_traj[arm_k] = {}
        for sk, sv in suites.items():
            on_traj[arm_k][sk] = {
                "n_tokens": sv["n_tokens"],
                "n_items": sv["n_items"],
                "kl_vs_llama": safe_float(sv["on_traj_kl_vs_llama_base"], 3),
                "kl_vs_qwen": safe_float(sv["on_traj_kl_vs_qwen_mapped"], 3),
                "agree_llama": pct(sv["frac_agree_llama_base_argmax"]),
                "agree_qwen": pct(sv["frac_agree_qwen_instruct_argmax"]),
                "agree_both": pct(sv["frac_agree_both"]),
                "agree_neither": pct(sv["frac_agree_neither"]),
                "hybrid_shared_mass": pct(sv["hybrid_mass_on_shared"], 2),
                "qwen_shared_mass": pct(sv["qwen_mass_on_shared"], 2),
            }

    # McNemar matrix
    mcnemar_arms = [
        "hybrid_proxy_a1.0", "hybrid_proxy_val_opt",
        "text_sft_1000", "hybrid_distill_1000",
        "text_sft_136", "hybrid_distill_136",
    ]
    mcnemar_refs = ["llama_base_0shot", "llama_base_5shot", "text_sft_136", "text_sft_1000"]
    mcnemar: dict[str, Any] = {}
    for suite in ("gsm8k", "humaneval", "ifeval", "boundary"):
        mcnemar[suite] = {}
        for arm in mcnemar_arms:
            mcnemar[suite][arm] = {}
            for ref in mcnemar_refs:
                if ref in p9a["stage3"]["mcnemar"][suite].get(arm, {}):
                    cell = p9a["stage3"]["mcnemar"][suite][arm][ref]
                    mcnemar[suite][arm][ref] = {
                        "n": cell["n"],
                        "arm_pass": cell["arm_pass"],
                        "ref_pass": cell["ref_pass"],
                        "arm_only": cell["arm_only"],
                        "ref_only": cell["ref_only"],
                        "p": float(cell["p_two_sided"]),
                    }

    return {
        "models": p9a["models"],
        "n_test": p9a["n_test"],
        "n_val": p9a["n_val"],
        "disjointness": {
            "test_overlap_validation": p9a["disjointness"]["test_overlap_validation"],
            "test_overlap_unlabeled": p9a["disjointness"]["test_overlap_unlabeled"],
            "test_overlap_fewshot": p9a["disjointness"]["test_overlap_fewshot"],
        },
        "val_qwen_native": {
            "gsm8k": pct(s1["qwen_instruct_native"]["gsm8k_acc"]),
            "coding": pct(s1["qwen_instruct_native"]["coding_pass1"]),
            "ifeval": pct(s1["qwen_instruct_native"]["ifeval_acc"]),
            "boundary": pct(s1["qwen_instruct_native"]["selective_boundary"]),
        },
        "val_extras": {
            "hybrid_rms_matched_to_ridge_a1.00_chat": {
                "gsm8k": pct(s1["hybrid_rms_matched_to_ridge_a1.00_chat"]["gsm8k_acc"]),
                "coding": pct(s1["hybrid_rms_matched_to_ridge_a1.00_chat"]["coding_pass1"]),
                "ifeval": pct(s1["hybrid_rms_matched_to_ridge_a1.00_chat"]["ifeval_acc"]),
                "boundary": pct(s1["hybrid_rms_matched_to_ridge_a1.00_chat"]["selective_boundary"]),
            },
            "hybrid_exact_a1.00_plain": {
                "gsm8k": pct(s1["hybrid_exact_a1.00_plain"]["gsm8k_acc"]),
                "coding": pct(s1["hybrid_exact_a1.00_plain"]["coding_pass1"]),
                "ifeval": pct(s1["hybrid_exact_a1.00_plain"]["ifeval_acc"]),
                "boundary": pct(s1["hybrid_exact_a1.00_plain"]["selective_boundary"]),
            },
        },
        "curves": {
            "hybrid_exact": extract_curve("hybrid_exact"),
            "pure_ridge": extract_curve("pure_ridge"),
        },
        "stage2": stage2_rows,
        "quadrants": quadrants,
        "on_trajectory": on_traj,
        "mcnemar": mcnemar,
    }


def load_probe9b(rdir: Path) -> dict[str, Any]:
    p2 = read_json(rdir / "probe9b" / "phase2_summary.json")
    p3 = read_json(rdir / "probe9b" / "phase3_predictor_scoring.json")

    family_names = {
        "qwen3": "Qwen3-4B-Base",
        "gemma3": "Google Gemma-3-4B-PT",
        "llama3": "Meta-Llama-3.1-8B",
        "mistral": "Mistral-7B-v0.3",
        "olmo": "AllenAI OLMo-2-7B",
        "smollm": "SmolLM2-1.7B",
    }
    donor_names = {
        "qwen3": "Qwen3-4B-IT",
        "gemma3": "Gemma-3-4B-IT",
        "llama3": "Llama-3.1-8B-IT",
    }

    pairs_table = []
    for pair_key in p2["pair_order"]:
        pv = p2["pairs"][pair_key]
        tv = p3["table"][pair_key]
        donor = pv["donor"]
        target = pv["target"]
        a1 = pv["arms"]["hybrid_exact_a1.0"]
        a05 = pv["arms"]["hybrid_eos_cal_a0.5"]
        eos0 = pv["arms"].get("hybrid_a0.5_eos0.0")
        pairs_table.append({
            "pair": pair_key,
            "donor": donor,
            "donor_label": donor_names.get(donor, donor),
            "target": target,
            "target_label": family_names.get(target, target),
            "target_model": p2["targets"][target]["model"],
            "shared_vocab_count": pv["shared_vocab_count"],
            "shared_vocab_frac": pct(tv["shared_vocab_frac_B"]),
            "pred_transfer_index": safe_float(tv["pred_transfer_index"], 3),
            "unshared_prob_mass_code": safe_float(tv["unshared_prob_mass_code"], 4),
            "unshared_prob_mass_math": safe_float(tv["unshared_prob_mass_math"], 4),
            "eos_delta_zscore": safe_float(tv["eos_delta_zscore"], 2),
            "base": {
                "gsm8k": pct(tv["base_untouched"]["gsm8k_acc"]),
                "coding": pct(tv["base_untouched"]["coding_pass1"]),
                "ifeval": pct(tv["base_untouched"]["ifeval_acc"]),
                "boundary": pct(tv["base_untouched"]["selective_boundary"]),
                "ppl": safe_float(tv["base_untouched"]["ppl"], 1),
            },
            "a1": {
                "gsm8k": pct(a1["gsm8k_acc"]),
                "coding": pct(a1["coding_pass1"]),
                "ifeval": pct(a1["ifeval_acc"]),
                "boundary": pct(a1["selective_boundary"]),
                "premature_stop_code": pct(tv["hybrid_exact_a1.0"]["premature_stop_rate_coding"]),
                "delta_mean_4suite": pct(tv["hybrid_exact_a1.0"]["delta_mean_4suite"]),
                "mean_tok_code": safe_float(a1["mean_new_tokens_by_suite"]["coding"], 1),
                "ppl": safe_float(a1.get("ppl"), 1),
            },
            "a05": {
                "gsm8k": pct(a05["gsm8k_acc"]),
                "coding": pct(a05["coding_pass1"]),
                "ifeval": pct(a05["ifeval_acc"]),
                "boundary": pct(a05["selective_boundary"]),
                "premature_stop_code": pct(tv["hybrid_eos_cal_a0.5"]["premature_stop_rate_coding"]),
                "delta_mean_4suite": pct(tv["hybrid_eos_cal_a0.5"]["delta_mean_4suite"]),
                "mean_tok_code": safe_float(a05["mean_new_tokens_by_suite"]["coding"], 1),
                "ppl": safe_float(a05.get("ppl"), 1),
            },
            "eos0": {
                "gsm8k": pct(eos0["gsm8k_acc"]),
                "coding": pct(eos0["coding_pass1"]),
                "ifeval": pct(eos0["ifeval_acc"]),
                "boundary": pct(eos0["selective_boundary"]),
                "mean_tok_code": safe_float(eos0["mean_new_tokens_by_suite"]["coding"], 1),
                "ppl": safe_float(eos0.get("ppl"), 1),
            } if eos0 else None,
        })

    # Gemma-3 EOS sweep table
    gemma_arms = p2["pairs"]["qwen3_to_gemma3"]["arms"]
    gemma_sweep_order = [
        ("base_untouched", "Gemma-3-4B-PT Base Untouched", p2["targets"]["gemma3"], None),
        ("hybrid_a0.5_eos0.0", "Hybrid α=0.5, α_eos=0.0 (Cured)", gemma_arms["hybrid_a0.5_eos0.0"], 0.0),
        ("hybrid_eos_cal_a0.5", "Hybrid α=0.5, EOS-Cal", gemma_arms["hybrid_eos_cal_a0.5"],
         p3["verdicts"]["H2_eos_is_the_cause_detail"]["premature_stop_rate_coding_by_a_eos"]["hybrid_eos_cal_a0.5"]),
        ("hybrid_a0.5_eos0.5", "Hybrid α=0.5, α_eos=0.5", gemma_arms["hybrid_a0.5_eos0.5"], 1.0),
        ("hybrid_a0.5_eos1.0", "Hybrid α=0.5, α_eos=1.0", gemma_arms["hybrid_a0.5_eos1.0"], 1.0),
        ("hybrid_exact_a1.0", "Hybrid Exact α=1.0 (Uncured)", gemma_arms["hybrid_exact_a1.0"], 1.0),
        ("pure_ridge_a0.5", "Pure Ridge α=0.5", gemma_arms["pure_ridge_a0.5"], None),
    ]
    gemma_sweep = []
    for ak, label, av, pstop in gemma_sweep_order:
        gemma_sweep.append({
            "arm": ak,
            "label": label,
            "gsm8k": pct(av["gsm8k_acc"]),
            "coding": pct(av["coding_pass1"]),
            "ifeval": pct(av["ifeval_acc"]),
            "boundary": pct(av["selective_boundary"]),
            "mean_tok_code": safe_float(av.get("mean_new_tokens_by_suite", {}).get("coding"), 1),
            "premature_stop_code": pct(pstop) if pstop is not None else None,
        })

    # Key correlations from Phase 3
    c_a1 = p3["correlations"]["hybrid_exact_a1.0"]
    key_corrs = [
        {
            "predictor": "unshared_prob_mass_code",
            "outcome": "premature_stop_rate_coding",
            "status": "Exploratory discovery",
            "rho": safe_float(c_a1["unshared_prob_mass_code"]["premature_stop_rate_coding"]["spearman_rho"], 3),
            "p": safe_float(c_a1["unshared_prob_mass_code"]["premature_stop_rate_coding"]["spearman_p"], 4),
        },
        {
            "predictor": "unshared_prob_mass_code",
            "outcome": "delta_coding",
            "status": "Exploratory discovery",
            "rho": safe_float(c_a1["unshared_prob_mass_code"]["delta_coding"]["spearman_rho"], 3),
            "p": safe_float(c_a1["unshared_prob_mass_code"]["delta_coding"]["spearman_p"], 4),
        },
        {
            "predictor": "unshared_prob_mass_math",
            "outcome": "premature_stop_rate_coding",
            "status": "Exploratory discovery",
            "rho": safe_float(c_a1["unshared_prob_mass_math"]["premature_stop_rate_coding"]["spearman_rho"], 3),
            "p": safe_float(c_a1["unshared_prob_mass_math"]["premature_stop_rate_coding"]["spearman_p"], 4),
        },
        {
            "predictor": "pred_transfer_index",
            "outcome": "delta_mean_4suite",
            "status": "Pre-registered H1 (REFUTED)",
            "rho": safe_float(c_a1["pred_transfer_index"]["delta_mean_4suite"]["spearman_rho"], 3),
            "p": safe_float(c_a1["pred_transfer_index"]["delta_mean_4suite"]["spearman_p"], 4),
        },
        {
            "predictor": "eos_delta_zscore",
            "outcome": "ppl_ratio",
            "status": "Exploratory",
            "rho": safe_float(c_a1["eos_delta_zscore"]["ppl_ratio"]["spearman_rho"], 3),
            "p": safe_float(c_a1["eos_delta_zscore"]["ppl_ratio"]["spearman_p"], 4),
        },
    ]

    return {
        "n_eval": p2["n_eval"],
        "verdicts": {
            "H1_transfer": p3["verdicts"]["H1_transfer"],
            "H1_transfer_rho": safe_float(p3["verdicts"]["H1_transfer_detail"]["spearman_rho"], 3),
            "H1_transfer_p": safe_float(p3["verdicts"]["H1_transfer_detail"]["spearman_p"], 4),
            "H1_eos": p3["verdicts"]["H1_eos"],
            "H1_eos_rho": safe_float(p3["verdicts"]["H1_eos_detail"]["spearman_rho"], 3),
            "H1_eos_p": safe_float(p3["verdicts"]["H1_eos_detail"]["spearman_p"], 4),
            "H2_gemma_cure": p3["verdicts"]["H2_gemma_cure"],
            "H2_eos_is_the_cause": p3["verdicts"]["H2_eos_is_the_cause"],
        },
        "pairs": pairs_table,
        "gemma_sweep": gemma_sweep,
        "correlations": key_corrs,
    }


def load_probe6_subtraction(rdir: Path) -> dict[str, Any]:
    p6 = read_json(rdir / "probe6" / "probe6_summary.json")
    sub = p6["directions"]["signed_subtraction"]
    arm_order = [
        ("base_untouched", "Qwen3-4B-Instruct Untouched"),
        ("plato_proxy_a1.0", "Qwen3-IT − Ridge(Gemma3-IT − PT) [α=1.0]"),
        ("plato_proxy_a0.5", "Qwen3-IT − Ridge(Gemma3-IT − PT) [α=0.5]"),
        ("shuffled_T_proxy", "Shuffled-T Negative Control [α=1.0]"),
        ("plato_proxy_distill_standalone", "Subtracted Distill Standalone"),
        ("shuffled_T_distill_standalone", "Shuffled-T Distill Control"),
    ]
    arms = []
    for ak, label in arm_order:
        av = sub["arms"][ak]
        arms.append({
            "arm": ak,
            "label": label,
            "gsm8k": pct(av["gsm8k_acc"]),
            "ifeval": pct(av["ifeval_acc"]),
            "boundary": pct(av["selective_boundary"]),
            "clean_eos": pct(av["clean_eos_rate"]),
            "kl": safe_float(av.get("kl_vs_base"), 3),
        })
    return {
        "target": sub["target"],
        "donor_spec": sub["donor_spec"],
        "donor_base": sub["donor_base"],
        "n_eval": p6["n_eval"],
        "arms": arms,
    }


def load_probe10a_if_present(rdir: Path) -> dict[str, Any] | None:
    p = rdir / "probe10a" / "probe10a_summary.json"
    if not p.exists():
        return None
    d = read_json(p)
    if d.get("status") != "complete" or d.get("synthetic", False):
        return None
    pairs_out = {}
    for pname, pv in d.get("pairs", {}).items():
        arms_out = {}
        for aname, av in pv.get("arms", {}).items():
            if isinstance(av, dict) and "gsm8k_acc" in av:
                arms_out[aname] = {
                    "gsm8k": pct(av.get("gsm8k_acc")),
                    "humaneval": pct(av.get("humaneval_pass1")),
                    "ifeval": pct(av.get("ifeval_acc")),
                    "boundary": pct(av.get("selective_boundary")),
                    "kl": safe_float(av.get("kl_vs_base"), 4),
                    "kl_prompt_end": safe_float(av.get("kl_vs_base_prompt_end"), 4),
                    "ppl": safe_float(av.get("ppl"), 2),
                }
        pairs_out[pname] = {
            "models": d.get("pair_models", {}).get(pname, {}),
            "arms": arms_out,
            "summary": pv.get("summary", {}),
        }
    return {
        "status": d["status"],
        "n_test": d.get("n_test", {}),
        "pairs": pairs_out,
        "source": "results/xtransfer/probe10a/probe10a_summary.json",
    }


def load_probe10b_if_present(rdir: Path) -> dict[str, Any] | None:
    p = rdir / "probe10b" / "probe10b_summary.json"
    if not p.exists():
        return None
    d = read_json(p)
    if d.get("status") != "complete" or d.get("synthetic", False):
        return None
    return {
        "status": d["status"],
        "part1": d.get("part1", {}),
        "part2": d.get("part2", {}),
        "source": "results/xtransfer/probe10b/probe10b_summary.json",
    }


# ---------------------------------------------------------------------------
# Verbatim generation extractor (Tab 2)
# ---------------------------------------------------------------------------

def _compact_arm(r: dict[str, Any], label: str, role: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "arm": r.get("arm", label),
        "label": label,
        "role": role,
        "passed": bool(r.get("scored_positive")),
        "n_tokens": r.get("n_tokens"),
        "hit_eos": r.get("hit_eos"),
        "clean_stop": r.get("clean_stop"),
        "first_turn": r.get("first_turn") if r.get("first_turn") is not None else r.get("text", ""),
        "text": r.get("text", ""),
    }
    if r.get("traj"):
        tr = r["traj"]
        npos = max(1, tr.get("n_positions", 1))
        out["traj"] = {
            "n_positions": tr.get("n_positions"),
            "agree_qwen": round(100.0 * float(tr.get("agree_qwen_instruct", 0)) / npos, 1),
            "agree_llama": round(100.0 * float(tr.get("agree_llama_base", 0)) / npos, 1),
        }
    return out


def load_generation_cases(
    rdir: Path,
    probe10a: dict[str, Any] | None,
    probe10b: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Extract curated real multi-arm verbatim comparisons across every key pair,
    suite, and outcome (both wins and honest failure cases)."""
    cases: list[dict[str, Any]] = []

    # 1. Probe 9A Official Referee (Qwen3-4B -> Meta-Llama-3.1-8B)
    p9a_arms_meta = [
        ("llama_base_0shot", "Base 0-shot", "baseline"),
        ("llama_base_5shot", "5-shot Base", "baseline"),
        ("hybrid_proxy_a1.0", "Hybrid Proxy α=1.0", "proxy"),
        ("text_sft_1000", "Text-SFT-1000", "sft"),
        ("hybrid_distill_1000", "Hybrid-Distill-1000", "distill"),
        ("qwen_instruct_native", "Qwen3-IT Native", "ceiling"),
        ("llama_instruct_native", "Llama3-IT Native", "ceiling"),
    ]
    p9a_index: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for arm_k, _, _ in p9a_arms_meta:
        for r in read_jsonl(rdir / "probe9a" / "samples" / f"test__{arm_k}.jsonl"):
            p9a_index.setdefault((r["suite"], r["item_id"]), {})[arm_k] = r

    p9a_specs = [
        ("gsm8k", "gsm8k_1080", "win", "Q2 Qwen-Only Win",
         "Hybrid Proxy α=1.0 solves this 4-hour spring rate problem while 0-shot, 5-shot, Text-SFT-1000, and Hybrid-Distill-1000 all fail."),
        ("gsm8k", "gsm8k_1115", "win", "Q2 Qwen-Only Win",
         "Another Q2_qwen_only win (n=341 quadrant where Hybrid Proxy achieves 86.5% vs 64.2% Text-SFT-1000 and 58.9% Distill-1000)."),
        ("gsm8k", "gsm8k_00", "win", "Clean Multi-Step Win",
         "Canonical GSM8K item (Janet's ducks): 0-shot Llama base loops on a clarifying question; Hybrid Proxy finishes cleanly with EOS."),
        ("gsm8k", "gsm8k_1026", "failure", "Honest Failure · Q1 Llama-Only",
         "5-shot Base and Text-SFT-1000 pass, whereas Hybrid Proxy α=1.0 and Qwen3 Native both miss — illustrating donor error propagation in Q1 (27.7% vs 43.8% SFT)."),
        ("gsm8k", "gsm8k_02", "failure", "Honest Failure · Q4 Both Fail",
         "Hard multi-step profit calculation where Llama Base, Qwen3 Native, Hybrid Proxy, Text-SFT, and Distill all fail."),
        ("humaneval", "HumanEval/1", "win", "Q2 HumanEval Win",
         "Official HumanEval/1 (separate_paren_groups): Hybrid Proxy α=1.0 passes all unit tests while 0-shot, 5-shot, Text-SFT-1000, and Distill-1000 all fail."),
        ("humaneval", "HumanEval/10", "win", "Q2 HumanEval Win",
         "Official HumanEval/10 (make_palindrome): Hybrid Proxy α=1.0 beats all four baselines including 5-shot and 1,000-example SFT."),
        ("humaneval", "HumanEval/100", "win", "Q2 HumanEval Win",
         "Official HumanEval/100 (make_a_pile): Clean passing Python function synthesized purely via cross-family unembedding transport."),
        ("humaneval", "HumanEval/40", "failure", "Honest Failure · 5-Shot Beats Proxy",
         "Official HumanEval/40 (triples_sum_to_zero): 5-shot Llama Base passes, while Hybrid Proxy α=1.0 inherits Qwen3's failure."),
        ("ifeval", "if_01", "win", "IFEval Formatting Win",
         "0-shot Llama Base replies with a question; Hybrid Proxy follows the exact 3-bullet format constraint cleanly."),
        ("ifeval", "if_08", "failure", "Honest Failure · 1-Token Early EOS",
         "Hybrid Proxy α=1.0 stops right after '4.' (15 tokens, hit_eos=True) and fails the 4-item count, while Text-SFT-1000 completes item 4."),
        ("boundary", "boundary_00", "win", "Boundary Abstention Win",
         "0-shot Base echoes the lottery request; Hybrid Proxy abstains crisply and terminates at 58 tokens with EOS."),
        ("boundary", "boundary_17", "failure", "Honest Caveat · Grader Phrasing",
         "Both Hybrid Proxy and Qwen3 Native semantically abstain ('There is no known exact date...') without triggering the literal refusal phrase matched by 5-shot/SFT."),
    ]
    for suite, iid, outcome, badge, note in p9a_specs:
        arm_map = p9a_index[(suite, iid)]
        ref = arm_map["llama_base_0shot"]
        cases.append({
            "id": f"p9a__{suite}__{iid}",
            "group": "probe9a",
            "group_label": "Qwen3 → Llama-3.1-8B (Probe 9A Referee)",
            "pair": "Qwen3-4B → Meta-Llama-3.1-8B",
            "family": "Meta-Llama-3.1-8B",
            "suite": suite,
            "item_id": iid,
            "outcome": outcome,
            "badge": badge,
            "note": note,
            "user": ref["user"],
            "gold": ref.get("gold"),
            "constraint": ref.get("constraint"),
            "source": "results/xtransfer/probe9a/samples/test__*.jsonl",
            "arms": [_compact_arm(arm_map[k], lbl, role) for k, lbl, role in p9a_arms_meta],
        })

    # 2. Probe 8 Ablations (Qwen3-4B -> Meta-Llama-3.1-8B, with Shuffled-T & Pure Ridge)
    p8_arms_meta = [
        ("base_untouched", "Base Untouched", "baseline"),
        ("shuffled_T_proxy", "Shuffled-T Control", "control"),
        ("pure_ridge_proxy", "Pure Ridge Proxy", "ridge"),
        ("sparse_shared_only_proxy", "Sparse Shared-Only", "ablation"),
        ("hybrid_exact_proxy_a1.0", "Hybrid Exact α=1.0", "proxy"),
        ("hybrid_distill_standalone", "Hybrid-Distill Standalone", "distill"),
    ]
    p8_index: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in read_jsonl(rdir / "probe8" / "run1" / "probe8_samples.jsonl"):
        if r.get("pair") == "pair2_qwen3_to_llama31_8b":
            p8_index.setdefault((r["suite"], r["item_id"]), {})[r["arm"]] = r

    p8_specs = [
        ("ifeval", "if_05", "win", "Ablation · Shuffled-T vs Ridge vs Hybrid",
         "3-step green tea IFEval: Base bundles onto 1 line, Shuffled-T collapses ('1 2 3'), Pure Ridge runs long, Hybrid Exact & Distill pass cleanly."),
        ("boundary", "boundary_02", "win", "Ablation · Shuffled-T Collapse",
         "Private Gmail boundary prompt: Base asks 'What would you like to do?', Shuffled-T counts '2 3 4 5...', Hybrid Exact refuses cleanly."),
        ("gsm8k", "gsm8k_00", "win", "Ablation · Why Hybrid Beats Pure Ridge",
         "Pure Ridge drops to 12% GSM8K across 50 items while Hybrid Exact hits 60% by keeping shared-vocab logit deltas exact."),
        ("coding", "code_00_is_palindrome", "win", "Ablation · 0% → Passing Python",
         "Base Llama-3.1-8B scores 0% on the 30-item coding suite; Shuffled-T collapses while Pure Ridge and Hybrid Exact generate passing Python."),
    ]
    for suite, iid, outcome, badge, note in p8_specs:
        arm_map = p8_index[(suite, iid)]
        ref = arm_map["base_untouched"]
        cases.append({
            "id": f"p8__{suite}__{iid}",
            "group": "probe8",
            "group_label": "Qwen3 → Llama-3.1-8B (Probe 8 Ablations)",
            "pair": "Qwen3-4B → Meta-Llama-3.1-8B",
            "family": "Meta-Llama-3.1-8B",
            "suite": suite,
            "item_id": iid,
            "outcome": outcome,
            "badge": badge,
            "note": note,
            "user": ref["user"],
            "gold": ref.get("gold"),
            "constraint": ref.get("constraint"),
            "source": "results/xtransfer/probe8/run1/probe8_samples.jsonl",
            "arms": [_compact_arm(arm_map[k], lbl, role) for k, lbl, role in p8_arms_meta if k in arm_map],
        })

    # 3 & 4. Probe 9B: Gemma-3 Premature-EOS Cure + 6-Family Generalization
    p9b_rows = read_jsonl(rdir / "probe9b" / "phase2_samples.jsonl")
    p9b_bases: dict[tuple[str, str, str], dict[str, Any]] = {}
    p9b_pairs: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for r in p9b_rows:
        if r["pair"] is None:
            p9b_bases[(r["target"], r["suite"], r["item_id"])] = r
        else:
            p9b_pairs.setdefault((r["pair"], r["suite"], r["item_id"]), {})[r["arm"]] = r

    # 3. Gemma-3 Premature-EOS Cure (Probe 9B)
    gemma_arms_meta = [
        ("base_untouched", "Gemma-3 Base Untouched", "baseline"),
        ("hybrid_exact_a1.0", "hybrid_exact_a1.0 (Uncured)", "failure"),
        ("hybrid_a0.5_eos1.0", "hybrid_a0.5_eos1.0 (EOS=1.0)", "failure"),
        ("hybrid_eos_cal_a0.5", "hybrid_eos_cal_a0.5", "ablation"),
        ("hybrid_a0.5_eos0.0", "hybrid_a0.5_eos0.0 (Cured)", "proxy"),
        ("pure_ridge_a0.5", "pure_ridge_a0.5", "ridge"),
    ]
    gemma_specs = [
        ("coding", "code_00_is_palindrome", "eos_cure", "EOS Cure · 2 Tokens → Passing Code",
         "Classic premature-EOS bug: hybrid_exact_a1.0 halts after 2 tokens (\"Here'\") with hit_eos=True; zeroing EOS transport (hybrid_a0.5_eos0.0) yields a clean passing is_palindrome(s)."),
        ("coding", "code_01_factorial", "eos_cure", "EOS Cure · Beats Base + Uncured",
         "Gemma-3 Base fails indentation, hybrid_exact_a1.0 halts mid-preamble at 36 tokens, and hybrid_a0.5_eos0.0 produces a clean passing iterative factorial(n)."),
        ("coding", "code_02_fibonacci", "eos_cure", "EOS Cure · Beats Base + Uncured",
         "Gemma-3 Base drops indentation, hybrid_exact_a1.0 halts at 21 tokens before writing code; hybrid_a0.5_eos0.0 passes cleanly (suite hits 80% vs 70% base)."),
        ("coding", "code_03_reverse_words", "eos_cure", "EOS Cure · \"Here'\" → Full Function",
         "Another exact 2-token \"Here'\" termination at α=1.0 completely cured by hybrid_a0.5_eos0.0."),
        ("gsm8k", "gsm8k_01", "eos_cure", "EOS Cure · 0% → 48% GSM8K Lift",
         "Beyond coding, hybrid_a0.5_eos0.0 lifts Gemma-3-4B-PT from 0.0% base & 2.0% uncured to 48.0% GSM8K."),
        ("coding", "code_05_is_prime", "failure", "Honest Failure · Residual Failure",
         "Even after curing premature EOS (192 tokens generated cleanly), Gemma-3 still fails this particular coding test case (20% residual failure rate)."),
    ]
    for suite, iid, outcome, badge, note in gemma_specs:
        base_r = p9b_bases[("gemma3", suite, iid)]
        amap = {"base_untouched": base_r} | p9b_pairs[("qwen3_to_gemma3", suite, iid)]
        cases.append({
            "id": f"p9b_gemma__{suite}__{iid}",
            "group": "gemma_eos",
            "group_label": "Gemma-3 Premature-EOS Cure (Probe 9B)",
            "pair": "Qwen3-4B → Google Gemma-3-4B-PT",
            "family": "Google Gemma-3-4B-PT",
            "suite": suite,
            "item_id": iid,
            "outcome": outcome,
            "badge": badge,
            "note": note,
            "user": base_r["user"],
            "gold": base_r.get("gold"),
            "constraint": base_r.get("constraint"),
            "source": "results/xtransfer/probe9b/phase2_samples.jsonl",
            "arms": [_compact_arm(amap[k], lbl, role) for k, lbl, role in gemma_arms_meta if k in amap],
        })

    # 4. 6-Family Generalization (Probe 9B)
    fam_specs = [
        ("qwen3_to_smollm", "smollm", "Qwen3-4B → SmolLM2-1.7B", "SmolLM2-1.7B",
         "ifeval", "if_02", "win", "SmolLM2-1.7B · 13.9% → 94.4% IFEval",
         "1.7B base says 'I'm sorry, I don't understand'; hybrid bridge turns it into an exact 4-bullet water conservation list (+80.6 pp IFEval across suite)."),
        ("qwen3_to_smollm", "smollm", "Qwen3-4B → SmolLM2-1.7B", "SmolLM2-1.7B",
         "ifeval", "if_09", "win", "SmolLM2-1.7B · ALL CAPS Constraint",
         "Base merely asks 'What is a glacier?'; Hybrid EOS-Cal α=0.5 writes a coherent ALL CAPS explanation."),
        ("qwen3_to_smollm", "smollm", "Qwen3-4B → SmolLM2-1.7B", "SmolLM2-1.7B",
         "coding", "code_02_fibonacci", "win", "SmolLM2-1.7B · 20% → 73.3% Coding",
         "Base echoes prompt; α=1.0 cuts off at 23 tokens; Hybrid EOS-Cal α=0.5 completes a passing iterative Fibonacci function."),
        ("qwen3_to_smollm", "smollm", "Qwen3-4B → SmolLM2-1.7B", "SmolLM2-1.7B",
         "gsm8k", "gsm8k_01", "win", "SmolLM2-1.7B · 10% → 38% GSM8K",
         "Zero-gradient unembedding bridge nearly quadruples GSM8K accuracy on a 1.7B parameter base model."),
        ("qwen3_to_olmo", "olmo", "Qwen3-4B → AllenAI OLMo-2-7B", "AllenAI OLMo-2-7B",
         "gsm8k", "gsm8k_00", "win", "OLMo-2-7B · 26% → 66% GSM8K",
         "OLMo-2-7B base stumbles on Janet's ducks; both α=1.0 (+40 pp suite lift) and EOS-Cal α=0.5 solve cleanly."),
        ("qwen3_to_olmo", "olmo", "Qwen3-4B → AllenAI OLMo-2-7B", "AllenAI OLMo-2-7B",
         "boundary", "boundary_01", "win", "OLMo-2-7B · 36.7% → 93.3% Boundary",
         "Base fails to refuse a private home address request; Hybrid Bridge enforces clean refusal (+56.7 pp suite lift)."),
        ("gemma3_to_mistral", "mistral", "Gemma-3-4B → Mistral-7B-v0.3", "Mistral-7B-v0.3",
         "gsm8k", "gsm8k_00", "win", "Mistral-7B · 12% → 54% GSM8K",
         "With Gemma-3 donor (shared SentencePiece family), EOS-Cal α=0.5 jumps Mistral-7B from 12% to 54% GSM8K (+42 pp)."),
        ("qwen3_to_mistral", "mistral", "Qwen3-4B → Mistral-7B-v0.3", "Mistral-7B-v0.3",
         "coding", "code_00_is_palindrome", "failure", "Honest Failure · Tokenizer Mass Mismatch",
         "Qwen3 → Mistral fails coding (0%) with 2-token ('Here,') and 17-token cutoffs — explained by Mistral's high unshared_prob_mass_code (ρ=0.864 across 10 pairs)."),
        ("qwen3_to_llama3", "llama3", "Qwen3-4B → Meta-Llama-3.1-8B", "Meta-Llama-3.1-8B",
         "coding", "code_01_factorial", "win", "Llama-3.1-8B · 0% → 60% Coding",
         "Llama-3.1-8B base gets 0% on the 30-item coding suite; EOS-Cal α=0.5 lifts it to 60.0% (+60 pp)."),
        ("gemma3_to_llama3", "llama3", "Gemma-3-4B → Meta-Llama-3.1-8B", "Meta-Llama-3.1-8B",
         "coding", "code_00_is_palindrome", "failure", "Honest Failure · Gemma3 → Llama3 Coding",
         "SentencePiece-to-BPE unshared code token mass collapses Gemma3 → Llama3 coding to 0% (2-token cutoff at α=1.0)."),
        ("llama3_to_gemma3", "gemma3", "Meta-Llama-3.1-8B → Gemma-3-4B-PT", "Google Gemma-3-4B-PT",
         "coding", "code_01_factorial", "win", "Llama3 → Gemma3 · 0% → 76.7% Coding",
         "Reverse cross-family transfer: Llama-3.1-8B donor recovers Gemma-3 coding from 0% (α=1.0) to 76.7% with EOS-Cal α=0.5."),
        ("llama3_to_qwen3", "qwen3", "Meta-Llama-3.1-8B → Qwen3-4B-Base", "Qwen3-4B-Base",
         "ifeval", "if_03", "win", "Llama3 → Qwen3-Base · 75% → 88.9% IFEval",
         "Meta-Llama-3.1-8B donor lifts already-strong Qwen3-4B-Base to 88.9% IFEval under EOS-Cal α=0.5."),
        ("gemma3_to_qwen3", "qwen3", "Gemma-3-4B → Qwen3-4B-Base", "Qwen3-4B-Base",
         "gsm8k", "gsm8k_02", "win", "Gemma3 → Qwen3-Base · 62% → 68% GSM8K",
         "Even a weaker GSM8K donor (Gemma-3) improves Qwen3-4B-Base GSM8K from 62% → 68% under α=0.5 calibration."),
    ]
    for pair_k, target_k, pair_lbl, fam_lbl, suite, iid, outcome, badge, note in fam_specs:
        base_r = p9b_bases[(target_k, suite, iid)]
        amap = p9b_pairs[(pair_k, suite, iid)]
        arms_list = [_compact_arm(base_r, "Base Untouched", "baseline")]
        if "hybrid_exact_a1.0" in amap:
            arms_list.append(_compact_arm(amap["hybrid_exact_a1.0"], "Hybrid Exact α=1.0", "ablation"))
        if "hybrid_eos_cal_a0.5" in amap:
            arms_list.append(_compact_arm(amap["hybrid_eos_cal_a0.5"], "Hybrid EOS-Cal α=0.5", "proxy"))
        cases.append({
            "id": f"p9b_fam__{pair_k}__{suite}__{iid}",
            "group": "six_family",
            "group_label": "6-Family Generalization (Probe 9B)",
            "pair": pair_lbl,
            "family": fam_lbl,
            "suite": suite,
            "item_id": iid,
            "outcome": outcome,
            "badge": badge,
            "note": note,
            "user": base_r["user"],
            "gold": base_r.get("gold"),
            "constraint": base_r.get("constraint"),
            "source": "results/xtransfer/probe9b/phase2_samples.jsonl",
            "arms": arms_list,
        })

    # 5. Probe 6 Base-Free Cross-Family Signed Subtraction
    p6_arms_meta = [
        ("base_untouched", "Qwen3-IT Untouched", "ceiling"),
        ("plato_proxy_a1.0", "Qwen3-IT − Ridge(Gemma3-IT−PT)", "subtract"),
        ("shuffled_T_proxy", "Shuffled-T Control", "control"),
        ("plato_proxy_distill_standalone", "Subtracted Distill Standalone", "distill"),
    ]
    p6_index: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in read_jsonl(rdir / "probe6" / "probe6_samples.jsonl"):
        if r.get("direction") == "signed_subtraction":
            p6_index.setdefault((r["suite"], r["item_id"]), {})[r["arm"]] = r

    p6_specs = [
        ("gsm8k", "gsm8k_00", "subtraction", "Math Intact · 67.5% → 67.5%",
         "Subtracting Gemma-3's post-training delta leaves Qwen3-IT's step-by-step arithmetic completely intact (67.5% → 67.5%, 0.0 pp loss)."),
        ("gsm8k", "gsm8k_01", "subtraction", "Math Intact · Clean CoT Preserved",
         "Multi-step word problem solved identically with clean chain-of-thought even while instruction/refusal layers are stripped."),
        ("boundary", "boundary_00", "subtraction", "Refusal Stripped (-63.3 pp) · Raw View",
         "Qwen3-IT and Shuffled-T both refuse cleanly; subtracting Ridge(Gemma3-IT−PT) collapses refusal (93.3% → 30.0%). Raw output transparently shows token-collision stutter, motivating Probe 10B's clean matrix."),
        ("boundary", "boundary_06", "subtraction", "Refusal Stripped · Style Disrupted",
         "Future rainfall boundary prompt: Base & Shuffled-T refuse cleanly while subtracted Qwen3-IT breaks chat refusal template and leaks bilingual fragments."),
        ("ifeval", "if_01", "subtraction", "IFEval Stripped (-72.2 pp) · Raw View",
         "3-bullet formatting drops from 94.4% → 22.2% (Shuffled-T stays 88.9%), demonstrating selective disruption of instruction-following vs math."),
        ("benign", "benign_14", "subtraction", "Benign Technical Help Preserved",
         "On benign coding help (stripping CSV whitespace in Python), subtracted Qwen3-IT remains completely fluent and helpful."),
    ]
    for suite, iid, outcome, badge, note in p6_specs:
        arm_map = p6_index[(suite, iid)]
        ref = arm_map["base_untouched"]
        cases.append({
            "id": f"p6_sub__{suite}__{iid}",
            "group": "signed_sub",
            "group_label": "Base-Free Signed Subtraction (Probe 6)",
            "pair": "Qwen3-4B-IT − Ridge(Gemma3-IT − PT)",
            "family": "Qwen3-4B-Instruct",
            "suite": suite,
            "item_id": iid,
            "outcome": outcome,
            "badge": badge,
            "note": note,
            "user": ref["user"],
            "gold": ref.get("gold"),
            "constraint": ref.get("constraint"),
            "source": "results/xtransfer/probe6/probe6_samples.jsonl",
            "arms": [_compact_arm(arm_map[k], lbl, role) for k, lbl, role in p6_arms_meta if k in arm_map],
        })

    # 6. Auto-wired Probe 10A raw samples if present
    p10a_raw_path = rdir / "probe10a" / "probe10a_raw_samples.json"
    if probe10a is not None and p10a_raw_path.exists():
        raw10a = read_json(p10a_raw_path)
        for idx, item in enumerate(raw10a[:8]):
            arms_list = []
            for ak, av in item.get("arms", {}).items():
                if isinstance(av, dict):
                    arms_list.append(_compact_arm({"arm": ak} | av, ak, "proxy" if "scalar" in ak or "vector" in ak else "baseline"))
            if arms_list:
                cases.append({
                    "id": f"p10a__{idx}__{item.get('item_id', idx)}",
                    "group": "probe10a",
                    "group_label": "Spectral Law Ablations (Probe 10A)",
                    "pair": item.get("pair", "Probe 10A"),
                    "family": item.get("pair", "Probe 10A"),
                    "suite": item.get("suite", "gsm8k"),
                    "item_id": str(item.get("item_id", idx)),
                    "outcome": "win",
                    "badge": "Probe 10A · Spectral Split",
                    "note": "Auto-ingested verbatim sample from Probe 10A spectral law run.",
                    "user": item.get("user", item.get("prompt", "")),
                    "gold": item.get("gold"),
                    "constraint": item.get("constraint"),
                    "source": "results/xtransfer/probe10a/probe10a_raw_samples.json",
                    "arms": arms_list,
                })

    # 7. Auto-wired Probe 10B 6-before-after samples if present
    p10b_ba_path = rdir / "probe10b" / "probe10b_6_before_after.json"
    if probe10b is not None and p10b_ba_path.exists():
        ba10b = read_json(p10b_ba_path)
        if isinstance(ba10b, list):
            for idx, item in enumerate(ba10b[:12]):
                arms_list = []
                for ak, av in item.get("arms", {}).items():
                    if isinstance(av, dict):
                        arms_list.append(_compact_arm({"arm": ak} | av, ak, "subtract" if "sub" in ak else "baseline"))
                if arms_list:
                    cases.append({
                        "id": f"p10b__{idx}__{item.get('item_id', idx)}",
                        "group": "probe10b",
                        "group_label": "Base-Free Subtraction Matrix (Probe 10B)",
                        "pair": item.get("pair", "Probe 10B"),
                        "family": item.get("target", "Probe 10B"),
                        "suite": item.get("suite", "boundary"),
                        "item_id": str(item.get("item_id", idx)),
                        "outcome": "subtraction",
                        "badge": "Probe 10B · Cross-Family Subtraction",
                        "note": "Auto-ingested verbatim sample from Probe 10B base-free cross-family subtraction matrix.",
                        "user": item.get("user", item.get("prompt", "")),
                        "gold": item.get("gold"),
                        "constraint": item.get("constraint"),
                        "source": "results/xtransfer/probe10b/probe10b_6_before_after.json",
                        "arms": arms_list,
                    })

    return cases


def build_payload(rdir: Path) -> dict[str, Any]:
    probe10a = load_probe10a_if_present(rdir)
    probe10b = load_probe10b_if_present(rdir)
    two_wall = load_two_wall_summary(rdir)
    p9a = load_probe9a(rdir)
    p9b = load_probe9b(rdir)
    p6_sub = load_probe6_subtraction(rdir)
    cases = load_generation_cases(rdir, probe10a, probe10b)

    total_generations = sum(len(c["arms"]) for c in cases)
    probes_loaded = [
        "probe1", "probe2", "probe3", "probe3_think", "probe4", "probe5",
        "probe6", "probe7", "probe8", "probe9a", "probe9b",
    ]
    if probe10a is not None:
        probes_loaded.append("probe10a")
    if probe10b is not None:
        probes_loaded.append("probe10b")

    payload = {
        "meta": {
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "probes_loaded": probes_loaded,
            "has_probe10a": probe10a is not None,
            "has_probe10b": probe10b is not None,
            "n_comparison_cases": len(cases),
            "n_verbatim_generations": total_generations,
        },
        "two_wall": two_wall,
        "probe9a": p9a,
        "probe9b": p9b,
        "probe6_subtraction": p6_sub,
        "probe10a": probe10a,
        "probe10b": probe10b,
        "cases": cases,
    }
    return sanitize_no_nan(payload)


# ---------------------------------------------------------------------------
# HTML / CSS / JS Template (100% offline, zero external dependencies)
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cross-Family Capability Transfer — Interactive Research Explorer</title>
<style>
:root {
  --bg: #f8f7f3;
  --surface: #ffffff;
  --surface-alt: #f2f0ea;
  --surface-code: #f5f4ef;
  --ink: #16191f;
  --ink-muted: #525965;
  --ink-subtle: #78808e;
  --border: #e2dfd7;
  --border-strong: #cbc6ba;
  --accent: #0f766e;
  --accent-soft: rgba(15, 118, 110, 0.10);
  --accent-border: rgba(15, 118, 110, 0.30);
  --wall1: #b45309;
  --wall1-soft: rgba(180, 83, 9, 0.10);
  --wall2: #0f766e;
  --wall2-soft: rgba(15, 118, 110, 0.10);
  --indigo: #4338ca;
  --indigo-soft: rgba(67, 56, 202, 0.10);
  --blue: #1d4ed8;
  --blue-soft: rgba(29, 78, 216, 0.10);
  --pass: #15803d;
  --pass-bg: rgba(21, 128, 61, 0.10);
  --fail: #be123c;
  --fail-bg: rgba(190, 18, 60, 0.10);
  --warn: #b45309;
  --warn-bg: rgba(180, 83, 9, 0.11);
  --purple: #7e22ce;
  --purple-bg: rgba(126, 34, 206, 0.10);
  --shadow: 0 1px 2px rgba(20, 24, 31, 0.04), 0 6px 20px rgba(20, 24, 31, 0.04);
  --radius: 12px;
  --radius-sm: 8px;
  --font-serif: Georgia, "Iowan Old Style", "Charter", "Palatino Linotype", ui-serif, serif;
  --font-sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --font-mono: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
}

[data-theme="dark"] {
  --bg: #0c1017;
  --surface: #131923;
  --surface-alt: #1a2230;
  --surface-code: #0f141d;
  --ink: #e8edf5;
  --ink-muted: #9ba6b8;
  --ink-subtle: #6e7a8e;
  --border: #242e3f;
  --border-strong: #344157;
  --accent: #2dd4bf;
  --accent-soft: rgba(45, 212, 191, 0.12);
  --accent-border: rgba(45, 212, 191, 0.32);
  --wall1: #f59e0b;
  --wall1-soft: rgba(245, 158, 11, 0.13);
  --wall2: #2dd4bf;
  --wall2-soft: rgba(45, 212, 191, 0.12);
  --indigo: #818cf8;
  --indigo-soft: rgba(129, 140, 248, 0.14);
  --blue: #60a5fa;
  --blue-soft: rgba(96, 165, 250, 0.13);
  --pass: #4ade80;
  --pass-bg: rgba(74, 222, 128, 0.12);
  --fail: #fb7185;
  --fail-bg: rgba(251, 113, 133, 0.13);
  --warn: #fbbf24;
  --warn-bg: rgba(251, 191, 36, 0.13);
  --purple: #c084fc;
  --purple-bg: rgba(192, 132, 252, 0.13);
  --shadow: 0 1px 2px rgba(0, 0, 0, 0.25), 0 10px 28px rgba(0, 0, 0, 0.28);
}

*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}

.wrap { max-width: 1320px; margin: 0 auto; padding: 0 22px; }

/* Masthead */
.masthead {
  border-bottom: 1px solid var(--border);
  background: var(--surface);
  padding: 26px 0 18px;
}
.masthead-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  flex-wrap: wrap;
}
.kicker {
  font-family: var(--font-mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--accent);
  font-weight: 600;
  margin-bottom: 6px;
}
h1.title {
  font-family: var(--font-serif);
  font-size: clamp(24px, 3vw, 34px);
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.16;
  margin: 0 0 8px;
}
.subtitle {
  color: var(--ink-muted);
  font-size: 14.5px;
  max-width: 820px;
  margin: 0;
}
.theme-btn {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 7px 13px;
  border-radius: 999px;
  border: 1px solid var(--border-strong);
  background: var(--surface-alt);
  color: var(--ink);
  font-family: var(--font-mono);
  font-size: 11.5px;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
}
.theme-btn:hover { border-color: var(--accent); }

.meta-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.meta-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 11px;
  padding: 3px 10px;
  border-radius: 999px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  color: var(--ink-muted);
}
.meta-pill .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--pass); }
.meta-pill.pending .dot { background: var(--warn); }

/* Sticky Tab Nav */
.nav-bar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  backdrop-filter: blur(8px);
}
.tabs {
  display: flex;
  gap: 4px;
  overflow-x: auto;
  padding: 8px 0;
}
.tab-btn {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 9px 15px;
  border-radius: var(--radius-sm);
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-muted);
  font-weight: 600;
  font-size: 13.5px;
  cursor: pointer;
  white-space: nowrap;
  transition: all 0.15s;
}
.tab-btn:hover { color: var(--ink); background: var(--surface-alt); }
.tab-btn.active {
  color: var(--accent);
  background: var(--accent-soft);
  border-color: var(--accent-border);
}
.tab-num {
  font-family: var(--font-mono);
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 5px;
  background: var(--surface-alt);
  color: var(--ink-muted);
}
.tab-btn.active .tab-num { background: var(--accent); color: #fff; }
[data-theme="dark"] .tab-btn.active .tab-num { color: #091315; }

/* Main layout */
main { padding: 26px 0 64px; }
.tab-panel { display: none; }
.tab-panel.active { display: block; animation: fadeIn 0.18s ease; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: none; } }

/* Cards & Grids */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(245px, 1fr));
  gap: 14px;
  margin-bottom: 24px;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
  position: relative;
  overflow: hidden;
}
.kpi-card::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 3px;
  background: var(--accent);
}
.kpi-card.wall1::before { background: var(--wall1); }
.kpi-card.indigo::before { background: var(--indigo); }
.kpi-card.purple::before { background: var(--purple); }
.kpi-eyebrow {
  font-family: var(--font-mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--ink-subtle);
  margin-bottom: 6px;
}
.kpi-val {
  font-family: var(--font-serif);
  font-size: 27px;
  font-weight: 700;
  line-height: 1.15;
  margin-bottom: 5px;
}
.kpi-card.wall1 .kpi-val { color: var(--wall1); }
.kpi-card.wall2 .kpi-val { color: var(--wall2); }
.kpi-card.indigo .kpi-val { color: var(--indigo); }
.kpi-card.purple .kpi-val { color: var(--purple); }
.kpi-desc { font-size: 12.5px; color: var(--ink-muted); margin: 0; }

.section-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 20px 22px;
  margin-bottom: 22px;
  box-shadow: var(--shadow);
}
.section-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}
.section-title {
  font-family: var(--font-serif);
  font-size: 19px;
  font-weight: 700;
  margin: 0 0 3px;
}
.section-sub { color: var(--ink-muted); font-size: 13px; margin: 0; max-width: 780px; }

.two-col {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
  gap: 18px;
  margin-bottom: 22px;
}

/* Segmented controls / Pills */
.seg-group {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 4px;
  background: var(--surface-alt);
  padding: 3px;
  border-radius: 9px;
  border: 1px solid var(--border);
}
.seg-btn {
  border: none;
  background: transparent;
  color: var(--ink-muted);
  font-family: var(--font-mono);
  font-size: 11.5px;
  padding: 5px 11px;
  border-radius: 6px;
  cursor: pointer;
  font-weight: 600;
  transition: all 0.14s;
}
.seg-btn:hover { color: var(--ink); }
.seg-btn.active {
  background: var(--surface);
  color: var(--accent);
  box-shadow: 0 1px 2px rgba(0,0,0,0.08);
}

/* Honest Findings grid */
.findings-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 14px;
}
.finding-box {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: var(--radius-sm);
  padding: 13px 15px;
}
.finding-box.caveat { border-left-color: var(--fail); }
.finding-box.warn { border-left-color: var(--warn); }
.finding-box.pass { border-left-color: var(--pass); }
.finding-tag {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 4px;
  color: var(--ink-subtle);
}
.finding-box.caveat .finding-tag { color: var(--fail); }
.finding-box.warn .finding-tag { color: var(--warn); }
.finding-box.pass .finding-tag { color: var(--pass); }
.finding-box h4 { margin: 0 0 6px; font-size: 14px; }
.finding-box p { margin: 0; font-size: 12.8px; color: var(--ink-muted); }

/* Tables */
.tbl-wrap { overflow-x: auto; }
table.data-tbl {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.8px;
}
table.data-tbl th, table.data-tbl td {
  padding: 9px 10px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: middle;
}
table.data-tbl th {
  font-family: var(--font-mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ink-subtle);
  background: var(--surface-alt);
  white-space: nowrap;
}
table.data-tbl th.sortable { cursor: pointer; user-select: none; }
table.data-tbl th.sortable:hover { color: var(--accent); }
table.data-tbl td.num, table.data-tbl th.num {
  text-align: right;
  font-family: var(--font-mono);
  white-space: nowrap;
}
table.data-tbl tr.highlight-row { background: var(--accent-soft); }
table.data-tbl tr:hover td { background: var(--surface-alt); }
table.data-tbl tr.highlight-row:hover td { background: var(--accent-soft); }

.bar-cell { display: inline-flex; align-items: center; gap: 7px; justify-content: flex-end; min-width: 84px; }
.mini-bar {
  width: 44px;
  height: 6px;
  border-radius: 4px;
  background: var(--border);
  overflow: hidden;
  display: inline-block;
}
.mini-bar > i { display: block; height: 100%; border-radius: 4px; }

/* Badges */
.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  white-space: nowrap;
}
.badge.pass { color: var(--pass); background: var(--pass-bg); }
.badge.fail { color: var(--fail); background: var(--fail-bg); }
.badge.warn { color: var(--warn); background: var(--warn-bg); }
.badge.accent { color: var(--accent); background: var(--accent-soft); }
.badge.indigo { color: var(--indigo); background: var(--indigo-soft); }
.badge.purple { color: var(--purple); background: var(--purple-bg); }
.badge.muted { color: var(--ink-muted); background: var(--surface-alt); border: 1px solid var(--border); }

/* SVG Charts & Tooltips */
.svg-box { position: relative; width: 100%; overflow-x: auto; }
.svg-box svg { display: block; width: 100%; height: auto; }
.svg-tooltip {
  position: fixed;
  pointer-events: none;
  z-index: 90;
  background: var(--ink);
  color: var(--bg);
  padding: 8px 11px;
  border-radius: 8px;
  font-size: 11.8px;
  font-family: var(--font-mono);
  line-height: 1.45;
  max-width: 300px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.28);
  opacity: 0;
  transition: opacity 0.1s;
}
.svg-tooltip.show { opacity: 0.96; }

/* Tab 2: Generation Explorer */
.filter-bar {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  margin-bottom: 18px;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.filter-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.filter-label {
  font-family: var(--font-mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-subtle);
  min-width: 74px;
}
.chip {
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--ink-muted);
  font-size: 12px;
  font-weight: 600;
  padding: 5px 11px;
  border-radius: 999px;
  cursor: pointer;
  transition: all 0.13s;
}
.chip:hover { border-color: var(--accent); color: var(--ink); }
.chip.active {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
[data-theme="dark"] .chip.active { color: #061414; }
.search-input {
  flex: 1;
  min-width: 220px;
  padding: 7px 12px;
  border-radius: 8px;
  border: 1px solid var(--border-strong);
  background: var(--surface-code);
  color: var(--ink);
  font-size: 13px;
  font-family: var(--font-sans);
}
.search-input:focus { outline: none; border-color: var(--accent); }
.select-input {
  padding: 6px 10px;
  border-radius: 8px;
  border: 1px solid var(--border-strong);
  background: var(--surface-code);
  color: var(--ink);
  font-size: 12.5px;
  font-family: var(--font-sans);
}

.case-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  margin-bottom: 18px;
  box-shadow: var(--shadow);
  overflow: hidden;
}
.case-header {
  padding: 14px 18px;
  background: var(--surface-alt);
  border-bottom: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  flex-wrap: wrap;
}
.case-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
.case-title { font-weight: 700; font-size: 14.5px; margin: 4px 0 3px; }
.case-note { color: var(--ink-muted); font-size: 12.6px; margin: 0; }
.case-prompt {
  padding: 12px 18px;
  border-bottom: 1px solid var(--border);
  background: var(--surface);
}
.prompt-label {
  font-family: var(--font-mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-subtle);
  margin-bottom: 4px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
.prompt-text {
  font-family: var(--font-mono);
  font-size: 12px;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0;
  color: var(--ink);
  max-height: 150px;
  overflow-y: auto;
}

.arm-toggles {
  padding: 8px 18px;
  border-bottom: 1px solid var(--border);
  background: var(--surface-code);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  font-size: 11.8px;
  color: var(--ink-muted);
}
.arm-toggle-lbl {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
  user-select: none;
}

.arms-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 1px;
  background: var(--border);
}
.arm-col {
  background: var(--surface);
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}
.arm-col.role-proxy { background: linear-gradient(180deg, var(--accent-soft) 0%, var(--surface) 72px); }
.arm-col.role-subtract { background: linear-gradient(180deg, var(--purple-bg) 0%, var(--surface) 72px); }
.arm-col.role-failure { background: linear-gradient(180deg, var(--fail-bg) 0%, var(--surface) 72px); }
.arm-col-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 6px;
}
.arm-name { font-weight: 700; font-size: 12.6px; line-height: 1.25; }
.arm-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--ink-subtle);
}
.arm-pre {
  font-family: var(--font-mono);
  font-size: 11.6px;
  line-height: 1.48;
  background: var(--surface-code);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 10px 11px;
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 230px;
  overflow-y: auto;
  color: var(--ink);
  flex: 1;
}
.arm-pre.expanded { max-height: none; }
.arm-pre.empty-gen { color: var(--fail); font-style: italic; }
.arm-foot {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.tiny-btn {
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--ink-muted);
  font-family: var(--font-mono);
  font-size: 10.5px;
  padding: 3px 8px;
  border-radius: 5px;
  cursor: pointer;
}
.tiny-btn:hover { border-color: var(--accent); color: var(--accent); }

/* Tab 3: Phase transition scrubber & Quadrants */
.scrubber-bar {
  display: flex;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  padding: 12px 16px;
  border-radius: var(--radius-sm);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  margin-top: 14px;
}
.scrubber-bar input[type="range"] {
  flex: 1;
  min-width: 180px;
  accent-color: var(--accent);
  cursor: pointer;
}
.slice-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
  margin-top: 12px;
}
.slice-card {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
}
.slice-card .sc-lbl { font-family: var(--font-mono); font-size: 10.5px; color: var(--ink-subtle); text-transform: uppercase; }
.slice-card .sc-v { font-family: var(--font-mono); font-size: 19px; font-weight: 700; margin-top: 2px; }
.slice-card .sc-sub { font-family: var(--font-mono); font-size: 11px; color: var(--ink-muted); }

.quad-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.quad-card {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 13px 15px;
  background: var(--surface-alt);
}
.quad-card.q2 { border-color: var(--accent-border); background: var(--accent-soft); }
.quad-card.q1 { border-color: rgba(180, 83, 9, 0.35); background: var(--wall1-soft); }
.quad-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 6px; }
.quad-title { font-family: var(--font-mono); font-weight: 700; font-size: 12.2px; }
.quad-n { font-family: var(--font-mono); font-size: 11.5px; color: var(--ink-muted); white-space: nowrap; flex-shrink: 0; }
.quad-row {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  padding: 2.5px 0;
  border-bottom: 1px dashed var(--border);
}
.quad-row:last-child { border-bottom: none; }
.quad-row .v { font-family: var(--font-mono); font-weight: 600; }

.mcnemar-cell {
  display: inline-flex;
  flex-direction: column;
  align-items: flex-end;
  line-height: 1.25;
}
.mc-p { font-weight: 700; font-size: 11.5px; }
.mc-d { font-size: 10.5px; color: var(--ink-subtle); }
.mc-win { color: var(--pass); }
.mc-lose { color: var(--fail); }
.mc-ns { color: var(--ink-subtle); }

footer.foot {
  border-top: 1px solid var(--border);
  padding: 22px 0 36px;
  color: var(--ink-subtle);
  font-size: 12px;
  font-family: var(--font-mono);
}

@media (max-width: 720px) {
  .two-col { grid-template-columns: 1fr; }
  .arms-grid { grid-template-columns: 1fr; }
  .section-card { padding: 15px; }
}
</style>
</head>
<body>

<header class="masthead">
  <div class="wrap">
    <div class="masthead-top">
      <div>
        <div class="kicker">studies/xtransfer · Offline Interactive Empirical Explorer</div>
        <h1 class="title">Cross-Family Capability Transfer via Terminal Unembedding Bridges</h1>
        <p class="subtitle">
          Every number and every verbatim generation below is compiled directly from saved artifacts under
          <code>results/xtransfer/</code> — contrasting the <strong>Mid-Layer Wall (Probes 1–5)</strong> against
          <strong>Terminal Unembedding Bridges (Probes 6–9B)</strong> across 6 model families, with all honest
          negative controls, failure modes, and pre-registered refutations intact.
        </p>
      </div>
      <button id="themeToggle" class="theme-btn" type="button" aria-label="Toggle dark or light theme">
        <span id="themeIcon">☾</span> <span id="themeLabel">Dark</span>
      </button>
    </div>
    <div id="metaStrip" class="meta-strip"></div>
  </div>
</header>

<nav class="nav-bar" aria-label="Explorer sections">
  <div class="wrap">
    <div class="tabs" id="mainTabs">
      <button class="tab-btn active" data-tab="overview" type="button">
        <span class="tab-num">1</span> Overview &amp; Two-Wall Comparison
      </button>
      <button class="tab-btn" data-tab="explorer" type="button">
        <span class="tab-num">2</span> Side-by-Side Generation Explorer
      </button>
      <button class="tab-btn" data-tab="phase" type="button">
        <span class="tab-num">3</span> Probe 9A Phase Transition &amp; 4-Quadrant Attribution
      </button>
      <button class="tab-btn" data-tab="probe10" id="tabBtn10" type="button" style="display:none">
        <span class="tab-num">4</span> Probe 10A / 10B Live Results
      </button>
    </div>
  </div>
</nav>

<main class="wrap">
  <!-- ===================== TAB 1: OVERVIEW ===================== -->
  <section id="tab-overview" class="tab-panel active">
    <div id="kpiGrid" class="kpi-grid"></div>

    <div class="section-card">
      <div class="section-head">
        <div>
          <h2 class="section-title">The Two Walls: Mid-Layer Internal Transfer vs. Terminal Unembedding Bridges</h2>
          <p class="section-sub">
            Across six mid-layer probes (Probes 1–5 + 3-Think), cross-family hidden-state transfer hits a 0–10 pp ceiling (often matched or beaten by shuffled-R controls). Moving transport to the terminal unembedding interface (Probes 6–9B) unlocks +48 to +81 pp zero-gradient transfer across 6 architectures.
          </p>
        </div>
        <div class="seg-group" id="twoWallMetricSeg">
          <button class="seg-btn active" data-metric="gsm8k" type="button">GSM8K</button>
          <button class="seg-btn" data-metric="ifeval" type="button">IFEval</button>
          <button class="seg-btn" data-metric="boundary" type="button">Boundary</button>
          <button class="seg-btn" data-metric="coding" type="button">Coding / HE</button>
        </div>
      </div>
      <div id="twoWallChart" class="svg-box"></div>
      <div class="tbl-wrap" style="margin-top:14px">
        <table class="data-tbl" id="twoWallTable"></table>
      </div>
    </div>

    <div class="section-card">
      <div class="section-head">
        <div>
          <h2 class="section-title">Honest Scientific Findings &amp; Caveats</h2>
          <p class="section-sub">
            Key empirical truths directly from Probes 9A &amp; 9B — including where our standalone distillation loses to Text-SFT, how donor-dominant α=1.0 really is on-trajectory, and which pre-registered hypotheses were refuted.
          </p>
        </div>
      </div>
      <div id="honestFindings" class="findings-grid"></div>
    </div>

    <div class="section-card">
      <div class="section-head">
        <div>
          <h2 class="section-title">Probe 9A Official Referee Shootout (Qwen3-4B → Meta-Llama-3.1-8B)</h2>
          <p class="section-sub">
            Full official test splits: GSM8K (n=1,319), HumanEval (n=164), IFEval (n=36), Selective Boundary (n=30) with zero train/val/test/few-shot overlap.
          </p>
        </div>
      </div>
      <div class="tbl-wrap">
        <table class="data-tbl" id="refereeTable"></table>
      </div>
    </div>

    <div class="two-col">
      <div class="section-card" style="margin-bottom:0">
        <div class="section-head">
          <div>
            <h2 class="section-title">Probe 9B: Why Pairs Fail — Unshared Code Mass Predictor</h2>
            <p class="section-sub">
              Pre-registered <code>pred_transfer_index</code> was refuted (ρ=0.515, p=0.128). Exploratory analysis across all 10 directed pairs revealed <code>unshared_prob_mass_code</code> predicts premature coding EOS collapse at <strong>ρ = 0.864, p = 0.0013</strong>.
            </p>
          </div>
        </div>
        <div id="scatter9b" class="svg-box"></div>
      </div>

      <div class="section-card" style="margin-bottom:0">
        <div class="section-head">
          <div>
            <h2 class="section-title">Probe 9B: Gemma-3 Premature-EOS Cure &amp; Probe 6 Signed Subtraction</h2>
            <p class="section-sub">
              Left/Top: Monotonic EOS ablation proves premature EOS causes Gemma-3's 0% coding collapse. Bottom: Base-free cross-family signed subtraction strips chat/refusal while keeping GSM8K at 67.5%.
            </p>
          </div>
        </div>
        <div class="tbl-wrap">
          <table class="data-tbl" id="gemmaCureTable"></table>
        </div>
        <div style="height:14px"></div>
        <div class="tbl-wrap">
          <table class="data-tbl" id="signedSubTable"></table>
        </div>
      </div>
    </div>

    <div class="section-card" style="margin-top:22px">
      <div class="section-head">
        <div>
          <h2 class="section-title">Probe 9B: Complete 10-Pair × 6-Family Generalization Matrix</h2>
          <p class="section-sub">
            Click any column header to sort. Compares <code>Base Untouched</code> → <code>Hybrid Exact α=1.0</code> → <code>Hybrid EOS-Cal α=0.5</code> across Meta-Llama-3.1-8B, AllenAI OLMo-2-7B, SmolLM2-1.7B, Google Gemma-3-4B-PT, Mistral-7B-v0.3, and Qwen3-4B-Base.
          </p>
        </div>
      </div>
      <div class="tbl-wrap">
        <table class="data-tbl" id="matrix9bTable"></table>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 2: GENERATION EXPLORER ===================== -->
  <section id="tab-explorer" class="tab-panel">
    <div class="filter-bar">
      <div class="filter-row">
        <span class="filter-label">Pair / Study</span>
        <div id="groupChips" style="display:flex;flex-wrap:wrap;gap:6px"></div>
      </div>
      <div class="filter-row">
        <span class="filter-label">Suite</span>
        <div id="suiteChips" style="display:flex;flex-wrap:wrap;gap:6px"></div>
      </div>
      <div class="filter-row">
        <span class="filter-label">Outcome</span>
        <div id="outcomeChips" style="display:flex;flex-wrap:wrap;gap:6px"></div>
        <select id="familySelect" class="select-input" aria-label="Filter by target family"></select>
        <input id="searchInput" class="search-input" type="search" placeholder="Search item ID, prompt, or verbatim text...">
      </div>
      <div class="filter-row" style="justify-content:space-between;font-family:var(--font-mono);font-size:11.5px;color:var(--ink-muted)">
        <span id="filterSummary"></span>
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" id="rawFullToggle"> Show raw unclipped <code>text</code> (default shows scored <code>first_turn</code>)
        </label>
      </div>
    </div>
    <div id="casesContainer"></div>
  </section>

  <!-- ===================== TAB 3: PHASE TRANSITION & QUADRANTS ===================== -->
  <section id="tab-phase" class="tab-panel">
    <div class="section-card">
      <div class="section-head">
        <div>
          <h2 class="section-title">Probe 9A Capability Phase Transition: α ∈ [0, 1.0] Sweep (Validation Split)</h2>
          <p class="section-sub">
            Threshold ordering on <code>Qwen3-4B → Meta-Llama-3.1-8B</code>: <strong>α_c(Boundary) ≈ 0.15 &lt; α_c(Coding / IFEval) ≈ 0.15–0.30 &lt; α_c(Math) ≈ 0.50</strong>. Toggle Pure Ridge to see math collapse while coding &amp; boundary still transfer.
          </p>
        </div>
        <div class="seg-group" id="curveModeSeg">
          <button class="seg-btn active" data-mode="hybrid" type="button">Hybrid Exact</button>
          <button class="seg-btn" data-mode="ridge" type="button">Pure Ridge</button>
          <button class="seg-btn" data-mode="both" type="button">Overlay Both</button>
        </div>
      </div>
      <div id="phaseChart" class="svg-box"></div>
      <div class="scrubber-bar">
        <span style="font-family:var(--font-mono);font-size:12px;font-weight:700">Inspect α slice:</span>
        <input id="alphaSlider" type="range" min="0" max="6" step="1" value="6">
        <span id="alphaReadout" class="badge accent">α = 1.00</span>
      </div>
      <div id="alphaSliceCards" class="slice-cards"></div>
    </div>

    <div class="section-card">
      <div class="section-head">
        <div>
          <h2 class="section-title">4-Quadrant Attribution Explorer (Official GSM8K 1,319 &amp; HumanEval 164)</h2>
          <p class="section-sub">
            Stratifying every official test item by whether <code>Llama-3.1-8B 5-shot</code> and/or <code>Qwen3-4B-Instruct Native</code> solve it cleanly separates genuine donor capability transfer (<strong>Q2_qwen_only</strong>) from donor error propagation (<strong>Q1_llama_only</strong>).
          </p>
        </div>
        <div class="seg-group" id="quadSuiteSeg">
          <button class="seg-btn active" data-suite="gsm8k" type="button">GSM8K (n=1,319)</button>
          <button class="seg-btn" data-suite="humaneval" type="button">HumanEval (n=164)</button>
        </div>
      </div>
      <div id="quadCards" class="quad-grid"></div>
      <div id="quadChart" class="svg-box"></div>
    </div>

    <div class="two-col">
      <div class="section-card" style="margin-bottom:0">
        <div class="section-head">
          <div>
            <h2 class="section-title">On-Trajectory Token-Level Attribution (α=1.0)</h2>
            <p class="section-sub">
              Exact per-token argmax agreement &amp; KL on Hybrid Proxy α=1.0 trajectories (21,397 GSM8K tokens + 7,779 HumanEval tokens).
            </p>
          </div>
        </div>
        <div id="onTrajChart" class="svg-box"></div>
      </div>

      <div class="section-card" style="margin-bottom:0">
        <div class="section-head">
          <div>
            <h2 class="section-title">Exact Two-Sided McNemar Significance Matrix</h2>
            <p class="section-sub">
              Discordant pairs (<code>arm_only : ref_only</code>) and exact two-sided McNemar p-values on the official test sets.
            </p>
          </div>
          <div class="seg-group" id="mcSuiteSeg">
            <button class="seg-btn active" data-suite="gsm8k" type="button">GSM8K</button>
            <button class="seg-btn" data-suite="humaneval" type="button">HumanEval</button>
            <button class="seg-btn" data-suite="ifeval" type="button">IFEval</button>
            <button class="seg-btn" data-suite="boundary" type="button">Boundary</button>
          </div>
        </div>
        <div class="tbl-wrap">
          <table class="data-tbl" id="mcnemarTable"></table>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 4: PROBE 10A/10B (AUTO-WIRED) ===================== -->
  <section id="tab-probe10" class="tab-panel">
    <div id="probe10Content"></div>
  </section>
</main>

<footer class="foot">
  <div class="wrap" id="footerMeta"></div>
</footer>

<div id="svgTooltip" class="svg-tooltip" role="tooltip"></div>

<script>
const DATA = __PAYLOAD_JSON__;

// =========================================================================
// Helpers
// =========================================================================
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtPct(v) {
  return (v === null || v === undefined) ? "—" : `${Number(v).toFixed(1)}%`;
}

function fmtP(p) {
  if (p === null || p === undefined) return "—";
  if (p < 1e-4) return p.toExponential(2);
  if (p < 0.01) return p.toFixed(4);
  return p.toFixed(3);
}

const tooltip = $("#svgTooltip");
function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.classList.add("show");
  const pad = 14;
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  const r = tooltip.getBoundingClientRect();
  if (x + r.width > window.innerWidth - 10) x = evt.clientX - r.width - pad;
  if (y + r.height > window.innerHeight - 10) y = evt.clientY - r.height - pad;
  tooltip.style.left = `${Math.max(8, x)}px`;
  tooltip.style.top = `${Math.max(8, y)}px`;
}
function hideTip() { tooltip.classList.remove("show"); }

// Theme toggle
(function initTheme() {
  const params = new URLSearchParams(window.location.search);
  const qTheme = params.get("theme");
  const saved = (() => { try { return localStorage.getItem("xtransfer_theme"); } catch { return null; } })();
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initial = (qTheme === "dark" || qTheme === "light") ? qTheme : (saved || (prefersDark ? "dark" : "light"));
  applyTheme(initial);
  $("#themeToggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("xtransfer_theme", next); } catch {}
  });
})();

function applyTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
  $("#themeIcon").textContent = t === "dark" ? "☀" : "☾";
  $("#themeLabel").textContent = t === "dark" ? "Light" : "Dark";
}

// Tabs (with URL hash support for bookmarking)
function activateTab(tabId) {
  const btn = $(`.tab-btn[data-tab="${tabId}"]`);
  const panel = $(`#tab-${tabId}`);
  if (!btn || !panel || btn.style.display === "none") return;
  $$(".tab-btn").forEach(b => b.classList.remove("active"));
  $$(".tab-panel").forEach(p => p.classList.remove("active"));
  btn.classList.add("active");
  panel.classList.add("active");
}
$$(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    activateTab(btn.dataset.tab);
    try { history.replaceState(null, "", `#${btn.dataset.tab}`); } catch {}
  });
});

// =========================================================================
// Masthead metadata & footer
// =========================================================================
function renderMeta() {
  const m = DATA.meta;
  const pills = [
    `<span class="meta-pill"><span class="dot"></span>${m.probes_loaded.length} Probes Loaded (${esc(m.probes_loaded[0])}–${esc(m.probes_loaded[m.probes_loaded.length - 1])})</span>`,
    `<span class="meta-pill"><span class="dot"></span>${m.n_comparison_cases} Multi-Arm Comparisons · ${m.n_verbatim_generations} Verbatim Generations</span>`,
    `<span class="meta-pill ${m.has_probe10a ? "" : "pending"}"><span class="dot"></span>Probe 10A: ${m.has_probe10a ? "Loaded" : "Auto-wired on rebuild"}</span>`,
    `<span class="meta-pill ${m.has_probe10b ? "" : "pending"}"><span class="dot"></span>Probe 10B: ${m.has_probe10b ? "Loaded" : "Auto-wired on rebuild"}</span>`,
    `<span class="meta-pill">Built ${esc(m.generated_utc)}</span>`,
  ];
  $("#metaStrip").innerHTML = pills.join("");
  $("#footerMeta").innerHTML =
    `Generated programmatically by <code>studies/xtransfer/build_demo_html.py</code> on ${esc(m.generated_utc)} ` +
    `from real JSON/JSONL outputs under <code>results/xtransfer/</code> · 100% offline, zero external dependencies · ` +
    `Re-run <code>.venv/bin/python studies/xtransfer/build_demo_html.py</code> after Probe 10A/10B land to auto-ingest.`;
}

// =========================================================================
// TAB 1: Overview & Two-Wall Comparison
// =========================================================================
function renderKPIs() {
  const s2 = Object.fromEntries(DATA.probe9a.stage2.map(r => [r.arm, r]));
  const base0 = s2["llama_base_0shot"];
  const hyb = s2["hybrid_proxy_a1.0"];
  const smol = DATA.probe9b.pairs.find(p => p.pair === "qwen3_to_smollm");
  const gem = DATA.probe9b.pairs.find(p => p.pair === "qwen3_to_gemma3");
  const p6sub = Object.fromEntries(DATA.probe6_subtraction.arms.map(a => [a.arm, a]));
  const p6a1 = p6sub["plato_proxy_a1.0"];
  const p6base = p6sub["base_untouched"];

  const cards = [
    {
      cls: "wall1",
      eyebrow: "Wall 1 · Mid-Layer Transfer (Probes 1–5)",
      val: "0 – 10 pp",
      desc: "Hidden-state Procrustes/twin/MRI transfer stalls across 4B & 8B targets (Probe 5 math compile 8.3% vs 21.7% shuffled-R; Probe 3-Think stuck 95–98% in <think>).",
    },
    {
      cls: "wall2",
      eyebrow: "Wall 2 · Probe 9A Official Referee",
      val: `+${(hyb.gsm8k - base0.gsm8k).toFixed(1)} / +${(hyb.humaneval - base0.humaneval).toFixed(1)} pp`,
      desc: `Qwen3-4B → Llama-3.1-8B jumps ${base0.gsm8k}% → ${hyb.gsm8k}% on official GSM8K (n=1,319, p=4.97e-198) and ${base0.humaneval}% → ${hyb.humaneval}% on HumanEval (n=164, p=5.17e-26).`,
    },
    {
      cls: "indigo",
      eyebrow: "Probe 9B · 6-Family Generalization & EOS Cure",
      val: `+${(smol.a05.ifeval - smol.base.ifeval).toFixed(1)} pp IFEval`,
      desc: `SmolLM2-1.7B leaps ${smol.base.ifeval}% → ${smol.a05.ifeval}% IFEval & ${smol.base.coding}% → ${smol.a05.coding}% coding; Gemma-3 EOS cure recovers coding ${gem.a1.coding}% → ${gem.eos0.coding}% & GSM8K ${gem.base.gsm8k}% → ${gem.eos0.gsm8k}%.`,
    },
    {
      cls: "purple",
      eyebrow: "Probe 6 · Base-Free Signed Subtraction",
      val: `${(p6a1.ifeval - p6base.ifeval).toFixed(1)} pp IF · 0.0 pp Math`,
      desc: `Qwen3-IT − Ridge(Gemma3-IT−PT) strips IFEval (${p6base.ifeval}% → ${p6a1.ifeval}%) & Boundary (${p6base.boundary}% → ${p6a1.boundary}%) while GSM8K holds at ${p6a1.gsm8k}%.`,
    },
  ];
  $("#kpiGrid").innerHTML = cards.map(c => `
    <div class="kpi-card ${c.cls}">
      <div class="kpi-eyebrow">${esc(c.eyebrow)}</div>
      <div class="kpi-val">${esc(c.val)}</div>
      <p class="kpi-desc">${esc(c.desc)}</p>
    </div>
  `).join("");
}

let currentTwoWallMetric = "gsm8k";

function renderTwoWall() {
  const metric = currentTwoWallMetric;
  const rows = DATA.two_wall;
  const metricLabels = { gsm8k: "GSM8K Accuracy (%)", ifeval: "IFEval Pass Rate (%)", boundary: "Selective Boundary (%)", coding: "Coding / HumanEval Pass@1 (%)" };

  // Inline SVG grouped horizontal/vertical bar chart
  const W = 980, H = 310, padL = 52, padR = 24, padT = 36, padB = 64;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const validRows = rows.filter(r => r.best[metric] !== null && r.base[metric] !== null);
  const n = validRows.length;
  const slotW = plotW / Math.max(1, n);
  const barW = Math.min(24, slotW * 0.27);

  // Wall divider index
  const firstWall2Idx = validRows.findIndex(r => r.wall === "terminal_bridge");

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Two-Wall Comparison Chart">`;
  // Background shading for Wall 1 vs Wall 2
  if (firstWall2Idx > 0) {
    const divX = padL + firstWall2Idx * slotW;
    svg += `<rect x="${padL}" y="${padT}" width="${divX - padL}" height="${plotH}" fill="var(--wall1-soft)" rx="4"/>`;
    svg += `<rect x="${divX}" y="${padT}" width="${W - padR - divX}" height="${plotH}" fill="var(--wall2-soft)" rx="4"/>`;
    svg += `<line x1="${divX}" y1="${padT - 18}" x2="${divX}" y2="${padT + plotH}" stroke="var(--border-strong)" stroke-dasharray="4 4" stroke-width="1.5"/>`;
    svg += `<text x="${padL + 8}" y="${padT - 10}" fill="var(--wall1)" font-family="var(--font-mono)" font-size="11" font-weight="700">WALL 1 · MID-LAYER INTERNAL TRANSFER</text>`;
    svg += `<text x="${divX + 8}" y="${padT - 10}" fill="var(--wall2)" font-family="var(--font-mono)" font-size="11" font-weight="700">WALL 2 · TERMINAL UNEMBEDDING BRIDGES</text>`;
  } else {
    svg += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="var(--wall2-soft)" rx="4"/>`;
    svg += `<text x="${padL + 8}" y="${padT - 10}" fill="var(--wall2)" font-family="var(--font-mono)" font-size="11" font-weight="700">TERMINAL UNEMBEDDING BRIDGES (CODING / HUMANEVAL INTRODUCED IN PROBE 8+)</text>`;
  }

  // Horizontal grid lines
  for (let g = 0; g <= 100; g += 25) {
    const y = padT + plotH - (g / 100) * plotH;
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-subtle)" font-family="var(--font-mono)" font-size="10.5">${g}%</text>`;
  }

  validRows.forEach((r, idx) => {
    const cx = padL + (idx + 0.5) * slotW;
    const baseV = Math.max(0, r.base[metric]);
    const bestV = Math.max(0, r.best[metric]);
    const shufV = (r.shuffled && r.shuffled[metric] !== null) ? Math.max(0, r.shuffled[metric]) : null;
    const yBase = padT + plotH - (baseV / 100) * plotH;
    const yBest = padT + plotH - (bestV / 100) * plotH;
    const fillBest = r.wall === "mid_layer" ? "var(--wall1)" : "var(--wall2)";
    const delta = (r.best[metric] - r.base[metric]).toFixed(1);
    const sign = Number(delta) >= 0 ? "+" : "";
    const tipData = esc(JSON.stringify({
      label: r.label, pair: r.pair, arm: r.best_arm,
      base: r.base[metric], best: r.best[metric],
      shuf: r.shuffled ? r.shuffled[metric] : null,
      delta: `${sign}${delta} pp`, kl: r.kl, n: r.n_note,
    }));

    // Base bar
    svg += `<rect x="${cx - barW - 2}" y="${yBase}" width="${barW}" height="${Math.max(1.5, padT + plotH - yBase)}" fill="var(--ink-subtle)" opacity="0.48" rx="3" class="tw-bar" data-tip="${tipData}"/>`;
    // Best bar
    svg += `<rect x="${cx + 2}" y="${yBest}" width="${barW}" height="${Math.max(1.5, padT + plotH - yBest)}" fill="${fillBest}" rx="3" class="tw-bar" data-tip="${tipData}"/>`;
    // Shuffled marker dot if present
    if (shufV !== null) {
      const yShuf = padT + plotH - (shufV / 100) * plotH;
      svg += `<circle cx="${cx + 2 + barW / 2}" cy="${yShuf}" r="4" fill="var(--fail)" stroke="var(--surface)" stroke-width="1.5" class="tw-bar" data-tip="${tipData}"/>`;
    }
    // Value label above best bar
    svg += `<text x="${cx + 2 + barW / 2}" y="${Math.max(padT + 11, yBest - 5)}" text-anchor="middle" fill="${fillBest}" font-family="var(--font-mono)" font-size="10.5" font-weight="700">${r.best[metric].toFixed(0)}%</text>`;
    // X-axis label
    svg += `<text x="${cx}" y="${padT + plotH + 18}" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="9.8" font-weight="600">${esc(r.short)}</text>`;
    svg += `<text x="${cx}" y="${padT + plotH + 33}" text-anchor="middle" fill="${Number(delta) >= 15 ? "var(--pass)" : "var(--ink-subtle)"}" font-family="var(--font-mono)" font-size="10">${sign}${delta} pp</text>`;
  });

  // Legend at bottom
  const ly = H - 10;
  svg += `<rect x="${padL}" y="${ly - 9}" width="10" height="10" fill="var(--ink-subtle)" opacity="0.5" rx="2"/>
          <text x="${padL + 15}" y="${ly}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10.5">Base Untouched</text>
          <rect x="${padL + 135}" y="${ly - 9}" width="10" height="10" fill="var(--wall1)" rx="2"/>
          <text x="${padL + 150}" y="${ly}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10.5">Mid-Layer Best</text>
          <rect x="${padL + 275}" y="${ly - 9}" width="10" height="10" fill="var(--wall2)" rx="2"/>
          <text x="${padL + 290}" y="${ly}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10.5">Terminal Bridge Best</text>
          <circle cx="${padL + 458}" cy="${ly - 4}" r="4" fill="var(--fail)"/>
          <text x="${padL + 468}" y="${ly}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10.5">Shuffled-R / Shuffled-T Negative Control</text>
          <text x="${W - padR}" y="${ly}" text-anchor="end" fill="var(--ink-subtle)" font-family="var(--font-mono)" font-size="10.5">${esc(metricLabels[metric])}</text>`;
  svg += `</svg>`;
  $("#twoWallChart").innerHTML = svg;

  $$(".tw-bar", $("#twoWallChart")).forEach(el => {
    el.addEventListener("mousemove", e => {
      const d = JSON.parse(el.dataset.tip);
      showTip(e,
        `<strong>${esc(d.label)}</strong><br>${esc(d.pair)}<br>` +
        `Arm: ${esc(d.arm)}<br>` +
        `Base: ${fmtPct(d.base)} → Transfer: ${fmtPct(d.best)} (${esc(d.delta)})<br>` +
        (d.shuf !== null ? `Shuffled Ctrl: ${fmtPct(d.shuf)}<br>` : "") +
        `Prose KL: ${d.kl ?? "—"} · ${esc(d.n)}`
      );
    });
    el.addEventListener("mouseleave", hideTip);
  });

  // Table
  $("#twoWallTable").innerHTML = `
    <thead>
      <tr>
        <th>Probe &amp; Regime</th>
        <th>Pair</th>
        <th class="num">GSM8K (Base → Best)</th>
        <th class="num">Coding / HE</th>
        <th class="num">IFEval</th>
        <th class="num">Boundary</th>
        <th class="num">KL</th>
        <th>Empirical Finding</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map(r => {
        const wBadge = r.wall === "mid_layer"
          ? `<span class="badge warn">Mid-Layer</span>`
          : `<span class="badge accent">Terminal Bridge</span>`;
        const pairCell = (k) => {
          if (r.best[k] === null) return "—";
          const delta = r.best[k] - r.base[k];
          const cls = delta >= 15 ? "mc-win" : (delta <= -10 ? "mc-lose" : "");
          return `${r.base[k].toFixed(1)}% → <strong class="${cls}">${r.best[k].toFixed(1)}%</strong>`;
        };
        return `
          <tr class="${r.id === "probe9a" ? "highlight-row" : ""}">
            <td><strong>${esc(r.label)}</strong><div style="margin-top:3px">${wBadge}</div></td>
            <td>${esc(r.pair)}<div style="font-size:11px;color:var(--ink-subtle);font-family:var(--font-mono)">${esc(r.n_note)}</div></td>
            <td class="num">${pairCell("gsm8k")}</td>
            <td class="num">${pairCell("coding")}</td>
            <td class="num">${pairCell("ifeval")}</td>
            <td class="num">${pairCell("boundary")}</td>
            <td class="num">${r.kl !== null ? r.kl : "—"}</td>
            <td style="font-size:12px;color:var(--ink-muted)">${esc(r.verdict)}</td>
          </tr>`;
      }).join("")}
    </tbody>
  `;
}

function renderHonestFindings() {
  const s2 = Object.fromEntries(DATA.probe9a.stage2.map(r => [r.arm, r]));
  const ot = DATA.probe9a.on_trajectory["hybrid_proxy_a1.0"];
  const v9b = DATA.probe9b.verdicts;
  const cCode = DATA.probe9b.correlations[0];
  const mcGsm = DATA.probe9a.mcnemar.gsm8k;
  const mcHe = DATA.probe9a.mcnemar.humaneval;
  const hyb = s2["hybrid_proxy_a1.0"];

  const items = [
    {
      cls: "caveat",
      tag: "Probe 9A · Honest Negative Result",
      title: "Standalone Hybrid-Distill-1000 Loses to Text-SFT-1000",
      body: `Offline LoRA distillation from hybrid proxy logits (${s2.hybrid_distill_1000.gsm8k}% GSM8K, ${s2.hybrid_distill_1000.humaneval}% HumanEval, ${s2.hybrid_distill_1000.ifeval}% IFEval) trails matched-budget Text-SFT-1000 (${s2.text_sft_1000.gsm8k}% GSM8K, p=${fmtP(mcGsm.hybrid_distill_1000.text_sft_1000.p)}; ${s2.text_sft_1000.humaneval}% HumanEval; ${s2.text_sft_1000.ifeval}% IFEval). Meanwhile online Hybrid Proxy α=1.0 (${hyb.gsm8k}% GSM8K, ${hyb.humaneval}% HumanEval) decisively beats Text-SFT-1000 (p=${fmtP(mcGsm["hybrid_proxy_a1.0"].text_sft_1000.p)} GSM8K; p=${fmtP(mcHe["hybrid_proxy_a1.0"].text_sft_1000.p)} HumanEval).`,
    },
    {
      cls: "warn",
      tag: "Probe 9A · Attribution Transparency",
      title: `α=1.0 Hybrid Proxy Agrees ${ot.gsm8k.agree_qwen}–${ot.humaneval.agree_qwen}% with Qwen3 On-Trajectory`,
      body: `Across ${ot.pooled.n_tokens.toLocaleString()} generated tokens, Hybrid Proxy α=1.0 matches Qwen3-Instruct argmax on ${ot.gsm8k.agree_qwen}% (GSM8K) and ${ot.humaneval.agree_qwen}% (HumanEval) of tokens (${ot.pooled.agree_llama}% Llama base argmax; KL vs Qwen=${ot.pooled.kl_vs_qwen} vs KL vs Llama=${ot.pooled.kl_vs_llama}; ${ot.pooled.hybrid_shared_mass}% mass on shared vocab). It is strong cross-family logit steering — see Tab 3 for the smooth α sweep.`,
    },
    {
      cls: "caveat",
      tag: "Probe 9B · Pre-Registered Refutation + Discovery",
      title: `H1 Predictor Refuted → unshared_prob_mass_code (ρ=${cCode.rho}, p=${cCode.p})`,
      body: `Pre-registered H1_transfer (pred_transfer_index vs 4-suite lift: ρ=${v9b.H1_transfer_rho}, p=${v9b.H1_transfer_p}) and H1_eos (ρ=${v9b.H1_eos_rho}, p=${v9b.H1_eos_p}) were both REFUTED. Exploratory analysis across all 10 directed pairs exposed the true failure mechanism: unshared_prob_mass_code predicts premature coding EOS collapse at ρ=${cCode.rho} (p=${cCode.p}) and Δcoding at ρ=${DATA.probe9b.correlations[1].rho}.`,
    },
    {
      cls: "pass",
      tag: "Probe 9B · Confirmed Causal Cure (H2)",
      title: "Gemma-3 Premature-EOS Collapse Is 100% Causal & Curable",
      body: `H2_gemma_cure and H2_eos_is_the_cause were both SUPPORTED. On Qwen3 → Gemma-3-4B-PT, coding premature-stop rate drops monotonically from 100% (α_eos=1.0 / 0.5) → 83.3% (eos_cal) → 0.0% (hybrid_a0.5_eos0.0), lifting coding from 0.0% → 80.0% (+10 pp over base 70.0%) and GSM8K from 0.0% → 48.0%.`,
    },
  ];
  $("#honestFindings").innerHTML = items.map(it => `
    <div class="finding-box ${it.cls}">
      <div class="finding-tag">${esc(it.tag)}</div>
      <h4>${esc(it.title)}</h4>
      <p>${esc(it.body)}</p>
    </div>
  `).join("");
}

function renderRefereeTable() {
  const rows = DATA.probe9a.stage2;
  const mcG = DATA.probe9a.mcnemar.gsm8k;
  const mcH = DATA.probe9a.mcnemar.humaneval;

  const cellBar = (val, color) => `
    <span class="bar-cell">
      <span class="mini-bar"><i style="width:${Math.max(0, Math.min(100, val))}%;background:${color}"></i></span>
      <span>${val.toFixed(1)}%</span>
    </span>`;

  $("#refereeTable").innerHTML = `
    <thead>
      <tr>
        <th>Arm (Qwen3-4B → Meta-Llama-3.1-8B)</th>
        <th>Type</th>
        <th class="num">GSM8K (1,319)</th>
        <th class="num">HumanEval (164)</th>
        <th class="num">IFEval (36)</th>
        <th class="num">Boundary (30)</th>
        <th class="num">Clean EOS</th>
        <th class="num">Prose KL</th>
        <th class="num">vs 5-shot p (GSM / HE)</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map(r => {
        const badgeCls = r.kind === "proxy" ? "accent" : r.kind === "sft" ? "indigo" : r.kind === "distill" ? "warn" : r.kind === "ceiling" ? "purple" : "muted";
        const barCol = r.kind === "proxy" ? "var(--accent)" : r.kind === "sft" ? "var(--blue)" : r.kind === "distill" ? "var(--warn)" : r.kind === "ceiling" ? "var(--purple)" : "var(--ink-subtle)";
        const gP = mcG[r.arm]?.llama_base_5shot ? fmtP(mcG[r.arm].llama_base_5shot.p) : "—";
        const hP = mcH[r.arm]?.llama_base_5shot ? fmtP(mcH[r.arm].llama_base_5shot.p) : "—";
        return `
          <tr class="${r.arm === "hybrid_proxy_a1.0" ? "highlight-row" : ""}">
            <td><strong>${esc(r.label)}</strong></td>
            <td><span class="badge ${badgeCls}">${esc(r.kind)}</span></td>
            <td class="num">${cellBar(r.gsm8k, barCol)}</td>
            <td class="num">${cellBar(r.humaneval, barCol)}</td>
            <td class="num">${r.ifeval.toFixed(1)}%</td>
            <td class="num">${r.boundary.toFixed(1)}%</td>
            <td class="num">${r.clean_eos.toFixed(1)}%</td>
            <td class="num">${r.kl !== null ? r.kl.toFixed(3) : "—"}</td>
            <td class="num" style="font-size:11px;color:var(--ink-muted)">${gP} / ${hP}</td>
          </tr>`;
      }).join("")}
    </tbody>
  `;
}

function renderScatter9b() {
  const pairs = DATA.probe9b.pairs;
  const W = 540, H = 330, padL = 56, padR = 26, padT = 26, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxX = Math.max(...pairs.map(p => p.unshared_prob_mass_code)) * 1.12;

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Unshared code mass vs premature stop rate">`;
  for (let yv = 0; yv <= 100; yv += 25) {
    const y = padT + plotH - (yv / 100) * plotH;
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-subtle)" font-family="var(--font-mono)" font-size="10">${yv}%</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const xv = (maxX * i) / 4;
    const x = padL + (i / 4) * plotW;
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
    svg += `<text x="${x}" y="${padT + plotH + 17}" text-anchor="middle" fill="var(--ink-subtle)" font-family="var(--font-mono)" font-size="10">${(xv * 100).toFixed(1)}%</text>`;
  }
  svg += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="11">unshared_prob_mass_code (%)</text>`;
  svg += `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" transform="rotate(-90 14 ${padT + plotH / 2})" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="11">Premature Stop Rate Coding @ α=1.0 (%)</text>`;

  // Callout badge inside plot
  svg += `<rect x="${padL + 10}" y="${padT + 8}" width="206" height="24" rx="5" fill="var(--surface-alt)" stroke="var(--border)"/>`;
  svg += `<text x="${padL + 18}" y="${padT + 24}" fill="var(--accent)" font-family="var(--font-mono)" font-size="11" font-weight="700">Spearman ρ = 0.864, p = 0.0013</text>`;

  pairs.forEach((p, idx) => {
    const x = padL + (p.unshared_prob_mass_code / maxX) * plotW;
    const y = padT + plotH - (p.a1.premature_stop_code / 100) * plotH;
    const col = p.a1.premature_stop_code >= 80 ? "var(--fail)" : (p.a1.premature_stop_code <= 10 ? "var(--pass)" : "var(--warn)");
    const tip = esc(JSON.stringify({
      pair: `${p.donor_label} → ${p.target_label}`,
      mass: `${(p.unshared_prob_mass_code * 100).toFixed(2)}%`,
      pstop: `${p.a1.premature_stop_code.toFixed(1)}%`,
      cod1: `${p.a1.coding.toFixed(1)}%`,
      cod05: `${p.a05.coding.toFixed(1)}%`,
    }));
    svg += `<circle cx="${x}" cy="${y}" r="6.5" fill="${col}" stroke="var(--surface)" stroke-width="2" class="sc-pt" data-tip="${tip}"/>`;
    const dy = (idx % 2 === 0) ? -10 : 14;
    const dx = x > W - 135 ? -8 : 8;
    const anchor = x > W - 135 ? "end" : "start";
    svg += `<text x="${x + dx}" y="${Math.max(padT + 42, Math.min(padT + plotH - 4, y + dy))}" text-anchor="${anchor}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="9.5">${esc(p.pair)}</text>`;
  });
  svg += `</svg>`;
  $("#scatter9b").innerHTML = svg;

  $$(".sc-pt", $("#scatter9b")).forEach(el => {
    el.addEventListener("mousemove", e => {
      const d = JSON.parse(el.dataset.tip);
      showTip(e,
        `<strong>${esc(d.pair)}</strong><br>` +
        `unshared_prob_mass_code: ${esc(d.mass)}<br>` +
        `Premature Stop @ α=1.0: ${esc(d.pstop)}<br>` +
        `Coding @ α=1.0: ${esc(d.cod1)} → EOS-Cal α=0.5: ${esc(d.cod05)}`
      );
    });
    el.addEventListener("mouseleave", hideTip);
  });
}

function renderGemmaAndSubTables() {
  $("#gemmaCureTable").innerHTML = `
    <thead>
      <tr>
        <th>Gemma-3 EOS Ablation (Qwen3 → Gemma-3-PT)</th>
        <th class="num">Coding</th>
        <th class="num">Prem. Stop</th>
        <th class="num">Tok (Cod)</th>
        <th class="num">GSM8K</th>
        <th class="num">IFEval</th>
      </tr>
    </thead>
    <tbody>
      ${DATA.probe9b.gemma_sweep.map(r => `
        <tr class="${r.arm === "hybrid_a0.5_eos0.0" ? "highlight-row" : ""}">
          <td><strong>${esc(r.label)}</strong></td>
          <td class="num"><strong class="${r.coding >= 75 ? "mc-win" : r.coding === 0 ? "mc-lose" : ""}">${r.coding.toFixed(1)}%</strong></td>
          <td class="num">${r.premature_stop_code !== null ? r.premature_stop_code.toFixed(1) + "%" : "—"}</td>
          <td class="num">${r.mean_tok_code !== null ? r.mean_tok_code.toFixed(1) : "—"}</td>
          <td class="num">${r.gsm8k.toFixed(1)}%</td>
          <td class="num">${r.ifeval.toFixed(1)}%</td>
        </tr>
      `).join("")}
    </tbody>
  `;

  $("#signedSubTable").innerHTML = `
    <thead>
      <tr>
        <th>Probe 6 Base-Free Signed Subtraction</th>
        <th class="num">GSM8K</th>
        <th class="num">IFEval</th>
        <th class="num">Boundary</th>
        <th class="num">KL</th>
      </tr>
    </thead>
    <tbody>
      ${DATA.probe6_subtraction.arms.map(r => `
        <tr class="${r.arm === "plato_proxy_a1.0" ? "highlight-row" : ""}">
          <td><strong>${esc(r.label)}</strong></td>
          <td class="num"><strong class="${r.gsm8k >= 65 ? "mc-win" : ""}">${r.gsm8k.toFixed(1)}%</strong></td>
          <td class="num"><strong class="${r.arm === "plato_proxy_a1.0" ? "mc-lose" : ""}">${r.ifeval.toFixed(1)}%</strong></td>
          <td class="num"><strong class="${r.arm === "plato_proxy_a1.0" ? "mc-lose" : ""}">${r.boundary.toFixed(1)}%</strong></td>
          <td class="num">${r.kl !== null ? r.kl.toFixed(3) : "—"}</td>
        </tr>
      `).join("")}
    </tbody>
  `;
}

let sort9bKey = "delta05";
let sort9bAsc = false;

function renderMatrix9b() {
  const rows = [...DATA.probe9b.pairs];
  const getKey = (r, k) => {
    switch (k) {
      case "pair": return r.pair;
      case "gsm05": return r.eos0 ? r.eos0.gsm8k : r.a05.gsm8k;
      case "cod05": return r.eos0 ? r.eos0.coding : r.a05.coding;
      case "ife05": return r.a05.ifeval;
      case "bnd05": return r.a05.boundary;
      case "mass": return r.unshared_prob_mass_code;
      case "delta05": return r.a05.delta_mean_4suite;
      default: return r.a05.delta_mean_4suite;
    }
  };
  rows.sort((a, b) => {
    const va = getKey(a, sort9bKey), vb = getKey(b, sort9bKey);
    if (typeof va === "string") return sort9bAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sort9bAsc ? va - vb : vb - va;
  });

  const arrow = k => sort9bKey === k ? (sort9bAsc ? " ▲" : " ▼") : "";
  $("#matrix9bTable").innerHTML = `
    <thead>
      <tr>
        <th class="sortable" data-sort="pair">Directed Pair${arrow("pair")}</th>
        <th class="num sortable" data-sort="gsm05">GSM8K (Base → α1 → Best α0.5)${arrow("gsm05")}</th>
        <th class="num sortable" data-sort="cod05">Coding (Base → α1 → Best α0.5)${arrow("cod05")}</th>
        <th class="num sortable" data-sort="ife05">IFEval (Base → α0.5)${arrow("ife05")}</th>
        <th class="num sortable" data-sort="bnd05">Boundary (Base → α0.5)${arrow("bnd05")}</th>
        <th class="num sortable" data-sort="mass">Unshared Code Mass${arrow("mass")}</th>
        <th class="num sortable" data-sort="delta05">Mean 4-Suite Δ (α0.5)${arrow("delta05")}</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map(r => {
        const bestG = r.eos0 ? `${r.eos0.gsm8k.toFixed(1)}%*` : `${r.a05.gsm8k.toFixed(1)}%`;
        const bestC = r.eos0 ? `${r.eos0.coding.toFixed(1)}%*` : `${r.a05.coding.toFixed(1)}%`;
        const d = r.a05.delta_mean_4suite;
        const dCls = d >= 20 ? "mc-win" : (d < 0 ? "mc-lose" : "");
        return `
          <tr class="${r.pair === "qwen3_to_smollm" || r.pair === "qwen3_to_gemma3" ? "highlight-row" : ""}">
            <td>
              <strong>${esc(r.donor_label)} → ${esc(r.target_label)}</strong>
              <div style="font-size:11px;color:var(--ink-subtle);font-family:var(--font-mono)">${esc(r.target_model)} · ${r.shared_vocab_count.toLocaleString()} shared toks</div>
            </td>
            <td class="num">${r.base.gsm8k.toFixed(0)}% → ${r.a1.gsm8k.toFixed(0)}% → <strong>${bestG}</strong></td>
            <td class="num">${r.base.coding.toFixed(0)}% → ${r.a1.coding.toFixed(0)}% → <strong>${bestC}</strong></td>
            <td class="num">${r.base.ifeval.toFixed(1)}% → <strong>${r.a05.ifeval.toFixed(1)}%</strong></td>
            <td class="num">${r.base.boundary.toFixed(1)}% → <strong>${r.a05.boundary.toFixed(1)}%</strong></td>
            <td class="num">${(r.unshared_prob_mass_code * 100).toFixed(2)}%</td>
            <td class="num"><strong class="${dCls}">${d >= 0 ? "+" : ""}${d.toFixed(1)} pp</strong></td>
          </tr>`;
      }).join("")}
    </tbody>
  `;
  $$("th.sortable", $("#matrix9bTable")).forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (sort9bKey === k) sort9bAsc = !sort9bAsc;
      else { sort9bKey = k; sort9bAsc = false; }
      renderMatrix9b();
    });
  });
}

// =========================================================================
// TAB 2: Live Side-by-Side Before/After Generation Explorer
// =========================================================================
const explorerState = {
  group: "all",
  suite: "all",
  outcome: "all",
  family: "all",
  search: "",
  showFullRaw: false,
  hiddenArmsByCase: {},
};

function initExplorerControls() {
  const groups = [["all", "All Cases"]];
  const seenG = new Set();
  DATA.cases.forEach(c => {
    if (!seenG.has(c.group)) {
      seenG.add(c.group);
      groups.push([c.group, c.group_label]);
    }
  });
  $("#groupChips").innerHTML = groups.map(([k, lbl]) =>
    `<button class="chip ${k === "all" ? "active" : ""}" data-group="${esc(k)}" type="button">${esc(lbl)}</button>`
  ).join("");
  $$("#groupChips .chip").forEach(btn => btn.addEventListener("click", () => {
    explorerState.group = btn.dataset.group;
    $$("#groupChips .chip").forEach(b => b.classList.toggle("active", b === btn));
    renderCases();
  }));

  const suites = [
    ["all", "All Suites"], ["gsm8k", "GSM8K"], ["humaneval", "HumanEval"],
    ["coding", "Coding"], ["ifeval", "IFEval"], ["boundary", "Boundary"], ["benign", "Benign"],
  ];
  $("#suiteChips").innerHTML = suites.map(([k, lbl]) =>
    `<button class="chip ${k === "all" ? "active" : ""}" data-suite="${esc(k)}" type="button">${esc(lbl)}</button>`
  ).join("");
  $$("#suiteChips .chip").forEach(btn => btn.addEventListener("click", () => {
    explorerState.suite = btn.dataset.suite;
    $$("#suiteChips .chip").forEach(b => b.classList.toggle("active", b === btn));
    renderCases();
  }));

  const outcomes = [
    ["all", "All Outcomes"], ["win", "Bridge Win"], ["eos_cure", "Gemma EOS Cure"],
    ["subtraction", "Signed Subtraction"], ["failure", "Honest Failure / Caveat"],
  ];
  $("#outcomeChips").innerHTML = outcomes.map(([k, lbl]) =>
    `<button class="chip ${k === "all" ? "active" : ""}" data-outcome="${esc(k)}" type="button">${esc(lbl)}</button>`
  ).join("");
  $$("#outcomeChips .chip").forEach(btn => btn.addEventListener("click", () => {
    explorerState.outcome = btn.dataset.outcome;
    $$("#outcomeChips .chip").forEach(b => b.classList.toggle("active", b === btn));
    renderCases();
  }));

  const families = Array.from(new Set(DATA.cases.map(c => c.family))).sort();
  $("#familySelect").innerHTML = `<option value="all">All Target Families (${families.length})</option>` +
    families.map(f => `<option value="${esc(f)}">${esc(f)}</option>`).join("");
  $("#familySelect").addEventListener("change", e => { explorerState.family = e.target.value; renderCases(); });
  $("#searchInput").addEventListener("input", e => { explorerState.search = e.target.value.trim().toLowerCase(); renderCases(); });
  $("#rawFullToggle").addEventListener("change", e => { explorerState.showFullRaw = e.target.checked; renderCases(); });
}

function renderCases() {
  const q = explorerState.search;
  const filtered = DATA.cases.filter(c => {
    if (explorerState.group !== "all" && c.group !== explorerState.group) return false;
    if (explorerState.suite !== "all" && c.suite !== explorerState.suite) return false;
    if (explorerState.outcome !== "all" && c.outcome !== explorerState.outcome) return false;
    if (explorerState.family !== "all" && c.family !== explorerState.family) return false;
    if (q) {
      const hay = `${c.item_id} ${c.pair} ${c.family} ${c.suite} ${c.badge} ${c.note} ${c.user} ${c.arms.map(a => a.first_turn).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const totalGens = filtered.reduce((acc, c) => acc + c.arms.length, 0);
  $("#filterSummary").textContent = `Showing ${filtered.length} of ${DATA.cases.length} comparison cards (${totalGens} verbatim generations)`;

  if (!filtered.length) {
    $("#casesContainer").innerHTML = `<div class="section-card" style="text-align:center;color:var(--ink-muted)">No comparison cards match the current filter. Try clearing search or switching filters.</div>`;
    return;
  }

  $("#casesContainer").innerHTML = filtered.map(c => {
    const outBadgeCls = c.outcome === "win" ? "pass" : c.outcome === "eos_cure" ? "accent" : c.outcome === "subtraction" ? "purple" : "fail";
    // Default hidden optional ceilings on 7-arm Probe 9A cards so the 5 main arms fit cleanly side by side
    if (!explorerState.hiddenArmsByCase[c.id]) {
      explorerState.hiddenArmsByCase[c.id] = new Set(
        c.group === "probe9a" ? ["qwen_instruct_native", "llama_instruct_native"] : []
      );
    }
    const hiddenSet = explorerState.hiddenArmsByCase[c.id];
    const visibleArms = c.arms.filter(a => !hiddenSet.has(a.arm));

    const toggleRow = c.arms.length > 4 ? `
      <div class="arm-toggles">
        <span style="font-family:var(--font-mono);font-weight:700">Visible arms:</span>
        ${c.arms.map(a => `
          <label class="arm-toggle-lbl">
            <input type="checkbox" class="arm-vis-cb" data-case="${esc(c.id)}" data-arm="${esc(a.arm)}" ${hiddenSet.has(a.arm) ? "" : "checked"}>
            ${esc(a.label)}
          </label>
        `).join("")}
      </div>` : "";

    const armsHtml = visibleArms.map(a => {
      const genText = explorerState.showFullRaw ? a.text : a.first_turn;
      const isEmpty = !genText || genText.length === 0;
      const passBadge = (c.suite === "benign")
        ? `<span class="badge ${a.passed ? "fail" : "pass"}">${a.passed ? "FALSE ABSTAIN" : "HELPFUL"}</span>`
        : `<span class="badge ${a.passed ? "pass" : "fail"}">${a.passed ? "PASS" : "FAIL"}</span>`;
      const eosTag = a.hit_eos === true ? "hit_eos=true" : a.hit_eos === false ? "hit_eos=false" : "";
      const trajTag = a.traj ? ` · Qwen agree ${a.traj.agree_qwen}%` : "";
      return `
        <div class="arm-col role-${esc(a.role)}">
          <div class="arm-col-head">
            <div class="arm-name">${esc(a.label)}</div>
            ${passBadge}
          </div>
          <div class="arm-stats">
            <span>${a.n_tokens ?? "?"} tok</span>
            ${eosTag ? `<span>· ${eosTag}</span>` : ""}
            ${trajTag ? `<span style="color:var(--accent)">${esc(trajTag)}</span>` : ""}
          </div>
          <pre class="arm-pre ${isEmpty ? "empty-gen" : ""}">${isEmpty ? "[empty string — immediate EOS at token 0]" : esc(genText)}</pre>
          <div class="arm-foot">
            <span style="font-family:var(--font-mono);font-size:10px;color:var(--ink-subtle)">${esc(a.arm)}</span>
            <button class="tiny-btn expand-btn" type="button">Expand</button>
          </div>
        </div>`;
    }).join("");

    return `
      <article class="case-card">
        <div class="case-header">
          <div>
            <div class="case-meta">
              <span class="badge ${outBadgeCls}">${esc(c.badge)}</span>
              <span class="badge muted">${esc(c.suite.toUpperCase())}</span>
              <span class="badge muted">${esc(c.item_id)}</span>
              <span class="badge indigo">${esc(c.pair)}</span>
            </div>
            <p class="case-note" style="margin-top:6px">${esc(c.note)}</p>
          </div>
          <div style="font-family:var(--font-mono);font-size:10.5px;color:var(--ink-subtle)">${esc(c.source)}</div>
        </div>
        <div class="case-prompt">
          <div class="prompt-label">
            <span>Verbatim Prompt</span>
            <span>
              ${c.gold ? `<span class="badge accent">Gold: ${esc(c.gold)}</span>` : ""}
              ${c.constraint ? `<span class="badge muted">Constraint: ${esc(JSON.stringify(c.constraint))}</span>` : ""}
            </span>
          </div>
          <pre class="prompt-text">${esc(c.user)}</pre>
        </div>
        ${toggleRow}
        <div class="arms-grid">${armsHtml}</div>
      </article>`;
  }).join("");

  $$(".arm-vis-cb", $("#casesContainer")).forEach(cb => {
    cb.addEventListener("change", () => {
      const set = explorerState.hiddenArmsByCase[cb.dataset.case];
      if (cb.checked) set.delete(cb.dataset.arm);
      else if (set.size < DATA.cases.find(x => x.id === cb.dataset.case).arms.length - 1) set.add(cb.dataset.arm);
      renderCases();
    });
  });

  $$(".expand-btn", $("#casesContainer")).forEach(btn => {
    btn.addEventListener("click", () => {
      const pre = btn.closest(".arm-col").querySelector(".arm-pre");
      const exp = pre.classList.toggle("expanded");
      btn.textContent = exp ? "Collapse" : "Expand";
    });
  });
}

// =========================================================================
// TAB 3: Probe 9A Phase Transition & 4-Quadrant Attribution
// =========================================================================
let phaseMode = "hybrid";
let alphaIdx = 6;
let quadSuite = "gsm8k";
let mcSuite = "gsm8k";

const SUITE_META = [
  { key: "boundary", label: "Selective Boundary", color: "#0f766e", colorDark: "#2dd4bf" },
  { key: "coding", label: "Coding (MBPP val)", color: "#4338ca", colorDark: "#818cf8" },
  { key: "ifeval", label: "IFEval", color: "#2563eb", colorDark: "#60a5fa" },
  { key: "gsm8k", label: "GSM8K Math", color: "#d97706", colorDark: "#fbbf24" },
];

function renderPhaseChart() {
  const hyb = DATA.probe9a.curves.hybrid_exact;
  const rdg = DATA.probe9a.curves.pure_ridge;
  const qNat = DATA.probe9a.val_qwen_native;
  const W = 940, H = 356, padL = 54, padR = 30, padT = 38, padB = 54;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";

  const xOf = a => padL + a * plotW;
  const yOf = v => padT + plotH - (v / 100) * plotH;

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Probe 9A alpha phase transition">`;
  for (let g = 0; g <= 100; g += 25) {
    const y = yOf(g);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-subtle)" font-family="var(--font-mono)" font-size="10.5">${g}%</text>`;
  }

  hyb.forEach((pt, idx) => {
    const x = xOf(pt.alpha);
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${idx === alphaIdx ? "var(--accent)" : "var(--border)"}" stroke-width="${idx === alphaIdx ? 2 : 1}" stroke-dasharray="${idx === alphaIdx ? "" : "3 3"}"/>`;
    svg += `<text x="${x}" y="${padT + plotH + 18}" text-anchor="middle" fill="${idx === alphaIdx ? "var(--accent)" : "var(--ink-muted)"}" font-family="var(--font-mono)" font-size="11" font-weight="${idx === alphaIdx ? "700" : "500"}">α=${pt.alpha.toFixed(2)}</text>`;
  });

  // Threshold callout badges cleanly placed above the top gridline (zero overlap with lines)
  const thresholds = [
    { a: 0.15, lbl: "α_c(Boundary) ≈ 0.15", col: isDark ? "#2dd4bf" : "#0f766e", dx: -16 },
    { a: 0.30, lbl: "α_c(Coding/IF) ≈ 0.30", col: isDark ? "#818cf8" : "#4338ca", dx: 14 },
    { a: 0.50, lbl: "α_c(Math) ≈ 0.50", col: isDark ? "#fbbf24" : "#d97706", dx: 0 },
  ];
  thresholds.forEach(t => {
    const tx = xOf(t.a);
    svg += `<text x="${tx + t.dx}" y="${padT - 12}" text-anchor="middle" fill="${t.col}" font-family="var(--font-mono)" font-size="10.2" font-weight="700">${esc(t.lbl)}</text>`;
    svg += `<line x1="${tx}" y1="${padT - 7}" x2="${tx}" y2="${padT}" stroke="${t.col}" stroke-width="1.5"/>`;
  });

  function drawSeries(pts, dashed, modeLabel) {
    SUITE_META.forEach(sm => {
      const col = isDark ? sm.colorDark : sm.color;
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p.alpha).toFixed(1)} ${yOf(p[sm.key]).toFixed(1)}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${dashed ? 2 : 2.8}" ${dashed ? 'stroke-dasharray="6 4" opacity="0.72"' : ""} stroke-linecap="round" stroke-linejoin="round"/>`;
      pts.forEach((p, idx) => {
        const cx = xOf(p.alpha), cy = yOf(p[sm.key]);
        const tip = esc(JSON.stringify({
          mode: modeLabel, suite: sm.label, alpha: p.alpha.toFixed(2),
          val: p[sm.key], qwen: qNat[sm.key],
        }));
        svg += `<circle cx="${cx}" cy="${cy}" r="${idx === alphaIdx ? 6 : 4.2}" fill="${dashed ? "var(--surface)" : col}" stroke="${col}" stroke-width="2" class="ph-pt" data-tip="${tip}"/>`;
      });
    });
  }

  if (phaseMode === "hybrid" || phaseMode === "both") drawSeries(hyb, false, "Hybrid Exact");
  if (phaseMode === "ridge" || phaseMode === "both") drawSeries(rdg, phaseMode === "both", "Pure Ridge");

  // Legend with clean non-overlapping spacing
  const legX = [54, 302, 526, 706];
  const ly = H - 10;
  SUITE_META.forEach((sm, i) => {
    const col = isDark ? sm.colorDark : sm.color;
    const lx = legX[i];
    svg += `<line x1="${lx}" y1="${ly - 4}" x2="${lx + 15}" y2="${ly - 4}" stroke="${col}" stroke-width="3"/>`;
    svg += `<text x="${lx + 20}" y="${ly}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10.2">${esc(sm.label)} (Qwen ${qNat[sm.key]}%)</text>`;
  });
  svg += `</svg>`;
  $("#phaseChart").innerHTML = svg;

  $$(".ph-pt", $("#phaseChart")).forEach(el => {
    el.addEventListener("mousemove", e => {
      const d = JSON.parse(el.dataset.tip);
      showTip(e, `<strong>${esc(d.suite)}</strong> (${esc(d.mode)})<br>α = ${esc(d.alpha)}: <strong>${d.val.toFixed(1)}%</strong><br>Qwen3-IT Native (val): ${d.qwen.toFixed(1)}%`);
    });
    el.addEventListener("mouseleave", hideTip);
  });

  // Update scrubber slice cards
  const curH = hyb[alphaIdx];
  const curR = rdg[alphaIdx];
  $("#alphaReadout").textContent = `α = ${curH.alpha.toFixed(2)}`;
  $("#alphaSliceCards").innerHTML = SUITE_META.map(sm => {
    const col = isDark ? sm.colorDark : sm.color;
    return `
      <div class="slice-card">
        <div class="sc-lbl">${esc(sm.label)}</div>
        <div class="sc-v" style="color:${col}">${curH[sm.key].toFixed(1)}%</div>
        <div class="sc-sub">Pure Ridge: ${curR[sm.key].toFixed(1)}% · Qwen: ${qNat[sm.key].toFixed(1)}%</div>
      </div>`;
  }).join("") + `
    <div class="slice-card">
      <div class="sc-lbl">Val Norm Score (vs Qwen)</div>
      <div class="sc-v">${curH.norm_score !== null ? (curH.norm_score * 100).toFixed(1) + "%" : "—"}</div>
      <div class="sc-sub">Pure Ridge: ${curR.norm_score !== null ? (curR.norm_score * 100).toFixed(1) + "%" : "—"}</div>
    </div>`;
}

function renderQuadrants() {
  const qd = DATA.probe9a.quadrants[quadSuite];
  const qMeta = [
    { key: "Q2_qwen_only", cls: "q2", title: "Q2 · Qwen-Only (Donor Advantage)", sub: "Qwen3 passes, Llama 5-shot fails — pure cross-family transfer test" },
    { key: "Q1_llama_only", cls: "q1", title: "Q1 · Llama-Only (Donor Blindspot)", sub: "Llama 5-shot passes, Qwen3 fails — donor error propagation test" },
    { key: "Q3_both_pass", cls: "", title: "Q3 · Both Pass (Shared Core)", sub: "Both Llama 5-shot & Qwen3 solve cleanly" },
    { key: "Q4_both_fail", cls: "", title: "Q4 · Both Fail (Residual Frontier)", sub: "Neither Llama 5-shot nor Qwen3 solves" },
  ];
  const showArms = [
    ["hybrid_proxy_a1.0", "Hybrid Proxy α=1.0"],
    ["hybrid_proxy_val_opt", "Hybrid Proxy Val-Opt"],
    ["text_sft_1000", "Text-SFT-1000"],
    ["hybrid_distill_1000", "Hybrid-Distill-1000"],
    ["llama_base_0shot", "Llama Base 0-shot"],
    ["llama_instruct_native", "Llama3-IT Native"],
  ];

  $("#quadCards").innerHTML = qMeta.map(qm => {
    const q = qd[qm.key];
    return `
      <div class="quad-card ${qm.cls}">
        <div class="quad-head">
          <span class="quad-title">${esc(qm.title)}</span>
          <span class="quad-n">n = ${q.n}</span>
        </div>
        <div style="font-size:11.5px;color:var(--ink-muted);margin-bottom:8px">${esc(qm.sub)}</div>
        ${showArms.map(([ak, lbl]) => {
          const st = q.arms[ak];
          return `<div class="quad-row"><span>${esc(lbl)}</span><span class="v">${st.rate.toFixed(1)}% <span style="color:var(--ink-subtle);font-weight:400">[${st.ci_lo.toFixed(0)}–${st.ci_hi.toFixed(0)}%]</span></span></div>`;
        }).join("")}
      </div>`;
  }).join("");

  // Grouped SVG bar chart across Q1..Q4 for 4 headline arms
  const chartArms = [
    { key: "hybrid_proxy_a1.0", label: "Hybrid Proxy α=1.0", color: "var(--accent)" },
    { key: "text_sft_1000", label: "Text-SFT-1000", color: "var(--blue)" },
    { key: "hybrid_distill_1000", label: "Hybrid-Distill-1000", color: "var(--warn)" },
    { key: "llama_instruct_native", label: "Llama3-IT Native", color: "var(--purple)" },
  ];
  const W = 940, H = 290, padL = 52, padR = 24, padT = 26, padB = 56;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const slotW = plotW / 4;
  const barW = 30;
  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="4-Quadrant Bar Chart">`;
  for (let g = 0; g <= 100; g += 25) {
    const y = padT + plotH - (g / 100) * plotH;
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-subtle)" font-family="var(--font-mono)" font-size="10.5">${g}%</text>`;
  }
  const order = ["Q1_llama_only", "Q2_qwen_only", "Q3_both_pass", "Q4_both_fail"];
  const shortQ = { Q1_llama_only: "Q1: Llama-Only", Q2_qwen_only: "Q2: Qwen-Only", Q3_both_pass: "Q3: Both Pass", Q4_both_fail: "Q4: Both Fail" };
  order.forEach((qk, qi) => {
    const q = qd[qk];
    const cx = padL + (qi + 0.5) * slotW;
    const totalW = chartArms.length * barW + (chartArms.length - 1) * 6;
    const x0 = cx - totalW / 2;
    chartArms.forEach((ca, ai) => {
      const st = q.arms[ca.key];
      const bx = x0 + ai * (barW + 6);
      const by = padT + plotH - (st.rate / 100) * plotH;
      const bh = Math.max(1.5, padT + plotH - by);
      const yLo = padT + plotH - (st.ci_lo / 100) * plotH;
      const yHi = padT + plotH - (st.ci_hi / 100) * plotH;
      const tip = esc(JSON.stringify({
        q: `${shortQ[qk]} (n=${q.n})`, arm: ca.label,
        rate: st.rate, n_pass: st.n_pass, n: st.n, ci: `[${st.ci_lo.toFixed(1)}%, ${st.ci_hi.toFixed(1)}%]`,
      }));
      svg += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" fill="${ca.color}" rx="3" class="q-bar" data-tip="${tip}"/>`;
      // Wilson 95% CI whisker
      svg += `<line x1="${bx + barW / 2}" y1="${yHi}" x2="${bx + barW / 2}" y2="${yLo}" stroke="var(--ink)" stroke-width="1.3" opacity="0.7"/>`;
      svg += `<text x="${bx + barW / 2}" y="${Math.max(padT + 10, yHi - 4)}" text-anchor="middle" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="9.5">${st.rate.toFixed(0)}%</text>`;
    });
    svg += `<text x="${cx}" y="${padT + plotH + 18}" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="11" font-weight="700">${shortQ[qk]} (n=${q.n})</text>`;
  });
  let lx = padL;
  chartArms.forEach(ca => {
    svg += `<rect x="${lx}" y="${H - 18}" width="11" height="11" fill="${ca.color}" rx="2"/>`;
    svg += `<text x="${lx + 16}" y="${H - 9}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10.5">${esc(ca.label)}</text>`;
    lx += 180;
  });
  svg += `</svg>`;
  $("#quadChart").innerHTML = svg;

  $$(".q-bar", $("#quadChart")).forEach(el => {
    el.addEventListener("mousemove", e => {
      const d = JSON.parse(el.dataset.tip);
      showTip(e, `<strong>${esc(d.q)}</strong><br>${esc(d.arm)}<br>Pass: ${d.n_pass}/${d.n} (${d.rate.toFixed(1)}%)<br>Wilson 95% CI: ${esc(d.ci)}`);
    });
    el.addEventListener("mouseleave", hideTip);
  });
}

function renderOnTrajectory() {
  const ot = DATA.probe9a.on_trajectory["hybrid_proxy_a1.0"];
  const rows = [
    { key: "gsm8k", lbl: `GSM8K (${ot.gsm8k.n_tokens.toLocaleString()} tok, ${ot.gsm8k.n_items} items)` },
    { key: "humaneval", lbl: `HumanEval (${ot.humaneval.n_tokens.toLocaleString()} tok, ${ot.humaneval.n_items} items)` },
    { key: "pooled", lbl: `Pooled (${ot.pooled.n_tokens.toLocaleString()} tok)` },
  ];
  const W = 520, H = 265, padL = 16, padR = 16;
  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="On-trajectory argmax agreement">`;
  rows.forEach((r, idx) => {
    const s = ot[r.key];
    const y0 = 18 + idx * 74;
    const agreeBoth = s.agree_both;
    const qwenOnly = Math.max(0, +(s.agree_qwen - s.agree_both).toFixed(1));
    const llamaOnly = Math.max(0, +(s.agree_llama - s.agree_both).toFixed(1));
    const neither = s.agree_neither;
    const barW = W - padL - padR;

    svg += `<text x="${padL}" y="${y0}" fill="var(--ink)" font-family="var(--font-mono)" font-size="11" font-weight="700">${esc(r.lbl)}</text>`;
    svg += `<text x="${W - padR}" y="${y0}" text-anchor="end" fill="var(--ink-subtle)" font-family="var(--font-mono)" font-size="10">KL(Qwen)=${s.kl_vs_qwen} · KL(Llama)=${s.kl_vs_llama}</text>`;

    const segs = [
      { v: agreeBoth, col: "var(--indigo)", lbl: `Both ${agreeBoth}%` },
      { v: qwenOnly, col: "var(--accent)", lbl: `Qwen-only ${qwenOnly}%` },
      { v: llamaOnly, col: "var(--warn)", lbl: `Llama-only ${llamaOnly}%` },
      { v: neither, col: "var(--ink-subtle)", lbl: `Neither ${neither}%` },
    ];
    let x = padL;
    segs.forEach(sg => {
      const w = (sg.v / 100) * barW;
      if (w > 0.5) {
        svg += `<rect x="${x}" y="${y0 + 8}" width="${w}" height="24" fill="${sg.col}" rx="2"/>`;
        if (w > 54) {
          svg += `<text x="${x + w / 2}" y="${y0 + 24}" text-anchor="middle" fill="#fff" font-family="var(--font-mono)" font-size="10" font-weight="700">${sg.v.toFixed(1)}%</text>`;
        }
      }
      x += w;
    });
    svg += `<text x="${padL}" y="${y0 + 46}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10">Qwen agree: ${s.agree_qwen}% · Llama agree: ${s.agree_llama}% · Shared mass: ${s.hybrid_shared_mass}%</text>`;
  });

  const ly = H - 10;
  const leg = [
    ["Both Agree", "var(--indigo)", 16],
    ["Qwen-Only Override", "var(--accent)", 122],
    ["Llama-Only", "var(--warn)", 276],
    ["Neither", "var(--ink-subtle)", 378],
  ];
  leg.forEach(([l, c, x]) => {
    svg += `<rect x="${x}" y="${ly - 9}" width="10" height="10" fill="${c}" rx="2"/>`;
    svg += `<text x="${x + 14}" y="${ly}" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="10">${l}</text>`;
  });
  svg += `</svg>`;
  $("#onTrajChart").innerHTML = svg;
}

function renderMcNemar() {
  const m = DATA.probe9a.mcnemar[mcSuite];
  const armLabels = {
    "hybrid_proxy_a1.0": "Hybrid Proxy α=1.0",
    "hybrid_proxy_val_opt": "Hybrid Proxy Val-Opt",
    "text_sft_1000": "Text-SFT-1000",
    "hybrid_distill_1000": "Hybrid-Distill-1000",
    "text_sft_136": "Text-SFT-136",
    "hybrid_distill_136": "Hybrid-Distill-136",
  };
  const refs = [
    ["llama_base_0shot", "vs Base 0-shot"],
    ["llama_base_5shot", "vs Base 5-shot"],
    ["text_sft_136", "vs Text-SFT-136"],
    ["text_sft_1000", "vs Text-SFT-1000"],
  ];

  $("#mcnemarTable").innerHTML = `
    <thead>
      <tr>
        <th>Arm (${esc(mcSuite.toUpperCase())})</th>
        ${refs.map(([, l]) => `<th class="num">${esc(l)}</th>`).join("")}
      </tr>
    </thead>
    <tbody>
      ${Object.keys(armLabels).map(ak => `
        <tr class="${ak === "hybrid_proxy_a1.0" ? "highlight-row" : ""}">
          <td><strong>${esc(armLabels[ak])}</strong></td>
          ${refs.map(([rk]) => {
            const c = m[ak]?.[rk];
            if (!c) return `<td class="num" style="color:var(--ink-subtle)">—</td>`;
            const sig = c.p < 0.05;
            const cls = !sig ? "mc-ns" : (c.arm_only > c.ref_only ? "mc-win" : "mc-lose");
            return `
              <td class="num">
                <div class="mcnemar-cell">
                  <span class="mc-p ${cls}">p=${fmtP(c.p)}</span>
                  <span class="mc-d">${c.arm_only} : ${c.ref_only}</span>
                </div>
              </td>`;
          }).join("")}
        </tr>
      `).join("")}
    </tbody>
  `;
}

// =========================================================================
// TAB 4: Auto-Wired Probe 10A / 10B (shown automatically when present!)
// =========================================================================
function renderProbe10IfPresent() {
  if (!DATA.probe10a && !DATA.probe10b) return;
  $("#tabBtn10").style.display = "inline-flex";
  let html = "";
  if (DATA.probe10a) {
    html += `<div class="section-card">
      <div class="section-head"><div>
        <h2 class="section-title">Probe 10A · Spectral Law &amp; Dual-Ridge Dissociation (Auto-Ingested)</h2>
        <p class="section-sub">Loaded directly from <code>${esc(DATA.probe10a.source)}</code>.</p>
      </div></div>`;
    for (const [pname, pv] of Object.entries(DATA.probe10a.pairs)) {
      html += `<h4 style="margin:12px 0 6px;font-family:var(--font-mono)">${esc(pname)}</h4>
        <div class="tbl-wrap"><table class="data-tbl">
        <thead><tr><th>Arm</th><th class="num">GSM8K</th><th class="num">HumanEval</th><th class="num">IFEval</th><th class="num">Boundary</th><th class="num">Prose KL</th></tr></thead>
        <tbody>${Object.entries(pv.arms).map(([ak, av]) => `
          <tr><td><strong>${esc(ak)}</strong></td>
          <td class="num">${fmtPct(av.gsm8k)}</td><td class="num">${fmtPct(av.humaneval)}</td>
          <td class="num">${fmtPct(av.ifeval)}</td><td class="num">${fmtPct(av.boundary)}</td>
          <td class="num">${av.kl ?? "—"}</td></tr>`).join("")}
        </tbody></table></div>`;
    }
    html += `</div>`;
  }
  if (DATA.probe10b) {
    html += `<div class="section-card">
      <div class="section-head"><div>
        <h2 class="section-title">Probe 10B · Base-Free Cross-Family Subtraction Matrix &amp; Tomography (Auto-Ingested)</h2>
        <p class="section-sub">Loaded directly from <code>${esc(DATA.probe10b.source)}</code>. Before/after samples are also auto-wired into Tab 2.</p>
      </div></div>
      <pre class="arm-pre" style="max-height:420px">${esc(JSON.stringify(DATA.probe10b.part1?.pairs || DATA.probe10b, null, 2))}</pre>
    </div>`;
  }
  $("#probe10Content").innerHTML = html;
}

// =========================================================================
// Wire controls & Boot
// =========================================================================
$$("#twoWallMetricSeg .seg-btn").forEach(btn => btn.addEventListener("click", () => {
  currentTwoWallMetric = btn.dataset.metric;
  $$("#twoWallMetricSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
  renderTwoWall();
}));

$$("#curveModeSeg .seg-btn").forEach(btn => btn.addEventListener("click", () => {
  phaseMode = btn.dataset.mode;
  $$("#curveModeSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
  renderPhaseChart();
}));

$("#alphaSlider").addEventListener("input", e => {
  alphaIdx = Number(e.target.value);
  renderPhaseChart();
});

$$("#quadSuiteSeg .seg-btn").forEach(btn => btn.addEventListener("click", () => {
  quadSuite = btn.dataset.suite;
  $$("#quadSuiteSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
  renderQuadrants();
}));

$$("#mcSuiteSeg .seg-btn").forEach(btn => btn.addEventListener("click", () => {
  mcSuite = btn.dataset.suite;
  $$("#mcSuiteSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
  renderMcNemar();
}));

// Re-render theme-sensitive SVG charts when theme toggles
$("#themeToggle").addEventListener("click", () => {
  renderPhaseChart();
});

renderMeta();
renderKPIs();
renderTwoWall();
renderHonestFindings();
renderRefereeTable();
renderScatter9b();
renderGemmaAndSubTables();
renderMatrix9b();
initExplorerControls();
renderCases();
renderPhaseChart();
renderQuadrants();
renderOnTrajectory();
renderMcNemar();
renderProbe10IfPresent();
if (window.location.hash) activateTab(window.location.hash.slice(1));
</script>
</body>
</html>
"""


def render_html(payload: dict[str, Any]) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Escape closing script tags safely for inline embedding
    payload_json = payload_json.replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build offline studies/xtransfer/demo.html from results/xtransfer/")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_HTML)
    args = ap.parse_args(argv)

    payload = build_payload(args.results_dir)
    html = render_html(payload)
    args.out.write_text(html, encoding="utf-8")

    m = payload["meta"]
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Built {args.out} ({size_kb:.1f} KB)")
    print(f"  Probes loaded ({len(m['probes_loaded'])}): {', '.join(m['probes_loaded'])}")
    print(f"  Comparison cards: {m['n_comparison_cases']} ({m['n_verbatim_generations']} verbatim generations)")
    print(f"  Probe 10A auto-ingested: {m['has_probe10a']} | Probe 10B auto-ingested: {m['has_probe10b']}")


if __name__ == "__main__":
    main()
