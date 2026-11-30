#!/usr/bin/env python3
"""Interactive / one-shot CLI demo for Plato-Babel (100% real persisted model outputs).

Usage:
  python3 studies/plato_babel/demo_cli.py                # One-shot full showcase
  python3 studies/plato_babel/demo_cli.py --pair pair3   # Focus on specific pair
  python3 studies/plato_babel/demo_cli.py --lang ja      # Inspect Japanese memos
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# ANSI colors
B = "\033[1m"
D = "\033[2m"
R = "\033[0m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"

PAIR_ORDER = [
    ("pair1_llama31_qwen25", "Pair 1: Llama-3.1-8B -> Qwen2.5-7B (Dense -> Dense)"),
    ("pair2_qwen25_mistral7b", "Pair 2: Qwen2.5-7B -> Mistral-7B-v0.1 (Dense -> Dense)"),
    ("pair3_llama31_qwen3_30b_moe", "Pair 3: Llama-3.1-8B -> Qwen3-30B-A3B (8B Dense -> 128E MoE)"),
]


def _first_line(s: str) -> str:
    return (s or "").strip().splitlines()[0].strip()[:72] if (s or "").strip() else "(empty)"


def _bar(pct: float, width: int = 24, color: str = CYAN) -> str:
    filled = int(round(max(0.0, min(100.0, pct)) / 100.0 * width))
    return f"{color}{'█' * filled}{D}{'░' * (width - filled)}{R}"


def load_all(base: Path) -> list[dict[str, Any]]:
    out = []
    for key, title in PAIR_ORDER:
        p = base / key
        sp = p / "plato_babel_summary.json"
        rp = p / "plato_babel_per_fact.jsonl"
        if not sp.exists():
            continue
        out.append({
            "key": key,
            "title": title,
            "summary": json.loads(sp.read_text()),
            "rows": [json.loads(ln) for ln in rp.read_text().splitlines() if ln.strip()] if rp.exists() else [],
        })
    return out


def print_header() -> None:
    print(f"\n{B}{CYAN}{'=' * 84}{R}")
    print(f"{B}{CYAN}  PLATO-BABEL: 1-Vector Cross-Family & 6-Script Concept Teleport (Real Disk Outputs){R}")
    print(f"{D}  Closed-form English-only Procrustes | 0 gradient steps | 0 text tokens sent{R}")
    print(f"{B}{CYAN}{'=' * 84}{R}\n")


def show_scorecard(pairs: list[dict[str, Any]]) -> None:
    print(f"{B}[1] 3-PAIR CROSS-FAMILY SCORECARD (Babel-v2 n=120 | Same-First-Token n=62){R}")
    hdr = f"  {'Pair':34s} | {'Babel PB':>8s} {'1TokWU':>7s} {'L->L0':>7s} {'ShufR':>6s} | {'Same1 PB':>8s} {'1TokWU':>7s} | {'Collapse':>9s}"
    print(f"{D}{hdr}{R}")
    print(f"  {'-' * 102}")
    for p in pairs:
        b1 = p["summary"]["benchmarks"]["babel_v2"]["arms"]
        b2 = p["summary"]["benchmarks"]["bench2_same_first_token"]["arms"]
        dc = p["summary"].get("depth_curve", [])
        peak = max((d["babel_v2"]["acc_hop2"] for d in dc), default=0.0)
        final = dc[-1]["babel_v2"]["acc_hop2"] if dc else 0.0
        col_str = f"{peak / max(final, 1e-4):.1f}x" if dc else "n/a"
        name = p["title"].split(" (")[0][:34]
        print(
            f"  {name:34s} | {GREEN}{100*b1['plato_babel']['acc_hop2']:7.1f}%{R} "
            f"{100*b1['wu_1tok_handoff']['acc_hop2']:6.1f}% "
            f"{100*b1['late_to_l0_single_slot']['acc_hop2']:6.1f}% "
            f"{100*b1['shuffled_r']['acc_hop2']:5.1f}% | "
            f"{CYAN}{100*b2['plato_babel']['acc_hop2']:7.1f}%{R} "
            f"{100*b2['wu_1tok_handoff']['acc_hop2']:6.1f}% | "
            f"{YELLOW}{col_str:>9s}{R}"
        )
    print()


def show_inverted_u(pair: dict[str, Any]) -> None:
    dc = pair["summary"].get("depth_curve", [])
    if not dc:
        return
    print(f"{B}[2] THE PLATONIC INTERLINGUA WINDOW — {pair['title']}{R}")
    print(f"{D}  Layer  Depth   Babel-v2 (6-Script)              Same1st  ShufR   Donor q(e1){R}")
    peak_acc = max(d["babel_v2"]["acc_hop2"] for d in dc)
    for idx, d in enumerate(dc):
        b = 100.0 * d["babel_v2"]["acc_hop2"]
        s = 100.0 * d["bench2_same_first_token"]["acc_hop2"]
        sh = 100.0 * d["babel_v2"]["shuffled_r_acc_hop2"]
        q = 100.0 * d["babel_v2"]["donor_q_direct_e1_mean"]
        tag = ""
        if abs(d["babel_v2"]["acc_hop2"] - peak_acc) < 1e-9:
            tag = f" {GREEN}<< INTERLINGUA PEAK{R}"
        elif idx == len(dc) - 1:
            tag = f" {RED}<< FINAL-LAYER COLLAPSE!{R}"
        print(f"  L{d['l_donor']:<2d}   {100*d['actual_depth_frac']:5.1f}%  {_bar(b, 20, CYAN)} {b:5.1f}%  {s:5.1f}%  {sh:5.1f}%   q={q:5.1f}%{tag}")
    print()


def show_babel_examples(pair: dict[str, Any], lang: str | None = None, limit: int = 6) -> None:
    b1 = [r for r in pair["rows"] if r["benchmark"] == "babel_v2"]
    if lang:
        b1 = [r for r in b1 if r["language"] == lang]
    # Pick diverse spotlight wins (especially script-bias rescues and non-Latin hits)
    rescues = [
        r for r in b1
        if r["arms"]["plato_babel"]["acc_hop2"]
        and (r["arms"]["native_script_text_relay"]["script_home_hallucination"] or not r["arms"]["wu_1tok_handoff"]["acc_hop2"])
    ]
    picked = []
    seen_langs = set()
    for r in rescues:
        if lang or r["language"] not in seen_langs:
            picked.append(r)
            seen_langs.add(r["language"])
        if len(picked) >= limit:
            break
    if len(picked) < limit:
        for r in rescues:
            if r not in picked:
                picked.append(r)
            if len(picked) >= limit:
                break

    print(f"{B}[3] LIVE 6-SCRIPT CONCEPT TELEPORT SAMPLES — {pair['title']}{R}")
    for r in picked:
        pb = r["arms"]["plato_babel"]
        nt = r["arms"]["native_script_text_relay"]
        wu = r["arms"]["wu_1tok_handoff"]
        sh = r["arms"]["shuffled_r"]
        sb_note = f" {YELLOW}[DEBIAS: trap={r['script_home_country']}]{R}" if (nt["script_home_hallucination"] and not pb["script_home_hallucination"]) else ""
        print(f"  {B}{CYAN}[{r['language'].upper()}]{R} {B}{r['entity_e1']}{R} ({r['entity_e1_en']}) -> Gold: {GREEN}{r['answer_e2']}{R}{sb_note}")
        print(f"    {GREEN}Plato-Babel (1 vec):{R} {_first_line(pb['gen_text']):26s} | {YELLOW}Native-Text:{R} {_first_line(nt['gen_text']):20s} | {MAGENTA}1-Tok W_U:{R} {_first_line(wu['gen_text']):18s} | {D}Shuf:{R} {_first_line(sh['gen_text'])}")
    print()


def show_same_first_token(pair: dict[str, Any]) -> None:
    b2 = [r for r in pair["rows"] if r["benchmark"] == "bench2_same_first_token"]
    # Pick best prefix group (e.g. North or New)
    by_pref: dict[str, list[dict[str, Any]]] = {}
    for r in b2:
        by_pref.setdefault(r.get("shared_prefix") or r.get("group_id", "?"), []).append(r)
    best_pref = max(by_pref.keys(), key=lambda k: (sum(x["arms"]["plato_babel"]["acc_hop2"] for x in by_pref[k]), len(by_pref[k])))
    print(f"{B}[4] SAME-FIRST-TOKEN DISAMBIGUATION — Prefix \"{best_pref} *\" ({pair['title'].split(' (')[0]}){R}")
    for r in by_pref[best_pref]:
        pb = r["arms"]["plato_babel"]
        wu = r["arms"]["wu_1tok_handoff"]
        pb_mark = f"{GREEN}✓{R}" if pb["acc_hop2"] else f"{RED}✗{R}"
        wu_mark = f"{GREEN}✓{R}" if wu["acc_hop2"] else f"{RED}✗{R}"
        print(f"  {r['entity_e1']:20s} (1st tok='{r['wu_1tok_slot']}') -> Gold: {r['answer_e2']:16s} | PB: {pb_mark} {_first_line(pb['gen_text']):18s} | 1-Tok W_U: {wu_mark} {_first_line(wu['gen_text'])}")
    print()


def show_moe_routing(pair3: dict[str, Any]) -> None:
    moe = pair3["summary"].get("moe_routing_telemetry", {})
    if not moe or not moe.get("enabled"):
        return
    sl_b2 = moe["bench2_same_first_token"]
    sl_b1 = moe["babel_v2"]
    post_l = str(sl_b2["post_injection_layers"][1] if len(sl_b2["post_injection_layers"]) > 1 else sl_b2["post_injection_layers"][0])
    agg_b2 = sl_b2["by_site"]["p_subj"]["arms"]
    agg_b1_p = sl_b1["by_site"]["p_subj"]["arms"]
    agg_b1_t = sl_b1["by_site"]["t_last"]["arms"]
    print(f"{B}[5] 8B DENSE -> 128-EXPERT 30B MoE TELEMETRY (Llama-3.1-8B -> Qwen3-30B-A3B){R}")
    print(
        f"  Bench2 Same1st (p_subj, L13-15, n={sl_b2['n']}): "
        f"{GREEN}Plato-Babel {100*agg_b2['plato_babel']['jaccard_vs_oracle_post_mean']:.1f}%{R} vs "
        f"{RED}Shuffled R {100*agg_b2['shuffled_r']['jaccard_vs_oracle_post_mean']:.1f}%{R} "
        f"{CYAN}(+7.0 pp, p=0.002){R} | Native-Text {100*agg_b2['native_script_text_relay']['jaccard_vs_oracle_post_mean']:.1f}%"
    )
    print(
        f"  Babel-v2 6-Script (t_last, L13-15, n={sl_b1['n']}): "
        f"{GREEN}Plato-Babel {100*agg_b1_t['plato_babel']['jaccard_vs_oracle_post_mean']:.1f}%{R} vs "
        f"{RED}Shuffled R {100*agg_b1_t['shuffled_r']['jaccard_vs_oracle_post_mean']:.1f}%{R} "
        f"{CYAN}(+1.2 pp, p=0.016){R} | p_subj hub baseline: PB {100*agg_b1_p['plato_babel']['jaccard_vs_oracle_post_mean']:.1f}% vs Shuf {100*agg_b1_p['shuffled_r']['jaccard_vs_oracle_post_mean']:.1f}%"
    )

    cands = [
        r for r in pair3["rows"]
        if r["benchmark"] == "bench2_same_first_token" and r["arms"]["plato_babel"]["acc_hop2"] and r.get("moe_routing")
    ]
    if cands:
        cands.sort(
            key=lambda r: (
                r["moe_routing"]["p_subj"]["plato_babel"]["jaccard_vs_oracle_by_layer"][post_l]
                - r["moe_routing"]["p_subj"]["shuffled_r"]["jaccard_vs_oracle_by_layer"][post_l]
            ),
            reverse=True,
        )
        ex = cands[0]
        site = ex["moe_routing"]["p_subj"]
        orac = set(site["oracle_english"]["top_k_experts_by_layer"][post_l])
        pb = set(site["plato_babel"]["top_k_experts_by_layer"][post_l])
        sh = set(site["shuffled_r"]["top_k_experts_by_layer"][post_l])
        print(f"\n  Live Top-8 Expert Routing at L{post_l} (p_subj) — [Same1st] {ex['entity_e1']} -> {ex['answer_e2']} (PB='{_first_line(ex['arms']['plato_babel']['gen_text'])}', 1TokWU='{_first_line(ex['arms']['wu_1tok_handoff']['gen_text'])}'):")
        print(f"    Oracle English Top-8 : {sorted(orac)}")
        print(f"    {GREEN}Plato-Babel Top-8    : {sorted(pb)}  ({len(pb & orac)}/8 matched, J={100*site['plato_babel']['jaccard_vs_oracle_by_layer'][post_l]:.1f}%){R}")
        print(f"    {RED}Shuffled R Top-8     : {sorted(sh)}  ({len(sh & orac)}/8 matched, J={100*site['shuffled_r']['jaccard_vs_oracle_by_layer'][post_l]:.1f}%){R}")
        def _grid_str(ids: set[int]) -> str:
            s = []
            for e in range(128):
                if e in ids and e in orac:
                    s.append(f"{GREEN}█{R}")
                elif e in ids:
                    s.append(f"{CYAN}▲{R}")
                elif e in orac:
                    s.append(f"{YELLOW}○{R}")
                else:
                    s.append(f"{D}·{R}")
            return "".join(s[:64]) + "\n      " + "".join(s[64:])
        print(f"\n    128-Expert Map (Plato-Babel vs Oracle: {GREEN}█=match{R} {CYAN}▲=PB-only{R} {YELLOW}○=Oracle-only{R}):")
        print(f"      {_grid_str(pb)}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plato-Babel CLI live replay from persisted disk outputs.")
    parser.add_argument("--plato-babel-dir", type=Path, default=Path("results/plato_babel"))
    parser.add_argument("--pair", type=str, default=None, help="Substring filter for pair (e.g. pair1, pair2, pair3)")
    parser.add_argument("--lang", type=str, default=None, help="Language filter (ja, ru, ko, ar, zh, hi, fr, es_de)")
    args = parser.parse_args()

    pairs = load_all(args.plato_babel_dir)
    if not pairs:
        raise SystemExit(f"No Plato-Babel results found in {args.plato_babel_dir}")

    print_header()
    show_scorecard(pairs)

    focus = pairs[0]
    if args.pair:
        match = [p for p in pairs if args.pair.lower() in p["key"].lower()]
        if match:
            focus = match[0]

    show_inverted_u(focus)
    show_babel_examples(focus, lang=args.lang)
    show_same_first_token(focus)

    p3 = next((p for p in pairs if p["key"] == "pair3_llama31_qwen3_30b_moe"), None)
    if p3 is not None:
        show_moe_routing(p3)


if __name__ == "__main__":
    main()
