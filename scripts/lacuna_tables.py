#!/usr/bin/env python3
"""Render every LACUNA result TABLE straight from the banked artifacts.

No number in the result doc is ever typed by hand: this script reads the aggregate/census JSONs and
emits the markdown tables the doc embeds, so a re-run after a critic pass regenerates them
identically (`feedback_post_critic_artifact_desync`, `feedback_no_result_snapshots`).

  .pgvenv/bin/python scripts/lacuna_tables.py --agg <agg.json> --bytes <bytes.json> \
      --geom <geom.json> [--arm3 <arm3.json>] --half confirmation > tables.md
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROW_ORDER = ["gemma2b_qonly", "stitch0_s1", "stitch0_s2", "rand_dec", "matched_dw",
             "pi0", "pi05", "pi0_pg1embed", "pi05_pg1embed", "pg1"]
ROW_LABEL = {"gemma2b_qonly": "R1 gemma-2b question-only", "stitch0_s1": "R2 STITCH-0 (s1)",
             "stitch0_s2": "R2 STITCH-0 (s2)", "pg1": "**R3 PG1 (CEILING)**",
             "pi0": "**R4 π0 re-shell**", "pi05": "**R5 π0.5 re-shell**",
             "matched_dw": "**R6 matched-random-ΔW (FLOOR)**", "rand_dec": "R7 random decoder",
             "pi0_pg1embed": "R4b π0 (PG1 embed)", "pi05_pg1embed": "R5b π0.5 (PG1 embed)"}
TASKS = ["vqav2", "coco_captions", "textvqa", "refcoco"]
TASK_LABEL = {"vqav2": "VQAv2 (soft acc)", "coco_captions": "COCO (CIDEr-D)",
              "textvqa": "TextVQA (ANLS)", "refcoco": "RefCOCO (acc@.5)"}


def f(x, n=4):
    return "—" if x is None else (f"{x:.{n}f}" if isinstance(x, (int, float)) else str(x))


def load(p):
    return json.loads(pathlib.Path(p).read_text()) if p and pathlib.Path(p).exists() else None


def gates_table(res):
    g = res.get("gates", {})
    out = ["| gate | what it gates | value | verdict |", "|---|---|---|---|"]
    p1 = g.get("G1_shell_identity", {})
    out.append(f"| G1 / P1 | the harness (July read vs LACUNA read, same model, same items) | "
               f"VQA Δ={f(p1.get('abs_diff_vqa'), 5)}, CIDEr Δ={f(p1.get('abs_diff_cider'), 5)} | "
               f"{'PASS' if p1.get('passes') else 'FAIL/UNKNOWN'} |")
    g2 = g.get("G2_ppl_anchor", {})
    out.append(f"| G2 | the shell IS the frozen instrument | blank-image ppl {f(g2.get('ppl'), 8)} "
               f"vs anchor {f(g2.get('anchor'), 5)} (|Δ|={f(g2.get('abs_diff'), 8)}) | "
               f"{'PASS' if g2.get('passes') else 'FAIL/UNKNOWN'} |")
    g4 = g.get("G4_shell_perception_preflight", {})
    out.append(f"| G4 | the shell READS the image | Δ_perception(PG1)={f(g4.get('diff'))} "
               f"[lo95 {f(g4.get('lo95'))}] | {'PASS' if g4.get('passes') else 'FAIL/UNKNOWN'} |")
    s1 = g.get("S1_answer_shuffle") or {}
    if s1:
        parts = ", ".join(f"{k} {f(v['true'],3)}→{f(v['shuffled'],3)}" for k, v in s1.items())
        out.append(f"| S1 | the scorers track content | {parts} | "
                   f"{'PASS' if all(v.get('collapsed') for v in s1.values()) else 'FAIL'} |")
    s2 = g.get("S2_caption_permutation") or {}
    if s2:
        out.append(f"| S2 | the CIDEr pipeline | {f(s2.get('true_cider'),3)} → "
                   f"{f(s2.get('permuted_cider'),3)} under caption permutation | "
                   f"{'PASS' if s2.get('collapsed') else 'FAIL'} |")
    p2 = g.get("P2_text_wiring") or {}
    if p2:
        out.append(f"| P2 | the text-battery wiring | recomputed MMLU {f(p2.get('recomputed_mmlu_acc_pct'),2)} "
                   f"vs artifact anchor {f(p2.get('anchor_mmlu_acc_pct'),2)}; ppl "
                   f"{f(p2.get('recomputed_ppl'),3)} vs {f(p2.get('anchor_ppl'),3)} | "
                   f"{'PASS' if p2.get('passes') else 'FAIL/UNKNOWN'} |")
    for nm, key in (("N1", "N1_matched_random_floor"), ("N2", "N2_random_decoder_ordering"),
                    ("N3", "N3_stitch_pre_point")):
        blk = g.get(key) or {}
        if not blk:
            continue
        if nm == "N1":
            parts = ", ".join(f"{k} gap {f(v['gap'],3)}" for k, v in blk.items())
            ok = all(not v.get("null_too_weak") for v in blk.values())
            out.append(f"| N1 | \"consumed\" ≠ generic damage (floor must bite) | {parts} | "
                       f"{'PASS' if ok else 'WEAK — see per-task G3'} |")
        elif nm == "N2":
            parts = ", ".join(f"{k}: R7 {f(v['rand_dec'],3)} vs R6 {f(v['matched_dw'],3)}"
                              for k, v in blk.items())
            ok = all(v.get("ordering_ok") for v in blk.values())
            out.append(f"| N2 | scale zero below the floor | {parts} | "
                       f"{'PASS' if ok else 'ORDERING VIOLATION'} |")
        else:
            parts = ", ".join(f"{k}: stitch {f(v.get('stitch_s1'),3)}/{f(v.get('stitch_s2'),3)} "
                              f"vs q-only {f(v.get('question_only'),3)}" for k, v in blk.items()
                              if v.get("stitch_s1") is not None)
            leak = any(v.get("leak") for v in blk.values())
            out.append(f"| N3 | the install pre-point (random projector must not leak) | {parts} | "
                       f"{'LEAK — pre-point falls back to R1' if leak else 'PASS'} |")
    g5 = g.get("G5_scope_cap") or {}
    out.append(f"| G5 | the saturation / scope cap | fired = {g5.get('g5_fired')} | "
               f"{g5.get('capped_verdict') or g5.get('note', '—')} |")
    return "\n".join(out)


def ladder_table(res, half):
    lines = []
    for task in TASKS:
        hb = res.get("per_task", {}).get(task, {}).get("halves", {}).get(half)
        if not hb or not hb.get("rows"):
            continue
        pw = hb.get("G3_power", {})
        th = hb.get("theta_null", {})
        lines.append(f"\n**{TASK_LABEL[task]}** — n={hb.get('n')} ({half} half) · G3 power gap "
                     f"{f(pw.get('gap'))} → **{'PASS' if pw.get('passes') else 'FAIL (no confirmatory weight)'}**"
                     + (f" · null band θ={f(th.get('theta_null'))}" if th else "")
                     + (" · **NULL BAND SATURATED → labels VOID**" if th.get("saturated") else ""))
        lines.append("")
        lines.append("| row | real | gray-128 | Δ_perception [lo95] | S [95% CI] | label |")
        lines.append("|---|---|---|---|---|---|")
        for r in ROW_ORDER:
            e = hb["rows"].get(r)
            if not e:
                continue
            if "cider" in e:
                real, gray = f(e.get("cider")), f(e.get("cider_gray"))
                dp = f(e.get("delta_perception"))
            else:
                real = f(e.get("mean", {}).get("mean"))
                d = e.get("delta_perception") or {}
                gray = f((e.get("mean", {}).get("mean") - d["diff"]) if d else None)
                dp = (f"{f(d.get('diff'))} [{f(d.get('lo95'))}]" if d else "—")
            s = e.get("S")
            sc = (f"{f(s['S_point'],3)} [{f(s['S_lo95'],3)}, {f(s['S_hi95'],3)}]" if s else "—")
            lab = (e.get("label") or {}).get("label", "—")
            if (e.get("label") or {}).get("underpowered"):
                lab += " (underpowered)"
            lines.append(f"| {ROW_LABEL.get(r, r)} | {real} | {gray} | {dp} | {sc} | {lab} |")
    return "\n".join(lines)


def tests_table(res):
    T = res.get("tests", {})
    bh = res.get("bh", {})
    rej = set(bh.get("rejected", []))
    out = ["| id | test | statistic | p | BH (q=0.05, m=%s) |" % bh.get("m"),
           "|---|---|---|---|---|"]
    for tid in sorted(T, key=lambda x: (len(x), x)):
        t = T[tid]
        stat = ""
        if t.get("S"):
            stat = f"S={f(t['S']['S_point'],3)} [{f(t['S']['S_lo95'],3)}, {f(t['S']['S_hi95'],3)}]"
        elif "diff" in t:
            stat = f"Δ={f(t.get('diff'))} [{f(t.get('lo95'))}, {f(t.get('hi95'))}]"
        elif t.get("median_overlap") is not None:
            stat = f"overlap med {f(t['median_overlap'])} vs null p95 {f(t.get('median_null_p95'))}"
        elif t.get("median_srank") is not None:
            stat = f"median srank {f(t['median_srank'],1)}, band {t.get('band')}"
        elif t.get("P") is not None:
            stat = f"P={f(t['P'],3)} ({t.get('P_label')})"
        elif t.get("savings") is not None:
            stat = f"savings={f(t['savings'])}"
        verdict = ("**rejected (significant)**" if tid in rej else
                   "VOID — " + str(t.get("void_reason")) if t.get("p") is None else "not rejected")
        out.append(f"| {tid} | {t.get('what', '')} | {stat} | {f(t.get('p'), 4)} | {verdict} |")
    return "\n".join(out)


def census_table(byte_m, geom_m):
    out = []
    r = (byte_m or {}).get("results", {})
    if "2a" in r:
        out.append("**2a — vision tower across the VLA hop (CONFIRMATORY)**\n")
        out.append("| policy | max|Δ| (stored fp32) | byte-frozen | median ‖Δ‖/‖W‖ | "
                   "median top-k overlap | null p95 | verdict |")
        out.append("|---|---|---|---|---|---|---|")
        for pol, b in sorted(r["2a"].items()):
            out.append(f"| {pol} | {f(b.get('global_max_abs_delta'), 6)} | {b.get('byte_frozen')} | "
                       f"{f(b.get('median_rel_frob'))} | {f(b.get('median_left_overlap'))} | "
                       f"{f(b.get('median_null_p95'))} | "
                       f"{'H_vision-frozen' if b.get('byte_frozen') else ('preserved' if b.get('preserved') else 'rewritten')} |")
    if "2b" in r:
        b = r["2b"]
        out.append(f"\n**2b — PG1 vision vs the SigLIP-so400m release** "
                   f"(ASSUMPTION-GATED EXPLORATORY): {b.get('n_matched_keys')} matched keys, "
                   f"max|Δ| {f(b.get('global_max_abs_delta'),6)}, median ‖Δ‖/‖W‖ "
                   f"{f(b.get('median_rel_frob'))}, median overlap {f(b.get('median_left_overlap'))} "
                   f"vs null p95 {f(b.get('median_null_p95'))} → "
                   f"{'preserved' if b.get('preserved') else 'rewritten'}")
    if "2c" in r:
        c = r["2c"]
        out.append(f"\n**2c — gemma-2b → PG1 LM ΔW (CONFIRMATORY)**: {c['n_matrices']} matrices, "
                   f"median stable rank **{f(c.get('median_srank_delta'),1)}** vs the "
                   f"Frobenius-matched random band [{f(c.get('median_null_p2_5'),1)}, "
                   f"{f(c.get('median_null_p97_5'),1)}] → full-rank-like = "
                   f"**{c.get('fullrank_like')}**; median ‖Δ‖/‖W‖ {f(c.get('median_rel_frob'))}")
        ec = c.get("embed_compare", {})
        if ec:
            out.append(f"  · embedding table: gemma {ec.get('gemma_rows')} vs PG1 "
                       f"{ec.get('pg1_rows')}, max|Δ| on shared rows "
                       f"{f(ec.get('max_abs_delta_shared_rows'),6)}")
    if "2e" in r:
        out.append("\n**2e — VLA-hop raw-ΔW census (EXPLORATORY; every out-of-span number is RAW-ΔW)**\n")
        out.append("| contrast | median ‖Δ‖/‖W‖ | median srank(ΔW) | random band | median RAW out-of-span |")
        out.append("|---|---|---|---|---|")
        for tag, b in sorted(r["2e"].items()):
            out.append(f"| {tag} | {f(b.get('median_rel_frob'))} | {f(b.get('median_srank_delta'),1)} | "
                       f"[{f(b.get('median_null_p2_5'),1)}, {f(b.get('median_null_p97_5'),1)}] | "
                       f"{f(b.get('median_raw_out_of_span'))} |")
    if "2f" in r:
        out.append("\n**2f — embedding-table census (LACUNA addition)**\n")
        out.append("| comparison | max|Δ| | rel ‖Δ‖_F | rows changed |")
        out.append("|---|---|---|---|")
        for k, v in sorted(r["2f"].items()):
            if isinstance(v, dict) and "max_abs_delta_vs_pg1" in v:
                out.append(f"| {k} own head vs PG1 embed | {f(v['max_abs_delta_vs_pg1'],6)} | "
                           f"{f(v['rel_frob_vs_pg1'])} | {f(v.get('frac_rows_changed'))} |")
        pv = r["2f"].get("pi05_vs_pi0")
        if pv:
            out.append(f"| π0.5 head vs π0 head | {f(pv['max_abs_delta'],6)} | {f(pv['rel_frob'])} | — |")
    if geom_m and geom_m.get("pooled"):
        p = geom_m["pooled"]
        out.append(f"\n**2d — text-geometry preservation across the gemma→PG1 install**: pooled "
                   f"overlap {f(p['overlap'])}, CEILING (base split-half) {f(p['ceiling'])}, FLOOR "
                   f"(window-permuted) {f(p['floor'])} → **P = {f(p['P'],3)} ({p['P_label']})**; "
                   f"band lower-CI {f(p['band_lo95'])} → VOID = {p['band_void']}")
    return "\n".join(out)


def text_table(res):
    tl = res.get("text_ladder")
    if not tl:
        return "_text ladder not run_"
    out = [tl.get("note", ""), ""]
    for axis in ("mcq", "cloze", "rfp_cloze", "rfp_mcq"):
        blk = tl.get(axis)
        if not blk:
            continue
        for denom in ("vs_pg1", "vs_base"):
            d = blk.get(denom)
            if not d:
                continue
            pw = d["power"]
            out.append(f"\n**{axis} · CEILING = {denom[3:]}** — power gap {f(pw['gap'])} → "
                       f"{'PASS' if pw['passes'] else 'FAIL (no S reported)'}")
            if not pw["passes"]:
                continue
            out.append("")
            out.append("| row | acc | 95% CI | S [95% CI] | label |")
            out.append("|---|---|---|---|---|")
            for r, e in d["rows"].items():
                s = e.get("S")
                sc = (f"{f(s['S_point'],3)} [{f(s['S_lo95'],3)}, {f(s['S_hi95'],3)}]" if s else "—")
                out.append(f"| {r} | {f(e['acc'])} | [{f(e['ci']['lo95'])}, {f(e['ci']['hi95'])}] | "
                           f"{sc} | {(e.get('label') or {}).get('label','—')} |")
    if tl.get("ppl"):
        out.append("\n**wikitext ppl** — " + ", ".join(f"{k} {f(v,3)}" for k, v in tl["ppl"].items()))
    return "\n".join(out)


def grid_table(res):
    g = res.get("grid", {})
    return "```json\n" + json.dumps(g, indent=2, default=str) + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", required=True)
    ap.add_argument("--bytes", default="")
    ap.add_argument("--geom", default="")
    ap.add_argument("--arm3", default="")
    ap.add_argument("--half", default="confirmation")
    a = ap.parse_args()
    agg = load(a.agg)
    res = agg["results"]
    print("<!-- GENERATED by scripts/lacuna_tables.py — do not hand-edit numbers -->")
    print(f"\n### Gates and controls\n\n{gates_table(res)}")
    print(f"\n### The ladder ({a.half} half)\n{ladder_table(res, a.half)}")
    print(f"\n### Confirmatory family\n\n{tests_table(res)}")
    print(f"\n### Arm 2 — weight/geometry census\n\n{census_table(load(a.bytes), load(a.geom))}")
    print(f"\n### Text ladder (coverage; cell 4A-cloze)\n\n{text_table(res)}")
    print(f"\n### §11 grid (machine-filled)\n\n{grid_table(res)}")


if __name__ == "__main__":
    main()
