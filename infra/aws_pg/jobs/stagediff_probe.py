"""STAGEDIFF review probes (2026-09-05, after the W4 unblind; fresh prefixes results/stagediff/w5/<cell>/<n>).

Sub-probes, each independent, all banked under out/ with per-item vectors and samples:
  --bos          B1-beh under three start-token conventions: none, <|im_end|> (151645, the Molmo processors' BOS),
                 <|endoftext|> (151643); plus the fraction of prompts whose FULL-vocabulary argmax lies above the shared
                 prefix (action / added tokens) — a slice that hides such a prediction inflates the child.
  --lens-sizes   J-lens fit convergence: band pass@k of the item set under the banked lens_16 / lens_32 / lens_64 of this
                 checkpoint's own fit (C0: half a's 16 and 32, merged a+b as 64), the logit lens, and (--released, C0 only)
                 the Neuronpedia 479-prompt Qwen3-4B lens as a cross-checkpoint reading.
  --hop H --parent-fit … --child-fit …   I2 and TRACE redone with the position-0 term removed: δ̄ pooled over content
                 positions 1..4, the position-0 direction alone, the child's MEAN-activation direction (μ_C, positions
                 1..4) as the matched control, two random-difference draws; B1-beh and B2 under each projection. TRACE
                 top tokens banked per (layer, position) for δ̄, μ_C and the null under both lenses.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

MODULE = "infra.aws_pg.jobs.stagediff_probe"


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--lens-sizes", action="store_true")
    ap.add_argument("--fit", default=None, help="S3 prefix (…/out) of this checkpoint's fit; two comma-separated for C0 (a,b)")
    ap.add_argument("--released", action="store_true")
    ap.add_argument("--hop", default=None)
    ap.add_argument("--parent-fit", default=None)
    ap.add_argument("--child-fit", default=None)
    ap.add_argument("--n-rand", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dryrun", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if not a.dryrun:
        from infra.aws_pg.jobs._stagediff_shared import boot
        if boot(MODULE, a.ckpt, sys.argv[1:]):
            return
    import torch
    from infra.pg import stagediff_bank as SB, stagediff_interv as SV, stagediff_items as SI, stagediff_lens as SL, stagediff_models as SM
    from infra.aws_pg.jobs import _stagediff_shared as SH
    from infra.aws_pg.jobs.stagediff_pair import load_side
    bank = SB.Bank(a.out, "stagediff_probe", vars(a))
    with SH.Timer(bank, "load"):
        member = SM.stub_member(bos_id=1, seed=1) if a.dryrun else SM.load_ckpt(a.ckpt, a.device)
    tok = member["tok"]
    lm = SL.AnatomyLensModel(member)
    band = SM.BAND if not a.dryrun else (1, 2)
    bank.manifest({"ckpt": member["id"], "repo": member["repo"], "repo_sha": member["sha"], "hashes": member["hashes"], "bos_id": member["bos_id"]})
    sets = SI.load_sets()
    beh, ints = SI.beh_items(tok, sets), SI.int_items(tok, sets)
    ld = None
    if a.dryrun:
        from infra.pg.matrix_items import fake_load_dataset as ld
        for it in beh:
            it["target_ids"] = it["target_ids"] or SI.single_token_ids(tok, "1"); it["scorable"] = True
    mm = SI.mmlu_cloze_items("discovery", ld) + SI.mmlu_cloze_items("confirmation", ld)
    if a.smoke or a.dryrun:
        beh, ints = SI.smoke_subset(beh, 10), SI.smoke_subset(ints, 6)
        mm = SI.smoke_subset([m for m in mm if m["split"] == "discovery"], 1)[:12] + SI.smoke_subset([m for m in mm if m["split"] == "confirmation"], 1)[:12]
    tracked, tracked_mm = SH.tracked_hashes(beh), SH.tracked_hashes(mm, 1)
    Fwd = type(member["fwd"])

    # ---- BOS conventions + full-vocabulary argmax --------------------------------------------
    if a.bos:
        variants = {"none": None, "im_end": SM.MOLMO_BOS, "endoftext": 151643} if not a.dryrun else {"none": None, "one": 1, "two": 2}
        for name, bid in variants.items():
            f = Fwd(member["model"], tok, member["fwd"].device, bos_id=bid); f.batch_size = member["fwd"].batch_size
            keep = member["fwd"], member["bos_id"]
            member["fwd"], member["bos_id"] = f, bid
            with SH.Timer(bank, f"bos_{name}"):
                rec = SH.score_b1(member, beh)
                full = f.next_token_logits([it["prompt"] for it in beh])         # full vocabulary, no slice
                above = (full.argmax(-1) >= SM.V_SHARED).float()
                top_full = full.argmax(-1).tolist()
            SH.bank_records(bank, "B1-beh", f"bos_{name}", rec, tracked, sample_all=True, keys=("correct", "correct_first"))
            bank.put("controls", f"fullvocab_argmax_above_prefix_bos_{name}",
                     {"fraction": float(above.mean()), "n": int(above.numel()),
                      "per_half": {h: float(above[[i for i, it in enumerate(beh) if it["split"] == h]].mean()) for h in ("discovery", "confirmation")},
                      "examples": [{"hash": it["hash"], "prompt": it["prompt"][-40:], "full_argmax_id": t, "token": tok.decode([t])}
                                   for it, t, ab in zip(beh, top_full, above.tolist()) if ab][:5]})
            member["fwd"], member["bos_id"] = keep

    # ---- J-lens fit-size convergence -----------------------------------------------------------
    if a.lens_sizes:
        lenses = {}
        if a.dryrun:
            from infra.pg.stagediff_lens import fit_corpus, fit_lens
            seqs = fit_corpus(tok, n_seqs=4, seq_len=40, seed=0, docs=SH.fake_docs(20))["seqs"]
            l, _ = fit_lens(lm, seqs, dim_batch=4, ckpt_path=os.path.join(a.out, "ck.pt"), sizes=(2,), save_dir=a.out)
            lenses = {"lens_2": SL.load_lens(os.path.join(a.out, "lens_2.pt")), "lens_4": l}
        else:
            parts = a.fit.split(",")
            for i, prefix in enumerate(parts):
                SH.s3_fetch(prefix, os.path.join(a.out, "inputs", "fit", str(i)), ["lens_16.pt", "lens_32.pt", "lens.pt"])
            d0 = os.path.join(a.out, "inputs", "fit", "0")
            lenses["lens_16"] = SL.load_lens(os.path.join(d0, "lens_16.pt"))
            lenses["lens_32"] = SL.load_lens(os.path.join(d0, "lens_32.pt"))
            lenses["lens_64"] = SL.merge_lenses([os.path.join(a.out, "inputs", "fit", str(i), "lens.pt") for i in range(len(parts))])
            if a.released:
                from infra.aws_pg.jobs.stagediff_preflight import released_lens
                lenses["released_qwen3_4b_base_479"], meta = released_lens(a.out)
                bank.put("controls", "released_lens", {"hf_model_name": meta["hf_model_name"], "n_prompts": lenses["released_qwen3_4b_base_479"].n_prompts})
        for l in lenses.values():
            SL.lens_to(l, lm.device)
        with SH.Timer(bank, "lens_sizes"):
            acts = SL.item_acts(lm, ints)
            out = {}
            for name, l in list(lenses.items()) + [("logit_lens", None)]:
                prof = SL.rank_profile(lm, ints, acts, lens=l)
                bank.per_item(f"B1-int_{name}", prof)
                out[name] = {half: {f"pass@{k}": SL.pass_at_k(prof, band, k, half)["overall"] for k in (1, 10, 25)} for half in ("discovery", "confirmation")}
                out[name]["n_prompts"] = getattr(l, "n_prompts", None)
                out[name]["layer_curve_k10_all"] = SL.layer_curve(prof, 10)
        bank.put("readouts", "lens_sizes", out)

    # ---- I2 / TRACE without position 0 --------------------------------------------------------
    if a.hop:
        if not a.dryrun:
            from infra.aws_pg.jobs.stagediff_pair import fetch_inputs
            fetch_inputs(a)
        else:
            from infra.aws_pg.jobs import stagediff_fit
            for side, seed in (("parent", 0), ("child", 1)):
                d = os.path.join(a.out, "inputs", side, "0")
                if not os.path.exists(os.path.join(d, "lens.pt")):
                    stagediff_fit.main(["--dryrun", "--out", d, "--stub-seed", str(seed)])
        lens_P, tbP, nbP, _ = load_side(a.out, "parent")
        lens_C, tbC, nbC, _ = load_side(a.out, "child")
        SL.lens_to(lens_C, lm.device)
        AP, AC = tbP["acts"].float(), tbC["acts"].float()                 # [n, L, 5, d]
        dbar = AC.mean(0) - AP.mean(0)                                     # [L, 5, d]
        muC = AC[:, :, 1:].mean((0, 2))                                    # child mean activation, positions 1..4
        dirs = {"I2_pos1to4": SV.unit_rows(dbar[:, 1:].mean(1)), "I2_pos0only": SV.unit_rows(dbar[:, 0]),
                "I2_meanC": SV.unit_rows(muC), "I2_pos0to4_asrun": SV.unit_rows(dbar.mean(1))}
        rd = SV.norm_match(SV.random_diffs(nbP["acts"], a.n_rand, seed=0), dbar[:, 1:].mean(1))
        for k in range(a.n_rand):
            dirs[f"I2rand{k}"] = SV.unit_rows(rd)[k]
        cosm = {n: float(torch.nn.functional.cosine_similarity(u[list(band)], dirs["I2_meanC"][list(band)], dim=-1).mean()) for n, u in dirs.items()}
        bank.put("controls", "I2_directions", {"cos_with_meanC_band": cosm,
                                               "delta_norm_by_pos_L20": dbar[20 if not a.dryrun else 1].norm(dim=-1).tolist(),
                                               "pos0_energy_share_band": float(sum((dbar[L, 0].norm() ** 2) / (dbar[L].norm(dim=-1) ** 2).sum() for L in band) / len(band))})
        for name, u in dirs.items():
            with SV.ProjectOut(lm.layers, {L: u[L] for L in band}):
                with SH.Timer(bank, f"B1-beh_{name}"):
                    SH.bank_records(bank, "B1-beh", name, SH.score_b1(member, beh), tracked, sample_all=True, keys=("correct", "correct_first"))
                with SH.Timer(bank, f"B2_{name}"):
                    SH.bank_records(bank, "B2", name, SH.score_b2(member, mm), tracked_mm)
        with SH.Timer(bank, "B1-beh_clean"):
            SH.bank_records(bank, "B1-beh", "clean", SH.score_b1(member, beh), tracked, sample_all=True, keys=("correct", "correct_first"))
        with SH.Timer(bank, "B2_clean"):
            SH.bank_records(bank, "B2", "clean", SH.score_b2(member, mm), tracked_mm)
        # TRACE tokens per (layer, position) under both lenses, for δ̄, μ_C and one null draw
        robot = set(SI.robot_vocab_ids(tok)["ids"])
        layers = [L for L in (12, 16, 20, 24, 28, 31) if L in lens_C.jacobians] if not a.dryrun else [1, 2]
        tr = {}
        for vname, V in (("delta", dbar), ("meanC", muC.unsqueeze(1).expand(-1, 5, -1)), ("null0", rd[0].unsqueeze(1).expand(-1, 5, -1))):
            for lname, ln in (("jlens", lens_C), ("logitlens", None)):
                cells = {}
                for L in layers:
                    for j in range(5):
                        lg = SL.lens_logits(lm, V[L, j].to(lm.device), L, ln)
                        ids = SL.topk_ids(lg, 10)
                        cells[f"{L},{j}"] = {"tokens": [tok.decode([i]) for i in ids], "relevance": SL.relevance(ids, robot)}
                tr[f"{vname}_{lname}"] = cells
        best14 = {ln: max((c["relevance"], k) for k, c in tr[f"delta_{ln}"].items() if int(k.split(",")[1]) >= 1) for ln in ("jlens", "logitlens")}
        bank.put("readouts", "TRACE_probe", {"cells": tr, "best_relevance_positions1to4": {ln: {"relevance": v[0], "cell": v[1]} for ln, v in best14.items()}})
    bank.top("status", "done")
    bank.event("done", out=a.out)


if __name__ == "__main__":
    main()
