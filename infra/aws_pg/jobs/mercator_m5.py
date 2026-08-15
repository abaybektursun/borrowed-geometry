"""M-5 — sink-aware gradient compression (queue item 5). Wave P, Register B.

    THE ENGINEERING CLAIM THIS TESTS. M-Q stage 2 and M-A3 stage 2 both found the same thing from
    different directions: the core absorbs a large share of the gradient (~5x isotropic) and Adam
    delivers very little motion there (delivery ratio ~0.2 against ~7 for a random subspace). If
    that is right, gradient bytes spent on sink coordinates are bytes spent on motion that will not
    happen — so a top-k compressor that EXCLUDES the sink before choosing its k entries should,
    at the same bandwidth, spend those slots on coordinates that do move.

    REFUTER (pre-logged): sink-excluded top-k is no better than naive top-k at matched bandwidth,
    or no better than the twin-excluded control.

FOUR ARMS AT MATCHED BANDWIDTH, plus the two references:

    dense           no compression — the ceiling every compressor is measured against
    topk            naive magnitude top-k, the incumbent
    topk_no_sink    project the sink out, THEN take the top k of what is left
    topk_no_twin    identical, on a matched-random 32-dim subspace — THE control, because
                    "removing any 32 directions before ranking" is a different claim from
                    "removing the SINK"
    topk_no_anti    the structured alternative: remove the consensus TOP directions instead,
                    which is where the gradient's energy actually concentrates

BANDWIDTH IS COUNTED, NOT ASSUMED. Every arm sends the same k values plus their indices per
matrix per step, so the per-step payload is identical by construction; the excluding arms carry a
ONE-TIME basis cost (32 x n floats, sent once, not per step) and the arm reports it as a number of
steps' worth of payload rather than waving at it. A compressor whose fixed cost exceeds the run's
savings is not a compressor, and the row says which regime it is in.

FAIL LOUD: no try/except, no synthetic fallback.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

from infra.pg import darwin_train as T
from infra.pg import humboldt_core as H
from infra.pg import humboldt_weights as WT
from infra.pg import mercator_core as M
from infra.pg import mercator_program as P

ARM = "M-5"
ARMS = ("dense", "topk", "topk_no_sink", "topk_no_twin", "topk_no_anti")
EXCLUDE = {"topk_no_sink": "core32", "topk_no_twin": "haar32_s0", "topk_no_anti": "anti32"}
PPL_CORPUS = "wikitext2:window512"
TASK_CORPUS = "codeparrot-clean-valid:completion200"
# The bandwidth ladder, as a fraction of each matrix's entries kept per step.
KEEP_FRACTIONS = (0.001, 0.01, 0.05, 0.2)


def compress(g, keep: int, U=None):
    """Magnitude top-`keep` of the gradient, optionally after projecting a subspace out.

    Returns (compressed, n_sent). The projection happens BEFORE the ranking, which is the whole
    point: excluding afterwards would send the same entries and merely zero some of them, spending
    the bandwidth and gaining nothing.
    """
    import torch
    x = g if U is None else g - (g @ U) @ U.T
    flat = x.reshape(-1)
    k = min(int(keep), flat.numel())
    idx = torch.topk(flat.abs(), k, sorted=False).indices
    outv = torch.zeros_like(flat)
    outv[idx] = flat[idx]
    return outv.reshape(x.shape), k


def main():
    ap = argparse.ArgumentParser(description="M-5 — sink-aware gradient compression")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-fractions", default=",".join(str(f) for f in KEEP_FRACTIONS))
    ap.add_argument("--types", default="q_proj,o_proj")
    ap.add_argument("--layers", default="12,13,14,15,16,17")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    H.hf_setup()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fracs = [float(x) for x in a.keep_fractions.split(",") if x.strip()]
    M.check_dose_grid(fracs, arm=ARM)
    types = tuple(t.strip() for t in a.types.split(",") if t.strip())
    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    meta = P.ARMS[ARM]
    exp = M.fetch_expectations(H.cache_dir(out, "mercator_wp") / "expectations.jsonl")
    expected_ref = exp.require(ARM)
    at = M.Atlas(out, arm=ARM, run_id="m_5", register=meta["register"], wave=meta["wave"],
                 expected_ref=expected_ref, queue_item=meta["queue_item"])
    sur = M.SurpriseLog(out)
    gates = H.Gates(out)
    optinfo = M.check_optimizer(ARM, "darwin_train.ExactAdam", offload_exact_fp32=False)

    import torch
    from huggingface_hub import HfApi
    from transformers import PaliGemmaProcessor
    from infra.aws_pg.jobs.invariant_core_func import (_decoder_layers, _load_full_pg1,
                                                       _ppl_blankimg)
    from infra.aws_pg.jobs.darwin_w1_u import build_batches, eval_task_loss, text_task_rows

    assert torch.cuda.is_available(), "no CUDA"
    api = HfApi()
    base_sha = api.model_info(WT.PG1_REPO).sha
    model = _load_full_pg1(base_sha, "cuda")
    processor = PaliGemmaProcessor.from_pretrained(WT.PG1_REPO, revision=base_sha)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = T.trainable_modules(_decoder_layers(model), types=types, layers=layers)
    for mod in mods.values():
        mod.weight.requires_grad_(True)
    pristine = {k: m.weight.detach().to(torch.float32).clone() for k, m in mods.items()}
    train_rows, eval_rows = text_task_rows(a.n_train, a.n_eval, a.seed)
    train_b = build_batches(processor, train_rows, "cuda")
    eval_b = build_batches(processor, eval_rows, "cuda")
    bank_dir = M.fetch_all_banks(H.cache_dir(out, "banks"))
    banks = {k: {b: torch.as_tensor(WT.load_bank(bank_dir, k[0], k[1], b), device="cuda",
                                    dtype=torch.float32)
                 for b in sorted(set(EXCLUDE.values()))} for k in mods}
    base_ppl = float(_ppl_blankimg(model, processor, "cuda", n_seq=a.n_seq)["ppl"])
    n_entries = int(sum(m.weight.numel() for m in mods.values()))
    basis_floats = int(sum(banks[k]["core32"].numel() for k in mods))
    print(f"[M-5] base ppl={base_ppl:.5f}; {n_entries} trainable entries across {len(mods)} cells; "
          f"one-time basis payload {basis_floats} floats", flush=True)

    def run(arm, frac):
        for k, m in mods.items():
            m.weight.data.copy_(pristine[k].to(m.weight.dtype))
        opt = T.ExactAdam([m.weight for m in mods.values()], lr=a.lr)
        rng = np.random.default_rng(H.cell_seed(a.seed, ARM, arm, f"{frac:g}"))
        bank = EXCLUDE.get(arm)
        sent = 0
        model.train()
        for _step in range(a.steps):
            b = train_b[int(rng.integers(0, len(train_b)))]
            opt.zero_grad()
            model(input_ids=b["input_ids"], labels=b["labels"]).loss.backward()
            if arm != "dense":
                with torch.no_grad():
                    for key, m in mods.items():
                        g = m.weight.grad.to(torch.float32)
                        keep = max(1, int(round(frac * g.numel())))
                        cg, n = compress(g, keep,
                                         None if bank is None else banks[key][bank])
                        m.weight.grad = cg.to(m.weight.grad.dtype)
                        sent += n
            opt.step()
        model.eval()
        ppl = float(_ppl_blankimg(model, processor, "cuda", n_seq=a.n_seq)["ppl"])
        task = eval_task_loss(model, eval_b)
        motion = float(np.sqrt(sum(
            float(((m.weight.detach().to(torch.float32) - pristine[k]) ** 2).sum())
            for k, m in mods.items())))
        per_step = sent / a.steps if arm != "dense" else n_entries
        return {"arm": arm, "keep_fraction": frac if arm != "dense" else 1.0, "ppl": ppl,
                "task_loss": task, "total_motion": motion,
                "values_sent_per_step": per_step,
                "one_time_basis_floats": 0 if bank is None else basis_floats,
                "basis_cost_in_steps": (0.0 if bank is None else basis_floats / max(per_step, 1)),
                "excluded_bank": bank}

    cells = {}
    dense = run("dense", 1.0)
    cells["dense"] = dense
    at.add("compression_task_loss", value=dense["task_loss"], corpus_id=TASK_CORPUS,
           model_id=WT.PG1_REPO, model_sha=base_sha, incumbent_id="dense", flags=dense)
    print(f"[M-5] dense: task={dense['task_loss']:.4f} ppl={dense['ppl']:.4f}", flush=True)
    for frac in fracs:
        for arm in ARMS[1:]:
            c = run(arm, frac)
            cells[f"{arm}@{frac:g}"] = c
            bid = EXCLUDE.get(arm)
            at.add("compression_task_loss", value=c["task_loss"], dose=frac, bank_id=bid,
                   corpus_id=TASK_CORPUS, model_id=WT.PG1_REPO, model_sha=base_sha,
                   incumbent_id="topk", flags={**c, "dense_task_loss": dense["task_loss"],
                                               "steps": a.steps, "lr": a.lr,
                                               "optimizer": optinfo})
            at.add("compression_ppl", value=c["ppl"], dose=frac, bank_id=bid,
                   corpus_id=PPL_CORPUS, model_id=WT.PG1_REPO, model_sha=base_sha,
                   flags={**c, "base_ppl": base_ppl, "dense_ppl": dense["ppl"]})
            print(f"[M-5] {arm:14s} keep={frac:<6g} task={c['task_loss']:.4f} "
                  f"ppl={c['ppl']:.4f} sent/step={c['values_sent_per_step']:.0f} "
                  f"basis_cost={c['basis_cost_in_steps']:.1f} steps", flush=True)
        M.s3_sync_incremental(out)

    at.check_readout_corpus(["compression_task_loss", "compression_ppl"])
    # ---- the refuter, at every bandwidth ------------------------------------------------------
    by_frac = {}
    for frac in fracs:
        naive = cells[f"topk@{frac:g}"]["task_loss"]
        sink = cells[f"topk_no_sink@{frac:g}"]["task_loss"]
        twin = cells[f"topk_no_twin@{frac:g}"]["task_loss"]
        anti = cells[f"topk_no_anti@{frac:g}"]["task_loss"]
        by_frac[frac] = {"topk": naive, "no_sink": sink, "no_twin": twin, "no_anti": anti,
                         "beats_naive": bool(sink < naive), "beats_twin": bool(sink < twin),
                         "recovered_vs_dense": ((naive - sink) / (naive - dense["task_loss"])
                                                if naive != dense["task_loss"] else float("nan"))}
    wins = [f for f, v in by_frac.items() if v["beats_naive"] and v["beats_twin"]]
    gates.record("m5_sink_exclusion_beats_naive_and_twin_at_some_bandwidth", bool(wins),
                 winning_fractions=wins, by_bandwidth=by_frac,
                 note=("both comparisons are required: beating naive top-k while not beating the "
                       "twin-excluded control means 'removing any 32 directions helps', which is "
                       "a different claim"))
    gates.record("m5_basis_cost_is_amortised",
                 bool(all(cells[f"topk_no_sink@{f:g}"]["basis_cost_in_steps"] < a.steps
                          for f in fracs)),
                 basis_cost_in_steps={f"{f:g}": cells[f"topk_no_sink@{f:g}"]["basis_cost_in_steps"]
                                      for f in fracs}, run_steps=a.steps,
                 note=("the excluding arms send the basis once; if that costs more than the run "
                       "sends in total, the saving is a rounding error on the overhead"))
    best = min(fracs, key=lambda f: by_frac[f]["no_sink"])
    sur.add(arm=ARM, expected_ref=expected_ref, cell=f"keep={best:g}",
            statistic="compression_task_loss/core32",
            s=M.surprise(by_frac[best]["no_sink"], by_frac[best]["no_twin"],
                         [by_frac[f]["no_twin"] for f in fracs]))

    info = at.to_parquet()
    sur.to_parquet()
    M.write_json(out, f"{ARM}_result.json",
                 {"arm": ARM, "queue_item": meta["queue_item"], "refuter": meta["refuter"],
                  "expected_ref": expected_ref, "provenance": M.provenance(), "utc": M.utc_now(),
                  "atlas": info, "base_repo": WT.PG1_REPO, "base_sha": base_sha,
                  "types": list(types), "layers": layers, "steps": a.steps, "lr": a.lr,
                  "keep_fractions": fracs, "optimizer": optinfo, "base_ppl": base_ppl,
                  "n_trainable_entries": n_entries, "one_time_basis_floats": basis_floats,
                  "dense": dense, "cells": cells, "by_bandwidth": by_frac,
                  "winning_fractions": wins})
    print("M5_OK " + json.dumps({"rows": info["n_rows"], "winning_fractions": wins,
                                 "by_bandwidth": {str(k): v["beats_naive"]
                                                  for k, v in by_frac.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
