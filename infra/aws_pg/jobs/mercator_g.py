"""M-G — repair-π0 readers: can 32 numbers per layer give a lost faculty back? (standing W1-G).

π0's backbone is a Gemma-1 decoder that was trained for robot control. Installed back into the PG1
vision-language shell it produces a model that has LOST captioning and VQA — a documented lost
faculty, not a synthetic ablation. That is the setting this arm needs, and it is why the arm is
about REPAIR rather than about damage.

    THE TREATMENT. A rank-r READER per layer, confined to a bank:

        h_L  <-  h_L + U_L A_L (U_L^T h_L)            A_L is r x r, U_L is the bank

    It reads the residual stream ONLY through the bank's 32 coordinates, writes back only into
    them, and carries r^2 parameters per layer. Everything else — the shell, the backbone, the
    vision tower, the projector — stays frozen.

    REFUTER (pre-logged): core readers <= twin readers.

WHAT MAKES IT A MEASUREMENT:

  * EQUAL CAPACITY BY CONSTRUCTION. Every bank gets the same A_L shape, so the comparison across
    banks is a comparison of WHERE the reader looks, with the parameter count held fixed. That is
    the one thing a "the core is special" claim needs and the easiest thing to lose.
  * A FLOOR AND A CEILING, both measured in the same run. The floor is the un-repaired re-shell:
    whatever the readers achieve has to beat doing nothing. The ceiling is a small full fine-tune
    of q_proj at the same step budget — vastly more parameters — so "the readers recover X% of
    what is recoverable" is a statement with a denominator.
  * A CAPACITY DOSE LADDER. r in {4, 8, 16, 32}: a monotone knob, so a bank that wins only at one
    capacity is visible as such rather than as a headline.
  * TWO FACULTIES. COCO captioning (corpus CIDEr-D) and VQAv2 (per-item accuracy), because a
    repair that only moves a corpus metric is a different claim from one that also moves an
    item-level one.

The re-shell, the task battery, and the eval runner are all imported unchanged
(`lacuna_shell.build_row_policy`, `projector_ablation.build_tasks/eval_task`), so a difference
between this arm and LACUNA's numbers cannot be a difference of harness.

FAIL LOUD: no try/except, no synthetic fallback.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

from infra.pg import humboldt_core as H
from infra.pg import humboldt_weights as WT
from infra.pg import mercator_core as M
from infra.pg import mercator_program as P

ARM = "M-G"
BANKS = ("core32", "anti32", "complement32", "topsigma32",
         "haar32_s0", "haar32_s1", "haar32_s2")
RANKS = (4, 8, 16, 32)
TASKS = ("coco_captions", "vqav2")
# The re-shell's own key for the policy, not the repo id: `lacuna_shell.POLICY_REPOS` maps
# "pi0" -> "lerobot/pi0_base", and passing the repo id instead raised KeyError('pi0_base') after
# the arm had already evaluated both intact tasks (journal 2026-08-15 defect D29).
POLICY = "pi0"


class BankReader:
    """Per-layer rank-r reader confined to a bank: h <- h + U A (U^T h).

    Written as an additive correction inside the bank so that A = 0 is EXACTLY the un-repaired
    model — the floor and the r=0 treatment are the same forward, not two forwards that happen to
    agree. `A` is the only thing that trains.
    """

    def __init__(self, layers, device, basis_by_layer, rank: int):
        import torch
        self.layers = layers
        self.rank = int(rank)
        self.U = {}
        self.A = {}
        for L, U in basis_by_layer.items():
            assert U.shape[1] >= rank, f"bank at layer {L} has {U.shape[1]} < rank {rank}"
            self.U[L] = torch.as_tensor(U[:, :rank], device=device, dtype=torch.float32)
            # ZERO INIT, and there is no seed for that reason: at A = 0 the reader is EXACTLY the
            # un-repaired model, so every arm starts from the same forward and the floor is the
            # step-0 state of every treatment rather than a separately measured thing.
            self.A[L] = torch.zeros(rank, rank, device=device, dtype=torch.float32,
                                    requires_grad=True)
        self.keys = sorted(self.U)
        self._handles = []

    @property
    def n_params(self) -> int:
        return len(self.keys) * self.rank * self.rank

    def parameters(self):
        return [self.A[L] for L in self.keys]

    def _mk(self, L):
        import torch

        def pre_hook(_m, args):
            x = args[0]
            U, A = self.U[L], self.A[L]
            z = x.to(torch.float32) @ U
            return (x + ((z @ A) @ U.T).to(x.dtype),) + tuple(args[1:])
        return pre_hook

    def __enter__(self):
        for L in self.keys:
            self._handles.append(
                self.layers[L].self_attn.q_proj.register_forward_pre_hook(self._mk(L)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


def main():
    ap = argparse.ArgumentParser(description="M-G — repair-pi0 readers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ranks", default=",".join(str(r) for r in RANKS))
    ap.add_argument("--banks", default=",".join(BANKS))
    ap.add_argument("--n-train", type=int, default=192)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ft-lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    H.hf_setup()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ranks = [int(r) for r in a.ranks.split(",") if r.strip()]
    banks_wanted = [b.strip() for b in a.banks.split(",") if b.strip()]
    M.check_dose_grid([float(r) for r in ranks], arm=ARM)
    meta = P.ARMS[ARM]
    exp = M.fetch_expectations(H.cache_dir(out, "mercator_w1") / "expectations.jsonl")
    expected_ref = exp.require(ARM)
    at = M.Atlas(out, arm=ARM, run_id="m_g", register=meta["register"], wave=meta["wave"],
                 expected_ref=expected_ref, queue_item=meta["queue_item"])
    sur = M.SurpriseLog(out)
    gates = H.Gates(out)

    import torch
    from contextlib import nullcontext
    from huggingface_hub import HfApi
    from transformers import PaliGemmaProcessor
    from infra.pg import lacuna_shell as LS
    from infra.pg import projector_ablation as PA
    from infra.pg import darwin_train as T
    from infra.aws_pg.jobs.invariant_core_func import _decoder_layers, _load_full_pg1

    assert torch.cuda.is_available(), "no CUDA"
    assert POLICY in LS.POLICY_REPOS, (
        f"{POLICY!r} is not a key of lacuna_shell.POLICY_REPOS "
        f"({sorted(LS.POLICY_REPOS)}); the re-shell takes the policy's KEY, not its repo id")
    # The corpus (CIDEr-D) task needs pycocoevalcap, which the AMI does not carry. Installed here,
    # BEFORE any scoring, so the failure mode is a loud install error at second zero rather than a
    # crash after the first task has already been evaluated.
    M.ensure_pycocoevalcap()
    api = HfApi()
    base_sha = api.model_info(WT.PG1_REPO).sha
    model = _load_full_pg1(base_sha, "cuda")
    processor = PaliGemmaProcessor.from_pretrained(WT.PG1_REPO, revision=base_sha)
    layers = _decoder_layers(model)
    bank_dir = M.fetch_all_banks(H.cache_dir(out, "banks"))
    basis = {b: {L: WT.load_bank(bank_dir, "q_proj", L, b) for L in range(len(layers))}
             for b in banks_wanted}

    tasks = {t.name: t for t in PA.build_tasks() if t.name in TASKS}
    assert set(tasks) == set(TASKS), f"battery gave {sorted(tasks)}, wanted {sorted(TASKS)}"
    items = {k: PA.load_eval_items(t, a.n_train + a.n_eval, seed=a.seed)
             for k, t in tasks.items()}
    train_rows = {k: v[: a.n_train] for k, v in items.items()}
    eval_rows = {k: v[a.n_train:] for k, v in items.items()}
    print(f"[M-G] battery {sorted(tasks)}; {a.n_train} train / {a.n_eval} eval items each",
          flush=True)

    def evaluate(label, ctx=None):
        scores = {}
        for k, t in tasks.items():
            with (ctx if ctx is not None else nullcontext()):
                r = PA.eval_task(model, processor, t, eval_rows[k], "cuda",
                                 batch_size=min(8, a.batch * 2))
            scores[k] = r
            print(f"[M-G] {label:24s} {k:15s} score={r['score']:.4f} "
                  f"CI={r['ci95']} n={r['n']}", flush=True)
        return scores

    def supervised_batches(k, rows):
        """Teacher-forced (prompt, target) batches for one task, batch 1.

        The training target is the task's own first reference — the same string the eval scorer
        compares against — so the objective and the readout are about the same thing.
        """
        t = tasks[k]
        out_b = []
        for r in rows:
            ref = M.battery_supervised_target(t, r)
            if not str(ref).strip():
                continue
            prompt, img = t.prompt_fn(r), t.image_fn(r).convert("RGB")
            inp = processor(text=[prompt], images=[img], suffix=[str(ref)],
                            return_tensors="pt", padding=False).to("cuda")
            inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
            out_b.append(inp)
        assert out_b, f"{k}: no usable supervised rows"
        return out_b

    # BUILD THE TRAINING BATCHES FIRST. They cost seconds and they are where the per-task target
    # rules can be wrong; evaluating two tasks before discovering that VQAv2 yielded zero rows is
    # what defect M-D36 cost.
    sup = {k: supervised_batches(k, train_rows[k]) for k in TASKS}
    print(f"[M-G] supervised batches: " +
          " ".join(f"{k}={len(v)}" for k, v in sup.items()), flush=True)

    # ---- the three reference points -----------------------------------------------------------
    pg1_scores = evaluate("pg1_shell (intact)")
    info_reshell = LS.build_row_policy(model, POLICY, embed="own")
    floor = evaluate("pi0_reshell (floor)")
    for k in TASKS:
        at.add("repair_task_score", value=float(pg1_scores[k]["score"]),
               ci_lo=pg1_scores[k]["ci95"][0], ci_hi=pg1_scores[k]["ci95"][1],
               n=pg1_scores[k]["n"], corpus_id=tasks[k].dataset, incumbent_id="pg1_intact",
               model_id=WT.PG1_REPO, model_sha=base_sha,
               flags={"role": "intact PG1 shell", "task": k, "rank": None})
        at.add("repair_task_score", value=float(floor[k]["score"]), ci_lo=floor[k]["ci95"][0],
               ci_hi=floor[k]["ci95"][1], n=floor[k]["n"], corpus_id=tasks[k].dataset,
               incumbent_id="unrepaired_reshell", model_id=WT.PG1_REPO, model_sha=base_sha,
               flags={"role": "un-repaired pi0 re-shell (the floor)", "task": k, "rank": 0,
                      **{f"install_{kk}": vv for kk, vv in info_reshell.items()
                         if isinstance(vv, (int, float, str, bool))}})
    lost = {k: float(pg1_scores[k]["score"] - floor[k]["score"]) for k in TASKS}
    faculty_lost = all(v > 0 for v in lost.values())
    gates.record("g_reshell_actually_lost_the_faculty", faculty_lost, lost=lost,
                 pg1={k: pg1_scores[k]["score"] for k in TASKS},
                 reshell={k: floor[k]["score"] for k in TASKS},
                 outcome=None if faculty_lost else M.VOID_INSTRUMENT,
                 note=("repair is only measurable if something was lost; a re-shell that scores "
                       "as well as PG1 leaves nothing to recover"))
    assert faculty_lost, (
        f"the pi0 re-shell did not lose either faculty (deltas {lost}); there is nothing to "
        f"repair and every recovery fraction below would have a zero denominator")

    def train_module(params, lr, ctx, label):
        opt = torch.optim.AdamW(params, lr=lr)
        rng = np.random.default_rng(H.cell_seed(a.seed, ARM, label, "train"))
        order = [(k, i) for k in TASKS for i in range(len(sup[k]))]
        model.train()
        hist = []
        with ctx:
            for step in range(a.steps):
                loss = 0.0
                for _ in range(a.batch):
                    k, i = order[int(rng.integers(0, len(order)))]
                    loss = loss + model(**sup[k][i]).loss
                loss = loss / a.batch
                opt.zero_grad()
                loss.backward()
                opt.step()
                hist.append(float(loss.detach()))
                if (step + 1) % 50 == 0:
                    print(f"    {label} step {step+1}/{a.steps} loss={hist[-1]:.5f}", flush=True)
        model.eval()
        return hist

    reshell_sd = {n: p.detach().clone() for n, p in model.named_parameters()}

    def restore_reshell():
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(reshell_sd[n])

    # ---- the ceiling: a small full fine-tune of q_proj at the same step budget -----------------
    for p in model.parameters():
        p.requires_grad_(False)
    ft_mods = T.trainable_modules(layers, types=("q_proj",), layers=list(range(len(layers))))
    for m_ in ft_mods.values():
        m_.weight.requires_grad_(True)
    train_module([m_.weight for m_ in ft_mods.values()], a.ft_lr, nullcontext(), "ceiling_qproj")
    ceiling = evaluate("qproj full-FT (ceiling)")
    n_ceiling = int(sum(m_.weight.numel() for m_ in ft_mods.values()))
    for k in TASKS:
        at.add("repair_task_score", value=float(ceiling[k]["score"]),
               ci_lo=ceiling[k]["ci95"][0], ci_hi=ceiling[k]["ci95"][1], n=ceiling[k]["n"],
               corpus_id=tasks[k].dataset, incumbent_id="qproj_full_ft",
               model_id=WT.PG1_REPO, model_sha=base_sha,
               flags={"role": "small full-FT ceiling", "task": k, "n_params": n_ceiling,
                      "steps": a.steps, "lr": a.ft_lr})
    restore_reshell()
    for m_ in ft_mods.values():
        m_.weight.requires_grad_(False)
    headroom = {k: float(ceiling[k]["score"] - floor[k]["score"]) for k in TASKS}
    print(f"[M-G] recoverable headroom {headroom} ({n_ceiling} ceiling params)", flush=True)

    # ---- the readers --------------------------------------------------------------------------
    results = {}
    for bid in banks_wanted:
        for r in ranks:
            reader = BankReader(layers, "cuda", basis[bid], r)
            train_module(reader.parameters(), a.lr, reader, f"{bid}/r{r}")
            sc = evaluate(f"reader {bid}/r{r}", ctx=reader)
            cell = {"bank": bid, "rank": r, "n_params": reader.n_params,
                    "scores": {k: float(sc[k]["score"]) for k in TASKS},
                    "recovered_fraction": {k: ((sc[k]["score"] - floor[k]["score"])
                                               / headroom[k]) if headroom[k] > 0 else float("nan")
                                           for k in TASKS}}
            results[f"{bid}@r{r}"] = cell
            for k in TASKS:
                at.add("repair_task_score", value=float(sc[k]["score"]), dose=float(r),
                       bank_id=bid, ci_lo=sc[k]["ci95"][0], ci_hi=sc[k]["ci95"][1],
                       n=sc[k]["n"], corpus_id=tasks[k].dataset, model_id=WT.PG1_REPO,
                       model_sha=base_sha,
                       flags={**cell, "task": k, "role": "bank reader", "steps": a.steps,
                              "lr": a.lr, "floor": float(floor[k]["score"]),
                              "ceiling": float(ceiling[k]["score"])})
                at.add("repair_recovered_fraction", value=cell["recovered_fraction"][k],
                       dose=float(r), bank_id=bid, corpus_id=tasks[k].dataset,
                       model_id=WT.PG1_REPO, model_sha=base_sha,
                       flags={"task": k, "definition": "(score - floor) / (ceiling - floor)",
                              "n_params": reader.n_params, "ceiling_params": n_ceiling})
            restore_reshell()
            del reader
            torch.cuda.empty_cache()

    # ---- the refuter --------------------------------------------------------------------------
    at.check_readout_corpus(["repair_task_score", "repair_recovered_fraction"])
    summary = {}
    for k in TASKS:
        best = {b: max(results[f"{b}@r{r}"]["scores"][k] for r in ranks) for b in banks_wanted}
        twins = [best[b] for b in ("haar32_s0", "haar32_s1", "haar32_s2") if b in best]
        summary[k] = {"best_by_bank": best, "twin_band": [min(twins), max(twins)],
                      "floor": float(floor[k]["score"]),
                      "ceiling": float(ceiling[k]["score"]),
                      "core_beats_twins": bool(best["core32"] > max(twins)),
                      "core_beats_floor": bool(best["core32"] > floor[k]["score"])}
        gates.record(f"g_core_readers_beat_twin_readers_{k}", summary[k]["core_beats_twins"],
                     core=best["core32"], twins=twins, floor=float(floor[k]["score"]),
                     ceiling=float(ceiling[k]["score"]),
                     note="the pre-logged refuter: core readers <= twin readers")
        gates.record(f"g_readers_beat_the_floor_{k}", summary[k]["core_beats_floor"],
                     core=best["core32"], floor=float(floor[k]["score"]),
                     note="a reader that does not beat doing nothing repairs nothing")
        sur.add(arm=ARM, expected_ref=expected_ref, cell=k,
                statistic=f"repair_task_score/{k}/core32",
                s=M.surprise(best["core32"], float(np.mean(twins)), twins))

    info = at.to_parquet()
    sur.to_parquet()
    M.write_json(out, f"{ARM}_result.json",
                 {"arm": ARM, "queue_item": meta["queue_item"], "refuter": meta["refuter"],
                  "expected_ref": expected_ref, "provenance": M.provenance(), "utc": M.utc_now(),
                  "atlas": info, "shell_repo": WT.PG1_REPO, "shell_sha": base_sha,
                  "policy": POLICY, "reshell_install": info_reshell, "tasks": list(TASKS),
                  "ranks": ranks, "banks": banks_wanted, "steps": a.steps, "lr": a.lr,
                  "ft_lr": a.ft_lr, "n_train": a.n_train, "n_eval": a.n_eval,
                  "pg1_intact": {k: float(pg1_scores[k]["score"]) for k in TASKS},
                  "floor": {k: float(floor[k]["score"]) for k in TASKS},
                  "ceiling": {k: float(ceiling[k]["score"]) for k in TASKS},
                  "ceiling_params": n_ceiling, "headroom": headroom, "faculty_lost": lost,
                  "cells": results, "summary": summary})
    print("G_OK " + json.dumps({"rows": info["n_rows"],
                                "core_beats_twins": {k: summary[k]["core_beats_twins"]
                                                     for k in TASKS}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
