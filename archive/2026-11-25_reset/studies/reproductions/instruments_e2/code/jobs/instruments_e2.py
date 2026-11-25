"""INSTRUMENTS E2 job (studies/instruments/SPEC_instruments.md §4; amendments 10 to 14 and 30 to 32): Qwen3.5-0.8B, the loop direction u
projected out of down_proj columns of blocks 15 and 19 chosen by the editor (E) or by rankings of the base model's own looping generations.

    python -m studies.reproductions.instruments_e2.code.jobs.instruments_e2 --stage rank --items <e2_items.json> --a0 <SPEC2 A0.jsonl> --abar <abar.npz> \
        --edit <edit_edit.npz> --corpus <docs.jsonl.gz> --out <dir>
    python -m studies.reproductions.instruments_e2.code.jobs.instruments_e2 --stage collateral --items <...> --rankings-s3 <rank/rankings.npz> --out <dir>
    python -m studies.reproductions.instruments_e2.code.jobs.instruments_e2 --stage pilot --items <...> --rankings-s3 <rank/rankings.npz> --out <dir>
    python -m studies.reproductions.instruments_e2.code.jobs.instruments_e2 --stage gen --arm <arm> --items <...> --rankings-s3 <rank/rankings.npz> --out <dir>
(each input an s3:// URI or a local path; pipeline steps share /work/out/<step> on one instance)

Every stage, before its own work (metrics.json rewritten after every step and every batch; status running -> done):
  problems  MATH-500 test streamed after hf_online_setup, alwayson_edit.draw_problems(rows, 0, 300), asserted equal (row, unique_id, row
            sha256; the gold answers of the first 200) to the items, whose first 200 are SPEC2's problems.json; problems.json banked.
  template  SPEC2's: user message = problem + the editor's suffix, apply_chat_template(add_generation_prompt, enable_thinking=True), asserted
            to end with the opened thinking block and to differ from the render with thinking off.
  gates     known_weights: sha256 of the loaded bfloat16 down_proj of blocks 15 and 19 = the released manifest's base_sha256 (alwayson.known_gate;
            failing input blocks 14 and 18; asserted). known_logits: the last-position logits of the first pilot prompt (54 tokens) reproduce
            SPEC2's banked identity_logits.npz['before'] (top-20 ids equal, values within 1e-3; failing input: the same under E; written).
            penalty (instruments_e2.penalty_gate on the model's vocabulary), detector (planted fires, shuffled does not; failing input the
            shuffled copy in the planted's place), onset (planted onset 100; failing input shifted by 7); the three asserted before any work.
  restore   an arm is applied by copying its bfloat16 tensors into down_proj.weight (hash-checked against the arm's) and undone by copying
            the base tensors back (read back bitwise, hash = base_sha256, asserted); after every restore the first pilot prompt's logits are
            compared with the forward before any arm. Gate identity_restore: the largest max |diff| <= 1e-3; failing input E's logits; the
            identity value two base forwards before any arm. The setup applies E once (the failing input) and restores it.
Stages:
  rank       A0.jsonl (SPEC2's 200 base answers) re-scored: rep recomputed equal to the banked flags, count = the items' known (134); the onset
             of each; teacher-forced (prompt + generated ids) through the text tower with forward pre-hooks on the down_proj inputs of blocks 15
             and 19; generated position j is looping when j >= onset (instruments_e2.looping_labels), productive otherwise; prompt positions
             excluded; sums in float64 over all 200 and per half (problem index even, odd); position counts = the items' known. delta_a =
             mean over looping - mean over productive per block. u . W from the loaded tensors = abar.npz u_proj within 1e-5 (asserted);
             rankings on abar.npz's u_proj: D (= the items' D, asserted), A, P16, P64, P256 and the signed variants; E (= the items') and
             E_shift (E's columns + 1, the positive control's failing input) at strength 6; D, A, P* at strength 6; R_norm = the items' 64
             random per block (alwayson.c_rand seed 0) at the strength matching P64's ||dW||_F per block; R_KL = R_norm's columns at c times
             R_norm's strengths, c by instruments_e2.kl_match (c0 1, factor 2, at most 12 evaluations) so that the mean KL(base || R_KL) on the
             first 200 held-out windows is within 5 percent of KL(base || P64) on the same windows. Held-out windows: 500 of 512 tokens,
             instruments_e2.heldout_windows(seed 1, SPEC1's doc_ids excluded). E by the formula against the released edit (reported).
             Stability (amendment 10) and recovery counts (amendment 30). Bank rankings.npz: cols_<arm> [2, k], strength_<arm> [2], delta_a
             and its halves, the sums and counts, u_proj, the windows' tokens and doc ids, the KL history.
  collateral every arm of the bank and the base on the 500 windows in batches of 4: per batch one base forward, then each arm (copy in,
             forward, copy back); instruments_e2.nll_kl per window. collateral.npz: nll [9, 500], kl [9, 500] in ARMS order. Delta loss and KL
             per arm with a paired bootstrap over windows (2,000 draws, seed 0); the KL match re-read on the first 200 windows (reported).
  pilot      base, E and E_shift on the first 50 problems, one batch each. Gates room (rep_base in [0.50, 0.95], cut_base <= 0.90; failing
             input: every base rep set to 1), positive_control (R_E = rep_base - rep_E >= 0.10; failing input E_shift's R), the power rule's
             paired SD and projected half-width at n = 300 (line 0.08). samples/pilot.jsonl: per arm the first 8 problems.
  gen        one arm over the 300 problems in batches of 50, appended to generations/<arm>.jsonl after every batch; samples/full.jsonl: the
             first 8 problems. R_KL asserts the bank's KL match converged.
Decoding (pilot, gen): model.generate, do_sample, temperature 0.6, top_p 0.95, top_k 20, max_new_tokens 8192, thinking on, the editor's
suffix, torch.manual_seed(1000 + the batch's first problem index), left padding, the stop set SPEC2's, the generation config's own sampling
settings asserted neutral (alwayson_edit.effective_generation), and instruments_e2.PresencePenaltyProcessor(1.5, the padded prompt length)
as the only custom logits processor (its place before TemperatureLogitsWarper asserted and recorded). Per answer: alwayson_edit.answer's
record (ids, text, n_new, cap_hit, boxed, boxed_content, rep, rep_ngram, cut, exact, eos, seed, batch) plus onset_first, onset_second and
accuracy. Tokens per second printed per batch.
Fail-loud: no try/except, no fallback.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import shutil
import time

import numpy as np

from studies.reproductions.alwayson.code.jobs import alwayson_edit as JE
from studies.reproductions.alwayson.code.pg import alwayson as A
from studies.reproductions.alwayson.code.pg import alwayson_edit as E
from studies.reproductions.instruments_e2.code.pg import instruments_e2 as IE
from infra.pg import neurons_harvest as NH

ARMS = ("base", "E", "D", "A", "P16", "P64", "P256", "R_norm", "R_KL")
PILOT_ARMS = ("base", "E", "E_shift")
BANK_ARMS = ARMS[1:] + ("E_shift",)
STAGES = ("rank", "collateral", "pilot", "gen")
SAMPLE_CHARS = 200


# ------------------------------------------------------------------------------------------ setup shared by every stage
def check_problems(problems: list, items: dict):
    want = items["problems"]
    assert len(problems) == len(want) == items["draw"]["n_problems"], (len(problems), len(want))
    for p, w in zip(problems, want):
        assert (p["problem_index"], p["row"], p["unique_id"], p["row_sha256"]) == (w["problem_index"], w["row"], w["unique_id"], w["row_sha256"]), (p, w)
        assert "answer" not in w or p["answer"] == w["answer"], (p["problem_index"], p["answer"], w["answer"])


def arm_tensors(base: dict, blocks: list, u: dict, cols: dict, strength: dict) -> tuple:
    """base {block: bfloat16 CPU tensor}; cols, strength, u {block: ...}. ({block: bfloat16 tensor}, {block: record})."""
    import torch
    T, info = {}, {}
    for b in blocks:
        W = base[b].float().numpy()
        ub = np.asarray(u[b], dtype=np.float32)
        T[b] = torch.from_numpy(E.edit_columns(W, cols[b], ub, strength[b])).to(torch.bfloat16)
        info[str(b)] = {"n_columns": len(cols[b]), "strength": float(strength[b]), "frobenius_intended": E.frobenius_of_edit(W, cols[b], ub, strength[b]),
                        "frobenius_realized_bf16": JE.bf16_frobenius(T[b], base[b]), "changed_columns": int((T[b] != base[b]).any(0).sum()),
                        "sha256": A.sha256_tensor(T[b])}
    return T, info


class Ctx:
    """One loaded model in one stage: the metrics, the prompts, the base tensors, apply / restore with the identity forward, the gates."""

    def __init__(self, model, tok, items: dict, items_path, problems: list, dataset_info: dict, out, stage: str, meta: dict | None, t_start):
        import torch
        self.torch, self.model, self.tok, self.items, self.problems = torch, model, tok, items, problems
        self.t_start = time.time() if t_start is None else t_start
        self.out = pathlib.Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        assert not (self.out / "metrics.json").exists(), f"{self.out} holds a metrics.json: a fresh output directory per run"
        shutil.copyfile(items_path, self.out / "e2_items.json")
        S, self.blocks, self.R, self.D, self.P = items["shape"], items["blocks"], items["rules"], items["decoding"], items["prompt"]
        self.layers = A.text_layers(model, S["n_blocks"], S["width"])
        self.dev = next(model.parameters()).device
        self.m = {"spec": items["spec"], "stage": stage, "status": "running", "started_utc": NH.utc(), "items_sha256": A.sha256_file(items_path),
                  "blocks": self.blocks, "dtype": str(next(model.parameters()).dtype), "device": str(self.dev), "model_class": type(model).__name__,
                  "torch": torch.__version__, "timing_s": {}, "gates": {}, "restore": [], "identity": {"after": []}, **(meta or {})}
        self.write()
        check_problems(problems, items)
        NH.dump(self.out / "problems.json", {**dataset_info, "problems": problems})
        self.m["problems"] = {"n": len(problems), "rows_sha256": dataset_info["rows_sha256"],
                              "unique_ids_sha256": hashlib.sha256(json.dumps([p["unique_id"] for p in problems]).encode()).hexdigest()}
        assert dataset_info["rows_sha256"] == items["rows_sha256"], ("the dataset rows are not SPEC2's", dataset_info["rows_sha256"])
        on, off = JE.template(tok, problems[0]["problem"], self.P, **self.P["chat_template_kwargs"]), JE.template(tok, problems[0]["problem"], self.P, enable_thinking=False)
        self.prompts = [JE.template(tok, p["problem"], self.P, **self.P["chat_template_kwargs"]) for p in problems]
        self.m["chat_template"] = {"sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(), "tail_switch_on": on[-40:],
                                   "tail_switch_off": off[-40:], "on_differs_from_off": on != off, "on_ends_with_think": on.endswith("<think>\n")}
        self.write()
        assert on != off and on.endswith("<think>\n"), ("the template ignores enable_thinking or does not open the thinking block", self.m["chat_template"])

        # known weights (asserted), the base tensors
        MB = items["manifest"]["blocks"]
        ref = {str(b): MB[str(b)]["base_sha256"] for b in self.blocks}
        h = {str(b): A.sha256_tensor(self.layers[b].mlp.down_proj.weight) for b in self.blocks}
        hf = {str(b): A.sha256_tensor(self.layers[f].mlp.down_proj.weight) for b, f in zip(self.blocks, items["known_blocks_failing"])}
        kg, kf = A.known_gate(h, ref), A.known_gate(hf, ref)
        self.m["gates"]["known_weights"] = {"value": kg, "pass": kg["pass"], "identity": None,
                                            "failing_input": {"what": f"the blocks {items['known_blocks_failing']}", "value": kf, "failed": not kf["pass"]}}
        self.write()
        assert kg["pass"] and not kf["pass"], ("known_weights gate", self.m["gates"]["known_weights"])
        self.base = {b: self.layers[b].mlp.down_proj.weight.detach().cpu().clone() for b in self.blocks}
        self.base_dev = {b: self.base[b].to(self.dev) for b in self.blocks}
        self.T, self.info = {}, {}
        self.u = {b: items["u"][str(b)] for b in self.blocks}

        # unit gates (asserted before any work)
        rep = self.R["rep"]
        self.m["gates"]["penalty"] = IE.penalty_gate(int(model.get_output_embeddings().weight.shape[0]), self.dev)
        self.m["gates"]["detector"] = detector_gate(rep, self.R["shuffle_seed"])
        self.m["gates"]["onset"] = IE.onset_gate(rep)
        self.write()
        for g in ("penalty", "detector", "onset"):
            x = self.m["gates"][g]
            assert x["pass"] and x["failing_input"]["failed"], (g, x)

        # identity forward, known logits, E as the failing input
        self.first = tok(self.prompts[0], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.dev)
        self.ref = self.logits()
        rep2 = self.logits()
        self.m["identity"]["before_repeat"] = float((rep2 - self.ref).abs().max())
        self.m["identity"]["prompt_tokens"] = int(self.first.shape[1])
        del rep2
        E_cols = {b: items["sets"]["E"][str(b)] for b in self.blocks}
        self.add_arm("E", E_cols, {b: self.R["strength"] for b in self.blocks})
        self.put("E")
        xE = self.logits()
        self.m["identity"]["E"] = float((xE - self.ref).abs().max())
        self.m["gates"]["known_logits"] = known_logits_gate(self.ref, xE, int(self.first.shape[1]), items["known"], self.R["identity_tol"])
        del xE
        self.restore("setup", "E")
        self.write()

    def write(self):
        NH.dump(self.out / "metrics.json", self.m)

    def logits(self):
        with self.torch.inference_mode():
            return self.model(input_ids=self.first, use_cache=False).logits[0].float()

    def forward(self, x):
        with self.torch.inference_mode():
            return self.model(input_ids=x, use_cache=False).logits

    def add_arm(self, arm: str, cols: dict, strength: dict):
        self.T[arm], self.info[arm] = arm_tensors(self.base, self.blocks, self.u, cols, strength)
        self.T[arm] = {b: t.to(self.dev) for b, t in self.T[arm].items()}
        self.m.setdefault("arms", {})[arm] = self.info[arm]

    def copy_in(self, tensors: dict):
        with self.torch.no_grad():
            for b in self.blocks:
                self.layers[b].mlp.down_proj.weight.copy_(tensors[b])

    def put(self, arm: str):
        """Hash-checked apply ("base" applies the base tensors)."""
        self.copy_in(self.base_dev if arm == "base" else self.T[arm])
        h = {str(b): A.sha256_tensor(self.layers[b].mlp.down_proj.weight) for b in self.blocks}
        want = {str(b): self.items["manifest"]["blocks"][str(b)]["base_sha256"] for b in self.blocks} if arm == "base" else \
            {str(b): self.info[arm][str(b)]["sha256"] for b in self.blocks}
        assert h == want, (f"{arm}: the applied tensors do not hash to the arm's", h, want)

    def restore(self, phase: str, arm: str):
        torch = self.torch
        self.copy_in(self.base_dev)
        MB = self.items["manifest"]["blocks"]
        h = {str(b): A.sha256_tensor(self.layers[b].mlp.down_proj.weight) for b in self.blocks}
        bit = all(torch.equal(self.layers[b].mlp.down_proj.weight.detach().cpu().view(torch.int16), self.base[b].view(torch.int16)) for b in self.blocks)
        rec = {"phase": phase, "arm": arm, "readback": h, "equal_bitwise": bit, "pass": bit and all(h[k] == MB[k]["base_sha256"] for k in h)}
        self.m["restore"].append(rec)
        x = self.logits()
        self.m["identity"]["after"].append({"phase": phase, "arm": arm, "max_abs_diff": float((x - self.ref).abs().max())})
        del x
        self.gate_identity()
        self.write()
        assert rec["pass"], ("restore failed: the base tensors were not read back", rec)

    def gate_identity(self):
        I, tol = self.m["identity"], self.R["identity_tol"]
        v = max(a["max_abs_diff"] for a in I["after"])
        self.m["gates"]["identity_restore"] = {"value": v, "pass": v <= tol and all(r["pass"] for r in self.m["restore"]), "n_after": len(I["after"]), "tol": tol,
                                               "failing_input": {"what": "E's logits against the base's", "value": I["E"], "failed": I["E"] > tol},
                                               "identity": {"what": "two base forwards before any arm", "value": I["before_repeat"]}}

    def finish(self):
        if self.dev.type == "cuda":
            self.m["memory_max_allocated_gb"] = self.torch.cuda.max_memory_allocated() / 1e9
        self.m["timing_s"]["wall_total"] = round(time.time() - self.t_start, 1)
        self.m["status"] = "done"
        self.m["finished_utc"] = NH.utc()
        self.write()
        for k, x in self.m["gates"].items():
            fi = x.get("failing_input")
            fs = "none" if fi is None else ("failed" if fi["failed"] else "DID NOT FAIL")
            print(f"GATE {k}: {'pass' if x['pass'] else 'FAIL'}; failing input {fs}", flush=True)


def detector_gate(rep: dict, seed: int) -> dict:
    pl = E.planted_sequence(rep["n"], rep["times"])
    sh = E.shuffled_copy(pl, seed)
    pf, sf = E.rep_flag(pl, rep["n"], rep["times"], rep["window"])[0], E.rep_flag(sh, rep["n"], rep["times"], rep["window"])[0]
    return {"value": {"planted_fires": pf, "shuffled_fires": sf}, "pass": bool(pf and not sf), "identity": None,
            "failing_input": {"what": "the shuffled copy in the planted sequence's place", "value": sf, "failed": not sf}}


def known_logits_gate(ref, under_e, n_tokens: int, known: dict, tol: float) -> dict:
    """The last-position logits of the first pilot prompt against SPEC2's banked vector (its top k ids and values)."""
    ids, vals = known["logits_top_ids"], known["logits_top_vals"]

    def read(x):
        last = x[-1].cpu().numpy().astype(np.float64)
        top = np.argsort(-last, kind="stable")[:len(ids)].tolist()
        d = float(np.abs(last[ids] - np.asarray(vals, np.float64)).max())
        return {"top_ids": top, "ids_equal": top == ids, "max_abs_diff_at_known_ids": d, "pass": bool(top == ids and d <= tol and n_tokens == known["first_prompt_tokens"])}
    v, f = read(ref), read(under_e)
    return {"value": {**v, "prompt_tokens": n_tokens, "expected_prompt_tokens": known["first_prompt_tokens"]}, "pass": v["pass"], "identity": None, "tol": tol,
            "failing_input": {"what": "the same logits under E", "value": f, "failed": not f["pass"]}}


# ------------------------------------------------------------------------------------------ generation
def gen_batch(model, tok, texts: list, seed: int, kw: dict, stop: list, dev, penalty: float) -> list:
    import torch
    from transformers import LogitsProcessorList
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    assert bool(enc["attention_mask"][:, -1].all()), "the prompts are not left-padded"
    P = enc["input_ids"].shape[1]
    torch.manual_seed(seed)
    with torch.inference_mode():
        out = model.generate(**enc, **kw, logits_processor=LogitsProcessorList([IE.PresencePenaltyProcessor(penalty, P)]), pad_token_id=tok.pad_token_id,
                             eos_token_id=stop)
    return out[:, P:].cpu().tolist()


def generation_setup(c: Ctx) -> dict:
    """The decoding record: the stop set, the kwargs, the effective settings asserted neutral, the processor order asserted."""
    from transformers import LogitsProcessorList
    tok, model, D = c.tok, c.model, c.D
    tok.padding_side = D["padding_side"]
    assert tok.pad_token_id is not None, "the tokenizer has no pad token"
    gc = model.generation_config
    stop = sorted({*([gc.eos_token_id] if isinstance(gc.eos_token_id, int) else list(gc.eos_token_id)), tok.eos_token_id} - {None})
    assert stop, "no stop token"
    kw = JE.gen_kwargs(D)
    eff = JE.effective_generation(gc.to_dict(), kw)
    gc_eff = copy.deepcopy(gc)
    gc_eff.update(**kw)
    procs = model._get_logits_processor(generation_config=gc_eff, input_ids_seq_length=8,
                                        logits_processor=LogitsProcessorList([IE.PresencePenaltyProcessor(D["presence_penalty"], 8)]), device=c.dev)
    order = [type(p).__name__ for p in procs]
    c.m["generation"] = {"kwargs": kw, "presence_penalty": D["presence_penalty"], "model_generation_config": gc.to_dict(), "effective": eff,
                         "stop_token_ids": stop, "pad_token_id": tok.pad_token_id, "stop_tokens": [tok.convert_ids_to_tokens(t) for t in stop],
                         "processor_order": order}
    c.write()
    assert order.index("PresencePenaltyProcessor") < order.index("TemperatureLogitsWarper"), ("the penalty does not act before temperature", order)
    return {"kw": kw, "stop": stop, "dec": NH.decoder(tok), "penalty": D["presence_penalty"]}


def record(arm: str, prob: dict, seed: int, batch: int, gen: list, stop: list, cap: int, rep: dict, dec) -> dict:
    r = JE.answer(arm, prob, seed, batch, gen, set(stop), cap, rep, dec)
    o1, o2 = IE.onset(r["ids"], rep)
    return {**{k: v for k, v in r.items() if k not in ("text", "ids")}, "onset_first": o1, "onset_second": o2,
            "accuracy": IE.accuracy(r["text"], r["answer"]), "text": r["text"], "ids": r["ids"]}


def counts(recs: list) -> dict:
    n = [r["n_new"] for r in recs]
    return {"n": len(recs), **{k: sum(bool(r[k]) for r in recs) for k in ("rep", "cut", "boxed", "cap_hit", "eos", "accuracy", "think_closed")},
            "n_new_mean": float(np.mean(n)) if n else None, "n_new_median": float(np.median(n)) if n else None}


def sample_row(r: dict, prompt: str) -> dict:
    return {"arm": r["arm"], "problem_index": r["problem_index"], "unique_id": r["unique_id"], "prompt": prompt, "head": r["text"][:SAMPLE_CHARS],
            "tail": r["text"][-SAMPLE_CHARS:], "n_new": r["n_new"], "cap_hit": r["cap_hit"], "boxed_content": r["boxed_content"], "gold": r["answer"],
            "accuracy": r["accuracy"], "rep": r["rep"], "rep_ngram": r["rep_ngram"], "onset_first": r["onset_first"], "onset_second": r["onset_second"]}


def run_arm(c: Ctx, g: dict, arm: str, probs: list, path: pathlib.Path, phase: str) -> list:
    D, cap, bs, rep = c.D, c.D["max_new_tokens"], c.D["batch"], c.R["rep"]
    recs = []
    c.m.setdefault("batches", [])
    for i, s in enumerate(range(0, len(probs), bs)):
        batch = probs[s:s + bs]
        seed = D["seed_base"] + batch[0]["problem_index"]
        tb = time.time()
        gen = gen_batch(c.model, c.tok, [c.prompts[p["problem_index"]] for p in batch], seed, g["kw"], g["stop"], c.dev, g["penalty"])
        dt = time.time() - tb
        new = [record(arm, p, seed, i, x, g["stop"], cap, rep, g["dec"]) for p, x in zip(batch, gen)]
        with open(path, "a") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        recs += new
        n_tok = sum(r["n_new"] for r in new)
        c.m["batches"].append({"phase": phase, "arm": arm, "batch": i, "n": len(new), "seed": seed, "seconds": round(dt, 2), "new_tokens": n_tok,
                               "steps": len(gen[0]), "tokens_per_second": n_tok / dt, "utc": NH.utc()})
        c.m.setdefault("counts", {})[arm] = k = counts(recs)
        if c.dev.type == "cuda":
            c.m["memory_max_allocated_gb"] = c.torch.cuda.max_memory_allocated() / 1e9
        c.m["timing_s"]["wall_so_far"] = round(time.time() - c.t_start, 1)
        c.write()
        print(f"COUNT {phase} {arm} batch {i}: answers {k['n']}, rep {k['rep']}, cut {k['cut']}, boxed {k['boxed']}, accurate {k['accuracy']}, "
              f"cap {k['cap_hit']}, {n_tok / dt:.0f} tok/s", flush=True)
    return recs


def write_samples(c: Ctx, recs: list, path: pathlib.Path):
    with open(path, "a") as f:
        for r in recs[:c.R["samples_per_arm"]]:
            f.write(json.dumps(sample_row(r, c.prompts[r["problem_index"]])) + "\n")


# ------------------------------------------------------------------------------------------ the bank
def save_bank(path: pathlib.Path, sets: dict, strengths: dict, blocks: list, **arrays):
    out = {}
    for arm, cols in sets.items():
        out[f"cols_{arm}"] = np.array([cols[b] for b in blocks], dtype=np.int64)
        out[f"strength_{arm}"] = np.array([strengths[arm][b] for b in blocks], dtype=np.float64)
    JE.save_npz(path, arms=np.array(list(sets)), **out, **arrays)


def read_bank(path, items: dict) -> dict:
    z = np.load(path)
    blocks = items["blocks"]
    arms = [str(a) for a in z["arms"]]
    assert set(arms) == set(BANK_ARMS), (arms, BANK_ARMS)
    sets = {a: {b: z[f"cols_{a}"][i].tolist() for i, b in enumerate(blocks)} for a in arms}
    st = {a: {b: float(z[f"strength_{a}"][i]) for i, b in enumerate(blocks)} for a in arms}
    for a, key in (("E", "E"), ("E_shift", "E_shift"), ("D", "D"), ("R_norm", "R")):
        assert all(sets[a][b] == items["sets"][key][str(b)] for b in blocks), f"the bank's {a} differs from the items' {key}"
    assert all(sets["R_KL"][b] == sets["R_norm"][b] for b in blocks), "R_KL's columns are not R_norm's"
    assert all(len(sets[a][b]) == (items["ks"][a] if a in items["ks"] else items["per_block"]) for a in arms for b in blocks)
    return {"sets": sets, "strengths": st, "kl_converged": bool(z["kl_converged"]), "z": z}


# ------------------------------------------------------------------------------------------ stages
def stage_rank(c: Ctx, a0_path, abar_path, edit_path, docs_path) -> dict:
    torch, m, items, R, blocks = c.torch, c.m, c.items, c.R, c.blocks
    src = items["sources"]
    for key, p in (("a0_jsonl", a0_path), ("abar_npz", abar_path), ("edit_npz", edit_path), ("corpus", docs_path)):
        m.setdefault("inputs_sha256", {})[key] = A.sha256_file(p)
        assert m["inputs_sha256"][key] == src[key]["sha256"], (f"{key} is not the file the items record", m["inputs_sha256"][key])
    c.write()
    K = items["known"]
    rep = R["rep"]

    # 1. the A0 contexts
    a0 = [json.loads(x) for x in pathlib.Path(a0_path).read_text().splitlines()]
    assert len(a0) == K["a0_n"] and [r["problem_index"] for r in a0] == list(range(K["a0_n"])), len(a0)
    assert all(r["unique_id"] == c.problems[r["problem_index"]]["unique_id"] for r in a0), "A0's problems are not the drawn ones"
    on = [IE.onset(r["ids"], rep) for r in a0]
    re_rep = [o[0] is not None for o in on]
    assert re_rep == [bool(r["rep"]) for r in a0], "the recomputed rep flags differ from SPEC2's banked flags"
    m["a0"] = {"n": len(a0), "rep": int(sum(re_rep)), "rep_known": K["a0_rep"], "pass": int(sum(re_rep)) == K["a0_rep"],
               "onset_first_median_fired": float(np.median([o[0] for o in on if o[0] is not None]))}
    c.write()
    assert m["a0"]["pass"], ("the A0 rep count is not the known number", m["a0"])

    # 2. teacher forcing with hooks on the down_proj inputs
    t0 = time.time()
    W = items["shape"]["width"]
    tower = A.text_tower(c.model)
    s_loop, s_prod = np.zeros((2, len(blocks), W)), np.zeros((2, len(blocks), W))
    n_loop, n_prod = np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)
    cur = {}

    def hook(i):
        return c.layers[blocks[i]].mlp.down_proj.register_forward_pre_hook(lambda mod, args: cur.__setitem__(i, args[0][0, cur["P"]:].float()))

    handles = [hook(i) for i in range(len(blocks))]
    for r, (first, _) in zip(a0, on):
        pids = c.tok(c.prompts[r["problem_index"]], add_special_tokens=False)["input_ids"]
        n = len(r["ids"])
        cur["P"] = len(pids)
        with torch.inference_mode():
            tower(input_ids=torch.tensor([pids + r["ids"]], dtype=torch.long, device=c.dev), use_cache=False)
        lab = torch.as_tensor(IE.looping_labels(n, first), device=c.dev)
        h = r["problem_index"] % 2
        for i in range(len(blocks)):
            x = cur[i]
            assert x.shape == (n, W), (x.shape, n, W)
            s_loop[h, i] += x[lab].sum(0).double().cpu().numpy()
            s_prod[h, i] += x[~lab].sum(0).double().cpu().numpy()
        n_loop[h] += int(lab.sum())
        n_prod[h] += int(n - lab.sum())
    for hd in handles:
        hd.remove()
    m["timing_s"]["teacher_forcing"] = round(time.time() - t0, 1)
    assert (n_loop > 0).all() and (n_prod > 0).all(), (n_loop, n_prod)
    da = s_loop.sum(0) / n_loop.sum() - s_prod.sum(0) / n_prod.sum()
    da_half = s_loop / n_loop[:, None, None] - s_prod / n_prod[:, None, None]
    m["contexts"] = {"looping_positions": int(n_loop.sum()), "productive_positions": int(n_prod.sum()), "looping_by_half_even_odd": n_loop.tolist(),
                     "productive_by_half_even_odd": n_prod.tolist(), "known": K["positions"],
                     "pass": [int(n_loop.sum()), int(n_prod.sum())] == [K["positions"]["looping"], K["positions"]["productive"]]}
    c.write()
    assert m["contexts"]["pass"], ("the looping/productive position counts are not the known numbers", m["contexts"])

    # 3. rankings, sets, strengths
    z = np.load(abar_path)
    up = z["u_proj"].astype(np.float64)
    Wb = {b: c.base[b].float().numpy() for b in blocks}
    pd = [float(np.abs(E.proj(Wb[b], np.asarray(c.u[b], np.float32)) - up[i]).max()) for i, b in enumerate(blocks)]
    m["u_proj_max_abs_diff_vs_bank"] = pd
    c.write()
    assert max(pd) < R["proj_tol"], ("u . W from the loaded tensors differs from the bank's u_proj", pd)
    rk = IE.rankings(da, up, items["ks"], items["per_block"])
    sets = {"E": {b: items["sets"]["E"][str(b)] for b in blocks}, "E_shift": {b: items["sets"]["E_shift"][str(b)] for b in blocks},
            **{a: dict(zip(blocks, rk[a])) for a in ("D", "A", *items["ks"])}, "R_norm": {b: items["sets"]["R"][str(b)] for b in blocks}}
    assert all(sets["D"][b] == items["sets"]["D"][str(b)] for b in blocks), "D differs from the items' D (computed offline from the same u_proj)"
    s6 = R["strength"]
    st = {a: {b: s6 for b in blocks} for a in ("E", "E_shift", "D", "A", *items["ks"])}
    st["R_norm"] = {b: E.strength_matching(Wb[b], sets["R_norm"][b], sets["P64"][b], np.asarray(c.u[b], np.float32), s6) for b in blocks}
    as_list = lambda s: [s[b] for b in blocks]
    m["sets"] = {a: as_list(s) for a, s in sets.items()}
    m["signed"] = {k: rk[k] for k in ("P64_signed_pos", "P64_signed_neg", "A_signed")}
    E_l = as_list(sets["E"])
    m["recovery"] = {**{f"{a}_and_E": IE.overlap(as_list(sets[a]), E_l) for a in ("D", "A", *items["ks"])},
                     **{f"{k}_and_E": IE.overlap(rk[k], E_l) for k in ("P64_signed_pos", "P64_signed_neg", "A_signed")},
                     "null_index_matched_spec1": K["recovery_null"], "of": len(blocks) * items["per_block"]}
    m["stability"] = {**IE.stability(da_half[0], da_half[1], up, items["per_block"]), "halves": "problem index even (0) and odd (1)",
                      "prediction_top_overlap": [80, 60, 110]}
    c.write()

    # 4. E by the formula against the released edit (reported)
    zed = np.load(edit_path)
    c.add_arm("E_check", sets["E"], st["E"])
    rel = {}
    for b in blocks:
        rb = A.rebuild_edited(c.base[b], zed[items["manifest"]["blocks"][str(b)]["npz_key"] + "_idx"], zed[items["manifest"]["blocks"][str(b)]["npz_key"] + "_val"])
        e = c.T["E_check"][b].cpu()
        d = (e.double() - rb.double())
        rel[str(b)] = {"released_sha256_ok": A.sha256_tensor(rb) == items["manifest"]["blocks"][str(b)]["edited_sha256"], "bitwise_equal": bool(torch.equal(e, rb)),
                       "entries_differing": int((e != rb).sum()), "max_abs_diff": float(d.abs().max()),
                       "frobenius_diff_over_released_change": float(d.norm() / (rb.double() - c.base[b].double()).norm())}
    m["E_formula_vs_released"] = rel
    del c.T["E_check"], m["arms"]["E_check"]
    c.write()

    # 5. held-out windows
    t0 = time.time()
    win = IE.heldout_windows(docs_path, c.tok, R["windows"]["n"], R["windows"]["length"], R["windows"]["seed"], z["doc_ids"].tolist())
    m["windows"] = {k: win[k] for k in ("sha256", "n_docs", "n_long_enough", "n_excluded_long_enough", "n_eligible", "n", "length", "seed", "rule")}
    m["timing_s"]["windows"] = round(time.time() - t0, 1)
    c.write()

    # 6. arms and the KL match
    for a in ("D", "A", *items["ks"], "E_shift", "R_norm"):
        c.add_arm(a, sets[a], st[a])
    kw_ = R["kl"]
    tok_kl = win["tokens"][:kw_["n_windows"]]
    t0 = time.time()
    p64 = kl_eval(c, c.T["P64"], tok_kl, R["windows"]["batch"])
    target = float(p64["kl"].mean())
    evals = {}

    def kl_at(cc):
        T, _ = arm_tensors(c.base, blocks, c.u, sets["R_norm"], {b: cc * st["R_norm"][b] for b in blocks})
        r = kl_eval(c, {b: t.to(c.dev) for b, t in T.items()}, tok_kl, R["windows"]["batch"])
        evals[cc] = r
        return float(r["kl"].mean())

    km = IE.kl_match(kl_at, target, kw_["c0"], kw_["max_steps"], kw_["tol"], kw_["factor"])
    st["R_KL"] = {b: km["c"] * st["R_norm"][b] for b in blocks}
    sets["R_KL"] = dict(sets["R_norm"])
    c.add_arm("R_KL", sets["R_KL"], st["R_KL"])
    m["timing_s"]["kl_match"] = round(time.time() - t0, 1)
    fail_target = kw_["failing_target_factor"] * target
    m["kl_match"] = {**km, "kl_P64": target, "kl_R_norm": evals[kw_["c0"]]["kl"].mean().item(), "n_windows": int(len(tok_kl))}
    m["gates"]["kl_match"] = {"value": {"kl_R_KL": km["kl"], "kl_P64": target, "rel_err": km["rel_err"], "steps": km["steps"]}, "pass": bool(km["converged"]),
                              "tol": kw_["tol"], "identity": None,
                              "failing_input": {"what": f"KL_R_KL against {kw_['failing_target_factor']} x KL_P64", "value": abs(km["kl"] / fail_target - 1),
                                                "failed": abs(km["kl"] / fail_target - 1) > kw_["tol"]}}
    m["sets"]["R_KL"] = as_list(sets["R_KL"])
    m["strengths"] = {a: as_list(s) for a, s in st.items()}
    c.write()
    for a in ("P64", "R_norm", "R_KL"):
        c.put(a)
        c.restore("rank", a)

    # 7. bank
    bank = {a: sets[a] for a in BANK_ARMS}
    save_bank(c.out / "rankings.npz", bank, st, blocks, delta_a=da, delta_a_half=da_half, sum_loop=s_loop, sum_prod=s_prod, n_loop=n_loop, n_prod=n_prod,
              u_proj=up, windows_tokens=win["tokens"], windows_doc_ids=np.array(win["doc_ids"], dtype=np.int64),
              kl_history=np.array(km["history"], dtype=np.float64), kl_target=np.float64(target), kl_converged=np.bool_(km["converged"]),
              kl_window_P64=p64["kl"], kl_window_R_KL=evals[km["c"]]["kl"])
    m["bank"] = {"path": "rankings.npz", "sha256": A.sha256_file(c.out / "rankings.npz"), "arms": list(bank)}
    c.finish()
    print("RANK", json.dumps({"recovery_P64_and_E": m["recovery"]["P64_and_E"], "stability": m["stability"]["top_overlap"],
                              "kl": {k: m["kl_match"][k] for k in ("kl_P64", "kl_R_norm", "kl", "c", "steps", "converged")}}), flush=True)
    return m


def kl_eval(c: Ctx, tensors: dict, tokens: np.ndarray, wb: int) -> dict:
    """Mean NLL and KL(base || arm) per window: per batch a base forward, then the arm's (copied in and back)."""
    torch = c.torch
    out = {k: [] for k in ("nll_ref", "nll", "kl")}
    for s in range(0, len(tokens), wb):
        x = torch.as_tensor(tokens[s:s + wb], dtype=torch.long, device=c.dev)
        lr = c.forward(x)
        c.copy_in(tensors)
        la = c.forward(x)
        c.copy_in(c.base_dev)
        r = IE.nll_kl(lr, la, x)
        for k in out:
            out[k].append(r[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def stage_collateral(c: Ctx, bank_path) -> dict:
    torch, m, items, R, blocks = c.torch, c.m, c.items, c.R, c.blocks
    bk = read_bank(bank_path, items)
    m["rankings_sha256"] = A.sha256_file(bank_path)
    arms = ARMS[1:]
    for a in arms:
        if a != "E":
            c.add_arm(a, bk["sets"][a], bk["strengths"][a])
    assert all(c.info["E"][str(b)]["strength"] == bk["strengths"]["E"][b] for b in blocks)
    tokens = bk["z"]["windows_tokens"]
    n, wb = len(tokens), R["windows"]["batch"]
    nll, kl = np.zeros((len(ARMS), n)), np.zeros((len(ARMS), n))
    t0 = time.time()
    for s in range(0, n, wb):
        x = torch.as_tensor(tokens[s:s + wb], dtype=torch.long, device=c.dev)
        lr = c.forward(x)
        for i, a in enumerate(arms, start=1):
            c.copy_in(c.T[a])
            la = c.forward(x)
            c.copy_in(c.base_dev)
            r = IE.nll_kl(lr, la, x)
            nll[0, s:s + len(x)], nll[i, s:s + len(x)], kl[i, s:s + len(x)] = r["nll_ref"], r["nll"], r["kl"]
        if (s // wb) % 25 == 0:
            m["timing_s"]["collateral_so_far"] = round(time.time() - t0, 1)
            m["windows_done"] = s + len(x)
            c.write()
    m["timing_s"]["collateral"] = round(time.time() - t0, 1)
    for a in arms:
        c.put(a)
        c.restore("collateral", a)
    JE.save_npz(c.out / "collateral.npz", arms=np.array(ARMS), nll=nll, kl=kl)
    M = E.draw_matrix(n, R["n_boot"], R["boot_seed"])
    q = tuple(R["interval"])
    nk = R["kl"]["n_windows"]
    summ = {"base": {"nll": float(nll[0].mean()), "nll_interval": E.interval(nll[0][M].mean(1), q)}}
    for i, a in enumerate(arms, start=1):
        dl = nll[i] - nll[0]
        summ[a] = {"nll": float(nll[i].mean()), "delta_loss": float(dl.mean()), "delta_loss_interval": E.interval(dl[M].mean(1), q),
                   "kl": float(kl[i].mean()), "kl_interval": E.interval(kl[i][M].mean(1), q), "kl_first_matching_windows": float(kl[i][:nk].mean())}
    m["collateral"] = summ
    rk = summ["R_KL"]["kl_first_matching_windows"] / summ["P64"]["kl_first_matching_windows"]
    m["kl_match_reread"] = {"ratio_R_KL_over_P64_first_windows": rk, "within_tol": abs(rk - 1) <= R["kl"]["tol"],
                            "rank_stage_kl_P64": float(bk["z"]["kl_target"]), "this_stage_kl_P64": summ["P64"]["kl_first_matching_windows"]}
    m["bank"] = {"path": "collateral.npz", "sha256": A.sha256_file(c.out / "collateral.npz")}
    c.finish()
    print("COLLATERAL", json.dumps({a: [round(summ[a]["delta_loss"], 5), round(summ[a]["kl"], 5)] for a in arms}), flush=True)
    return m


def stage_pilot(c: Ctx, bank_path) -> dict:
    m, items, R, blocks = c.m, c.items, c.R, c.blocks
    bk = read_bank(bank_path, items)
    m["rankings_sha256"] = A.sha256_file(bank_path)
    c.add_arm("E_shift", bk["sets"]["E_shift"], bk["strengths"]["E_shift"])
    g = generation_setup(c)
    probs = c.problems[:items["draw"]["n_pilot"]]
    assert len(probs) == c.D["batch"], ("the pilot is one batch per arm", len(probs), c.D["batch"])
    (c.out / "generations").mkdir()
    (c.out / "samples").mkdir()
    recs = {}
    for a in PILOT_ARMS:
        c.put(a)
        recs[a] = run_arm(c, g, a, probs, c.out / "generations" / f"{a}.jsonl", "pilot")
        c.restore("pilot", a)
        write_samples(c, recs[a], c.out / "samples" / "pilot.jsonl")
    rep = {a: np.array([r["rep"] for r in recs[a]], dtype=np.float64) for a in PILOT_ARMS}
    cut0 = float(np.mean([r["cut"] for r in recs["base"]]))
    ro = R["room"]
    r0 = float(rep["base"].mean())
    m["gates"]["room"] = {"value": {"rep_base": r0, "cut_base": cut0}, "pass": ro["rep_lo"] <= r0 <= ro["rep_hi"] and cut0 <= ro["cut_max"], "rule": ro, "identity": None,
                          "failing_input": {"what": "every base rep flag set to 1 (rep_base 1.0)", "value": 1.0, "failed": not (ro["rep_lo"] <= 1.0 <= ro["rep_hi"])}}
    RE, RS = r0 - float(rep["E"].mean()), r0 - float(rep["E_shift"].mean())
    m["gates"]["positive_control"] = {"value": RE, "pass": RE >= R["pc_pilot"], "line": R["pc_pilot"], "identity": {"what": "R of base against itself", "value": 0.0},
                                      "failing_input": {"what": "E's columns shifted by one index (E_shift)", "value": RS, "failed": RS < R["pc_pilot"]}}
    pw = IE.power_halfwidth(rep["base"] - rep["E"], R["power"]["n_target"], R["power"]["z"])
    m["power"] = {**pw, "line": R["power"]["line"], "above_line": pw["halfwidth"] > R["power"]["line"],
                  "rule": "if above the line, the full run takes all 500 problems (a dated amendment before the full run)"}
    m["rep_share"] = {a: float(v.mean()) for a, v in rep.items()}
    c.finish()
    print("PILOT", json.dumps({"rep": m["rep_share"], "cut_base": cut0, "R_E": RE, "R_E_shift": RS, "power_halfwidth": pw["halfwidth"]}), flush=True)
    return m


def stage_gen(c: Ctx, bank_path, arm: str) -> dict:
    m, items = c.m, c.items
    assert arm in ARMS, arm
    bk = read_bank(bank_path, items)
    m["rankings_sha256"] = A.sha256_file(bank_path)
    m["arm"] = arm
    if arm == "R_KL":
        assert bk["kl_converged"], "the bank's KL match did not converge: R_KL has no matched strength"
    if arm not in ("base", "E"):
        c.add_arm(arm, bk["sets"][arm], bk["strengths"][arm])
    if arm == "E":
        assert all(c.info["E"][str(b)]["strength"] == bk["strengths"]["E"][b] for b in c.blocks)
    g = generation_setup(c)
    (c.out / "generations").mkdir()
    (c.out / "samples").mkdir()
    c.put(arm)
    t0 = time.time()
    recs = run_arm(c, g, arm, c.problems, c.out / "generations" / f"{arm}.jsonl", "full")
    m["timing_s"][f"full_{arm}"] = round(time.time() - t0, 1)
    c.restore("full", arm)
    write_samples(c, recs, c.out / "samples" / "full.jsonl")
    m["completeness"] = E.completeness(recs, len(c.problems), c.D["batch"], c.D["seed_base"])
    c.finish()
    print("GEN", arm, json.dumps(m["counts"][arm]), flush=True)
    return m


# ------------------------------------------------------------------------------------------ entry
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=ARMS, default=None, help="gen: the arm")
    ap.add_argument("--rankings-s3", default=None, help="collateral, pilot, gen: rank/rankings.npz (s3:// or local)")
    ap.add_argument("--a0", default=None, help="rank: SPEC2's generations/A0.jsonl")
    ap.add_argument("--abar", default=None, help="rank: SPEC1's abar.npz")
    ap.add_argument("--edit", default=None, help="rank: the released edit_edit.npz")
    ap.add_argument("--corpus", default=None, help="rank: the W1 docs.jsonl.gz")
    return ap


def check_args(a):
    rank_only = (a.a0, a.abar, a.edit, a.corpus)
    if a.stage == "rank":
        assert all(x is not None for x in rank_only) and a.rankings_s3 is None and a.arm is None, "rank takes --a0 --abar --edit --corpus only"
    else:
        assert a.rankings_s3 is not None and all(x is None for x in rank_only), f"{a.stage} takes --rankings-s3 and none of rank's inputs"
        assert (a.arm is not None) == (a.stage == "gen"), "--arm is gen's, and only gen's"


def main():
    t_start = time.time()
    a = parser().parse_args()
    check_args(a)
    from infra.aws_pg.jobs.neurons_harvest import download, fetch
    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    os.environ["USE_HUB_KERNELS"] = "0"
    from studies.reproductions.alwayson.code.jobs.alwayson_qwen import linear_attention_path, load
    installed = JE.ensure_transformers(JE.TRANSFORMERS_PIN)
    import datasets
    import torch
    import transformers
    import transformers.models.qwen3_5  # noqa: F401  (asserts the module exists)
    assert torch.cuda.is_available(), "no CUDA on this instance"
    items_path = fetch(a.items, "instruments_e2/e2_items.json")
    items = json.loads(pathlib.Path(items_path).read_text())
    DS = items["dataset"]
    t0 = time.time()
    rows = list(datasets.load_dataset(DS["name"], split=DS["split"], streaming=True))
    assert len(rows) == DS["n_rows"] and all(all(f in r for f in DS["fields"]) for r in rows), (len(rows), sorted(rows[0]))
    hashes = [E.row_sha256(r) for r in rows]
    dataset_info = {"dataset": DS, "rows_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(), "load_s": round(time.time() - t0, 1)}
    problems = E.draw_problems(rows, items["draw"]["permutation_seed"], items["draw"]["n_problems"])
    local, sha, rec = download(items["model"]["repo"], items["model"]["revision"])
    assert sha == items["model"]["revision"], (sha, items["model"]["revision"])
    t0 = time.time()
    model, tok, info = load(local, items["shape"])
    meta = {"transformers": transformers.__version__, "transformers_install_ran": installed, "datasets": datasets.__version__,
            "linear_attention": linear_attention_path(), "model": {**items["model"], "snapshot_sha": sha, **info}, "download": rec,
            "load_s": round(time.time() - t0, 1), "device_name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "pg_git_sha": os.environ.get("PG_GIT_SHA"), "gpu_memory_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9, "args": vars(a)}
    c = Ctx(model, tok, items, items_path, problems, dataset_info, a.out, a.stage, meta, t_start)
    if a.stage == "rank":
        stage_rank(c, fetch(a.a0, "instruments_e2/A0.jsonl"), fetch(a.abar, "instruments_e2/abar.npz"), fetch(a.edit, "instruments_e2/edit_edit.npz"),
                   fetch(a.corpus, "instruments_e2/docs.jsonl.gz"))
    else:
        bank = fetch(a.rankings_s3, "instruments_e2/rankings.npz")
        {"collateral": lambda: stage_collateral(c, bank), "pilot": lambda: stage_pilot(c, bank), "gen": lambda: stage_gen(c, bank, a.arm)}[a.stage]()
    print(f"INSTRUMENTS_E2_{a.stage.upper()}_OK", flush=True)


if __name__ == "__main__":
    main()
