"""ALWAYSON SPEC2 job (studies/reproductions/alwayson/SPEC2_edit.md §2-§5, §9): one load of Qwen3.5-0.8B, five weight arms that differ only in the
down_proj weights of blocks 15 and 19, MATH-500 generations under each, the loop flags of every answer.

    python -m studies.reproductions.alwayson.code.jobs.alwayson_edit --items <s3 or local items_edit.json> --edit <s3 or local edit_edit.npz> \
        --abar <s3 or local abar.npz> --out <dir>

Order (metrics.json rewritten after every step and every batch; status running -> pilot_written -> done):
  1. Inputs: the items' sha256 of edit_edit.npz and abar.npz asserted. Problems: HuggingFaceH4/MATH-500 split test streamed after
     hf_online_setup(), 500 rows asserted, alwayson_edit.draw_problems(rows, 0, 200); problems.json banks the 200 (index, row, unique_id,
     answer, row sha256) and every row's sha256. The chat template: user message = problem + the editor's suffix; apply_chat_template(...,
     add_generation_prompt=True, enable_thinking=True) (Qwen3.5's template reads `enable_thinking`; undefined means thinking off). Asserted:
     the render with enable_thinking=True ends with "<think>\n" and differs from the render with enable_thinking=False.
  2. Arms (CPU, fp32 arithmetic, bfloat16 tensors): A0 the loaded base tensors; A1 alwayson.rebuild_edited from the released npz; A2
     alwayson_edit.edit_columns on S_on at strength 6 with the bank's u; A3 S_rand and A4 S_ed at alwayson_edit.strength_matching (A2's
     ||dW||_F per block). Asserted before any forward: the items' u equals the bank's bitwise, S_on equals the top 64 of the bank's |abar|,
     u . W from the loaded tensors equals the bank's u_proj within proj_tol, the norms and strengths equal the items' expected values within
     frob_tol. Each arm records per block its columns, strength, intended ||dW||_F (float64 formula) and realized ||dW||_F (bfloat16 tensor
     minus base), and sha256.
  3. Gate known_number (written, then asserted: the job stops on a wrong hash): sha256 of the loaded base tensors equals base_sha256 and of
     the rebuilt A1 tensors equals edited_sha256; failing input the A1 tensor with its first two edited columns swapped; identity the base
     CPU copy against the loaded parameter.
  4. identity_forward: the base model's logits at every position of the first pilot prompt, read twice before any arm (the identity pair),
     once under A1 (the failing input) and once after every restore; the gate reads the largest max |diff| over the restores.
  5. An arm is applied by copying its two bfloat16 tensors into down_proj.weight of blocks 15 and 19 (the hashes read back must equal the
     arm's: asserted) and undone by copying the base tensors back; restore reads the tensors back and compares them bitwise with the base
     copy and by hash with base_sha256 (written, then asserted).
  6. Pilot: the first 8 problems, one batch per arm, A0..A4 -> pilot/generations.jsonl, samples/pilot.jsonl, the detector gate.
  7. Full: per arm A0, A1, A2, A3, A4 the 200 problems in batches of 50, appended to generations/<arm>.jsonl after every batch.
  8. completeness, positive_control and room from the records; status done; the gates and counts printed.
Decoding: model.generate, do_sample, temperature 0.6, top_p 0.95, top_k 20, max_new_tokens 4096, num_beams 1, repetition_penalty 1.0,
no_repeat_ngram_size 0, min_p None; the effective values (the call's kwargs over the model's generation_config) are recorded and every
setting that changes the sampling distribution is asserted neutral. torch.manual_seed(1000 + the batch's first problem index) before each
batch; prompts left-padded. The stop set is the generation_config's eos_token_id plus the tokenizer's eos_token_id. Per answer the ids
up to the first stop token (excluded) and their decoding (skip_special_tokens=False); a generation without a stop token has exactly
max_new_tokens ids (asserted); the flags by alwayson_edit.answer_flags.
Fail-loud: no try/except, no fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import statistics
import time

import numpy as np

from studies.reproductions.alwayson.code.pg import alwayson as A
from studies.reproductions.alwayson.code.pg import alwayson_edit as E
from infra.pg import neurons_harvest as NH

ARMS = ("A0", "A1", "A2", "A3", "A4")
SET_OF_ARM = {"A2": "S_on", "A3": "S_rand", "A4": "S_ed"}
COLUMNS = {"A0": "none", "A1": "the released edit", **SET_OF_ARM}
NEUTRAL = {"repetition_penalty": (1.0,), "encoder_repetition_penalty": (1.0,), "no_repeat_ngram_size": (0,), "encoder_no_repeat_ngram_size": (0,),
           "min_p": (), "top_h": (), "typical_p": (1.0,), "epsilon_cutoff": (0.0,), "eta_cutoff": (0.0,), "bad_words_ids": (), "sequence_bias": (),
           "suppress_tokens": (), "begin_suppress_tokens": (), "min_length": (0,), "min_new_tokens": (0,), "forced_bos_token_id": (),
           "forced_eos_token_id": (), "exponential_decay_length_penalty": (), "guidance_scale": (1.0,), "watermarking_config": (),
           "num_return_sequences": (1,), "stop_strings": (), "max_time": (), "renormalize_logits": (False,), "num_beams": (1,)}
SAMPLE_CHARS = 200


def gen_kwargs(D: dict) -> dict:
    return {"do_sample": D["do_sample"], "temperature": D["temperature"], "top_p": D["top_p"], "top_k": D["top_k"], "max_new_tokens": D["max_new_tokens"],
            "num_beams": 1, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0, "min_p": None}


def effective_generation(model_gc: dict, kw: dict) -> dict:
    """The values generate() uses (the call's kwargs over the model's generation_config); every distribution-changing one asserted neutral."""
    eff = {**{k: v for k, v in model_gc.items() if v is not None}, **kw}
    bad = {k: eff[k] for k, ok in NEUTRAL.items() if eff.get(k) is not None and eff[k] != [] and eff[k] not in ok}
    assert not bad, f"generation settings that change the sampling distribution: {bad}"
    return eff


def template(tok, problem: str, P: dict, **switch) -> str:
    msg = [{"role": P["role"], "content": problem + P["suffix"]}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=P["add_generation_prompt"], **switch)


def bf16_frobenius(a, b) -> float:
    return float((a.double() - b.double()).norm())


def build_arms(base: dict, items: dict, z_edit, z_abar) -> tuple:
    """base {block: bfloat16 CPU tensor}. Returns ({arm: {block: bfloat16 tensor}}, {arm: {block: record}}, {block: checks})."""
    import torch
    R, blocks = items["rules"], items["blocks"]
    s0, tol = R["strength"], R["frob_tol"]
    T, info, checks = {a: {} for a in ARMS}, {a: {} for a in ARMS}, {}
    for i, b in enumerate(blocks):
        k = str(b)
        W = base[b].float().numpy()
        u = np.asarray(items["u"][k], dtype=np.float32)
        S = {n: items["sets"][n][k] for n in ("S_on", "S_ed", "S_rand")}
        p = E.proj(W, u)
        on_bank = sorted(A.top_idx(np.abs(z_abar["abar"][b]).astype(np.float64), items["per_block"]).tolist())
        strength = {"A2": s0, "A3": E.strength_matching(W, S["S_rand"], S["S_on"], u, s0), "A4": E.strength_matching(W, S["S_ed"], S["S_on"], u, s0)}
        frob = {a: E.frobenius_of_edit(W, S[SET_OF_ARM[a]], u, strength[a]) for a in strength}
        ex = items["expected"][k]
        checks[k] = {"u_equal_bank_bitwise": bool(np.array_equal(u.view(np.uint32), z_abar["u"][i].view(np.uint32))),
                     "S_on_equal_bank_top": on_bank == S["S_on"],
                     "proj_max_abs_diff_vs_bank": float(np.abs(p - z_abar["u_proj"][i].astype(np.float64)).max()),
                     "frobenius_S_on_strength6": [frob["A2"], ex["frobenius_strength6"]["S_on"]],
                     "frobenius_S_ed_strength6": [E.frobenius_of_edit(W, S["S_ed"], u, s0), ex["frobenius_strength6"]["S_ed"]],
                     "strength": {a: [strength[a], ex["strength"][a]] for a in strength}}
        c = checks[k]
        c["pass"] = (c["u_equal_bank_bitwise"] and c["S_on_equal_bank_top"] and c["proj_max_abs_diff_vs_bank"] < R["proj_tol"]
                     and all(abs(x - y) < tol for x, y in [c["frobenius_S_on_strength6"], c["frobenius_S_ed_strength6"], *c["strength"].values()]))
        T["A0"][b] = base[b]
        z = items["manifest"]["blocks"][k]["npz_key"]
        T["A1"][b] = A.rebuild_edited(base[b], z_edit[z + "_idx"], z_edit[z + "_val"])
        for a in ("A2", "A3", "A4"):
            T[a][b] = torch.from_numpy(E.edit_columns(W, S[SET_OF_ARM[a]], u, strength[a])).to(torch.bfloat16)
        for a in ARMS:
            info[a][k] = {"columns": COLUMNS[a], "strength": strength.get(a),
                          "frobenius_intended": frob.get(a), "frobenius_realized_bf16": bf16_frobenius(T[a][b], base[b]),
                          "changed_columns": int((T[a][b] != base[b]).any(0).sum()), "sha256": A.sha256_tensor(T[a][b])}
        info["A1"][k]["frobenius_editor_formula_strength6"] = c["frobenius_S_ed_strength6"][0]
    return T, info, checks


def put(layers, blocks, tensors: dict) -> dict:
    import torch
    with torch.no_grad():
        for b in blocks:
            layers[b].mlp.down_proj.weight.copy_(tensors[b])
    return {str(b): A.sha256_tensor(layers[b].mlp.down_proj.weight) for b in blocks}


def generate(model, tok, texts: list, seed: int, kw: dict, stop: list, dev) -> list:
    import torch
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    assert bool(enc["attention_mask"][:, -1].all()), "the prompts are not left-padded"
    torch.manual_seed(seed)
    with torch.inference_mode():
        out = model.generate(**enc, **kw, pad_token_id=tok.pad_token_id, eos_token_id=stop)
    return out[:, enc["input_ids"].shape[1]:].cpu().tolist()


def answer(arm: str, prob: dict, seed: int, batch: int, gen: list, stop: set, cap: int, rep: dict, dec) -> dict:
    j = next((i for i, t in enumerate(gen) if t in stop), None)
    ids = gen if j is None else gen[:j]
    assert j is not None or len(ids) == cap, f"{arm} problem {prob['problem_index']}: no stop token in {len(ids)} ids, cap {cap}"
    text = dec(ids)
    return {"arm": arm, "problem_index": prob["problem_index"], "row": prob["row"], "unique_id": prob["unique_id"], "answer": prob["answer"],
            "seed": seed, "batch": batch, "eos": j is not None, **E.answer_flags(ids, text, cap, prob["answer"], rep), "text": text, "ids": ids}


def counts(recs: list) -> dict:
    n = [r["n_new"] for r in recs]
    return {"n": len(recs), **{k: sum(bool(r[k]) for r in recs) for k in ("loop", "rep", "cut", "boxed", "cap_hit", "eos", "exact", "think_closed")},
            "n_new_mean": float(np.mean(n)) if n else None, "n_new_median": float(statistics.median(n)) if n else None}


def sample_row(r: dict, prompt: str) -> dict:
    return {"arm": r["arm"], "problem_index": r["problem_index"], "unique_id": r["unique_id"], "prompt": prompt, "head": r["text"][:SAMPLE_CHARS],
            "tail": r["text"][-SAMPLE_CHARS:], "n_new": r["n_new"], "cap_hit": r["cap_hit"], "boxed": r["boxed"], "rep": r["rep"],
            "rep_ngram": r["rep_ngram"], "cut": r["cut"], "loop": r["loop"]}


def detector(pilot_a0_ids: list, rep: dict, shuffle_seed: int) -> dict:
    pl = E.planted_sequence(rep["n"], rep["times"])
    sh = E.shuffled_copy(pl, shuffle_seed)
    fires = [E.rep_flag(x, rep["n"], rep["times"], rep["window"])[0] for x in pilot_a0_ids]
    pf, sf = E.rep_flag(pl, rep["n"], rep["times"], rep["window"])[0], E.rep_flag(sh, rep["n"], rep["times"], rep["window"])[0]
    return {"value": {"pilot_A0_rep_fires": sum(fires), "planted_fires": pf, "shuffled_fires": sf}, "pass": bool(sum(fires) >= 1 and pf and not sf),
            "failing_input": {"what": "the shuffled copy in the planted sequence's place", "failed": not sf},
            "identity": {"what": "the planted sequence", "value": pf}, "planted": pl, "shuffled": sh}


def save_npz(path: pathlib.Path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run(model, tok, items: dict, items_path, problems: list, dataset_info: dict, edit_path, abar_path, out, *, meta: dict | None = None,
        t_start: float | None = None) -> dict:
    import torch
    t_start = time.time() if t_start is None else t_start
    out = pathlib.Path(out)
    for d in ("samples", "pilot", "generations"):
        (out / d).mkdir(parents=True, exist_ok=True)
        assert not any((out / d).iterdir()), f"{out / d} is not empty: a fresh output directory per run"
    shutil.copyfile(items_path, out / "items_edit.json")
    R, D, P, S, blocks = items["rules"], items["decoding"], items["prompt"], items["shape"], items["blocks"]
    cap, bs, rep = D["max_new_tokens"], D["batch"], R["rep"]
    layers = A.text_layers(model, S["n_blocks"], S["width"])
    dev = next(model.parameters()).device
    cuda = dev.type == "cuda"
    m = {"spec": items["spec"], "status": "running", "started_utc": NH.utc(), "items_sha256": A.sha256_file(items_path), "rules": R, "decoding": D,
         "prompt": P, "blocks": blocks, "dtype": str(next(model.parameters()).dtype), "device": str(dev), "model_class": type(model).__name__,
         "torch": torch.__version__, "timing_s": {}, "batches": [], "gates": {}, "counts": {}, "pilot_counts": {}, "restore": [],
         "identity_forward": {"after": []}, **(meta or {})}
    write = lambda: NH.dump(out / "metrics.json", m)
    write()

    # 1. inputs, problems, template ---------------------------------------------------------------------------------------
    for key, p in (("edit_npz", edit_path), ("abar_npz", abar_path)):
        m[f"{key}_sha256"] = A.sha256_file(p)
        assert m[f"{key}_sha256"] == items["sources"][key]["sha256"], (f"{key} is not the file the items record", m[f"{key}_sha256"])
    Dr = items["draw"]
    assert len(problems) == Dr["n_problems"] and [p["problem_index"] for p in problems] == list(range(Dr["n_problems"])), len(problems)
    NH.dump(out / "problems.json", {**dataset_info, "draw": Dr, "problems": problems})
    m["problems"] = {"n": len(problems), "unique_ids_sha256": hashlib.sha256(json.dumps([p["unique_id"] for p in problems]).encode()).hexdigest(),
                     "rows_sha256": dataset_info["rows_sha256"]}
    on, off = template(tok, problems[0]["problem"], P, **P["chat_template_kwargs"]), template(tok, problems[0]["problem"], P, enable_thinking=False)
    prompts = [template(tok, p["problem"], P, **P["chat_template_kwargs"]) for p in problems]
    m["chat_template"] = {"sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(), "switch": P["chat_template_kwargs"],
                          "tail_switch_on": on[-40:], "tail_switch_off": off[-40:], "on_differs_from_off": on != off,
                          "on_ends_with_think": on.endswith("<think>\n")}
    write()
    assert on != off and on.endswith("<think>\n"), ("the template ignores enable_thinking or does not open the thinking block", m["chat_template"])
    tok.padding_side = D["padding_side"]
    assert tok.pad_token_id is not None, "the tokenizer has no pad token"
    gc = model.generation_config
    stop = sorted({*([gc.eos_token_id] if isinstance(gc.eos_token_id, int) else list(gc.eos_token_id)), tok.eos_token_id} - {None})
    assert stop, "no stop token: neither the generation_config nor the tokenizer names an eos token"
    kw = gen_kwargs(D)
    m["generation"] = {"kwargs": kw, "model_generation_config": gc.to_dict(), "stop_token_ids": stop, "pad_token_id": tok.pad_token_id,
                       "stop_tokens": [tok.convert_ids_to_tokens(t) for t in stop]}
    m["generation"]["effective"] = effective_generation(gc.to_dict(), kw)
    dec = NH.decoder(tok)
    write()

    # 2-3. arms and the known number --------------------------------------------------------------------------------------
    t0 = time.time()
    base = {b: layers[b].mlp.down_proj.weight.detach().cpu().clone() for b in blocks}
    T, info, checks = build_arms(base, items, np.load(edit_path), np.load(abar_path))
    m["arms"], m["arm_checks"] = info, checks
    MB = items["manifest"]["blocks"]
    hb = {str(b): info["A0"][str(b)]["sha256"] for b in blocks}
    ha1 = {str(b): info["A1"][str(b)]["sha256"] for b in blocks}
    loaded = {str(b): A.sha256_tensor(layers[b].mlp.down_proj.weight) for b in blocks}
    swapped = {}
    for b in blocks:
        c0, c1 = items["sets"]["S_ed"][str(b)][:2]
        t = T["A1"][b].clone()
        t[:, [c0, c1]] = T["A1"][b][:, [c1, c0]]
        swapped[str(b)] = A.sha256_tensor(t)
    ok = {k: {"base": hb[k] == MB[k]["base_sha256"], "A1": ha1[k] == MB[k]["edited_sha256"]} for k in hb}
    m["gates"]["known_number"] = {"value": {"base": hb, "A1": ha1, "per_block": ok}, "pass": all(v["base"] and v["A1"] for v in ok.values()),
                                  "failing_input": {"what": "the rebuilt A1 tensor with its first two edited columns swapped", "value": swapped,
                                                    "failed": all(swapped[k] != MB[k]["edited_sha256"] for k in swapped)},
                                  "identity": {"what": "the base CPU copy against the loaded parameter", "value": loaded, "pass": loaded == hb},
                                  "reference": {k: {"base_sha256": MB[k]["base_sha256"], "edited_sha256": MB[k]["edited_sha256"]} for k in hb}}
    m["timing_s"]["arms"] = round(time.time() - t0, 1)
    write()
    g = m["gates"]["known_number"]
    assert g["pass"] and g["failing_input"]["failed"] and g["identity"]["pass"], ("known_number gate", g)
    assert all(c["pass"] for c in checks.values()), ("the arms disagree with the bank or the items' expected values", checks)

    # 4-5. identity forward, apply and restore ----------------------------------------------------------------------------
    first = tok(prompts[0], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)

    def logits():
        with torch.inference_mode():
            return model(input_ids=first, use_cache=False).logits[0].float()

    ref = logits()
    lastpos = {"before": ref[-1].cpu().numpy()}
    rep2 = logits()
    m["identity_forward"]["before_repeat"] = float((rep2 - ref).abs().max())
    lastpos["before_repeat"] = rep2[-1].cpu().numpy()
    del rep2
    m["identity_forward"]["prompt_tokens"] = int(first.shape[1])

    def apply(arm):
        h = put(layers, blocks, T[arm])
        assert h == {str(b): info[arm][str(b)]["sha256"] for b in blocks}, (f"{arm}: the applied tensors do not hash to the arm's", h)

    def restore(phase, arm):
        h = put(layers, blocks, base)
        bit = all(torch.equal(layers[b].mlp.down_proj.weight.detach().cpu().view(torch.int16), base[b].view(torch.int16)) for b in blocks)
        rec = {"phase": phase, "arm": arm, "readback": h, "equal_bitwise": bit, "pass": bit and all(h[k] == MB[k]["base_sha256"] for k in h)}
        m["restore"].append(rec)
        x = logits()
        m["identity_forward"]["after"].append({"phase": phase, "arm": arm, "max_abs_diff": float((x - ref).abs().max())})
        lastpos[f"after_{phase}_{arm}"] = x[-1].cpu().numpy()
        save_npz(out / "identity_logits.npz", **lastpos)
        write()
        assert rec["pass"], ("restore failed: the base tensors were not read back", rec)

    def gate_identity():
        IF = m["identity_forward"]
        v = max(a["max_abs_diff"] for a in IF["after"])
        m["gates"]["identity_forward"] = {"value": v, "pass": v <= R["identity_tol"], "n_after": len(IF["after"]),
                                          "failing_input": {"what": "A1's logits against the base's", "value": IF["A1"], "failed": IF["A1"] > R["identity_tol"]},
                                          "identity": {"what": "two base forwards before any arm", "value": IF["before_repeat"]}, "tol": R["identity_tol"]}
        r = m["restore"]
        m["gates"]["restore"] = {"value": [x["pass"] for x in r], "pass": all(x["pass"] for x in r), "n": len(r),
                                 "failing_input": {"what": "A2's tensors against the base", "value": {k: info["A2"][k]["sha256"] for k in hb},
                                                   "failed": any(info["A2"][k]["sha256"] != MB[k]["base_sha256"] for k in hb)},
                                 "identity": {"what": "the loaded parameter before any arm against base_sha256", "value": loaded == {k: MB[k]["base_sha256"] for k in hb}}}

    def run_batch(arm, phase, probs, path, recs, n_batch):
        seed = D["seed_base"] + probs[0]["problem_index"]
        tb = time.time()
        gen = generate(model, tok, [prompts[p["problem_index"]] for p in probs], seed, kw, stop, dev)
        dt = time.time() - tb
        new = [answer(arm, p, seed, n_batch, x, set(stop), cap, rep, dec) for p, x in zip(probs, gen)]
        with open(path, "a") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        recs += new
        n_tok = sum(r["n_new"] for r in new)
        m["batches"].append({"phase": phase, "arm": arm, "batch": n_batch, "n": len(new), "seed": seed, "seconds": round(dt, 2), "new_tokens": n_tok,
                             "steps": len(gen[0]), "tokens_per_second": n_tok / dt, "utc": NH.utc()})
        if cuda:
            m["memory_max_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
        m["timing_s"]["wall_so_far"] = round(time.time() - t_start, 1)
        c = counts(recs)
        print(f"COUNT {phase} {arm} batch {n_batch}: answers {c['n']}, loop {c['loop']}, rep {c['rep']}, cut {c['cut']}, boxed {c['boxed']}, "
              f"cap {c['cap_hit']}, {n_tok / dt:.0f} tok/s", flush=True)
        return c

    # 6. pilot ------------------------------------------------------------------------------------------------------------
    pilot = problems[:Dr["n_pilot"]]
    pilot_recs = {}
    for arm in ARMS:
        apply(arm)
        if arm == "A1":
            x = logits()
            m["identity_forward"]["A1"] = float((x - ref).abs().max())
            lastpos["A1"] = x[-1].cpu().numpy()
            del x
        pilot_recs[arm] = []
        m["pilot_counts"][arm] = run_batch(arm, "pilot", pilot, out / "pilot" / "generations.jsonl", pilot_recs[arm], 0)
        restore("pilot", arm)
    with open(out / "samples" / "pilot.jsonl", "w") as f:
        for arm in ARMS:
            for r in pilot_recs[arm]:
                f.write(json.dumps(sample_row(r, prompts[r["problem_index"]])) + "\n")
    m["gates"]["detector"] = detector([r["ids"] for r in pilot_recs["A0"]], rep, R["shuffle_seed"])
    gate_identity()
    m["status"] = "pilot_written"
    write()

    # 7. full -------------------------------------------------------------------------------------------------------------
    recs = {}
    for arm in ARMS:
        apply(arm)
        recs[arm] = []
        t0 = time.time()
        for i, s in enumerate(range(0, len(problems), bs)):
            m["counts"][arm] = run_batch(arm, "full", problems[s:s + bs], out / "generations" / f"{arm}.jsonl", recs[arm], i)
            write()
        m["timing_s"][f"full_{arm}"] = round(time.time() - t0, 1)
        restore("full", arm)
        gate_identity()
        write()

    # 8. gates from the records -------------------------------------------------------------------------------------------
    n = len(problems)
    comp = {a: E.completeness(recs[a], n, bs, D["seed_base"]) for a in ARMS}
    m["gates"]["completeness"] = {"value": comp, "pass": all(v["pass"] for v in comp.values()), "identity": None,
                                  "failing_input": {"what": "A0 with its last answer dropped",
                                                    "failed": not E.completeness(recs["A0"][:-1], n, bs, D["seed_base"])["pass"]}}
    L = {a: float(np.mean([r["loop"] for r in recs[a]])) for a in ARMS}
    m["gates"]["positive_control"] = {"value": L["A0"] - L["A1"], "pass": L["A0"] - L["A1"] >= R["pc_floor"], "floor": R["pc_floor"],
                                      "failing_input": {"what": "A0's flags in A1's place", "value": 0.0, "failed": 0.0 < R["pc_floor"]},
                                      "identity": {"what": "R of A0 against itself", "value": 0.0}}
    m["gates"]["room"] = {"value": L["A0"], "pass": L["A0"] >= R["room_floor"], "floor": R["room_floor"],
                          "failing_input": {"what": "A0's flags with every loop set to 0", "value": 0.0, "failed": 0.0 < R["room_floor"]}, "identity": None}
    m["loop_share"] = L
    if cuda:
        m["memory_max_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    m["timing_s"]["wall_total"] = round(time.time() - t_start, 1)
    m["status"] = "done"
    m["finished_utc"] = NH.utc()
    write()
    for k, x in m["gates"].items():
        print(f"GATE {k}: {'pass' if x['pass'] else 'FAIL'}; failing input {'failed' if x['failing_input']['failed'] else 'DID NOT FAIL'}", flush=True)
    print("COUNTS", json.dumps({a: {k: m["counts"][a][k] for k in ("n", "loop", "rep", "cut", "boxed", "cap_hit")} for a in ARMS}), flush=True)
    return m


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--edit", required=True)
    ap.add_argument("--abar", required=True)
    ap.add_argument("--out", required=True)
    return ap


TRANSFORMERS_PIN = "5.20.2"  # the dry run's version (amendment of 2026-11-03 02:55 CST); installed in-job when the image carries another


def ensure_transformers(version: str) -> bool:
    """True when transformers had to be installed. Reads the installed version from metadata, before transformers is imported."""
    import importlib
    import importlib.metadata
    import subprocess
    import sys
    assert "transformers" not in sys.modules, "transformers was imported before the version check"
    if importlib.metadata.version("transformers") == version:
        return False
    subprocess.run([sys.executable, "-m", "pip", "install", f"transformers=={version}"], check=True)
    importlib.invalidate_caches()
    assert importlib.metadata.version("transformers") == version, importlib.metadata.version("transformers")
    return True


def main():
    t_start = time.time()
    a = parser().parse_args()
    from infra.aws_pg.jobs.neurons_harvest import download, fetch
    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    os.environ["USE_HUB_KERNELS"] = "0"
    from studies.reproductions.alwayson.code.jobs.alwayson_qwen import linear_attention_path, load
    installed = ensure_transformers(TRANSFORMERS_PIN)
    import datasets
    import torch
    import transformers
    import transformers.models.qwen3_5  # noqa: F401  (asserts the module exists)
    assert torch.cuda.is_available(), "no CUDA on this instance"
    items_path = fetch(a.items, "alwayson_edit/items_edit.json")
    items = json.loads(pathlib.Path(items_path).read_text())
    edit_path = fetch(a.edit, "alwayson_edit/edit_edit.npz")
    abar_path = fetch(a.abar, "alwayson_edit/abar.npz")
    DS = items["dataset"]
    t0 = time.time()
    rows = list(datasets.load_dataset(DS["name"], split=DS["split"], streaming=True))
    assert len(rows) == DS["n_rows"] and all(all(f in r for f in DS["fields"]) for r in rows), (len(rows), sorted(rows[0]))
    hashes = [E.row_sha256(r) for r in rows]
    dataset_info = {"dataset": DS, "rows_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(), "row_sha256_all": hashes,
                    "unique_ids_all": [r["unique_id"] for r in rows], "load_s": round(time.time() - t0, 1)}
    problems = E.draw_problems(rows, items["draw"]["permutation_seed"], items["draw"]["n_problems"])
    local, sha, rec = download(items["model"]["repo"], items["model"]["revision"])
    assert sha == items["model"]["revision"], (sha, items["model"]["revision"])
    t0 = time.time()
    model, tok, info = load(local, items["shape"])
    meta = {"transformers": transformers.__version__, "transformers_install_ran": installed, "datasets": datasets.__version__,
            "linear_attention": linear_attention_path(), "model": {**items["model"], "snapshot_sha": sha, **info}, "download": rec,
            "load_s": round(time.time() - t0, 1), "device_name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "pg_git_sha": os.environ.get("PG_GIT_SHA"), "gpu_memory_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9}
    run(model, tok, items, items_path, problems, dataset_info, edit_path, abar_path, a.out, meta=meta, t_start=t_start)


if __name__ == "__main__":
    main()
