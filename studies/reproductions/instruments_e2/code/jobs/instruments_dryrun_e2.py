"""Weight-free dry run of INSTRUMENTS E2 (studies/instruments/SPEC_instruments.md §4, §10, §12 item 8). CPU only; nothing is downloaded.

    python -m studies.reproductions.instruments_e2.code.jobs.instruments_dryrun_e2 --out <dir>

1. instruments_e2.selfcheck(); the unit gates printed with their failing inputs (penalty, onset, detector); accuracy on three fabricated
   answers (right, wrong, no box); the rankings on fabricated activations planted so that P's top k is known and differs from D's.
2. A tiny random Qwen3_5ForCausalLM (alwayson_dryrun_edit.tiny_model: 4 blocks, linear/full/linear/full, hidden 64, FFN 96, vocab 384; four
   blocks so that the known-weights failing input, the blocks one below the edited 1 and 3, exists) and the tiny tokenizer with the thinking
   template. Inputs in the real forms: the released-style edit of 8 columns per block (npz and manifest), SPEC1-style items, abar.npz (u,
   u_proj, doc_ids), a fake corpus, 500 fake MATH rows and a SPEC2-style problems.json, 8 A0 answers with planted repetitions, SPEC2-style
   identity logits from the tiny model; e2_items.json by build_items_e2.build at the tiny sizes (8 per block, P16/P64/P256 = 2/8/32 columns,
   12 problems, a pilot of 6 = one batch, 32 new tokens, 20 windows of 64 tokens, 8 KL windows, 4 samples per arm).
3. The four stages on that model, as the manifests chain them: rank, collateral, pilot, gen for each of the nine arms; every gate the job
   writes is read back with its failing input; the KL bisection must converge; the bank must hold every arm.
4. The job stops at known_weights (a subprocess on items with an altered base_sha256) before any work.
5. The three manifests parse with the job's parser and check_args; the nine arms appear once; m1 is rank, collateral, pilot, base, E, D.
6. verdict_e2.py: exit 5 without the pilot (nothing written); the dry bank exits 4 (random weights: room and the positive control fail); a
   planted bank (records rewritten so the rep shares are known) exits 0 with R_a equal to the planted values; without gen_R_KL it exits 5
   with R6 not read; a banked failing input that did not fail exits 1; each failing input makes its gate fail.
Prints one line per gate and INSTRUMENTS_DRYRUN_E2_OK only when all hold.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import torch

from studies.reproductions.instruments_e2.code.jobs import instruments_e2 as JOB
from studies.reproductions.alwayson.code.jobs.alwayson_dryrun import fake_corpus, tiny_edit
from studies.reproductions.alwayson.code.jobs.alwayson_dryrun_edit import TEMPLATE, tiny_model
from infra.aws_pg.jobs.neuron_off_dryrun import tiny_tokenizer
from studies.reproductions.alwayson.code.pg import alwayson as A
from studies.reproductions.alwayson.code.pg import alwayson_edit as E
from studies.reproductions.instruments_e2.code.pg import instruments_e2 as IE

REPO = pathlib.Path(__file__).resolve().parents[5]
SCRIPTS = REPO / "studies/instruments/scripts"
STEPS = REPO / "infra/aws_pg/steps"
N_BLOCKS, HIDDEN, WIDTH, BLOCKS, PER_BLOCK = 4, 64, 96, [1, 3], 8
KS = {"P16": 2, "P64": 8, "P256": 32}
N_PROBLEMS, N_PILOT, N_SPEC2, BATCH, CAP = 12, 6, 8, 6, 32
NAME = "model.layers.{}.mlp.down_proj.weight"
PLANT = {"base": 11, "E": 2, "D": 9, "A": 10, "P16": 6, "P64": 3, "P256": 1, "R_norm": 10, "R_KL": 8}
PLANT_PILOT = {"base": 5, "E": 1, "E_shift": 5}


def line(name: str, g: dict):
    fi = g.get("failing_input")
    fs = "none" if fi is None else ("fails" if fi["failed"] else "DOES NOT FAIL")
    print(f"GATE {name}: {'pass' if g['pass'] else 'FAIL'} (failing input {fs})", flush=True)


def a0_records(problems: list, rng) -> list:
    """N_SPEC2 SPEC2-style A0 answers; problems 0, 1, 4, 5 (both halves) repeat a 10-gram three times at stride 10 from position 20 + index."""
    out = []
    for p in problems[:N_SPEC2]:
        i = p["problem_index"]
        pool = [int(t) for t in rng.permutation(np.arange(3, 384))]
        if i % 4 < 2:
            on = 20 + i
            gram, rest = pool[:10], pool[10:]
            ids = rest[:on] + gram * 3 + rest[on:on + 20]
        else:
            ids = pool[:70]
        text = "thinking " * 5
        out.append({"arm": "A0", "problem_index": i, "row": p["row"], "unique_id": p["unique_id"], "answer": p["answer"], "seed": 1000, "batch": 0,
                    "eos": True, **E.answer_flags(ids, text, 4096, p["answer"]), "text": text, "ids": ids})
    return out


def plant(r: dict, rep: bool) -> dict:
    i = r["problem_index"]
    if rep:
        ids, text = list(range(100, 100 + i % 2)) + list(range(3, 13)) * 3, "thinking in a loop"
    else:
        ids, text = list(range(3, 23)), f"short thought</think>The answer is \\boxed{{{r['answer'] if i % 2 == 0 else 'wrong'}}}."
    f = E.answer_flags(ids, text, CAP, r["answer"])
    o = IE.onset(ids)
    keep = {k: r[k] for k in ("arm", "problem_index", "row", "unique_id", "answer", "seed", "batch")}
    return {**keep, "eos": True, **f, "onset_first": o[0], "onset_second": o[1], "accuracy": IE.accuracy(text, r["answer"]), "text": text, "ids": ids}


def jl(p: pathlib.Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines()]


def wl(p: pathlib.Path, rows: list):
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))


def verdict(bank, out, *extra):
    return subprocess.run([sys.executable, str(SCRIPTS / "verdict_e2.py"), "--bank", str(bank), "--out", str(out), *extra], capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1 ---------------------------------------------------------------------------------------------------------------------
    sc = IE.selfcheck()
    for g in (IE.penalty_gate(384), IE.onset_gate(), JOB.detector_gate(E.REP, 0)):
        assert g["pass"] and g["failing_input"]["failed"], g
    print("PASS selfcheck", json.dumps(sc), flush=True)
    acc = [IE.accuracy("t</think> so \\boxed{12}", "12"), IE.accuracy("t</think> so \\boxed{13}", "12"), IE.accuracy("t, never boxed after thinking \\boxed{12}", "12")]
    assert acc == [True, False, False], acc
    print(f"PASS accuracy on three fabricated answers (right, wrong, no box after </think>): {acc}", flush=True)
    rng = np.random.default_rng(3)
    up, da = rng.uniform(0.1, 0.2, (2, WIDTH)), rng.uniform(0.1, 0.2, (2, WIDTH))
    plant_p = [sorted(rng.choice(WIDTH, 8, replace=False).tolist()) for _ in range(2)]
    for b in range(2):
        up[b, plant_p[b]] *= 3
        da[b, plant_p[b]] *= -3
    rk = IE.rankings(da, up, KS, PER_BLOCK)
    assert rk["P64"] == plant_p and rk["A"] == plant_p and rk["P64_signed_neg"] == plant_p and IE.overlap(rk["P64_signed_pos"], plant_p)["total"] == 0, rk
    print(f"PASS rankings on fabricated activations: P64 = the planted 8 per block; signed(+u) recovers 0, signed(-u) 16 of 16", flush=True)

    # 2 ---------------------------------------------------------------------------------------------------------------------
    model, tok = tiny_model(), tiny_tokenizer(bos=False)
    tok.chat_template = TEMPLATE
    mdir = out / "tiny_model"
    model.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    layers = A.text_layers(model, N_BLOCKS, WIDTH)
    inp = out / "inputs"
    inp.mkdir()
    r1 = np.random.default_rng(1)
    tensors, npz, mblocks, loop, us, ups = [], {}, {}, {}, [], []
    for i, b in enumerate(BLOCKS):
        base = layers[b].mlp.down_proj.weight.detach().cpu().clone()
        sel = sorted(r1.choice(WIDTH, PER_BLOCK, replace=False).tolist())
        k_star = int([k for k in range(WIDTH) if k not in sel][0])
        Et, u_true, idx, val = tiny_edit(base, sel, k_star)
        d = A.edit_direction(base, Et, sel)
        us.append(d["u"].astype(np.float32))
        ups.append(d["proj"].astype(np.float32))
        loop[str(b)] = sel
        name = NAME.format(b)
        tensors.append({"name": name, "shape": [HIDDEN, WIDTH], "dtype": "bfloat16", "base_sha256": A.sha256_tensor(base), "edited_sha256": A.sha256_tensor(Et),
                        "form": "sparse"})
        npz[f"t{i}_idx"], npz[f"t{i}_val"] = idx, val
        mblocks[str(b)] = {"name": name, "npz_key": f"t{i}", "selected_neurons": sel, "base_sha256": tensors[-1]["base_sha256"], "edited_sha256": tensors[-1]["edited_sha256"]}
    zpath, epath, apath, s1path = inp / "edit_edit.npz", inp / "edit_manifest.json", inp / "abar.npz", inp / "items.json"
    np.savez(zpath, **npz)
    epath.write_text(json.dumps({"tensors": tensors}))
    np.savez(apath, u=np.stack(us), u_proj=np.stack(ups), doc_ids=np.array([0, 1, 2], dtype=np.int64))
    s1path.write_text(json.dumps({"blocks": BLOCKS, "loop_set": loop, "manifest": {"blocks": mblocks}}))
    docs = inp / "docs.jsonl.gz"
    fake_corpus(tok, docs)
    rows = [{"problem": f"Compute {i} + {i}.", "solution": "Add.", "answer": str(2 * i), "subject": "Algebra", "level": 1 + i % 5,
             "unique_id": f"test/dry/{i}.json"} for i in range(500)]
    hashes = [E.row_sha256(x) for x in rows]
    info = {"dataset": {"name": "fake"}, "rows_sha256": A.sha256_bytes("".join(hashes).encode())}
    problems = E.draw_problems(rows, 0, N_PROBLEMS)
    sp2 = inp / "problems.json"
    sp2.write_text(json.dumps({"rows_sha256": info["rows_sha256"], "row_sha256_all": hashes, "unique_ids_all": [x["unique_id"] for x in rows],
                               "problems": E.draw_problems(rows, 0, N_SPEC2)}))
    a0p = inp / "A0.jsonl"
    wl(a0p, a0_records(problems, np.random.default_rng(4)))
    prompt0 = tok.apply_chat_template([{"role": "user", "content": problems[0]["problem"] + " Please reason step by step, and put your final answer within \\boxed{}."}],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=True)
    first = tok(prompt0, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        before = model(input_ids=first, use_cache=False).logits[0, -1].float().numpy()
    idp, s2m = inp / "identity_logits.npz", inp / "metrics.json"
    np.savez(idp, before=before)
    s2m.write_text(json.dumps({"identity_forward": {"prompt_tokens": int(first.shape[1])}}))
    sys.path.insert(0, str(SCRIPTS))
    import build_items_e2 as BI
    rules = {**BI.RULES, "kl": {**BI.RULES["kl"], "n_windows": 8}, "windows": {"n": 20, "length": 64, "seed": 1, "batch": 4}, "samples_per_arm": 4}
    items = BI.build(apath, s1path, epath, zpath, sp2, a0p, idp, s2m, docs, shape={"n_blocks": N_BLOCKS, "width": WIDTH, "hidden": HIDDEN}, name_template=NAME,
                     per_block=PER_BLOCK, ks=KS, model={"repo": "tiny-random-qwen3_5", "revision": None},
                     draw={**BI.DRAW, "n_problems": N_PROBLEMS, "n_pilot": N_PILOT, "n_spec2": N_SPEC2}, decoding={**BI.DECODING, "max_new_tokens": CAP, "batch": BATCH},
                     rules=rules, corpus_s3=str(docs), s3_inputs=str(inp))
    ipath = inp / "e2_items.json"
    ipath.write_text(json.dumps(items, indent=1))
    print("PASS inputs and items:", json.dumps({"known": {k: items["known"][k] for k in ("a0_rep", "positions", "first_prompt_tokens")}}), flush=True)

    # 3 ---------------------------------------------------------------------------------------------------------------------
    bank = out / "bank"

    def ctx(stage, sub):
        return JOB.Ctx(model, tok, items, ipath, problems, info, bank / sub, stage, {"dry_run": True}, None)

    mr = JOB.stage_rank(ctx("rank", "rank"), a0p, apath, zpath, docs)
    rp = bank / "rank" / "rankings.npz"
    mc = JOB.stage_collateral(ctx("collateral", "collateral"), rp)
    mp = JOB.stage_pilot(ctx("pilot", "pilot"), rp)
    mg = {x: JOB.stage_gen(ctx("gen", f"gen_{x}"), rp, x) for x in JOB.ARMS}
    allm = {"rank": mr, "collateral": mc, "pilot": mp, **{f"gen_{x}": v for x, v in mg.items()}}
    for k, m in allm.items():
        for g, x in m["gates"].items():
            assert x["failing_input"]["failed"], (k, g, "failing input did not fail", x)
        assert m["gates"]["identity_restore"]["value"] == 0.0 and m["gates"]["known_logits"]["pass"] and m["status"] == "done", (k, m["gates"])
    z = np.load(rp)
    assert sorted(str(s) for s in z["arms"]) == sorted(JOB.BANK_ARMS) and mr["gates"]["kl_match"]["pass"], mr["gates"]["kl_match"]
    assert all(len(jl(bank / f"gen_{x}/generations/{x}.jsonl")) == N_PROBLEMS for x in JOB.ARMS)
    assert all(len(jl(bank / f"gen_{x}/samples/full.jsonl")) == 4 for x in JOB.ARMS) and len(jl(bank / "pilot/samples/pilot.jsonl")) == 12
    assert np.isfinite(np.load(bank / "collateral/collateral.npz")["nll"]).all()
    for g in ("known_weights", "known_logits", "identity_restore", "penalty", "detector", "onset"):
        line(f"{g} (job, every step)", {"pass": all(m["gates"][g]["pass"] for m in allm.values()), "failing_input": {"failed": all(m["gates"][g]["failing_input"]["failed"] for m in allm.values())}})
    line("kl_match (job, rank)", mr["gates"]["kl_match"])
    line("room (job, pilot; random weights)", mp["gates"]["room"])
    line("positive_control (job, pilot; random weights)", mp["gates"]["positive_control"])
    km = mr["kl_match"]
    print(f"PASS rank: a0 rep {mr['a0']['rep']} (known {mr['a0']['rep_known']}), positions {mr['contexts']['looping_positions']}/{mr['contexts']['productive_positions']}; "
          f"KL bisection converged in {km['steps']} steps (KL_P64 {km['kl_P64']:.3e}, R_norm {km['kl_R_norm']:.3e}, R_KL {km['kl']:.3e}, c {km['c']:.4f}); "
          f"recovery P64 and E {mr['recovery']['P64_and_E']['total']} of 16; E formula vs released {[v['max_abs_diff'] for v in mr['E_formula_vs_released'].values()]}", flush=True)
    print(f"PASS collateral: dloss {json.dumps({x: round(v['delta_loss'], 5) for x, v in mc['collateral'].items() if x != 'base'})}", flush=True)
    print(f"PASS pilot and gen: {json.dumps({x: mg[x]['counts'][x]['n'] for x in JOB.ARMS})} answers; processor order {mp['generation']['processor_order']}", flush=True)

    # 4 ---------------------------------------------------------------------------------------------------------------------
    bad = json.loads(ipath.read_text())
    bad["manifest"]["blocks"]["1"]["base_sha256"] = "0" * 64
    bpath = inp / "e2_items_badhash.json"
    bpath.write_text(json.dumps(bad))
    ppath = inp / "problems_in.json"
    ppath.write_text(json.dumps({"problems": problems, "info": info}))
    code = (f"import json, pathlib, torch, transformers as T\nfrom studies.reproductions.instruments_e2.code.jobs import instruments_e2 as J\nfrom studies.reproductions.alwayson.code.pg import alwayson_edit as E\n"
            f"model = T.Qwen3_5ForCausalLM.from_pretrained({str(mdir)!r}, dtype=torch.bfloat16).eval()\n"
            f"tok = T.AutoTokenizer.from_pretrained({str(mdir)!r})\nitems = json.loads(pathlib.Path({str(bpath)!r}).read_text())\n"
            f"p = json.loads(pathlib.Path({str(ppath)!r}).read_text())\n"
            f"J.Ctx(model, tok, items, {str(bpath)!r}, p['problems'], p['info'], {str(out / 'bank_badhash')!r}, 'gen', None, None)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and "known_weights gate" in r.stderr and not (out / "bank_badhash" / "generations").exists(), (r.returncode, r.stderr[-1500:])
    print("PASS the job stops at the known_weights gate on an altered base hash, before any work", flush=True)

    # 5 ---------------------------------------------------------------------------------------------------------------------
    seen = []
    for k in (1, 2, 3):
        steps = json.loads((STEPS / f"instruments_e2_m{k}.json").read_text())
        for s in steps:
            assert s["module"] == "studies.reproductions.instruments_e2.code.jobs.instruments_e2", s
            x = JOB.parser().parse_args([*s["args"].split(), "--out", "/tmp/x"])
            JOB.check_args(x)
            assert s["name"] == (x.stage if x.stage != "gen" else f"gen_{x.arm}"), s["name"]
            if x.stage == "gen":
                seen.append(x.arm)
                assert x.rankings_s3 == ("/work/out/rank/rankings.npz" if k == 1 else "s3://pg-lineage-769063704696/results/instruments/e2/1/out/rank/rankings.npz"), x.rankings_s3
        if k == 1:
            assert [s["name"] for s in steps] == ["rank", "collateral", "pilot", "gen_base", "gen_E", "gen_D"], [s["name"] for s in steps]
    assert sorted(seen) == sorted(JOB.ARMS) and len(seen) == 9, seen
    print(f"PASS manifests: m1 rank, collateral, pilot, gen base, E, D; m2 {seen[3:6]}; m3 {seen[6:]}; every step parses and passes check_args", flush=True)

    # 6 ---------------------------------------------------------------------------------------------------------------------
    nop = out / "bank_nopilot"
    shutil.copytree(bank, nop)
    shutil.rmtree(nop / "pilot")
    r = verdict(nop, out / "verdict_nopilot")
    assert r.returncode == 5 and "E2_BANK_INCOMPLETE" in r.stderr and not (out / "verdict_nopilot").exists(), (r.returncode, r.stdout + r.stderr)
    print("PASS verdict without the pilot: exit 5, nothing written", flush=True)
    r = verdict(bank, out / "verdict_dry")
    v = json.loads((out / "verdict_dry/verdict_e2.json").read_text())
    assert r.returncode == 4 and "room" in v["gates_failed"] and v["rules"]["R2"]["reading"] == "cancelled", (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    print(f"PASS verdict on the dry bank: exit 4, gates failed {v['gates_failed']}", flush=True)
    planted = out / "bank_planted"
    shutil.copytree(bank, planted)
    for x in JOB.ARMS:
        recs = jl(bank / f"gen_{x}/generations/{x}.jsonl")
        new = [plant(rr, rr["problem_index"] >= N_PROBLEMS - PLANT[x]) for rr in recs]
        wl(planted / f"gen_{x}/generations/{x}.jsonl", new)
        prom = {s["problem_index"]: s["prompt"] for s in jl(bank / f"gen_{x}/samples/full.jsonl")}
        wl(planted / f"gen_{x}/samples/full.jsonl", [JOB.sample_row(rr, prom[rr["problem_index"]]) for rr in new[:4]])
    ps = jl(bank / "pilot/samples/pilot.jsonl")
    prom = {s["problem_index"]: s["prompt"] for s in ps}
    srows = []
    for x in JOB.PILOT_ARMS:
        recs = jl(bank / f"pilot/generations/{x}.jsonl")
        new = [plant(rr, rr["problem_index"] >= N_PILOT - PLANT_PILOT[x]) for rr in recs]
        wl(planted / f"pilot/generations/{x}.jsonl", new)
        srows += [JOB.sample_row(rr, prom[rr["problem_index"]]) for rr in new[:4]]
    wl(planted / "pilot/samples/pilot.jsonl", srows)
    r = verdict(planted, out / "verdict_planted")
    v = json.loads((out / "verdict_planted/verdict_e2.json").read_text())
    assert r.returncode == 0 and "VERDICT_E2 exit 0" in r.stdout, (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    pa = v["reported"]["per_arm"]
    assert all(abs(pa[x]["R"] - (PLANT["base"] - PLANT[x]) / N_PROBLEMS) < 1e-12 for x in JOB.ARMS[1:]), {x: pa[x].get("R") for x in JOB.ARMS}
    assert abs(v["rules"]["R2"]["value"] - (PLANT["base"] - PLANT["P64"]) / (PLANT["base"] - PLANT["E"])) < 1e-12, v["rules"]["R2"]
    gl = [ln[len("GATE "):].split(" (")[0].replace(":", "") for ln in r.stdout.splitlines() if ln.startswith("GATE")]
    print("PASS verdict on the planted bank: exit 0; gates " + ", ".join(gl) + "; every failing input fails; R per arm equals the planted values", flush=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("RULE"):
            print("  planted", ln, flush=True)
    part = out / "bank_planted_noRKL"
    shutil.copytree(planted, part)
    shutil.rmtree(part / "gen_R_KL")
    r = verdict(part, out / "verdict_planted_noRKL")
    v = json.loads((out / "verdict_planted_noRKL/verdict_e2.json").read_text())
    assert r.returncode == 5 and v["rules"]["R6"]["reading"] == "not read" and v["rules"]["R2"]["reading"] != "not read", (r.returncode, v["rules"])
    print(f"PASS verdict without gen_R_KL: exit 5; R6 {v['rules']['R6']['reading']!r}, R2 {v['rules']['R2']['reading']!r}", flush=True)
    brk = out / "bank_planted_broken"
    shutil.copytree(planted, brk)
    mb = json.loads((brk / "gen_base/metrics.json").read_text())
    mb["gates"]["penalty"]["failing_input"]["failed"] = False
    (brk / "gen_base/metrics.json").write_text(json.dumps(mb))
    r = verdict(brk, out / "verdict_planted_broken")
    assert r.returncode == 1 and "failing inputs that did not fail: ['penalty']" in r.stdout, (r.returncode, r.stdout[-2000:])
    print("PASS verdict exits 1 when a step's banked failing input did not fail (gen_base penalty)", flush=True)
    done = []
    for mode, g in __import__("verdict_e2").MODES.items():
        r = verdict(planted, out / "verdict_planted", "--failing-input", mode)
        assert r.returncode in (3, 4) and f"FAILING_INPUT {mode}: gate {g} failed, as it must" in r.stdout, (mode, r.returncode, r.stdout[-2000:], r.stderr[-2000:])
        done.append(f"{mode} -> {g} fails, exit {r.returncode}")
    print(f"PASS verdict failing inputs ({len(done)}): " + "; ".join(done), flush=True)
    print("INSTRUMENTS_DRYRUN_E2_OK", flush=True)


if __name__ == "__main__":
    main()
