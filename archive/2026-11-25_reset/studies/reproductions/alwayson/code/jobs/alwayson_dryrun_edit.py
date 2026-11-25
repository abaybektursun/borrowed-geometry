"""Weight-free dry run of ALWAYSON SPEC2 (studies/reproductions/alwayson/SPEC2_edit.md §9 item 1). CPU only; nothing is downloaded or installed.

    python -m studies.reproductions.alwayson.code.jobs.alwayson_dryrun_edit --out <dir>

1. alwayson_edit.selfcheck() (the edit, the norms, the strength match, the rep rule with its window and stride edges, boxed, cut, exact,
   the draw, completeness, the bootstrap matrix). alwayson_edit.effective_generation accepts a neutral generation_config and rejects one
   with repetition_penalty 1.1.
2. A tiny random Qwen3_5ForCausalLM (as alwayson_dryrun.py builds it: 4 blocks, linear/full/linear/full, hidden 64, FFN 96, vocab 384) in
   bf16, nothing planted; the tiny tokenizer (no BOS) with a chat template that renders Qwen3.5's generation prompt (its enable_thinking
   branch, verbatim). Saved with save_pretrained for the crash test of step 6.
3. Inputs in the released form for blocks 1 and 3: the editor's 8 columns per block get alwayson_dryrun.tiny_edit's rank-one edit
   (u_true = a column outside the set; strength 6); edit.npz and edit_manifest.json with base and edited sha256; SPEC1-style items
   (loop_set, manifest blocks); a fake SPEC1 bank abar.npz (abar random [4, 96]; u and u_proj from alwayson.edit_direction on the tiny
   edit); items_edit.json by build_items_edit.build at the tiny shape, 8 per block, 12 problems with a pilot of 3, batch 4, 32 new tokens.
4. 500 fake MATH-500 rows; alwayson_edit.draw_problems(rows, 0, 12).
5. job.run on CPU -> the bank. Known answers: known_number passes and its failing input fails; 10 restores, all bitwise; the identity
   difference exactly 0 and A1's above the tolerance; the applied arms hash to their records; A0 changes nothing, A1 and A2 change their 8
   columns; A3's and A4's intended norms equal A2's; realized within 5% of intended; 12 answers per arm in order, seeded 1000 + 4k; the
   pilot (15 answers) and the samples (15 rows) written; every banked flag equals alwayson_edit.answer_flags of the banked ids and text.
6. The job crashes on a wrong hash: job.run in a subprocess on items whose base_sha256 of block 1 is altered stops at the known_number
   gate before any generation (no pilot written).
7. verdict_edit.py: exit 5 on a bank without problems.json (nothing written); exit 4 on the dry bank (random weights and 32 tokens: the
   positive control cannot pass); the planted bank (every arm's ids and text rewritten so the recomputed loop shares are A0 10/12, A1 4/12,
   A2 9/12, A3 10/12, A4 7/12, one looping A0 pilot answer, the samples rewritten from the planted pilot): exit 0, E1 and E2 read; the
   planted bank without A4: exit 4, completeness fails, E1 and E2 read with A4 stamped missing; without A2: E1 and E2 not read; each of
   the seven failing inputs on the planted bank: exit 1 naming its gate.
Prints ALWAYSON_DRYRUN_EDIT_OK only when all hold.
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

from studies.reproductions.alwayson.code.jobs import alwayson_edit as JOB
from studies.reproductions.alwayson.code.jobs.alwayson_dryrun import tiny_edit
from infra.aws_pg.jobs.neuron_off_dryrun import VOCAB, tiny_tokenizer
from studies.reproductions.alwayson.code.pg import alwayson as A
from studies.reproductions.alwayson.code.pg import alwayson_edit as E
from infra.pg import neurons_harvest as NH

REPO = pathlib.Path(__file__).resolve().parents[5]
SCRIPTS = REPO / "studies" / "reproductions" / "alwayson" / "scripts"
N_BLOCKS, HIDDEN, WIDTH, BLOCKS, PER_BLOCK = 4, 64, 96, [1, 3], 8
N_PROBLEMS, N_PILOT, BATCH, CAP = 12, 3, 4, 32
NAME = "model.layers.{}.mlp.down_proj.weight"
TEMPLATE = ("{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is true %}"
            "{{- '<think>\\n' }}{%- else %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}")
PLANT = {"A0": 10, "A1": 4, "A2": 9, "A3": 10, "A4": 7}
MODES = {"known_swapped": "known_number", "restore_edited": "restore", "identity_editor": "identity_forward", "positive_base": "positive_control",
         "room_zeroed": "room", "detector_shuffled": "detector", "completeness_199": "completeness"}


def tiny_model():
    import transformers as T
    cfg = T.Qwen3_5TextConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=WIDTH, num_hidden_layers=N_BLOCKS, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                              linear_num_value_heads=4, max_position_embeddings=1024, pad_token_id=0, eos_token_id=2,
                              layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"])
    torch.manual_seed(0)
    return T.Qwen3_5ForCausalLM(cfg).to(torch.bfloat16).eval()


def verdict(bank, out, *extra) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / "verdict_edit.py"), "--run", str(bank), "--out", str(out), *extra], capture_output=True, text=True)


def rewrite(r: dict, kind: str) -> dict:
    """A record with planted ids and text; the flags recomputed by answer_flags. kind: rep (a 10-gram three times, stop token), cut (the cap
    without a stop token, no boxed), ok (a stop token, the right boxed answer)."""
    ids = {"rep": list(range(3, 13)) * 3, "cut": list(range(3, 3 + CAP)), "ok": list(range(3, 23))}[kind]
    text = {"rep": "thinking in a loop", "cut": "thinking that never ends", "ok": f"short thought</think>The answer is \\boxed{{{r['answer']}}}."}[kind]
    return {**r, "ids": ids, "text": text, "eos": kind != "cut", **E.answer_flags(ids, text, CAP, r["answer"], E.REP)}


def write_jsonl(p: pathlib.Path, rows: list):
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rec = {}

    # 1 ---------------------------------------------------------------------------------------------------------------------
    rec["selfcheck"] = E.selfcheck()
    JOB.effective_generation({"repetition_penalty": None, "temperature": 0.7, "eos_token_id": 2}, JOB.gen_kwargs({"do_sample": True, "temperature": 0.6,
                             "top_p": 0.95, "top_k": 20, "max_new_tokens": CAP}))
    r = subprocess.run([sys.executable, "-c", "from studies.reproductions.alwayson.code.jobs.alwayson_edit import effective_generation as f; "
                        "f({'repetition_penalty': 1.1, 'typical_p': 0.9}, {'temperature': 0.6})"], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and "repetition_penalty" in r.stderr and "typical_p" in r.stderr, r.stderr
    print("PASS selfcheck; effective_generation accepts the neutral config and stops on repetition_penalty 1.1 and typical_p 0.9")

    # 2-4 -------------------------------------------------------------------------------------------------------------------
    model, tok = tiny_model(), tiny_tokenizer(bos=False)
    tok.chat_template = TEMPLATE
    mdir = out / "tiny_model"
    model.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    layers = A.text_layers(model, N_BLOCKS, WIDTH)
    rng = np.random.default_rng(1)
    inp = out / "inputs"
    inp.mkdir()
    tensors, npz, mblocks, loop, us, ups, known = [], {}, {}, {}, [], [], {}
    for i, b in enumerate(BLOCKS):
        base = layers[b].mlp.down_proj.weight.detach().cpu().clone()
        sel = sorted(rng.choice(WIDTH, PER_BLOCK, replace=False).tolist())
        k_star = int([k for k in range(WIDTH) if k not in sel][0])
        Et, u_true, idx, val = tiny_edit(base, sel, k_star)
        d = A.edit_direction(base, Et, sel)
        assert abs(abs(float(np.dot(d["u"], u_true))) - 1) < 1e-3, "the tiny edit's direction is not recovered"
        us.append(d["u"].astype(np.float32))
        ups.append(d["proj"].astype(np.float32))
        loop[str(b)] = sel
        name = NAME.format(b)
        tensors.append({"name": name, "shape": [HIDDEN, WIDTH], "dtype": "bfloat16", "changed_entries": int(idx.size),
                        "changed_columns": len(set((idx % WIDTH).tolist())), "base_sha256": A.sha256_tensor(base), "edited_sha256": A.sha256_tensor(Et),
                        "form": "sparse"})
        npz[f"t{i}_idx"], npz[f"t{i}_val"] = idx, val
        mblocks[str(b)] = {"name": name, "npz_key": f"t{i}", "base_sha256": tensors[-1]["base_sha256"], "edited_sha256": tensors[-1]["edited_sha256"]}
        known[b] = {"sel": sel, "edited": Et}
    zpath, epath, apath, ipath1 = inp / "edit_edit.npz", inp / "edit_manifest.json", inp / "abar.npz", inp / "items.json"
    np.savez(zpath, **npz)
    epath.write_text(json.dumps({"tensors": tensors}, indent=1))
    abar = rng.standard_normal((N_BLOCKS, WIDTH)).astype(np.float32)
    np.savez(apath, abar=abar, u=np.stack(us), u_proj=np.stack(ups))
    ipath1.write_text(json.dumps({"blocks": BLOCKS, "loop_set": loop, "manifest": {"blocks": mblocks},
                                  "sources": {"edit_npz": {"sha256": A.sha256_file(zpath)}}}, indent=1))
    sys.path.insert(0, str(SCRIPTS))
    import build_items_edit as BI
    items = BI.build(apath, ipath1, epath, zpath, shape={"n_blocks": N_BLOCKS, "width": WIDTH, "hidden": HIDDEN}, name_template=NAME,
                     per_block=PER_BLOCK, model={"repo": "tiny-random-qwen3_5", "revision": None},
                     draw={**BI.DRAW, "n_problems": N_PROBLEMS, "n_pilot": N_PILOT}, decoding={**BI.DECODING, "max_new_tokens": CAP, "batch": BATCH})
    ipath = inp / "items_edit.json"
    ipath.write_text(json.dumps(items, indent=1))
    rows = [{"problem": f"Compute {i} + {i}.", "solution": "Add.", "answer": str(2 * i), "subject": "Algebra", "level": 1 + i % 5,
             "unique_id": f"test/dry/{i}.json"} for i in range(500)]
    hashes = [E.row_sha256(x) for x in rows]
    info = {"dataset": items["dataset"], "rows_sha256": A.sha256_bytes("".join(hashes).encode()), "row_sha256_all": hashes,
            "unique_ids_all": [x["unique_id"] for x in rows]}
    problems = E.draw_problems(rows, items["draw"]["permutation_seed"], N_PROBLEMS)
    ppath = inp / "problems_in.json"
    ppath.write_text(json.dumps({"problems": problems, "info": info}))
    print("PASS inputs: tiny model, tokenizer with the thinking template, edit npz and manifest, abar.npz, items_edit.json:",
          json.dumps({"expected": items["expected"], "overlap": items["overlap"]}))

    # 5 ---------------------------------------------------------------------------------------------------------------------
    import transformers
    bank = out / "bank"
    meta = {"dry_run": True, "transformers": transformers.__version__, "linear_attention": JOB_LINEAR()}
    m = JOB.run(model, tok, items, ipath, problems, info, zpath, apath, bank, meta=meta)
    G, ar = m["gates"], m["arms"]
    gens = {arm: [json.loads(x) for x in (bank / "generations" / f"{arm}.jsonl").read_text().splitlines()] for arm in JOB.ARMS}
    pilot = [json.loads(x) for x in (bank / "pilot" / "generations.jsonl").read_text().splitlines()]
    samples = [json.loads(x) for x in (bank / "samples" / "pilot.jsonl").read_text().splitlines()]
    flags_ok = all(all(r[k] == E.answer_flags(r["ids"], r["text"], CAP, r["answer"])[k] for k in E.FLAG_KEYS) for rs in [*gens.values(), pilot] for r in rs)
    k1 = {str(b): v for b, v in zip(BLOCKS, BLOCKS)}
    checks = {"status done": m["status"] == "done",
              "known_number passes, failing input fails": G["known_number"]["pass"] and G["known_number"]["failing_input"]["failed"] and G["known_number"]["identity"]["pass"],
              "10 restores, all bitwise": len(m["restore"]) == 10 and all(x["pass"] and x["equal_bitwise"] for x in m["restore"]),
              "identity exactly 0": G["identity_forward"]["value"] == 0.0 and m["identity_forward"]["before_repeat"] == 0.0,
              "A1 logits differ above tol": G["identity_forward"]["failing_input"]["failed"],
              "restore failing input fails": G["restore"]["failing_input"]["failed"],
              "A0 changes nothing": all(ar["A0"][k]["frobenius_realized_bf16"] == 0.0 and ar["A0"][k]["changed_columns"] == 0 for k in k1),
              "A1 and A2 change 8 columns": all(ar[x][k]["changed_columns"] == PER_BLOCK for x in ("A1", "A2") for k in k1),
              "A3, A4 intended = A2's": all(abs(ar[x][k]["frobenius_intended"] - ar["A2"][k]["frobenius_intended"]) <= 1e-9 * ar["A2"][k]["frobenius_intended"]
                                            for x in ("A3", "A4") for k in k1),
              "realized within 5% of intended": all(abs(ar[x][k]["frobenius_realized_bf16"] / ar[x][k]["frobenius_intended"] - 1) < 0.05
                                                    for x in ("A2", "A3", "A4") for k in k1),
              "A1 realized ~ editor formula": all(abs(ar["A1"][k]["frobenius_realized_bf16"] / ar["A1"][k]["frobenius_editor_formula_strength6"] - 1) < 0.05 for k in k1),
              "arm checks pass": all(c["pass"] for c in m["arm_checks"].values()),
              "12 answers per arm, seeded": all(E.completeness(gens[x], N_PROBLEMS, BATCH, 1000)["pass"] for x in JOB.ARMS) and G["completeness"]["pass"],
              "completeness failing input fails": G["completeness"]["failing_input"]["failed"],
              "pilot 15, samples 15": len(pilot) == 5 * N_PILOT and len(samples) == 5 * N_PILOT,
              "flags equal recomputation": flags_ok,
              "template switch recorded": m["chat_template"]["on_ends_with_think"] and m["chat_template"]["on_differs_from_off"],
              "problems.json": json.loads((bank / "problems.json").read_text())["problems"] == problems,
              "identity_logits.npz": sorted(np.load(bank / "identity_logits.npz").files) == sorted(["before", "before_repeat", "A1"] +
                                                                                                 [f"after_{p}_{x}" for p in ("pilot", "full") for x in JOB.ARMS])}
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
    rec["job"] = {"checks": checks, "counts": m["counts"], "strengths": {x: {k: ar[x][k]["strength"] for k in k1} for x in ("A2", "A3", "A4")},
                  "identity_A1": m["identity_forward"]["A1"]}
    print("PASS job:", json.dumps({"counts": {x: {k: v[k] for k in ("n", "loop", "rep", "cut", "boxed", "cap_hit")} for x, v in m["counts"].items()},
                                   "identity_A1": m["identity_forward"]["A1"], "strengths": rec["job"]["strengths"]}))

    # 6 ---------------------------------------------------------------------------------------------------------------------
    bad = json.loads(ipath.read_text())
    bad["manifest"]["blocks"]["1"]["base_sha256"] = "0" * 64
    bpath = inp / "items_edit_bad.json"
    bpath.write_text(json.dumps(bad))
    code = (f"import json, pathlib, torch, transformers as T\nfrom studies.reproductions.alwayson.code.jobs import alwayson_edit as J\n"
            f"model = T.Qwen3_5ForCausalLM.from_pretrained({str(mdir)!r}, dtype=torch.bfloat16).eval()\n"
            f"tok = T.AutoTokenizer.from_pretrained({str(mdir)!r})\nitems = json.loads(pathlib.Path({str(bpath)!r}).read_text())\n"
            f"p = json.loads(pathlib.Path({str(ppath)!r}).read_text())\n"
            f"J.run(model, tok, items, {str(bpath)!r}, p['problems'], p['info'], {str(zpath)!r}, {str(apath)!r}, {str(out / 'bank_badhash')!r})\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and "known_number gate" in r.stderr and not (out / "bank_badhash" / "pilot" / "generations.jsonl").exists(), (r.returncode, r.stderr[-2000:])
    print("PASS the job stops on a wrong base hash at the known_number gate, before any generation")

    # 7 ---------------------------------------------------------------------------------------------------------------------
    nop = out / "bank_noproblems"
    shutil.copytree(bank, nop)
    (nop / "problems.json").unlink()
    r = verdict(nop, out / "verdict_noproblems")
    assert r.returncode == 5 and "ALWAYSON_EDIT_BANK_INCOMPLETE" in r.stderr and not (out / "verdict_noproblems").exists(), (r.returncode, r.stdout + r.stderr)
    r = verdict(bank, out / "verdict_dry")
    v = json.loads((out / "verdict_dry" / "verdict_edit.json").read_text())
    assert r.returncode == 4 and "positive_control" in v["gates_failed"] and v["rules"]["E1"]["verdict"] == "not read", (r.returncode, r.stdout + r.stderr)
    print(f"PASS verdict on the dry bank: exit 4, gates failed {v['gates_failed']}")
    planted = out / "bank_planted"
    shutil.copytree(bank, planted)
    for arm in JOB.ARMS:
        write_jsonl(planted / "generations" / f"{arm}.jsonl",
                    [rewrite(x, ("rep" if x["problem_index"] % 2 else "cut") if x["problem_index"] < PLANT[arm] else "ok") for x in gens[arm]])
    pp = [rewrite(x, "rep") if (x["arm"], x["problem_index"]) == ("A0", 0) else x for x in pilot]
    write_jsonl(planted / "pilot" / "generations.jsonl", pp)
    prompts = {(s["arm"], s["problem_index"]): s["prompt"] for s in samples}
    write_jsonl(planted / "samples" / "pilot.jsonl", [JOB.sample_row(x, prompts[(x["arm"], x["problem_index"])]) for x in pp])
    r = verdict(planted, out / "verdict_planted")
    assert r.returncode == 0 and "VERDICT_EDIT_OK" in r.stdout, (r.returncode, r.stdout + r.stderr)
    v = json.loads((out / "verdict_planted" / "verdict_edit.json").read_text())
    L = {x: v["reported"]["arms"][x]["L"] for x in JOB.ARMS}
    assert all(abs(L[x] - PLANT[x] / N_PROBLEMS) < 1e-12 for x in JOB.ARMS), L
    assert abs(v["rules"]["E1"]["rho"] - (PLANT["A0"] - PLANT["A2"]) / (PLANT["A0"] - PLANT["A1"])) < 1e-12 and v["rules"]["E2"]["verdict"] != "not read", v["rules"]
    rec["verdict_planted"] = {"rules": v["rules"], "L": L}
    print("PASS verdict on the planted bank: exit 0;", json.dumps({k: [x["verdict"], x.get("rho", x.get("R2_minus_R3")), x["interval"]] for k, x in v["rules"].items()}))
    for drop, e1_read in (("A4", True), ("A2", False)):
        part = out / f"bank_planted_no{drop}"
        shutil.copytree(planted, part)
        (part / "generations" / f"{drop}.jsonl").unlink()
        r = verdict(part, out / f"verdict_planted_no{drop}")
        v = json.loads((out / f"verdict_planted_no{drop}" / "verdict_edit.json").read_text())
        assert r.returncode == 4 and v["gates_failed"] == ["completeness"], (drop, r.returncode, v["gates_failed"])
        assert (v["rules"]["E1"]["verdict"] != "not read") is e1_read and (v["rules"]["E2"]["verdict"] != "not read") is e1_read, (drop, v["rules"])
        assert not e1_read or v["rules"]["E1"]["arms_missing_or_incomplete"] == [drop], v["rules"]["E1"]
        print(f"PASS verdict on the planted bank without {drop}: exit 4 (completeness), E1 {v['rules']['E1']['verdict']!r}, E2 {v['rules']['E2']['verdict']!r}")
    rec["failing_inputs"] = {}
    for mode, g in MODES.items():
        r = verdict(planted, out / "verdict_planted", "--failing-input", mode)
        assert r.returncode == 1 and f"FAILING_INPUT {mode}: gate {g} failed, as it must" in r.stdout, (mode, r.returncode, r.stdout + r.stderr)
        rec["failing_inputs"][mode] = r.returncode
        print(f"PASS failing input {mode}: gate {g} failed, exit {r.returncode}")
    NH.dump(out / "dryrun_edit.json", rec)
    print("ALWAYSON_DRYRUN_EDIT_OK")


def JOB_LINEAR():
    from studies.reproductions.alwayson.code.jobs.alwayson_qwen import linear_attention_path
    return linear_attention_path()


if __name__ == "__main__":
    main()
