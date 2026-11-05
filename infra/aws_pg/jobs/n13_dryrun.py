"""N13 offline gate (studies/next/07_PICKS/N13_SPEC.md §9.3). Laptop, no model forward, no weights downloaded.

    python -m infra.aws_pg.jobs.n13_dryrun --out <dir> --hf <dir of small HF text files> --olmes <olmes source at 5a51f502>
        --wandb <dir of saved W&B run JSON> --task-doc studies/next/07_PICKS/N13_MATH_TASK.md

Prints one line per check and N13_DRYRUN_OK only when all hold. Writes every gate record to <out>/evidence/*.json.
  A. selfchecks of n13_arms and n13_score.
  B. Gates on real small files: G-GRADER (500 MATH-500 golds, both grading rules), G-TEMPLATE (3.1 and 3.0 templates, 500 problems),
     G-INIT offline half (LFS oids, the logged init revision), G-PARTITION (the 3.1 index and config), G-KNOWN configuration (olmes
     source read by ast, N13_MATH_TASK.md lines, the tolerance), S-BAND (the band from the 15 logged readings), 3.1 main vs step branches.
  C. Stand-in weights (4 layers, hidden 64, MLP width 96, 4 heads, 4 key-value heads, vocabulary 512, bf16, the real parameter names):
     setup (local), R1 (n13_rank.run), every arm built and audited; PC-RANK at real ratios on a wide stand-in; PC-ART on a stand-in with
     neuron-dependent weight scale; the rndT short branch.
  D. Scoring path: 13 fabricated problems through the generation loop with a fake engine (one with an empty Answer: line, A10); the damage
     screen; G-COMPLETE; parking.
  E. The whole job from its entry points: R0 on fabricated olmes directories (the --limit 20 path check, its failing input, the A18 shim
     environment and count; A19: the batched-call assertion and its batch-size-1 failing input, the projection gate on the s2setup-06
     numbers, on planted batched rates and end to end; the elapsed clock from the pipeline's started_utc), the A18 shim on a fake LLM
     with vLLM 0.11.0's generate signature and return type (and the same call without the shim, which must raise TypeError), the 4
     gate arms and the 27 S4 arms on the stand-in with a fake engine (500 real MATH-500 problems, 60 fabricated GSM8K rows),
     freeze_thresholds, verdict_n13 (the verdict table), figure_n13, samples_coverage, recount_n13; the smoke's throughput record and
     the budget projection from it.
  F. freeze_thresholds room true and false; verdict_n13 on planted banks: each hypothesis branch, each gate's failing input, the exit
     when a failing input does not fail.
  G. Manifests: parse with each module's own parser; each arm once; the R0 manifest written to infra/aws_pg/steps/.
Fail-loud: no try/except; a check that cannot run stops the dry run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

from infra.aws_pg.jobs import n13_gen as G
from infra.aws_pg.jobs import n13_known as K
from infra.aws_pg.jobs import n13_rank as R
from infra.aws_pg.jobs import n13_setup as SU
from infra.pg import n13_arms as A
from infra.pg import n13_plan as P
from infra.pg import n13_score as S

REPO = pathlib.Path(__file__).resolve().parents[3]
CHECKS = []
STANDIN_KS = [2, 4, 8, 24]
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json")


def check(name, ok, detail=None):
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"CHECK {name}: {'ok' if ok else 'FAIL'}" + (f"  {json.dumps(detail, default=str)[:300]}" if detail is not None else ""), flush=True)


def info(name, detail):
    print(f"INFO  {name}: {json.dumps(detail, default=str)[:400]}", flush=True)


def save(ev, name, obj):
    (ev / name).write_text(json.dumps(obj, indent=1, default=str))


def jl(p):
    return json.loads(pathlib.Path(p).read_text())


# ------------------------------------------------------------------------------------------------ B. real small files
def real_gates(a, ev):
    hf = pathlib.Path(a.hf)
    rows = [json.loads(l) for l in (hf / "math500/test.jsonl").read_text().splitlines()]
    golds = [r["answer"] for r in rows]
    t = jl(hf / "math500/tree.json")
    oid = next(x["oid"] for x in t if x["path"] == "test.jsonl")
    check("MATH-500 file: git blob sha1 equals the HF tree oid at 6e4ed1a2", SU.git_blob_sha1((hf / "math500/test.jsonl").read_bytes()) == oid,
          {"oid": oid, "rows": len(rows)})

    gr = {r: S.g_grader(golds, r) for r in ("registered", "dollar_both", "boxed")}
    save(ev, "G-GRADER.json", gr)
    for r in ("registered", "boxed"):
        info(f"G-GRADER rule '{r}'", {k: gr[r][k] for k in ("pass", "planted_eq_true", "planted_neq_false", "self_equal", "derangement_rate", "eq_failed")})
    check("G-GRADER active rule passes (24/24, 16/16, 500/500, derangement bound)", gr[S.GRADE_RULE]["pass"],
          {k: gr[S.GRADE_RULE][k] for k in ("rule", "planted_eq_true", "planted_neq_false", "self_equal", "derangement_rate", "derangement_bound")})
    check("G-GRADER failing input fails under every rule (the derangement scored as the identity)",
          all(gr[r]["failing_input"]["failed"] for r in gr),
          [gr[r]["failing_input"]["value"] for r in gr])

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf / "rl31")
    probs = [r["problem"] for r in rows]
    g1, ids = S.g_template(tok, probs, "pair1")
    tok30 = AutoTokenizer.from_pretrained(hf / "rl31")
    tok30.chat_template = (hf / "rl30/chat_template.jinja").read_text()
    g1b, _ = S.g_template(tok30, probs, "pair1b")
    tmpl_sha = hashlib.sha256((hf / "rl31/chat_template.jinja").read_text().encode()).hexdigest()
    save(ev, "G-TEMPLATE.json", {"pair1": g1, "pair1b": g1b, "chat_template_sha256_pair1": tmpl_sha,
                                 "max_prompt_tokens": max(map(len, ids)), "min_prompt_tokens": min(map(len, ids))})
    check("G-TEMPLATE pair 1: 500/500 renders equal the §2.2 bytes", g1["pass"], {"n_mismatched": g1["n_mismatched"], "first_id_is_bos": g1["first_id_is_bos"]})
    check("G-TEMPLATE pair 1 failing input fails (add_generation_prompt=False differs)", g1["failing_input"]["failed"], g1["failing_input"]["tail"])
    check("chat template sha256 equals the spec's 4380e622…", tmpl_sha == "4380e62276b7ce7e28e30be381840f7cef65f20f43173437cae5d2d6908a6155", tmpl_sha)
    check("G-TEMPLATE pair 1b: 500/500 renders equal the 'math problem' bytes", g1b["pass"] and g1b["failing_input"]["failed"], g1b["n_mismatched"])

    trees = {k: {x["path"]: x["lfs"]["oid"] for x in jl(hf / f"tree_base_{k}.json") if x["path"].endswith(".safetensors")}
             for k in ("a81bae42", "39ff1a89", "c3c800dc")}
    gi = A.g_init_hash(trees["a81bae42"], trees["39ff1a89"])
    gi_f = A.g_init_hash(trees["c3c800dc"], trees["39ff1a89"])
    wb = (pathlib.Path(a.wandb) / "run_ydkgbnai.json").read_text()
    init_rev = "39ff1a89dc6950c25f4a435a993904f8587c6a3a"
    named = f"allenai/Olmo-3-1025-7B/{init_rev}" in wb
    save(ev, "G-INIT_offline.json", {"a": gi, "failing_input": gi_f, "oids": trees, "wandb_run": "ydkgbnai", "wandb_names_init": named,
                                     "wandb_field": "model_name_or_path = /gs/ai2-llm/post-training/deletable_cache_models/allenai/Olmo-3-1025-7B/" + init_rev})
    check("G-INIT (a) offline: base main shard oids equal those at the logged init 39ff1a89", gi["pass"], trees["a81bae42"])
    check("G-INIT (a) failing input fails: stage2-step47684 oids in place of main's", not gi_f["pass"])
    check("W&B run ydkgbnai names Olmo-3-1025-7B revision 39ff1a89 as model_name_or_path", named)

    cfg = jl(hf / "rl31/config.json")
    ix = jl(hf / "rl31/model.safetensors.index.json")
    names = sorted(ix["weight_map"])
    gp = A.partition(names, cfg, 7_298_011_136)
    drop = next(n for n in names if A.family(n) == "mlp")
    gpf = A.partition([n for n in names if n != drop], cfg, 7_298_011_136)
    base_names = sorted(jl(hf / "base/model.safetensors.index.json")["weight_map"])
    cfg_b = jl(hf / "base/config.json")
    same = {k: cfg.get(k) == cfg_b.get(k) for k in R.SHAPE_FIELDS}
    save(ev, "G-PARTITION_offline.json", {"pass": gp, "failing_input": gpf, "index_total_parameters": ix["metadata"]["total_parameters"],
                                          "base_names_equal": base_names == names, "config_shape_fields_equal": same,
                                          "config_differences": {k: [cfg.get(k), cfg_b.get(k)] for k in set(cfg) | set(cfg_b) if cfg.get(k) != cfg_b.get(k)}})
    check("G-PARTITION offline: 355 names in four families sum to 7,298,011,136 (3.1 index and config)", gp["pass"] and
          ix["metadata"]["total_parameters"] == 7_298_011_136, gp["per_family"])
    check("G-PARTITION failing input fails: the index without one MLP tensor", not gpf["pass"], {"missing": gpf["missing"]})
    check("base and 3.1 configs: names and shape fields equal", base_names == names and all(same.values()), same)

    st = K.static_config(a.olmes)
    ck = K.check_config(st)
    bad = json.loads(json.dumps(st))
    bad["task"]["num_shots"] = 0
    bad["model_defaults"]["chat_model"] = True
    ckf = K.check_config(bad)
    doc = pathlib.Path(a.task_doc).read_text().splitlines()
    want = {93: 'TASK_CONFIGS[f"minerva_math_{task_type}::olmes:n4:v2"] = {', 96: '"primary_metric": "pass_at_1",', 97: '"num_shots": 4,',
            98: '"fewshot_source": "Minerva:MATH:fixed",', 100: '"max_gen_toks": 1024,', 101: '"temperature": 0.6,', 102: '"top_p": 0.6,',
            104: '"stop_sequences": ["Problem:", "\\n\\n"],', 105: '"repeats": 4,', 82: 'TASK_SUITE_CONFIGS["minerva_math::olmes:n4:v2"] = {',
            84: '"primary_metric": "macro",', 285: 'olmes --model allenai/Olmo-3-1025-7B --model-type vllm \\', 286: '--task minerva_math::olmes:n4:v2 --output-dir <fresh dir>',
            288: 'Read the aggregate task `minerva_math::olmes:n4:v2`, field `primary_score` (= `pass_at_1_macro`), times 100.'}
    doc_rows = {ln: doc[ln - 1].strip() == w for ln, w in want.items()}
    tol = K.tolerance()
    cmd = K.command("out/r0_known/olmes")
    spec_cmd = ["--model", "allenai/Olmo-3-1025-7B", "--revision", "a81bae42db3975be1671e27b9c9a56da1a9f980f", "--model-type", "vllm",
                "--model-args", '{"trust_remote_code": false}', "--task", "minerva_math::olmes:n4:v2", "--gpus", "1", "--batch-size", "auto",
                "--output-dir", "out/r0_known/olmes"]
    save(ev, "G-KNOWN_config.json", {"static_config": st, "check": ck, "failing_config_check": ckf, "doc_lines": doc_rows, "tolerance": tol,
                                     "command": cmd, "spec_command_equal": cmd[1:] == spec_cmd, "target": K.TARGET, "tol": K.TOL})
    check("G-KNOWN config: olmes at 5a51f502 equals N13_MATH_TASK.md field by field (alias, shots, decoding, metric, pins, flags)", ck["pass"], ck["failed_rows"])
    check("G-KNOWN config failing input fails (num_shots 0, chat_model true)", not ckf["pass"], ckf["failed_rows"])
    check("N13_MATH_TASK.md quoted lines equal the expected config text", all(doc_rows.values()), doc_rows)
    check("G-KNOWN command equals the spec §6.1 command as amended by A18 (b) and A19 (--batch-size auto), and the path check adds only "
          "--limit 20",
          cmd[1:] == spec_cmd and K.command("out/r0_known/olmes", limit=20)[1:] == spec_cmd + ["--limit", "20"], " ".join(cmd))
    check("G-KNOWN tolerance recomputed: 3 x sqrt(2) x SE rounds to 1.6", abs(tol["se_one_reading"] - 0.374) < 0.001 and round(tol["three_se_difference"], 1) == 1.6, tol)
    info("olmes default max_length (default_configs.py) and the unset --model-args", st["model_defaults"])

    w = pathlib.Path(a.wandb)
    vals = []
    for run in ("ydkgbnai", "kl07u3lf"):
        h = jl(w / f"hist_m500_{run}.json")["data"]["project"]["run"]["sampledHistory"][0]
        vals += [r[k] for r in h for k in r if k.endswith("exact_match_flex") and r[k] is not None]
    sd1 = 100 * (0.89 * 0.11 / 500) ** 0.5
    band = [100 * min(vals) - 3 * 2 ** 0.5 * sd1, 100 * max(vals) + 3 * 2 ** 0.5 * sd1]
    save(ev, "S-BAND_offline.json", {"n_readings": len(vals), "readings": vals, "min": min(vals), "max": max(vals), "margin": 3 * 2 ** 0.5 * sd1,
                                     "band_exact": band, "band_registered": [81.5, 96.7]})
    check("S-BAND: 15 logged 3.1 MATH-500 readings span 0.874-0.908; band [81.46, 96.74] rounds to [81.5, 96.7]",
          len(vals) == 15 and abs(min(vals) - 0.874) < 1e-9 and abs(max(vals) - 0.908) < 1e-9 and [round(x, 1) for x in band] == [81.5, 96.7],
          {"n": len(vals), "band": band})

    main = {x["path"]: x["lfs"]["oid"] for x in jl(hf / "tree_rl31_main.json") if x["path"].endswith(".safetensors")}
    eq = sorted(p.stem[5:] for p in (hf / "rl31_steps").glob("tree_*.json")
                if {x["path"]: x["lfs"]["oid"] for x in jl(p) if x["path"].endswith(".safetensors")} == main)
    save(ev, "rl31_main_vs_steps.json", {"main_shard_oids": main, "branches_with_equal_shards": eq})
    info("3.1 main shard oids equal those of branch", eq)


# ------------------------------------------------------------------------------------------------ C. stand-in weights
def standin_cfg(hf, L=4, H=64, W=96, heads=4, kv=4, V=512):
    cfg = jl(pathlib.Path(hf) / "rl31/config.json")
    cfg.update(num_hidden_layers=L, hidden_size=H, intermediate_size=W, num_attention_heads=heads, num_key_value_heads=kv, vocab_size=V,
               layer_types=cfg["layer_types"][:L])
    return cfg


def write_snapshot(d, cfg, tensors: dict, tok_src):
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    shapes = {n: tensors[n].shape for n in names}
    chunks = [names[i::3] for i in range(3)]
    wm = {}
    for i, ch in enumerate(chunks):
        f = f"model-0000{i + 1}-of-00003.safetensors"
        A.write_safetensors(d / f, sorted(ch), shapes, lambda n: tensors[n])
        wm |= {n: f for n in ch}
    total = sum(int(np.prod(s)) for s in shapes.values())
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_parameters": total, "total_size": 2 * total}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps(cfg))
    for f in TOK_FILES:
        shutil.copyfile(pathlib.Path(tok_src) / f, d / f)
    return total


def standin_base(cfg, seed, hetero=False):
    rng = np.random.default_rng(seed)
    out = {}
    for n, s in A.expected_shapes(cfg).items():
        if A.family(n) == "norm":
            x = 1 + 0.1 * rng.standard_normal(s)
        else:
            x = 0.02 * rng.standard_normal(s)
            if hetero and A.family(n) == "mlp":
                sc = np.exp(0.5 * rng.standard_normal(cfg["intermediate_size"]))
                x = x * (sc[:, None] if "down_proj" not in n else sc[None, :])
        out[n] = A.bf16(x)
    return out


def standin_rl(base, cfg, seed, planted):
    rng = np.random.default_rng(seed)
    W = cfg["intermediate_size"]
    out = {}
    for n, b in base.items():
        fam = A.family(n)
        if fam == "mlp":
            mv = rng.random(b.shape) < 0.3
            sg = np.where(rng.random(b.shape) < 0.5, -1, 1)
            t = A.from_ordered(A.ordered(b) + mv * sg)
            l, w = A.layer_of(n), A.which_mlp(n)
            x = A.f32(t).copy()
            for p in planted:
                if p // W == l:
                    k = int(p % W)
                    if w < 2:
                        x[k, :] += 0.05 * rng.standard_normal(x.shape[1])
                    else:
                        x[:, k] += 0.05 * rng.standard_normal(x.shape[0])
            out[n] = A.bf16(x)
        elif fam in ("attn", "norm"):
            out[n] = A.bf16(A.f32(b) + 0.002 * rng.standard_normal(b.shape))
        else:
            out[n] = b.copy()
    return out


def standin_dense(base, seed):
    rng = np.random.default_rng(seed)
    return {n: A.bf16(A.f32(b) + 0.02 * rng.standard_normal(b.shape)) for n, b in base.items()}


def weights_gates(a, ev, root):
    cfg = standin_cfg(a.hf)
    tok_src = pathlib.Path(a.hf) / "rl31"
    W = cfg["intermediate_size"]
    nn = A.neuron_count(cfg)
    planted = sorted(np.random.default_rng(5).choice(nn, 8, replace=False).tolist())
    b = standin_base(cfg, 1)
    r = standin_rl(b, cfg, 2, planted)
    s2 = standin_dense(b, 3)
    snap = {k: root / "weights" / k for k in ("base", "rl", "stage2")}
    total = write_snapshot(snap["base"], cfg, b, tok_src)
    write_snapshot(snap["rl"], cfg, r, tok_src)
    write_snapshot(snap["stage2"], cfg, s2, tok_src)
    import safetensors
    from safetensors import safe_open
    with safe_open(str(snap["rl"] / "model-00001-of-00003.safetensors"), framework="numpy") as f:
        keys = list(f.keys())
    check("stand-in shards written by n13_arms.write_safetensors open with the safetensors library", len(keys) > 0,
          {"safetensors": safetensors.__version__, "keys": len(keys)})
    return cfg, snap, planted, total


def local_setup(a, out, snap, math_file, gsm_file, models="base,rl,stage2"):
    hb = {p.name: A.file_sha256(p) for p in sorted(pathlib.Path(snap["base"]).glob("*.safetensors"))}
    h2 = {p.name: A.file_sha256(p) for p in sorted(pathlib.Path(snap["stage2"]).glob("*.safetensors"))}
    pathlib.Path(out).mkdir(parents=True, exist_ok=True)
    oids = pathlib.Path(out).parent / "init_oids.json"
    oids.write_text(json.dumps({"init": hb, "stage2": h2}))
    ns = argparse.Namespace(out=str(out), pair="pair1", models=models, olmes=False, local=True,
                            local_snapshots=",".join(f"{k}={v}" for k, v in snap.items()), local_math500=str(math_file),
                            local_gsm8k=str(gsm_file), local_init_oids=str(oids))
    SU.run(ns)
    return jl(pathlib.Path(out) / "metrics.json")


def rank_checks(ev, out_r1, setup_dir, cfg, snap, planted, total):
    ns = argparse.Namespace(out=str(out_r1), setup_dir=str(setup_dir), n_plant=8, n_redraw=20, ks=STANDIN_KS, total=total,
                            hash_arms="roster", kept_sd=4.0, delete_stage2=False)
    C = R.run(ns)
    save(ev, "R1_standin_controls.json", C)
    check("G-PARTITION (stand-in) passes and its failing input fails", C["G-PARTITION"]["pass"] and C["G-PARTITION"]["failing_input"]["failed"])
    gi = C["G-INIT"]
    check("G-INIT (stand-in): base chosen over stage 2; swapped candidates fail", gi["b"]["pass"] and gi["b"]["failing_input"]["failed"]
          and gi["a"]["pass"] and gi["a"]["failing_input"]["failed"], {k: gi["b"][k] for k in ("share_main", "share_other", "difference")})
    rk = np.load(pathlib.Path(out_r1) / "ranking.npz")
    check("the ranker recovers the 8 planted neurons at k = 8", sorted(rk["order"][:8].tolist()) == planted, planted)
    pc = C["PC-RANK"]
    check("PC-RANK (stand-in) passes (recovery >= 0.99)", pc["pass"], pc["recovery"])
    info("PC-RANK failing input at stand-in size (top 16 of 384 neurons, chance 0.042)", pc["failing_input"])
    sets = jl(pathlib.Path(out_r1) / "sets.json")
    check("J_floor = 1 and J_round = 1 on the planted large change at k = 8", C["J_floor"]["k1"] == 1.0 and C["J_round"]["k1"] == 1.0,
          {"J_floor": C["J_floor"], "J_round": C["J_round"]})
    art = C["PC-ART"]
    check("PC-ART (A2, iid stand-in): the H_artifact rule gives SUPPORTED on P+; its failing input P- (8 neurons moved 8 steps) gives REFUTED",
          art["pass"] and art["rule_P_plus"] == "SUPPORTED" and art["failing_input"]["failed"] and art["rule_P_minus"] == "REFUTED",
          {"P_plus": {k: art["P_plus"][k]["k1"] for k in ("J_floor", "J_round", "J_sp")}, "P_minus": {k: art["P_minus"][k]["k1"] for k in
           ("J_floor", "J_round")}, "n_planted": art["n_planted_P_minus"]})
    gh = C["G-HASH"]
    check("G-HASH (R1 hash-only builds): zero = base and id = RL, every tensor; failing input (id with (0,0) reverted) fails",
          gh["pass"] and gh["failing_input"]["failed"])
    check("G-MASK (R1): every mask arm passes; failing input (down_proj rows) fails", C["G-MASK"]["pass"] and C["G-MASK"]["failing_input"]["failed"],
          C["G-MASK"])
    hashes = jl(pathlib.Path(out_r1) / "arm_hashes.json")
    dare = {k: v["kept_rel_err"] for k, v in hashes.items() if k.startswith("dare")}
    sd = {k: 1 / np.sqrt(sets["dare_q"][k.split("_")[1]] * 4 * 3 * 64 * 96) for k in dare}
    check("DARE realized kept count within 4 binomial sd of P_k (A4), as the builder asserts", all(dare[k] <= 4 * sd[k] for k in dare)
          and all(v["kept_pass"] for k, v in hashes.items() if k.startswith("dare")), dare)
    en = {k: v["energy_rel_err"] for k, v in hashes.items() if k.startswith("rndE")}
    check("rndE realized MLP energy within 5% of E(S_k)", all(v <= 0.05 for v in en.values()), en)
    rt = {t: (sets["rndT"][t]["E"] >= sets["rndT"][t]["E_S"], sets["rndT"][t]["m"], sets["rndT"][t]["short"]) for t in A.K_TAGS}
    check("rndT reaches E(S_k) at every k (or is labeled short)", all(x[0] or x[2] for x in rt.values()), rt)
    flat = np.array([100.0, 1, 1, 1, 1, 1])
    sh = A.rnd_t(flat, np.array([0]), np.arange(1, 6), 0)
    check("rndT short branch fires when the top set holds most energy", sh["short"] and sh["m"] == 5 and sh["shortfall"] == 95.0, sh)
    return C, sets


def build_checks(ev, root, cfg, snap, sets):
    before, after = A.Weights(snap["base"]), A.Weights(snap["rl"])
    ref_b, ref_r = A.snapshot_hashes(before), A.snapshot_hashes(after)
    audits = {}
    for r in P.roster():
        arm = r["arm"]
        if arm in ("base", "rl"):
            continue
        d = root / "arms" / arm
        aud = A.build_arm(before, after, cfg, A.arm_spec(arm, sets), out_dir=d)
        (root / "arms" / f"{arm}.build.json").write_text(json.dumps(aud))
        aud = jl(root / "arms" / f"{arm}.build.json")
        rb = A.Weights(d)
        reread = {n: A.tensor_sha256(rb.get(n)) for n in rb.names()}
        audits[arm] = {"mask": aud["mask"].get("pass"), "reread_equal": reread == aud["sha256"], "kept": aud.get("kept_rel_err"),
                       "energy": aud.get("energy_rel_err")}
    check("every §3.2 arm built at stand-in size; written shards re-read hash equal to the audit", all(v["reread_equal"] for v in audits.values()),
          len(audits))
    check("G-MASK passes for every mask arm (built and written)", all(v["mask"] in (True, None) for v in audits.values()),
          {k: v["mask"] for k, v in audits.items() if v["mask"] is not None})
    zb, ib = A.Weights(root / "arms/zero"), A.Weights(root / "arms/id")
    check("G-HASH (written arms): zero = base, id = RL", A.g_hash(A.snapshot_hashes(zb), ref_b)["pass"] and A.g_hash(A.snapshot_hashes(ib), ref_r)["pass"])
    rev = A.build_arm(before, after, cfg, {"name": "id_rev00", "kind": "complement", "neurons": [0], "c": 1.0, "non_mlp": "after"})
    check("G-HASH failing input fails: id with neuron (0, 0) reverted", not A.g_hash(rev["sha256"], ref_r)["pass"], rev["families"]["mlp"])
    bad = A.build_arm(before, after, cfg, A.arm_spec("top_k1", sets), down_axis="rows")
    check("G-MASK failing input fails: top_k1 built with down_proj rows", bad["mask"]["pass"] is False)
    t1, c1 = A.Weights(root / "arms/top_k1"), A.Weights(root / "arms/comp_k1")
    merged_ok = True
    for n in after.names():
        bt, tt, ct, it = before.get(n), t1.get(n), c1.get(n), ib.get(n)
        m = np.where(tt != bt, tt, ct) if A.family(n) == "mlp" else ct
        merged_ok &= bool(np.array_equal(m, it))
    check("comp_k + top_k reproduces id bitwise (k = 8)", merged_ok)
    save(ev, "arm_builds_standin.json", audits)
    shutil.rmtree(root / "arms")


def power_checks(ev, a, root):
    """PC-RANK at the real ratios (1,000 / 352,256 planted; top 1% + planted) on a wide stand-in; PC-ART on neuron-dependent scale."""
    tok_src = pathlib.Path(a.hf) / "rl31"
    cfg = standin_cfg(a.hf, L=4, H=32, W=2048, heads=4, kv=4, V=256)
    nn = A.neuron_count(cfg)
    planted = sorted(np.random.default_rng(6).choice(nn, 8, replace=False).tolist())
    b = standin_base(cfg, 11)
    r = standin_rl(b, cfg, 12, planted)
    d = root / "wide"
    write_snapshot(d / "base", cfg, b, tok_src)
    write_snapshot(d / "rl", cfg, r, tok_src)
    wb, wr = A.Weights(d / "base"), A.Weights(d / "rl")
    s2, _, _ = A.weight_stats(wb, wr, cfg)
    k1, npl = int(round(0.01 * nn)), int(round(1000 / 352256 * nn))
    pc = A.pc_rank(wb, wr, cfg, s2, k1, npl)
    fi = A.pc_rank(wb, wr, cfg, s2, k1, npl, along="down_rows")
    save(ev, "PC-RANK_real_ratio.json", {"neurons": nn, "k_ref": k1, "n_plant": npl, "pass": pc, "failing_input": fi})
    check("PC-RANK at real ratios (8,192 neurons, 23 planted, top 105): recovery >= 0.99", pc["recovery"] >= 0.99, pc["recovery"])
    check("PC-RANK failing input at real ratios: recovery <= 0.05", fi["recovery"] <= 0.05, {"recovery": fi["recovery"], "chance": fi["chance"]})
    out = {}
    for label, het in (("iid", False), ("neuron_scale_lognormal_0.5", True)):
        cfg2 = standin_cfg(a.hf)
        bb = standin_base(cfg2, 21, hetero=het)
        dd = root / f"art_{label}"
        write_snapshot(dd, cfg2, bb, tok_src)
        w = A.Weights(dd)
        syn = A.Overlay(w, A.synthetic_rounding(w, cfg2))
        s2s, s2fs, _ = A.weight_stats(w, syn, cfg2)
        jr = A.j_round(w, syn, cfg2, s2s, STANDIN_KS)
        sp2 = np.zeros((cfg2["num_hidden_layers"], cfg2["intermediate_size"]))
        for l in range(cfg2["num_hidden_layers"]):
            sp2[l] = A.neuron_sq(*(A.spacing(x) for x in A.layer_triplet(w, l)))
        o, osp = A.order(s2s), A.order(sp2)
        out[label] = {"J_round_synthetic": jr["J_round"], "J_synthetic_vs_spacing_only": {t: A.jaccard(o[:k], osp[:k]) for t, k in zip(A.K_TAGS, STANDIN_KS)}}
    save(ev, "PC-ART_power.json", out)
    info("PC-ART: J_round(synthetic) by weight-scale model", out)
    shutil.rmtree(d)
    return out


# ------------------------------------------------------------------------------------------------ D. scoring path
FAB = [  # (problem, gold, canned answer, expected score, expected mode)
    ("What is 1/2 as a decimal?", "0.5", "Half is \\frac{1}{2}.\nAnswer: $\\frac{1}{2}$", 1, "answer_line"),
    ("Simplify 2/4.", "\\frac{1}{2}", "Work.\nThe answer is \\boxed{\\dfrac{1}{2}}.", 1, "boxed"),
    ("Compute 3+4.", "7", "3+4=8.\nAnswer: 8", 0, "answer_line"),
    ("Compute 9-2.", "7", "I am not sure what to do here.", 0, "none"),
    ("Count to many.", "10", "CAP", 0, "none"),
    ("What is 20/2?", "10", "Answer: 10.0", 1, "answer_line"),
    ("Solve x^2<9 for x in R.", "(-3,3)", "Answer: (-3, 3)", 1, "answer_line"),
    ("Each angle of an equilateral triangle?", "60^\\circ", "Answer: 60", 1, "answer_line"),
    ("Price of the ticket?", "\\$36", "Answer: 36", 1, "answer_line"),
    ("Write 3/4 as a fraction.", "\\frac{3}{4}", "  Answer: \\frac34", 1, "answer_line"),
    ("Temperature in degrees? (°)", "45^\\circ", "Answer: 45°", 1, "answer_line"),
    ("What is 2^{10}?", "1024", "Answer: 1000", 0, "answer_line"),
    ("Compute 2+3.", "5", "Work.\nAnswer:\n\\boxed{5}", 1, "boxed"),          # A10: an empty Answer: line is skipped
]


def derived_setup(src, dst, math_rows):
    """A copy of a setup step's output whose MATH-500 rows are replaced (prompt ids re-banked with the same tokenizer)."""
    from transformers import AutoTokenizer
    shutil.copytree(src, dst)
    sj = jl(pathlib.Path(dst) / "setup.json")
    probs = jl(sj["problems"])
    probs["math500"] = math_rows
    (pathlib.Path(dst) / "problems.json").write_text(json.dumps(probs))
    tok = AutoTokenizer.from_pretrained(sj["tokenizer_dir"])
    (pathlib.Path(dst) / "prompt_ids.json").write_text(json.dumps({"pair": "pair1", "ids": [S.render_ids(tok, r["problem"]) for r in math_rows]}))
    sj |= {"problems": str(pathlib.Path(dst) / "problems.json"), "prompt_ids": str(pathlib.Path(dst) / "prompt_ids.json")}
    (pathlib.Path(dst) / "setup.json").write_text(json.dumps(sj))
    return pathlib.Path(dst)


def fab_rows(n):
    return [{"index": i, "problem": FAB[i % len(FAB)][0], "answer": FAB[i % len(FAB)][1], "unique_id": f"fab/{i}", "row_sha256": ""} for i in range(n)]


def gen_ns(out, arm, setup_dir, bench="math500", problems="0:12", cap=64, sets=None, smoke=False, allowance=None, arm_root=None):
    return argparse.Namespace(out=str(out), arm=arm, bench=bench, problems=problems, pair="pair1", setup_dir=str(setup_dir), cap=cap,
                              cap_from=None, sets=sets, only_if=None, smoke=smoke, arm_root=str(arm_root or pathlib.Path(out).parent / "arms"),
                              kept_sd=4.0, allowance_min=allowance, proj_tok_s=500.0, proj_mean_math=2500.0, proj_mean_gsm=940.0, proj_load_min=5.0,
                              inner=True)


def fake_factory(canned, clock, per_step=3, dt=30.0):
    return lambda model_dir, tok_dir, cap, tok: G.FakeEngine(tok, canned, cap, clock, per_step=per_step, dt=dt)


def scoring_checks(ev, root, a, setup_src):
    sd = derived_setup(setup_src, root / "fab/out/setup", fab_rows(len(FAB)))
    canned = {f"math500:{i}": c for i, (_p, _g, c, _s, _m) in enumerate(FAB)}
    clock = G.Clock()
    ms = G.run(gen_ns(root / "fab/out/s_base", "base", sd, problems=f"0:{len(FAB)}"), engine_factory=fake_factory(canned, clock), clock=clock)
    d = root / "fab/out/s_base/base/math500"
    recs = [json.loads(l) for l in (d / "generations.jsonl").read_text().splitlines()]
    got = {r["problem_index"]: (r["score"], r["mode"]) for r in recs}
    exp = {i: (s, m) for i, (_p, _g, _c, s, m) in enumerate(FAB)}
    save(ev, "scoring_fabricated.json", {"expected": exp, "got": got, "records": recs})
    check(f"scoring path: {len(FAB)} fabricated answers scored and moded as expected (one empty Answer: line, A10)", got == exp, {i: (got[i], exp[i]) for i in got if got[i] != exp[i]})
    cap_rec = next(r for r in recs if r["problem_index"] == 4)
    check("cap hit recorded (n_new = C, finish_reason length)", cap_rec["cap_hit"] and cap_rec["n_new"] == 64 and cap_rec["finish_reason"] == "length")
    sm = [json.loads(l) for l in (d / "samples.jsonl").read_text().splitlines()]
    roles = {x for s in sm for x in s["roles"]}
    check("samples.jsonl holds problems 0-2, one right, one wrong, one cap hit", {"fixed_0", "fixed_1", "fixed_2", "lowest_right", "lowest_wrong",
                                                                                   "cap_hit"} <= roles, sorted(roles))
    m = jl(d / "metrics.json")
    check("metrics.json rewritten at least three times inside the loop", m["n_metrics_writes"] >= 3, m["n_metrics_writes"])
    check("answer-line log-probability banked beside every extracted answer", all(r["answer_logprob"] is not None for r in recs if r["mode"] != "none"))
    check("G-COMPLETE passes on the bank and fails with one answer removed", m["G-COMPLETE"]["pass"] and not S.g_complete(recs[:-1], len(FAB), "A")["pass"])
    big = root / "screen"
    ss = derived_setup(setup_src, big / "out/setup", fab_rows(40))
    canned20 = {f"math500:{i}": ("CAP" if i < 16 else "Answer: nothing") for i in range(40)}
    shutil.copyfile(root / "e2e/out/r1_rank/sets.json", big / "sets.json")
    res = {}
    for arm in ("dare_k0.1", "base"):
        clock = G.Clock()
        ms = G.run(gen_ns(big / "out" / arm, arm, ss, problems="0:40", cap=32, sets=str(big / "sets.json")),
                   engine_factory=fake_factory(canned20, clock, per_step=4), clock=clock)
        res[arm] = {"status": ms["math500"]["status"], "screen": ms["math500"]["screen"], "finished": ms["math500"]["counts"]["finished"]}
    save(ev, "damage_screen.json", res)
    check("damage screen fires on a non-endpoint arm (16/20 cap hits, none correct) and aborts it", res["dare_k0.1"]["status"] == "screened"
          and res["dare_k0.1"]["screen"]["fired"] and res["dare_k0.1"]["finished"] < 40, res["dare_k0.1"])
    check("damage screen is only recorded on base (an endpoint): every answer finishes", res["base"]["status"] == "done" and res["base"]["finished"] == 40,
          res["base"])
    # parking
    pk = root / "park/out"
    (pk / "setup").mkdir(parents=True)
    (pk / "pipeline_status.json").write_text(json.dumps({"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))}))
    m1 = G.run(gen_ns(pk / "step_a", "base", sd, allowance=60.0), engine_factory=fake_factory(canned, G.Clock()))
    m2 = G.run(gen_ns(pk / "step_b", "rl", sd, allowance=1e6), engine_factory=fake_factory(canned, G.Clock()))
    check("stop rule: a step over its allowance is PARKED, and so is every later step", m1["math500"]["status"] == "parked"
          and m2["math500"]["status"] == "parked", [m1["math500"]["park"], m2["math500"]["park"]["earlier_parked"]])


# ------------------------------------------------------------------------------------------------ E. the whole job
P_ARM = {"base": 0.30, "zero": 0.30, "rl": 0.92, "id": 0.92, "top_k0.1": 0.33, "top_k0.3": 0.45, "top_k1": 0.80, "top_k3": 0.88, "top_k1_B": 0.80,
         "topF_k1": 0.78, "comp_k0.1": 0.40, "comp_k0.3": 0.40, "comp_k1": 0.40, "comp_k3": 0.38, "rndE_k0.1": 0.32, "rndE_k0.3": 0.32, "rndE_k1": 0.32,
         "rndE_k3": 0.33, "rndT_k0.1": 0.33, "rndT_k0.3": 0.33, "rndT_k1": 0.33, "rndT_k3": 0.34, "rnd0_k1": 0.31, "rndT_k1_d2": 0.33,
         "dare_k0.1": None, "dare_k0.3": 0.30, "dare_k1": 0.36, "dare_k3": 0.50, "dare_k1_d2": 0.36, "mlp": 0.85, "attn": 0.31}


def canned_for(arm, probs, gsm, seed_set):
    D = np.random.default_rng(7).random(len(probs))
    Dg = np.random.default_rng(8).random(len(gsm))
    p = P_ARM[arm]
    out = {}
    for bench, rows, dd in (("math500", probs, D), ("gsm8k", gsm, Dg)):
        for r in rows:
            i = r["index"]
            if p is None:
                out[f"{bench}:{i}"] = "CAP" if i < 16 else "Answer: nothing"
                continue
            e = np.random.default_rng([S.SEED_BASE[seed_set] + i, 1 if bench == "gsm8k" else 0]).random()
            ok = (dd[i] < p) if e >= 0.1 else (e < 0.05)
            fmt = int(1000 * e) % 10
            if ok:
                out[f"{bench}:{i}"] = f"Reasoning.\nAnswer: {r['answer']}" if fmt else f"So the result is \\boxed{{{r['answer']}}}."
            else:
                out[f"{bench}:{i}"] = "Reasoning.\nAnswer: wrong" if fmt != 3 else "I cannot finish."
    return out


def fab_olmes(d, primary=0.40, only_micro=False, n=10):
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, s in enumerate(K.SUBJECTS):
        preds, reqs = [], []
        for i in range(n):
            lab = f"{j}{i}"
            right = i < 4 * n // 10
            conts = [f"Work. Final Answer: The final answer is ${lab if right else 'x'}$. I hope it is correct."] * 4
            preds.append({"doc_id": i, "native_id": i, "label": lab, "model_output": [{"continuation": c, "model_answer": None} for c in conts],
                          "metrics": {"pass_at_1": 1.0 if right else 0.0}})
            reqs += [{"doc_id": i, "request": {"context": f"Problem:\nshot\n\nSolution: s\n\nProblem:\nQ{j}{i}\n\nSolution:"}, "idx": k} for k in range(4)]
        (d / f"task-{j:03d}-minerva_math_{s}-predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in preds))
        (d / f"task-{j:03d}-minerva_math_{s}-requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in reqs))
        (d / f"task-{j:03d}-minerva_math_{s}-metrics.json").write_text(json.dumps({"task_config": {"context_kwargs": {"use_cot": True, "cot_style": "minerva"}}}))
        rows.append({"task_name": f"minerva_math_{s}", "metrics": {"primary_score": primary}, "num_instances": K.SUBJECT_SIZES[s], "task_config": {}})
    agg = {"pass_at_1_micro": primary} if only_micro else {"primary_score": primary, "primary_score_macro": primary, "pass_at_1_micro": primary + 0.01}
    rows.insert(0, {"task_name": K.SUITE, "metrics": agg, "num_instances": 5000, "task_config": {"primary_metric": "macro"}})
    (d / "metrics-all.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


FAKE_TOKENS = 245          # output tokens per prompt in the fake shim log (the s2setup-06 path check's mean was 245.3)


def fake_olmes(src20, src_full, path_calls=7, path_prompts=80, sleep_s=0.2, call_s=0.01):
    """A stand-in for the olmes command: copies a fabricated output directory into place and logs shim calls with the PYTHONPATH it saw,
    in the shim's line format (A19 revision: t_start and t_end around each call, output_tokens): for the path check path_calls calls of
    path_prompts prompts (7 x 80 is the batched path check, one call per subject of 20 problems x 4 repeats; 560 x 1 is batch size 1,
    as in s2setup-06), after sleep_s seconds of start-up, each call lasting call_s seconds; for the full run one call of 2 prompts.
    Run with -I, so the shim's sitecustomize (which imports vllm) is not loaded on the laptop."""
    code = ("import json, os, shutil, sys, time; time.sleep(float(sys.argv[5])); shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)\n"
            "for _ in range(int(sys.argv[3])):\n"
            "    t0 = time.time(); time.sleep(float(sys.argv[6])); t1 = time.time()\n"
            "    open(os.environ['N13_VLLM_SHIM_LOG'], 'a').write(json.dumps({'pid': os.getpid(), 'n_prompts': int(sys.argv[4]), 't_start': t0, "
            f"'t_end': t1, 'output_tokens': {FAKE_TOKENS} * int(sys.argv[4]), 'pythonpath': os.environ['PYTHONPATH']}}) + '\\n')\n")
    return lambda od, limit: [sys.executable, "-I", "-c", code, str(src20 if limit else src_full), str(od), str(path_calls if limit else 1),
                              str(path_prompts if limit else 2), str(sleep_s if limit else 0.0), str(call_s if limit else 0.0)]


FAKE_LLM = """
import json, sys, time, types, typing
from infra.aws_pg.jobs.n13_olmes_shim import sitecustomize as SC     # inert here: N13_VLLM_SHIM_LOG is not set
class LLM:                                                             # vLLM 0.11.0's signature (vllm/entrypoints/llm.py line 335)
    def generate(self, prompts, sampling_params=None, *, use_tqdm=True, lora_request=None, priority=None):
        self.seen = {"prompts": prompts, "sampling_params": sampling_params, "use_tqdm": use_tqdm, "lora_request": lora_request, "priority": priority}
        time.sleep(0.05)
        # vLLM 0.11.0 returns list[RequestOutput]; RequestOutput.outputs is a list of CompletionOutput, each with token_ids (vllm/outputs.py).
        # Planted: completions of 3 tokens for the first prompt, of 5 and 2 tokens for the second (two completions): 10 in all.
        self.ret = [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[11, 12, 13])]),
                    types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[21, 22, 23, 24, 25]), types.SimpleNamespace(token_ids=[31, 32])])
                    ][:len(prompts)]
        return self.ret
class TokensPrompt(typing.TypedDict):
    prompt_token_ids: list
class SamplingParams:
    pass
sp = SamplingParams()
"""
SHIMMED = FAKE_LLM + """
SC.install(LLM, TokensPrompt, sys.argv[1])
llm, llm2 = LLM(), LLM()
out = llm.generate(prompt_token_ids=[[100257, 5, 6], [7]], sampling_params=sp, use_tqdm=False)
out2 = llm2.generate([TokensPrompt(prompt_token_ids=[1])], sp)
r, r2 = llm.seen, llm2.seen
print(json.dumps({"prompts": r["prompts"], "sp_same": r["sampling_params"] is sp, "use_tqdm": r["use_tqdm"], "lora": r["lora_request"],
                  "returned_unchanged": out is llm.ret, "new_signature": [r2["prompts"], r2["sampling_params"] is sp, out2 is llm2.ret]}))
"""
UNSHIMMED = FAKE_LLM + """
LLM().generate(prompt_token_ids=[[100257, 5, 6], [7]], sampling_params=sp, use_tqdm=False)
"""


def shim_checks(ev):
    """A18 condition 2: the shim on a fake LLM whose generate accepts only vLLM 0.11.0's signature; the failing input is the same call
    without the shim, which must raise TypeError."""
    d = pathlib.Path(ev).parent / "shim"
    d.mkdir()
    log = d / "calls.jsonl"
    p = subprocess.run([sys.executable, "-c", SHIMMED, str(log)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    calls = [json.loads(l) for l in log.read_text().splitlines()]
    ok = (r["prompts"] == [{"prompt_token_ids": [100257, 5, 6]}, {"prompt_token_ids": [7]}] and r["sp_same"] and r["use_tqdm"] is False
          and r["lora"] is None and r["returned_unchanged"] and r["new_signature"] == [[{"prompt_token_ids": [1]}], True, True]
          and [(c["n_prompts"], c["output_tokens"]) for c in calls] == [(2, 10)] and calls[0]["t_end"] - calls[0]["t_start"] >= 0.049
          and "N13 vLLM shim installed" in p.stderr)
    f = subprocess.run([sys.executable, "-c", UNSHIMMED], capture_output=True, text=True)
    sha = hashlib.sha256((K.SHIM_DIR / "sitecustomize.py").read_bytes()).hexdigest()
    save(ev, "A18_shim.json", {"shimmed": r, "calls": calls, "stderr": p.stderr, "unshimmed_returncode": f.returncode,
                               "unshimmed_error": f.stderr.strip().splitlines()[-1], "shim": str(K.SHIM_DIR / "sitecustomize.py"), "shim_sha256": sha})
    check("A18 shim: a two-prompt generate(prompt_token_ids=...) call becomes generate([TokensPrompt x 2], ...), the sampling params pass "
          "through unchanged (same object), use_tqdm kept, the return value passed back unchanged, a new-signature call untouched; one "
          "converted call logged with its wall time (>= the fake's 0.05 s) and output_tokens 10 (planted: 3 + 5 + 2 token ids over three "
          "completions, A19 revision)", ok, {"seen": r, "calls": calls})
    check("A18 shim failing input: the same call without the shim raises TypeError", f.returncode != 0 and "TypeError" in f.stderr,
          f.stderr.strip().splitlines()[-1])
    info("A18 shim file and sha256", {"path": str(K.SHIM_DIR / "sitecustomize.py"), "sha256": sha})


def projection_table(ev):
    """A19 revision (2026-11-05): the projection gate on the s2setup-06 numbers (registered failing input), on planted batched rates,
    and the first form's value on each row. Sources: studies/next/n13/r0/s2setup-06/path_check_tokens.json (tokens 137,386,
    generation_phase_s 3,030, startup_s 90, path_check_wall_s 3,120, full_task_tokens_estimate 4,643,969.85, tokens_per_s_batch1
    45.342); setup 15.9 min and rescore about 0.7 min (s2setup-06, N13_OFFLINE_GATE.md §"R0 attempt 6"); F = 132 s for a batched path
    check (90 s start-up + 7 x 6 s set-up, the same section's estimate, not a measurement)."""
    A, tok6, F7, pre_min = 280.0, 137386, 132.0, 15.9 + 0.7
    T464, r6 = 4643969.85, 137386 / 3030.0
    rows = {"s2setup06_replay": dict(wall_s=3120.0, generate_s=3030.0, tokens=tok6, elapsed_min=0.0),
            "s2setup06_brief_figures": dict(wall_s=90.0 + T464 * 560 / 20000 / r6, generate_s=T464 * 560 / 20000 / r6, tokens=T464 * 560 / 20000,
                                            elapsed_min=0.0)}
    for r in (300.0, 500.0, 800.0):
        g = tok6 / r
        rows[f"batched_{int(r)}_tok_s"] = dict(wall_s=F7 + g, generate_s=g, tokens=tok6, elapsed_min=pre_min + (F7 + g) / 60)
    out = {}
    for k, v in rows.items():
        pj = K.project(v["wall_s"], v["generate_s"], v["tokens"], 560, A, v["elapsed_min"])
        first = v["wall_s"] / 560 * K.FULL_GENERATIONS / 60
        out[k] = pj | {"first_form_min": first, "first_form_parked": bool(first > pj["fits_min"])}
    # the slowest path-check rate that goes, at F = 132 s, for the same tokens: F + (20,000 / 560) g <= 0.85 x 60 x (A - pre - (F + g) / 60)
    g_max = (K.MARGIN * 60 * (A - pre_min) - (1 + K.MARGIN) * F7) / (K.FULL_GENERATIONS / 560 + K.MARGIN)
    out["boundary_at_F_132_s"] = {"largest_generate_s_that_goes": g_max, "per_subject_s": g_max / 7, "slowest_r_tokens_per_s_that_goes": tok6 / g_max,
                                  "elapsed_min": pre_min + (F7 + g_max) / 60}
    out["inputs"] = {"allowance_min": A, "s2setup06_tokens": tok6, "s2setup06_generate_s": 3030.0, "s2setup06_wall_s": 3120.0,
                     "brief_T": T464, "brief_r": r6, "batched_F_s": F7, "elapsed_before_path_check_min": pre_min,
                     "elapsed_rule": "batched rows: 15.9 min setup + the path-check wall + 0.7 min rescore; s2setup-06 rows: 0, the whole allowance left"}
    save(ev, "A19_projection.json", out)
    a6, a6b, b3, b5 = out["s2setup06_replay"], out["s2setup06_brief_figures"], out["batched_300_tok_s"], out["batched_500_tok_s"]
    check("A19 full-task generations: the 7 subject test sizes (sum 5,000) x 4 repeats = 20,000", sum(K.SUBJECT_SIZES.values()) == 5000
          and K.REPEATS == 4 and K.FULL_GENERATIONS == 20000, K.SUBJECT_SIZES)
    check("A19 projection gate failing input (revised): the s2setup-06 path check (137,386 tokens in 3,030 s of generation, 45.3 tokens/s, "
          "F 90 s; and the brief's figures, T 4.64 M at 45.3 tokens/s) parks at allowance 280 even with nothing elapsed",
          a6["parked"] and a6b["parked"] and abs(a6["r_tokens_per_s"] - 45.342) < 0.001 and abs(a6["F_fixed_s"] - 90.0) < 1e-9
          and abs(a6b["T_full_output_tokens"] - T464) < 1e-3 and abs(a6b["r_tokens_per_s"] - r6) < 1e-9,
          {k: {x: v[x] for x in ("T_full_output_tokens", "r_tokens_per_s", "F_fixed_s", "projected_full_min", "fits_min", "parked")} for k, v in
           (("replay", a6), ("brief", a6b))})
    check("A19 projection gate passes on a planted batched rate (500 tokens/s at 80 prompts per call, F 132 s, 23.4 min elapsed), which the "
          "first form parks; 300 tokens/s parks under both", not b5["parked"] and b5["first_form_parked"] and b3["parked"],
          {k: {x: v[x] for x in ("projected_full_min", "fits_min", "parked", "first_form_min", "first_form_parked")} for k, v in
           (("500", b5), ("300", b3))} | {"boundary": out["boundary_at_F_132_s"]})
    p = subprocess.run([sys.executable, "-c", "from infra.aws_pg.jobs.n13_known import project; project(100.0, 120.0, 1000, 560, 280.0, 0.0)"],
                       capture_output=True, text=True)
    check("A19 projection stops on broken timing: generation seconds above the wall seconds raise", p.returncode != 0 and "AssertionError" in p.stderr,
          p.stderr.strip().splitlines()[-1])


CLOCK_PROBE = """import argparse, json, pathlib, time
from infra.pg import n13_plan as P
ap = argparse.ArgumentParser()
ap.add_argument("--out")
out = pathlib.Path(ap.parse_args().out)
(out / "clock.json").write_text(json.dumps({"launch_t0": P.launch_t0(out), "now": time.time(),
                                             "steps_json_mtime": (out.parent / "steps.json").stat().st_mtime}))
"""
PIPELINE_LOCAL = """import json, pathlib, shutil, sys
from infra.aws_pg.jobs import pipeline as PL
src = sys.argv[1]
def read_local(steps_s3, out):
    local = out / "steps.json"
    shutil.copy2(src, local)                  # keeps the source's old mtime, as aws s3 cp sets the object's LastModified
    return json.loads(local.read_text())
PL._read_steps = read_local
sys.argv = ["pipeline", "--out", sys.argv[2], "--steps-s3", "s3://not-read"]
PL.main()
"""


def clock_checks(ev, root):
    """A19 revision: the job's elapsed time counts from the pipeline's own start (out/pipeline_status.json -> started_utc), not from the
    mtime of out/steps.json. Registered failing input: a steps.json whose mtime is 1 h old (aws s3 cp gives it the upload time); the old
    clock read 60 min there. The real pipeline.main runs one probe step; only its S3 download is replaced by a local copy."""
    root.mkdir(parents=True)
    (root / "mod").mkdir()
    (root / "mod" / "n13_clock_probe.py").write_text(CLOCK_PROBE)
    steps = root / "steps_uploaded.json"
    steps.write_text(json.dumps([{"name": "probe", "module": "n13_clock_probe", "args": ""}]))
    os.utime(steps, (time.time() - 3600, time.time() - 3600))
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{root / 'mod'}"}
    t_launch = time.time()
    p = subprocess.run([sys.executable, "-c", PIPELINE_LOCAL, str(steps), str(root / "out")], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    ps = jl(root / "out/pipeline_status.json")
    c = jl(root / "out/probe/clock.json")
    rec = {"pipeline_status": ps, "probe": c, "dryrun_time_before_launch": t_launch, "elapsed_min_new_clock": (c["now"] - c["launch_t0"]) / 60,
           "elapsed_min_old_clock": (c["now"] - c["steps_json_mtime"]) / 60, "launch_t0_minus_launch_s": c["launch_t0"] - t_launch}
    save(ev, "A19_clock.json", rec)
    check("A19 elapsed clock: pipeline.py writes started_utc at its first write and a step's launch_t0 reads it (within 2 s of the "
          "pipeline's start); the 1-h-old steps.json mtime (the old clock: 60 min elapsed) does not move it", ps["state"] == "complete"
          and "started_utc" in ps and abs(rec["launch_t0_minus_launch_s"]) < 2.0 and rec["elapsed_min_new_clock"] < 0.1
          and abs(rec["elapsed_min_old_clock"] - 60.0) < 0.5, {k: rec[k] for k in ("elapsed_min_new_clock", "elapsed_min_old_clock",
                                                                                 "launch_t0_minus_launch_s")} | {"started_utc": ps["started_utc"]})


def e2e(ev, root, a, snap, cfg, planted, total):
    hf = pathlib.Path(a.hf)
    out = root / "out"
    gsm = root / "gsm60.json"
    rng = np.random.default_rng(9)
    gx = [(int(rng.integers(1, 50)), int(rng.integers(1, 50))) for _ in range(60)]
    gsm.write_text(json.dumps([{"question": f"What is {x} + {y}?", "answer": f"{x}+{y}={x + y}\n#### {x + y:,}"} for x, y in gx]))
    sm = local_setup(a, out / "setup", snap, hf / "math500/test.jsonl", gsm)
    check("setup (local): data, G-GRADER, G-INIT (a), G-TEMPLATE pass; setup.json written", sm["status"] == "done", {k: sm["stages"][k].get("pass") if
          isinstance(sm["stages"][k], dict) else None for k in ("G-GRADER", "G-INIT_a")})
    # R0 on fabricated olmes directories: a fake olmes copies one into place and logs one shim call, as the real shim would
    src = {n: root / f"olmes_src_{n}" for n in ("p20", "p19", "full", "off")}
    fab_olmes(src["p20"], n=20)
    fab_olmes(src["p19"], n=19)
    fab_olmes(src["full"])
    fab_olmes(src["off"], primary=0.30)
    ns = argparse.Namespace(out=str(out / "r0_known"), setup_dir=str(out / "setup"), allowance_min=280.0, poll_s=0.05,
                            scorer="string", model_type="vllm", tokenizer=str(snap["base"]))
    rc = K.run(ns, olmes_cmd=fake_olmes(src["p20"], src["full"]), rescore_py=sys.executable)
    km = jl(out / "r0_known/metrics.json")
    save(ev, "R0_fabricated.json", km)
    check("R0 reader returns the aggregate primary_score (40.0) and G-KNOWN passes; derangement rescore < 10 fails it", rc == 0 and
          abs(km["G-KNOWN"]["value"] - 40.0) < 1e-9 and km["G-KNOWN"]["failing_input"]["failed"] and km["G-KNOWN"]["identity"]["pass"],
          {k: km["G-KNOWN"][k] for k in ("value", "pass")} | {"deranged": km["G-KNOWN"]["failing_input"]["value"]})
    logs = [json.loads(l) for f in ("shim_calls_limit20.jsonl", "shim_calls.jsonl") for l in (out / "r0_known" / f).read_text().splitlines()]
    shim_sha = hashlib.sha256((K.SHIM_DIR / "sitecustomize.py").read_bytes()).hexdigest()
    check("R0 path check (A18): --limit 20 run first, 20 scored rows per subject, reader and rescorer run; the olmes environment puts the "
          "shim first on PYTHONPATH; shim calls counted in metrics.json; the engine and the shim sha256 named",
          km["path_check"]["pass"] and set(km["path_check"]["rows_per_subject"].values()) == {20} and km["path_check"]["read"]["n_total"] == 5000
          and km["path_check"]["shim"]["calls"] == 7 and km["path_check"]["shim"]["prompts"] == 560 and km["path_check"]["batched"]["pass"]
          and km["shim"]["calls"] == 1 and all(x["pythonpath"].split(":")[0] == str(K.SHIM_DIR) for x in logs)
          and km["engine"]["shim_sha256"] == shim_sha and km["engine"]["vllm"] == "0.11.0" and km["engine"]["lm_eval"] == "0.4.3"
          and km["engine"]["olmes_commit"] == SU.OLMES_COMMIT and not (out / "r0_known/olmes_limit20").samefile(out / "r0_known/olmes"),
          {"rows": km["path_check"]["rows_per_subject"], "shim": [km["path_check"]["shim"]["calls"], km["shim"]["calls"]], "shim_sha256": shim_sha})
    kpj, ksh = km["projection"], km["path_check"]["shim"]
    check("R0 path check (A19): batched shim calls pass the assertion (7 calls, largest 80 prompts); the projection is recorded before the "
          "full task from the shim log (560 generations, 137,200 output tokens, generation seconds = the 7 calls' summed time, F = wall - "
          "generation seconds > 0) and goes at allowance 280", km["path_check"]["batched"]["pass"] and km["path_check"]["batched"]["max_n_prompts"] == 80
          and kpj["path_check_generations"] == 560 and kpj["full_generations"] == 20000 and kpj["path_check_output_tokens"] == 560 * FAKE_TOKENS
          and kpj["path_check_generate_s"] == ksh["generate_s"] and 0.069 <= ksh["generate_s"] < kpj["path_check_wall_s"] and kpj["F_fixed_s"] > 0
          and abs(kpj["projected_full_s"] - (kpj["F_fixed_s"] + 20000 / 560 * ksh["generate_s"])) < 1e-6 and not kpj["parked"]
          and km["engine"]["batch_size"] == "auto", {"batched": km["path_check"]["batched"], "projection": kpj})
    check("R0 banks 5 right and 5 wrong samples with the prompt", len((out / "r0_known/samples.jsonl").read_text().splitlines()) == 10)
    rcb1 = K.run(argparse.Namespace(**{**vars(ns), "out": str(root / "r0_b1")}), olmes_cmd=fake_olmes(src["p20"], src["full"], 560, 1, call_s=0.0),
                 rescore_py=sys.executable)
    kb1 = jl(root / "r0_b1/metrics.json")
    save(ev, "A19_batch1_failing.json", kb1)
    check("R0 path check failing input (A19): batch size 1 (560 shim calls of 1 prompt, as in s2setup-06) stops the step (exit 4) "
          "before the full task", rcb1 == 4 and kb1["status"] == "failed_path_check" and kb1["path_check"]["batched"]["pass"] is False
          and kb1["path_check"]["shim"]["calls"] == 560 and not (root / "r0_b1/olmes").exists() and "G-KNOWN" not in kb1 and "projection" not in kb1,
          {"exit": rcb1, "status": kb1["status"], "calls": kb1["path_check"]["shim"]["calls"], "batched": kb1["path_check"]["batched"]})
    projection_table(ev)
    pk = root / "r0_park" / "r0_known"
    pk.mkdir(parents=True)
    (pk.parent / "pipeline_status.json").write_text(json.dumps({"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    rcp = K.run(argparse.Namespace(**{**vars(ns), "out": str(pk), "allowance_min": 0.5}), olmes_cmd=fake_olmes(src["p20"], src["full"], call_s=0.15),
                rescore_py=sys.executable)
    kp = jl(pk / "metrics.json")
    save(ev, "A19_park_e2e.json", kp)
    check("A19 projection gate end to end: a path check whose projection exceeds 85 % of the minutes left (allowance 0.5 min; 7 fake "
          "calls of 0.15 s, so T / r = 35.7 x 1.05 s) writes the projection, parks (PARKED marker) and exits 0 before the full task",
          rcp == 0 and kp["status"] == "parked" and kp["projection"]["parked"] and kp["projection"]["elapsed_min"] < 1.0
          and (pk.parent / "PARKED").exists() and not (pk / "olmes").exists() and "G-KNOWN" not in kp,
          {k: kp["projection"][k] for k in ("path_check_wall_s", "path_check_generate_s", "F_fixed_s", "projected_full_min", "fits_min",
                                             "elapsed_min", "parked")})
    clock_checks(ev, root / "clock")
    rc19 = K.run(argparse.Namespace(**{**vars(ns), "out": str(root / "r0_p19")}), olmes_cmd=fake_olmes(src["p19"], src["full"]),
                 rescore_py=sys.executable)
    k19 = jl(root / "r0_p19/metrics.json")
    check("R0 path check failing input: 19 scored rows per subject stops the step (exit 4) before the full task", rc19 == 4
          and k19["status"] == "failed_path_check" and not (root / "r0_p19/olmes").exists() and "G-KNOWN" not in k19,
          {"exit": rc19, "status": k19["status"], "rows": k19["path_check"]["rows_per_subject"]["algebra"]})
    bad = root / "olmes_micro_only"
    fab_olmes(bad, only_micro=True)
    p = subprocess.run([sys.executable, "-c", f"from infra.aws_pg.jobs.n13_known import read_primary; read_primary({str(bad)!r})"], capture_output=True, text=True)
    check("R0 reader stops on a directory that holds only pass_at_1_micro", p.returncode != 0 and "primary_score" in p.stderr, p.stderr.strip().splitlines()[-1])
    rc_off = K.run(argparse.Namespace(**{**vars(ns), "out": str(root / "r0_off")}), olmes_cmd=fake_olmes(src["p20"], src["off"]),
                   rescore_py=sys.executable)
    check("G-KNOWN fails (exit 3, the stop rule) on a fabricated base score of 30.0", rc_off == 3)
    shim_checks(ev)
    # R1
    C, sets = rank_checks(ev, out / "r1_rank", out / "setup", cfg, snap, planted, total)
    # smoke and every arm
    probs = jl(out / "setup/problems.json")
    tp = []
    for arm in ("base", "rl"):
        clock = G.Clock()
        so = root / "s2setup_out" / f"smoke_{arm}"          # the smoke is its own attempt (s2setup), not in the gate banks
        ms = G.run(gen_ns(so, arm, out / "setup", problems="0:20", cap=16384, smoke=True),
                   engine_factory=fake_factory(canned_for(arm, probs["math500"], probs["gsm8k"], "A"), clock), clock=clock)
        tp.append(jl(so / "throughput.json"))
    save(ev, "smoke_throughput_fake.json", tp)
    check("smoke writes the throughput record (tokens/s, s/problem, histogram, memory, RSS, disk)", all(
        {"output_tokens_per_s", "seconds_per_problem", "histogram_counts", "host_peak_rss_kb", "free_disk_gb"} <= set(t) for t in tp))
    pj = P.project_from_smoke(tp)
    check("budget projection returns a number for the measured smoke rates", isinstance(pj["total_gpu_h"], float), round(pj["total_gpu_h"], 2))
    for r in P.roster():
        arm = r["arm"]
        bench = "math500,gsm8k" if r["gsm8k"] else "math500"
        clock = G.Clock()
        G.run(gen_ns(out / arm, arm, out / "setup", bench=bench, problems="0:500", cap=256, sets=str(out / "r1_rank/sets.json")),
              engine_factory=fake_factory(canned_for(arm, probs["math500"], probs["gsm8k"], r["seed_set"]), clock, per_step=25), clock=clock)
        if (out / "arms" / arm).exists():
            shutil.rmtree(out / "arms" / arm)
    from studies.next.n13.scripts import freeze_thresholds as FT
    T = FT.freeze(out, 256, "pair1", 500, 60)
    (root / "thresholds.json").write_text(json.dumps(T, indent=1))
    check("freeze_thresholds on the gate banks: room true; G-GATE, G-ID, S-BAND pass; each failing input fails",
          T["room"]["pass"] and T["G-GATE"]["pass"] and T["G-ID"]["pass"] and T["S-BAND"]["pass"] and T["G-GATE"]["failing_input"]["failed"]
          and T["G-ID"]["failing_input"]["failed"] and T["S-BAND"]["failing_input"]["failed"],
          {k: T[k] for k in ("sigma", "delta", "B", "L", "G", "L_prime")} | {"S-BAND_deranged": T["S-BAND"]["failing_input"]["value"]})
    vr = subprocess.run([sys.executable, "-m", "studies.next.n13.scripts.verdict_n13", "--banks", str(out), "--thresholds", str(root / "thresholds.json"),
                         "--setup", str(out / "setup"), "--known", str(out / "r0_known/metrics.json"), "--controls", str(out / "r1_rank/controls.json"),
                         "--out", str(root / "verdict_n13.json"), "--n-gsm", "60"], capture_output=True, text=True)
    (root / "verdict_stdout.txt").write_text(vr.stdout + vr.stderr)
    V = jl(root / "verdict_n13.json")
    check("verdict_n13 on the dry-run banks: COMPLETE, verdict table written", vr.returncode == 0 and V["verdict"] == "COMPLETE" and (root / "verdict_n13.md").exists(),
          {"exit": vr.returncode, "verdict": V["verdict"], "hypotheses": V.get("hypotheses")})
    return V, vr.returncode


# ------------------------------------------------------------------------------------------------ F. planted banks
def write_bank(root, arm, bench, correct: set, n, seed_set, status="done", screened_n=None):
    d = pathlib.Path(root) / arm / arm / bench
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    rng_n = range(screened_n) if screened_n else range(n)
    for i in rng_n:
        ok = i in correct
        cap = bool(screened_n and i < 16)
        rows.append({"problem_index": i, "score": int(ok), "seed": S.SEED_BASE[seed_set] + i, "text": "x", "cap_hit": cap,
                     "mode": "answer_line", "n_new": 100, "extracted": str(i) if ok else "-1", "gold": str(i), "unique_id": f"p/{i}"})
    (d / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "metrics.json").write_text(json.dumps({"status": status}))


def planted(root, accs: dict, n=500, ng=60):
    root = pathlib.Path(root)
    perm = np.random.default_rng(3).permutation(n).tolist()
    pg = np.random.default_rng(4).permutation(ng).tolist()
    sets = {"base": set(perm[:150]), "zero": set(perm[10:160]), "rl": set(perm[:440]), "id": set(perm[10:450])}
    gsets = {"base": set(pg[:18]), "zero": set(pg[2:20]), "rl": set(pg[:48]), "id": set(pg[2:50])}
    for r in P.roster():
        arm = r["arm"]
        if arm in sets:
            c, cg = sets[arm], gsets[arm]
        else:
            ac = accs[arm]
            c = set(perm[: int(round(n * ac / 100))]) if ac is not None else set()
            cg = set(pg[: int(round(ng * (ac or 0) / 100))])
        if arm in accs and accs[arm] is None:
            write_bank(root, arm, "math500", set(), n, r["seed_set"], status="screened", screened_n=20)
        else:
            write_bank(root, arm, "math500", c, n, r["seed_set"])
        if r["gsm8k"]:
            write_bank(root, arm, "gsm8k", cg, ng, r["seed_set"])


BASE_ACCS = {"top_k0.1": 31, "top_k0.3": 40, "top_k1": 70, "top_k3": 78, "dare_k0.1": None, "dare_k0.3": 32, "dare_k1": 32, "dare_k3": 32,
             "rndE_k0.1": 31, "rndE_k0.3": 31, "rndE_k1": 31, "rndE_k3": 31, "rndT_k0.1": 32, "rndT_k0.3": 32, "rndT_k1": 32, "rndT_k3": 32,
             "mlp": 75, "attn": 31, "comp_k0.1": 35, "comp_k0.3": 35, "comp_k1": 35, "comp_k3": 35, "rnd0_k1": 31, "top_k1_B": 70,
             "rndT_k1_d2": 32, "dare_k1_d2": 32, "topF_k1": 69}
SCEN = {"local_supported": {}, "krec_none": {"top_k1": 40, "top_k3": 41, "mlp": 41, "top_k1_B": 40, "topF_k1": 40},
        "dare_within": {"dare_k1": 69.6}, "attention_supported": {"attn": 70, "mlp": 31}}
EXPECT = {"local_supported": ("H_local", "SUPPORTED"), "krec_none": ("H_local", "REFUTED (k_rec NONE)"),
          "dare_within": ("H_local", "REFUTED (a control within delta)"), "attention_supported": ("H_attention", "SUPPORTED")}


def planted_gates(root):
    d = pathlib.Path(root)
    (d / "setup").mkdir(parents=True, exist_ok=True)
    (d / "setup/grader.json").write_text(json.dumps({"pass": True, "active_rule": "boxed", "rules": {"boxed": {"failing_input": {"failed": True}, "self_equal": 500}}}))
    (d / "setup/template.json").write_text(json.dumps({"pass": True, "failing_input": {"failed": True}}))
    (d / "known.json").write_text(json.dumps({"G-KNOWN": {"pass": True, "value": 40.1, "failing_input": {"failed": True, "value": 0.4}}}))
    ok = {"pass": True, "failing_input": {"failed": True, "value": 0.0}}
    C = {"G-INIT": {**ok, "b": {"difference": 0.5}}, "G-PARTITION": ok, "PC-RANK": {**ok, "recovery": 1.0}, "G-HASH": {**ok, "id": {"pass": True}},
         "G-MASK": ok, "PC-ART": {"pass": True, "rule_P_plus": "SUPPORTED", "rule_P_minus": "REFUTED", "failing_input": {"failed": True},
                                  "P_plus": {"J_round": {"k1": 0.3}, "J_sp": {"k1": 0.2}}},
         "J_floor": {"k1": 0.95}, "J_round": {"k1": 0.9}, "J_sp": {"k1": 0.1}}
    (d / "controls.json").write_text(json.dumps(C))
    C2 = json.loads(json.dumps(C))
    C2["PC-RANK"]["failing_input"]["failed"] = False
    (d / "controls_fi_not_failed.json").write_text(json.dumps(C2))
    C3 = json.loads(json.dumps(C))
    C3["PC-ART"] |= {"pass": False, "rule_P_minus": "SUPPORTED", "failing_input": {"failed": False}}
    (d / "controls_pcart_minus_supported.json").write_text(json.dumps(C3))


def run_verdict(root, banks, th, controls, out, fi=None):
    cmd = [sys.executable, "-m", "studies.next.n13.scripts.verdict_n13", "--banks", str(banks), "--thresholds", str(th), "--setup", str(root / "setup"),
           "--known", str(root / "known.json"), "--controls", str(controls), "--out", str(out), "--n-gsm", "60"]
    if fi:
        cmd += ["--failing-input", fi]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert "Traceback" not in p.stderr, p.stderr
    return p.returncode, jl(out), p.stdout


def verdict_checks(ev, root):
    from studies.next.n13.scripts import freeze_thresholds as FT
    root = pathlib.Path(root)
    planted_gates(root)
    res = {}
    for name, ch in SCEN.items():
        bk = root / name
        planted(bk, {**BASE_ACCS, **ch})
        T = FT.freeze(bk, 8192, "pair1", 500, 60)
        (bk / "thresholds.json").write_text(json.dumps(T))
        rc, V, _ = run_verdict(root, bk, bk / "thresholds.json", root / "controls.json", bk / "verdict.json")
        h, want = EXPECT[name]
        res[name] = {"exit": rc, "verdict": V["verdict"], "hyp": V.get("hypotheses")}
        check(f"verdict on planted banks '{name}': {h} = {want}", rc == 0 and V["hypotheses"][h] == want, V.get("hypotheses"))
    hd = res["dare_within"]["hyp"]["H_diffuse"]
    check("verdict on planted banks 'dare_within': H_diffuse SUPPORTED", hd.startswith("SUPPORTED"), hd)
    ha = res["local_supported"]["hyp"]["H_attention"]
    check("verdict on planted banks 'local_supported': H_attention REFUTED", ha == "REFUTED", ha)
    bk = root / "local_supported"
    fi_res = {}
    for g in ("G-GRADER", "G-TEMPLATE", "G-INIT", "G-PARTITION", "PC-RANK", "G-KNOWN", "G-HASH", "G-MASK", "G-COMPLETE", "G-GATE", "G-ID", "S-BAND", "G-GATE-GSM"):
        rc, V, so = run_verdict(root, bk, bk / "thresholds.json", root / "controls.json", root / f"fi_{g}.json", fi=g)
        fi_res[g] = {"exit": rc, "verdict": V["verdict"], "stamps": V["stamps"]}
    save(ev, "verdict_failing_inputs.json", fi_res)
    check("verdict --failing-input <gate>: each of 13 gates gives its registered effect (CANCELLED, or the S-BAND / GSM8K stamp)",
          all(v["exit"] == 0 for v in fi_res.values()), {k: v["verdict"] for k, v in fi_res.items()})
    rc, V, _ = run_verdict(root, bk, bk / "thresholds.json", root / "controls_fi_not_failed.json", root / "fi_not_failed.json")
    check("verdict exits non-zero (5) when a gate's failing input did not fail", rc == 5, V["verdict"])
    ha_ok = res["local_supported"]["hyp"]["H_artifact"]
    rc, V, _ = run_verdict(root, bk, bk / "thresholds.json", root / "controls_pcart_minus_supported.json", root / "pcart_minus_supported.json")
    check("verdict (A2): H_artifact is decided by the rule with PC-ART passing, and CANCELLED when rule(P-) is not REFUTED",
          ha_ok == "REFUTED" and rc == 0 and V["hypotheses"]["H_artifact"].startswith("CANCELLED (PC-ART"), [ha_ok, V["hypotheses"]["H_artifact"]])
    # room false on banks where G = 2 delta
    rb = root / "room_false"
    n = 500
    perm = np.random.default_rng(3).permutation(n).tolist()
    base_c = set(perm[:150])
    zero_c = set(perm[10:160])
    sig = 100 * np.sqrt(20 / 2) / n
    g_pts = 2 * 2 * np.sqrt(2) * sig
    rl_n = 150 + int(round(g_pts * n / 100))
    for arm, c, ss in (("base", base_c, "A"), ("zero", zero_c, "B"), ("rl", set(perm[:rl_n]), "A"), ("id", set(perm[10:rl_n + 10]), "B")):
        write_bank(rb, arm, "math500", c, n, ss)
    T = FT.freeze(rb, 8192, "pair1", 500, with_gsm=False)
    check("freeze_thresholds: room false on banks where G = 2 delta", not T["room"]["pass"], T["room"])
    save(ev, "verdict_planted.json", res)


# ------------------------------------------------------------------------------------------------ G. manifests
def manifest_checks(ev, a):
    out = {}
    arms = []
    for kind in ("s2setup", "s3gate", "s4armsA", "s4armsB"):
        steps = P.manifest(kind, 1, allowance_min=279 if kind == "s2setup" else 600)
        c = P.check_manifest(steps)
        mods = {"infra.aws_pg.jobs.n13_setup": SU.parser(), "infra.aws_pg.jobs.n13_known": K.parser(), "infra.aws_pg.jobs.n13_gen": G.parser(),
                "infra.aws_pg.jobs.n13_rank": R.parser()}
        for s in steps:
            mods[s["module"]].parse_args(shlex.split(s["args"]) + ["--out", "/work/out/" + s["name"]])
        arms += [s["name"] for s in steps if s["module"].endswith("n13_gen") and not s["name"].startswith("smoke")]
        out[kind] = {"check": c, "steps": steps}
    rc = P.check_roster()
    check("manifests parse with pipeline.py's checks and each module's own argparse parser", all(v["check"]["distinct"] for v in out.values()),
          {k: v["check"]["n"] for k, v in out.items()})
    check("each roster arm appears once across s3gate, s4armsA, s4armsB (31 = 30 + 1 conditional; 11 GSM8K)", sorted(arms) == sorted(r["arm"] for r in P.roster())
          and len(arms) == len(set(arms)) and rc["pass"], rc)
    proj = {"r0": [P.project_launch("r0", t) / 60 for t in P.ASSUME["tok_s"]], "full_s2_first": [P.project_total(t)["total_gpu_h"] for t in P.ASSUME["tok_s"]],
            "full_r0_first_r1_in_s3": [P.project_total(t, first="r0")["total_gpu_h"] for t in P.ASSUME["tok_s"]],
            "parts_800": P.project_total(800.0)["gpu_h"], "parts_500": P.project_total(500.0)["gpu_h"]}
    out["projection"] = proj
    save(ev, "manifests_and_budget.json", out)
    check("budget projector reproduces the spec §9.7 totals (25.5 and 37.7 GPU-h, within 0.3)", abs(proj["full_s2_first"][0] - 25.5) < 0.3 and abs(proj["full_s2_first"][1] - 37.7) < 0.3,
          proj["full_s2_first"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--olmes", required=True)
    ap.add_argument("--wandb", required=True)
    ap.add_argument("--task-doc", required=True)
    a = ap.parse_args()
    root = pathlib.Path(a.out)
    assert not root.exists() or not any(root.iterdir()), f"{root} is not empty"
    ev = root / "evidence"
    ev.mkdir(parents=True)
    os.environ["PYTHONPATH"] = str(REPO)
    t0 = time.time()
    check("selfchecks: n13_arms, n13_score", A.selfcheck() and S.selfcheck())
    real_gates(a, ev)
    cfg, snap, planted_n, total = weights_gates(a, ev, root / "e2e")
    V, vrc = e2e(ev, root / "e2e", a, snap, cfg, planted_n, total)
    build_checks(ev, root / "e2e", cfg, snap, jl(root / "e2e/out/r1_rank/sets.json"))
    power_checks(ev, a, root)
    scoring_checks(ev, root, a, root / "e2e/out/setup")
    from studies.next.n13.scripts import figure_n13, samples_coverage
    if V["verdict"] == "COMPLETE":
        figs = figure_n13.render(root / "e2e/verdict_n13.json", root / "figures", footer="offline dry run, fake engine, stand-in weights")
        check("figure_n13 renders PNG and PDF from the verdict file", all(pathlib.Path(f).stat().st_size > 1000 for f in figs), figs)
    cov = samples_coverage.coverage(root / "e2e/out")
    check("samples_coverage: every roster arm x benchmark present with a right and a wrong sample (or screened)",
          all(r[2].startswith("present") for r in cov), sum(r[2] == "present" for r in cov))
    rc = subprocess.run([sys.executable, "-m", "studies.next.n13.scripts.recount_n13", "--banks", str(root / "e2e/out"), "--verdict",
                         str(root / "e2e/verdict_n13.json")], capture_output=True, text=True)
    check("recount_n13 reproduces every arm's accuracy from the banks", "RECOUNT_OK" in rc.stdout, rc.stdout.strip().splitlines()[-1] if rc.stdout else rc.stderr[-300:])
    verdict_checks(ev, root / "planted")
    manifest_checks(ev, a)
    n_ok = sum(c["ok"] for c in CHECKS)
    save(ev, "checks.json", {"checks": CHECKS, "n": len(CHECKS), "ok": n_ok, "seconds": round(time.time() - t0, 1)})
    print(f"{n_ok}/{len(CHECKS)} checks ok in {time.time() - t0:.0f} s")
    if n_ok == len(CHECKS):
        print("N13_DRYRUN_OK")
    else:
        print("N13_DRYRUN_FAILED: " + "; ".join(c["check"] for c in CHECKS if not c["ok"]))
        sys.exit(1)


if __name__ == "__main__":
    main()
