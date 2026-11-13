"""BYTEGRAFT preliminary measurements, part 2 (SPEC v2.5 §8 L4 to L8, §7 the agreement check G-TWIN, the known-answer run R1's defect). Published words only, kept out of
`dev`, `check` and `sealed`; exploratory; no claim.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_look2 --type g6e.2xlarge --weights <S,F,O,tokenizer> \\
        --s3-prefix results/bytegraft/look2/<n>/<part> --json --detach --args " --out /work/out --part twin \\
        --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/"

  --part twin   the agreement check G-TWIN: `decode_tf` against `decode` on S, F, the body swap, the decoder swap and α = 0.5, with the failing
                input (bytes-only argmax, blind to stops) counted, and the first three items of each state written to
                out/twin_samples.jsonl (prompt tail, gold, both outputs, both parses from C-1); `decode` with 1, 2 and 4
                processes; L8: O with F's body at α = 1 and 0.5 by `token_decode`; R1: F_def, F with the down columns of its
                top-‖Δ(n)‖ neurons in layers 12 to 15 zeroed, its score, and the planted list in out/planted.json; the
                per-layer count of the top 300 neurons by ‖Δ(n)‖. About 1 GPU-h.
  --part fits   L4: dense F′ from S at 0.1M, 1M, 5M and 17M tokens, and one 4-shot arm at 5M; L5: 5M restricted to the body,
                to decoder plus head, to the encoder; L6: masked fit on top-gradient neurons at 10⁴, 10⁵, 10⁶, 10⁷. About
                6 GPU-h. --scorer decode (the default; the teacher-forced scorer is cancelled for this set of rounds) or tf.
  --part worker internal: one process decoding --n-items published items, for the throughput read.
  --part otransfer  W2's first test: each --patch NAME=SRC (a stored commit folder written for S) applied to O's body by tensor name,
                scored by `token_decode`, beside O and O with F's whole body; a patch writing outside the body stops the job before any
                read. Controls: --copy NAME=SRC (F's values on SRC's support, no fit), --blend NAME=SRC:ALPHA (O plus ALPHA times SRC's
                change), --lam NAME=L1,L2,... (O plus λ·(F − S) on the body; λ 1 must give O with F's body, λ 0 O, by state root).
                Paired intervals within task, 10,000 draws, seed 20261105. Weights O, F and S (S only for its body hash).
  --part fresh  stored commits written for S scored by `decode` on one named `check` file no listed run has read (--check), through
                the scorer's own `check` path, beside S read in the same job; --reproduce, --pair. Weights S and the tokenizer. Reads
                no item-set folder.

Items: 100 published items per task from the item-set folder's published.jsonl, seed 20261105, 1,200 in all. The folder is the
throwaway seed's (smoke_7); only its published set, D_c and D_o are read here, and D_c is a fixed training shard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time

SEED = 20261105
PER_TASK = 100
CONVENTIONS = ("next",)     # "same" wrote each boundary bit one position early (look2/1/twin, 2026-11-08); `decode_tf` refuses it
N_SAMPLES = 3
STATES_TWIN = ("S", "F", "swap_body", "swap_decoder", "alpha_0.5")
DEFECT_LAYERS = (12, 13, 14, 15)
TOKENS_L4 = (100_000, 1_000_000, 5_000_000, 17_000_000)
TOKENS_L5 = 5_000_000
PARTS_L5 = {"body": ("body",), "decoder_head": ("decoder", "head_norm"), "encoder": ("encoder",)}
RUNGS_L6 = (10_000, 100_000, 1_000_000, 10_000_000)
S_KEY = "stage1_1b"         # the scorer's S (bytegraft_editor.run_config's s_key)


def s3_sync_bank(bank_s3: str, bank_dir: pathlib.Path) -> None:
    from infra.aws_pg.jobs.bytegraft_bank import SET_FILES
    includes = [x for f in list(SET_FILES.values()) + ["published.jsonl", "manifest.json"] for x in ("--include", f)]
    subprocess.run(["aws", "s3", "sync", bank_s3.rstrip("/") + "/", str(bank_dir), "--exclude", "*", *includes, "--region", "us-east-1",
                    "--only-show-errors"], check=True)


def boot(a) -> tuple:
    """The helper library on the item-set folder, as a round job boots it. Returns (lib, A, M, Z, I, items). `--core module:attr`
    with a local `--bank` is the offline run: every path runs on the dry run's fake model, and no number from it is kept."""
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    from infra.pg import bytegraft_lib as lib
    from infra.pg import bytegraft_arms as A
    from infra.pg import bytegraft_items as I
    from infra.pg import bytegraft_models as M
    from infra.pg import bytegraft_score as Z
    from infra.aws_pg.jobs.bytegraft_bank import SET_FILES
    work = pathlib.Path(a.work)
    bank = work / "bank"
    for d in (work / "scratch", work / "outbox"):
        d.mkdir(parents=True, exist_ok=True)
    if a.bank:
        bank = pathlib.Path(a.bank)
    else:
        bank.mkdir(parents=True, exist_ok=True)
        s3_sync_bank(a.bank_s3, bank)
    empty = work / "start"
    M.Patch().write(empty)
    cfg = {name: str(bank / f) for name, f in SET_FILES.items()}
    cfg.update({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu", "outbox": str(work / "outbox"),
                "scratch": str(work / "scratch"), "start_patch": str(empty)})
    (work / "lib.json").write_text(json.dumps(cfg))
    lib.boot(str(work / "lib.json"))
    items = select_published(I.load_set(bank / "published.jsonl"), a.per_task)
    return lib, A, M, Z, I, items


def select_published(pub: list, per_task: int = PER_TASK) -> list:
    """The published items these measurements read: `per_task` per task drawn with SEED, tasks in sorted order. Round 1's stage A
    reads the same 1,200 (SPEC v2.6 §8)."""
    by: dict = {}
    for x in pub:
        by.setdefault(x["task"], []).append(x)
    rng = random.Random(SEED)
    return [x for t in sorted(by) for x in rng.sample(by[t], min(per_task, len(by[t])))]


class Out:
    def __init__(self, path: pathlib.Path, part: str):
        self.path = path
        self.m = {"job": "look2", "part": part, "steps": {}, "status": "running"}
        path.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, value: dict, t0: float) -> None:
        self.m["steps"][name] = {"seconds": round(time.time() - t0, 1), **value}
        (self.path / "metrics.json").write_text(json.dumps(self.m, indent=1))
        print(f"[{name}] {json.dumps(value)[:400]}", flush=True)

    def rows(self, name: str, rows: list) -> None:
        from infra.aws_pg.jobs.bytegraft_bank import write_rows
        write_rows(rows, self.path / f"{name}.parquet")


def states_for_twin(lib, M) -> dict:
    s, f = lib.state("S"), lib.state("F")
    return {"S": s, "F": f, "swap_body": M.compose(s, f, ("body",)), "swap_decoder": M.compose(s, f, ("decoder",)),
            "alpha_0.5": M.dose(s, f, 0.5)}


def agreement(rows_d: list, rows_t: list) -> dict:
    by = {r["id"]: r for r in rows_t}
    pairs = [(d, by[d["id"]]) for d in rows_d]
    agree = sum(d["correct"] == t["correct"] for d, t in pairs)
    d_only = [d for d, t in pairs if d["correct"] and not t["correct"]]
    t_only = [d for d, t in pairs if t["correct"] and not d["correct"]]
    stops = [d for d, t in pairs if d["stop"] != "L"]
    broken_wrong = [d for d, t in pairs if d["stop"] != "L" and t["bytes_only_correct"] and not d["correct"]]
    samples = [{"id": d["id"], "task": d["task"], "gold": t["gold"].decode("utf-8", "replace"),
                "decode": d["generated"].decode("utf-8", "replace"), "decode_stop": d["stop"],
                "tf": t["generated"].decode("utf-8", "replace"), "tf_stop": t["stop"], "tf_passes": t["tf_passes"], "tf_stable": t["tf_stable"]}
               for d, t in pairs if d["correct"] != t["correct"]][:5]
    return {"n": len(pairs), "agreement": agree / len(pairs), "decode_only_correct": len(d_only), "tf_only_correct": len(t_only),
            "decode_stops": len(stops), "failing_input_fires": len(broken_wrong),
            "tf_passes_mean": sum(t["tf_passes"] for _, t in pairs) / len(pairs), "tf_unstable": sum(not t["tf_stable"] for _, t in pairs),
            "samples": samples}


def write_samples(path: pathlib.Path, state: str, rows_d: list, rows_t: list) -> None:
    """Appends, per item, the prompt tail, gold, `decode`'s and `decode_tf`'s bytes and stops, and both parses from the last
    prompt byte (C-1) on. Written inside the state loop, so a killed job keeps the states it read."""
    with path.open("a") as f:
        for d, t in zip(rows_d, rows_t):
            assert d["id"] == t["id"], (d["id"], t["id"])
            c = len(d["prompt"])          # C-1: the prompt row excludes BOS
            f.write(json.dumps({"state": state, "id": d["id"], "task": d["task"], "prompt_tail": d["prompt"][-60:].decode("utf-8", "replace"),
                                "gold": d["gold"].decode("utf-8", "replace"), "decode": d["generated"].decode("utf-8", "replace"), "decode_stop": d["stop"],
                                "tf": t["generated"].decode("utf-8", "replace"), "tf_stop": t["stop"], "tf_passes": t["tf_passes"], "tf_stable": t["tf_stable"],
                                "decode_boundaries_from_C-1": [b for b in d["boundaries"] if b >= c],
                                "tf_boundaries_from_C-1": [b for b in t["boundaries"] if b >= c],
                                "tf_gold_rank": t["gold_rank"], "decode_gold_rank": d["gold_rank"]}) + "\n")


def defect(f: dict, neurons: list, pattern: str) -> dict:
    """R1's recipient: F with the down-projection columns of `neurons` ((layer, neuron) pairs) set to zero. Untouched tensors are
    F's own; a touched tensor is a copy. `pattern` is the tensor name with slots for layer and part."""
    out = dict(f)
    for layer, n in neurons:
        name = pattern.format(layer, "down_proj")
        if out[name] is f[name]:
            out[name] = f[name].clone()
        out[name][:, n] = 0
    return out


def part_twin(a, out: Out) -> None:
    lib, A, M, Z, I, items = boot(a)
    tok = lib.tokenizer()
    states = states_for_twin(lib, M)
    gate = {}
    for name in STATES_TWIN:
        t0 = time.time()
        m = lib._use(states[name])
        t1 = time.time()
        rows_d, tot_d = Z.score_set(m, tok, items, Z.decode)
        t_decode = (time.time() - t1) / len(items)
        out.rows(f"twin_{name}_decode", rows_d)
        row = {"C_decode": tot_d, "s_per_item_decode": round(t_decode, 4)}
        for bit_at in CONVENTIONS:
            t1 = time.time()
            rows_t, tot_t = Z.score_set(m, tok, items, lambda mm, tt, it: Z.decode_tf(mm, tt, it, bit_at=bit_at))
            t_tf = (time.time() - t1) / len(items)
            out.rows(f"twin_{name}_tf_{bit_at}", rows_t)
            row[bit_at] = {"C_tf": tot_t, "s_per_item_tf": round(t_tf, 4), "speedup": round(t_decode / t_tf, 2), **agreement(rows_d, rows_t)}
            write_samples(out.path / "twin_samples.jsonl", name, rows_d[:N_SAMPLES], rows_t[:N_SAMPLES])
        gate[name] = row
        out.save(f"twin_{name}", row, t0)
    verdict = {}
    for bit_at in CONVENTIONS:
        agree_min = min(gate[n][bit_at]["agreement"] for n in STATES_TWIN)
        speed_min = min(gate[n][bit_at]["speedup"] for n in STATES_TWIN)
        verdict[bit_at] = {"agreement_min": agree_min, "speedup_min": speed_min, "pass": agree_min >= 0.995 and speed_min >= 3.0}
    chosen = [b for b in CONVENTIONS if verdict[b]["pass"]]
    out.save("G_TWIN", {"verdict": verdict, "chosen": chosen[0] if chosen else None, "pass": bool(chosen),
                        "note": "pass needs agreement at least 0.995 and speedup at least 3 on every state; else CANCELLED and decode scores dev"}, time.time())

    t0 = time.time()
    n_items = 100
    through = {}
    for n in (1, 2, 4):
        t1 = time.time()
        bank_args = ["--bank", a.bank] if a.bank else ["--bank-s3", a.bank_s3]
        procs = [subprocess.Popen([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_look2", "--part", "worker", "--out", str(out.path / f"worker_{n}_{k}"),
                                   "--work", f"{a.work}_w{n}_{k}", *bank_args, "--core", a.core, "--n-items", str(n_items), "--per-task", str(a.per_task)],
                                  cwd=pathlib.Path(__file__).resolve().parents[3], env={**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[3])})
                 for k in range(n)]
        codes = [p.wait() for p in procs]
        wall = time.time() - t1
        assert all(c == 0 for c in codes), codes
        loads = [json.loads((out.path / f"worker_{n}_{k}" / "worker.json").read_text()) for k in range(n)]
        through[str(n)] = {"wall_s": round(wall, 1), "items_per_s_total": round(n * n_items / wall, 3),
                           "decode_s_per_item_in_worker": [l["s_per_item"] for l in loads], "load_s": [l["load_s"] for l in loads]}
    out.save("throughput", through, t0)

    t0 = time.time()
    s, f = lib.state("S"), lib.state("F")
    o = lib.state("O")
    l8 = {}
    if not any(M.BODY_KEY.match(k) for k in o):
        l8["note"] = "O holds no body tensors on this core, so there is nothing to graft (the dry run's fake); the real O has 16 body layers"
    else:
        o_model = lib.model("O")
        if a.core == "real":
            otok, scorer = lib.core.models.tokenizer_for("token_1b", o_model), Z.token_decode
        else:
            otok, scorer = lib.tokenizer(), Z.decode
            l8["note"] = "fake core: O is a Bolmo-shaped stand-in, read by decode; the real O is read by token_decode"
        rows_o, l8["O"] = Z.score_set(o_model, otok, items, scorer)
        out.rows("L8_O", rows_o)
        grafted = M.graft_body(o, f)
        for name, st in (("O_with_F_body", grafted), ("O_with_F_body_alpha_0.5", M.dose(o, grafted, 0.5))):
            lib.core.models.load_state(o_model, st)
            rows, l8[name] = Z.score_set(o_model, otok, items, scorer)
            out.rows(f"L8_{name}", rows)
        lib.core.models.load_state(o_model, o)
    out.save("L8", l8, t0)

    t0 = time.time()
    import torch
    norms = {}
    for layer in range(A.layer_count(M.keys_shapes(s))):
        g, u, d = (A.BODY_NEURON.format(layer, p) for p in ("gate_proj", "up_proj", "down_proj"))
        sq = ((f[g].float() - s[g].float()) ** 2).sum(1) + ((f[u].float() - s[u].float()) ** 2).sum(1) + ((f[d].float() - s[d].float()) ** 2).sum(0)
        norms[layer] = sq.sqrt()
    flat = sorted(((float(v), layer, n) for layer, t in norms.items() for n, v in enumerate(t.tolist())), reverse=True)
    top300 = flat[:300]
    by_layer = {}
    for _, layer, _ in top300:
        by_layer[layer] = by_layer.get(layer, 0) + 1
    out.save("delta_by_layer", {"top300_count_by_layer": {str(k): by_layer.get(k, 0) for k in sorted(norms)},
                                "median_norm_by_layer": {str(k): float(t.median()) for k, t in norms.items()}}, t0)

    t0 = time.time()
    C_F = gate["F"]["C_decode"]["C"]
    r1 = {}
    for n_neurons in (100, 300):
        cand = [(v, layer, n) for v, layer, n in flat if layer in DEFECT_LAYERS][:n_neurons]
        if not cand:
            r1[str(n_neurons)] = {"note": f"no neurons in layers {DEFECT_LAYERS} on this core (the dry run's fake has fewer layers)"}
            continue
        f_def = defect(f, [(layer, n) for _, layer, n in cand], A.BODY_NEURON)
        m = lib._use(f_def)
        rows, tot = Z.score_set(m, tok, items, Z.decode)
        out.rows(f"R1_fdef_{n_neurons}", rows)
        drop = C_F - tot["C"]
        r1[str(n_neurons)] = {"C_F": C_F, "C_Fdef": tot["C"], "drop": drop, "tasks": tot["tasks"], "neurons": [[layer, n] for _, layer, n in cand],
                              "planted_N": n_neurons * f[A.BODY_NEURON.format(DEFECT_LAYERS[0], "down_proj")].shape[0]}
        if drop >= 5:
            from safetensors.torch import save_file
            save_file({k: v.contiguous() for k, v in f_def.items()}, str(out.path / "f_def.safetensors"))
            (out.path / "planted.json").write_text(json.dumps({"neurons": [[layer, n] for _, layer, n in cand], "chosen": n_neurons,
                                                               "zeroed": "down_proj columns", "layers": list(DEFECT_LAYERS)}))
            r1["chosen"] = n_neurons
            break
    if "chosen" not in r1:
        r1["chosen"] = None
        r1["note"] = "neither 100 nor 300 neurons drops C(F) by 5 points; the defect needs another placement before R1 runs"
    out.save("R1_defect", r1, t0)
    out.m["status"] = "finished"
    (out.path / "metrics.json").write_text(json.dumps(out.m, indent=1))
    print("BYTEGRAFT_LOOK2_TWIN_OK", flush=True)


def part_worker(a) -> None:
    lib, A, M, Z, I, items = boot(a)
    t0 = time.time()
    m = lib.work_model()
    tok = lib.tokenizer()
    load_s = time.time() - t0
    t1 = time.time()
    Z.score_set(m, tok, items[:a.n_items], Z.decode)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "worker.json").write_text(json.dumps({"n": a.n_items, "load_s": round(load_s, 1), "s_per_item": round((time.time() - t1) / a.n_items, 4)}))


def part_fits(a, out: Out) -> None:
    lib, A, M, Z, I, items = boot(a)
    from infra.pg import bytegraft_fit as B
    tok = lib.tokenizer()
    scorer = Z.decode if a.scorer == "decode" else (lambda mm, tt, it: Z.decode_tf(mm, tt, it, bit_at=a.bit_at))
    d_c = lib._fit_rows("d_c", B.cute_style_row)
    texts = [r["text"] for r in I.read_jsonl(lib.cfg["d_c"])]

    def score(name: str, m) -> dict:
        rows, tot = Z.score_set(m, tok, items, scorer)
        out.rows(name, rows)
        return tot

    def fitted(name: str, rows: list, tokens: int, parts=None, save: bool = False) -> dict:
        t0 = time.time()
        lib.reset()
        m = lib.work_model()
        rec = A.dense_fit(m, rows, {"max_tokens": tokens}, parts)
        fit_s = time.time() - t0
        tot = score(name, m)
        if save:
            from safetensors.torch import save_file
            save_file({k: v.detach().cpu().contiguous() for k, v in M.state_of(m).items()}, str(out.path / f"{name}.safetensors"))
        value = {"tokens": tokens, "parts": parts, "steps": rec["steps"], "bytes": rec["bytes"], "fit_s": round(fit_s, 1),
                 "loss_first": rec["rows"][0].get("ce"), "loss_last": rec["rows"][-1].get("ce"), "C": tot["C"], "tasks": tot["tasks"]}
        out.save(name, value, t0)
        return value

    t0 = time.time()
    lib.reset()
    base = {"S": score("fits_S", lib.work_model())}
    out.save("fits_base", base, t0)
    scale = a.tokens_scale
    for tokens in TOKENS_L4:
        fitted(f"L4_fprime_{tokens // 1000}k", d_c, int(tokens * scale), save=tokens >= 5_000_000 and a.core == "real")
    rows4 = [B.cute_style_row(f"4s{i}", "\n\n".join(texts[5 * i:5 * i + 5])) for i in range(len(texts) // 5)]
    assert rows4, "D_c holds fewer than 5 documents"
    fitted("L4_fprime_4shot_5000k", rows4, int(TOKENS_L5 * scale))
    for name, parts in PARTS_L5.items():
        fitted(f"L5_{name}_5000k", d_c, int(TOKENS_L5 * scale), parts=parts)
    shapes = M.keys_shapes(lib.state("S"))
    size = A.neuron_size(shapes)
    for rung in RUNGS_L6:
        t0 = time.time()
        lib.reset()
        k = max(1, rung // size)
        rows = lib.rank_delta("gnorm", k)
        support = A.neuron_support(rows, shapes)
        rec = lib.fit(support, {"max_tokens": int(TOKENS_L5 * scale)})
        tot = score(f"L6_masked_{rung}", lib.work_model())
        out.save(f"L6_masked_{rung}", {"rung": rung, "neurons": k, "N": int(sum(v.numel() for v in support.values())), "bytes": rec["bytes"],
                                        "stopped": rec["stopped"], "C": tot["C"], "tasks": tot["tasks"]}, t0)
    out.m["status"] = "finished"
    (out.path / "metrics.json").write_text(json.dumps(out.m, indent=1))
    print("BYTEGRAFT_LOOK2_FITS_OK", flush=True)


def check_body(host: dict, patch, M) -> int:
    """A patch written for S goes onto O only when every op writes a body tensor, which O holds under the same name and shape:
    `graft_body` maps O's body to F's by name, and S's body equals O's by hash. Raises PatchError `not_body` naming each op that
    writes elsewhere, then runs S's validator against O's body shapes. Returns the patch's size."""
    bad = [op.get("tensor", f"repeat {op.get('i')} after {op.get('j')}") for op in patch.ops
           if op["op"] == "repeat" or not M.BODY_KEY.match(op["tensor"])]
    if bad:
        raise M.PatchError("not_body", f"{len(bad)} of {len(patch.ops)} ops write outside the body: {bad}")
    return M.validate(patch, {k: v for k, v in M.keys_shapes(host).items() if M.BODY_KEY.match(k)}, cap=10 ** 12)


def paired_within_task(base: list, other: list, draws: int = 10_000) -> dict:
    """C(other) − C(base) in points, C the mean over tasks of the percent correct. Items are resampled within each task, paired by
    id; 10,000 draws, a generator seeded with SEED for each pair, so a pair's interval does not depend on the others."""
    import numpy as np
    b = {r["id"]: r for r in base}
    assert set(b) == {r["id"] for r in other}, "the two states were read on different items"
    by: dict = {}
    for r in other:
        by.setdefault(r["task"], []).append(float(r["correct"]) - float(b[r["id"]]["correct"]))
    rng = np.random.default_rng(SEED)
    diffs = [np.array(by[t]) for t in sorted(by)]
    sample = np.mean([v[rng.integers(0, len(v), (draws, len(v)))].mean(axis=1) for v in diffs], axis=0) * 100
    lo, hi = np.percentile(sample, [2.5, 97.5])
    return {"d": float(np.mean([v.mean() for v in diffs]) * 100), "lo": float(lo), "hi": float(hi),
            "gained": int(sum(r["correct"] and not b[r["id"]]["correct"] for r in other)),
            "lost": int(sum(b[r["id"]]["correct"] and not r["correct"] for r in other))}


def copy_patch(patch, f: dict, M):
    """The stored patch's support with F's values: each sparse op's indices, values read from F, no fit (`--copy`). A lowrank or repeat
    op has no support of entries, so it stops the job."""
    import numpy as np
    import torch
    arrays = {}
    for op in patch.ops:
        assert op["op"] == "sparse", f"--copy reads sparse ops only, not {op['op']} on {op.get('tensor')}"
        idx = patch.arrays[op["idx"]].astype(np.int64)
        arrays[op["idx"]] = idx
        arrays[op["values"]] = f[op["tensor"]].to(torch.float32).reshape(-1)[torch.as_tensor(idx)].numpy().copy()
    return M.Patch([dict(op) for op in patch.ops], arrays)


def fetch_patch(src: str, dest: pathlib.Path, M):
    """A stored commit folder: on S3, its patch.json, patch.safetensors and meta file are copied to `dest` first; else a local folder."""
    d = pathlib.Path(src)
    if src.startswith("s3://"):
        d = dest
        subprocess.run(["aws", "s3", "cp", src.rstrip("/") + "/", str(d), "--recursive", "--exclude", "*", "--include", "patch.json",
                        "--include", "patch.safetensors", "--include", M.META_FILE, "--region", "us-east-1", "--only-show-errors"], check=True)
    return M.Patch.read(d)


def read_bytes(src: str) -> bytes:
    """A file on S3 or on disk."""
    if src.startswith("s3://"):
        return subprocess.run(["aws", "s3", "cp", src, "-", "--region", "us-east-1", "--only-show-errors"], check=True, capture_output=True).stdout
    return pathlib.Path(src).read_bytes()


def run_out(src: str) -> str:
    """The editor run's out/ that holds the stored commit folder `src`, <out>/commits/<n>/."""
    out, kind, n = src.rstrip("/").rsplit("/", 2)
    assert kind == "commits" and n.isdigit(), f"{src} is not a stored commit folder <run out>/commits/<n>/"
    return out


def checks_read(src: str) -> list:
    """The `check` files read by the run that wrote the commit `src` and by every run along its chain of start patches, from each run's
    args.json (`check_s3`, `start_patch`), the commit's own run first. Each of those runs had S itself as S, asserted."""
    seen = []
    while src != "empty":
        args = json.loads(read_bytes(run_out(src) + "/args.json"))["args"]
        assert args["s_override"] is None, f"{src}: its run had another S, {args['s_override']}"
        seen.append(args["check_s3"])
        src = args["start_patch"]
    return seen


def part_fresh(a, out: Out) -> None:
    """Stored commits written for S, each scored by `decode` on the one `check` file named by --check, through the scorer's own `check`
    path (`bytegraft_scorer.score_state`: the patch applied to S on the CPU, a fresh model, batch 1, the same totals), beside S read in
    the same job. It touches no run's meter or check count: it writes only under its own --out. Before any read it stops when a listed
    commit's run, or a run along that commit's chain of start patches, read a check file with the named file's bytes (sha256), and
    when a patch does not fit S's shapes. `--reproduce NAME` reads first: NAME on the check file its own run read, which must give the
    totals that run recorded for the check of the same state root, else the job stops (the known number). Item rows per state in
    fresh_<state>.parquet; the totals, state roots, each patch against S and each `--pair A,B` (A minus B), with paired intervals
    within task (10,000 draws, seed 20261105), in metrics.json. `NAME=empty` is the empty patch."""
    from infra.pg.bytegraft_items import jsonl_lines
    from infra.pg.bytegraft_kernel import load_core
    from infra.pg.bytegraft_scorer import score_state
    core = load_core(a.core)
    M = core.models
    cfg = {"s_key": S_KEY, "device": "cuda" if a.core == "real" else "cpu"}
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    sources = dict(spec.split("=", 1) for spec in a.patch)
    assert len(sources) == len(a.patch) and "S" not in sources, f"patch names are distinct and not S: {a.patch}"
    pairs = [spec.split(",") for spec in a.pair]
    assert all(len(p) == 2 and set(p) <= {"S", *sources} for p in pairs), f"--pair A,B names two of {['S', *sources]}: {a.pair}"
    assert a.reproduce is None or (a.reproduce in sources and sources[a.reproduce] != "empty"), f"--reproduce names a listed commit: {a.reproduce}"
    digest: dict = {}

    def sha(f: str) -> str:
        if f not in digest:
            digest[f] = hashlib.sha256(read_bytes(f)).hexdigest()
        return digest[f]
    read_by = {name: checks_read(src) for name, src in sources.items()}
    seen = {name: [f for f in files if sha(f) == sha(a.check)] for name, files in read_by.items()}
    if any(seen.values()):
        raise ValueError(f"{a.check} has the bytes of a check file read by the runs of {[n for n, f in seen.items() if f]} ({seen}); "
                         "a fresh read needs a check file none of them read; nothing scored")
    s_state = M.state_of(M.load(S_KEY, device="cpu"))
    shapes = M.keys_shapes(s_state)
    patches = {name: M.Patch() if src == "empty" else fetch_patch(src, work / "patches" / name, M) for name, src in sources.items()}
    size = {name: M.validate(p, shapes, cap=10 ** 12) for name, p in patches.items()}
    (work / "check.jsonl").write_bytes(read_bytes(a.check))
    items = core.items.load_set(work / "check.jsonl")
    t0 = time.time()
    out.save("checked", {"check": a.check, "sha256": sha(a.check), "items": len(items),
                         "patches": {n: {"source": sources[n], "N": size[n], "ops": len(patches[n].ops), "checks_read": read_by[n]} for n in sources}}, t0)
    if a.reproduce:
        t0 = time.time()
        src, p = sources[a.reproduce], patches[a.reproduce]
        state = M.apply(s_state, p)
        root = M.state_root(state)
        run = run_out(src)
        manifest = [json.loads(x) for x in jsonl_lines(read_bytes(run + "/manifest.jsonl").decode("utf-8"))]
        recorded = [json.loads(read_bytes(f"{run}/check/{r['n']}/totals.json")) for r in manifest if r["kind"] == "check"]
        match = [r for r in recorded if r["state_root"] == root]
        assert match, f"no check of {run} read the state of {a.reproduce} (state root {root[:12]})"
        own = read_by[a.reproduce][0]
        (work / "own_check.jsonl").write_bytes(read_bytes(own))
        rows, tot = score_state(core, cfg, state, core.items.load_set(work / "own_check.jsonl"))
        out.rows(f"reproduce_{a.reproduce}", rows)
        same = json.loads(json.dumps(tot)) == match[0]["totals"]
        out.save("reproduce", {"patch": a.reproduce, "check": own, "state_root": root, "C": tot["C"], "C_recorded": match[0]["totals"]["C"],
                               "same_totals": same}, t0)
        assert same, f"{a.reproduce} on {own}: C {tot['C']} and tasks {tot['tasks']}, not the recorded {match[0]['totals']['C']}, {match[0]['totals']['tasks']}"
        del state
    rows = {}
    for name in ("S", *sources):
        t0 = time.time()
        state = s_state if name == "S" else M.apply(s_state, patches[name])
        rows[name], tot = score_state(core, cfg, state, items)
        out.rows(f"fresh_{name}", rows[name])
        extra = {} if name == "S" else {"source": sources[name], "N": size[name], "vs_S": paired_within_task(rows["S"], rows[name])}
        out.save(name, {"totals": tot, "state_root": M.state_root(state), **extra}, t0)
        del state
    out.save("pairs", {f"{x}_minus_{y}": paired_within_task(rows[y], rows[x]) for x, y in pairs}, time.time())
    out.m["status"] = "ok"
    out.save("done", {}, time.time())


def against_o(rows_o: list, rows: list) -> dict:
    """Per task, the items O gets right that this state gets wrong and the reverse; and the generated answer's length (the bytes before
    the first closing quote) against the gold's. The scorer stops at the gold's length plus one token, so the length shows answers that
    end early, not long ones."""
    by_o = {r["id"]: r["correct"] for r in rows_o}
    lost, gained = {}, {}
    for r in rows:
        lost[r["task"]] = lost.get(r["task"], 0) + int(by_o[r["id"]] and not r["correct"])
        gained[r["task"]] = gained.get(r["task"], 0) + int(r["correct"] and not by_o[r["id"]])
    answer = [len(bytes(r["generated"]).split(b'"')[0]) for r in rows]
    gold = [len(bytes(r["gold"])) for r in rows]
    return {"lost_by_task": lost, "gained_by_task": gained, "answer_bytes_mean": sum(answer) / len(rows),
            "gold_bytes_mean": sum(gold) / len(rows), "answer_shorter_than_gold": sum(x < g for x, g in zip(answer, gold))}


def part_otransfer(a, out: Out) -> None:
    """Stored patches written for S, each applied to the token-level model O's body by tensor name and scored by `token_decode` on the
    1,200 published items, beside O alone and O with F's whole body, read first in this job (W2's first test, `openings_2026-11-10.md`
    O25). Controls: `--copy NAME=SRC`, F's values on the stored patch's support with no fit; `--blend NAME=SRC:ALPHA`, O plus ALPHA times
    the stored patch's change; `--lam NAME=L1,L2,...`, O plus λ·(F − S) on the body. Every patch is checked before any read: one that
    writes outside the body stops the job. Item rows per state in `otransfer_<state>.parquet`; per-task scores, state roots, items lost and gained against O by task, answer lengths and the
    paired intervals (every later state minus every earlier one) in metrics.json."""
    lib, A, M, Z, I, items = boot(a)
    o, f = lib.state("O"), lib.state("F")
    body = {k: v for k, v in lib.state("S").items() if M.BODY_KEY.match(k)}
    same = M.state_root(body) == M.state_root({k: v for k, v in o.items() if M.BODY_KEY.match(k)})
    assert same, "S's body differs from O's, so a patch written for S does not apply to O as it is"
    stored: dict = {}

    def fetch(src: str):
        if src not in stored:
            stored[src] = fetch_patch(src, pathlib.Path(a.work) / "patches" / str(len(stored)), M)
        return stored[src]

    states: dict = {}
    for kind, specs in (("patch", a.patch), ("copy", a.copy), ("blend", a.blend)):
        for spec in specs:
            name, src = spec.split("=", 1)
            assert name not in states and name not in ("O", "O_with_F_body"), name
            alpha = None
            if kind == "blend":
                src, alpha = src.rsplit(":", 1)
                alpha = float(alpha)
            p = copy_patch(fetch(src), f, M) if kind == "copy" else fetch(src)
            states[name] = {"kind": kind, "source": src, "alpha": alpha, "N": check_body(o, p, M), "ops": len(p.ops), "patch": p}
    for spec in a.lam:
        name, lams = spec.split("=", 1)
        for lam in (float(x) for x in lams.split(",")):
            state = f"{name}_{lam:g}"
            assert state not in states and state not in ("O", "O_with_F_body"), state
            states[state] = {"kind": "lam", "source": "F − S on the body", "alpha": lam, "N": None, "ops": None, "patch": None}
    t0 = time.time()
    out.save("checked", {"body_equals_O": same, "patches": {n: {k: v[k] for k in ("kind", "source", "alpha", "N", "ops")} for n, v in states.items()}}, t0)
    o_model = lib.model("O")
    if a.core == "real":
        otok, scorer = lib.core.models.tokenizer_for("token_1b", o_model), Z.token_decode
    else:
        otok, scorer = lib.tokenizer(), Z.decode
        out.m["note"] = "fake core: O is a Bolmo-shaped stand-in, read by decode; the real O is read by token_decode"
    makers = [("O", lambda: o), ("O_with_F_body", lambda: M.graft_body(o, f))]
    for n, v in states.items():
        if v["kind"] == "blend":
            makers.append((n, lambda p=v["patch"], x=v["alpha"]: M.dose(o, M.apply(o, p), x)))
        elif v["kind"] == "lam":      # O + λ·(F − S) on the body: L8's path at α 0.5, since S's body is O's
            makers.append((n, lambda x=v["alpha"]: M.dose(o, M.graft_body(o, f), x)))
        else:
            makers.append((n, lambda p=v["patch"]: M.apply(o, p)))
    rows = {}
    for name, make in makers:
        t0 = time.time()
        st = make()
        lib.core.models.load_state(o_model, st)
        rows[name], tot = Z.score_set(o_model, otok, items, scorer)
        out.rows(f"otransfer_{name}", rows[name])
        extra = {k: states[name][k] for k in ("kind", "source", "alpha", "N")} if name in states else {}
        root = M.state_root(st)
        if extra.get("kind") == "lam" and extra["alpha"] in (0.0, 1.0):     # the two ends of the λ line are known states
            known = out.m["steps"]["O" if extra["alpha"] == 0.0 else "O_with_F_body"]["state_root"]
            assert root == known, f"{name}: λ {extra['alpha']} gives state root {root[:12]}, not {known[:12]}"
        out.save(name, {"C": tot["C"], "tasks": tot["tasks"], "n": tot["n"], "stops": tot.get("stops"), "state_root": root,
                        "against_O": against_o(rows["O"], rows[name]), **extra}, t0)
        del st
    lib.core.models.load_state(o_model, o)
    t0 = time.time()
    order = [name for name, _ in makers]
    out.save("compare", {f"{order[j]}_minus_{order[i]}": paired_within_task(rows[order[i]], rows[order[j]])
                         for i in range(len(order)) for j in range(i + 1, len(order))}, t0)
    out.m["status"] = "ok"
    out.save("done", {}, time.time())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/look2")
    ap.add_argument("--part", choices=("twin", "fits", "worker", "otransfer", "fresh"), required=True)
    ap.add_argument("--patch", action="append", default=[], help="otransfer, fresh: NAME=SRC, SRC a commit folder on S3 or a local patch folder "
                                                                  "(fresh: <run out>/commits/<n>/, or empty); repeat")
    ap.add_argument("--check", default=None, help="fresh: the check file, an S3 URI or a local path")
    ap.add_argument("--reproduce", default=None, help="fresh: NAME, read first on its own run's check file against that run's record")
    ap.add_argument("--pair", action="append", default=[], help="fresh: A,B for the interval of A minus B; repeat")
    ap.add_argument("--copy", action="append", default=[], help="otransfer: NAME=SRC, F's values on the support of the stored patch SRC; repeat")
    ap.add_argument("--blend", action="append", default=[], help="otransfer: NAME=SRC:ALPHA, O plus ALPHA times the stored patch's change; repeat")
    ap.add_argument("--lam", action="append", default=[], help="otransfer: NAME=L1,L2,..., O plus λ·(F − S) on the body, one state NAME_λ per λ")
    ap.add_argument("--bank-s3", default=None)
    ap.add_argument("--bank", default=None, help="a local item-set folder in place of --bank-s3 (the offline run)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the offline run)')
    ap.add_argument("--per-task", type=int, default=PER_TASK)
    ap.add_argument("--tokens-scale", type=float, default=1.0, help="multiplies every fit's token count; 1e-4 in the offline run")
    ap.add_argument("--scorer", choices=("decode", "tf"), default="decode")
    ap.add_argument("--bit-at", choices=("same", "next"), default="next", help='"same" stays a choice for launch_look2.sh; decode_tf refuses it')
    ap.add_argument("--n-items", type=int, default=100)
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    if a.part == "fresh":
        assert a.check and a.bank is None and a.bank_s3 is None, "fresh reads --check and no item-set folder"
    else:
        assert (a.bank is None) != (a.bank_s3 is None), "one of --bank and --bank-s3"
    if a.part == "worker":
        part_worker(a)
        return
    out = Out(pathlib.Path(a.out), a.part)
    {"twin": part_twin, "fits": part_fits, "otransfer": part_otransfer, "fresh": part_fresh}[a.part](a, out)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
