"""BYTEGRAFT round 1: measure and map (SPEC.md §8, §3.5, §3.7; RESEARCH_methods.md round 1). No LLM.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_round1 --type g6e.2xlarge --budget-min 2400 \
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer \
        --s3-prefix results/bytegraft/R1/stageA/1 --json --detach \
        --args " --stage A --out /work/out --season 1 --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
                 --board-s3 s3://pg-lineage-769063704696/results/bytegraft/board/"

`decode` reads run in the job and 1 to 3 worker processes (`bytegraft_bank.Readers`), the workers chosen from free GPU and host memory at
the start of the reads (`choose_readers`, SPEC §16 C48) unless `--decode-procs` is given; reads under hooks or by another scorer run in the
job. Stage A opens (SPEC v2.6 §8) with the empty patch as its first entry after S, S and F on the 1,200 published items, the check of
`_decide` against `look2`'s stored rows (`--twin`) at the deciding row (the row that predicts S's first wrong answer byte, or the first
gold byte that is not a space when S is right, C51; S's rows on `dev` and on the 1,200 give the library that byte, `lib.known_s_rows`),
the keystone list (so no random comparison set holds a keystone), and the opening reads A1, A17, A18, A2, A3, A4, A5, A6, A13, O1 and O2
(`--planted` names R1's planted neurons for A6), each
in rounds/R1/stage_a_<read>.json and in stage_a.json under "v26"; then the eight items of §8 with no fits past the three references, the
layer-correlation line A16 after the layer map, and the keystone counts; it ends with the gap table, the forced parse table, the
disagreement table and S50 on Keep (copying the top of Δ) alone. Stage B reads stage A's file, then runs Reset and masked fit on the 2
patch sizes around S50, F′, and gains-only at the caps, and writes `freeze2.json`. A relaunch with the same results table skips every
entry already there. Everything lands in
`<out>/board/rounds/R1/` and `<out>/LESSONS.md`. Item-level `check` rows stay in `archive/`, and no check item is printed.

Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch
from safetensors.torch import save_file

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs import bytegraft_look2 as LOOK2
from infra.aws_pg.jobs.bytegraft_bank import Cand
from infra.pg import bytegraft_arms as A
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_first_errors as FE
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_neuronmap as NM
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

ROUND = 1
SCALAR_ITEMS = 400         # 120 candidates; 1,200 items each would take 8.8 h on an L40S
QUOTE_ID = ord('"') + Z.OFFSET
SAMPLE_PER_TASK = 50
LAYER_MAP_LAYERS = None    # the layer map reads single layers 0 to n-1 and the last k for k = 1 to n; the GPU smoke test sets 2
NEURON_MAP_TOP, NEURON_MAP_DOCS = 300, 2000   # the neuron map's chosen neurons (by copy effect) and its documents per set (D_c, D_o)
KL_ROWS = 32
FIT_CHAIN = {"norm": "rank:norm", "svd": "rank:svd", "grad": "rank:grad", "random": "rank:random"}
WORKER_GB, SPARE_GPU_GB = J.WORKER_GB, J.SPARE_GPU_GB    # one read worker's S model, and the GPU memory left over (C48; bank)
SPARE_HOST_GB = 8


def workers_for(free_gpu_gb: float, free_host_ram_gb: float) -> int:
    """SPEC §16 (C48): read workers beside the job, from the memory free with S, F and the working model loaded; at most 3, at least 1."""
    return max(1, min(3, math.floor((free_gpu_gb - SPARE_GPU_GB) / WORKER_GB), math.floor((free_host_ram_gb - SPARE_HOST_GB) / WORKER_GB)))


def host_available_gb(meminfo: str) -> float:
    """MemAvailable of /proc/meminfo, in GB."""
    return next(int(line.split()[1]) for line in meminfo.splitlines() if line.startswith("MemAvailable:")) / 2 ** 20


def choose_readers(job) -> dict:
    """The `decode` processes of the stage, set at the start of its reads: the job and `workers_for` workers, read with S, F and the working
    model on the GPU. A `--decode-procs` on the command line stands (the dry run on the fake) and no memory is read. The record goes to
    metrics.json at once and into the stage's file."""
    if job.a.decode_procs is not None:
        rec = {"workers": job.a.decode_procs - 1, "chosen_by": "--decode-procs", "free_gpu_gb": None, "free_host_ram_gb": None}
    else:
        lib.model("S"), lib.model("F"), lib._bare_model()
        gpu, host = torch.cuda.mem_get_info()[0] / 2 ** 30, host_available_gb(pathlib.Path("/proc/meminfo").read_text())
        workers = workers_for(gpu, host)
        job.a.decode_procs = workers + 1
        rec = {"workers": workers, "chosen_by": "free memory with S, F and the working model loaded (C48)", "free_gpu_gb": round(gpu, 2),
               "free_host_ram_gb": round(host, 2)}
    job.dump(readers=rec)
    return rec


def refs(job) -> tuple:
    """S, F and F again, on `check`. The second F read shows drift."""
    closed = ["closed-form"]
    s = job.bank(Cand("R1.S", ["reference:S"], closed, "reference:S", state=job.s, N=0))
    # the empty patch, committed once as stage A's first entry after S: S read a second time, so its break rate is the floor of every
    # later break rate (review of 2026-11-08, U6)
    job.bank(Cand("R1.empty", ["empty"], closed, "closed-form:empty", patch=M.Patch(), cap=0, pick=False), reread=True)
    f = job.bank(Cand("R1.F", ["reference:F"], closed, "reference:F", state=job.f, N=A.all_entries(job.s)))
    again = job.bank(Cand("R1.F2", ["reference:F", "repeat"], closed, "reference:F", state=dict(job.f), N=A.all_entries(job.s), pick=False), reread=True)
    rows_f, rows_f2 = job.rows_check["R1.F"], job.rows_check["R1.F2"]
    same = sum(a["generated"] == b["generated"] for a, b in zip(rows_f, rows_f2)) / len(rows_f)
    return s, f, {"C_first": f["C_check"], "C_second": again["C_check"], "items_equal": same}


def published_reads(job) -> dict:
    """Item 1: `fold` and `decode` on published words for S and F, on the same 12 tasks."""
    folder = job.round_file("published")
    items = I.load_set(job.bank_dir / "published.jsonl")
    out = {}
    for name, state in (("S", job.s), ("F", job.f)):
        _, totals = job.read(items, state, f"published_{name}", folder)
        out[f"decode_{name}"] = totals["C"]
        rows_ffold, totals_ffold = Z.score_set(lib._use(state), job.tok, items, Z.ffold)
        rows_fold = job.reader().published()
        J.write_rows(rows_fold, folder / f"items_fold_{name}.parquet")
        out[f"fold_{name}"] = float(np.mean([100.0 * np.mean([r["correct"] for r in rows_fold if r["task"] == t]) for t in sorted({r["task"] for r in rows_fold})]))
        out[f"ffold_{name}"] = totals_ffold["C"]
        out[f"fold_agree_{name}"] = fold_agreement(rows_fold, rows_ffold)
    return out


def fold_agreement(fold: list, ffold: list) -> float:
    """Share of items where OLMES and our own folded read agree, matched by order within each task (NOTES_core's open check)."""
    same, total = 0, 0
    for t in sorted({r["task"] for r in ffold}):
        left, right = [r for r in fold if r["task"] == t], [r for r in ffold if r["task"] == t]
        assert len(left) == len(right), f"{t}: {len(left)} OLMES documents against {len(right)} items"
        same += sum(bool(a["correct"]) == bool(b["correct"]) for a, b in zip(left, right))
        total += len(left)
    return same / total


def swap_cand(job, name: str, state: dict) -> Cand:
    """A swap that fits on the ladder is a real sparse patch of the entries that differ. A larger one is a reference at all its entries."""
    changed = A.changed_support(job.s, state)
    n = A.count(changed)
    base = dict(id=f"R1.swap.{name}", chain=[f"swap:{name}"], tools=["closed-form"], family="closed-form:swap")
    if n <= job.rungs[-1]:
        return Cand(**base, patch=A.labelled(M.patch_from_support(changed, state), "closed-form"), cap=job.rungs[-1])
    return Cand(**base, state=state, N=n)


def swaps(job) -> dict:
    """Item 3. Single, leave-one-out and the empty swap, plus a shuffled patch of each single swap."""
    states = A.swap_states(job.s, job.f)
    assert M.state_root(states["empty"]) == job.s_root, "an empty swap must equal S by hash"
    out = {name: job.bank(swap_cand(job, name, st), reread=name == "empty") for name, st in states.items()}
    twins = {}
    for part in M.PARTS:
        twin_state = M.twin(job.s, states[f"single_{part}"], job.a.seed)
        twins[part] = job.bank(Cand(f"R1.swap.twin_{part}", [f"swap:{part}", "twin"], ["closed-form"], "closed-form:swap_twin", state=twin_state,
                                    N=out[f"single_{part}"]["N"], pick=False), reread=True)
    return {"rows": out, "twins": twins}


def alpha_line(job, name: str, parts) -> dict:
    """Item 4, as references with N reported as all entries. α = 0 equals S by hash, so it costs no read."""
    n = A.all_entries(job.s, parts)
    states = A.alpha_states(job.s, job.f, parts)
    assert M.state_root(states[0.0]) == job.s_root, "α = 0 must equal S by hash"
    line = {}
    for alpha, state in states.items():
        if alpha > 0:
            row = job.bank(Cand(f"R1.alpha.{name}.{alpha:.1f}", [f"dose:{alpha:.1f}", f"parts:{name}"], ["closed-form"], f"closed-form:alpha_{name}", state=state, N=n))
            line[alpha] = row["G_check"]
    return line


def scalar(job) -> dict:
    """§3.5: every candidate on `dev`, the best read on `check`. Its gain prints beside every entry."""
    done = job.existing("R1.scalar")
    if done:
        return done
    items = lib._stratified(SCALAR_ITEMS)
    reads = []
    for c in A.scalar_candidates(job.s, items):
        reads.append({**{k: c[k] for k in ("tensor", "flat", "sign", "dose")}, "C_dev": job.dev_score(c["patch"], items), "patch": c["patch"]})
    best = max(reads, key=lambda r: (r["C_dev"], r["tensor"], r["flat"], r["sign"], r["dose"]))
    job.write_json("scalar_reads.json", [{k: v for k, v in r.items() if k != "patch"} for r in reads])
    return job.bank(Cand("R1.scalar", ["scalar"], ["gradient"], "gradient:scalar", patch=best["patch"], cap=1,
                         config={k: best[k] for k in ("tensor", "flat", "sign", "dose")}))


def row_reference(job) -> dict:
    """§3.5 `row`, one fit on the rows of the four bytes together."""
    done = job.existing("R1.row")
    if done:
        return done
    patch, record = A.reset_fit(A.row_support(job.shapes), job.fit_cfg())
    return job.bank(Cand("R1.row", ["row", "fit"], ["gradient"], "gradient:row", patch=patch, cap=patch.size(), record=record, config={"bytes": A.ROW_BYTES.decode()}))


def gains_reference(job, cap: int, name: str, cfg: dict) -> dict:
    done = job.existing(f"R1.gains.{name}")
    if done:
        return done
    patch, record = A.gains_only(job.shapes, cap, job.dev, cfg)
    return job.bank(Cand(f"R1.gains.{name}", ["gains", "fit"], ["gradient"], "gradient:gains", patch=patch, cap=cap, record=record))


def forced_mask(model, tok, item: dict) -> list:
    """The predictor's parse, with a boundary after each byte inside quoted words and the answer. Input as in `ffold`."""
    ids = Z.prompt_ids(tok, item["context"]) + [b + Z.OFFSET for b in item["gold"].encode("utf-8")] + [Z.NEWLINE_ID]
    mask = Z.predictor_mask(model, torch.tensor([ids], device=model.device))[0].tolist()
    inside = False
    for i, x in enumerate(ids):
        if x == QUOTE_ID:
            inside = not inside
        elif inside:
            mask[i] = True
    return mask


def ffold_pair(model, tok, items: list) -> tuple:
    plain, forced, bits_plain, bits_forced = [], [], [], []
    for item in items:
        mask = forced_mask(model, tok, item)
        plain.append(Z.ffold(model, tok, item))
        forced.append(Z.ffold(model, tok, item, mask))
        text = item["context"] + item["gold"]
        bits_plain.append(Z.joint(model, tok, text))
        bits_forced.append(Z.joint(model, tok, text, mask))
    return plain, forced, float(np.mean(bits_plain)), float(np.mean(bits_forced))


def forced_read(job, published: list) -> dict:
    """Item 6, on `dev` and published. S decides the outcome row, F is the same read on the other side. A mask that moves no probability
    is a broken instrument, so the positive control is the share of items whose gold probability moved."""
    out = {}
    for label, items in (("dev", job.dev), ("published", published)):
        for name, state in (("S", job.s), ("F", job.f)):
            t0 = time.time()
            model = lib._use(state)
            plain, forced, bits_plain, bits_forced = ffold_pair(model, job.tok, items)
            job.count("forced", 2 * len(items), t0)
            moved = sum(a["gold_prob"] != b["gold_prob"] for a, b in zip(plain, forced)) / len(items)
            se = 100.0 * (R.discordance(forced, plain) / len(items)) ** 0.5
            rise = Z.totals(forced)["C"] - Z.totals(plain)["C"]
            if label == "dev":
                se = Z.bootstrap_pair(forced, plain, R.BOOT_DRAWS, R.BOOT_SEED)["se"]
            out[f"{label}_{name}"] = {"plain": Z.totals(plain)["C"], "forced": Z.totals(forced)["C"], "rise": rise, "se": se, "bits_plain": bits_plain,
                                      "bits_forced": bits_forced, "moved_share": moved}
            J.write_rows(forced, job.round_file(f"forced_{label}_{name}.parquet"))
    out["route"] = R.forced_route(out["dev_S"]["rise"], out["dev_S"]["se"])
    out["positive_control"] = out["dev_S"]["moved_share"] > 0
    return out


def disagreement(job) -> dict:
    """Item 8: K6's table on `dev`, per task and overall."""
    rows = lib.disagree(job.dev)
    tasks = {x["id"]: x["task"] for x in job.dev}
    by_task = {t: R.disagreement_read([r for r in rows if tasks[r["id"]] == t]) for t in sorted(set(tasks.values()))}
    return {"all": R.disagreement_read(rows), "tasks": by_task}


def kl_line(job) -> float:
    """§5 `kl_line`, fixed on the control: KL(S ‖ F) on ordinary text. A fit that drifts past F's own distance has left the anchor."""
    rows = lib._fit_rows("d_o", B.ordinary_row)[:KL_ROWS]
    values = []
    for at in range(0, len(rows), 8):
        batch = rows[at:at + 8]
        b, t = B.positions(batch)
        values.append(float(B.kl_full(B.teacher_logits(lib.model("S"), batch, b, t), B.teacher_logits(lib.model("F"), batch, b, t))))
    return float(np.mean(values))


def save_svd(job, rank: A.Rankings) -> None:
    """`svd/` of the editor's data folder: all singular values, and the top 16 factors per tensor."""
    if rank.table is None:
        rank.table = A.svd_table(job.s, job.f, job.a.device)
    folder = job.root / "svd"
    folder.mkdir(exist_ok=True)
    (folder / "sigma.json").write_text(json.dumps({r["tensor"]: r["S"].tolist() for r in rank.table}))
    arrays = {}
    for r in rank.table:
        arrays[f"U::{r['tensor']}"], arrays[f"V::{r['tensor']}"] = r["U"][:, :16].numpy(), r["V"][:, :16].numpy()
    np.savez_compressed(folder / "factors.npz", **arrays)
    rank.table = None        # 8.4 GB of host memory on Bolmo (U, σ, V of 169 tensors); the Keep curve has read it, nothing after does


def keep_curve(job, rank: A.Rankings, rungs: list) -> list:
    """Item 7. A selector with no legal patch at a patch size is skipped and reported (§3.7)."""
    skipped = []
    for rung in rungs:
        for selector in A.SELECTORS:
            patch = rank.keep(selector, rung)
            if patch is None:
                skipped.append({"selector": selector, "rung": rung})
                continue
            job.bank(Cand(f"R1.keep.{selector}.{rung}", [FIT_CHAIN[selector], "keep"], ["closed-form"], f"closed-form:{selector}", patch=patch, cap=rung, pick=False))
        job.dump(curve_rung=rung)
    return skipped


def class_n(job) -> list:
    return [r for r in W.entries(job.root) if r["class"] == "N" and not r["reference"]]


def rates(job) -> dict:
    return {k: job.items_read[k] / job.seconds[k] for k in job.seconds if job.seconds[k] > 0}


def layer_map(job) -> dict:
    """v2.5 item 9 (H2): body layers from F into S, single and last k, on `dev` by the job's dev scorer, no `check`, nothing saved
    as an entry. Written to the results-table root for the editor's data folder, with the state hash of each read."""
    done = job.root / "layer_map.json"
    if done.exists():
        return json.loads(done.read_text())
    n = A.layer_count(job.shapes)
    reach = n if LAYER_MAP_LAYERS is None else min(LAYER_MAP_LAYERS, n)
    s_dev = job.base["dev"]["C"]
    out = {"n_layers": n, "layers_read": reach, "S_dev": s_dev, "single": {}, "last_k": {}, "roots": {}}
    folder = job.out / "layer_map"
    for i in range(reach):
        state = A.compose_layers(job.s, job.f, [i])
        _, tot = job.read(job.dev, state, f"single_{i}", folder, job.dev_scorer)
        out["single"][str(i)], out["roots"][f"single_{i}"] = tot["C"] - s_dev, M.state_root(state)
    for k in range(1, reach + 1):
        state = A.compose_layers(job.s, job.f, range(n - k, n))
        _, tot = job.read(job.dev, state, f"last_{k}", folder, job.dev_scorer)
        out["last_k"][str(k)], out["roots"][f"last_{k}"] = tot["C"] - s_dev, M.state_root(state)
    done.write_text(json.dumps(out, indent=1))
    return out


def slice_keep(job, rank: A.Rankings, s50) -> dict:
    """v2.5 item 10 (H3): at S50 and one decade down, the same top-‖Δ(n)‖ neurons as gate-projection rows only, up-projection rows only, down-projection columns only."""
    if s50 is None:
        return {"note": "no S50: slices wait for stage B", "rungs": []}
    rungs = [s50] + [r for r in (max((x for x in job.ladder if x <= s50 / 10), default=None),) if r]
    out = {"rungs": rungs}
    for rung in rungs:
        rows = rank.neurons("norm", rung)
        if rows is None:
            out[str(rung)] = None
            continue
        out[str(rung)] = {}
        for part, short in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
            patch = A.labelled(M.patch_from_support(A.slice_support(rows, job.shapes, part), job.f), "closed-form")
            row = job.bank(Cand(f"R1.slice.{short}.{rung}", ["rank:norm", f"slice:{short}", "keep"], ["closed-form"], f"closed-form:slice_{short}",
                                patch=patch, cap=rung, pick=False))
            out[str(rung)][short] = {"G_dev": row["G_dev"], "G_check": row["G_check"], "N": row["N"]}
    return out


def o_reads(job) -> dict:
    """v2.5 item 11, W2's ceiling: O, O with F's body, and the midpoint, by token_decode on `dev`."""
    done = job.root / "o_reads.json"
    if done.exists():
        return json.loads(done.read_text())
    o = lib.state("O")
    if not any(M.BODY_KEY.match(k) for k in o):
        out = {"note": "O holds no body tensors on this core, so there is nothing to graft (the dry run's fake); the real O has 16 body layers"}
        done.write_text(json.dumps(out, indent=1))
        return out
    o_model = lib.model("O")
    if job.a.core == "real":
        otok, scorer = lib.core.models.tokenizer_for("token_1b", o_model), Z.token_decode
        out = {}
    else:
        otok, scorer = lib.tokenizer(), Z.decode
        out = {"note": "fake core: O is a Bolmo-shaped stand-in, read by decode; the real O is read by token_decode"}
    grafted = M.graft_body(o, job.f)
    folder = job.out / "o_reads"
    folder.mkdir(parents=True, exist_ok=True)
    for name, state in (("O", o), ("O_with_F_body", grafted), ("O_with_F_body_alpha_0.5", M.dose(o, grafted, 0.5))):
        t0 = time.time()
        M.load_state(o_model, state)
        rows, tot = Z.score_set(o_model, otok, job.dev, scorer)
        J.write_rows(rows, folder / f"items_{name}.parquet")
        job.count(f"o_{name}", len(job.dev), t0)
        out[name] = tot["C"]
    del o_model
    lib._models.pop("O")
    lib._states.pop("O")
    torch.cuda.empty_cache()
    out["O_freed"] = "O's model left the GPU and O's state left host memory here, before the reads that follow (C48)"
    done.write_text(json.dumps(out, indent=1))
    return out


def neuron_map(job) -> dict:
    """v2.5 item 12: the strongest contexts per sign of the top neurons on S and F, for the editor's data folder (§9.2). v2.6: the
    chosen list is the top 300 by copy effect (adoption A2), the ‖Δ(n)‖ list kept as the labelled comparison."""
    out_dir = job.root / "neurons_topk"
    if (out_dir / "F.json").exists():
        return json.loads((out_dir / "summary.json").read_text())
    copy = json.loads((out_dir / "copy_effect.json").read_text())
    which = copy["Y30"]["neuron_map_ranking"]          # C61: the margin ranking when the gained − lost ranking cannot be read
    chosen = [{**copy["rows"][k], "why": ["copy_effect" if which == "ranking" else "copy_effect_margin"]} for k in copy[which][:NEURON_MAP_TOP]]
    t0 = time.time()
    summary = NM.build(lib, Z, out_dir, n_docs=NEURON_MAP_DOCS, chosen=chosen)
    summary["chosen_by"] = which
    summary["seconds"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


# ------------------------------------------------------------------------------------------------ stage A's opening reads, SPEC v2.6 §8
# In the SPEC's order, before item 1: the one-ulp read (adoption A1), the DARE sample (A17), the check of `attribution` (A18), the
# copy-effect map (A2), the position-dependent graft (A3), the per-neuron scaling fit (A4), the direction read (A5), the gate-row
# ablation (A6), the keystone count (A13), and openings O1 and O2. A16 needs the layer map and runs after it. Every read keeps its
# record in rounds/R1/stage_a_<read>.json, written after each of its steps, so a killed job keeps what it read and a relaunch skips it.
# Reads tied to a preliminary number run on the 1,200 published items `look2` read; the others on `dev`. Every scored state carries
# its realized change (SPEC §3.8) on the probe items with a gold answer, and every random comparison is scaled by the dose that
# matches the realized change of the patch it is compared with; its unscaled score is kept beside it.

NORM_KEY = "model.norm.weight"
DARE_FRACTIONS = (0.001, 0.01)
SEEDS = {"dare_0.001": 17001, "dare_0.01": 17010, "random_0.001": 17101, "random_0.01": 17110, "copy_set": 2002, "a18": 18018,
         "a4_random": 4004, "direction": 5005, "a6_random": 6006, "a13_random": 13013, "o5": 5050}
COPY_SET = 50              # the copy-effect set: `dev` items of the ten generation tasks that F gets right and S wrong (C50)
CANDIDATES = 150           # per list of the copy-effect map's candidates; `--copy-candidates` sets it (the rehearsal passes 20)
TOP_ATTRIBUTION = 20       # a neuron counts for the second list when it is in the top 20 of `attribution` on one item and layer
A18_MIN_ABOVE, A18_ITEMS, A18_TOP = 200, 3, 25   # SPEC §3.8 (C50): 200 neurons above the spread decide; up to 3 items; top-25 overlap
A18_NEURONS = None         # neurons A18 ablates per item: every neuron of the layer; the GPU smoke test (bytegraft_gpu_smoke) sets 64
A18_LAYERS = (0, 5, 10)    # O14 (SPEC C57, Y39): the check again at these body layers, on the item that decided the last layer, default environment
# Y41 (SPEC §15, v2.7 addendum), written on 2026-11-09 before any data on the all-row read (O16, C60); layer 0 is recorded without a prediction.
Y41 = ("the all-row Spearman of `attribution` (each neuron's sum over the body rows up to the deciding row) against exact all-row ablation is "
       "at least 0.7 at each of body layers 5, 10 and 15 for the gold target. Refuted at any of them below 0.7: then the first-order read cannot "
       "rank neurons by what a weight change does there, and an editor ranks with `copy_effect` and exact all-row ablation.")
# Y39 (SPEC §15, v2.7 addendum), written on 2026-11-09 before any data on these layers; kept in the record beside the numbers.
Y39 = ("Spearman of `attribution` against exact ablation is at least 0.7 at each of body layers 0, 5 and 10, on the item that decided the "
       "last layer. Refuted at any layer below 0.7: then first-order attribution cannot rank neurons there and an editor must use exact "
       "ablation at those layers.")
# Y42 (SPEC §15, v2.7 addendum), written on 2026-11-09 before any data on the split body swap (opening O17, C62).
Y42 = ("each of the two partial swaps recovers less than a third of the body swap's gain: C below 30.0 on the 1,200 published items (S 23.83, "
       "S with F's body 42.3). Refuted if either reaches half the gain, C at or above 33.1: if the MLP-only swap does, a patch of MLP neurons has "
       "a direct path; if the attention-only swap does, the skill sits mostly in attention, and the patch's restriction to MLP neurons comes back "
       "to the coordinator before round 2 with this number.")
Y42_BELOW, Y42_REFUTED_AT = 30.0, 33.1
LOOK2_S_C, LOOK2_BODY_C = 23.83, 42.3      # Y42's lines come from these: `look2` metrics, twin_S and twin_swap_body C_decode on the 1,200
BODY_SPLIT = ("attention", "mlp")
OFFER_AT = lib.ATTRIBUTION_AT   # SPEC §3.8: below this Spearman `attribution` is not offered to the editor
KEYSTONE_DRAWS = 10        # a random comparison set holding a keystone neuron is drawn again, at most this many draws (stage A review C5)
FIT_NEURONS = 300          # adoption A4
DIRECTION_LAYER, DIRECTION_ROWS, DIRECTION_DOCS, DIRECTION_BYTES = 8, 5, 10_000, 128
KEYSTONE_TOP = 300         # neurons of largest mean |activation| per family prompt, before the intersection
KEYSTONE_FAMILIES = ("contains_word", "spell", "ins_word", "del_word", "sub_word", "swap_word")   # no word-level spell task exists
D_O_DOCS, D_O_BYTES = 64, 512   # the loss on ordinary text of adoption A13
DOSE_TOL, DOSE_PASSES = 0.05, 8
Y30_NONZERO = 50           # C61: Y30 is read on the gained − lost ranking only when this many candidates have a nonzero score
TWIN = "s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/"   # look2's stored decode rows of S and F on the 1,200
DECIDE_TOL = 1e-4          # SPEC C53: "equal" holds every item within this in probability
MEDIAN_DLOGP, P99_DLOGP, MARGIN_LINE = 0.005, 0.05, 0.1     # SPEC C53: "equal within float rounding" (review of 2026-11-09, U1)
PASSING = ("equal", "equal within float rounding")
TIED_SHARE = 0.0025        # review of 2026-11-09 on C56, U2: at most max(3, this share of the reads compared) tied reads count as rounding
DIAGNOSTIC_PER_TASK, DIAGNOSTIC_SEED = 5, 20261109   # SPEC C53's ieee diagnostic and O10's F checks: 5 items per task by this seed (review of 2026-11-09, N2)
CHECK_ITEMS = 6            # per task: A3's check on 72 items (SPEC §8)
GRAFT_TOL = 1e-5           # A3's check: two reads that must be one read agree in every gold probability within this


def per_task_draw(items: list, per_task: int | None = None, seed: int = DIAGNOSTIC_SEED) -> list:
    """`per_task` items of each task (DIAGNOSTIC_PER_TASK when None, read at the call; all of a task with fewer), drawn by `seed`, in the
    order of `items` (review of 2026-11-09, N2: the first 50 of the 1,200 are all `contains_char`, read at j = 0)."""
    per_task = DIAGNOSTIC_PER_TASK if per_task is None else per_task
    rng, by_task = random.Random(seed), {}
    for x in items:
        by_task.setdefault(x["task"], []).append(x["id"])
    chosen = {i for t in sorted(by_task) for i in rng.sample(by_task[t], min(per_task, len(by_task[t])))}
    return [x for x in items if x["id"] in chosen]


def free_memory() -> dict:
    """Free GPU memory (None on a CPU) and the host's MemAvailable (None without /proc/meminfo), in GB, now."""
    meminfo = pathlib.Path("/proc/meminfo")
    return {"free_gpu_gb": round(torch.cuda.mem_get_info()[0] / 2 ** 30, 2) if torch.cuda.is_available() else None,
            "free_host_ram_gb": round(host_available_gb(meminfo.read_text()), 2) if meminfo.exists() else None}


class Part:
    """One read's record, written after each step and pushed with the results table: rounds/R1/stage_a_<name>.json, or `path`. The file
    carries the read's version (`J.RECORD_VERSIONS`); a saved file of another version is set aside and every step runs again, and the
    new file lists what it replaced (`J.load_record`)."""

    def __init__(self, job, name: str, path=None):
        self.job, self.name, self.path = job, name, path if path is not None else job.round_file(f"stage_a_{name}.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        saved, self.replaced = J.load_record(job, self.path, name)
        self.rec = saved if saved is not None else {}

    def step(self, key: str, fn):
        if key not in self.rec:
            self.rec[key] = fn()
            self.path.write_text(json.dumps(J.versioned(self.name, self.rec, self.replaced), indent=1, sort_keys=True, default=str))
            self.job.dump(stage_a=f"{self.path.relative_to(self.job.root)}.{key}")
            self.job.push()
        return self.rec[key]


def folder_of(job, read: str, check: bool = False):
    """`dev` and published rows sit in the round's folder; `check` rows sit in archive/, which no editor's data folder copies."""
    return job.root / "archive" / f"R1.stage_a.{read}" if check else job.round_file("stage_a") / read


def rows_at(job, read: str, label: str, check: bool = False) -> list:
    return J.load_rows(folder_of(job, read, check) / f"items_{read}.{label}.parquet")


def changed(base: list, rows: list) -> int:
    """Items whose generated bytes differ, matched by id."""
    by = {r["id"]: r for r in base}
    assert set(by) == {r["id"] for r in rows} and len(by) == len(rows), "a pair needs the same items"
    return sum(by[r["id"]]["generated"] != r["generated"] for r in rows)


def right_wrong(rows: list) -> list:
    """One row scored right and one scored wrong, with the end of the prompt and the output (MISSION.md working rule 5)."""
    out = []
    for want in (True, False):
        r = next((r for r in rows if bool(r["correct"]) == want), None)
        if r is not None:
            out.append({"id": r["id"], "task": r["task"], "prompt_tail": bytes(r["prompt"])[-80:].decode("utf-8", "replace"),
                        "gold": bytes(r["gold"]).decode("utf-8", "replace"), "generated": bytes(r["generated"]).decode("utf-8", "replace"),
                        "correct": bool(r["correct"])})
    return out


def scored(job, items: list, state, read: str, label: str, base=None, check: bool = False, scorer=Z.decode_both) -> dict:
    """One read by `decode`, rows saved inside the loop. C, per-task C (opening O4), and against `base` rows the gain G, per-task G and
    the count of items whose output changed."""
    d = folder_of(job, read, check)
    rows, tot = job.read(items, state, f"{read}.{label}", d, scorer)
    if check:
        job.push(f"R1.stage_a.{read}")
    rec = {"C": tot["C"], "tasks": tot["tasks"], "n": tot["n"], "stops": tot["stops"], "rows": str((d / f"items_{read}.{label}.parquet").relative_to(job.root))}
    if base is not None:
        b = Z.totals(base)
        rec.update(G=tot["C"] - b["C"], G_tasks={t: tot["tasks"][t] - b["tasks"][t] for t in tot["tasks"]}, changed=changed(base, rows))
    if not check:
        rec["samples"] = right_wrong(rows)
    return rec


def probe_set() -> list:
    return [x for x in lib.probe_items() if x["gold"] is not None]


def realized(theta, base: str = "S") -> dict:
    """`lib.realized_change` on the probe items with a gold answer, the fixed item set named in every record (SPEC §3.8)."""
    return {**lib.realized_change(theta, probe_set(), base), "base": base, "item_set": "probe items with a gold answer"}


def realized_hooked(make_hooks) -> dict:
    """The realized change of S under hooks on the working model (a position graft, an added direction)."""
    lib.reset()
    handles = make_hooks()
    try:
        return realized(lib.state("S"))
    finally:
        for h in handles:
            h.remove()


def dose_match(realized_at, target: dict) -> dict:
    """The dose α at which a comparison's realized change equals that of the patch it is compared with (`target`, the patch's
    `realized_change` record) within DOSE_TOL (SPEC §3.8), α above 1 allowed, at most
    DOSE_PASSES reads. From α = 1 it steps by α ← α · target / realized, as `energy_match` in infra/pg/n13_arms.py (branch
    clean-neurons, commit dd0556111) steps by sqrt(intended / realized) for a weight energy (a residual-stream norm is first order in α,
    so the ratio is not square-rooted); once one read falls below the target and one above, it interpolates log α against log realized
    between the closest pair, since the dry run's fake showed the first-order step overshooting both ways. At each dose both sides are
    the mean residual change over one item set, the items whose parse both the patch and the comparison at that dose keep (`per_item`
    of `lib.realized_change`; review C7 of the instruments review, C4 of the stage A review), whose count each pass records. A comparison
    left outside the band is recorded as not matched, and its score does not count (`counts` false); so is a dose at which no item keeps
    the parse on both sides, with the reason `no_item_keeps_both_parses` (review of 2026-11-09, U3)."""
    want = target["per_item"]
    if not want or sum(want.values()) <= 0:
        raise ValueError(f"the patch to match moves the residual stream by {target['total']} on the items that keep the base's parse")
    alpha, passes, below, above = 1.0, [], None, None
    for _ in range(DOSE_PASSES):
        r = realized_at(alpha)
        both = sorted(set(want) & set(r["per_item"]))
        if not both:               # review of 2026-11-09, U3: recorded as not matched, so its score does not count, and the job goes on
            passes.append({"alpha": alpha, "items_both": 0, "parse_differs": r["parse_differs"]})
            return {"alpha": alpha, "matched": False, "reason": "no_item_keeps_both_parses", "target": None, "items_both": 0, "passes": passes, "realized": None}
        goal, total = sum(want[i] for i in both) / len(both), sum(r["per_item"][i] for i in both) / len(both)
        if total <= 0 or goal <= 0:
            raise ValueError(f"at dose {alpha} the comparison moves {total} and the patch {goal} on the {len(both)} items both keep, so no dose matches")
        ratio = total / goal
        passes.append({"alpha": alpha, "total": total, "target": goal, "ratio": ratio, "items_both": len(both), "parse_differs": r["parse_differs"]})
        if abs(ratio - 1) <= DOSE_TOL:
            return {"alpha": alpha, "matched": True, "target": goal, "items_both": len(both), "passes": passes, "realized": r}
        if ratio < 1 and (below is None or alpha > below[0]):
            below = (alpha, ratio)
        if ratio > 1 and (above is None or alpha < above[0]):
            above = (alpha, ratio)
        if below is None or above is None:
            alpha /= ratio
        else:
            (a0, r0), (a1, r1) = below, above
            alpha = math.exp(math.log(a0) + (0 - math.log(r0)) * (math.log(a1) - math.log(a0)) / (math.log(r1) - math.log(r0)))
    best = min(passes, key=lambda p: abs(p["ratio"] - 1))
    return {"alpha": best["alpha"], "matched": False, "target": best["target"], "items_both": best["items_both"], "passes": passes, "realized": None}


def spearman(a, b) -> float:
    """Spearman's rank correlation with average ranks for ties."""
    def ranks(v):
        v = np.asarray(v, dtype=np.float64)
        r = np.empty(len(v))
        r[np.argsort(v, kind="mergesort")] = np.arange(len(v), dtype=np.float64)
        _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (np.bincount(inverse, weights=r) / counts)[inverse]
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def neuron_order(s: dict, f: dict) -> list:
    """Every body neuron as (‖Δ(n)‖², layer, neuron), largest first, ties by layer and index."""
    norms = NM.delta_norms(s, f)
    return sorted(((float(v) ** 2, layer, n) for layer in sorted(norms) for n, v in enumerate(norms[layer].tolist())), key=lambda r: (-r[0], r[1], r[2]))


def with_neurons(base: dict, donor: dict, neurons, scale: float = 1.0) -> dict:
    """`base` plus scale × (donor − base) on the gate row, up row and down column of each (layer, neuron); at scale 1 the donor's values."""
    out, by = dict(base), {}
    for layer, n in neurons:
        by.setdefault(int(layer), []).append(int(n))
    for layer, ns in by.items():
        cols = torch.tensor(sorted(set(ns)))
        for part in ("gate_proj", "up_proj", "down_proj"):
            name = A.BODY_NEURON.format(layer, part)
            t = base[name].clone()
            b, d = (base[name][:, cols], donor[name][:, cols]) if part == "down_proj" else (base[name][cols], donor[name][cols])
            new = d.clone() if scale == 1 else (b.double() + scale * (d.double() - b.double())).to(t.dtype)
            if part == "down_proj":
                t[:, cols] = new
            else:
                t[cols] = new
            out[name] = t
    return out


def zero_slice(base: dict, neurons, part: str) -> dict:
    """`base` with the `part` slice ("gate_proj" rows or "down_proj" columns) of each (layer, neuron) set to zero."""
    out = dict(base)
    for layer, n in neurons:
        name = A.BODY_NEURON.format(layer, part)
        if out[name] is base[name]:
            out[name] = base[name].clone()
        if part == "down_proj":
            out[name][:, n] = 0
        else:
            out[name][n] = 0
    return out


def random_neurons(order: list, k: int, seed: int, exclude=(), layers=None) -> list:
    """k neurons drawn uniformly with `seed` from `order`, outside `exclude` and inside `layers` when given, sorted."""
    skip = {tuple(x) for x in exclude}
    pool = [(layer, n) for _, layer, n in order if (layer, n) not in skip and (layers is None or layer in layers)]
    if len(pool) < k:
        raise ValueError(f"{k} random neurons asked from a pool of {len(pool)}")
    return sorted(random.Random(seed).sample(pool, k))


def fair_random(order: list, k: int, seed: int, keys, exclude=(), layers=None) -> tuple:
    """`random_neurons` with seed, seed + 1, ... until the set holds no keystone neuron of `keys` (adoption A13; stage A review C5),
    at most KEYSTONE_DRAWS draws; past that the last draw stands, recorded with the keystones it holds. Returns (neurons,
    {"draws", "seed", "keystones": the count of keystone neurons in the set})."""
    keys = {tuple(x) for x in keys}
    for i in range(KEYSTONE_DRAWS):
        rand = random_neurons(order, k, seed + i, exclude, layers)
        held = len(keys & set(rand))
        if held == 0:
            break
    return rand, {"draws": i + 1, "seed": seed + i, "keystones": held}


def mlp_entries(s: dict) -> int:
    return sum(v.numel() for k, v in s.items() if M.NEURON_KEY.match(k))


def compared(job, part: Part, name: str, items: list, base_rows: list, base_state: dict, theta: dict, target: dict, read: str,
             base: str = "S", **extra) -> dict:
    """A random comparison: its unscaled score, the dose that matches the realized change record `target` of the patch it is compared
    with (base `base`), and its score there."""
    part.step(f"{name}_unscaled", lambda: {**scored(job, items, theta, read, f"{name}_unscaled", base_rows), "realized": realized(theta, base), **extra})
    match = part.step(f"{name}_dose", lambda: dose_match(lambda a: realized(M.dose(base_state, theta, a), base), target))
    return part.step(name, lambda: {**scored(job, items, M.dose(base_state, theta, match["alpha"]), read, name, base_rows), "alpha": match["alpha"],
                                    "matched": match["matched"], "counts": match["matched"], "realized": match["realized"], "target": match["target"],
                                    "items_both": match["items_both"]})


# --- the reads ---------------------------------------------------------------------------------------------------------------
def published_1200(job) -> list:
    """The 1,200 published items `look2` read: 100 per task by its seed from the item-set folder's published set."""
    return LOOK2.select_published(I.load_set(job.bank_dir / "published.jsonl"), LOOK2.PER_TASK)


def twin_rows(job, name: str) -> dict:
    """`look2`'s stored `decode` rows of S or F on the 1,200, by item id, from `--twin` (an S3 prefix or a local folder)."""
    src = getattr(job.a, "twin", None) or TWIN
    path = job.work / f"twin_{name}_decode.parquet"
    if src.startswith("s3://"):
        J.s3("cp", f"{src.rstrip('/')}/twin_{name}_decode.parquet", str(path))
    else:
        path = pathlib.Path(src) / f"twin_{name}_decode.parquet"
    return {r["id"]: r for r in J.load_rows(path)}


# Y36 (SPEC §15, v2.7 addendum), written on 2026-11-09 before any Bolmo data on this read; kept in the record beside the counts.
Y36 = ("the predictor's bit at C-1 with the space ahead equals the forced step's class on at least 90% of the spaced items, for S and for F, "
       "since the forced class at C-1 is a boundary and Bolmo's predictor marks a boundary before a space in ordinary text. Refuted if "
       "agreement is below 70% for either model; then every item is scored on a parse at C-1 the predictor would not make, and the next read "
       "is C of S and F by `ffold` under the predictor's own mask against `decode`.")


def predictor_bit(m, ids: torch.Tensor, at: int) -> bool:
    """The boundary predictor's own bit at position `at` of `ids`, from one predictor forward (the local encoder alone) on all of `ids`.
    `_decide` runs the predictor on the prompt only, so this is one more predictor forward per item it is asked for. Under C51 the
    input is the prompt plus gold[:j*]; the bit at C-1 reads the states at C-1 and C only, so on any input that holds the gold's leading
    space at C it is the bit read on the prompt plus that space.

    Read from `modeling_bolmo.py` (Bolmo-1B 452690a8; one file by md5 across the Bolmo repos, RESEARCH_bolmo.md): the predictor's
    bit at byte t compares the encoder's state at t with the state at t+1 (`boundary_predictor_lookahead` 1, :385-389; a boundary when
    the cosine is below 0, the `sample:0` rule of `utils_bolmo.py:13`), and the last position of any input gets no boundary (:400,
    :753). `generate` runs the predictor on the prompt (:1284), drops its bit at the last prompt byte C-1 (:1294), and takes the class
    at C-1 from a forced first step on row C-2: every logit but that byte's two classes is set to -100,000 (:1393) and the argmax picks
    (:1406), so the boundary form wins only when its logit is strictly larger, `_decide`'s rule at C-1. After that step the predictor
    does not run again; each later bit is the boundary form of the generated id. So on the prompt plus the gold's space (C+1 ids), the
    predictor's bit at C-1 is the bit `generate`'s prefill would have kept at C-1 had the space been part of the prompt, and `_decide`
    keeps the forced class."""
    return bool(Z.predictor_mask(m, ids)[0, at])


def rounding_outcome(records: list) -> dict:
    """SPEC C53 (the coordinator's rule of 2026-11-09, before any data; review of 2026-11-09, U1) over comparison records of
    `lib._against_decide` (A3's carry probabilities only). "equal": every item within DECIDE_TOL in probability and every byte and bit
    equal. "equal within float rounding": the median |Δ log p| at most MEDIAN_DLOGP and the 99th percentile at most P99_DLOGP, the byte
    equal on every item whose top-two margin is above MARGIN_LINE logit, and every bit equal where its two-class margin is above it.
    Anything else "differs". The row compared is contested by construction (S's wrong byte beat the gold there), so rounding between
    the cached step kernel and the chunkwise kernel can fail 1e-4 with the convention right: at p = 0.164, p(1 − p) = 0.137, so a logit
    difference of 7.3e-4 moves p by 1e-4. A wrong row or parse moves log p by tenths and moves bytes at large margins.

    SPEC C56 (2026-11-09): bytes and log p are compared only on reads whose bits all agree. A read with a bit disagreement, every one of
    them at or below MARGIN_LINE, is "parse differs at a tied bit": counted, its id listed, its byte and |Δ log p| left out of the
    quantiles and the byte lines, since a byte read on another parse is another read. A bit disagreement above the line still makes the
    outcome "differs". In r1a_2 the forced parse check read "differs" from one such read (published:sub_char:010028, a bit at margin
    4.1e-5 logits, then a different byte). Review of 2026-11-09 on C56 (U2): tied reads count as rounding only up to max(3, 0.25% of the
    reads compared), and with no read left whose bits all agree the outcome is "differs"."""
    if not records:
        return {"outcome": "no item compared", "items": 0}
    bits_off = [(r["id"], b["margin"]) for r in records for b in r.get("bits", []) if b["decide"] != b["row"]]
    bit_hard = sorted({i for i, mg in bits_off if mg > MARGIN_LINE})
    tied = sorted({i for i, _ in bits_off} - set(bit_hard))
    clean = [r for r in records if not any(b["decide"] != b["row"] for b in r.get("bits", []))]
    tied_limit = max(3, TIED_SHARE * len(records))      # review of 2026-11-09 on C56, U2: tied reads are rounding only up to this count
    dl = sorted(r["dlogp"] for r in clean)
    q = {**{str(k): float(np.percentile(dl, k)) for k in (50, 90, 99)}, "max": dl[-1]} if dl else None
    bytes_off = [r for r in clean if r.get("byte_equal") is False]
    byte_hard = [r["id"] for r in bytes_off if r["top_two_margin"] > MARGIN_LINE]
    if all(r["dp"] <= DECIDE_TOL for r in clean) and not bytes_off and not bits_off:
        outcome = "equal"
    elif clean and not bit_hard and not byte_hard and len(tied) <= tied_limit and q["50"] <= MEDIAN_DLOGP and q["99"] <= P99_DLOGP:
        outcome = "equal within float rounding"
    else:
        outcome = "differs"
    return {"outcome": outcome, "items": len(records), "items_bits_agree": len(clean), "dlogp_quantiles_50_90_99_max": q,
            "byte_disagree_below_margin": len(bytes_off) - len(byte_hard), "bit_disagree_below_margin": sum(mg <= MARGIN_LINE for _, mg in bits_off),
            "parse_differs_at_tied_bit": len(tied), "parse_differs_at_tied_bit_ids": tied[:20], "tied_limit": tied_limit,
            "byte_disagree_above_margin_ids": byte_hard[:20], "bit_disagree_above_margin_ids": bit_hard[:20],
            "dlogp_above_99th_line_ids": [r["id"] for r in clean if r["dlogp"] > P99_DLOGP][:20],
            "passes": dict(Counter(str(r["passes"]) for r in records if "passes" in r))}


def tl_dot_error() -> dict:
    """Stage A review U2, in this process's environment: the largest error of one fp32 `tl.dot` of two 64 × 64 blocks against float64,
    relative to the largest entry (`bytegraft_tldot`); None where this process has no Triton or no CUDA."""
    env = os.environ.get("TRITON_F32_DEFAULT")
    if importlib.util.find_spec("triton") is None or not torch.cuda.is_available():
        return {"relative_error": None, "note": "no Triton or no CUDA in this process", "TRITON_F32_DEFAULT": env}
    from infra.aws_pg.jobs import bytegraft_tldot
    return {"relative_error": bytegraft_tldot.relative_error(), "TRITON_F32_DEFAULT": env}


def rounding_child(spec_path: str) -> None:
    """SPEC C53's diagnostic in a process of its own, so TRITON_F32_DEFAULT reaches Triton before any kernel compiles: on the items given,
    S's `decode` in this process against `_decide` at the job's j*, under the C53 rule; and one `tl.dot` against float64. The child loads
    S alone, its tokenizer taken from S (review of 2026-11-09, U1): no F, no working model."""
    spec = json.loads(pathlib.Path(spec_path).read_text())
    lib.boot(spec["lib"])
    for x, (fe, wrong) in zip(spec["items"], spec["given"]):
        lib.given_s_wrong(x, fe, wrong)
    m = lib.model("S")
    tok, records, absent = lib.tokenizer(m), [], 0
    for x, j in zip(spec["items"], spec["j"]):
        r = Z.decode(m, tok, x)
        if bytes(r["generated"])[:j] != x["gold"].encode("utf-8")[:j] or len(r["gold_prob"]) <= j:
            absent += 1
            continue
        records.append({**lib._against_decide(m, x, r, j), "model": "S"})
    pathlib.Path(spec["out"]).write_text(json.dumps({**rounding_outcome(records), "no_stored_position": absent, "models_loaded": sorted(lib._models),
                                                     "tl_dot": tl_dot_error(), "TRITON_F32_DEFAULT": os.environ.get("TRITON_F32_DEFAULT")}, default=str))


def rounding_diagnostic(job, pub: list) -> dict:
    """SPEC C53's diagnostic, which decides nothing and runs after A1 (review of 2026-11-09, N6): `rounding_child` on 5 items per task of
    the 1,200 by a fixed seed (N2) under TRITON_F32_DEFAULT=ieee (both S's decode and `_decide` in that child), beside one `tl.dot` against
    float64 in this job's own environment, with the free GPU and host memory before the child (U1)."""
    items = per_task_draw(pub)
    where = {x["id"]: lib._deciding(x) for x in items}
    spec, out = job.work / "rounding_ieee.json", job.work / "rounding_ieee.out.json"
    given = [list(lib._s_wrong(x)) for x in items]
    spec.write_text(json.dumps({"lib": str(job.work / "lib.json"), "items": items, "j": [where[x["id"]]["deciding_offset"] for x in items],
                                "given": given, "out": str(out)}))
    env = {**os.environ, "TRITON_F32_DEFAULT": "ieee"}
    repo = pathlib.Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = str(repo)
    before = free_memory()
    subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_round1", "--rounding-child", str(spec)], env=env, cwd=repo, check=True)
    return {"items": len(items), "tasks": dict(Counter(x["task"] for x in items)), "seed": DIAGNOSTIC_SEED, "memory_before_child": before,
            "ieee": json.loads(out.read_text()), "tl_dot_default": tl_dot_error(), "decides": "nothing"}


def deciding_row_check(job, pub: list) -> dict:
    """A read before A1 (review of 2026-11-08, U1; review of 2026-11-09, C1; SPEC C53): every per-item instrument rests on `_decide`
    reproducing the row of `generate` that predicts the deciding gold byte j* (SPEC §3.8, C51): S's first wrong answer byte under `decode`,
    or the first gold byte that is not a space when S is right. On the 1,200, for S and F, `_decide` at j* against this job's own `bases`
    rows (written by `generate` in this job's environment, the rows j* came from), per item by `lib._against_decide`: the gold byte's
    probability and |Δ log p|, the byte at j* with the top-two margin, each boundary bit from C-1 on with its two-class margin, and the
    forwards `_decide` took. An item whose row did not write gold[:j*] (F writing another byte first) has no stored position and is
    counted in `no_stored_position`; for S that count must be 0, since j* comes from these same rows, so an S item with no stored
    position stops the job (review of 2026-11-09, C1: a j* one byte late would move every S-wrong item there). The invariant: on every item read by "S's first wrong byte", S's `_decide` pick at j* is not the
    gold byte; a violation where the top-two margin is above MARGIN_LINE is a mismatch (a j* one byte early compares a byte S writes
    right, which the byte comparison passes and this does not). The outcome is SPEC C53's (`rounding_outcome`); "differs" or an invariant
    violation above the margin line writes the ids to rounds/R1/deciding_row_mismatch.json, adds the record to stage_a.json beside what it
    holds, and stops the job before A1, except on a fake core whose `generate` answers from a table, not its forward, where it is
    recorded. The look2 comparison and the C53 diagnostic under TRITON_F32_DEFAULT=ieee run after A1 (`look2_comparison`,
    `rounding_diagnostic`; review of 2026-11-09, N6). Also the items whose deciding parses differ between S and F, and Y36's counts at C-1
    on items whose input holds the gold's leading space. The per-item records go to rounds/R1/stage_a/deciding_rows.jsonl."""
    out = {"rule": "SPEC C53", "compared_with": "this job's bases rows", "tolerance": DECIDE_TOL, "median_dlogp_line": MEDIAN_DLOGP,
           "p99_dlogp_line": P99_DLOGP, "margin_line": MARGIN_LINE}
    out["predictor_bit_at_C1"] = {"prediction": Y36}
    where = {x["id"]: lib._deciding(x) for x in pub}           # S's first errors, from this job's S rows on the 1,200 (`known_s_rows`)
    records, digests, invariant = [], {}, []
    t0 = time.time()
    for name in ("S", "F"):
        rows, m = {r["id"]: r for r in rows_at(job, "bases", name)}, lib.model(name)
        missing = [x["id"] for x in pub if x["id"] not in rows]
        if missing:
            raise ValueError(f"{len(missing)} of the 1,200 have no bases row for {name}, first {missing[:3]}")
        compared, offsets, rules, absent, bit, bit_ids = 0, Counter(), Counter(), [], Counter(), []
        for x in pub:
            r, d = rows[x["id"]], where[x["id"]]
            j = d["deciding_offset"]
            offsets[str(j)] += 1
            rules[d["deciding_rule"]] += 1
            if bytes(r["generated"])[:j] != x["gold"].encode("utf-8")[:j] or len(r["gold_prob"]) <= j:
                absent.append(x["id"])
                continue
            rec = {**lib._against_decide(m, x, r, j), "model": name, "rule": d["deciding_rule"]}
            compared += 1
            digests.setdefault(x["id"], []).append(rec.pop("mask_digest"))
            if name == "S" and d["deciding_rule"] == lib.RULE_S and rec["bits_equal"] and rec["byte_decide"] == rec["gold_class"]:   # clean reads only (N3)
                rec["invariant_violated"] = True
                invariant.append({"id": x["id"], "top_two_margin": rec["top_two_margin"]})
            if x["gold"].startswith(" ") and j >= 1:
                ids = torch.cat([lib._ids(x), torch.tensor([[b + Z.OFFSET for b in x["gold"].encode("utf-8")[:j]]], device=lib._ids(x).device)], dim=1)
                P = ids.shape[1] - j
                same = predictor_bit(m, ids, P - 1) == rec["bits"][0]["decide"]
                bit["same" if same else "differs"] += 1
                if not same:
                    bit_ids.append(x["id"])
            records.append(rec)
        out[name] = {"items": len(pub), "compared": compared, "deciding_offsets": dict(offsets), "deciding_rules": dict(rules),
                     "no_stored_position": len(absent), "no_stored_position_ids": absent[:20]}
        if name == "S":
            s_absent = absent
        out["predictor_bit_at_C1"][name] = {"read": bit["same"] + bit["differs"], "same": bit["same"], "differs": bit["differs"], "differs_ids": bit_ids[:20]}
    job.count("deciding_row_check", len(records), t0)
    folder = job.round_file("stage_a")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "deciding_rows.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in records))
    hard = [v["id"] for v in invariant if v["top_two_margin"] > MARGIN_LINE]
    out["invariant"] = {"rule": "S's pick at j* is not the gold byte, on items read by S's first wrong byte", "violations": len(invariant),
                        "above_margin_ids": hard[:20], "below_margin": len(invariant) - len(hard)}
    out["outcome"] = rounding_outcome(records)
    out["parse_differs_S_F"] = sum(len(v) == 2 and v[0] != v[1] for v in digests.values())   # items whose deciding parses differ (review C3)
    out["records"] = str((folder / "deciding_rows.jsonl").relative_to(job.root))
    stop = out["outcome"]["outcome"] not in PASSING or bool(hard) or bool(s_absent)
    out["stops_job"] = stop and not getattr(lib.core, "answers_from_table", False)
    if stop:
        bad = sorted(set(out["outcome"]["byte_disagree_above_margin_ids"] + out["outcome"]["bit_disagree_above_margin_ids"]
                         + out["outcome"]["dlogp_above_99th_line_ids"] + hard))
        job.round_file("deciding_row_mismatch.json").write_text(json.dumps({"outcome": out["outcome"]["outcome"], "ids": bad, "invariant_ids": hard,
                                                                            "S_no_stored_position_ids": s_absent}, indent=1))
    if out["stops_job"]:
        path = job.round_file("stage_a.json")
        held = json.loads(path.read_text()) if path.exists() else {}
        held.setdefault("v26", {})["deciding_row_check"] = out
        job.write_json("stage_a.json", held)
        job.push()
        raise RuntimeError(f"_decide against this job's decode rows: {out['outcome']['outcome']}, {len(hard)} invariant violation(s) above the "
                           f"margin line, {len(s_absent)} S item(s) with no stored position; ids in rounds/R1/deciding_row_mismatch.json; "
                           "stage A stops before A1")
    return out


def look2_comparison(job, pub: list) -> dict:
    """look2's stored `decode` rows (`--twin`) against this job's bases rows, recorded, never stopping the job (review of 2026-11-09, C1),
    after A1 (N6): per model, the items whose first error differs between the two jobs and the items whose class at j* differs where both
    rows hold one, with ids; an item look2's rows lack is counted (`missing_in_look2`), since that is data, not a fault."""
    out = {"source": getattr(job.a, "twin", None) or TWIN}
    where = {x["id"]: lib._deciding(x) for x in pub}
    for name in ("S", "F"):
        mine, theirs = {r["id"]: r for r in rows_at(job, "bases", name)}, twin_rows(job, name)
        fe = lambda r: None if r["first_error"] is None or (isinstance(r["first_error"], float) and math.isnan(r["first_error"])) else int(r["first_error"])   # noqa: E731
        first, byte, missing = [], [], [x["id"] for x in pub if x["id"] not in theirs]
        for x in pub:
            if x["id"] not in theirs:
                continue
            a, b, j = mine[x["id"]], theirs[x["id"]], where[x["id"]]["deciding_offset"]
            if fe(a) != fe(b):
                first.append(x["id"])
            held = [len(bytes(r["generated"])) > j or (len(bytes(r["generated"])) == j and r["stop"] != "L") for r in (a, b)]
            if all(held) and lib._row_class(a, j) != lib._row_class(b, j):
                byte.append(x["id"])
        out[name] = {"first_error_differs": len(first), "first_error_differs_ids": first[:20], "byte_at_j_differs": len(byte), "byte_at_j_differs_ids": byte[:20],
                     "missing_in_look2": len(missing), "missing_in_look2_ids": missing[:20]}
    return out


# Y37 (SPEC §15, v2.7 addendum), written on 2026-11-09 before any Bolmo data on this read and amended the same day before any data
# (review of 2026-11-09, C2): an item whose first wrong byte is the last gold byte is completed by the forced byte itself, so it leaves
# the population. Kept in the record beside the counts.
Y37 = ("with one forced byte, S completes at least 35% of the items of the ten generation tasks that F gets right and S gets wrong and whose "
       "first wrong byte is not the last gold byte, so at least one byte runs free after the forced one, on the 1,200 published items (321 of "
       "the 350 items F gets right and S wrong in the stored rows). Refuted below 15%: then S's shortfall is not one decision per item, and a "
       "patch aimed at the first wrong row would not install the skill by itself.")
DELTA_TOL = 1e-5           # adoption B7 (Mukherjee et al. 2505.11711): an entry of Δ = F − S at or under this counts as unchanged


def forced_counts(rows: list) -> dict:
    """Counts of the forced first divergence read over some items: completed after 1, 2 and 3 forced bytes, the forced-byte count each
    needed (None past three), and `sdt` quantiles."""
    n = len(rows)
    sdt = sorted(r["sdt"] for r in rows)
    return {"items": n, **{f"completed_after_{k}": sum(r["completed_after"][str(k)] for r in rows) for k in (1, 2, 3)},
            "forced_needed": dict(Counter(str(r["forced_needed"]) for r in rows)),
            "sdt_quantiles_10_25_50_75_90": [float(np.percentile(sdt, q)) for q in (10, 25, 50, 75, 90)] if sdt else None}


FORCED_ITEMS = "stage_a/forced/items.json"     # O10's per-item records under rounds/R1/: no pattern of MOUNT_FILES, no reader input (U3)
PARSE_SWAP_ITEMS = "stage_a/parse_swap/items.json"   # O13's per-item records, likewise
# Y38 (SPEC §15, v2.7 addendum), written on 2026-11-09 before any data on this read, amended the same day before any O13 data on the
# real model (review of 2026-11-09 on O13, U1): its shares are read on the answer-bits-only swap. Kept in the record beside the counts.
Y38 = ("among the F-right S-wrong items whose deciding parses differ from C-1 on, S's pick at j* becomes the gold byte under F's answer "
       "bits (its own prompt bits kept) on fewer than 10%, and F's pick stays the gold byte under S's answer bits on at least 85%: the "
       "answer's boundary difference follows from the skill and does not carry it. Refuted if the first share is 25% or more or the second "
       "is under 60%: then the boundary decisions inside the answer carry part of the skill, and the head's boundary classes become first "
       "candidates for a patch (the `interface` angle of §9.7).")


def forced_first_divergence(job, pub: list) -> dict:
    """Opening O10 (adoptions B2, B3; prediction Y37), after A1 (review of 2026-11-09, N6), on the forced-prefix parse the deciding-row
    check checked: on the items of the ten generation tasks among the 1,200 published items that S gets wrong (this job's S rows),
    `lib._forced_divergence` per item: S's first, second and third wrong bytes forced to gold through `generate`, then free, and one
    teacher-forced pass over the whole gold for Deiseroth's divergent tokens (`sdt`). First, `generate`'s processor list in one forced
    decode must be [ForceGold, StepLog] (`lib.generate_processors`). The per-item records go to rounds/R1/stage_a/forced/ (`items.json`,
    one step per task, and parquet), and rounds/R1/stage_a_forced.json holds the summary and per-task counts only (U3). Counts over every
    S-wrong item, over those F gets right (by this job's F rows), and over Y37's population as amended (C2): those F gets right whose first
    wrong byte is not the last gold byte. Y37's outcome on that population: holds at 35% or more completed with one forced byte, refuted
    below 15%. Beside it, the share over every F-right S-wrong item with the items completed by construction counted. N1: per item,
    whether `sdt`'s first counted position is j*, with the top-two margin where they first part; the count of items where they differ
    above MARGIN_LINE."""
    s_rows = {r["id"]: r for r in rows_at(job, "bases", "S")}
    f_rows = {r["id"]: r for r in rows_at(job, "bases", "F")}
    items = [x for x in pub if x["task"] not in Z.YES_NO and not s_rows[x["id"]]["correct"]]
    part, rows, t0 = Part(job, "forced", job.round_file(FORCED_ITEMS)), [], time.time()
    processors = part.step("generate_processors", lambda: lib.generate_processors(items[0]))
    for task in sorted({x["task"] for x in items}):
        rows += part.step(task, lambda: [lib._forced_divergence(x) for x in items if x["task"] == task])
    job.count("forced_first_divergence", len(rows), t0)
    folder = job.round_file("stage_a") / "forced"
    J.write_rows(rows, folder / "items_forced.parquet")
    right_f = [r for r in rows if f_rows[r["id"]]["correct"]]
    pop = [r for r in right_f if not r["j_star_is_last_byte"]]
    share = sum(r["completed_after"]["1"] for r in pop) / len(pop) if pop else None
    share_all = sum(r["completed_after"]["1"] for r in right_f) / len(right_f) if right_f else None
    parted = [r for r in rows if not r["sdt_first_is_j_star"]]
    s_checks = [{**c, "model": "S"} for r in rows for c in r["forced_parse_checks"]]
    f_items = per_task_draw([x for x in pub if x["task"] not in Z.YES_NO and lib._deciding(x)["deciding_offset"] >= 1
                             and bytes(f_rows[x["id"]]["generated"])[:lib._deciding(x)["deciding_offset"]] != x["gold"].encode("utf-8")[:lib._deciding(x)["deciding_offset"]]])
    f_checks = part.step("F_no_stored_position", lambda: [
        {**lib._against_decide(lib.model("F"), x, Z.decode_forced(lib.model("F"), lib.tokenizer(), x, lib._deciding(x)["deciding_offset"] - 1),
                               lib._deciding(x)["deciding_offset"]), "model": "F"} for x in f_items])
    s_out, f_out = rounding_outcome(s_checks), rounding_outcome(f_checks)
    forced_parse = {"S": s_out, "F": f_out, "F_items": len(f_items), "stops_job": False,
                    "lesson": f"the cached runs' parse over forced prefixes against _decide (review of 2026-11-09, U2), first meeting with the model, "
                              f"recorded only: S {s_out['outcome']} on {s_out['items']} reads, |dlogp| quantiles {s_out.get('dlogp_quantiles_50_90_99_max')}; "
                              f"F {f_out['outcome']} on {f_out['items']} reads, quantiles {f_out.get('dlogp_quantiles_50_90_99_max')}"}
    outcome = None if share is None else ("holds" if share >= 0.35 else "refuted" if share < 0.15 else "neither: between 15% and 35%")
    summary = {"prediction": Y37, "items": len(rows), "generate_processors": processors,
               "per_task": {t: forced_counts([r for r in rows if r["task"] == t]) for t in sorted({r["task"] for r in rows})},
               "all_S_wrong": forced_counts(rows), "F_right_S_wrong": forced_counts(right_f), "Y37_population": forced_counts(pop),
               "Y37_population_rule": "F right, S wrong, first wrong byte not the last gold byte (amended 2026-11-09, review C2)",
               "Y37_share_completed_with_one": share, "Y37_outcome": outcome,
               "F_right_S_wrong_share_completed_with_one_by_construction_counted": share_all,
               "F_right_S_wrong_first_wrong_byte_is_last": len(right_f) - len(pop),
               "last_forced_is_last_byte": sum(r["last_forced_is_last_byte"] for r in rows),
               "sdt_first_not_j_star": {"items": len(parted), "above_margin_line": sum(r["sdt_first_top_two_margin"] > MARGIN_LINE for r in parted),
                                        "margin_line": MARGIN_LINE, "ids": [r["id"] for r in parted][:20]},
               "sdt_passes_max": max((r["sdt_passes"] for r in rows), default=None),
               "forced_parse_check": forced_parse, "F_check_seed": DIAGNOSTIC_SEED,
               "records": str(part.path.relative_to(job.root)), "rows": str((folder / "items_forced.parquet").relative_to(job.root))}
    job.write_json("stage_a_forced.json", summary)
    job.push()
    return summary


def swap_side(rows: list, s_key: str, f_key: str) -> dict:
    """Among `rows`, the picks that become gold for S under `s_key` and stay gold for F under `f_key`, and the mean margin change each way."""
    mean = lambda vals: float(np.mean(vals)) if vals else None     # noqa: E731
    return {"items": len(rows), "S_becomes_gold": sum(r[s_key]["pick_is_gold"] for r in rows), "F_stays_gold": sum(r[f_key]["pick_is_gold"] for r in rows),
            "S_margin_change_mean": mean([r[s_key]["margin"] - r["S_own"]["margin"] for r in rows if r["S_own"]["margin"] is not None]),
            "F_margin_change_mean": mean([r[f_key]["margin"] - r["F_own"]["margin"] for r in rows if r["F_own"]["margin"] is not None])}


def swap_counts(rows: list) -> dict:
    """O13's counts over some items: masks that differ and where; the answer-bits-only swap over the items whose masks differ from C-1 on
    (Y38's read, review U1); the whole-mask swap split by "differ only from C-1 on" and "differ in the prompt too"."""
    differ = [r for r in rows if r["masks_differ"]]
    from_c1 = [r for r in differ if r["differ_at"]["C-1"] or r["differ_at"]["answer"]]
    only_c1 = [r for r in differ if not r["differ_at"]["prompt"]]
    prompt_too = [r for r in differ if r["differ_at"]["prompt"]]
    return {"items": len(rows), "masks_differ": len(differ), "differ_at_prompt": len(prompt_too),
            "differ_at_C1": sum(r["differ_at"]["C-1"] for r in differ), "differ_in_answer": sum(bool(r["differ_at"]["answer"]) for r in differ),
            "differ_from_C1_on": len(from_c1), "answer_bits_swap_on_differ_from_C1_on": swap_side(from_c1, "S_under_F_answer", "F_under_S_answer"),
            "whole_swap_differ_only_from_C1_on": swap_side(only_c1, "S_under_F", "F_under_S"),
            "whole_swap_differ_in_prompt_too": swap_side(prompt_too, "S_under_F", "F_under_S")}


def parse_swap(job, pub: list) -> dict:
    """Opening O13 (SPEC C55, Y38), after O10: on the published items of the ten generation tasks that F gets right and S gets wrong
    (this job's S and F rows), `lib._parse_swap` per item: S under F's forced-prefix parse and F under S's, read at the deciding row,
    beside each model's own values. The deciding-row check counted 332 items whose two parses differ on the rehearsal's 1,157 items read
    by both (`parse_differs_S_F`); this read says whether the parse carries the skill. Per-item records under rounds/R1/stage_a/parse_swap/
    (one step per task); the record holds the counts per task and over all, the shares Y38 reads, and its outcome. Items whose masks
    are equal must read the same as the model's own forward (the identity): a nonzero difference stops the job, with the ids."""
    s_rows = {r["id"]: r for r in rows_at(job, "bases", "S")}
    f_rows = {r["id"]: r for r in rows_at(job, "bases", "F")}
    items = [x for x in pub if x["task"] not in Z.YES_NO and f_rows[x["id"]]["correct"] and not s_rows[x["id"]]["correct"]]
    part, rows, t0 = Part(job, "parse_swap", job.round_file(PARSE_SWAP_ITEMS)), [], time.time()
    for task in sorted({x["task"] for x in items}):
        rows += part.step(task, lambda: [lib._parse_swap(x) for x in items if x["task"] == task])
    job.count("parse_swap", 4 * len(rows), t0)
    counts = swap_counts(rows)
    side = counts["answer_bits_swap_on_differ_from_C1_on"]
    n = side["items"]
    first = side["S_becomes_gold"] / n if n else None
    second = side["F_stays_gold"] / n if n else None
    outcome = None if first is None else ("holds" if first < 0.10 and second >= 0.85 else "refuted" if first >= 0.25 or second < 0.60
                                          else "neither: between its lines")
    broken = [r["id"] for r in rows if not r["masks_differ"] and r["identity_max_abs"] != 0]
    n = counts["masks_differ"]
    out = {"prediction": Y38, "items": len(rows), "all": counts, "per_task": {t: swap_counts([r for r in rows if r["task"] == t]) for t in sorted({r["task"] for r in rows})},
           "Y38_share_S_becomes_gold": first, "Y38_share_F_stays_gold": second, "Y38_outcome": outcome,
           "identity": {"items_equal_masks": len(rows) - n, "nonzero": len(broken), "ids": broken[:20]}, "records": PARSE_SWAP_ITEMS}
    if broken:
        raise ValueError(f"O13: {len(broken)} item(s) with equal masks read differently under the other model's mask, first {broken[:3]}: the swap "
                         "is not the same forward; stage A stops")
    out["answer_identity"] = answer_identity(rows)
    return out


def answer_identity(rows: list) -> dict:
    """Fourth review, N2: on the items whose two masks differ only in the prompt, the answer-bits-only mask is the model's own, so that
    forward must read as the model's own; the count and the largest difference, and a nonzero difference stops the job, with the ids."""
    held = [r for r in rows if r["answer_identity_max_abs"] is not None]
    broken = [r["id"] for r in held if r["answer_identity_max_abs"] != 0]
    if broken:
        raise ValueError(f"O13: {len(broken)} item(s) whose masks differ only in the prompt read differently under the answer-bits-only mask, which "
                         f"is their own, first {broken[:3]}; stage A stops")
    return {"items_differ_only_in_prompt": len(held), "max_abs": max((r["answer_identity_max_abs"] for r in held), default=None), "nonzero": 0}


def first_error_table(job, pub: list) -> dict:
    """The first-divergence table (openings O9, O12; adoptions B1, B4, B6) for the reader and every editor: `rounds/R1/first_errors.jsonl`,
    one row per item of the ten generation tasks on `dev` and on the 1,200 published items (never `check`), each the row of
    `bytegraft_first_errors.row` from this job's S and F rows (R1.S and R1.F on `dev`, the bases on the published items), with `set`, S's
    margins at j* (B4; `_decide` on `dev`, the forced read's teacher-forced pass on the published items, the same row), the class of the
    deciding gold byte and of S's byte (B6), and on the published items the forced-byte count and `sdt` (B2, B3). Returns the counts:
    rows and S-wrong rows per set and task, and per set the share of S-wrong rows whose deciding byte is not a letter (B6: above 10% the
    rule is revisited)."""
    held = Part(job, "forced", job.round_file(FORCED_ITEMS)).rec
    forced = {r["id"]: r for t in I.TASKS if t in held for r in held[t]}          # task keys only (review of 2026-11-09, N4)
    sets = (("dev", job.dev, {r["id"]: r for r in job.base_rows["dev"]}, {r["id"]: r for r in J.load_rows(job.folder_of("R1.F") / "items_dev.parquet")}),
            ("published", pub, {r["id"]: r for r in rows_at(job, "bases", "S")}, {r["id"]: r for r in rows_at(job, "bases", "F")}))
    out_rows, t0 = [], time.time()
    for name, items, s_rows, f_rows in sets:
        for x in items:
            if x["task"] in Z.YES_NO or x["gold"] is None:
                continue
            row = {"set": name, **FE.row(s_rows[x["id"]], f_rows[x["id"]])}
            d = lib._deciding(x)
            if row["S_correct"]:
                margins = {"top_two_margin": None, "margin": None, "margin_folded": None, "margin_note": lib.NO_WRONG_RIGHT}
            elif name == "published":
                margins = forced[x["id"]]["margins"]
            else:
                ids, _, logits = lib._decide(lib.model("S"), x, d["deciding_offset"])
                margins = lib._margins(logits[ids.shape[1] - 1], d)
            row.update(margins, deciding_byte_class=FE.byte_class(d["deciding_gold_byte"]),
                       S_byte_class=None if row["S_correct"] else FE.byte_class(row["S_byte"]),
                       forced_needed=forced[x["id"]]["forced_needed"] if x["id"] in forced else None,
                       sdt=forced[x["id"]]["sdt"] if x["id"] in forced else None)
            out_rows.append(row)
    job.count("first_errors", len(out_rows), t0)
    path = job.round_file("first_errors.jsonl")
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows))
    counts = {}
    for name in ("dev", "published"):
        rows = [r for r in out_rows if r["set"] == name]
        wrong = [r for r in rows if not r["S_correct"]]
        counts[name] = {"rows": len(rows), "S_wrong": len(wrong), "per_task": {t: {"rows": sum(r["task"] == t for r in rows), "S_wrong": sum(r["task"] == t for r in wrong)}
                                                                           for t in sorted({r["task"] for r in rows})},
                        "deciding_byte_not_letter": sum(r["deciding_byte_class"] != "letter" for r in wrong),
                        "deciding_byte_not_letter_share": sum(r["deciding_byte_class"] != "letter" for r in wrong) / len(wrong) if wrong else None,
                        "kinds": {t: {k: sum(r["task"] == t and r["kind"] == k for r in wrong) for k in FE.KINDS}       # opening O15 (SPEC C58)
                                  for t in FE.EDIT_TASKS if any(r["task"] == t for r in wrong)}}
    return {"file": str(path.relative_to(job.root)), "sets": counts}


def delta_unchanged(s: dict, f: dict, tol: float = DELTA_TOL) -> dict:
    """Adoption B7 (Mukherjee et al. 2505.11711): per tensor of Δ = F − S, the count of entries with |Δ| ≤ `tol` (in float64) and the count
    bit-equal (the same bytes), with totals over the body MLP tensors (gate, up, down) and over every tensor. No forward."""
    per, totals = {}, {"body_mlp": [0, 0, 0], "all": [0, 0, 0]}
    for k in sorted(s):
        a, b = s[k], f[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"{k}: S holds {tuple(a.shape)} {a.dtype}, F {tuple(b.shape)} {b.dtype}")
        n = a.numel()
        within = int(((b.double() - a.double()).abs() <= tol).sum())
        equal = int((a.contiguous().view(torch.uint8).view(n, -1) == b.contiguous().view(torch.uint8).view(n, -1)).all(1).sum())
        per[k] = {"entries": n, "within_tol": within, "bit_equal": equal}
        groups = ["all"] + (["body_mlp"] if lib.BODY.match(k) and k.endswith(lib.NEURON_ROW + (lib.NEURON_COL,)) else [])
        for g in groups:
            totals[g] = [totals[g][0] + n, totals[g][1] + within, totals[g][2] + equal]
    return {"tolerance": tol, "per_tensor": per,
            **{g: {"entries": t[0], "within_tol": t[1], "bit_equal": t[2], "within_tol_share": t[1] / t[0] if t[0] else None,
                   "bit_equal_share": t[2] / t[0] if t[0] else None} for g, t in totals.items()}}


def published_bases(job, pub: list) -> dict:
    """S and F by `decode` on the 1,200, read in this job so every published comparison is a pair from one job."""
    part = Part(job, "bases")
    part.step("S", lambda: {**scored(job, pub, job.s, "bases", "S"), "realized": realized(job.s)})
    part.step("F", lambda: {**scored(job, pub, job.f, "bases", "F", rows_at(job, "bases", "S")), "realized": realized(job.f)})
    return part.rec


def one_ulp(s: dict, on: bool = True) -> tuple:
    """(S with one ulp added to every entry of model.norm, the dtype it was added in). float32: `torch.nextafter` toward +inf. bfloat16:
    the next bfloat16 value up, from the bit pattern (zero goes to the smallest positive one). `on` False is the zero perturbation."""
    w = s[NORM_KEY]
    out = dict(s)
    if not on:
        return out, str(w.dtype)
    if w.dtype == torch.float32:
        out[NORM_KEY] = torch.nextafter(w, torch.full_like(w, math.inf))
    elif w.dtype == torch.bfloat16:
        bits = w.view(torch.int16).to(torch.int32)
        up = torch.where(w > 0, bits + 1, torch.where(w < 0, bits - 1, torch.ones_like(bits)))
        out[NORM_KEY] = up.to(torch.int16).view(torch.bfloat16)
    else:
        raise ValueError(f"model.norm is {w.dtype}; the read knows float32 and bfloat16")
    return out, str(w.dtype)


def ulp_read(job, sets: dict, on: bool = True, name: str = "ulp") -> dict:
    """Adoption A1. S against S with one ulp on model.norm, by `decode` on each set of `sets` {label: (items, S's rows, is check)}: C
    and the count of items whose generated bytes change (Y26). With `on` False (the dry run's known-answer check) the count is 0."""
    part = Part(job, name)
    state, dtype = one_ulp(job.s, on)
    part.step("state", lambda: {"dtype": dtype, "ulp_in": dtype if on else None, "entries_changed": int((state[NORM_KEY] != job.s[NORM_KEY]).sum()),
                                "largest_change": float((state[NORM_KEY].double() - job.s[NORM_KEY].double()).abs().max()), "realized": realized(state),
                                "realized_note": "model.norm acts after the local decoder, so the body's residual stream is S's by construction: the "
                                                 "residual change is 0, and only kl_bits and parse_differs can move (stage A review N5)"})
    for label, (items, base, check) in sets.items():
        part.step(label, lambda: scored(job, items, state, name, label, base, check))
    return part.rec


def dare_read(job, pub: list, keys: list) -> dict:
    """Adoption A17 (DARE, Yu et al. 2311.03099): S plus a random fraction q of Δ's body MLP entries, each scaled by 1/q, beside the
    most-changed whole neurons holding as many entries (F's values) and as many random neurons scaled to the top set's weight norm,
    then dosed to the top set's realized change; a random set holding a keystone neuron is drawn again (`fair_random`). On the 1,200
    published items (Y33)."""
    part = Part(job, "dare")
    s, f = job.s, job.f
    order = neuron_order(s, f)
    energy = {(layer, n): e for e, layer, n in order}
    total, size = mlp_entries(s), A.neuron_size(job.shapes)
    base = rows_at(job, "bases", "S")
    for q in DARE_FRACTIONS:
        tag = f"{q:g}"
        state = lib.sparse_sample(q, SEEDS[f"dare_{tag}"])
        part.step(f"dare_{tag}", lambda: {**scored(job, pub, state, "dare", f"dare_{tag}", base), "fraction": q, "seed": SEEDS[f"dare_{tag}"],
                                          "entries": round(q * total), "scale": 1 / q, "realized": realized(state)})
        del state
        k = max(1, round(q * total / size))
        top = [(layer, n) for _, layer, n in order[:k]]
        top_state = with_neurons(s, f, top)
        top_rec = part.step(f"top_{tag}", lambda: {**scored(job, pub, top_state, "dare", f"top_{tag}", base), "neurons": [list(x) for x in top],
                                                   "stored_numbers": k * size, "realized": realized(top_state)})
        del top_state
        rand, draw = fair_random(order, k, SEEDS[f"random_{tag}"], keys, exclude=top)
        e_top, e_rand = sum(energy[x] for x in top), sum(energy[x] for x in rand)
        c = math.sqrt(e_top / e_rand)      # n13_arms.rnd_e (branch clean-neurons, dd0556111): random neurons scaled to the top set's change energy
        compared(job, part, f"random_{tag}", pub, base, s, with_neurons(s, f, rand, c), top_rec["realized"], "dare",
                 neurons=[list(x) for x in rand], weight_norm_scale=c, keystone_draw=draw)
    return part.rec


def body_split(keys) -> dict:
    """Opening O17 (SPEC C62): the body's tensor names split into attention and MLP, each norm with the sublayer whose output it normalises.
    Bolmo's body is "reordered_norm" (config.json `block_type`; `modeling_bolmo.py:310-314`, :346, :353): h + post_attention_layernorm(self_attn(h)), then
    h + post_feedforward_layernorm(mlp(h)), with q_norm and k_norm inside attention (:246-256). A layer holding post_attention_layernorm
    without post_feedforward_layernorm is the pre-norm block, where post_attention_layernorm normalises the MLP's input, so that raises.
    Body tensors in neither set are returned as "left" and go in neither swap; the three lists are disjoint and together are the body."""
    keys = set(keys)
    body = sorted(k for k in keys if M.part_of(k) == "body")
    pre_norm = [k for k in body if k.endswith(".post_attention_layernorm.weight")
                and k.replace(".post_attention_layernorm.", ".post_feedforward_layernorm.") not in keys]
    if pre_norm:
        raise ValueError(f"pre-norm body layers, where post_attention_layernorm normalises the MLP input: {pre_norm[:3]}")
    attention = [k for k in body if ".self_attn." in k or k.endswith(".post_attention_layernorm.weight")]
    mlp = [k for k in body if ".mlp." in k or k.endswith(".post_feedforward_layernorm.weight")]
    left = [k for k in body if k not in attention and k not in mlp]
    assert not set(attention) & set(mlp), sorted(set(attention) & set(mlp))[:3]
    assert sorted(attention + mlp + left) == body
    return {"attention": attention, "mlp": mlp, "left": left}


def body_split_read(job, pub: list) -> dict:
    """Opening O17 (SPEC C62, Y42), after A3: S with F's body attention tensors only, and S with F's body MLP tensors only, each read by
    `decode` on the 1,200 published items as A17's reads are made (no results-table entry, no guards), with the per-task table, the gain
    against S's bases rows and the realized change on the probe items. The record lists the tensor names in each set, their entry counts,
    and the body tensors in neither. A third read (fifth review, U1): S with F's whole body (every body tensor) in the same job, so each
    half's gain is shown as a fraction of this job's whole-body gain, with the two halves' summed gain beside the whole; Y42's registered
    lines, from look2's S and whole-body C, still decide, and the record says how far this job's whole-body C lies from look2's. What the
    read cannot show: a failed partial swap does not say an MLP-only patch written for S cannot work."""
    part = Part(job, "body_split")
    s, f = job.s, job.f
    sets = body_split(list(s))
    base = rows_at(job, "bases", "S")
    sets_read = {**{w: sets[w] for w in BODY_SPLIT}, "whole_body": sorted(sets["attention"] + sets["mlp"] + sets["left"])}
    for which, tensors in sets_read.items():
        names = set(tensors)
        state = {k: (f[k] if k in names else s[k]) for k in s}
        part.step(which, lambda: {**scored(job, pub, state, "body_split", which, base), "tensors": tensors, "tensor_count": len(tensors),
                                  "entries": sum(s[k].numel() for k in tensors), "realized": realized(state)})
        del state
    c = {w: part.rec[w]["C"] for w in BODY_SPLIT}
    whole = part.rec["whole_body"]
    gain = {w: part.rec[w]["G"] for w in BODY_SPLIT}
    refuted_by = [w for w in BODY_SPLIT if c[w] >= Y42_REFUTED_AT]
    outcome = "refuted" if refuted_by else "holds" if all(v < Y42_BELOW for v in c.values()) else "neither: between its lines"
    part.step("Y42", lambda: {"prediction": Y42, "outcome": outcome, "refuted_by": refuted_by, "C": c, "left": sets["left"],
                              "lines_from": {"S_C": LOOK2_S_C, "whole_body_C": LOOK2_BODY_C, "source": "look2 metrics"},
                              "this_job": {"S_C": whole["C"] - whole["G"], "whole_body_C": whole["C"], "whole_body_G": whole["G"],
                                           "whole_body_C_minus_look2": whole["C"] - LOOK2_BODY_C,
                                           "gain_fraction_of_whole": {w: gain[w] / whole["G"] if whole["G"] else None for w in BODY_SPLIT},
                                           "sum_of_halves_G": sum(gain.values())},
                              "norms": "post_attention_layernorm and q_norm, k_norm with attention; post_feedforward_layernorm with the MLP",
                              "cannot_show": "a failed partial swap does not say an MLP-only patch written for S cannot work"})
    return part.rec


def copy_set(job) -> list:
    """The copy-effect set: COPY_SET `dev` items F gets right and S gets wrong, spread by seed over the tasks that have such items, from
    the ten generation tasks only: never `contains_char` or `contains_word`, whose Yes or No answer has no space before it and whose
    character task reads at chance on every state (SPEC §3.8, C50). A18's items are its first three."""
    s_rows = {r["id"]: r for r in job.base_rows["dev"]}
    f_rows = {r["id"]: r for r in J.load_rows(job.folder_of("R1.F") / "items_dev.parquet")}
    by: dict = {}
    for x in job.dev:
        if x["task"] not in Z.YES_NO and f_rows[x["id"]]["correct"] and not s_rows[x["id"]]["correct"]:
            by.setdefault(x["task"], []).append(x)
    rng = random.Random(SEEDS["copy_set"])
    queues = []
    for task in sorted(by):
        rows = list(by[task])
        rng.shuffle(rows)
        queues.append(rows)
    out = []
    while len(out) < COPY_SET and any(queues):
        for q in queues:
            if q and len(out) < COPY_SET:
                out.append(q.pop(0))
    if not out:
        raise ValueError("no dev item of the ten generation tasks that F gets right and S gets wrong")
    return out


RECALL_KEYS = ("ablations_to_top10", "ablations_to_top20", "slope", "ablations_to_top10_margin", "ablations_to_top20_margin", "slope_margin")
A18_GUARD_TOP = 20         # adoption B10: the top neurons by exact every-row change, ablated again at rows 1 onward and at row 0 alone


def verified_recall(attr: list, exact: list, k: int) -> int | None:
    """Adoption B9 (AtP*, Kramár et al. 2403.00745): the exact ablations needed, taken in order of |attribution|, to have ablated every one
    of the exact top k neurons by |exact change|; k when attribution ranks them first, len(attr) at worst; None with fewer than k neurons."""
    if len(attr) < k:
        return None
    order = np.argsort(-np.abs(np.asarray(attr)), kind="stable")
    place = {int(n): i for i, n in enumerate(order)}
    return 1 + max(place[int(n)] for n in np.argsort(-np.abs(np.asarray(exact)), kind="stable")[:k])


def ls_slope(x: list, y: list) -> float | None:
    """Adoption B9 (Syed et al. 2310.10348): the least-squares slope of y on x; None when x does not vary."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    var = float(((x - x.mean()) ** 2).sum())
    return float(((x - x.mean()) * (y - y.mean())).sum() / var) if var > 0 else None


def a18_measure(item: dict, layer: int, j: int | None = None, rule: str | None = None, neurons: int | None = None, rows: str = "deciding") -> dict:
    """One process's read of the check on `attribution` (attribution patching; adoption A18, SPEC §3.8 C50, Y34) on one item, on F:
    `attribution` over every neuron of `layer` (this process may call it before the check exists, since the job sets
    `attribution_check_read` in its config); exact `ablate_effect` on each neuron alone, one forward per neuron on one `_decide`, batch
    1 as every read, with `logit_change` in float64; the spread of the folded gold logit between two identical forwards; the neurons
    whose |logit_change| is above it; Spearman(attribution, −logit_change) over those; the overlap of the 25 largest |attribution| with
    the 25 largest |logit_change|; the environment. Returns the per-neuron lists whole. With `j` the job's deciding offset (the A18
    child, review of 2026-11-09 C2) every instrument reads that row and the record carries the job's `rule`. `neurons` reads the first
    that many neurons of the layer (the GPU smoke test); None reads all. Adoption B9, per target: the exact ablations needed in
    attribution order to recover the exact top 10 and top 20, and the least-squares slope of the exact drop on the attribution, over
    every neuron read; recorded only, the offer rule stays Spearman. Adoption B10, every-row read: the A18_GUARD_TOP neurons by exact
    every-row |logit change| ablated again at rows 1 onward and at row 0 alone, with their cancellation ratio and row-0 share."""
    d = lib._deciding(item, j)
    if rule is not None:
        d = {**d, "deciding_rule": rule}
    t_start = time.time()
    got = lib.attribution("F", item, layer, offset=j, rows=rows)
    got_m = lib.attribution("F", item, layer, offset=j, target="margin", rows=rows)   # C59: one backward more, no ablation forward more
    cut = slice(None) if neurons is None else slice(0, neurons)
    effect, effect_m = got["effect"][cut], got_m["effect"][cut]
    m, n = lib.model("F"), effect.numel()
    x, mask, first = lib._decide(m, item, d["deciding_offset"])
    drops = [lib._ablated(m, d, x, mask, first, layer, torch.tensor([k]), rows) for k in range(n)]
    second = lib._forward(m, x, mask)
    C, gold = x.shape[1], d["class"]
    spread = abs(lib._gold_logit(second[C - 1], gold) - lib._gold_logit(first[C - 1], gold))
    attr, logit = effect.tolist(), [d["logit_change"] for d in drops]
    above = [k for k in range(n) if abs(logit[k]) > spread]
    spread_m = abs(lib._margins(second[C - 1], d)["margin"] - lib._margins(first[C - 1], d)["margin"])
    B, w = Z.BOUNDARY, d["wrong_class"]
    gaps = {"gold_pair_gap": float(abs(first[C - 1, gold] - first[C - 1, gold + B])),      # N6: a pair within rounding may switch class in max
            "wrong_pair_gap": None if w is None else float(abs(first[C - 1, w] - first[C - 1, w + B]))}
    attr_m, margin = effect_m.tolist(), [dd["margin_change"] for dd in drops]
    above_m = [k for k in range(n) if abs(margin[k]) > spread_m]
    exact, exact_m = [-v for v in logit], [None if v is None else -v for v in margin]
    recall = {"ablations_to_top10": verified_recall(attr, exact, 10), "ablations_to_top20": verified_recall(attr, exact, 20), "slope": ls_slope(attr, exact)}
    if all(v is not None for v in exact_m):
        recall.update(ablations_to_top10_margin=verified_recall(attr_m, exact_m, 10), ablations_to_top20_margin=verified_recall(attr_m, exact_m, 20),
                      slope_margin=ls_slope(attr_m, exact_m))
    else:
        recall.update(ablations_to_top10_margin=None, ablations_to_top20_margin=None, slope_margin=None)
    row0 = {}
    if rows == "all":       # fourth review, U1: row 0 is the BOS patch; the ablation side still zeroes it, so the second Spearman is exploratory
        a0, a0_m = (effect - got["row0"][cut]).tolist(), (effect_m - got_m["row0"][cut]).tolist()
        row0 = {"row0_share": got["row0_abs_share"], "row0_share_margin": got_m["row0_abs_share"],
                "spearman_without_row0": spearman([a0[k] for k in above], [-logit[k] for k in above]) if len(above) >= 2 else None,
                "spearman_margin_without_row0": spearman([a0_m[k] for k in above_m], [-margin[k] for k in above_m]) if len(above_m) >= 2 else None,
                "without_row0_note": "exploratory: attribution without its row-0 term against the exact all-row ablation, which still zeroes row 0"}

        def ratio(t, k: int):
            v = float(t[k])
            return None if math.isnan(v) else v
        guard = []
        for k in np.argsort(-np.abs(np.asarray(logit)), kind="stable")[:A18_GUARD_TOP].tolist():
            rest = lib._ablated(m, d, x, mask, first, layer, torch.tensor([k]), "all_but_first")
            bos = lib._ablated(m, d, x, mask, first, layer, torch.tensor([k]), "first")
            guard.append({"neuron": k, "logit_change_all": logit[k], "logit_change_all_but_first": rest["logit_change"], "logit_change_first": bos["logit_change"],
                          "margin_change_all": margin[k], "margin_change_all_but_first": rest["margin_change"], "margin_change_first": bos["margin_change"],
                          "attribution": attr[k], "cancellation": ratio(got["cancellation"], k), "row0_share": ratio(got["row0_share"], k),
                          "cancellation_margin": ratio(got_m["cancellation"], k), "row0_share_margin": ratio(got_m["row0_share"], k)})
        row0["guard_top"] = guard
    top_attr = set(np.argsort(-np.abs(np.asarray(attr)), kind="stable")[:A18_TOP].tolist())
    top_drop = set(np.argsort(-np.abs(np.asarray(logit)), kind="stable")[:A18_TOP].tolist())
    triton = importlib.util.find_spec("triton")
    return {"item": item["id"], "task": item["task"], **lib._deciding_fields(d), "layer": layer, "neurons": n, "attribution": attr,
            "logit_change": logit, "gold_prob": drops[0]["before"], "spread": spread, "above_spread": len(above),
            "spearman": spearman([attr[k] for k in above], [-logit[k] for k in above]) if len(above) >= 2 else None,
            "spearman_prob": spearman([attr[k] for k in above], [-drops[k]["change"] for k in above]) if len(above) >= 2 else None,
            "attribution_margin": attr_m, "margin_change": margin, "spread_margin": spread_m, "above_spread_margin": len(above_m), **gaps,
            "rows": rows, "seconds": round(time.time() - t_start, 1), **row0, **recall,
            "spearman_margin": spearman([attr_m[k] for k in above_m], [-margin[k] for k in above_m]) if len(above_m) >= 2 else None,
            "top25_overlap": len(top_attr & top_drop),
            "env": {"TRITON_F32_DEFAULT": os.environ.get("TRITON_F32_DEFAULT"), "torch": torch.__version__,
                    "S_loaded_in_this_process": "S" in lib._models or "S" in lib._states,
                    "triton": importlib.metadata.version("triton") if triton else None, "device": lib.cfg["device"],
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}


def a18_child(spec_path: str) -> None:
    """The A18 read in a process of its own, so the environment variable it runs under reaches Triton before any kernel compiles. It is
    the one process that calls `attribution` before its check is recorded, so it sets `attribution_check_read` (no editor config does).
    It reads the row the job names (j* and the rule, from the job's S rows) and never loads S (review of 2026-11-09, C2)."""
    spec = json.loads(pathlib.Path(spec_path).read_text())
    lib.boot(spec["lib"])
    lib.cfg["attribution_check_read"] = True
    dd = spec["deciding"]
    lib.given_s_wrong(spec["item"], dd["first_error"], dd["wrong_class"])       # the job's S read; this process never loads S (C2)
    pathlib.Path(spec["out"]).write_text(json.dumps(a18_measure(spec["item"], spec["layer"], dd["offset"], dd["rule"], spec["neurons"], spec["rows"])))


def a18_in_child(job, item: dict, layer: int, ieee: bool, i, rows: str = "deciding") -> dict:
    """`a18_child` on item i with TRITON_F32_DEFAULT=ieee, or with the variable unset (review U2: the mLSTM kernels' `tl.dot` takes TF32
    by default). The per-neuron lists stay whole in rounds/R1/stage_a/attribution/v<version>/<environment>_<i>.json; the summary is returned."""
    name = "ieee" if ieee else "default"
    spec, out = job.work / f"a18_{name}_{i}.json", job.work / f"a18_{name}_{i}.out.json"
    d, (fe, wrong) = lib._deciding(item), lib._s_wrong(item)
    spec.write_text(json.dumps({"lib": str(job.work / "lib.json"), "item": item, "layer": layer, "out": str(out), "neurons": A18_NEURONS, "rows": rows,
                                "deciding": {"offset": d["deciding_offset"], "rule": d["deciding_rule"], "first_error": fe, "wrong_class": wrong}}))
    env = {k: v for k, v in os.environ.items() if k != "TRITON_F32_DEFAULT"}
    if ieee:
        env["TRITON_F32_DEFAULT"] = "ieee"
    repo = pathlib.Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = str(repo)
    subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_round1", "--a18-child", str(spec)], env=env, cwd=repo, check=True)
    full = json.loads(out.read_text())
    keep = job.round_file("stage_a") / "attribution" / f"v{J.record_version('attribution')}" / f"{name}_{i}.json"    # an older version's lists stay
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text(json.dumps(full))
    return {**{k: v for k, v in full.items() if k not in ("attribution", "logit_change", "attribution_margin", "margin_change")},
            "lists": str(keep.relative_to(job.root))}


def a18_outcome(reads: list) -> dict:
    """SPEC §3.8 (C50) on the default environment's reads, in item order: the first item with at least A18_MIN_ABOVE neurons above the
    spread decides, and `attribution` is offered when its Spearman is at least OFFER_AT. With no such item among the A18_ITEMS read, the
    check reads "not decidable at this size", `attribution` is not offered, and the counts above the spread are the lesson line."""
    deciding = next((r for r in reads if r["above_spread"] >= A18_MIN_ABOVE), None)
    counts = [r["above_spread"] for r in reads]
    if deciding is None:
        return {"decided_by": None, "attribution_spearman": None, "attribution_offered": False, "outcome": "not decidable at this size",
                "lesson": f"neurons above the spread of two identical forwards on the {len(reads)} items read: {counts} of {reads[0]['neurons']}; "
                          f"the check needs {A18_MIN_ABOVE} on one item"}
    offered = deciding["spearman"] >= OFFER_AT
    return {"decided_by": deciding["item"], "attribution_spearman": deciding["spearman"], "attribution_offered": offered,
            "outcome": "pass" if offered else "fail",
            "lesson": f"Spearman {deciding['spearman']:.3f} over {deciding['above_spread']} neurons above the spread on {deciding['item']} "
                      f"({'offered' if offered else 'not offered'}; above the spread per item read: {counts})"}


def prediction_outcome(layers: list) -> str | None:
    """Y39 and Y41 on their checked layers' own records ({"outcome", "spearman"} each): "refuted" when a layer whose check is decidable has
    Spearman below OFFER_AT, since the prediction is refuted at any such layer; else "not decidable at this size" when any checked layer's
    check is not decidable (fewer than A18_MIN_ABOVE neurons above the spread); else "holds". None with no checked layer."""
    if not layers:
        return None
    decidable = [x for x in layers if x["outcome"] != "not decidable at this size"]
    if any(x["spearman"] < OFFER_AT for x in decidable):
        return "refuted"
    return "holds" if len(decidable) == len(layers) else "not decidable at this size"


def margin_view(read: dict) -> dict:
    """An A18 read with its margin-target numbers in place of the gold-logit ones, for `a18_outcome` (SPEC C59)."""
    return {**read, "above_spread": read["above_spread_margin"], "spearman": read["spearman_margin"]}


def attribution_read(job, items: list) -> dict:
    """Adoption A18 (SPEC §3.8, C50) on the last body layer: the default environment on the copy-effect set's items in order, until one
    has at least A18_MIN_ABOVE neurons above the spread or A18_ITEMS were read; `a18_outcome` decides `attribution_offered`, which goes to
    attribution.json in the editor's data folder, the record the editor job puts in the kernel's config as `attribution_check`. The last
    item read is read again with TRITON_F32_DEFAULT=ieee, with the Spearman of the two attribution vectors over every neuron."""
    part = Part(job, "attribution")
    layer = A.layer_count(job.shapes) - 1
    reads = []
    for i, item in enumerate(items[:A18_ITEMS]):
        reads.append(part.step(f"default_{i}", lambda: a18_in_child(job, item, layer, False, i)))
        if reads[-1]["above_spread"] >= A18_MIN_ABOVE:
            break
    k = len(reads) - 1
    ieee = part.step(f"ieee_{k}", lambda: a18_in_child(job, items[k], layer, True, k))
    if ieee["deciding_offset"] != reads[k]["deciding_offset"]:
        raise ValueError(f"A18: the ieee read sits at offset {ieee['deciding_offset']} and the default read at {reads[k]['deciding_offset']} (review C2)")
    outcome = a18_outcome(reads)
    outcome_m = a18_outcome([margin_view(r) for r in reads])     # SPEC C59: the margin target, on its own Spearman, from the same forwards

    def lists(read: dict) -> list:
        return json.loads((job.root / read["lists"]).read_text())["attribution"]
    rec = part.step("check", lambda: {
        **outcome, "layer": layer, "model": "F", "threshold": OFFER_AT, "min_above_spread": A18_MIN_ABOVE, "items_at_most": A18_ITEMS,
        "definition": "exact ablate_effect on every neuron of the layer, one forward each; Spearman(attribution, -logit_change) over the neurons "
                      f"whose |logit_change| is above the spread of two identical forwards; pass at {OFFER_AT} or more with at least "
                      f"{A18_MIN_ABOVE} neurons above it; up to {A18_ITEMS} items of the copy-effect set (SPEC §3.8, C50)",
        "attempts": [{k_: r[k_] for k_ in ("item", "task", "deciding_offset", "deciding_gold_byte", "deciding_rule", "neurons", "spread", "above_spread", "spearman",
                                           "spearman_prob", "top25_overlap", "gold_prob", "lists") + RECALL_KEYS} for r in reads],
        "recall_ieee": {k_: ieee[k_] for k_ in RECALL_KEYS},
        "spearman_ieee": ieee["spearman"], "above_spread_ieee": ieee["above_spread"], "item_ieee": ieee["item"],
        "ieee_against_default_all_neurons": spearman(lists(reads[k]), lists(ieee)), "env_default": reads[-1]["env"], "env_ieee": ieee["env"],
        "attribution_margin_spearman": outcome_m["attribution_spearman"], "attribution_margin_offered": outcome_m["attribution_offered"],
        "outcome_margin": outcome_m["outcome"], "decided_by_margin": outcome_m["decided_by"], "lesson_margin": outcome_m["lesson"]})
    item_at = next((i for i, r in enumerate(reads) if r["item"] == outcome["decided_by"]), k)    # the item that decided the last layer
    top = reads[item_at]
    layers = {str(layer): {"spearman": rec["attribution_spearman"], "above_spread": top["above_spread"], "spread": top["spread"],
                           "outcome": outcome["outcome"], "offered_here": outcome["attribution_offered"],
                           "spearman_margin": outcome_m["attribution_spearman"], "offered_here_margin": outcome_m["attribution_offered"],
                           **{k_: top[k_] for k_ in RECALL_KEYS}}}   # N4; B9
    for at in [x for x in A18_LAYERS if x < layer]:
        r = part.step(f"layer_{at}", lambda at=at: a18_in_child(job, items[item_at], at, False, f"layer{at}"))
        verdict_at = a18_outcome([r])
        layers[str(at)] = {"spearman": r["spearman"], "above_spread": r["above_spread"], "spread": r["spread"], "outcome": verdict_at["outcome"],
                           "offered_here": verdict_at["attribution_offered"], "lists": r["lists"],
                           "spearman_margin": r["spearman_margin"], "offered_here_margin": a18_outcome([margin_view(r)])["attribution_offered"],
                           **{k_: r[k_] for k_ in RECALL_KEYS}}
    checked = sorted(int(x) for x in layers)

    def lowest(key: str, offered_last: bool):
        passing = [x for x in checked if all(layers[str(y)][key] for y in checked if y >= x)]
        return min(passing) if passing and offered_last else None
    offered_from = lowest("offered_here", outcome["attribution_offered"])
    offered_from_m = lowest("offered_here_margin", outcome_m["attribution_offered"])
    y39 = prediction_outcome([layers[str(x)] for x in checked if x < layer])
    o14 = part.step("layers", lambda: {
        "layers": layers, "item": items[item_at]["id"], "offered_from_layer": offered_from, "offered_from_layer_margin": offered_from_m,
        "prediction": Y39, "Y39_outcome": y39,
        "spread_note": "with a spread of 0.0 between two identical forwards every neuron whose ablation moves the logit at all is above it, so "
                       f"the {A18_MIN_ABOVE}-neuron condition cannot fail on such an item; it stays, since a nonzero spread would make it bite"})
    all_layers = {}
    for at in sorted({*[x for x in A18_LAYERS if x < layer], layer}):        # O16 (SPEC C60, Y41): every body row up to the deciding row
        r = part.step(f"all_layer_{at}", lambda at=at: a18_in_child(job, items[item_at], at, False, f"all{at}", rows="all"))
        all_layers[str(at)] = {"spearman": r["spearman"], "spearman_margin": r["spearman_margin"], "above_spread": r["above_spread"],
                               "outcome": a18_outcome([r])["outcome"],
                               "above_spread_margin": r["above_spread_margin"], "offered_here": a18_outcome([r])["attribution_offered"],
                               "offered_here_margin": a18_outcome([margin_view(r)])["attribution_offered"], "seconds": r["seconds"], "lists": r["lists"],
                               **{k_: r[k_] for k_ in ("row0_share", "row0_share_margin", "spearman_without_row0", "spearman_margin_without_row0", "without_row0_note",
                                                       "guard_top") + RECALL_KEYS}}
    checked_all = sorted(int(x) for x in all_layers)

    def lowest_all(key: str):
        passing = [x for x in checked_all if all(all_layers[str(y)][key] for y in checked_all if y >= x)]
        return min(passing) if passing else None
    y41 = prediction_outcome([all_layers[str(x)] for x in checked_all if x > 0])
    o16 = part.step("all_rows", lambda: {"layers": all_layers, "item": items[item_at]["id"], "offered_from_layer_all": lowest_all("offered_here"),
                                         "offered_from_layer_all_margin": lowest_all("offered_here_margin"), "prediction": Y41, "Y41_outcome": y41,
                                         "note": "layer 0 is recorded without a prediction"})
    (job.root / "attribution.json").write_text(json.dumps({**{k_: rec[k_] for k_ in ("attribution_spearman", "attribution_offered", "outcome", "lesson", "threshold",
                                                                                     "min_above_spread", "decided_by", "layer", "definition", "spearman_ieee",
                                                                                     "attribution_margin_spearman", "attribution_margin_offered", "outcome_margin")},
                                                          "layers": {x: {k_: v[k_] for k_ in ("spearman", "above_spread", "outcome", "spearman_margin")} for x, v in o14["layers"].items()},
                                                          "offered_from_layer": o14["offered_from_layer"], "offered_from_layer_margin": o14["offered_from_layer_margin"],
                                                          "all_rows": {x: {k_: v[k_] for k_ in ("spearman", "spearman_margin")} for x, v in o16["layers"].items()},
                                                          "offered_from_layer_all": o16["offered_from_layer_all"],
                                                          "offered_from_layer_all_margin": o16["offered_from_layer_all_margin"],
                                                          "offered_at": None if o14["offered_from_layer"] is None else
                                                          f"`attribution` is offered at body layers {o14['offered_from_layer']} and above, where every checked layer "
                                                          f"passed (checked: {', '.join(str(x) for x in checked)}); below it use exact ablation (`ablate_effect`)"},
                                                         indent=1))
    return part.rec


def margin_ranking(rows: list) -> list:
    """Copy-map rows by mean margin change at the deciding row, largest first; rows with no margin last (SPEC C61)."""
    return sorted(rows, key=lambda r: (-(r["margin_change_mean"] if r["margin_change_mean"] is not None else -math.inf), r["layer"], r["neuron"]))


def copy_map(job, items: list, offered: bool) -> dict:
    """Adoption A2 (Sun et al. 2604.13694). `lib.copy_effect(layer, [n], items)` for each candidate on the copy-effect set: the 150
    top-‖Δ(n)‖ neurons and 150 neurons most often in the top 20 of `attribution(F, item, layer)` over the set and every layer (by
    task contrast, `neuronmap.contrast_neurons`, when A18 did not offer `attribution`; when it did, this job names the record in its
    own config, as an editor's kernel does); a neuron on both lists gives its place to the
    next of the second. Saved per candidate inside the loop to neurons_topk/copy_effect.json; ranked by gained − lost; the overlap of
    the top 50 with the top 50 by ‖Δ(n)‖ (Y30)."""
    out_dir = job.root / "neurons_topk"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "copy_effect.json"
    rec, replaced = J.load_record(job, path, "copy_effect")
    if rec is None:
        rec = {"items": [x["id"] for x in items], "candidates": None, "candidates_per_list": CANDIDATES, "rows": {}}
    assert rec["items"] == [x["id"] for x in items], "the copy-effect set changed between attempts"
    if rec["candidates_per_list"] != CANDIDATES:
        raise ValueError(f"the saved copy map was started with {rec['candidates_per_list']} candidates per list and this job asks {CANDIDATES}")
    order = neuron_order(job.s, job.f)
    norm = {(layer, n): math.sqrt(e) for e, layer, n in order}
    if rec["candidates"] is None:
        first = [(layer, n) for _, layer, n in order[:CANDIDATES]]
        n_layers = A.layer_count(job.shapes)
        if offered:
            lib.cfg["attribution_check"] = json.loads((job.root / "attribution.json").read_text())
            counts, sizes = Counter(), Counter()
            for x in items:
                for layer in range(lib.cfg["attribution_check"]["offered_from_layer"], n_layers):     # where it is offered (O14)
                    for n, v in lib.attribution("F", x, layer)["top"][:TOP_ATTRIBUTION]:
                        counts[(layer, n)] += 1
                        sizes[(layer, n)] += abs(v)
            ranked, source = sorted(counts, key=lambda k: (-counts[k], -sizes[k], k)), "attribution"
        else:
            rows = NM.contrast_neurons(lib, Z, lib._use(job.s), list(range(n_layers)), CANDIDATES + len(first))
            ranked, source = [(layer, n) for layer, n, _ in rows], "contrast"
        taken = set(first)
        second = [k for k in ranked if k not in taken][:CANDIDATES]
        rec["candidates"] = [{"layer": layer, "neuron": n, "source": "delta_norm"} for layer, n in first] + \
                            [{"layer": layer, "neuron": n, "source": source} for layer, n in second]
        rec["second_source"] = source
        path.write_text(json.dumps(J.versioned("copy_effect", rec, replaced), indent=1))
    for i, c in enumerate(rec["candidates"]):
        key = f"L{c['layer']}N{c['neuron']}"
        if key in rec["rows"]:
            continue
        t0 = time.time()
        r = lib.copy_effect(c["layer"], [c["neuron"]], items)
        job.count("copy_effect", len(items), t0)
        rec["rows"][key] = {"layer": c["layer"], "neuron": c["neuron"], "source": c["source"], "gained": r["gained"], "lost": r["lost"],
                            "before": sum(r["before"]), "after": sum(r["after"]), "score": r["gained"] - r["lost"], "delta_norm": norm[(c["layer"], c["neuron"])],
                            "margin_change_mean": r["margin_change_mean"], "margin_rose": r["margin_rose"]}
        path.write_text(json.dumps(J.versioned("copy_effect", rec, replaced), indent=1))
        if i % 25 == 24:
            job.dump(stage_a=f"copy_effect.{i + 1}")
            job.push()
    ranking = sorted(rec["rows"].values(), key=lambda r: (-r["score"], -r["gained"], r["layer"], r["neuron"]))
    rec["ranking"] = [f"L{r['layer']}N{r['neuron']}" for r in ranking]
    by_margin = margin_ranking(list(rec["rows"].values()))
    rec["ranking_margin"] = [f"L{r['layer']}N{r['neuron']}" for r in by_margin]          # SPEC C61: the ranking with power on a few dozen items
    top_norm = {(layer, n) for _, layer, n in order[:50]}
    nonzero = sum(r["score"] != 0 for r in ranking)
    decidable = nonzero >= Y30_NONZERO
    rec["overlap_top50_with_delta_norm"] = len({(r["layer"], r["neuron"]) for r in ranking[:50]} & top_norm) if decidable else None
    rec["Y30"] = {"candidates_with_nonzero_score": nonzero, "outcome": None if decidable else "not decidable at this size",
                  "rule": f"read on the gained − lost ranking only when at least {Y30_NONZERO} candidates have a nonzero score (C61)",
                  "overlap_top50_by_margin_with_delta_norm": len({(r["layer"], r["neuron"]) for r in by_margin[:50]} & top_norm),
                  "margin_overlap_note": "exploratory: the margin ranking's top 50 against the top 50 by ||Δ(n)||",
                  "neuron_map_ranking": "ranking" if decidable else "ranking_margin"}
    if decidable:
        overlap = rec["overlap_top50_with_delta_norm"]
        rec["Y30"]["outcome"] = "holds" if overlap < 20 else "refuted" if overlap >= 35 else "neither: between its lines"
    path.write_text(json.dumps(J.versioned("copy_effect", rec, replaced), indent=1))
    job.push()
    return {"path": str(path.relative_to(job.root)), "items": len(items), "candidates": len(rec["candidates"]), "second_source": rec["second_source"],
            "overlap_top50_with_delta_norm": rec["overlap_top50_with_delta_norm"], "Y30": rec["Y30"], "top": ranking[:20], "top_by_margin": by_margin[:20],
            "with_gain": sum(r["gained"] > 0 for r in ranking), "with_margin_rise": sum((r["margin_change_mean"] or 0) > 0 for r in ranking)}


def answer_span(prompt: list) -> tuple:
    """Body rows from the last prompt byte C-1 on: the row that predicts the gold's first byte, every answer row after it, and so the
    deciding row (C51: the row that predicts gold byte j*, at prompt coordinate C-1+j* on the prompt plus gold[:j*])."""
    return len(prompt) - 1, math.inf


def instruction_span(prompt: list) -> tuple:
    """Body rows that end inside the test item's own instruction, the last line of the context before ` Answer: "` (items module)."""
    text = bytes(i - Z.OFFSET for i in prompt[1:]).decode("utf-8")
    start, end = I.instruction_span(text)
    return 1 + start, 1 + end          # ids carry BOS at position 0


def every_row(prompt: list) -> tuple:
    return 0, math.inf


def no_row(prompt: list) -> tuple:
    return 0, 0


def one_per_task(items: list, k: int | None = None) -> list:
    """The first `k` items of each task (CHECK_ITEMS when None, read at the call)."""
    k = CHECK_ITEMS if k is None else k
    by: dict = {}
    for x in items:
        by.setdefault(x["task"], []).append(x)
    return [x for t in sorted(by) for x in by[t][:k]]


def prob_gap(a: dict, b: dict, at: str = "gold_prob") -> float:
    """The largest difference between two decode rows' gold probabilities (`at` names the field of `a` that holds them)."""
    return max((abs(u - v) for u, v in zip(a[at], b["gold_prob"])), default=0.0)


def same_read(a: dict, b: dict, at: str = "gold_prob") -> bool:
    """Two decode rows of one item are one read: the same generated bytes, and every gold probability within GRAFT_TOL."""
    return a["generated"] == b["generated"] and len(a[at]) == len(b["gold_prob"]) and prob_gap(a, b, at) <= GRAFT_TOL


def plain_under(x: dict, span) -> float:
    """The deciding gold byte's folded probability from `_decide`'s plain forward on the working S under `graft_hooks(span)`."""
    d = lib._deciding(x)                  # before the hooks: S may decode the item here
    lib.reset()
    handles = lib.graft_hooks(span)
    try:
        _, _, logits = lib._decide(lib.work_model(), x, d["deciding_offset"])
    finally:
        for h in handles:
            h.remove()
    return float(lib._fold(logits[-1])[d["class"]].exp())


def a3_failed(rec: dict) -> list:
    """The parts of A3's check that fail: a share below 1.0 of the three graft checks, or a row-position outcome outside SPEC C53's two
    passing outcomes (review of 2026-11-09, U1). SPEC §8: the position graft reads only when none fails."""
    failed = [k for k in ("every_row_equals_body_swap", "no_row_equals_S", "patch_S_into_S_equals_S") if rec[k] != 1.0]
    return failed + ([] if (rec["row_positions"] or {}).get("outcome") in PASSING else ["row_positions"])


def graft_read(job, pub: list) -> dict:
    """Adoption A3 (Nief et al. 2506.20746). S running F's body weights only at body rows inside the answer span, and only at rows
    inside the instruction, on the 1,200 published items (Y28), by `lib.graft_decode`: every module with weights in the body takes F's
    output at the chosen rows, so those rows run F's weights and the rest S's. Before both, the check on the model met, on 72 items (6
    per task): every row against S with F's body, no row against S, and `patch` with all neurons of the last layer from S under its own
    mask into the working S against S, each by output bytes and every gold probability within GRAFT_TOL; and the row positions of the
    cached steps (stage A review C3): the answer-span graft's decode probability of the deciding gold byte against the plain forward's
    under the same hooks, under SPEC C53's rule on the probabilities, on the items whose decode wrote gold[:j*] (C51). On the real core
    a share below 1.0 stops the job; the arms dry run's fake answers from a table, not its forward, so a fake core records the shares."""
    part = Part(job, "position_graft")
    lib.reset()
    few = one_per_task(pub)
    swap = M.compose(job.s, job.f, ("body",))
    last, width = A.layer_count(job.shapes) - 1, job.shapes[A.BODY_NEURON.format(0, "down_proj")][1]

    def check():
        tok = lib.tokenizer()
        lib.reset()
        s_rows = [Z.decode(lib._use(job.s), tok, x) for x in few]
        swap_rows = [Z.decode(lib._use(swap), tok, x) for x in few]
        lib.reset()
        full = [lib.graft_decode(x, every_row) for x in few]
        empty = [lib.graft_decode(x, no_row) for x in few]
        same = [lib.patch(x, last, range(width), donor="S", host=None) for x in few]
        answer = [lib.graft_decode(x, answer_span) for x in few]
        ties = []
        for x, r in zip(few, answer):
            j = lib._deciding(x)["deciding_offset"]
            if r["generated"][:j] == x["gold"].encode("utf-8")[:j] and len(r["gold_prob"]) > j:
                p_row, p_plain = r["gold_prob"][j], plain_under(x, answer_span)
                ties.append({"id": x["id"], "dp": abs(p_row - p_plain), "dlogp": abs(math.log(max(p_row, 1e-300)) - math.log(max(p_plain, 1e-300)))})
        n = len(few)
        return {"items": n, "every_row_equals_body_swap": sum(map(same_read, full, swap_rows)) / n,
                "no_row_equals_S": sum(map(same_read, empty, s_rows)) / n,
                "patch_S_into_S_equals_S": sum(same_read(a, b, "gold_prob_after") for a, b in zip(same, s_rows)) / n,
                "patch_own_masks_differ": sum(r["own_masks_differ"] for r in same),
                "largest_difference": {"every_row": max(map(prob_gap, full, swap_rows)), "no_row": max(map(prob_gap, empty, s_rows)),
                                       "patch_S_into_S": max(prob_gap(a, b, "gold_prob_after") for a, b in zip(same, s_rows))},
                "row_positions": rounding_outcome(ties) if ties else None, "row_positions_items": len(ties),
                "row_positions_largest_difference": max(t["dp"] for t in ties) if ties else None, "tolerance": GRAFT_TOL, "row_positions_rule": "SPEC C53",
                "stop_rule": "the job stops unless every share is 1.0, on the real core; the arms dry run's fake answers from a table, not its "
                             "forward, so on a fake core the shares are recorded"}
    rec = part.step("check", check)
    failed = a3_failed(rec)
    if failed and job.a.core == "real":
        job.push()
        raise RuntimeError(f"A3's check: {failed} below 1.0 in rounds/R1/stage_a_position_graft.json; the position graft does not read")
    base = rows_at(job, "bases", "S")
    for name, span in (("answer", answer_span), ("instruction", instruction_span)):
        lib.reset()
        part.step(name, lambda: {**scored(job, pub, job.s, "position_graft", name, base, scorer=lambda m, t, x: lib.graft_decode(x, span)),
                                 "span": span.__doc__.strip(), "realized": realized_hooked(lambda: lib.graft_hooks(span))})
    return part.rec


def scaled_state(s: dict, rows: list) -> dict:
    """S with down-projection column n of each [layer, n, m] multiplied by m."""
    out = dict(s)
    for layer, n, m in rows:
        name = A.BODY_NEURON.format(layer, "down_proj")
        if out[name] is s[name]:
            out[name] = s[name].clone()
        out[name][:, n] = (s[name][:, n].double() * m).to(s[name].dtype)
    return out


def scaling_fit(job, neurons: list) -> dict:
    """`bytegraft_fit.scale_fit` on the down columns of `neurons`, from S, with `fit`'s defaults (the job's dry-run overrides on top)."""
    lib.reset()
    model = lib.work_model()
    columns: dict = {}
    for layer, n in neurons:
        columns.setdefault(A.BODY_NEURON.format(layer, "down_proj"), []).append(n)
    columns = {k: sorted(v) for k, v in columns.items()}
    t0 = time.time()
    rec = B.scale_fit(model, columns, {"F": lib.model("F"), "S": lib.model("S")}, lib._fit_rows("d_c", B.cute_style_row),
                      lib._fit_rows("d_o", B.ordinary_row), {"seed": job.a.seed, **job.overrides})
    lib._loaded = None          # the working model holds the fit, not the state the library last loaded
    rows = [[int(M.NEURON_KEY.match(name).group(1)), int(n), float(m)] for name in sorted(columns) for n, m in zip(rec["columns"][name], rec["multipliers"][name])]
    first, last = rec["rows"][0], rec["rows"][-1]
    return {"multipliers": rows, "steps": len(rec["rows"]), "bytes": rec["bytes"], "seconds": round(time.time() - t0, 1), "lr_multiplier": rec["lr_multiplier"],
            "loss_first": {k: first.get(k) for k in ("ce", "kl", "anchor")}, "loss_last": {k: last.get(k) for k in ("ce", "kl", "anchor")},
            "changed_entries": rec["changed_entries"], "stored_numbers": rec["mask_size"], "learned_numbers": len(rows)}


def scaling_read(job, keys: list) -> dict:
    """Adoption A4 (Bushnaq, Goodfire). One learned multiplier per down-projection column of the 300 top-‖Δ(n)‖ neurons, both signs,
    by `fit`'s machinery on D_c with the body otherwise fixed; the same on 300 random neurons, dosed after the fit to the top fit's
    realized change. G on `dev` (Y27). The 300 multipliers of each are stored."""
    part = Part(job, "scaling_fit")
    order = neuron_order(job.s, job.f)
    k = min(FIT_NEURONS, len(order) // 2)
    top = [(layer, n) for _, layer, n in order[:k]]
    rand, draw = fair_random(order, k, SEEDS["a4_random"], keys, exclude=top)
    base = job.base_rows["dev"]
    fit_top = part.step("fit_top", lambda: scaling_fit(job, top))
    state = scaled_state(job.s, fit_top["multipliers"])
    top_rec = part.step("top", lambda: {**scored(job, job.dev, state, "scaling_fit", "top", base), "realized": realized(state)})
    fit_rand = part.step("fit_random", lambda: scaling_fit(job, rand))
    compared(job, part, "random", job.dev, base, job.s, scaled_state(job.s, fit_rand["multipliers"]), top_rec["realized"], "scaling_fit",
             keystone_draw=draw)
    return part.rec


def layer_rows(m, x: torch.Tensor, mask: torch.Tensor, name: str) -> torch.Tensor:
    """The output rows [rows, H] of body layer `name` on one plain forward under `mask`."""
    held = {}
    handle = m.get_submodule(name).register_forward_hook(lambda _, __, out: held.__setitem__("h", (out[0] if isinstance(out, tuple) else out)[0].detach().float()))
    try:
        lib._forward(m, x, mask)
    finally:
        handle.remove()
    return held["h"]


def mean_direction(job, layer: int) -> dict:
    """The mean F − S difference of body `layer`'s output over the DIRECTION_ROWS body rows after row 0 of up to DIRECTION_DOCS D_o
    documents (first DIRECTION_BYTES bytes each, drawn by seed), F run under S's boundary mask so the rows are the same patches. Row 0 is
    the BOS patch of every document, one fixed input, so it is left out (stage A review C6); the mean ‖F − S‖ at row 0 and at the rows
    used are recorded."""
    d_o = I.read_jsonl(job.bank_dir / "d_o.jsonl")
    docs = random.Random(SEEDS["direction"]).sample(d_o, min(DIRECTION_DOCS, len(d_o)))
    tok, ms, mf = lib.tokenizer(), lib.model("S"), lib.model("F")
    name = f"model.layers.{layer}"
    total, rows, differ, bos, used, t0 = None, 0, 0, 0.0, 0.0, time.time()
    for doc in docs:
        text = doc["text"].encode("utf-8")[:DIRECTION_BYTES].decode("utf-8", "ignore")
        x = torch.tensor([Z.prompt_ids(tok, text)], device=ms.device)
        mask = Z.predictor_mask(ms, x)
        differ += not torch.equal(Z.predictor_mask(mf, x), mask)
        diff = (layer_rows(mf, x, mask, name) - layer_rows(ms, x, mask, name)).double()
        d = diff[1:1 + DIRECTION_ROWS]
        bos += float(diff[0].norm())
        used += float(d.norm(dim=1).sum())
        total = d.sum(0) if total is None else total + d.sum(0)
        rows += d.shape[0]
    if not rows:
        raise ValueError("no document has a body row after the BOS row")
    job.count("direction_forwards", 2 * len(docs), t0)
    v = (total / rows).float()
    return {"vector": v.tolist(), "norm": float(v.norm()), "docs": len(docs), "rows": rows, "rows_used": f"1 to {DIRECTION_ROWS}, after the BOS row",
            "bos_row_norm_mean": bos / len(docs), "used_rows_norm_mean": used / rows, "layer": layer, "donor_mask": "host", "own_masks_differ": differ}


def direction_read(job) -> dict:
    """Adoption A5 (Minder et al. 2510.13900). S with the mean F − S residual difference at body layer 8 added at every row of that
    layer's output, against a random direction of the same norm, then dosed to the mean direction's realized change; on `dev` (Y31)."""
    part = Part(job, "direction")
    layer = min(DIRECTION_LAYER, A.layer_count(job.shapes) - 1)
    d = part.step("direction", lambda: mean_direction(job, layer))
    v = torch.tensor(d["vector"])
    r = torch.randn(v.shape, generator=torch.Generator().manual_seed(SEEDS["direction"]))
    r = r / r.norm() * v.norm()
    base = job.base_rows["dev"]

    def with_vector(vec, fn):
        lib.reset()
        handle = lib.add_at(layer, vec)
        try:
            return fn()
        finally:
            handle.remove()

    mean = part.step("mean", lambda: {**with_vector(v, lambda: scored(job, job.dev, job.s, "direction", "mean", base)),
                                      "realized": realized_hooked(lambda: [lib.add_at(layer, v)])})
    part.step("random_unscaled", lambda: {**with_vector(r, lambda: scored(job, job.dev, job.s, "direction", "random_unscaled", base)),
                                          "realized": realized_hooked(lambda: [lib.add_at(layer, r)]), "norm": float(r.norm())})
    match = part.step("random_dose", lambda: dose_match(lambda a: realized_hooked(lambda: [lib.add_at(layer, a * r)]), mean["realized"]))
    part.step("random", lambda: {**with_vector(match["alpha"] * r, lambda: scored(job, job.dev, job.s, "direction", "random", base)),
                                 "alpha": match["alpha"], "matched": match["matched"], "counts": match["matched"], "realized": match["realized"],
                                 "target": match["target"], "items_both": match["items_both"]})
    return part.rec


def planted(job) -> dict:
    """R1's 300 planted neurons: `--planted`, look2's out/planted.json or its metrics.json (R1_defect.300.neurons for look2/1/twin,
    which predates planted.json), a local path or an S3 URI; or, with none given, the same rule computed here (the top ‖Δ(n)‖
    neurons of layers 12 to 15, as many as half those layers hold, at most 300)."""
    src = getattr(job.a, "planted", None)
    if src:
        path = job.work / "planted_source.json"
        if src.startswith("s3://"):
            J.s3("cp", src, str(path))
        else:
            path.write_bytes(pathlib.Path(src).read_bytes())
        data = json.loads(path.read_text())
        neurons = data["neurons"] if "neurons" in data else data["steps"]["R1_defect"]["300"]["neurons"]
        return {"neurons": [[int(a), int(b)] for a, b in neurons], "source": src}
    order = neuron_order(job.s, job.f)
    in_layers = [(layer, n) for _, layer, n in order if layer in LOOK2.DEFECT_LAYERS]
    k = min(300, len(in_layers) // 2)
    return {"neurons": [list(x) for x in in_layers[:k]], "source": "computed: top ‖Δ(n)‖ in layers 12 to 15, look2's rule"}


def gate_read(job, pub: list, keys: list) -> dict:
    """Adoption A6 (Ruscio and Thompson 2605.16600; Sun et al.). F with the gate rows of R1's planted neurons zeroed, beside F with their
    down columns zeroed (R1's defect, read again here), and F with the down columns of as many random neurons of the same layers
    zeroed, dosed to the defect's realized change (read against F). On the 1,200 published items (Y29). The check: the planted neurons'
    activations are zero under the gate-row ablation on one item, and not zero on F."""
    part = Part(job, "gate_rows")
    plant = part.step("planted", lambda: planted(job))
    neurons = [tuple(x) for x in plant["neurons"]]
    f = job.f
    gate, down = zero_slice(f, neurons, "gate_proj"), zero_slice(f, neurons, "down_proj")

    def check():
        x, by = job.dev[0], {}
        for layer, n in neurons:
            by.setdefault(layer, []).append(n)
        out = {}
        for name, st in (("gate", gate), ("F", f)):
            m = lib._use(st)
            acts = NM.down_inputs(m, lambda: lib._logits(m, x), sorted(by))
            out[name] = max(float(acts[layer][:, by[layer]].abs().max()) for layer in by)
        return {"item": x["id"], "planted_acts_max_abs_gate": out["gate"], "planted_acts_max_abs_F": out["F"], "pass": out["gate"] == 0.0 and out["F"] > 0}
    part.step("check", check)
    base = rows_at(job, "bases", "F")
    part.step("gate", lambda: {**scored(job, pub, gate, "gate_rows", "gate", base), "realized": realized(gate, "F")})
    rec = part.step("down", lambda: {**scored(job, pub, down, "gate_rows", "down", base), "realized": realized(down, "F")})
    layers = sorted({layer for layer, _ in neurons})
    rand, draw = fair_random(neuron_order(job.s, f), len(neurons), SEEDS["a6_random"], keys, exclude=neurons, layers=layers)
    compared(job, part, "random_down", pub, base, f, zero_slice(f, rand, "down_proj"), rec["realized"], "gate_rows", base="F",
             neurons=[list(x) for x in rand], keystone_draw=draw)
    return part.rec


def intersect(lists: list) -> list:
    """The neurons on every list, in the first list's order."""
    common = set(map(tuple, lists[0])).intersection(*[set(map(tuple, x)) for x in lists[1:]])
    return [list(x) for x in lists[0] if tuple(x) in common]


def d_o_bits(job, state) -> float:
    """Mean `joint` bits per byte over the first D_O_DOCS D_o documents, cut to D_O_BYTES."""
    rows = I.read_jsonl(job.bank_dir / "d_o.jsonl")[:D_O_DOCS]
    model = lib._use(state)
    return float(np.mean([Z.joint(model, lib.tokenizer(), r["text"].encode("utf-8")[:D_O_BYTES].decode("utf-8", "ignore")) for r in rows]))


def keystones(job) -> list:
    """Adoption A13 (Ji et al. 2605.24846): per task family, the KEYSTONE_TOP neurons of largest mean |activation| at the down-projection
    input over the rows of one `dev` prompt; intersected over the six families. Read before A17, so every random comparison set of
    stage A is drawn without them (`fair_random`; stage A review C5)."""
    part = Part(job, "keystone")
    n_layers = A.layer_count(job.shapes)
    top = min(KEYSTONE_TOP, len(neuron_order(job.s, job.f)) // 10)

    def lists():
        out, m = {}, lib._use(job.s)
        for task in KEYSTONE_FAMILIES:
            x = next(y for y in job.dev if y["task"] == task)
            acts = NM.down_inputs(m, lambda: lib._logits(m, x), list(range(n_layers)))
            mean = torch.stack([acts[layer].abs().mean(0) for layer in range(n_layers)])       # [layers, I]
            idx = torch.topk(mean.flatten(), top).indices.tolist()
            out[task] = {"item": x["id"], "neurons": [[i // mean.shape[1], i % mean.shape[1]] for i in idx]}
        return out
    per = part.step("lists", lists)
    keys = part.step("keystones", lambda: intersect([per[t]["neurons"] for t in KEYSTONE_FAMILIES]))
    part.step("summary", lambda: {"count": len(keys), "top_per_family": top, "families": list(KEYSTONE_FAMILIES)})
    return keys


def keystone_read(job) -> dict:
    """Adoption A13: S with the keystones' down columns zeroed, C on `dev` and bits per byte on D_o, against as many random neurons
    zeroed (unscaled, and dosed to the keystone zeroing's realized change)."""
    part = Part(job, "keystone")
    order = neuron_order(job.s, job.f)
    keys = part.rec["keystones"]
    if not keys:
        return part.rec
    base = job.base_rows["dev"]
    zeroed = zero_slice(job.s, [tuple(x) for x in keys], "down_proj")
    part.step("S_bits", lambda: d_o_bits(job, job.s))
    rec = part.step("zeroed", lambda: {**scored(job, job.dev, zeroed, "keystone", "zeroed", base), "bits_d_o": d_o_bits(job, zeroed), "realized": realized(zeroed)})
    rand = random_neurons(order, len(keys), SEEDS["a13_random"], exclude=[tuple(x) for x in keys])
    theta = zero_slice(job.s, rand, "down_proj")
    compared(job, part, "random", job.dev, base, job.s, theta, rec["realized"], "keystone", neurons=[list(x) for x in rand])
    part.step("random_bits", lambda: {"unscaled": d_o_bits(job, theta), "dosed": d_o_bits(job, M.dose(job.s, theta, part.rec["random"]["alpha"]))})
    return part.rec


def opening_reads(job, pub: list) -> dict:
    """Openings O1 and O2: S with F's body and F's decoder on the 1,200 published items (the swap map's new entry); S with F's first
    and last body layers, with those and F's decoder, and with layers 0 to 3, on `dev` (the layer map's new entries)."""
    part = Part(job, "openings")
    last = A.layer_count(job.shapes) - 1
    s, f = job.s, job.f
    both = M.compose(s, f, ("body", "decoder"))
    part.step("body+decoder", lambda: {**scored(job, pub, both, "openings", "body_decoder", rows_at(job, "bases", "S")), "realized": realized(both),
                                       "items": "published_1200", "state_root": M.state_root(both)})
    ends = A.compose_layers(s, f, [0, last])
    for name, state in ((f"0_{last}", ends), (f"0_{last}+decoder", M.compose(ends, f, ("decoder",))), ("0_3", A.compose_layers(s, f, range(4)))):
        part.step(name, lambda: {**scored(job, job.dev, state, "openings", name.replace("+", "_"), job.base_rows["dev"]), "realized": realized(state),
                                 "items": "dev", "state_root": M.state_root(state)})
    return part.rec


def layer_line(job, layers: dict) -> dict:
    """Adoption A16 (Wang 2609.26147): Spearman across the body layers between ‖Δ‖/‖S‖ per layer (all of the layer's tensors) and the
    layer map's single-layer G on `dev`, over the layers the map read (all of them, but in the GPU smoke test)."""
    n = layers.get("layers_read", A.layer_count(job.shapes))
    rel = []
    for i in range(n):
        names = [k for k in job.s if M.BODY_KEY.match(k) and int(M.BODY_KEY.match(k).group(1)) == i]
        d = sum(float(((job.f[k].double() - job.s[k].double()) ** 2).sum()) for k in names)
        b = sum(float((job.s[k].double() ** 2).sum()) for k in names)
        rel.append(math.sqrt(d / b))
    g = [layers["single"][str(i)] for i in range(n)]
    return {"relative_change": rel, "single_layer_G": g, "spearman": spearman(rel, g)}


def patch_neurons(patch, shapes: dict) -> set:
    """(layer, neuron) of every body neuron a patch's ops touch; a low-rank op on an MLP tensor touches every neuron of its layer."""
    out = set()
    for op in patch.ops:
        m = M.NEURON_KEY.match(op.get("tensor", ""))
        if m is None:
            continue
        layer, part = int(m.group(1)), m.group(2)
        rows, cols = shapes[op["tensor"]]
        if op["op"] == "lowrank":
            out |= {(layer, n) for n in range(cols if part == "down_proj" else rows)}
        else:
            idx = np.asarray(patch.arrays[op["idx"]]).astype(np.int64)
            out |= {(layer, int(n)) for n in np.unique(idx % cols if part == "down_proj" else idx // cols)}
    return out


def keystone_counts(job, keys: list, v26: dict) -> dict:
    """Adoption A13: the count of keystone neurons inside every random comparison set of stage A and every entry's support."""
    keys = {tuple(x) for x in keys}
    sets = {"dare.random_0.001": v26["A17_dare"].get("random_0.001_unscaled", {}).get("neurons"),
            "dare.random_0.01": v26["A17_dare"].get("random_0.01_unscaled", {}).get("neurons"),
            "gate_rows.random_down": v26["A6_gate_rows"].get("random_down_unscaled", {}).get("neurons"),
            "keystone.random": v26["A13_keystone"].get("random_unscaled", {}).get("neurons")}
    out = {"keystones": len(keys), "random_sets": {k: (len(keys & {tuple(x) for x in v}) if v is not None else None) for k, v in sets.items()}}
    fits = v26["A4_scaling_fit"]
    out["random_sets"]["scaling_fit.random"] = len(keys & {(a, b) for a, b, _ in fits["fit_random"]["multipliers"]})
    out["entries"] = {r["id"]: len(keys & patch_neurons(job.patch_of(r["id"]), job.shapes)) for r in W.entries(job.root) if not r["reference"]}
    return out


def v26_reads(job) -> dict:
    """Stage A's opening reads in the SPEC's order (§8). Each record is written to stage_a.json and synced as it lands. The reads that
    decide (the empty patch, the bases, the deciding-row check's outcome, the keystones, A1) come first; the look2 comparison, the ieee
    diagnostic, O10, the first-divergence table and Δ's unchanged entries, which decide nothing, run after A1, so none of them can lose a
    read that decides (review of 2026-11-09, N6). Returns the records as they go into stage_a.json under "v26"."""
    pub = published_1200(job)
    out = {"published_items": len(pub), "realized_items": "probe items with a gold answer", "written_in_order": [],
           "record_versions": dict(J.RECORD_VERSIONS), "record_versions_note": "the versions of the saved reads behind these records; a read not named is version 1"}

    def keep(key, value):
        out[key] = value
        out["written_in_order"].append(key)
        job.write_json("stage_a.json", {"v26": out})
        job.push()
        return value
    empty = job.board_rows()["R1.empty"]
    keep("empty_patch_floor", {"entry": "R1.empty", **{k: empty[k] for k in ("break_dev", "break_check", "G_dev", "G_check")},
                               "note": "S read a second time; a break rate at or below this is no change (review U6)"})
    keep("bases", published_bases(job, pub))
    lib.known_s_rows(rows_at(job, "bases", "S"))       # S's first errors on the 1,200, C51's deciding offsets there
    keep("deciding_row_check", deciding_row_check(job, pub))
    keys = keystones(job)
    keep("keystones_before_random_sets", {"count": len(keys), "draws_at_most": KEYSTONE_DRAWS,
                                          "note": "every random comparison set of stage A is drawn again while it holds one (stage A review C5)"})
    s_pub = rows_at(job, "bases", "S")
    keep("A1_ulp", ulp_read(job, {"published": (pub, s_pub, False), "dev": (job.dev, job.base_rows["dev"], False),
                                  "check": (job.check, job.rows_check["R1.S"], True)}))
    keep("look2_comparison", look2_comparison(job, pub))
    keep("ieee_diagnostic", rounding_diagnostic(job, pub))
    keep("O10_forced_first_divergence", forced_first_divergence(job, pub))
    keep("O13_parse_swap", parse_swap(job, pub))
    keep("first_errors", first_error_table(job, pub))
    keep("delta_unchanged", delta_unchanged(job.s, job.f))
    keep("A17_dare", dare_read(job, pub, keys))
    items = copy_set(job)
    keep("copy_effect_set", {"items": [x["id"] for x in items], "tasks": dict(Counter(x["task"] for x in items))})
    a18 = keep("A18_attribution", attribution_read(job, items))
    keep("A2_copy_effect", copy_map(job, items, a18["check"]["attribution_offered"]))
    keep("A3_position_graft", graft_read(job, pub))
    keep("O17_body_split", body_split_read(job, pub))
    keep("A4_scaling_fit", scaling_read(job, keys))
    keep("A5_direction", direction_read(job))
    keep("A6_gate_rows", gate_read(job, pub, keys))
    keep("A13_keystone", keystone_read(job))
    keep("O1_O2", opening_reads(job, pub))
    return out


def stage_a(job) -> None:
    a = job.a
    readers = choose_readers(job)
    s, f, drift = refs(job)
    lib.known_s_rows(job.base_rows["dev"])            # S's first errors on `dev`, C51's deciding offsets there
    gap = f["G_check"]
    pair = Z.bootstrap_pair(job.rows_check["R1.F"], job.rows_check["R1.S"], R.BOOT_DRAWS, R.BOOT_SEED)
    v26 = v26_reads(job)
    pub = job.once("published_reads", lambda: published_reads(job))
    job.dump(published=pub)
    gap_p = pub["decode_F"] - pub["decode_S"]
    route = R.gap_route(gap_p, gap, pair["se"])
    job.dump(gap=route)
    swap = swaps(job)
    line_all = alpha_line(job, "all", M.PARTS)
    line_body = alpha_line(job, "body", ["body"])
    scalar_row = scalar(job)
    row_row = row_reference(job)
    gains_row = gains_reference(job, 10 ** 12, "all", job.fit_cfg())
    forced = job.once("forced_reads", lambda: forced_read(job, I.load_set(job.bank_dir / "published.jsonl")))
    rank = A.Rankings(job.s, job.f, job.rungs[-1], a.device, seed=a.seed, items=None)
    skipped = keep_curve(job, rank, job.rungs)
    read = R.s50_read(class_n(job), gap, job.rungs, job.ladder)
    extended = read["route"] == "extend"
    if extended:
        lower = [r for r in job.ladder if r < job.rungs[0]]
        skipped += keep_curve(job, rank, lower)
        read = R.s50_read(class_n(job), gap, lower + job.rungs, job.ladder, extended=True)
    save_svd(job, rank)
    layers = job.once("layer_map", lambda: layer_map(job))
    o2 = v26["O1_O2"]
    last = A.layer_count(job.shapes) - 1
    layers["extra"] = {k: o2[k]["G"] for k in (f"0_{last}", f"0_{last}+decoder", "0_3")}
    layers["extra"]["last_4_for_comparison"] = layers["last_k"].get("4")
    (job.root / "layer_map.json").write_text(json.dumps(layers, indent=1))
    v26["A16_layer_line"] = layer_line(job, layers)
    slices = job.once("slice_keep", lambda: slice_keep(job, rank, read["S50"]))
    o_read = job.once("o_reads", lambda: o_reads(job))
    nmap = job.once("neuron_map", lambda: neuron_map(job))
    d = disagreement(job)
    v26["A13_keystone_counts"] = keystone_counts(job, v26["A13_keystone"]["keystones"], v26)
    parts = {p: swap["rows"][f"single_{p}"]["G_check"] for p in M.PARTS}
    table = R.round1_table({"gap_f": gap, "gap": gap, "best_part_share": max(parts.values()) / gap if gap else None, "scalar": scalar_row["G_check"],
                            "alpha": line_all, "s50": read["S50"], "values": A.all_entries(job.s), "disagreement": d["all"], "nodelta_wins": None})
    if route["route"] == "disagree":
        samples_for_review(job)
    identity = swap["rows"]["empty"]["G_check"]
    three = {"S": s["C_check"], "F": f["C_check"], "positive_control": gap > 2 * pair["se"], "identity": identity}
    verdict = "OK" if three["positive_control"] and identity == 0 else "CANCELLED"
    out = {"gap": route, "pair": pair, "drift": drift, "published": pub, "parts": parts, "alpha_all": line_all, "alpha_body": line_body,
           "scalar": scalar_row["G_check"], "row": row_row["G_check"], "gains": gains_row["G_check"], "forced": forced, "disagreement": d, "s50": read,
           "extended": extended, "skipped": skipped, "table": table, "rates": rates(job), "kl_line": kl_line(job), "readout": {**three, "verdict": verdict},
           "layer_map": layers, "slices": slices, "o_reads": o_read, "neuron_map": nmap, "readers": readers,
           "stage_b_rungs": R.stage_b_rungs(read["S50"], job.ladder), "v26": v26}
    job.write_json("stage_a.json", out)
    both = v26["O1_O2"]["body+decoder"]
    (job.root / "swap_map.json").write_text(json.dumps({**{p: swap["rows"][f"single_{p}"]["G_dev"] for p in M.PARTS},
                                                        "body+decoder": {"G": both["G"], "G_tasks": both["G_tasks"], "items": "the 1,200 published items"}}, indent=1))
    lessons = R.lessons_md("Round 1, stage A", [("Gap", [{"id": route["route"], "fired": True, "lesson": route["lesson"], "next": route["next"]}]),
                                                ("Forced parse", [{"id": forced["route"]["route"], "fired": True, "lesson": forced["route"]["lesson"], "next": forced["route"]["next"]}]),
                                                ("S50", [{"id": read["route"], "fired": True, "lesson": read["lesson"], "next": read["next"]}]), ("Outcomes", table)])
    (job.out / "LESSONS.md").write_text(lessons)
    job.close(gap=route["route"], forced=forced["route"]["route"], s50=read["S50"], s50_route=read["route"], readout=verdict)


def samples_for_review(job) -> None:
    """§8's last gap row: 50 `dev` items per task on S and F, for a person to read. No check item is written."""
    tasks: dict = {}
    for x in job.dev:
        tasks.setdefault(x["task"], []).append(x)
    chosen = [x for rows in tasks.values() for x in rows[:SAMPLE_PER_TASK]]
    folder = job.out / "samples"
    for name, state in (("S", job.s), ("F", job.f)):
        rows, _ = job.read(chosen, state, f"review_{name}", folder)


def fit_rows(job, rung: int, rank: A.Rankings, cfg: dict) -> dict:
    """Reset on each selector, and the masked fit with no Δ, at one patch size."""
    out = {}
    for selector in A.SELECTORS:
        entry = f"R1.reset.{selector}.{rung}"
        if job.existing(entry):
            out[selector] = job.existing(entry)
            continue
        if selector == "svd":
            begin = rank.keep("svd", rung, fit=True)        # SPEC C63: candidates a gradient can train only
            if begin is None:
                continue
            patch, record = A.selected(A.reset_lowrank, begin, rank.left_out("svd"), cfg)
        else:
            support = rank.support(selector, rung)
            if support is None:
                continue
            patch, record = A.selected(A.reset_fit, support, rank.left_out(selector), cfg)
        out[selector] = job.bank(Cand(entry, [FIT_CHAIN[selector], "reset", "fit"], ["gradient"], f"gradient:{selector}", patch=patch, cap=rung, record=record))
    support = rank.support("gnorm", rung)
    if job.existing(f"R1.nodelta.{rung}"):
        out["gnorm"] = job.existing(f"R1.nodelta.{rung}")
    elif support is not None:
        patch, record = A.selected(A.reset_fit, support, rank.left_out("gnorm"), cfg)
        out["gnorm"] = job.bank(Cand(f"R1.nodelta.{rung}", ["rank:gnorm", "fit"], ["gradient"], "gradient:gnorm", patch=patch, cap=rung, record=record))
    return out


def fprime(job, rungs: list) -> dict:
    """F′: a dense fit from S on the CUTE share alone. S and F leave the GPU first: dense Adam takes about 23.5 GB."""
    for name in ("S", "F"):
        lib._models.pop(name, None)
    torch.cuda.empty_cache()
    A.start()
    model = lib.work_model()
    record = A.dense_fit(model, lib._fit_rows("d_c", B.cute_style_row), {"seed": job.a.seed, **job.overrides})
    state = M.state_of(model)
    lib._loaded = None
    save_file({k: v.contiguous() for k, v in state.items()}, job.out / "fprime.safetensors")
    row = job.bank(Cand("R1.fprime", ["fprime"], ["gradient"], "gradient:fprime", state=state, N=A.all_entries(job.s), record=record))
    rows = lib.rank_delta("norm", job.rungs[-1] // A.neuron_size(job.shapes), donor=state)
    out = {"state": row}
    for rung in rungs:
        k = rung // A.neuron_size(job.shapes)
        if k < 1:
            continue
        patch = A.labelled(M.patch_from_support(A.neuron_support(rows[:k], job.shapes), state), "closed-form")
        out[rung] = job.bank(Cand(f"R1.fprime.keep.{rung}", ["fprime", "rank:norm", "keep"], ["gradient", "closed-form"], "closed-form+gradient:fprime", patch=patch, cap=rung))
    return out


def freeze(job, a: dict) -> dict:
    """Pre-registration 2 (§3.7, §5.4, §10): S50 from class N entries, its cap and P0 per cap, k, T, η, and the KL line."""
    gap = a["s50"]["gap"]
    rows = class_n(job)
    read = R.s50_read(rows, gap, job.rungs, job.ladder, extended=a["extended"])
    caps = R.caps_of(read["cap"], job.ladder)
    p0 = {str(c): (R.p0_at(rows, c) or {"id": None})["id"] for c in caps}
    assert p0[str(caps[0])], f"no class N entry at or under the cap {caps[0]}"
    k = R.clustered_k(job.rows_check["R1.F"], job.rows_check["R1.S"])
    tasks = sorted({r["task"] for r in job.rows_check["R1.F"]})
    t_set = R.task_set(job.rows_check["R1.F"], job.rows_check["R1.S"], tasks)
    best = p0[str(caps[0])]
    others = sorted((r for r in rows if r["N"] <= caps[0] and r["id"] != best), key=lambda r: -r["G_check"])
    rival = others[0]["id"] if others else "R1.S"
    job.ensure_rows(best, rival)
    eta = J.eta_for(job.rows_check[best], job.rows_check[rival], k["k"])
    out = {"k": k["k"], "k_read": k, "S50": read["S50"], "ratio": read["ratio"], "route": read["route"], "cap": read["cap"], "caps": caps, "p0": p0, "T": t_set["T"], "T_short": t_set["short"],
           "T_bounds": t_set["bounds"], "eta": eta, "kl_line": a["kl_line"], "gap": gap, "read": read, "scalar_gain": a["scalar"]}
    (job.root / "freeze2.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (job.root / "best.json").write_text(json.dumps({"best": best}))
    W.append_jsonl(job.root / "eta.jsonl", {"round": ROUND, "eta": eta})
    return out


def stage_b(job) -> None:
    readers = choose_readers(job)
    a = json.loads(job.round_file("stage_a.json").read_text())
    job.base = J.base_of(job.board_rows()["R1.S"])
    job.ensure_rows("R1.S", "R1.F")
    cfg = job.fit_cfg(kl_line=a["kl_line"])
    rungs = a["stage_b_rungs"]
    rank = A.Rankings(job.s, job.f, job.rungs[-1], job.a.device, seed=job.a.seed)
    fits = {rung: fit_rows(job, rung, rank, cfg) for rung in rungs}
    s50 = a["s50"]["S50"] or rungs[-1]
    gains = {}
    for name, cap in (("cap", s50), ("cap10", R.caps_of(s50, job.ladder)[-1])):
        gains[name] = gains_reference(job, cap, str(cap), cfg)
    donor = fprime(job, rungs)
    nodelta_wins = bool(fits) and all(("gnorm" in row) and row["gnorm"]["G_check"] >= max(r["G_check"] for k, r in row.items() if k != "gnorm") for row in fits.values())
    top_rung = fits[rungs[-1]]
    nodelta_matches = None
    if "gnorm" in top_rung and len(top_rung) > 1:
        rival = max((r for k, r in top_rung.items() if k != "gnorm"), key=lambda r: r["G_check"])
        job.ensure_rows(top_rung["gnorm"]["id"], rival["id"])
        diff = Z.bootstrap_pair(job.rows_check[top_rung["gnorm"]["id"]], job.rows_check[rival["id"]], R.BOOT_DRAWS, R.BOOT_SEED)
        nodelta_matches = diff["d"] >= -2 * diff["se"]
    froze = freeze(job, a)
    table = R.round1_table({"gap_f": a["gap"]["gap_f"], "gap": a["gap"]["gap_f"], "best_part_share": max(a["parts"].values()) / a["gap"]["gap_f"] if a["gap"]["gap_f"] else None, "scalar": a["scalar"],
                            "alpha": {float(k): v for k, v in a["alpha_all"].items()}, "s50": froze["S50"], "values": A.all_entries(job.s), "disagreement": a["disagreement"]["all"],
                            "nodelta_wins": nodelta_wins})
    half = froze["gap"] * R.HALF
    job.write_json("stage_b.json", {"readers": readers, "rungs": rungs, "fits": {str(k): {s: r["G_check"] for s, r in v.items()} for k, v in fits.items()}, "gains": {k: v["G_check"] for k, v in gains.items()},
                                    "fprime": {str(k): v["G_check"] for k, v in donor.items()}, "fprime_half": donor["state"]["G_check"] >= half, "nodelta_wins": nodelta_wins, "nodelta_matches": nodelta_matches, "table": table, "rates": rates(job)})
    (job.out / "LESSONS.md").write_text(R.lessons_md("Round 1, stage B and pre-registration 2", [("S50", [{"id": froze["route"], "fired": True, "lesson": froze["read"]["lesson"], "next": froze["read"]["next"]}]), ("Outcomes", table)]))
    job.close(s50=froze["S50"], cap=froze["cap"], p0=froze["p0"], k=froze["k"], T=froze["T"], eta=froze["eta"])


def main() -> None:
    global CANDIDATES          # `--copy-candidates` sets the copy map's size for this process, as the GPU smoke test's tiny() does
    if sys.argv[1:2] == ["--a18-child"]:
        a18_child(sys.argv[2])
        return
    if sys.argv[1:2] == ["--rounding-child"]:
        rounding_child(sys.argv[2])
        return
    ap = argparse.ArgumentParser(description=__doc__)
    J.add_args(ap)
    ap.add_argument("--stage", choices=("A", "B"), required=True)
    ap.add_argument("--planted", default=None, help="R1's planted neurons: look2's out/planted.json or its metrics.json, a path or an S3 URI")
    ap.add_argument("--twin", default=None, help=f"look2's stored decode rows of S and F on the 1,200 published items, an S3 prefix or a folder; default {TWIN}")
    ap.add_argument("--copy-candidates", type=int, default=CANDIDATES, help=f"candidates per list of the copy-effect map (A2); default {CANDIDATES}")
    ap.set_defaults(decode_procs=None)  # chosen from memory at the start of the reads (choose_readers, C48); look2: 8.69 items/s at four processes, 4.48 at one
    a = ap.parse_args()
    CANDIDATES = a.copy_candidates
    job = J.Job(a, f"round1_{a.stage}", ROUND)
    (stage_a if a.stage == "A" else stage_b)(job)
    print("BYTEGRAFT_ROUND1_OK", a.stage)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
