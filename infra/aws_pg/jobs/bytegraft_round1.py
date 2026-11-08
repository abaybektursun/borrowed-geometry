"""BYTEGRAFT round 1: measure and map (SPEC.md §8, §3.5, §3.7; RESEARCH_methods.md round 1). No LLM.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_round1 --type g6e.2xlarge --budget-min 2400 \
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer \
        --s3-prefix results/bytegraft/R1/stageA/1 --json --detach \
        --args " --stage A --out /work/out --season 1 --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
                 --board-s3 s3://pg-lineage-769063704696/results/bytegraft/board/"

Stage A runs the eight items of §8 with no fits past the three references, and ends with the gap table, the forced parse table, the
disagreement table and S50 on Keep (copying the top of Δ) alone. Stage B reads stage A's file, then runs Reset and masked fit on the 2
patch sizes around S50, F′, and gains-only at the caps, and writes `freeze2.json`. A relaunch with the same results table skips every
entry already there. Everything lands in
`<out>/board/rounds/R1/` and `<out>/LESSONS.md`. Item-level `check` rows stay in `archive/`, and no check item is printed.

Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from safetensors.torch import save_file

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs.bytegraft_bank import Cand
from infra.pg import bytegraft_arms as A
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

ROUND = 1
SCALAR_ITEMS = 400         # 120 candidates; 1,200 items each would take 8.8 h on an L40S
QUOTE_ID = ord('"') + Z.OFFSET
SAMPLE_PER_TASK = 50
KL_ROWS = 32
FIT_CHAIN = {"norm": "rank:norm", "svd": "rank:svd", "grad": "rank:grad", "random": "rank:random"}


def refs(job) -> tuple:
    """S, F and F again, on `check`. The second F read shows drift."""
    closed = ["closed-form"]
    s = job.bank(Cand("R1.S", ["reference:S"], closed, "reference:S", state=job.s, N=0))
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
    s_dev = job.base["dev"]["C"]
    out = {"n_layers": n, "S_dev": s_dev, "single": {}, "last_k": {}, "roots": {}}
    folder = job.out / "layer_map"
    for i in range(n):
        state = A.compose_layers(job.s, job.f, [i])
        _, tot = job.read(job.dev, state, f"single_{i}", folder, job.dev_scorer)
        out["single"][str(i)], out["roots"][f"single_{i}"] = tot["C"] - s_dev, M.state_root(state)
    for k in range(1, n + 1):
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
    M.load_state(o_model, o)
    done.write_text(json.dumps(out, indent=1))
    return out


def neuron_map(job) -> dict:
    """v2.5 item 12: the strongest contexts per sign of the top neurons on S and F, for the editor's data folder (§9.2)."""
    from infra.pg import bytegraft_neuronmap as NM
    out_dir = job.root / "neurons_topk"
    if (out_dir / "F.json").exists():
        return json.loads((out_dir / "summary.json").read_text())
    t0 = time.time()
    summary = NM.build(lib, Z, out_dir)
    summary["seconds"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def stage_a(job) -> None:
    a = job.a
    s, f, drift = refs(job)
    gap = f["G_check"]
    pair = Z.bootstrap_pair(job.rows_check["R1.F"], job.rows_check["R1.S"], R.BOOT_DRAWS, R.BOOT_SEED)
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
    slices = job.once("slice_keep", lambda: slice_keep(job, rank, read["S50"]))
    o_read = job.once("o_reads", lambda: o_reads(job))
    nmap = job.once("neuron_map", lambda: neuron_map(job))
    d = disagreement(job)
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
           "layer_map": layers, "slices": slices, "o_reads": o_read, "neuron_map": nmap,
           "stage_b_rungs": R.stage_b_rungs(read["S50"], job.ladder)}
    job.write_json("stage_a.json", out)
    (job.root / "swap_map.json").write_text(json.dumps({p: swap["rows"][f"single_{p}"]["G_dev"] for p in M.PARTS}, indent=1))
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
            begin = rank.keep("svd", rung)
            if begin is None:
                continue
            patch, record = A.reset_lowrank(begin, cfg)
        else:
            support = rank.support(selector, rung)
            if support is None:
                continue
            patch, record = A.reset_fit(support, cfg)
        out[selector] = job.bank(Cand(entry, [FIT_CHAIN[selector], "reset", "fit"], ["gradient"], f"gradient:{selector}", patch=patch, cap=rung, record=record))
    support = rank.support("gnorm", rung)
    if job.existing(f"R1.nodelta.{rung}"):
        out["gnorm"] = job.existing(f"R1.nodelta.{rung}")
    elif support is not None:
        patch, record = A.reset_fit(support, cfg)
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
    job.write_json("stage_b.json", {"rungs": rungs, "fits": {str(k): {s: r["G_check"] for s, r in v.items()} for k, v in fits.items()}, "gains": {k: v["G_check"] for k, v in gains.items()},
                                    "fprime": {str(k): v["G_check"] for k, v in donor.items()}, "fprime_half": donor["state"]["G_check"] >= half, "nodelta_wins": nodelta_wins, "nodelta_matches": nodelta_matches, "table": table, "rates": rates(job)})
    (job.out / "LESSONS.md").write_text(R.lessons_md("Round 1, stage B and pre-registration 2", [("S50", [{"id": froze["route"], "fired": True, "lesson": froze["read"]["lesson"], "next": froze["read"]["next"]}]), ("Outcomes", table)]))
    job.close(s50=froze["S50"], cap=froze["cap"], p0=froze["p0"], k=froze["k"], T=froze["T"], eta=froze["eta"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    J.add_args(ap)
    ap.add_argument("--stage", choices=("A", "B"), required=True)
    a = ap.parse_args()
    job = J.Job(a, f"round1_{a.stage}", ROUND)
    (stage_a if a.stage == "A" else stage_b)(job)
    print("BYTEGRAFT_ROUND1_OK", a.stage)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
