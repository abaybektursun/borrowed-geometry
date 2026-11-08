"""BYTEGRAFT reads between runs (SPEC.md §5.4, §5.5, §8 "Rounds 4 and 5", §6). All of them read `check` by `decode`, batch 1, outside any
run's 3 calls, and nothing item-level goes to an editor.

    --mode run --runs <json>     finished runs, editor or class N, go in the results table, read on this round's `check`
    --mode chain --runs <json>   §8: one run's last commit and its start patch on `check`, and which one the next run starts from
    --mode value --pairs <json>  §8: the chain's value, each chained run's gain over its start against a fresh P0 run's
    --mode rescore               §5.4: S, F, the best and the top 3 challengers on `check`, then η and promotion
    --mode closing --caps a,b    §5.5: the top 3 per class at each cap on the last `check`, then `shortlist.json`
    --mode references --top 5    §3.5: the top entries per family: shuffled patch, random-mask fit, dose line on `dev`
    --mode mount                 §9.2: the round's editor's data folder, searched for every drawn `check` word
    --mode deep --entry <id>     §6: `deep/<id>/`, next-byte distributions, hidden states, both parses
    --mode budget                §8: class N seconds, from the results table, with no model

A run file holds {"id", "dir" or "s3", "start", "entry_round", "block", "from_s"}. `dir` is a run's out folder, or a continuation's `run/`.

Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs.bytegraft_bank import Cand
from infra.pg import bytegraft_arms as A
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

CHALLENGERS = 3
PER_CLASS = 3
CLASSES = ("L", "N", "R")
DEEP_ITEMS = 8
DOSES = (0.25, 0.5, 0.75)   # §3.5, and α = 0 and 1 are S and the entry


def run_folder(job, r: dict) -> pathlib.Path:
    if "dir" in r:
        return pathlib.Path(r["dir"])
    folder = job.work / "runs" / r["id"]
    J.s3("sync", r["s3"].rstrip("/") + "/", str(folder), "--exclude", "turns/*", "--exclude", "check/*")
    return folder


def run_patch(job, folder: pathlib.Path, r: dict) -> tuple:
    """(patch, meter) of a run's last commit. A run with no commit stands at its start patch (§9.3)."""
    result = json.loads((folder / "result.json").read_text())
    if result["patch"] == "start":
        return job.patch_of(r["start"]), result["meter"]
    return M.Patch.read(folder / result["patch"]), result["meter"]


def base_read(job) -> dict:
    """S and F on this round's `check`, once. Every G on it is against this S."""
    closed = ["closed-form"]
    k = job.round
    s = job.bank(Cand(f"R{k}.S", ["reference:S"], closed, "reference:S", state=job.s, N=0))
    job.bank(Cand(f"R{k}.F", ["reference:F"], closed, "reference:F", state=job.f, N=A.all_entries(job.s)))
    return s


def add_run(job, r: dict) -> dict:
    """One finished run in the results table. Labels come from `patch_meta.json`, and an unlabelled op reads LLM-written."""
    folder = run_folder(job, r)
    patch, meter = run_patch(job, folder, r)
    tools = sorted({*patch.op_tools()})
    fields = {"round": r.get("entry_round", job.round), "kernel_s": meter["seconds"], "tokens": meter.get("turns", 0), "dollars": meter.get("dollars", 0.0),
              "block": r.get("block"), "from_s": r.get("from_s", False), "hinted": r.get("hinted", False), "side": r.get("side")}
    commits = [c for c in W.read_jsonl(folder / "manifest.jsonl") if c["kind"] == "commit"]
    last = commits[-1] if commits else {}          # the commit that stands: its tool use, the reasons of its neurons, the neurons with none
    fields.update(wall_s=meter.get("wall_s"), tool_use=last.get("tool_use"), reasons=last.get("reasons"), unexplained=last.get("unexplained"),
                  changed_outside_neurons=last.get("changed_outside_neurons"))
    script = folder / "run.json"
    if script.exists():         # a class N run: its recipe's hash decides its class
        meta = json.loads(script.read_text())
        fields.update(recipe_method=meta["method"], recipe_blob=meta["recipe_blob"])
        tools = [t for t in tools if t != M.UNLABELLED] or ["closed-form"]
    else:
        tools = sorted({*tools, M.UNLABELLED})
    return job.bank(Cand(r["id"], [r["id"]], tools, f"{'+'.join(tools)}:run", patch=patch, cap=max(patch.size(), r.get("cap", 0)), parents=[r["start"]], fields=fields), reread=True)


def state_of_entry(job, entry: str) -> dict:
    row = job.board_rows()[entry]
    if entry.endswith(".S"):
        return job.s
    if entry.endswith(".F"):
        return job.f
    return M.apply(job.s, job.patch_of(entry)) if not row["reference"] else None


def check_rows(job, entry: str) -> tuple:
    """`check` on one saved entry, kept under this round's reads, with no new results-table row."""
    folder = job.round_file("reads") / entry
    if not (folder / "items_check.parquet").exists():
        job.read(job.check, state_of_entry(job, entry), "check", folder)
    rows = J.load_rows(folder / "items_check.parquet")
    return rows, Z.totals(rows)


def mode_run(job, a) -> dict:
    base_read(job)
    runs = json.loads(pathlib.Path(a.runs).read_text())
    rows = [add_run(job, r) for r in runs]
    return {"runs": {r["id"]: r["G_check"] for r in rows}}


def mode_chain(job, a) -> dict:
    """§8: reads the last commit and the start. The next run starts from the last commit if it leads by η, else from the same start.
    This rule does not change the current best."""
    s = base_read(job)
    out = []
    eta = W.read_jsonl(job.root / "eta.jsonl")[-1]["eta"]
    for r in json.loads(pathlib.Path(a.runs).read_text()):
        row = add_run(job, r)
        _, start = check_rows(job, r["start"])
        lead = row["C_check"] - start["C"]
        out.append({"run": r["id"], "start": r["start"], "G_last": row["G_check"], "G_start": start["C"] - s["C_check"], "lead": lead, "eta": eta,
                    "next_start": r["id"] if lead >= eta else r["start"]})
    job.write_json("chain.json", out)
    return {"chain": out}


def mode_value(job, a) -> dict:
    """§8: each chained run's gain over its start, against a fresh P0 run's gain over P0, both on this `check`, matched on notes."""
    base_read(job)
    rows = []
    for p in json.loads(pathlib.Path(a.pairs).read_text()):
        c = {k: check_rows(job, p[k])[1]["C"] for k in ("chain_run", "chain_start", "fresh_run", "fresh_start")}
        rows.append({**p, "chain_gain": c["chain_run"] - c["chain_start"], "fresh_gain": c["fresh_run"] - c["fresh_start"]})
    value = float(np.mean([r["chain_gain"] - r["fresh_gain"] for r in rows]))
    job.write_json("chain_value.json", {"pairs": rows, "value": value})
    return {"chain_value": value}


def challengers(job, best: str) -> list:
    """The top 3 by the last `G_check`, not counting S, F, references or shuffled patches."""
    rows = [r for r in W.entries(job.root) if not r["reference"] and not r.get("twin") and r["id"] != best]
    return [r["id"] for r in sorted(rows, key=lambda r: (-r["G_check"], r["N"], r["id"]))[:CHALLENGERS]]


def mode_rescore(job, a) -> dict:
    """§5.4: a paired read of each challenger against the best, η from the top one's discordance, then the pooled rule."""
    s = base_read(job)
    best = json.loads((job.root / "best.json").read_text())["best"]
    k = json.loads((job.root / "freeze2.json").read_text())["k"]
    rows_best, totals_best = check_rows(job, best)
    reads = []
    for c in challengers(job, best):
        rows, totals = check_rows(job, c)
        d = R.discordance(rows, rows_best)
        reads.append({"round": job.round, "entry": c, "best": best, "n": len(rows), "discordant": d * len(rows), "diff": totals["C"] - totals_best["C"]})
        W.append_jsonl(job.root / "reads.jsonl", reads[-1])
    top = max(reads, key=lambda r: r["diff"])
    eta = J.eta_for(check_rows(job, top["entry"])[0], rows_best, k)
    W.append_jsonl(job.root / "eta.jsonl", {"round": job.round, "eta": eta})
    winner = W.promote(job.root, job.round)
    job.write_json("rescore.json", {"reads": reads, "eta": eta, "new_best": winner, "G_best": totals_best["C"] - s["C_check"]})
    return {"eta": eta, "new_best": winner}


def top_per_class(rows: list, cap: int) -> dict:
    out = {}
    for cls in CLASSES:
        legal = [r for r in rows if r["class"] == cls and r["N"] <= cap]
        out[cls] = [r["id"] for r in sorted(legal, key=lambda r: (-r["G_check"], r["N"], r["id"]))[:PER_CLASS]]
    return out


def mode_closing(job, a) -> dict:
    """§5.5: rescores the top 3 per class at each cap on the last `check`, and writes the shortlist the held-out job `seal` reads."""
    s = base_read(job)
    rows = [r for r in W.entries(job.root) if not r["reference"] and not r.get("twin") and r.get("round", 0) <= job.round]
    freeze = json.loads((job.root / "freeze2.json").read_text())
    caps = [int(x) for x in a.caps.split(",")] if a.caps else freeze["caps"]
    out = {"season": a.season, "check_round": job.round, "S": s["id"], "F": f"R{job.round}.F", "caps": {}, "read": 0}
    for cap in caps:
        tops = top_per_class(rows, cap)
        replays = [r["id"] for r in rows if r.get("recipe_method") == "default_replay" and r["N"] <= cap]
        picks: dict = {}
        for cls, ids in tops.items():
            scored = [(check_rows(job, i)[1]["C"] - s["C_check"], i) for i in ids]
            out["read"] += len(scored)
            picks[cls] = None if not scored else max(scored)[1]
            picks[f"{cls}_G"] = None if not scored else max(scored)[0]
        picks["default_replay"] = replays[-1] if replays else None
        out["caps"][str(cap)] = picks
    job.write_json("shortlist.json", out)
    (job.root / "shortlist.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    return {"shortlist": out["caps"]}


def top_per_family(rows: list, top: int) -> list:
    families: dict = {}
    for r in rows:
        families.setdefault(r["family"], []).append(r)
    return [r for group in families.values() for r in sorted(group, key=lambda r: (-r["G_check"], r["N"], r["id"]))[:top]]


def mode_references(job, a) -> dict:
    """§3.5 on the top entries of each family: the shuffled patch and a random-mask fit on `check`, and the dose line on `dev`. Reads
    land in `references.json`, with no new results-table row. A `lowrank` patch has no mask to redraw, so its random-mask read is empty."""
    s = base_read(job)
    rows = [r for r in W.entries(job.root) if not r["reference"] and not r.get("twin") and r["N"] > 0]
    out = {}
    for r in top_per_family(rows, a.top):
        patch = job.patch_of(r["id"])
        state = M.apply(job.s, patch)
        folder = job.round_file("references") / r["id"]
        _, twin = job.read(job.check, M.twin(job.s, state, a.seed, patch), "check", folder / "twin")
        read = {"G": r["G_check"], "family": r["family"], "twin_G": twin["C"] - s["C_check"], "random_fit_G": None, "dose": {}}
        support = A.support_of(A.shuffled_start(patch, job.s, a.seed))
        if support:
            fitted, _ = A.reset_fit(support, job.fit_cfg())
            _, random_fit = job.read(job.check, M.apply(job.s, fitted), "check", folder / "random_fit")
            read["random_fit_G"] = random_fit["C"] - s["C_check"]
        for alpha in DOSES:
            read["dose"][alpha] = job.dev_score(M.dose(job.s, state, alpha))
        out[r["id"]] = read
        job.write_json("references.json", out)
    return {"references": len(out)}


def mode_mount(job, a) -> dict:
    """§9.2: builds `mount/R<k>` from the listed artifacts, and a hit on any drawn `check` word raises. Every round's file is read, so
    a word of a later round cannot reach an editor. The words stay in this process."""
    words: set = set()
    for k in range(1, I.ROUNDS + 1):
        path = job.bank_dir / "scorer" / f"check_r{k}.jsonl"
        if a.bank_s3 and not path.exists():
            J.s3("cp", f"{a.bank_s3.rstrip('/')}/scorer/check_r{k}.jsonl", str(path))
        words |= {x["word_or_sentence"] for x in I.load_set(path)}
    mount = W.build_mount(job.root, job.round, sorted(words))
    if a.board_s3:
        J.s3("sync", str(mount), f"{a.board_s3.rstrip('/')}/mount/R{job.round}/")
    return {"mount": str(mount)}


def mode_deep(job, a) -> dict:
    """§6, on demand: next-byte distributions on `dev`, hidden states on 8 `probe` items at all layers, both parses on `probe`."""
    entry = a.entry
    state = state_of_entry(job, entry)
    folder = job.root / "deep" / entry
    folder.mkdir(parents=True, exist_ok=True)
    model = lib._use(state)
    dist = {}
    for x in job.dev:
        ctx = Z.prompt_ids(job.tok, x["context"])
        ids = torch.tensor([ctx + [b + Z.OFFSET for b in x["gold"].encode("utf-8")]], device=model.device)
        with torch.no_grad():
            logits = model(ids, use_cache=False).logits[0, len(ctx) - 1:-1]
        dist[x["id"]] = Z.fold_probs(logits).float().cpu().numpy()
    np.savez_compressed(folder / "next_byte.npz", **dist)
    items = lib.probe_items()
    layers = lib._layers()
    hidden = lib.capture(items[:DEEP_ITEMS], layers, state)
    np.savez_compressed(folder / "hidden.npz", **{f"{x}::{i}": v.numpy() for x, rows in hidden.items() for i, v in enumerate(rows)})
    parses = {}
    with torch.no_grad():
        for x in items:
            ids = torch.tensor([Z.prompt_ids(job.tok, x["context"]) + [Z.NEWLINE_ID]], device=model.device)
            z = Z.predictor_mask(model, ids)
            head = model(ids, boundary_mask=z, use_cache=False).logits[0].argmax(-1) >= Z.BOUNDARY
            parses[x["id"]] = {"predictor": z[0].nonzero().squeeze(1).tolist(), "head": head.nonzero().squeeze(1).tolist()}
    (folder / "parses.json").write_text(json.dumps(parses))
    return {"deep": entry}


MODES = {"run": mode_run, "chain": mode_chain, "value": mode_value, "rescore": mode_rescore, "closing": mode_closing, "references": mode_references,
         "mount": mode_mount, "deep": mode_deep}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    J.add_args(ap)
    ap.add_argument("--mode", choices=(*MODES, "budget"), required=True)
    ap.add_argument("--round", type=int, required=True, help="whose `check` this read uses")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--caps", default=None)
    ap.add_argument("--entry", default=None)
    ap.add_argument("--top", type=int, default=5, help="entries per family for --mode references")
    a = ap.parse_args()
    if a.mode == "budget":
        print(json.dumps(W.n_seconds(a.board), indent=1))
        return
    job = J.Job(a, f"reads_{a.mode}", a.round)
    out = MODES[a.mode](job, a)
    job.close(**out)
    print("BYTEGRAFT_READS_OK", a.mode)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
