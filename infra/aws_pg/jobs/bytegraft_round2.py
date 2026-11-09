"""BYTEGRAFT round 2: coherence head-to-head on a fixed mask (SPEC.md §8; RESEARCH_methods.md round 2, "Default coherence step"). No LLM.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_round2 --type g6e.2xlarge --budget-min 600 \
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer \
        --s3-prefix results/bytegraft/R2/1 --json --detach \
        --args " --out /work/out --season 1 --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
                 --board-s3 s3://pg-lineage-769063704696/results/bytegraft/board/"

At each fixed cap, from that cap's P0: the LR grid on the default step, then every arm of `--arms` at the best LR by `dev`, and the
shuffled-support copy of every arm of `--twins` at that LR. Each fit goes through `fit` under one accounting step, with the same 5M-token budget.
An arm with no legal form on this P0 is skipped and reported. A gain arm adds stored numbers, so its N can pass the cap: it prints `over_cap` and
it cannot be that cap's P0. Reads S and F first, since `check` is fresh this round.

The defaults are the kept set of the cut of 2026-11-09 (JOURNAL.md): 22 entries and 14 fits over two caps, about 12.9 GPU-h, in place of
46 and 32. `--arms all --twins all` runs every arm and every shuffled-support copy.

Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import json

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs.bytegraft_bank import Cand
from infra.pg import bytegraft_arms as A
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

ROUND = 2
DEFAULT_ARM = "masked_kl_anchor"
# The cut of 2026-11-09 (JOURNAL.md): gain_fit, neighbour_gains, noise and every shuffled-support copy but the default step's are dropped.
KEPT_ARMS = ("none", "gain_repair", "masked_ce", "masked_kl", "masked_kl_anchor", "closed_form", "lowrank_fit")
KEPT_TWINS = (DEFAULT_ARM,)
NEEDED_ARMS = {"none", "masked_ce", "masked_kl", DEFAULT_ARM}   # `reads` pairs these at every cap


def arm_list(text: str, needed: set) -> tuple:
    """A comma list of arms, or `all`, in A.ARMS order. An unknown arm, or a list without the arms `reads` needs, raises."""
    names = set(A.ARMS) if text == "all" else set(text.split(","))
    if not names <= set(A.ARMS) or not needed <= names:
        raise ValueError(f"{text!r}: arms come from {A.ARMS} and must hold {sorted(needed)}")
    return tuple(a for a in A.ARMS if a in names)


def cand(p0_id: str, cap: int, name: str, patch: M.Patch, record: dict, twin: bool, config: dict) -> Cand:
    tools = sorted({*patch.op_tools()})
    chain = ["P0", name] + (["shuffled_support"] if twin else [])
    over = patch.size() > cap
    return Cand(f"R2.{cap}.{name}{'.twin' if twin else ''}", chain, tools, f"{'+'.join(tools)}:{name}", patch=patch, cap=max(cap, patch.size()), parents=[p0_id], record=record, config=config,
                fields={"over_cap": over, "twin": twin, "arm": name, "cap": cap}, pick=not twin)


def arm_rows(job, p0_id: str, p0: M.Patch, cap: int, begin: M.Patch, cfg: dict, twin: bool, names: tuple) -> tuple:
    """Every arm of `names` from `begin`. The default step at the best LR is read already on the real side, so only the shuffled-support copy fits it."""
    rows, skipped = {}, []
    for name in names:
        if name == DEFAULT_ARM and not twin:
            continue
        done = job.existing(f"R2.{cap}.{name}{'.twin' if twin else ''}")
        if done:
            rows[name] = done
            continue
        out = A.run_arm(name, begin, job.s, job.shapes, cfg, job.a.device)
        if out is None:
            skipped.append(name)
            continue
        patch, record = out
        rows[name] = job.bank(cand(p0_id, cap, name, patch, record, twin, {"lr": cfg["lr"]}), reread=True)
    return rows, skipped


GRADIENT_REACH = ("SPEC C63: gradient descent on the answer-byte loss cannot change the boundary predictor (its output is a hard boundary "
                  "decision), so the gradient arms are compared on the tensors a gradient can reach; each fit's record lists its "
                  "no_gradient_tensors. A written patch can change any tensor.")


def pair(job, a: str, b: str) -> dict:
    return Z.bootstrap_pair(job.rows_check[a], job.rows_check[b], R.BOOT_DRAWS, R.BOOT_SEED)


def one_cap(job, cap: int, p0_id: str, kl_line: float, arms: tuple, twins: tuple) -> dict:
    p0 = job.patch_of(p0_id)
    cfg = job.fit_cfg(kl_line=kl_line)
    grid = {}
    for lr in B.LR_GRID:
        entry = f"R2.{cap}.{DEFAULT_ARM}.lr{lr:g}"
        grid[lr] = job.existing(entry)
        if grid[lr]:
            continue
        patch, record = A.arm_fit(p0, {**cfg, "lr": lr})
        tools = sorted({*patch.op_tools()})
        grid[lr] = job.bank(Cand(entry, ["P0", DEFAULT_ARM, f"lr:{lr:g}"], tools, f"{'+'.join(tools)}:{DEFAULT_ARM}", patch=patch, cap=max(cap, patch.size()),
                                 parents=[p0_id], record=record, config={"lr": lr}, fields={"arm": DEFAULT_ARM, "cap": cap, "twin": False, "over_cap": False}), reread=True)
    best_lr = R.best_lr({lr: g["G_dev"] for lr, g in grid.items()})
    cfg = {**cfg, "lr": best_lr}
    rows, skipped = arm_rows(job, p0_id, p0, cap, p0, cfg, False, arms)
    rows[DEFAULT_ARM] = grid[best_lr]
    twin_rows, twin_skipped = arm_rows(job, p0_id, p0, cap, A.shuffled_start(p0, job.s, job.a.seed), cfg, True, twins)
    return reads(job, cap, rows, twin_rows, skipped, twin_skipped, best_lr, grid)


def reads(job, cap: int, rows: dict, twins: dict, skipped: list, twin_skipped: list, best_lr: float, grid: dict) -> dict:
    none = rows["none"]
    vs_none = {a: pair(job, r["id"], none["id"]) for a, r in rows.items()}
    r = {"arms": vs_none, "dev_gain": {a: rows[a]["G_dev"] - none["G_dev"] for a in rows}, "kl_vs_ce": pair(job, rows["masked_kl"]["id"], rows["masked_ce"]["id"]),
         "default_vs_twin": pair(job, rows[DEFAULT_ARM]["id"], twins[DEFAULT_ARM]["id"]), "closed_vs_default": None, "retained_drop": retained_drop(job, rows)}
    if "closed_form" in rows:
        r["closed_vs_default"] = pair(job, rows["closed_form"]["id"], rows[DEFAULT_ARM]["id"])
    table = R.round2_table(r)
    legal = [x for x in rows.values() if x["N"] <= cap]
    winner = R.p0_at(legal, cap)
    return {"cap": cap, "best_lr": best_lr, "grid": {str(lr): g["G_dev"] for lr, g in grid.items()}, "skipped": skipped, "twin_skipped": twin_skipped,
            "arms": {a: {k: rows[a][k] for k in ("id", "N", "G_dev", "G_check", "over_cap", "meters", "retained")} for a in rows},
            "twins": {a: {k: twins[a][k] for k in ("id", "N", "G_dev", "G_check")} for a in twins}, "reads": r, "table": table, "winner": winner["id"]}


def retained_drop(job, rows: dict):
    """Largest fall of any retained task below S among the arms, in points. None when the guards did not read."""
    base = job.board_rows()["R2.S"]["retained"]
    if not base:
        return None
    falls = [base[t] - r["retained"][t] for r in rows.values() if r.get("retained") for t in base]
    return max(falls) if falls else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    J.add_args(ap)
    ap.add_argument("--arms", default=",".join(KEPT_ARMS), help="comma list of arms, or all; the default is the kept set of 2026-11-09")
    ap.add_argument("--twins", default=",".join(KEPT_TWINS), help="arms whose shuffled-support copy runs, comma list or all")
    a = ap.parse_args()
    arms, twins = arm_list(a.arms, NEEDED_ARMS), arm_list(a.twins, {DEFAULT_ARM})
    job = J.Job(a, "round2", ROUND)
    freeze = json.loads((job.root / "freeze2.json").read_text())
    closed = ["closed-form"]
    job.bank(Cand("R2.S", ["reference:S"], closed, "reference:S", state=job.s, N=0))
    f = job.bank(Cand("R2.F", ["reference:F"], closed, "reference:F", state=job.f, N=A.all_entries(job.s)))
    caps = [one_cap(job, cap, freeze["p0"][str(cap)], freeze["kl_line"], arms, twins) for cap in freeze["caps"] if freeze["p0"][str(cap)]]
    job.write_json("round2.json", {"caps": caps, "gap": f["G_check"], "gradient_reach": GRADIENT_REACH, "arms_run": arms, "twins_run": twins})
    job.write_json("p0.json", {str(c["cap"]): c["winner"] for c in caps})
    top = caps[0]
    rival = max((x for x in top["arms"].values() if x["id"] != top["winner"]), key=lambda x: (x["G_check"], x["id"]))["id"]
    W.append_jsonl(job.root / "eta.jsonl", {"round": ROUND, "eta": J.eta_for(job.rows_check[top["winner"]], job.rows_check[rival], freeze["k"])})
    (job.out / "LESSONS.md").write_text(R.lessons_md("Round 2", [(f"Cap {c['cap']}", c["table"]) for c in caps]))
    job.close(caps={str(c["cap"]): {"winner": c["winner"], "best_lr": c["best_lr"], "skipped": c["skipped"]} for c in caps})
    print("BYTEGRAFT_ROUND2_OK")


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
