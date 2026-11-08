"""BYTEGRAFT held-out read (SPEC.md §10, §5.5). Runs once per set of rounds on an instance with profile `pg-bytegraft-seal-profile`.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_seal --type g6e.2xlarge --budget-min 420 --profile pg-bytegraft-seal-profile \
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer \
        --s3-prefix results/bytegraft/seal/1/1 --json --detach \
        --args " --out /work/out --season 1 --round 5 --bank-s3 s3://.../bank/season_1/ --board-s3 s3://.../board/ \
                 --sealed-s3 s3://pg-bytegraft-sealed-769063704696/season_1/"

Reads `shortlist.json` from the results table, scores each pick, S, F and each pick's shuffled patch on `sealed`, reads the held-out guards, and
computes D, Holm at one-sided level 0.025/2^k, every W1 row and every stamp. Writes `GRID.md`, `SEASON_<k>.md` and `seal.json` to the
round folder of the results table. The held-out read is claimed by shortlist hash, so a relaunch of one read goes on, and a different shortlist is refused.

W1's confirmatory test is `beats search` alone. Everything else here is reported beside it, and every row states what it taught.
Fail loud: no try/except that hides an error, no fallback. `size_row` catches only the refusal it exists to read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs.bytegraft_editor import REPO
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_fold as O
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

BASE_LEVEL = 0.025
SEED = 20261105
RETAINED_LINE, GENERATION_LINE, PARSE_LINE = 3.0, 3.0, 3.0
DRIFT_FLOOR = 0.999
GUARD_FOR = ("S", "F", "L")     # §10's rows read the L pick against S and F; the budget has no room for the other picks
BOOT = 2000
NEXT = {"beats_search": "read which family the N pick came from, and aim next round's editors at what it missed",
        "broad": "read per-task gains, and give the next round's editors the tasks that stayed flat",
        "specific": "the mask adds nothing at this size: move budget to selection, or to a smaller size until the shuffled patch and the real one part",
        "retained": "raise the anchor, or move the support off the entries the retained tasks lean on",
        "generation": "read Lambada by `decode` and the parse, and keep head boundary classes out of the support",
        "llm_adds": "read what the editor did that the fixed chain did not, and test it as a recipe",
        "replays": "read the record of the failing commit before anything else",
        "size": "prune to the cap with `reduce`"}


def season_level(season: int) -> float:
    return BASE_LEVEL / 2 ** season


def draws_for(level: float) -> int:
    return max(10_000, math.ceil(100 / level))


def holm(ps: dict, level: float) -> dict:
    """Holm across the caps: the smallest p against level/m, then level/(m − 1), and the first miss stops the rest."""
    order = sorted(ps, key=lambda c: (ps[c], c))
    out, alive = {}, True
    for i, cap in enumerate(order):
        step = level / (len(order) - i)
        alive = alive and ps[cap] <= step
        out[cap] = {"p": ps[cap], "step_level": step, "holds": alive}
    return out


def row(holds, lesson: str, **detail) -> dict:
    """One W1 row: holds is True, False, or None for n/a."""
    return {"holds": holds, "lesson": lesson, **detail}


def beats(pair: dict) -> bool:
    """Above by 2 paired SE. Identical reads have D = 0 and SE = 0, and do not pass."""
    return pair["d"] > 2 * pair["se"]


def overall_bound(rows_a: list, rows_b: list, draws: int = BOOT, seed: int = SEED) -> dict:
    """Paired gain with its 2.5% bound, resampling items. These sets repeat a unit across tasks, so no clustering is claimed."""
    a, b = {r["id"]: bool(r["correct"]) for r in rows_a}, {r["id"]: bool(r["correct"]) for r in rows_b}
    assert set(a) == set(b), "pairs need the same items"
    d = np.array([float(a[i]) - float(b[i]) for i in sorted(a)])
    picks = np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))
    means = 100.0 * d[picks].mean(1)
    return {"d": 100.0 * float(d.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5))}


def broad_row(rows: dict, tasks: list) -> dict:
    """§10: lower bound of gain over S above 0 on at least 80% of T. F must pass and S must fail, on the held-out set."""
    need = R.broad_need(len(tasks))

    def passes(side: str) -> tuple:
        bounds = {t: R.task_bound(rows[side], rows["S"], t) for t in tasks}
        return sum(b["lo"] > 0 for b in bounds.values()) >= need, bounds

    pick, bounds = passes("pick")
    f_ok, _ = passes("F")
    s_ok, _ = passes("S")
    return row(bool(pick and f_ok and not s_ok), "the gain spreads over the tasks F gained" if pick else "the gain sits on few tasks",
               bounds=bounds, need=need, tasks=len(tasks), F_passes=f_ok, S_passes=s_ok, short=len(tasks) < R.T_SHORT)


def specific_row(pick: list, twin: list, same_state: bool) -> dict:
    """§10, and NOTES_core P4: a patch whose shuffled patch equals it, one changed entry per tensor, reads n/a."""
    if same_state:
        return row(None, "a shuffle cannot move this patch, so the shuffled patch has nothing to say")
    p = Z.bootstrap_pair(pick, twin, BOOT, SEED)
    holds = beats(p)
    return row(holds, "the values matter on this support" if holds else "capacity at this size explains the gain", d=p["d"], se=p["se"])


def retained_row(pick: list, f: list, s: list) -> dict:
    """No retained task below S by more than 3 points, lower bound. F must pass. A zero head fails it."""
    tasks = sorted({r["task"] for r in s})
    bounds = {t: R.task_bound(pick, s, t) for t in tasks}
    f_bounds = {t: R.task_bound(f, s, t) for t in tasks}
    ok = all(b["lo"] >= -RETAINED_LINE for b in bounds.values())
    f_ok = all(b["lo"] >= -RETAINED_LINE for b in f_bounds.values())
    lesson = "the patch cost another skill" if not ok else "other skills held" if f_ok else "F fails this read too, so it cannot decide here"
    return row(ok and f_ok, lesson, bounds=bounds, F_passes=f_ok)


def generation_row(pick: list, f: list, s: list, parse: dict) -> dict:
    """Lambada by `decode` no lower than S by more than 3 points, lower bound. Parse at most 3 points above S's. F must pass."""
    lam = overall_bound(pick, s)
    lam_f = overall_bound(f, s)
    parse_ok = parse["pick"] <= parse["S"] + PARSE_LINE
    parse_f = parse["F"] <= parse["S"] + PARSE_LINE
    ok = lam["lo"] >= -GENERATION_LINE and parse_ok
    f_ok = lam_f["lo"] >= -GENERATION_LINE and parse_f
    lesson = "free generation or the parse moved" if not ok else "free generation held and the parse stayed" if f_ok else "F fails this read too, so it cannot decide here"
    return row(ok and f_ok, lesson, lambada=lam, parse=parse, F_passes=f_ok)


def adds_row(pick: list, replay: list) -> dict:
    """The pick beats `default_replay` at its cap by 2 paired SE, both on the held-out set. Identical patches fail it, and a row with no
    replay to read has not held."""
    if replay is None:
        return row(False, "no default_replay at this cap, so this row has no read")
    p = Z.bootstrap_pair(pick, replay, BOOT, SEED)
    holds = beats(p)
    return row(holds, "the LLM added to the fixed chain" if holds else "the fixed chain reaches the same place", d=p["d"], se=p["se"])


def replays_row(hash_equal: bool, same_share: float, float_drift: bool) -> dict:
    need = DRIFT_FLOOR if float_drift else 1.0
    holds = hash_equal and same_share >= need
    return row(holds, "it replays from a fresh process" if holds else "it does not replay: read the record before anything else", hash_equal=hash_equal, same_share=same_share, need=need)


def size_row(patch: M.Patch, shapes: dict, cap: int) -> dict:
    try:
        n = M.validate(patch, shapes, cap)
    except M.PatchError as e:
        return row(False, "the patch is over its cap or malformed", code=e.code)
    return row(True, "the validator took it at the cap", N=n)


def skill_stamp(execute: tuple, rand: tuple) -> dict:
    """§10 `SKILL`: lower bound above 0 on EXECUTE and on `_rand`, 500 fresh items each by `decode`."""
    e, r = overall_bound(*execute), overall_bound(*rand)
    return {"holds": e["lo"] > 0 and r["lo"] > 0, "execute": e, "rand": r}


def method_stamp(rows: list) -> dict:
    """§10 `METHOD`: round 3's block, 4 L against 4 N on the next fresh `check`."""
    block = [r for r in rows if r.get("block") == "METHOD"]
    left, right = [r["G_check"] for r in block if r["side"] == "L"], [r["G_check"] for r in block if r["side"] == "N"]
    if not left or not right:
        return {"read": False}
    return {"read": True, "L": left, "N": right, "p": W.rank_test(left, right), "holds": W.rank_test(left, right) <= 0.029 + 1e-9}


def lineage(entry: str, by_id: dict) -> list:
    out, stack = [], [entry]
    while stack:
        e = stack.pop()
        out.append(e)
        stack += by_id[e]["parents"]
    return out


class Seal:
    def __init__(self, a, job):
        self.a, self.job = a, job
        self.sets = {}
        self.folder = job.round_file("sealed")
        self.states: dict = {}
        self.rows: dict = {}
        self.guard_reads: dict = {}
        self.shortlist = json.loads((job.root / "shortlist.json").read_text())
        self.sealed_dir = pathlib.Path(a.sealed) if a.sealed else job.work / "sealed"

    def claim(self) -> str:
        """The held-out set is read once. A relaunch of the same shortlist goes on, and any other shortlist is refused."""
        a = self.a
        sha = hashlib.sha256(json.dumps(self.shortlist, sort_keys=True).encode()).hexdigest()
        marker = self.job.work / "claim.json"
        if a.sealed_s3:
            target = f"{a.sealed_s3.rstrip('/')}/read_claim.json"
            found = subprocess.run(["aws", "s3", "cp", target, str(marker), "--only-show-errors", "--region", J.REGION], capture_output=True).returncode == 0
            if found:
                assert json.loads(marker.read_text())["shortlist"] == sha, "the held-out set was read for a different shortlist"
            else:
                marker.write_text(json.dumps({"shortlist": sha}))
                J.s3("cp", str(marker), target)
            J.s3("sync", a.sealed_s3.rstrip("/") + "/", str(self.sealed_dir), "--exclude", "spent.json", "--exclude", "probe_spent.json")
        else:
            claim = self.sealed_dir / "read_claim.json"
            assert not claim.exists() or json.loads(claim.read_text())["shortlist"] == sha, "the held-out set was read for a different shortlist"
            claim.write_text(json.dumps({"shortlist": sha}))
        self.sets = {name: I.load_set(self.sealed_dir / f"{f}.jsonl") for name, f in (("sealed", "sealed"), ("rand", "rand_sealed"), ("execute", "execute_sealed"), ("lambada", "lambada_sealed"))}
        return sha

    def state(self, entry: str) -> dict:
        if entry not in self.states:
            row = self.job.board_rows()[entry]
            self.states[entry] = M.apply(self.job.s, self.job.patch_of(entry)) if not row["reference"] else {"S": self.job.s, "F": self.job.f}[entry.rsplit(".", 1)[1]]
        return self.states[entry]

    def read(self, name: str, state: dict) -> list:
        """`sealed` by `decode`, once per state."""
        if name not in self.rows:
            self.rows[name], _ = self.job.read(self.sets["sealed"], state, "sealed", self.folder / name)
        return self.rows[name]

    def guards(self, name: str, state: dict) -> dict:
        """The held-out guards: 2,000 retained documents per task, Lambada by `decode`, parse, EXECUTE and `_rand`. Once per state."""
        if name in self.guard_reads:
            return self.guard_reads[name]
        job = self.job
        folder = self.folder / name
        lib._use(state)
        reader = job.reader()
        fold = [r for t in O.RETAINED for r in reader.read(t, job.guard_ids[t]["sealed"])]
        J.write_rows(fold, folder / "items_fold.parquet")
        out = {"fold": fold, "parse": J.parse_read(lib._use(state), job.tok, lib._ordinary())}
        for key in ("lambada", "execute", "rand"):
            out[key], _ = job.read(self.sets[key], state, key, folder, Z.decode)
        self.guard_reads[name] = out
        return out


def replay_read(seal: Seal, entry: str) -> dict:
    """§10 `replays`: hash and `dev` from a fresh process, against what the results table saved."""
    job = seal.job
    folder = job.root / "archive" / entry
    config = job.work / "replay.json"
    config.write_text(json.dumps({"core": job.a.core, "s_key": "stage1_1b", "device": job.a.device, "threads": 2, "dev": str(job.bank_dir / "dev.jsonl")}))
    result = job.work / f"replay_{entry}.json"
    subprocess.run([sys.executable, "-m", "infra.pg.bytegraft_scorer", "--replay", "--config", str(config), "--patch", str(folder), "--result", str(result), "--score"], check=True, cwd=REPO)
    res = json.loads(result.read_text())
    want = pd.read_parquet(folder / "items_dev.parquet").set_index("id")
    got = pd.read_parquet(result.with_suffix(".parquet")).set_index("id").reindex(want.index)
    same = float(((want["generated"] == got["generated"]) & (want["correct"] == got["correct"])).mean())
    return {"hash_equal": res["state_root"] == job.board_rows()[entry]["state_root"], "same_share": same}


def tools_stamp(seal: Seal, entry: str, s_c: float) -> dict:
    """§10 `TOOLS`: 2^c subsets of tool classes on the pick's ops, read on `check`, top picks only."""
    job = seal.job
    patch = job.patch_of(entry)
    rows = []
    for sub in W.rollback_subsets(patch.op_tools()):
        name = "drop_" + ("+".join(sub["dropped"]) or "none")
        kept = patch.select(sub["keep"])
        _, totals = job.read(job.check, M.apply(job.s, kept), "check", seal.folder / "tools" / entry / name)
        rows.append({**sub, "G_check": totals["C"] - s_c, "kept_ops": len(sub["keep"])})
    return {"entry": entry, "rows": rows}


def one_cap(seal: Seal, cap: int, picks: dict, freeze: dict, a) -> dict:
    job = seal.job
    by_id = job.board_rows()
    L, N = picks.get("L"), picks.get("N")
    rows = {k: seal.read(picks[k], seal.state(picks[k])) for k in ("L", "N", "R", "default_replay") if picks.get(k)}
    out: dict = {"cap": cap, "picks": {k: picks.get(k) for k in ("L", "N", "R", "default_replay")}, "rows": {}, "reads": {}}
    if not L or not N:
        out["pair"] = None
        return out
    level = season_level(a.season)
    out["pair"] = Z.bootstrap_pair(rows["L"], rows["N"], draws_for(level), SEED)
    twin_state = M.twin(job.s, seal.state(L), a.seed, job.patch_of(L))
    same = M.state_root(twin_state) == M.state_root(seal.state(L))
    twin = None if same else seal.read(f"twin_{L}", twin_state)
    s, f = seal.read("S", seal.state(seal.shortlist["S"])), seal.read("F", seal.state(seal.shortlist["F"]))
    guards = {k: seal.guards({"L": L}.get(k, k), {"S": seal.state(seal.shortlist["S"]), "F": seal.state(seal.shortlist["F"]), "L": seal.state(L)}[k]) for k in GUARD_FOR}
    out["rows"] = {
        "broad": broad_row({"pick": rows["L"], "F": f, "S": s}, freeze["T"]),
        "specific": specific_row(rows["L"], twin, same),
        "retained": retained_row(guards["L"]["fold"], guards["F"]["fold"], guards["S"]["fold"]),
        "generation": generation_row(guards["L"]["lambada"], guards["F"]["lambada"], guards["S"]["lambada"], {k: guards[{"pick": "L"}.get(k, k)]["parse"] for k in ("pick", "F", "S")}),
        "llm_adds": adds_row(rows["L"], rows.get("default_replay")),
        "replays": replays_row(**replay_read(seal, L), float_drift=a.float_drift),
        "size": size_row(job.patch_of(L), job.shapes, cap),
    }
    s_c = Z.totals(s)["C"]
    out["G_sealed"] = {k: Z.totals(v)["C"] - s_c for k, v in rows.items()}
    closing = picks.get("L_G")
    out["selection_noise"] = None if closing is None else abs(out["G_sealed"]["L"] - closing) > 2 * out["pair"]["se"]
    out["stamps"] = {"SKILL": skill_stamp((guards["L"]["execute"], guards["S"]["execute"]), (guards["L"]["rand"], guards["S"]["rand"])),
                     "HINTED": any(by_id[e].get("hinted") for e in lineage(L, by_id))}
    out["stamps"]["TOOLS"] = tools_stamp(seal, L, by_id[seal.shortlist["S"]]["C_check"])
    if rows.get("R") is not None:
        r = Z.bootstrap_pair(rows["L"], rows["R"], draws_for(level), SEED)
        out["stamps"]["R-BAR"] = {"d": r["d"], "p": r["p"], "lo": r["lo"], "hi": r["hi"]}
    return out


def settle(caps: list, a) -> dict:
    """Holm over the caps with a contrast, then W1 per cap: `beats search` and every other row. A row at n/a does not fail W1."""
    level = season_level(a.season)
    ps = {c["cap"]: c["pair"]["p"] for c in caps if c.get("pair")}
    steps = holm(ps, level)
    for c in caps:
        if c["cap"] not in steps:
            c["W1"] = False
            continue
        step = steps[c["cap"]]
        c["rows"] = {"beats_search": row(step["holds"], "LLM above search at this size" if step["holds"] else "not yet above search at this size and budget",
                                         p=step["p"], step_level=step["step_level"], d=c["pair"]["d"], lo=c["pair"]["lo"], hi=c["pair"]["hi"]), **c["rows"]}
        c["W1"] = all(r["holds"] is not False for r in c["rows"].values())
        rbar = c["stamps"].get("R-BAR")
        if rbar:
            rbar["holds"] = rbar["p"] <= steps[c["cap"]]["step_level"]
    return {"level": level, "draws": draws_for(level), "holm": steps, "W1": any(c["W1"] for c in caps)}


def read_file(root: pathlib.Path, *parts):
    path = root.joinpath("rounds", *parts)
    return json.loads(path.read_text()) if path.exists() else None


def grid_rows(root: pathlib.Path, verdict: dict, caps: list, method: dict, season: int) -> list:
    """§15, one row per prediction. A read not taken reads `not read`."""
    a, b, two, room, value = read_file(root, "R1", "stage_a.json"), read_file(root, "R1", "stage_b.json"), read_file(root, "R2", "round2.json"), read_file(root, "R1", "hnetroom.json"), read_file(root, "R5", "chain_value.json")
    freeze = json.loads((root / "freeze2.json").read_text())
    gap = a["gap"]["gap_f"] if a else None
    first = two["caps"][0] if two else None
    picks = [c for c in caps if c.get("stamps")]
    rows = [("Y1", "gap_f at least 15 points", None if a is None else gap >= R.GAP_LINE),
            ("Y2", "one of the 5 parts gives at least half the gap", None if a is None else max(a["parts"].values()) >= R.HALF * gap),
            ("Y3", "S50 at or under 10⁷ stored numbers", freeze["S50"] is not None and freeze["S50"] <= 10 ** 7),
            ("Y4", "masked fit with no Δ matches Δ-based selection", None if b is None else b["nodelta_matches"]),
            ("Y5", "default coherence step beats none by 5 points at S50", None if first is None else first["reads"]["arms"]["masked_kl_anchor"]["d"] >= R.DEFAULT_LINE),
            ("Y6", "KL beats CE by 2 paired SE", None if first is None else beats(first["reads"]["kl_vs_ce"])),
            ("Y7", "gains-only reaches 5 points", None if a is None else a["gains"] >= 5.0),
            ("Y8", "`scalar` reaches 3 points", None if a is None else a["scalar"] >= 3.0),
            ("Y9", "forced per-byte parse lifts S by 2 paired SE", None if a is None else a["forced"]["route"]["route"] == "rises"),
            ("Y10", "F′ reaches half the gap", None if b is None else b["fprime_half"]),
            ("Y11", "an editor beats scripted continuation in round 3", None if not method["read"] else max(method["L"]) > max(method["N"])),
            ("Y12", "chained runs beat fresh P0 runs", None if value is None else value["value"] > 0),
            ("Y13", "W1 in the first set of rounds", verdict["W1"] if season == 1 else None),
            ("Y14", "W1 within three sets of rounds", True if verdict["W1"] else (False if season >= 3 else None)),
            ("Y15", "`SKILL` stamp on the best patch", any(c["stamps"]["SKILL"]["holds"] for c in picks) if picks else None),
            ("Y16", "H-Net adds on Chinese", None if room is None else room["S"]["chinese"]["adds"])]
    return [{"id": i, "read": text, "result": "not read" if v is None else ("yes" if v else "no")} for i, text, v in rows]


def season_md(a, verdict: dict, caps: list, stamps: dict, grid: list) -> str:
    lines = [f"# Set of rounds {a.season}\n", f"Level {verdict['level']:g}, {verdict['draws']:,} draws. W1 {'holds' if verdict['W1'] else 'has not held yet, at these caps and this budget'}.\n"]
    for c in caps:
        lines.append(f"\n## Cap {c['cap']:,}\n")
        lines.append(f"Picks: {c['picks']}\n")
        if not c.get("pair"):
            lines.append("No contrast at this cap: a side has no pick.\n")
            continue
        lines.append(f"D = {c['pair']['d']:.2f} [{c['pair']['lo']:.2f}, {c['pair']['hi']:.2f}], p = {c['pair']['p']:.4f}. W1 {'holds' if c['W1'] else 'does not hold'}.\n")
        lines += ["| row | holds | what it taught | next, if it has not held |", "|---|---|---|---|"]
        lines += [f"| {k} | {'n/a' if r['holds'] is None else r['holds']} | {r['lesson']} | {NEXT[k]} |" for k, r in c["rows"].items()]
        lines.append(f"\nSelection noise review: {c['selection_noise']}. SKILL {c['stamps']['SKILL']['holds']}. HINTED {c['stamps']['HINTED']}. R-BAR {c['stamps'].get('R-BAR', {}).get('holds', 'no R pick')}.\n")
        lines += ["| dropped | G on check | dependent |", "|---|---|---|"]
        lines += [f"| {'+'.join(r['dropped']) or 'none'} | {r['G_check']:.2f} | {r['dependent']} |" for r in c["stamps"]["TOOLS"]["rows"]]
    lines.append(f"\nMETHOD {stamps['METHOD']}. RECALLED {stamps['RECALLED']}.\n")
    return "\n".join(lines) + "\n"


def grid_md(grid: list) -> str:
    return "\n".join(["# Prediction grid, read\n", "| id | read | result |", "|---|---|---|"] + [f"| {r['id']} | {r['read']} | {r['result']} |" for r in grid]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    J.add_args(ap)
    ap.add_argument("--round", type=int, required=True, help="the closing check's round")
    ap.add_argument("--sealed-s3", default=None)
    ap.add_argument("--sealed", default=None, help="a local folder, for a dry run")
    ap.add_argument("--float-drift", action="store_true", help="G-IDENT stamped FLOAT-DRIFT")
    ap.add_argument("--recalled", default=None, help="JSON of the Fable reader's RECALLED read, or leave it unread")
    a = ap.parse_args()
    job = J.Job(a, "seal", a.round)
    job.base = J.base_of(job.board_rows()[f"R{a.round}.S"])
    seal = Seal(a, job)
    sha = seal.claim()
    job.dump(shortlist_sha=sha)
    freeze = json.loads((job.root / "freeze2.json").read_text())
    caps = [one_cap(seal, int(cap), picks, freeze, a) for cap, picks in seal.shortlist["caps"].items()]
    verdict = settle(caps, a)
    stamps = {"METHOD": method_stamp(W.entries(job.root)), "RECALLED": json.loads(pathlib.Path(a.recalled).read_text()) if a.recalled else "not read"}
    grid = grid_rows(job.root, verdict, caps, stamps["METHOD"], a.season)
    job.write_json("seal.json", {"verdict": verdict, "caps": caps, "stamps": stamps, "grid": grid, "shortlist_sha": sha})
    job.round_file("GRID.md").write_text(grid_md(grid))
    job.round_file(f"SEASON_{a.season}.md").write_text(season_md(a, verdict, caps, stamps, grid))
    job.close(W1=verdict["W1"], level=verdict["level"])
    print("BYTEGRAFT_SEAL_OK")


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
