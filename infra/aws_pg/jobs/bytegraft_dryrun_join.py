"""BYTEGRAFT `join_1` dry run (`bytegraft_join.py`): its known answers, readings and registered failing inputs on fakes. No weights, no GPU,
no network.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_join --out <dir>

Fakes are heads_1's (`bytegraft_dryrun_heads`, imported, not edited): the byte donor F's two planted heads write the coordinate the token
host O's head reads into SKILL_BYTE ('Q'), so a join with F makes O write 'Q' at every step; S (same body, no planted heads) is the
no-skill donor. Items: word-task items whose gold is "QQ" (the join solves them, O alone does not), word-task items whose gold is "QX"
(the join gives the first token right, teacher-forced and free, and departs from the gold at step 2: the registered free-running failure),
and items of two other tasks whose gold is "Q". Prints BYTEGRAFT_DRYRUN_JOIN_OK.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import torch

from infra.aws_pg.jobs import bytegraft_dryrun_heads as HD
from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_tails as T
from infra.aws_pg.jobs.bytegraft_dryrun_core import COUNT, SKILL_BYTE, check, item
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

MODULE = "infra.aws_pg.jobs.bytegraft_dryrun_join"
Q = ord(SKILL_BYTE)


class MisGenToken(HD.HeadsToken):
    """O whose `generate` takes the second-best token at its first step, so `token_decode` differs from the step-by-step path (known
    answer 1's registered failing input)."""

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        ids = x[0].tolist()
        for k in range(max_new_tokens):
            row = self.forward(torch.tensor([ids])).logits[0, -1]
            ids.append(int(row.topk(2).indices[1 if k == 0 else 0]))
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        return torch.tensor([ids])


def core(mode: str, token=HD.HeadsToken):
    bolmo = type("Fake", (HD.HeadsBolmo,), {"MODE": mode})
    tok = type("FakeO", (token,), {"MODE": mode})
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    models.load = lambda key, device="cpu", dtype=torch.float32: (tok() if key == "token_1b" else bolmo(key == "final_1b")).to(device=device, dtype=dtype).eval()
    models.tokenizer_for = lambda key, model: model.tok if key == "token_1b" else model.model.tokenizer
    from infra.pg import bytegraft_fit as B
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


def join_core():
    return core("two")


def misgen_core():
    return core("two", MisGenToken)


def dev_items() -> list:
    """Word-task items with gold "QQ" (twelve) and "QX" (four), items of two other tasks with gold "Q" (eight), and two more word items
    that heads_1's fit half held (left out of the sample)."""
    out = [item(f"Say the letters for case {c}", "QQ", ("del_word", "sub_word")[i % 2], c, i) for i, c in enumerate("abcdefghijkl")]
    out += [item(f"Say the pair for case {c}", "QX", ("del_word", "sub_word")[i % 2], f"x{c}", 20 + i) for i, c in enumerate("mnop")]
    out += [item(f"Say the letter for case {c}", SKILL_BYTE, ("spell", "contains_char")[i % 2], f"y{c}", 40 + i) for i, c in enumerate("qrstuvwx")]
    return out + [item(f"Say the letters for fit case {c}", "QQ", "del_word", f"f{c}", 60 + i) for i, c in enumerate("yz")]


def boot(tmp: pathlib.Path, name: str, items: list):
    from infra.pg import bytegraft_lib as lib
    lib = importlib.reload(lib)
    root = tmp / f"lib_{name}"
    (root / "scratch").mkdir(parents=True)
    I.write_set(root / "dev.jsonl", items)
    M.Patch().write(root / "start")
    cfg = {"dev": str(root / "dev.jsonl"), "probe": str(root / "dev.jsonl"), "core": f"{MODULE}:{name}", "seed": 0, "device": "cpu",
           "outbox": str(root / "outbox"), "scratch": str(root / "scratch"), "start_patch": str(root / "start")}
    (root / "lib.json").write_text(json.dumps(cfg))
    lib.boot(str(root / "lib.json"))
    return lib


def order() -> list:
    planted = list(zip(HD.PLANT_LAYERS, HD.PLANT_HEADS))
    return planted + [(L, h) for L in range(16) for h in range(16) if (L, h) not in planted]


def joiner(lib) -> BJ.Join:
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    return BJ.Join(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, order())


# ------------------------------------------------------------------------------------------------ registered failing inputs
class EmptyIsAll(H.HeadHybrid):
    """An empty head set read as every head."""

    def fix(self, L, a_h, w_h):
        e = (self.events[L] if self.events.any() else torch.ones_like(self.events[L])).to(a_h.dtype)
        return (self.a_d[L] * e) @ self.w_d[L].T - (a_h * e) @ w_h.T


class OnePass(BJ.Join):
    """The parse extended with one forward and no fixed-point iteration."""

    def extend(self, name, state, new, keep):
        x = torch.cat([state["x"], torch.tensor([new], dtype=state["x"].dtype)], 1)
        mask = torch.cat([state["mask"], torch.zeros((1, len(new)), dtype=torch.bool)], 1)
        z, logits = self.capture(name, x, mask, state["n_prompt"])
        at, B = torch.arange(state["x"].shape[1], x.shape[1]), self.Z.BOUNDARY
        mask = mask.clone()
        mask[0, at] = logits[at - 1].gather(1, (x[0, at] + B)[:, None])[:, 0] > logits[at - 1].gather(1, x[0, at][:, None])[:, 0]
        return {"x": x, "mask": mask, "z": z, "n_prompt": state["n_prompt"]}


class WrongDonor(BJ.Join):
    """The identity join that carries F's heads in place of O's own."""

    def step(self, ids, states, donor, heads):
        return super().step(ids, states, "F" if donor == "O" else donor, heads)


# ------------------------------------------------------------------------------------------------ tests
def test_helpers():
    """Departures, the reading's four branches, the paired table on hand-built rows."""
    tb = {1: b"Q", 2: b"X", 3: b"QQ"}
    check("gold_departure: None when the gold is written, the step of the first wrong token, a stop before the gold, running out",
          BJ.gold_departure([1, 1], tb, b"QQ") is None and BJ.gold_departure([1, 1], tb, b"QX") == 1 and BJ.gold_departure([3], tb, b"QQ") is None
          and BJ.gold_departure([1, 9], tb, b"QQ") == 1 and BJ.gold_departure([1], tb, b"QQ") == 1)
    check("first_departure: the first differing step, the shorter length, None when equal",
          BJ.first_departure([1, 2], [1, 3]) == 1 and BJ.first_departure([1], [1, 2]) == 1 and BJ.first_departure([1, 2], [1, 2]) is None)
    up, zero, down = {"lo": 0.1, "hi": 0.5}, {"lo": -0.1, "hi": 0.2}, {"lo": -0.5, "hi": -0.1}
    check("reading: does (both above 0), no (the first includes 0), harms (below 0), and the case the rule names no word for",
          BJ.reading(up, up) == BJ.DOES and BJ.reading(zero, up) == BJ.NO and BJ.reading(down, up) == BJ.HARMS and BJ.reading(up, zero).startswith("not read"))
    items = [{"task": "del_word"}] * 4 + [{"task": "spell"}] * 4
    correct = {"O": [0] * 8, "all": [1, 1, 1, 0, 1, 1, 1, 1], "top32": [1] * 8, "top64": [1] * 8, "S": [0] * 8, "O+P0": [1, 0, 0, 0, 1, 1, 0, 0], "F": [1] * 8}
    tab = BJ.tables(items, correct)
    check("tables: per task and mean accuracy with intervals; the readings; fixed and broken counts against O alone and O + P0",
          tab["accuracy"]["all"]["all"]["del_word"]["mean"] == 0.75 and tab["accuracy"]["all"]["all"]["mean"]["mean"] == 0.875
          and tab["readings"]["word"]["del_word"] == BJ.DOES and tab["paired"]["O"]["all"] == {"fixed": 7, "broken": 0}
          and tab["paired"]["O+P0"]["all"] == {"fixed": 4, "broken": 0} and set(tab["accuracy"]["word"]["all"]) == {"del_word", "mean"}, tab["readings"])


def test_join(tmp: pathlib.Path):
    """The joined decode on fakes: O alone step by step equals token_decode; the all-heads join solves "QQ" and "Q" items O fails, S's join
    does not; "QX" items get the first token right and depart at step 2; known answers 2, 5 and 6 with registered failing inputs."""
    items = dev_items()
    lib = boot(tmp, "join_core", items)
    J = joiner(lib)
    o, tok = J.models["O"], J.otok
    x_qq, x_qx, x_q = items[0], items[12], items[16]
    for x in (x_qq, x_qx, x_q):
        p, a = Z.token_decode(o, tok, x), J.decode(x, "O")
        check(f"step path: O alone step by step equals token_decode on {x['gold']!r}, and O fails it",
              (bytes(p["generated"]), p["stop"]) == (a["generated"].encode("latin-1"), a["stop"]) and not a["correct"])
    r = {c: J.decode(x_qq, c) for c in ("all", "top32", "S", "identity", "empty", "all_in_order")}
    alone = J.decode(x_qq, "O")
    check("join: all heads and the top 32 write 'QQ'; S's heads (no skill) leave O's output; per step the carried share and the last row",
          r["all"]["correct"] and r["top32"]["correct"] and r["S"]["tokens"] == alone["tokens"] and len(r["all"]["steps"]) == 2
          and all(0 < s["carried_share"] <= 1 for s in r["all"]["steps"]), {c: v["generated"] for c, v in r.items()})
    check("known answers 2 and 5: O's own heads and the empty set give O's tokens; all heads in F's order give the all-heads tokens",
          r["identity"]["tokens"] == alone["tokens"] and r["empty"]["tokens"] == alone["tokens"] and r["all_in_order"]["tokens"] == r["all"]["tokens"])
    qx = J.decode(x_qx, "all")
    check("free running: on 'QX' the join's first token is the gold's (teacher-forced and free agree at step 1) and it departs at step 2",
          qx["tokens"][0] == Q and not qx["correct"] and qx["gold_departure"] == 1, qx["generated"])
    scratch = J.decode(x_qq, "all", scratch=True)
    check("known answer 6: the from-scratch parses give the kept, extended path's tokens", scratch["tokens"] == r["all"]["tokens"])
    states = J.decode(x_qq, "all")["states"]
    text = bytes(t - Z.OFFSET for t in states["F"]["x"][0, states["F"]["n_prompt"]:].tolist())
    want = {n: lib._decide(J.models[n], {**x_qq, "gold": text.decode() + "#"}, len(text))[1] for n in ("F", "S")}
    check("known answer 6: the extended parse equals _decide's on the final text", text and all(torch.equal(want[n], states[n]["mask"]) for n in ("F", "S")))
    one = OnePass(lib, J.models, tok, order())
    gen = [b + Z.OFFSET for b in b" the quick brown fox jumps over the lazy dog again and again"]
    differ = False
    for n in ("F", "S"):
        base = one.start(n, items[3], False)
        got, ref = one.extend(n, base, gen, False), J.extend(n, J.start(n, items[3], False), gen, False)
        differ |= not torch.equal(got["mask"], ref["mask"])
    check("known answer 6: a parse extended by a long text with one forward and no fixed point differs from the settled parse "
          "(registered failing input)", differ)
    hyb = H.HeadHybrid
    H.HeadHybrid = EmptyIsAll
    bad = J.decode(x_qq, "empty")
    H.HeadHybrid = hyb
    check("known answer 5: an empty head set read as every head gives other tokens than O alone (registered failing input)", bad["tokens"] != alone["tokens"])

    check("known answer 2: an identity join that carries F's heads in place of O's gives other tokens (registered failing input)",
          WrongDonor(lib, J.models, tok, order()).decode(x_qq, "identity")["tokens"] != alone["tokens"])


def prepare(tmp: pathlib.Path, name: str) -> dict:
    """The files a job run reads, built on fakes: dev and published items, F's stored rows, O's stored rows on the published items,
    heads_1's metrics (F's order, two fit items) and part 2 items (per-item all-heads readouts by heads_1's own functions), pointer_1's
    metrics (O + P0's root) and P0."""
    root = tmp / name
    root.mkdir()
    items, pub = dev_items(), HD.published_items()
    I.write_set(root / "dev.jsonl", items)
    I.write_set(root / "published.jsonl", pub)
    lib = boot(root, "join_core", items)
    J = joiner(lib)
    F, S, O = J.models["F"], J.models["S"], J.models["O"]
    tok = lib.tokenizer()
    pd.DataFrame([Z.decode(F, tok, x) for x in items]).to_parquet(root / "rows_F.parquet")
    pd.DataFrame([Z.token_decode(O, O.tok, x) for x in pub]).to_parquet(root / "rows_O.parquet")
    heads = root / "heads"
    heads.mkdir()
    (heads / "metrics.json").write_text(json.dumps({"steps": {"part1_F_fit": {"order": order()},
                                                              "items": {"part1": {"F": {"fit": [items[-2]["id"]]}, "S+P0": {"fit": [items[-1]["id"]]}}}}}))
    recs, to_bytes = [], Z.token_byte_map(O.tok)
    for x in items[:12]:
        fe = Z.token_decode(O, O.tok, x)["first_error"]
        q = T.token_input(O.tok, Z, x, fe)
        start = len(b"".join(to_bytes[i] for i in q[0][1:])) - len(x["context"].encode())
        spans, caps, maps = H.token_spans(q[0], to_bytes), {}, {}
        for n, m in (("F", F), ("S", S)):
            xx, mask, _ = lib._decide(m, x, start)
            caps[n] = H.HeadCapture(m)
            H.read_with(lambda: T.read(lib, m, (xx, mask, {"deciding_offset": start, "class": x["gold"].encode()[start] + Z.OFFSET})), caps[n])
            maps[n] = H.row_map(spans, H.patch_spans(mask))
        shared = sorted(set(maps["F"]) & set(maps["S"]))
        z, carried = H.at_rows(caps["F"].z, len(q[0]), {r: maps["F"][r] for r in shared})
        hk = H.HeadHybrid(O, z, H.o_weights(F), H.events(J.heads, J.geo, carried, "cpu"))
        recs.append({"id": x["id"], "o_first_error": fe, "start": start, "target": q[1], "all_F": {"logodds": H.read_with(lambda: T.read_token(O, q), hk)["logodds"]}})
    (heads / "part2_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    p0 = HD.p0_patch()
    p0.write(root / "p0")
    (root / "pointer.json").write_text(json.dumps({"steps": {"O+P0": {"state_root": M.state_root(M.apply(lib.state("O"), p0))}}}))
    return {"root": root}


def run_job(files: dict, name: str, job_core: str, **over) -> tuple:
    root, out = files["root"], files["root"] / f"job_{name}"
    paths = {"dev": root / "dev.jsonl", "published": root / "published.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", **over}
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:{job_core}", "--out", str(out / "out"),
           "--work", str(out / "work"), "--per-word", "8", "--per-other", "4"] + [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text())


def gates(m: dict) -> list:
    return [k for k, v in m["steps"].get("known_answers", {}).get("gates", {}).items() if not v]


def test_job(tmp: pathlib.Path):
    """The job end to end, then one run per stop: O + P0's root (4), a stored published O row (1), O's generate against the step path (1),
    heads_1's stored readout (3)."""
    files = prepare(tmp, "files")
    res, m = run_job(files, "main", "join_core")
    st = m["steps"]
    check("job: exits 0 with its marker; every known answer passes; heads_1's fit items left out and counted",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m) and sum(st["items"]["left_out_heads_fit"].values()) == 2
          and not set(st["items"]["ids"]) & {x["id"] for x in dev_items()[-2:]}, res.stderr[-3000:])
    ka = st["known_answers"]
    check("job: known answer 3 reproduces heads_1's readouts (gap recorded), 6 compares the extended parses with _decide's",
          ka["3_summary"]["n"] == 12 and ka["3_summary"]["max"] < BJ.TOL_KA3 and ka["6_decide_masks_equal"] and all(ka["6_decide_masks_equal"].values()))
    rs = st["results"]
    acc = rs["accuracy"]["all"]
    check("job: O alone fails every item and the step path equals token_decode; the all-heads and top-k joins solve the 'QQ' and 'Q' items, S's "
          "join none; O + P0 and F from stored rows beside them", acc["O"]["mean"]["mean"] == 0.0 and rs["o_step_equals_plain"]
          and acc["all"]["mean"]["mean"] > 0.7 and acc["S"]["mean"]["mean"] == 0.0 and acc["top32"]["mean"]["mean"] == acc["all"]["mean"]["mean"]
          and "O+P0" in acc and "F" in acc, {c: v["mean"]["mean"] for c, v in acc.items()})
    check("job: the reading for every task and both means is 'does the task'; paired fixed and broken counts against O alone and O + P0",
          all(v == BJ.DOES for g in rs["readings"].values() for v in g.values()) and rs["paired"]["O"]["all"]["broken"] == 0
          and rs["paired"]["O"]["all"]["fixed"] > 0 and "O+P0" in rs["paired"], rs["readings"])
    decs = [json.loads(x) for x in (files["root"] / "job_main" / "out" / "decodes.jsonl").read_text().splitlines()]
    qx = [d for d in decs if d["condition"] == "all" and d["id"].startswith("t:") and d["id"] in {x["id"] for x in dev_items()[12:16]}]
    check("job: the 'QX' items fail free running at step 2, with the carried share at that step recorded; each failing join is counted by step",
          qx and all(d["gold_departure"] == 1 and d["tokens"][0] == Q and d["share_at_gold_departure"] is not None for d in qx)
          and rs["failing_joined_decodes"]["all"]["gold_departure_steps"].get("1") == len(qx), rs["failing_joined_decodes"]["all"])

    (files["root"] / "pointer_bad.json").write_text(json.dumps({"steps": {"O+P0": {"state_root": "0" * 64}}}))
    res, m = run_job(files, "root", "join_core", pointer=files["root"] / "pointer_bad.json")
    check("job: a recorded O + P0 root that differs stops the job before any item (known answer 4, registered failing input)",
          res.returncode != 0 and m["steps"]["models"]["roots"]["O+P0"] != "0" * 64 and "items" not in m["steps"], res.stderr[-2000:])
    o = pd.read_parquet(files["root"] / "rows_O.parquet")
    o.loc[0, "generated"] = b"zz"
    o.to_parquet(files["root"] / "rows_O_bad.parquet")
    res, m = run_job(files, "o_bad", "join_core", **{"rows-o": files["root"] / "rows_O_bad.parquet"})
    check("job: a stored published O row that differs fails known answer 1 and stops before the main decodes (registered failing input)",
          res.returncode != 0 and gates(m) == ["1 the step path and the published rows reproduce O"] and "results" not in m["steps"], res.stderr[-2000:])
    res, m = run_job(files, "misgen", "misgen_core")
    check("job: an O whose generate differs from its forward fails known answer 1's step path (registered failing input)",
          res.returncode != 0 and m["steps"]["known_answers"]["1_step_differ"] and "results" not in m["steps"], res.stderr[-2000:])
    recs = [json.loads(x) for x in (files["root"] / "heads" / "part2_items.jsonl").read_text().splitlines()]
    recs[2]["all_F"]["logodds"] += 0.01
    bad = files["root"] / "heads_bad"
    bad.mkdir()
    shutil.copy(files["root"] / "heads" / "metrics.json", bad / "metrics.json")
    (bad / "part2_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    res, m = run_job(files, "heads_bad", "join_core", heads=bad)
    check("job: a heads_1 readout 0.01 off fails known answer 3 alone and stops (registered failing input)",
          res.returncode != 0 and gates(m) == ["3 the joined log-odds at heads_1's position equals heads_1's"], res.stderr[-2000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tmp = pathlib.Path(a.out) / "tmp_join"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.set_num_threads(4)
    test_helpers()
    print(f"test_helpers: {COUNT['checks']}", flush=True)
    for fn in (test_join, test_job):
        before = COUNT["checks"]
        (tmp / fn.__name__).mkdir()
        fn(tmp / fn.__name__)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    print(f"checks: {COUNT['checks']}")
    print("BYTEGRAFT_DRYRUN_JOIN_OK")


if __name__ == "__main__":
    main()
