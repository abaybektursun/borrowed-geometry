"""The first assembled system over the whole dev task set: F with the match connection of `q_match_contains2.py` attached, acting on a
prompt only when (i) F's own top next byte at the first answer position is "Y" or "N" (one plain `readout`) and (ii) the prompt's last
line holds exactly two quoted spans, the first one byte long once its padding spaces are removed (a rule on the prompt's surface). No task
label is used. Read, threshold, strength and both directions (F's own d, S + P0's d) are those of `match_contains2.json`, rebuilt from the
server's stored arrays of that run (no refit choice; known answer: F's 100 published matches equal the stored ones). F's plain answers are
its stored dev rows; only items where the condition holds are decoded with the connection. Known answer: 60 stored items (5 per task)
decoded plain equal the stored rows.

    PYTHONPATH=. python studies/bytegraft/bench/q_assembled_f1.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1 \\
      --out studies/bytegraft/results/bench_q1
"""
import argparse
import io
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

from infra.aws_pg.jobs import bytegraft_connector as K
from infra.pg.bytegraft_bench_client import PROFILE, read_uri, session
from studies.bytegraft.bench.q_match_contains import DEV, DRAWS, LAST, POINT, R, SEED, STORED, Run, offsets

PUB, BETTER = R + "bank/smoke_7/season_1/published.jsonl", 52.58
MARK = ' Answer: "'


def surface(prompt: str):
    """(ii): (letter offset, word offsets) when the last line holds exactly two quoted spans and the first is one byte without its padding
    spaces; else None."""
    ls = prompt.rindex("\n") + 1
    line = prompt[ls:]
    assert line.endswith(MARK), line
    sp = [m for m in re.finditer(r'"([^"]*)"', line[:-len(MARK)])]
    if len(sp) != 2 or len(sp[0][1].strip(" ")) != 1:
        return None
    a, b = (ls + m.start(1) + len(m[1]) - len(m[1].lstrip(" ")) for m in sp)
    return a, list(range(b, b + len(sp[1][1].strip(" "))))


def boot12(by_task: dict) -> dict:
    """Mean over tasks of per-task means (x100), with a 95% interval: items resampled within each task, the same draws for every call."""
    rng = np.random.default_rng(SEED)
    draws = np.mean([np.asarray(v, float)[rng.integers(0, len(v), (DRAWS, len(v)))].mean(1) for _, v in sorted(by_task.items())], 0) * 100
    return {"mean": float(np.mean([np.mean(v) for v in by_task.values()]) * 100), "interval": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = lambda u: read_uri(u, PROFILE)   # noqa: E731
    v2 = json.loads((pathlib.Path(a.out) / "match_contains2.json").read_text())

    def got(tag):
        rid = next(x["request_id"] for x in v2["requests"] if x["tag"] == tag)
        return json.loads(rd(f"{a.session}/out/{rid}/result.json")), np.load(io.BytesIO(rd(f"{a.session}/out/{rid}/result.npz")))
    dev = [json.loads(x) for x in rd(DEV).decode().splitlines()]
    tasks = sorted({x["task"] for x in dev})
    idx = {t: [k for k, x in enumerate(dev) if x["task"] == t] for t in tasks}
    stored = {h: pd.read_parquet(io.BytesIO(rd(u))).set_index("id") for h, u in STORED.items()}
    ok = {h: {t: np.array([bool(stored[h].loc[dev[k]["id"], "correct"]) for k in idx[t]]) for t in tasks} for h in stored}
    pick = {t: "F" if ok["F"][t].mean() >= ok["S+P0"][t].mean() else "S+P0" for t in tasks}
    ok["better_per_task"] = {t: ok[pick[t]][t] for t in tasks}
    known_means = [round(boot12(ok[h])["mean"], 2) for h in ("F", "S+P0", "better_per_task")]
    assert known_means == [48.58, 35.08, BETTER], known_means

    # the read, the directions and the threshold of the second version, rebuilt from that run's stored arrays
    j, z = got("read_fit_F")
    fit = [{"enc": z[f"{i}.encoder"]} for i in range(len(j["request"]))]
    read, _, _ = K.fit_read(fit, [{"word_or_sentence": "".join(o["prompt"][b] for b in o["capture"]["encoder"])} for o in j["request"]])
    match = lambda P: float((P[1:] @ P[0]).max())   # noqa: E731
    j, z = got("readout_encoder")
    pub = {x["context"]: x["id"] for x in map(json.loads, rd(PUB).decode().splitlines())}
    mine = {pub[o["prompt"]]: match(K.ridge_out(read, z[f"{i}.encoder"])) for i, o in enumerate(j["request"]) if o["model"] == "F" and o["prompt"] in pub}
    theirs = {x["id"]: x["match_value"] for x in v2["test"]["F/sp"]["items"]}
    j, z = got("capture_rows")
    gold = {x["context"]: x["gold"] for x in dev if x["task"] == "contains_char"}
    cwid = {x["context"]: x["id"] for x in dev if x["task"] == "contains_word"}
    unit = lambda v: v / np.linalg.norm(v)   # noqa: E731
    sp = [(z[f"{i}.{POINT}"][0], gold[o["prompt"]] == "Yes") for i, o in enumerate(j["request"]) if o["op"] == "readout" and o["model"] == "S+P0" and o["prompt"] in gold]
    fw = [(z[f"{i}.{POINT}"][0], stored["F"].loc[cwid[o["prompt"]], "generated"][:1]) for i, o in enumerate(j["request"]) if o["op"] == "readout" and o["prompt"] in cwid]
    mean = lambda rows, f: np.mean([r for r, k in rows if f(k)], 0)   # noqa: E731
    dirs = {"own": unit(mean(fw, lambda k: k == b"Y") - mean(fw, lambda k: k == b"N")), "sp": unit(mean(sp, bool) - mean(sp, lambda k: not k))}
    theta, s = v2["info"]["F"]["theta"], {d: v2["dev"]["chosen"][f"F/{d}"] for d in dirs}
    res = {"known_read": {"lam": [read["lam"], v2["info"]["F"]["lam"]], "matches": len(theirs), "max_abs_diff": max(abs(mine[k] - theirs[k]) for k in theirs),
                          "cos_sp_own": [float(dirs["sp"] @ dirs["own"]), v2["info"]["directions"]["cos_sp_own"]], "dev_contains_char_rows": len(sp), "contains_word_rows": len(fw)},
           "theta": theta, "strength": s}
    print(res, flush=True)
    assert set(mine) >= set(theirs) and res["known_read"]["max_abs_diff"] < 1e-9 and read["lam"] == v2["info"]["F"]["lam"], "the read is not the second version's"
    assert abs(res["known_read"]["cos_sp_own"][0] - res["known_read"]["cos_sp_own"][1]) < 1e-9, "the directions are not the second version's"

    # (ii) on the surface, (i) from one plain readout per item; the encoder captured where (ii) holds
    surf = [surface(x["context"]) for x in dev]
    for x, sf in zip(dev, surf):
        assert x["task"] != "contains_char" or sf == offsets(x["context"], LAST), x["id"]
    run = Run(session(a.session))
    op = lambda kind, x, e=None, cap=None: {"op": kind, "model": "F", "prompt": x["context"], "gold": x["gold"],   # noqa: E731
                                            **({"j": 0} if kind == "readout" else {"max_bytes": len(x["gold"].encode("utf-8"))}), **({"edits": e} if e else {}), **({"capture": cap} if cap else {})}
    r = run.ask("readout_all", [op("readout", x, cap={"encoder": [sf[0]] + sf[1]} if sf else None) for x, sf in zip(dev, surf)])
    ro = r["results"]
    act = [k for k, (o, sf) in enumerate(zip(ro, surf)) if sf and o["top"]["byte"] in ("Y", "N")]
    m = {k: match(K.ridge_out(read, r["tensors"][f"{k}.encoder"])) for k in act}
    res["items"] = [{"id": x["id"], "task": x["task"], "top_byte": o["top"]["byte"], "i_top_is_Y_or_N": o["top"]["byte"] in ("Y", "N"), "ii_surface": sf is not None,
                     "acts": k in m, "match": m.get(k)} for k, (x, o, sf) in enumerate(zip(dev, ro, surf))]
    res["readout_request"] = r["request_id"]

    # known answer: 60 stored items decoded plain; the acting items decoded plain for their rows; the deciding row is the last prompt row
    known = [k for t in tasks for k in [i for i, x in enumerate(dev) if x["task"] == t][::20]]
    r = run.ask("plain_decode", [op("decode", dev[k]) for k in known + act])
    differ = [dev[k]["id"] for k, d in zip(known, r["results"]) if d["generated"].encode("latin-1") != stored["F"].loc[dev[k]["id"], "generated"]]
    last = {k: d["prompt_rows"] - 1 for k, d in zip(act, r["results"][len(known):])}
    bad = [k for k, d in zip(act, r["results"][len(known):]) if d["spans"] is None or not ro[k]["deciding_row"] == ro[k]["rows"] - 1 == last[k]]
    res["known_plain"] = {"request_id": r["request_id"], "items": len(known), "differ": differ, "row_mismatch": bad}
    if differ or bad:
        res["requests"] = run.log
        (pathlib.Path(a.out) / "assembled_f1.json").write_text(json.dumps(res, indent=1, default=float))
        print("stopped:", res["known_plain"])
        return 1

    # the connection: rows at layer 15, then a decode per acting item and direction
    r = run.ask("capture_rows", [op("readout", dev[k], cap={"points": [POINT], "rows": [last[k]]}) for k in act])
    norm = {k: float(np.linalg.norm(r["tensors"][f"{i}.{POINT}"][0])) for i, k in enumerate(act)}
    jobs = [(d, k) for d in dirs for k in act]
    r = run.ask("connected_decode", [op("decode", dev[k], [{"kind": "add", "point": POINT, "rows": [last[k]], "vectors": {"npz": f"v{i}"}}]) for i, (d, k) in enumerate(jobs)],
                {f"v{i}": (s[d] * norm[k] * (m[k] - theta) * dirs[d])[None].astype(np.float32) for i, (d, k) in enumerate(jobs)})
    new = {(d, k): x for (d, k), x in zip(jobs, r["results"])}
    res["connected_request"] = r["request_id"]

    # scores
    for d in dirs:
        ok[f"F+{d}"] = {t: np.array([bool(new[(d, k)]["correct"]) if k in m else bool(stored["F"].loc[dev[k]["id"], "correct"]) for k in idx[t]]) for t in tasks}
    res["per_task"] = {t: {"acts": int(sum(k in m for k in idx[t])), "surface": int(sum(surf[k] is not None for k in idx[t])),
                           **{h: {**K.boot([[float(v)] for v in ok[h][t]], DRAWS, SEED), "fixed": int((ok[h][t] & ~ok["F"][t]).sum()), "broken": int((~ok[h][t] & ok["F"][t]).sum())}
                              for h in ok}} for t in tasks}
    res["means"] = {h: boot12(ok[h]) for h in ok}
    res["better_pick"] = pick
    share = {t: res["per_task"][t]["acts"] / len(idx[t]) for t in tasks}
    res["readings"] = {"acts_only_where_it_should": share["contains_char"] >= 0.95 and all(v <= 0.02 for t, v in share.items() if t != "contains_char")}
    for d in dirs:
        a_f = boot12({t: ok[f"F+{d}"][t].astype(float) - ok["F"][t] for t in tasks})
        a_b = boot12({t: ok[f"F+{d}"][t].astype(float) - ok["better_per_task"][t] for t in tasks})
        res["readings"][f"F+{d}"] = {"minus_F": a_f, "above_each_model_alone": a_f["interval"][0] > 0, "minus_better_per_task": a_b}
    res["published_contains_char"] = {d: {"none": v2["test"][f"F/{d}"]["free_running"]["table"]["none"]["mean"], "with": v2["test"][f"F/{d}"]["free_running"]["table"]["match"]["mean"]} for d in dirs}
    res["acted_outside_contains_char"] = [{"id": dev[k]["id"], "last_line": dev[k]["context"].split("\n")[-1], "gold": dev[k]["gold"], "match": m[k],
                                           "F": stored["F"].loc[dev[k]["id"], "generated"].decode("latin-1"), **{f"F+{d}": new[(d, k)]["generated"] for d in dirs}}
                                          for k in act if dev[k]["task"] != "contains_char"]
    res["requests"] = run.log
    res["server_seconds"] = round(sum(x["seconds"] for x in run.log), 1)
    (pathlib.Path(a.out) / "assembled_f1.json").write_text(json.dumps(res, indent=1, default=float))
    for t in tasks:
        p = res["per_task"][t]
        print(f"{t:14s} surface {p['surface']:3d} acts {p['acts']:3d}  F {p['F']['mean']:.2f}  " + "  ".join(f"F+{d} {p[f'F+{d}']['mean']:.2f} [{p[f'F+{d}']['interval'][0]:.2f}, {p[f'F+{d}']['interval'][1]:.2f}] +{p[f'F+{d}']['fixed']}/-{p[f'F+{d}']['broken']}" for d in dirs))
    print("means:", json.dumps(res["means"]))
    print("acts only where it should:", res["readings"]["acts_only_where_it_should"])
    for d in dirs:
        g = res["readings"][f"F+{d}"]
        print(f"F+{d}: minus F {g['minus_F']}; the assembled system is above each model alone: {g['above_each_model_alone']}; "
              f"minus the better model per task (52.58): {g['minus_better_per_task']['mean']:.2f} [{g['minus_better_per_task']['interval'][0]:.2f}, {g['minus_better_per_task']['interval'][1]:.2f}]")
    print("acted outside contains_char:", json.dumps(res["acted_outside_contains_char"], indent=1))
    print(f"{len(run.log)} requests, {res['server_seconds']} server seconds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
