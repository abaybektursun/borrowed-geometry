"""Exports the match connection of `q_match_contains_o.py` (host O, its own direction; O + P0's and S + P0's directions beside it) to
`results/bench_q1/wire/match_contains_o.npz` with a README, from the bench_1 session's stored arrays (no server). Known answer: the
test items' matches recomputed from the exported file alone equal `match_contains_o.json`'s exactly.

    PYTHONPATH=. python studies/bytegraft/bench/wire_match_contains_o.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1
"""
import argparse
import io
import json
import pathlib
import sys

import numpy as np

from infra.aws_pg.jobs import bytegraft_connector as K
from infra.pg.bytegraft_bench_client import PROFILE, read_uri
from studies.bytegraft.bench.q_match_contains import LAST, POINT, offsets

OUT = pathlib.Path("studies/bytegraft/results/bench_q1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    rd = lambda u: read_uri(u, PROFILE)   # noqa: E731
    v2, q5 = (json.loads((OUT / f).read_text()) for f in ("match_contains2.json", "match_contains_o.json"))

    def got(run, tag):
        rid = next(x["request_id"] for x in run["requests"] if x["tag"] == tag)
        return json.loads(rd(f"{a.session}/out/{rid}/result.json")), np.load(io.BytesIO(rd(f"{a.session}/out/{rid}/result.npz")))
    j, z = got(v2, "read_fit_S+P0")
    words = ["".join(o["prompt"][b] for b in o["capture"]["encoder"]) for o in j["request"]]
    read, _, _ = K.fit_read([{"enc": z[f"{i}.encoder"]} for i in range(len(words))], [{"word_or_sentence": w} for w in words])
    unit = lambda v: v / np.linalg.norm(v)   # noqa: E731
    test = q5["test"]["O/own"]["items"]
    j, z = got(v2, "capture_rows")
    j5, z5 = got(q5, "capture_rows")
    j6, z6 = got(q5, "readouts")
    golds = {o["prompt"]: o["gold"] == "Yes" for o in j5["request"]}
    test_prompts = {o["prompt"] for o in j5["request"] if o["op"] == "decode"}
    dev_gold = {p: y for p, y in golds.items() if p not in test_prompts}
    d = {}
    for name, (jj, zz, model) in {"own": (j5, z5, "O"), "op0": (j5, z5, "O+P0"), "sp": (j, z, "S+P0")}.items():
        rows = [(zz[f"{i}.{POINT}"][0], dev_gold[o["prompt"]]) for i, o in enumerate(jj["request"]) if o["op"] == "readout" and o["model"] == model and o["prompt"] in dev_gold]
        assert len(rows) == 100, (name, len(rows))
        d[name] = unit(np.mean([r for r, y in rows if y], 0) - np.mean([r for r, y in rows if not y], 0))
    strength = {k: q5["dev"]["chosen"][k] for k in ("O/own", "O/op0", "O/sp")}
    wire = {"mu": read["mu"], "sd": read["sd"], "W": read["W"], "b": read["b"], "theta": np.float64(q5["theta"]),
            "d_O_own": d["own"], "strength_O_own": np.float64(strength["O/own"]), "d_OP0_own": d["op0"], "strength_O_with_d_OP0": np.float64(strength["O/op0"]),
            "d_SP0": d["sp"], "strength_O_with_d_SP0": np.float64(strength["O/sp"]), "point": np.array(POINT),
            "test_ids": np.array([x["id"] for x in test]), "read_fit_words": np.array(words)}
    (OUT / "wire").mkdir(exist_ok=True)
    np.savez(OUT / "wire" / "match_contains_o.npz", **wire)

    # known answer, from the exported file alone on the stored encoder states and rows
    w = np.load(OUT / "wire" / "match_contains_o.npz")
    r = lambda x: ((x.astype(np.float64) - w["mu"]) / w["sd"]) @ w["W"] + w["b"]   # noqa: E731
    pub = {x["id"]: x["context"] for x in map(json.loads, rd("s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl").decode().splitlines())}
    enc = {o["prompt"]: z6[f"{i}.encoder"] for i, o in enumerate(j6["request"]) if o["model"] == "S"}
    row = {o["prompt"]: z5[f"{i}.{POINT}"][0] for i, o in enumerate(j5["request"]) if o["op"] == "readout" and o["model"] == "O"}
    diff, sizes = [], []
    for x in test:
        p = pub[x["id"]]
        assert enc[p].shape[0] == 1 + len(offsets(p, LAST)[1])
        R_ = r(enc[p])
        m = float((R_[1:] @ R_[0]).max())
        diff.append(abs(m - x["match_value"]))
        sizes.append(float(w["strength_O_own"] * np.linalg.norm(row[p]) * (m - w["theta"])))
    print(f"matches: {len(diff)} items, max abs difference {max(diff)}; write size s*|row|*(m - theta), O own d: min {min(sizes):.2f}, max {max(sizes):.2f}")
    assert max(diff) == 0.0, max(diff)
    return 0


if __name__ == "__main__":
    sys.exit(main())
