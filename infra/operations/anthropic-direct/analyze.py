"""Readouts of the anthropic-direct runs (2026-11-01_RUN.md). Reads banked files, writes JSON; no API call, no model.
Run from the worktree root with the system python: `python3 -I infra/operations/anthropic-direct/analyze.py <cmd> ...`.

    derive     --src REQUESTS.jsonl --lines A:B --model M --out EXPLAIN --batch NAME
               request lines A..B-1 of a banked file with only `model` changed -> EXPLAIN/requests/NAME.jsonl,
               provenance (source path, sha256, slice) -> EXPLAIN/requests/NAME.source.json
    usage      --explain EXPLAIN --batches B1,B2     tokens, cache read fraction, dollars of those batches' usage rows
    gate       --new ROOT --validated ROOT          a_ctrl with a pole bootstrap, paired line agreement, usage -> ROOT/verdict/metrics.json
    paired     --new ROOT --validated ROOT          same-line correctness agreement beside each run's twin agreement -> ROOT/verdict/paired_reference.json
    clusterer  --new ROOT --validated ROOT          answer vs validated answer per request, and s0 vs s1 -> ROOT/verdict/metrics.json
    agree      --new ROOT --batch NAME --validated EXPLAIN   agreement with the recorded answers, Wilson 95% -> ROOT/verdict/metrics.json

Prices, USD per million tokens, Claude API list (claude-api skill, models table cached 2026-10-06; cost_calc.py P for input
and output): Sonnet 5.5 input 2.00, output 10.00, 5-minute cache write 2.50, cache read 0.20; Haiku 5.5 (prompts up to
100k tokens) input 0.10, output 0.50, cache write 1.25x and cache read 0.1x of input. Message Batches: 50% of every token
price. A usage row with message_batch_id is a batch row.
Opus 5.5 (platform.claude.com pricing.md, read 2026-11-05): input 4.00, output 20.00, 1-hour cache write 8.00, cache read
0.20. `cache_write` holds the 1-hour rate here because the BYTEGRAFT loop is the only Opus 5.5 caller and writes with
`ttl: "1h"` only (SPEC 9.4); the 5-minute rate, 5.00, is not used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PRICES = {"claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.20},
          "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01},
          "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_write": 8.00, "cache_read": 0.20}}
BATCH_FACTOR = 0.5
CACHE_WRITE_X, CACHE_READ_X = 1.25, 0.10      # input-price multipliers, both models
N_BOOT, SEED = 10_000, 0


def rd(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [centre - half, centre + half]


def write_new(path: Path, obj) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


# --- derive -----------------------------------------------------------------------------------

def cmd_derive(a) -> None:
    lo, hi = (int(x) for x in a.lines.split(":"))
    rows = rd(a.src)[lo:hi]
    if len(rows) != hi - lo:
        raise ValueError(f"{a.src} has fewer than {hi} lines")
    out = Path(a.out) / "requests" / f"{a.batch}.jsonl"
    if out.exists():
        raise FileExistsError(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({**r, "model": a.model}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_new(out.with_suffix(".source.json"), {"source": str(Path(a.src).resolve()), "source_sha256": sha256(a.src),
                                                "lines": [lo, hi], "changed": {"model": a.model}, "utc": utc_now()})
    print(f"{out}: {len(rows)} lines {lo}..{hi - 1} of {a.src}, model -> {a.model}")


# --- usage and dollars ------------------------------------------------------------------------

def usage_summary(explain: Path, batches: list[str]) -> dict:
    rows = [u for b in batches for u in rd(explain / "responses" / f"{b}.usage.jsonl")]
    tot = Counter()
    dollars = 0.0
    for u in rows:
        p = PRICES[u["model"]]                     # a row from another backend or model raises here
        factor = BATCH_FACTOR if "message_batch_id" in u else 1.0
        dollars += factor * (u["prompt_tokens"] * p["input"] + u["cache_creation_input_tokens"] * p["cache_write"]
                             + u["cache_read_input_tokens"] * p["cache_read"] + u["completion_tokens"] * p["output"]) / 1e6
        tot.update({k: u[k] for k in ("prompt_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                      "completion_tokens")})
        tot["batch_rows"] += "message_batch_id" in u
    prompt = tot["prompt_tokens"] + tot["cache_creation_input_tokens"] + tot["cache_read_input_tokens"]
    return {"batches": batches, "calls": len(rows), "batch_calls": tot["batch_rows"],
            "models": dict(Counter(u["model"] for u in rows)),
            "finish_reasons": dict(Counter(u["finish_reason"] for u in rows)),
            "tokens": {k: tot[k] for k in ("prompt_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                           "completion_tokens")},
            "prompt_tokens_total": prompt,
            "output_tokens_per_call": tot["completion_tokens"] / len(rows),
            "cache_read_fraction": tot["cache_read_input_tokens"] / prompt,
            "cache_write_fraction": tot["cache_creation_input_tokens"] / prompt,
            "input_multiplier": (tot["prompt_tokens"] + CACHE_WRITE_X * tot["cache_creation_input_tokens"]
                                 + CACHE_READ_X * tot["cache_read_input_tokens"]) / prompt,
            "dollars": dollars,
            "files": {b: sha256(explain / "responses" / f"{b}.usage.jsonl") for b in batches}}


def cmd_usage(a) -> None:
    print(json.dumps(usage_summary(Path(a.explain), a.batches.split(",")), indent=1))


# --- judge gate -------------------------------------------------------------------------------

def a_ctrl_parts(judgments: list[dict]) -> dict[str, float]:
    """{pole: mean correctness of its random-decoy control lines}; poles with a declined control line are out."""
    out_poles = {j["cluster"].split(":")[0] for j in judgments if j["control"] and j.get("declined")}
    per: dict[str, list[bool]] = {}
    for j in judgments:
        pole = j["cluster"].split(":")[0]
        if j["control"] and j["decoy_type"] == "random" and pole not in out_poles:
            per.setdefault(pole, []).append(j["correct"])
    return {p: sum(v) / len(v) for p, v in per.items()}


def bootstrap_mean(values: list[float]) -> list[float]:
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(N_BOOT))
    return [draws[int(0.025 * N_BOOT)], draws[int(0.975 * N_BOOT) - 1]]


def sample_line(explain: Path, j: dict, usage: dict) -> dict:
    req = next(r for p in sorted((explain / "requests").glob("*.jsonl")) for r in rd(p) if r["id"] == j["id"])
    resp = next(r for p in sorted((explain / "responses").glob("*-judge-s?.jsonl")) for r in rd(p) if r["id"] == j["id"])
    return {"judgment": j, "request": {k: req[k] for k in ("id", "model", "system", "user")},
            "response": resp, "usage": usage.get(j["id"]),
            "probability": "not available (the Messages API returns no token probabilities)"}


def cmd_gate(a) -> None:
    new, val = Path(a.new) / "explain", Path(a.validated) / "explain"
    gate = json.loads((Path(a.new) / "verdict" / "judge_gate.json").read_text())
    gate_v = json.loads((Path(a.validated) / "verdict" / "judge_gate.json").read_text())
    jn, jv = rd(new / "judgments.jsonl"), rd(val / "judgments.jsonl")
    parts, parts_v = a_ctrl_parts(jn), a_ctrl_parts(jv)
    a_ctrl = sum(parts.values()) / len(parts)
    if abs(a_ctrl - gate["a_ctrl"]) > 1e-12 or len(parts) != gate["n_poles"]:
        raise ValueError(f"recomputed a_ctrl {a_ctrl} on {len(parts)} poles != judge_gate.json {gate['a_ctrl']} on {gate['n_poles']}")
    by_id_v = {j["id"]: j for j in jv}
    paired = [(j, by_id_v[j["id"]]) for j in jn if j["answer"] is not None and by_id_v[j["id"]]["answer"] is not None]
    ctrl_rand = [(x, y) for x, y in paired if x["control"] and x["decoy_type"] == "random"]
    batches = sorted(p.name[:-len(".usage.jsonl")] for p in (new / "responses").glob("*-judge-s?.usage.jsonl"))
    usage = usage_summary(new, batches)
    last_usage = {u["id"]: u for b in batches for u in rd(new / "responses" / f"{b}.usage.jsonl")}
    right = next(j for j in jn if j["correct"] is True)
    wrong = next((j for j in jn if j["correct"] is False), None)
    out = Path(a.new) / "verdict"
    write_new(out / "samples.json", {"right": sample_line(new, right, last_usage),
                                           "wrong": sample_line(new, wrong, last_usage) if wrong else None})
    metrics = {"created_utc": utc_now(), "model": gate["judge"]["models"],
               "a_ctrl": a_ctrl, "a_ctrl_ci95_pole_bootstrap": bootstrap_mean(list(parts.values())), "n_poles": len(parts),
               "f_ctrl": gate["f_ctrl"], "hard_ctrl": gate["hard_ctrl"], "gate": gate["gate"],
               "validated": {"dir": str(Path(a.validated).resolve()), "model": gate_v["judge"]["models"],
                             "a_ctrl": gate_v["a_ctrl"],
                             "a_ctrl_ci95_pole_bootstrap": bootstrap_mean(list(parts_v.values())),
                             "n_poles": gate_v["n_poles"], "f_ctrl": gate_v["f_ctrl"], "hard_ctrl": gate_v["hard_ctrl"]},
               "paired_with_validated": {"lines": len(paired),
                                         "same_answer": sum(x["answer"] == y["answer"] for x, y in paired) / len(paired),
                                         "control_random_lines": len(ctrl_rand),
                                         "control_random_same_answer": sum(x["answer"] == y["answer"] for x, y in ctrl_rand) / len(ctrl_rand),
                                         "accuracy_all_lines_new": sum(x["correct"] for x, _ in paired) / len(paired),
                                         "accuracy_all_lines_validated": sum(y["correct"] for _, y in paired) / len(paired)},
               "judgments": len(jn), "declined_lines": sum(bool(j.get("declined")) for j in jn),
               "usage": usage, "samples": str(out / "samples.json"),
               "inputs": {"judge_gate.json": sha256(Path(a.new) / "verdict" / "judge_gate.json"),
                          "judgments.jsonl": sha256(new / "judgments.jsonl"),
                          "validated judgments.jsonl": sha256(val / "judgments.jsonl")}}
    write_new(out / "metrics.json", metrics)
    print(json.dumps({k: metrics[k] for k in ("model", "a_ctrl", "a_ctrl_ci95_pole_bootstrap", "n_poles", "gate")}
                     | {"output_tokens_per_call": usage["output_tokens_per_call"],
                        "cache_read_fraction": usage["cache_read_fraction"], "dollars": usage["dollars"]}))


def twin_agreement(js: dict[str, dict]) -> tuple[int, int]:
    """Same-correctness pairs between the two judge samples of one (cluster, control, decoy_type, draw): same
    records, shown order drawn per sample. Pairs with a declined line are left out."""
    by: dict[tuple, dict] = {}
    for j in js.values():
        key = (j["cluster"], j["control"], j["decoy_type"], j["draw"])
        if j["sample"] in by.setdefault(key, {}):
            raise ValueError(f"{key}: sample {j['sample']} twice")
        by[key][j["sample"]] = j["correct"]
    if len(by) != len(js) // 2:
        raise ValueError(f"{len(by)} twin groups for {len(js)} lines")
    pairs = [(v[0], v[1]) for v in by.values() if None not in (v.get(0), v.get(1))]
    return sum(a == b for a, b in pairs), len(pairs)


def cmd_paired(a) -> None:
    """Line-by-line correctness agreement with the validated judge, beside the within-run twin agreement of each
    run (the reference for "same serving, sampled again") -> ROOT/verdict/paired_reference.json."""
    new, val = Path(a.new) / "explain", Path(a.validated) / "explain"
    jn = {j["id"]: j for j in rd(new / "judgments.jsonl")}
    jv = {j["id"]: j for j in rd(val / "judgments.jsonl")}
    both = [i for i in jn if jn[i]["correct"] is not None and jv[i]["correct"] is not None]
    k = sum(jn[i]["correct"] == jv[i]["correct"] for i in both)
    rate = lambda k, n: {"k": k, "n": n, "rate": k / n, "ci95_wilson": wilson(k, n)}   # noqa: E731
    out = {"created_utc": utc_now(), "quantity": "share of pairs with the same correctness",
           "new_vs_validated_same_line": rate(k, len(both)),
           "reference_validated_twins_s0_vs_s1": rate(*twin_agreement(jv)),
           "reference_new_twins_s0_vs_s1": rate(*twin_agreement(jn)),
           "inputs": {"new judgments.jsonl": sha256(new / "judgments.jsonl"),
                      "validated judgments.jsonl": sha256(val / "judgments.jsonl")}}
    write_new(Path(a.new) / "verdict" / "paired_reference.json", out)
    print(json.dumps({x: (v["k"], v["n"], round(v["rate"], 3)) for x, v in out.items() if isinstance(v, dict) and "k" in v}))


# --- clusterer ----------------------------------------------------------------------------------

def partition(clusters: list[dict]) -> tuple[frozenset, frozenset]:
    """(non-echo clusters as a set of rank sets, echo ranks): cluster numbers and names ignored."""
    return (frozenset(frozenset(c["exemplar_ranks"]) for c in clusters if not c["echo"]),
            frozenset(r for c in clusters if c["echo"] for r in c["exemplar_ranks"]))


def majority_share(xs: list[dict], ys: list[dict]) -> tuple[int, int]:
    """Non-echo clusters of xs present in ys under the verdict's rule (one ys cluster holds more than half of its
    exemplars, neurons_verdict.majority_matched): (matched, total)."""
    others = [set(c["exemplar_ranks"]) for c in ys if not c["echo"]]
    mine = [set(c["exemplar_ranks"]) for c in xs if not c["echo"]]
    return sum(any(2 * len(m & o) > len(m) for o in others) for m in mine), len(mine)


def compare(pairs: list[tuple[list, list]]) -> dict:
    exact = sum(partition(x) == partition(y) for x, y in pairs)
    m = [(sum(not c["echo"] for c in x), sum(not c["echo"] for c in y)) for x, y in pairs]
    fwd = [majority_share(x, y) for x, y in pairs]
    back = [majority_share(y, x) for x, y in pairs]
    return {"n": len(pairs), "exact_partition_match": exact / len(pairs), "exact_ci95_wilson": wilson(exact, len(pairs)),
            "B4_m_within_1": sum(abs(p - q) <= 1 for p, q in m) / len(pairs),
            "B4_ci95_wilson": wilson(sum(abs(p - q) <= 1 for p, q in m), len(pairs)),
            "majority_matched_first_in_second": sum(k for k, _ in fwd) / sum(t for _, t in fwd),
            "majority_matched_second_in_first": sum(k for k, _ in back) / sum(t for _, t in back),
            "median_m_first": sorted(p for p, _ in m)[len(m) // 2], "median_m_second": sorted(q for _, q in m)[len(m) // 2]}


def clusters(explain: Path) -> dict[tuple[str, int], list]:
    return {(r["pole"], r["sample"]): r["clusters"] for r in rd(explain / "clusters.jsonl") if "declined" not in r}


def cmd_clusterer(a) -> None:
    new, val = Path(a.new) / "explain", Path(a.validated) / "explain"
    cn, cv = clusters(new), clusters(val)
    keys = sorted(set(cn) & set(cv))
    poles = sorted({p for p, _ in keys if (p, 0) in cn and (p, 1) in cn and (p, 0) in cv and (p, 1) in cv})
    batches = ["w4c-clusterer-s0", "w4c-clusterer-s1"]
    rej = {d: sum(len(rd(p)) for p in (d / "responses").glob("w4c-clusterer-s?.rejected.jsonl")) for d in (new, val)}
    first_try = [k for k in keys if partition(cn[k]) == partition(cv[k])]
    b4_fail = [k for k in keys if abs(sum(not c["echo"] for c in cn[k]) - sum(not c["echo"] for c in cv[k])) > 1]
    write_new(Path(a.new) / "verdict" / "samples.json", {
        "B4_holds": next({"key": k, "new": cn[k], "validated": cv[k]} for k in keys if k not in b4_fail),
        "B4_fails": {"key": b4_fail[0], "new": cn[b4_fail[0]], "validated": cv[b4_fail[0]]} if b4_fail else None,
        "exact_match_example": first_try[0] if first_try else None})
    metrics = {"created_utc": utc_now(), "requests_compared": len(keys),
               "excluded": {"new_declined": sorted(set(cv) - set(cn)), "validated_declined": sorted(set(cn) - set(cv))},
               "new_vs_validated_same_request": compare([(cn[k], cv[k]) for k in keys]),
               "reference_validated_s0_vs_s1": compare([(cv[(p, 0)], cv[(p, 1)]) for p in poles]),
               "reference_new_s0_vs_s1": compare([(cn[(p, 0)], cn[(p, 1)]) for p in poles]),
               "rejected_answers": {"new": rej[new], "validated": rej[val]},
               "answers_kept": {"new": len(cn), "validated": len(cv)},
               "usage": usage_summary(new, batches),
               "usage_by_batch": {b: usage_summary(new, [b]) for b in batches},
               "inputs": {"new clusters.jsonl": sha256(new / "clusters.jsonl"),
                          "validated clusters.jsonl": sha256(val / "clusters.jsonl"),
                          "validated dir": str(val.resolve())}}
    write_new(Path(a.new) / "verdict" / "metrics.json", metrics)
    print(json.dumps({k: metrics[k] for k in ("requests_compared", "new_vs_validated_same_request",
                                              "reference_validated_s0_vs_s1", "rejected_answers")}, indent=1))


# --- Haiku agreement ----------------------------------------------------------------------------

def cmd_agree(a) -> None:
    new, val = Path(a.new) / "explain", Path(a.validated)
    reqs = rd(new / "requests" / f"{a.batch}.jsonl")
    src = json.loads((new / "requests" / f"{a.batch}.source.json").read_text())
    ans_n = {r["id"]: json.loads(r["text"])["answer"] for r in rd(new / "responses" / f"{a.batch}.jsonl")}
    vfile = val / "responses" / Path(src["source"]).name
    ans_v = {r["id"]: json.loads(r["text"])["answer"] for r in rd(vfile)}
    plans = {p["id"]: p for p in rd(val / "plans" / "w4j-judge.jsonl")}
    both = [r["id"] for r in reqs if r["id"] in ans_n and r["id"] in ans_v]
    k = sum(ans_n[i] == ans_v[i] for i in both)
    planned = [i for i in both if i in plans]
    truth = {i: "A" if plans[i]["shown_order"][0] == "true" else "B" for i in planned}
    agree_id = next(i for i in both if ans_n[i] == ans_v[i])
    disagree_id = next((i for i in both if ans_n[i] != ans_v[i]), None)
    by_id = {r["id"]: r for r in reqs}
    resp_n = {r["id"]: r for r in rd(new / "responses" / f"{a.batch}.jsonl")}
    resp_v = {r["id"]: r for r in rd(vfile)}

    def sample(i):
        return None if i is None else {"request": {x: by_id[i][x] for x in ("id", "model", "system", "user")},
                                       "new": resp_n[i], "validated": resp_v[i], "plan": plans.get(i),
                                       "probability": "not available (no token probabilities from either backend)"}
    write_new(Path(a.new) / "verdict" / "samples.json", {"agree": sample(agree_id), "disagree": sample(disagree_id)})
    metrics = {"created_utc": utc_now(), "slice": src, "validated_answers": str(vfile.resolve()),
               "validated_answers_sha256": sha256(vfile),
               "lines": len(reqs), "answered_by_both": len(both), "agree": k, "agreement": k / len(both),
               "agreement_ci95_wilson": wilson(k, len(both)),
               "context_accuracy_on_planned_lines": {"n": len(planned),
                                                     "new": sum(ans_n[i] == truth[i] for i in planned) / len(planned),
                                                     "validated": sum(ans_v[i] == truth[i] for i in planned) / len(planned)},
               "usage": usage_summary(new, [a.batch])}
    write_new(Path(a.new) / "verdict" / "metrics.json", metrics)
    print(json.dumps({x: metrics[x] for x in ("lines", "answered_by_both", "agreement", "agreement_ci95_wilson")}))


def main() -> None:
    ap = argparse.ArgumentParser(prog="analyze")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive")
    for k in ("--src", "--lines", "--model", "--out", "--batch"):
        d.add_argument(k, required=True)
    u = sub.add_parser("usage")
    u.add_argument("--explain", required=True)
    u.add_argument("--batches", required=True)
    for name in ("gate", "paired", "clusterer"):
        p = sub.add_parser(name)
        p.add_argument("--new", required=True)
        p.add_argument("--validated", required=True)
    g = sub.add_parser("agree")
    for k in ("--new", "--batch", "--validated"):
        g.add_argument(k, required=True)
    a = ap.parse_args()
    {"derive": cmd_derive, "usage": cmd_usage, "gate": cmd_gate, "paired": cmd_paired, "clusterer": cmd_clusterer,
     "agree": cmd_agree}[a.cmd](a)


if __name__ == "__main__":
    main()
