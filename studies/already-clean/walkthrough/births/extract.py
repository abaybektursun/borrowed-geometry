"""Build data.js for the picture "When a neuron's groups are born".

Reads saved files only: the verdict's per-group record (w5/verdict/samples/q2_clusters.jsonl, one line per group,
read without its judgments), the verdict's metrics.json (q2.births, q2.p_u, q2.status_counts, q2.birth_order), and
the 16 saved training points of the W3 harvest (poles/exemplar_a.npz and samples/contexts.jsonl in each). Writes
data.js next to this file, prints the checks, and rewrites the checks block of README.md with them.

    python3 extract.py
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# The local copy on the laptop; README.md names the S3 source of each.
BANK = Path("/Users/abaybektursun/projects/interp_research_banks/neurons")
GROUPS = BANK / "w5/verdict/samples/q2_clusters.jsonl"
VERDICT = BANK / "w5/verdict/metrics.json"
HARVEST = BANK / "w3/grid"

MODEL = "OLMo-3 7B"
FINAL_STEP = 1413814
T_FIRST_TRAINED = 1          # SPEC_D1 §2.4: a birth at T_1 has only random init before it
# The neurons the picker names, in this order: id, the label the viewer sees, where the write-up names it.
NAMED = [
    ("L03N6372+", "the lithium neuron", "walkthrough lines 663-664; A_training_dynamics.md §2"),
    ("L03N7155+", "the got neuron", "walkthrough line 659; VISUALS_PLAN.md P6; A_training_dynamics.md §5"),
    ("L04N3936-", "the system neuron", "walkthrough line 659; A_training_dynamics.md §5"),
    ("L01N10284-", "the React neuron", "../judge NAMED; B_clutter.md Story 3; E_skeptic.md §3.4"),
    ("L06N7759+", "the laughter neuron", "../judge NAMED; B_clutter.md Story 4; E_skeptic.md §3.4"),
    ("L23N809-", "the Gul neuron", "../judge NAMED; A_training_dynamics.md §9"),
    ("L31N10276-", "the G neuron", "../judge NAMED; B_clutter.md Story 9"),
]
N_RANDOM, SEED = 33, 0
# From the write-up; printed beside what this run computes.
EXPECTED_GOT_STEPS = [5000, 20000, 35000, 100000]      # A_training_dynamics.md §5, VISUALS_PLAN.md P6
EXPECTED_DROP_AFTER_BIRTH = 44                          # E_skeptic.md §3.2
BEFORE_CHARS, AFTER_CHARS = 64, 28
MAX_BYTES = 2_000_000
CHECKS_START, CHECKS_END = "<!-- checks:start -->", "<!-- checks:end -->"


def birth(present):
    """SPEC_D1 §2.4, a port of birth() in infra/pg/neurons_verdict.py: the first point at which the group is present
    and still present at the next point; presence at the last point alone is a birth there."""
    for t, p in enumerate(present):
        if p and (t == len(present) - 1 or present[t + 1]):
            return t
    return None


def late(births):
    """Late-born: born after the neuron's earliest-born group (neurons_verdict.py late_flags); none if none is born."""
    defined = [b for b in births if b is not None]
    return [bool(defined) and b is not None and b > min(defined) for b in births]


def step_dirs(harvest):
    found = {}
    for sub in ("1", "1b"):
        for d in sorted((harvest / sub / "out").iterdir()):
            m = re.fullmatch(r"(t\d\d)_step(\d+)", d.name)
            if m:
                assert m[1] not in found, f"{m[1]} appears twice: {found[m[1]]} and {d}"
                found[m[1]] = (int(m[2]), d)
    names = [f"t{i:02d}" for i in range(16)]
    assert sorted(found) == names, f"expected t00..t15, found {sorted(found)}"
    return [found[t] for t in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=Path, default=GROUPS)
    ap.add_argument("--verdict", type=Path, default=VERDICT)
    ap.add_argument("--harvest", type=Path, default=HARVEST)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    q2 = json.loads(a.verdict.read_text())["q2"]
    grid_steps = [int(p.rsplit("_step", 1)[1]) for p in q2["inputs"]["grid"]]
    dirs = step_dirs(a.harvest)
    steps = [s for s, _ in dirs]
    n_scored = set()
    for _, d in dirs:
        m = json.loads((d / "metrics.json").read_text())
        assert m["complete"] is True, f"{d} metrics.json complete = {m['complete']}"
        n_scored.add(m["n_tokens_scored"])
    assert len(n_scored) == 1, f"n_tokens_scored differs across points: {n_scored}"
    n_scored = n_scored.pop()
    assert steps == grid_steps and steps[-1] == FINAL_STEP, (steps, grid_steps)
    NT = len(steps)

    # the per-group record, without the judge's calls
    rows = []
    with a.groups.open() as f:
        for s in f:
            r = json.loads(s)
            r.pop("judgments")
            rows.append(r)
    groups = [r for r in rows if not r["echo"]]
    by_pole = {}
    for r in groups:
        by_pole.setdefault(r["pole"], []).append(r)
    assert all(len(r["present_pct"]) == NT == len(r["med"]) for r in groups)

    # 1. presence recomputed from the activations: at each point, the median over the group's contexts of the
    #    activation in the neuron's own direction (clipped at 0), against the neuron's 99.9th percentile there.
    #    Rows of exemplar_a.npz follow the lines of contexts.jsonl (checked at the last point against the top-50 a).
    A, Q = [], []
    order = None
    for step, d in dirs:
        ctx = [json.loads(s) for s in (d / "samples/contexts.jsonl").read_text().splitlines() if s.strip()]
        poles_here = [c["pole"] for c in ctx]
        assert order is None or poles_here == order, f"{d}: pole order differs"
        order = poles_here
        A.append(np.load(d / "poles/exemplar_a.npz")["a"].astype(float))
        Q.append({c["pole"]: c["q999"] for c in ctx})
        if step == FINAL_STEP:
            final_ctx = {c["pole"]: c for c in ctx}
            for i, c in enumerate(ctx):
                for e in c["topk"]:
                    assert np.isclose(A[-1][i, e["rank"]], e["a"], rtol=1e-5), (c["pole"], e["rank"])
    A = np.stack(A)                                             # [T, 640, 50]
    row = {p: i for i, p in enumerate(order)}
    assert set(by_pole) <= set(row), "a neuron of the record is not in the harvest"

    def recompute(q_of_t):
        cells_same, med_err = 0, 0.0
        for r in groups:
            sgn = 1.0 if r["pole"].endswith("+") else -1.0
            med = np.median(np.maximum(sgn * A[:, row[r["pole"]], r["ranks"]], 0.0), axis=1)
            q = np.array([Q[q_of_t(t)][r["pole"]] for t in range(NT)])
            pres = (med > 0) & (med >= q)
            cells_same += int((pres == np.array(r["present_pct"])).sum())
            med_err = max(med_err, float(np.max(np.abs(med - np.array(r["med"])) / np.maximum(np.abs(med), 1e-30))))
        return cells_same, med_err
    n_cells = len(groups) * NT
    same, med_err = recompute(lambda t: t)
    same_wrong, _ = recompute(lambda t: (t + 1) % NT)            # the registered failing input: the next point's line

    # 2. births from the record's presence, and the late-born count
    births = {r["cluster"]: birth(r["present_pct"]) for r in groups}
    births_same = sum(births[r["cluster"]] == r["birth_pct"] for r in groups)
    counts = [sum(b == t for b in births.values()) for t in range(NT)]
    rec = [x + y for x, y in zip(q2["births"]["main"]["counts"], q2["births"]["non_main"]["counts"])]
    never = sum(b is None for b in births.values())
    late_pct, in_test = 0, 0
    for p, rs in by_pole.items():
        lp = late([births[r["cluster"]] for r in rs])
        lr = late([birth(r["present_raw"]) for r in rs])
        for r, x, y in zip(rs, lp, lr):
            late_pct += x
            in_test += x and y and r["matched"] and births[r["cluster"]] != T_FIRST_TRAINED
    status = Counter(r["status"] for r in groups)
    before_birth = sum(any(r["present_pct"][:births[r["cluster"]]]) for r in groups)
    drop_after = sum(not all(r["present_pct"][births[r["cluster"]]:]) for r in groups)
    # birth order (§6.4), as a check on the reading of births and of the strongest group
    order_hits = [min(births[r["cluster"]] for r in rs) == births[next(r["cluster"] for r in rs if r["is_main"])]
                  for rs in by_pole.values() if len(rs) >= 2]
    b_obs = sum(order_hits) / len(order_hits)

    say(f"Computed by `python3 extract.py` from `{a.groups}`, `{a.verdict}` and the 16 points under `{a.harvest}`.")
    say()
    say("| check | computed | expected |")
    say("|---|---:|---:|")
    say(f"| lines in q2_clusters.jsonl | {len(rows):,} | 2,465 |")
    say(f"| echo groups (left out) | {len(rows) - len(groups)} | {q2['echo_clusters']} (q2.echo_clusters) |")
    say(f"| groups | {len(groups):,} | {q2['n_clusters']:,} (q2.n_clusters) |")
    say(f"| neurons | {len(by_pole)} | {q2['n_poles']} (q2.n_poles) |")
    say(f"| presence cells recomputed from exemplar_a.npz and each point's q999 that equal the record | "
        f"{same:,} of {n_cells:,} | {n_cells:,} |")
    say(f"| largest relative difference, recomputed median against the record's `med` | {med_err:.1e} | below 1e-6 |")
    say(f"| the same with each point given the next point's q999 (must fail) | {same_wrong:,} of {n_cells:,} | "
        f"fewer than {n_cells:,} |")
    say(f"| births recomputed from presence that equal the record's birth point | {births_same:,} of {len(groups):,} | "
        f"{len(groups):,} |")
    say(f"| groups never born | {never} | {q2['births']['main']['never_born'] + q2['births']['non_main']['never_born']} "
        f"(q2.births) |")
    say(f"| late-born groups (born after the neuron's first-born group) | {late_pct:,} | |")
    say(f"| late-born groups in the test (both readings agree, matched in the second sorting, not born at step 1,000) | "
        f"{in_test:,} | {q2['p_u']['n_clusters']:,} (q2.p_u.n_clusters); status late_primary {status['late_primary']:,} |")
    say(f"| groups present at an earlier point that was not followed by presence (before birth) | {before_birth} | |")
    say(f"| groups absent at some point after their birth | {drop_after} | {EXPECTED_DROP_AFTER_BIRTH} (E_skeptic.md §3.2) |")
    say(f"| b, neurons with 2+ groups whose strongest group is among the first born | "
        f"{sum(order_hits)} of {len(order_hits)} = {b_obs:.4f} | {q2['birth_order']['b']:.4f} of "
        f"{q2['birth_order']['n_poles']} (q2.birth_order.b; permutation 97.5th percentile "
        f"{q2['birth_order']['null_97_5']:.3f}) |")
    say()
    say("Groups born at each training point, all 600 neurons:")
    say()
    say("| point | " + " | ".join(f"T{t}" for t in range(NT)) + " |")
    say("|---|" + "---:|" * NT)
    say("| step | " + " | ".join(f"{s:,}" for s in steps) + " |")
    say("| recomputed | " + " | ".join(str(x) for x in counts) + " |")
    say("| q2.births, main + non_main | " + " | ".join(str(x) for x in rec) + " |")
    say()

    # 3. the neurons in the picker: the named ones, then a seed-0 draw from the rest of the 600
    named = [p for p, _, _ in NAMED]
    assert all(p in by_pole for p in named), [p for p in named if p not in by_pole]
    pool = sorted(set(by_pole) - set(named))
    drawn = random.Random(SEED).sample(pool, N_RANDOM)

    def example(pole, ranks):
        """The group's strongest context at the end of training, cut to BEFORE_CHARS and AFTER_CHARS."""
        e = next(e for e in final_ctx[pole]["topk"] if e["rank"] == min(ranks))
        return [e["before"][-BEFORE_CHARS:], e["token"], e["after"][:AFTER_CHARS]]

    def neuron(pole, kind, label):
        rs = sorted(by_pole[pole], key=lambda r: (births[r["cluster"]], -len(r["ranks"]), r["c"]))
        return {"pole": pole, "kind": kind, "label": label,
                "groups": [[r["name"], len(r["ranks"]), births[r["cluster"]],
                            "".join("1" if x else "0" for x in r["present_pct"]), example(pole, r["ranks"])]
                           for r in rs]}

    neurons = [neuron(p, "named", lab) for p, lab, _ in NAMED] + [neuron(p, "random", None) for p in drawn]

    li = neurons[0]
    say(f"The lithium neuron, {li['pole']}: {len(li['groups'])} groups (present: 1, by point T0 to T15).")
    say()
    say("| group | contexts | born at | step | present |")
    say("|---|---:|---:|---:|---|")
    for name, n, b, pres, _ in li["groups"]:
        say(f"| {name} | {n} | T{b} | {steps[b]:,} | `{pres}` |")
    say()
    got = neurons[1]
    got_steps = sorted(steps[g[2]] for g in got["groups"])
    say(f"The got neuron, {got['pole']}: groups born at steps {', '.join(f'{s:,}' for s in got_steps)}; expected "
        f"{', '.join(f'{s:,}' for s in EXPECTED_GOT_STEPS)} (A_training_dynamics.md §5).")
    say()
    say(f"The picker holds the {len(NAMED)} named neurons in `extract.py` and {N_RANDOM} drawn by "
        f"`random.Random({SEED}).sample(pool, {N_RANDOM})` from the other {len(pool)} neurons (ids sorted as strings): "
        + ", ".join(drawn) + ".")
    say()

    differ = []
    check = lambda ok, what: differ.append(what) if not ok else None
    check(len(rows) == 2465, "lines")
    check(len(rows) - len(groups) == q2["echo_clusters"], "echo")
    check(len(groups) == q2["n_clusters"] and len(by_pole) == q2["n_poles"], "groups or neurons")
    check(same == n_cells, "presence recomputed")
    check(med_err < 1e-6, "median recomputed")
    check(same_wrong < n_cells, "the wrong point's q999 did not fail")
    check(births_same == len(groups), "births recomputed")
    check(counts == rec, "births per point")
    check(in_test == q2["p_u"]["n_clusters"] == status["late_primary"], "late-born in the test")
    check(drop_after == EXPECTED_DROP_AFTER_BIRTH, "drops after birth")
    check(abs(b_obs - q2["birth_order"]["b"]) < 1e-12 and len(order_hits) == q2["birth_order"]["n_poles"], "b")
    check(got_steps == EXPECTED_GOT_STEPS, "got births")
    say("Every expected number above matches, and the wrong point's line fails." if not differ
        else "These differ from the expected numbers: " + "; ".join(differ) + ".")
    say()

    data = {"model": MODEL, "n_tokens_scored": n_scored, "steps": [{"t": t, "step": s, "pct": round(100 * s / FINAL_STEP, 4)}
                                      for t, s in enumerate(steps)],
            "population": {"births": rec, "n_groups": len(groups), "n_neurons": len(by_pole)},
            "neurons": neurons}
    out = a.out / "data.js"
    out.write_text("window.BIRTHS_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    size = out.stat().st_size
    assert size < MAX_BYTES, f"{out} is {size:,} bytes"
    say(f"Wrote `data.js`: {size:,} bytes, {len(neurons)} neurons, {sum(len(n['groups']) for n in neurons)} groups; "
        f"sha256 `{hashlib.sha256(out.read_bytes()).hexdigest()}`.")
    assert not differ, differ

    readme = a.out / "README.md"
    txt = readme.read_text()
    assert txt.count(CHECKS_START) == 1 and txt.count(CHECKS_END) == 1, f"{readme} lacks the checks markers"
    head, rest = txt.split(CHECKS_START)
    readme.write_text(head + CHECKS_START + "\n" + "\n".join(lines) + "\n" + CHECKS_END + rest.split(CHECKS_END)[1])
    print(f"\nrewrote the checks block of {readme}")


if __name__ == "__main__":
    main()
