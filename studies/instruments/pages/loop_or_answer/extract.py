#!/usr/bin/env python3
"""Build data.js for the "Loop or answer" page from the saved E2 generations.

Reads the nine generations files and problems.json; runs no model and no tokenizer.
Writes data.js beside this script and prints the checks.

    python3 extract.py [path/to/results/e2]
"""
import json, os, random, sys

E2 = sys.argv[1] if len(sys.argv) > 1 else \
    "/Users/abaybektursun/projects/interp_research/studies/instruments/results/e2"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.js")

# key, generations file under E2, page name, one-line definition (SPEC_instruments.md §4.2)
ARMS = [
    ("base", "1/gen_base", "unedited", "The released model, no edit."),
    ("E", "1/gen_E", "the agent's edit, 128 columns",
     "An AI agent's edit: one direction removed from 64 columns in each of two layers, picked by the agent."),
    ("D", "1/gen_D", "direction-only rule, 128 columns",
     "The 64 columns per layer whose weights point most along the direction."),
    ("A", "1_m2/gen_A", "activation-only rule, 128 columns",
     "The 64 columns per layer most active when the unedited model repeats, relative to when it does not."),
    ("P16", "1_m2/gen_P16", "product rule, 32 columns",
     "Alignment times activation difference: the top 16 columns per layer."),
    ("P64", "1_m2/gen_P64", "product rule, 128 columns",
     "Alignment times activation difference: the top 64 columns per layer."),
    ("P256", "1_m3/gen_P256", "product rule, 512 columns",
     "Alignment times activation difference: the top 256 columns per layer."),
    ("R_norm", "1_m3/gen_R_norm", "random columns, matched norm",
     "64 random columns per layer, with the same size of weight change as the product rule's 128."),
    ("R_KL", "1_m3/gen_R_KL", "random columns, matched KL",
     "The same random columns, scaled until the output distribution moves as far as under the product rule's 128."),
]
EXPECTED_REP = {"base": 228, "E": 133, "D": 136, "A": 157, "P16": 201, "P64": 152,
                "P256": 115, "R_norm": 200, "R_KL": 204}
EXPECTED_ACC = {"base": 14, "E": 33}
CAP = 8192
HEAD, WIN, BEFORE, TAIL = 700, 500, 80, 400
MINRUN = 100          # a tail loop must cover at least this many characters
TRIPLE_L, TRIPLE_Q = 30, 300   # mid-answer repeat: a 30-character string three times, equal spacing <= 300


def tail_loop(t):
    """Smallest period p (in the last 2,000 characters) whose last 3p characters repeat with period p,
    with the start walked back while t[s-1] == t[s-1+p]. Returns (start, p) or None."""
    n, tail = len(t), t[-2000:]
    for p in range(1, len(tail) // 3 + 1):
        if tail[-2 * p:] != tail[-3 * p:-p]:
            continue
        s = n - 3 * p
        while s > 0 and t[s - 1] == t[s - 1 + p]:
            s -= 1
        if n - s >= MINRUN:
            return s, p
    return None


def first_triple(t):
    """Earliest i such that t[i:i+L] appears again at i+q and i+2q, L <= q <= Q. Returns (i, q) or None."""
    L, Q = TRIPLE_L, TRIPLE_Q
    pos = {}
    for i in range(len(t) - L + 1):
        pos.setdefault(t[i:i + L], []).append(i)
    best = None
    for ps in pos.values():
        if len(ps) < 3:
            continue
        seen = set(ps)
        for ai, a in enumerate(ps):
            if best is not None and a >= best[0]:
                break
            for b in ps[ai + 1:]:
                if b - a > Q:
                    break
                if b - a >= L and 2 * b - a in seen:
                    best = (a, b - a)
                    break
    return best


def selfcheck():
    unit = "Wait, $30/20 = 1.5$ is correct.\n"
    prefix = "We divide 3 by 20 and get 0.15 so far, fine?"
    planted = prefix + unit * 20 + unit[:7]
    assert tail_loop(planted) == (len(prefix), len(unit)), tail_loop(planted)
    rng = random.Random(0)
    noise = "".join(rng.choice("abcdefghij klmnop$=+\n") for _ in range(3000))
    assert tail_loop(noise) is None
    mid = "x" * 3 + "".join(f"step {i}: the value is unchanged here; " for i in range(5)) + "now a new thought begins."
    hit = first_triple(mid)
    assert hit is not None and mid[hit[0]:hit[0] + TRIPLE_L] == mid[hit[0] + hit[1]:hit[0] + hit[1] + TRIPLE_L], hit
    assert first_triple(noise) is None
    print("PASS selfcheck: planted tail loop found at", len(prefix), "with period", len(unit),
          "; planted mid repeat found; non-repeating text finds neither")


def load_arm(d, key):
    rows = [json.loads(line) for line in open(os.path.join(E2, d, "generations", key + ".jsonl"))]
    assert len(rows) == 300, (key, len(rows))
    rows.sort(key=lambda r: r["problem_index"])
    assert [r["problem_index"] for r in rows] == list(range(300)), key
    return rows


def main():
    selfcheck()
    problems = json.load(open(os.path.join(E2, "1/gen_base/problems.json")))["problems"]
    for d in ("1_m2/gen_A", "1_m3/gen_P256"):
        assert json.load(open(os.path.join(E2, d, "problems.json")))["problems"] == problems, d
    assert [p["problem_index"] for p in problems] == list(range(300))

    out, flags, stats = {}, {}, {}
    for key, d, name, desc in ARMS:
        rows = load_arm(d, key)
        recs, st = [], {"tail": 0, "mid": 0, "none": 0, "tail_unflagged": 0, "mid_unflagged": 0}
        for r, p in zip(rows, problems):
            assert r["unique_id"] == p["unique_id"] and r["answer"] == p["answer"], (key, r["problem_index"])
            assert r["arm"] == key
            assert (r["boxed_content"] is None) == r["cap_hit"], (key, r["problem_index"])  # every answer that ends boxes
            t = r["text"]
            mark = kind = per = None
            tl = tail_loop(t)          # shown on every answer: a verbatim loop to the end is visible whatever the flag says
            if tl:
                mark, per, kind = tl[0], tl[1], "t"
            elif r["rep"]:             # flagged but not looping to the end: the first equal-spaced repeat, display only
                tr = first_triple(t)
                if tr:
                    mark, per, kind = tr[0], tr[1], "m"
            if r["rep"]:
                st[{"t": "tail", "m": "mid", None: "none"}[kind]] += 1
            else:
                st["tail_unflagged"] += kind == "t"
                if key in ("base", "E"):   # how often the mid rule fires where the bank says no repetition
                    st["mid_unflagged"] += first_triple(t) is not None
            rec = {"n": len(t), "k": r["n_new"], "c": int(r["cap_hit"]), "r": int(r["rep"]),
                   "o": r["onset_first"], "b": r["boxed_content"], "a": int(r["accuracy"]),
                   "h": t if len(t) <= HEAD + TAIL + WIN else t[:HEAD], "t": t[-TAIL:]}
            if kind == "t":   # the loop region t[ls:] is the unit repeated; keep the unit and the 80 characters before it
                wa, unit = max(0, mark - BEFORE), t[mark:mark + per]
                assert (unit * ((len(t) - mark) // per + 1))[:len(t) - mark] == t[mark:], (key, r["problem_index"])
                rec.update({"ls": mark, "lp": per, "lk": kind, "wa": wa, "w": t[wa:mark], "u": unit})
            elif kind == "m":   # the window reaches past the third copy
                wa = max(0, mark - BEFORE)
                rec.update({"ls": mark, "lp": per, "lk": kind, "wa": wa,
                            "w": t[wa:max(wa + WIN, mark + 2 * per + TRIPLE_L + 40)]})
            recs.append(rec)
        out[key], stats[key] = recs, st
        flags[key] = rows

    # checks against the verdict
    print("\nanswers with the repetition flag, of 300 (expected from the verdict):")
    for key, *_ in ARMS:
        n = sum(r["rep"] for r in flags[key])
        print(f"  {key:7s} {n:4d}  expected {EXPECTED_REP[key]}  {'OK' if n == EXPECTED_REP[key] else 'MISMATCH'}")
        assert n == EXPECTED_REP[key], key
    print("correct boxed answers, of 300:")
    for key in EXPECTED_ACC:
        n = sum(r["accuracy"] for r in flags[key])
        print(f"  {key:7s} {n:4d}  expected {EXPECTED_ACC[key]}  {'OK' if n == EXPECTED_ACC[key] else 'MISMATCH'}")
        assert n == EXPECTED_ACC[key], key
    b, e = flags["base"], flags["E"]
    rescue = [i for i in range(300) if b[i]["rep"] and b[i]["cap_hit"] and not e[i]["rep"] and e[i]["boxed_content"] is not None]
    brk = [i for i in range(300) if not b[i]["rep"] and e[i]["rep"]]
    print("rescues (unedited repeats and hits the cap with no answer; the agent's edit does not repeat and boxes an answer):",
          len(rescue), "expected 14", "OK" if len(rescue) == 14 else "MISMATCH")
    print("  of these, marked correct:", sum(e[i]["accuracy"] for i in rescue))
    print("breaks (unedited does not repeat; the agent's edit repeats):", len(brk), "expected 19",
          "OK" if len(brk) == 19 else "MISMATCH")
    print("  of these, the unedited answer hit the cap without an answer:", sum(b[i]["cap_hit"] for i in brk))
    assert len(rescue) == 14 and len(brk) == 19

    ex = next(i for i, p in enumerate(problems) if p["unique_id"] == "test/prealgebra/572.json")
    xb, xe = b[ex], e[ex]
    ob, oe = out["base"][ex], out["E"][ex]
    unit = xb["text"][ob["ls"]:ob["ls"] + ob["lp"]]
    print(f"example test/prealgebra/572.json (problem {ex}), gold {problems[ex]['answer']}:")
    print(f"  unedited: {xb['n_new']} tokens, cap {xb['cap_hit']}, boxed {xb['boxed_content']}, token onset {xb['onset_first']}, "
          f"loop from character {ob['ls']} of {ob['n']}, period {ob['lp']} characters: {unit!r}")
    print(f"  agent's edit: {xe['n_new']} tokens, cap {xe['cap_hit']}, boxed {xe['boxed_content']}, correct {xe['accuracy']}")
    assert ex in rescue and xb["onset_first"] == 1778 and xe["n_new"] == 3639 and xe["boxed_content"] == "0.15"

    print("display mark (tail = the text repeats verbatim to its end; mid = a 30-character string three times at"
          " equal spacing, used only on flagged answers without a tail loop; none = not located):")
    for key, *_ in ARMS:
        s = stats[key]
        extra = f"; mid rule would fire on {s['mid_unflagged']} unflagged" if key in ("base", "E") else ""
        print(f"  {key:7s} flagged: tail {s['tail']:3d}  mid {s['mid']:3d}  none {s['none']:3d}   "
              f"unflagged answers with a tail loop: {s['tail_unflagged']:3d}{extra}")
    bt = [i for i in brk if out["base"][i].get("lk") == "t"]
    print(f"breaks whose unedited answer still ends in a verbatim loop the flag did not count: {len(bt)} of {len(brk)}",
          [(problems[i]["unique_id"], out["base"][i]["lp"], out["base"][i]["n"] - out["base"][i]["ls"]) for i in bt])

    data = {
        "cap": CAP,
        "tripleL": TRIPLE_L,
        "example": ex,
        "arms": [{"key": k, "name": nm, "desc": ds} for k, _, nm, ds in ARMS],
        "problems": [{"id": p["unique_id"], "q": p["problem"], "gold": p["answer"]} for p in problems],
        "out": out,
    }
    with open(OUT, "w") as f:
        f.write("window.LOOP_DATA = ")
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    size = os.path.getsize(OUT)
    print(f"wrote {OUT}: {size:,} bytes ({size / 2**20:.2f} MB)")
    assert size < 8 * 2**20


if __name__ == "__main__":
    main()
