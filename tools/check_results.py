"""Check every referenced number in a RESULTS file against the artifact it names.

A reference is an HTML comment right after a number or an interval:

    0.294 <!-- ref: studies/instruments/results/e1/verdict_e1.json : reported.cases_I.mean__e -->
    [0.231, 0.352] <!-- ref: studies/instruments/results/e1/verdict_e1.json : reported.cases_I.mean__e -->
    93 percent <!-- ref: <path> : <key> : x100 -->   (an optional scale)
    0.42 <!-- ref: none -->                           (no artifact; counted and listed, never an error)

The path is relative to the repository root. The key is dotted; an integer segment indexes a list; a segment
that is not a key is joined with the next ones by "." (keys such as "metrics.json"). A number is compared with
a JSON number, or with the "value" of a dict; an interval with a two-number list or a dict's "lo" and "hi".
They agree when the artifact rounds to the printed number at the printed digits. Exit 1 on any disagreement,
any reference that does not resolve, and any reference with no number before it. A path under a folder in MOVED is read at
the folder's new place and counted.

    python3 tools/check_results.py [--list-none] [RESULTS.md ...]   (default: the six study RESULTS files)
"""
import argparse, json, pathlib, re, sys

REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT = [f"studies/{s}/results/RESULTS.md" for s in
           ("already-clean", "unite", "reuse", "reproductions/alwayson", "instruments", "mechanics")]
# Folders moved on 2026-11-04 (studies/reproductions/README.md). References in text that is not edited (INSTRUMENTS Results 22
# to 27) keep the path they were written with.
MOVED = {"studies/instruments/results/e2/": "studies/reproductions/instruments_e2/results/"}
NUM = r"[−+-]?\d[\d,]*(?:\.\d+)?"
REF = re.compile(r"(?P<tok>\[\s*(?P<lo>" + NUM + r")\s*,\s*(?P<hi>" + NUM + r")\s*\]|(?P<num>" + NUM + r"))?"
                 r"(?P<gap>[^\S\n]*(?:percent|%|times|h|s)?[^\S\n]*)<!--\s*ref:\s*(?P<body>.*?)\s*-->")
_cache = {}


def parse(s):
    return float(s.replace("−", "-").replace(",", "").lstrip("+"))


def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def resolve(path, key):
    for old, new in MOVED.items():
        if path.startswith(old):
            path = new + path[len(old):]
    p = REPO / path
    if p not in _cache:
        _cache[p] = json.loads(p.read_text())
    obj, segs = _cache[p], key.split(".") if key else []
    i = 0
    while i < len(segs):
        if isinstance(obj, list):
            obj = obj[int(segs[i])]
            i += 1
            continue
        for j in range(len(segs), i, -1):
            k = ".".join(segs[i:j])
            if k in obj:
                obj, i = obj[k], j
                break
        else:
            raise KeyError(f"{'.'.join(segs[:i + 1])} not in {path}")
    return obj


def as_number(obj):
    if isinstance(obj, dict) and "value" in obj:
        obj = obj["value"]
    if isinstance(obj, bool) or not isinstance(obj, (int, float)):
        raise TypeError(f"not a number: {str(obj)[:80]}")
    return float(obj)


def as_interval(obj):
    if isinstance(obj, dict):
        for lo, hi in (("lo", "hi"), ("ci_lo", "ci_hi"), ("low", "high")):
            if lo in obj and hi in obj:
                return as_number(obj[lo]), as_number(obj[hi])
        if "ci" in obj:
            obj = obj["ci"]
    if isinstance(obj, list) and len(obj) == 2:
        return as_number(obj[0]), as_number(obj[1])
    raise TypeError(f"not an interval: {str(obj)[:80]}")


def agrees(printed, value):
    d = decimals(printed)
    return abs(parse(printed) - value) <= 0.5 * 10 ** -d + 1e-9 * max(1.0, abs(value))


def check(path):
    bad, none, n, moved = [], [], 0, 0
    text = (REPO / path).read_text()
    for m in REF.finditer(text):
        line = text.count("\n", 0, m.start()) + 1
        where = f"{path}:{line}"
        body = m.group("body")
        if body == "none" or body.startswith("none "):
            none.append(f"{where}: {m.group('tok') or '(file note)'}")
            continue
        n += 1
        if not m.group("tok"):
            bad.append(f"{where}: a reference with no number before it ({body})")
            continue
        parts = [x.strip() for x in body.split(" : ")]
        scale = 1.0
        if len(parts) == 3 and re.fullmatch(r"x\d+(\.\d+)?", parts[2]):
            scale = float(parts[2][1:])
            parts = parts[:2]
        if len(parts) != 2:
            bad.append(f"{where}: cannot parse the reference ({body})")
            continue
        moved += any(parts[0].startswith(old) for old in MOVED)
        try:
            obj = resolve(*parts)
            if m.group("lo") is not None:
                lo, hi = (v * scale for v in as_interval(obj))
                if not (agrees(m.group("lo"), lo) and agrees(m.group("hi"), hi)):
                    bad.append(f"{where}: printed {m.group('tok')}, artifact [{lo:.6g}, {hi:.6g}] ({body})")
            else:
                v = as_number(obj) * scale
                if not agrees(m.group("num"), v):
                    bad.append(f"{where}: printed {m.group('num')}, artifact {v:.6g} ({body})")
        except (OSError, KeyError, IndexError, ValueError, TypeError) as e:
            bad.append(f"{where}: the reference does not resolve: {e} ({body})")
    return n, bad, none, moved


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", default=DEFAULT)
    ap.add_argument("--list-none", action="store_true", help="print every number marked ref: none")
    a = ap.parse_args()
    all_bad = []
    for f in a.files:
        n, bad, none, moved = check(f)
        print(f"{f}: {n} references, {len(bad)} disagreements or failures, {len(none)} marked none, {moved} read at a moved path")
        all_bad += bad
        if a.list_none:
            print("\n".join("  none " + x for x in none))
    for b in all_bad:
        print("DISAGREE " + b)
    sys.exit(1 if all_bad else 0)


if __name__ == "__main__":
    main()
