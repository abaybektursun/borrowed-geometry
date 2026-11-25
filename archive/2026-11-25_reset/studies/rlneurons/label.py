"""RLN-2 §4: one Sonnet request per pole comparing two sets of top-activating contexts.

    python -m studies.rlneurons.label build   --contexts <contexts_*.jsonl> --kind corpus|math --explain <dir> --batch <name>
    python -m studies.rlneurons.label collect --explain <dir> --batches a,b --out <labels.jsonl>

`build` writes explain/requests/<batch>.jsonl in the format of infra/pg/neurons_llm.py and explain/key_<batch>.json
(per request: the list, the pole and which model is Set 1). The request names neither the models nor the list.
The requests are answered with `python -m infra.pg.neurons_llm run-batch / collect-batch`.
"""
import argparse
import hashlib
import json
import pathlib

from infra.pg import neurons_llm as LLM

ROLE = "explainer"
MODEL = "claude-sonnet-5-5"
RELATIONS = ["same", "narrower", "broader", "shifted", "unrelated"]
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"set1": {"type": "string"}, "set2": {"type": "string"},
                         "set1_math": {"type": "boolean"}, "set2_math": {"type": "boolean"},
                         "relation": {"type": "string", "enum": RELATIONS}},
          "required": ["set1", "set2", "set1_math", "set2_math", "relation"]}
SYSTEM = """You compare two sets of text excerpts. Each excerpt is a place where one MLP neuron of a language model \
activated strongly: the token where it activated is wrapped in «», with the text before and after it. Set 1 and \
Set 2 come from the same neuron measured in two versions of the model.

For each set, write one sentence saying what the marked tokens and their contexts have in common (the token itself, \
its role, and the kind of text). Then choose the relation of Set 2 to Set 1:
- same: both sets show the same pattern.
- narrower: Set 2 shows a part of what Set 1 shows.
- broader: Set 2 shows what Set 1 shows and more.
- shifted: the patterns overlap but each has a clear part the other lacks.
- unrelated: no common pattern.
Judge by the pattern, not by whether the same excerpts appear in both. Also say for each set whether it is \
mathematical text (problems, solutions, formulas, arithmetic). Answer with the JSON object only."""


def fmt(rows: list, limit: int) -> str:
    return "\n".join(f"{i + 1}. {r['before']}«{r['token']}»{r['after']}".replace("\n", "\\n")
                     for i, r in enumerate(rows[:limit]))


def build(a):
    kind_sides = {"corpus": ("A", "B"), "math": ("base", "rl")}[a.kind]
    reqs, key = [], {}
    for line in pathlib.Path(a.contexts).read_text().splitlines():
        row = json.loads(line)
        rid = f"{ROLE}:{a.batch}:{row['list']}:{row['pole']}"
        flip = hashlib.sha256(rid.encode()).digest()[0] & 1          # which side is shown as Set 1
        first, second = kind_sides[flip], kind_sides[1 - flip]
        if not row[first] or not row[second]:
            continue
        user = f"Set 1\n{fmt(row[first], a.limit)}\n\nSet 2\n{fmt(row[second], a.limit)}"
        reqs.append(LLM.make_request(rid, ROLE, MODEL, 1.0, 1500, SYSTEM, user, SCHEMA))
        key[rid] = {"list": row["list"], "pole": row["pole"], "set1": first, "set2": second, "kind": a.kind}
    LLM.write_requests(a.explain, a.batch, reqs)
    pathlib.Path(a.explain, f"key_{a.batch}.json").write_text(json.dumps(key))
    n = sum(len(r["system"]) + len(r["user"]) for r in reqs)
    print(json.dumps({"batch": a.batch, "requests": len(reqs), "chars": n, "chars_per_request": n // max(len(reqs), 1)}))


FLIP = {"narrower": "broader", "broader": "narrower"}


def collect(a):
    rows = []
    for b in a.batches.split(","):
        key = json.loads(pathlib.Path(a.explain, f"key_{b}.json").read_text())
        for r in LLM.read_jsonl(LLM.responses_path(a.explain, b)):
            k, ans = key[r["id"]], json.loads(r["text"])
            before_first = k["set1"] in ("A", "base")                 # A / base is the earlier model
            rel = ans["relation"] if before_first else FLIP.get(ans["relation"], ans["relation"])
            d = {"before": ans["set1"], "after": ans["set2"], "before_math": ans["set1_math"], "after_math": ans["set2_math"]}
            if not before_first:
                d = {"before": ans["set2"], "after": ans["set1"], "before_math": ans["set2_math"], "after_math": ans["set1_math"]}
            rows.append({"batch": b, **k, "relation_after_vs_before": rel, **d})
    pathlib.Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    tab = {}
    for r in rows:
        t = tab.setdefault(f"{r['kind']}/{r['list']}", {x: 0 for x in RELATIONS} | {"n": 0, "after_math": 0, "before_math": 0})
        t[r["relation_after_vs_before"]] += 1; t["n"] += 1
        t["after_math"] += r["after_math"]; t["before_math"] += r["before_math"]
    print(json.dumps(tab, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--contexts", required=True); b.add_argument("--kind", required=True, choices=["corpus", "math"])
    b.add_argument("--explain", required=True); b.add_argument("--batch", required=True)
    b.add_argument("--limit", type=int, default=50)
    c = sub.add_parser("collect")
    c.add_argument("--explain", required=True); c.add_argument("--batches", required=True); c.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build": build, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    main()
