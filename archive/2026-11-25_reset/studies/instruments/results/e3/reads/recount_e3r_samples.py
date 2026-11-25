"""Reader 1: five E3r answers against their requests: the marked tokens rendered in the request (between the brackets) against the items'
token strings for the set, the label and the sentence. Writes recount_e3r_samples.json beside this script.   python3 recount_e3r_samples.py"""
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
INST = HERE.parents[2]
jl = lambda p: [json.loads(x) for x in pathlib.Path(p).read_text(encoding="utf-8").split("\n") if x.strip()]
req = {r["id"]: r for r in jl(INST / "results/e3r/explain/requests/inst3r-coherence.jsonl")}
ans = {r["id"]: json.loads(r["text"]) for r in jl(INST / "results/e3r/explain/responses/inst3r-coherence.jsonl")}
keys = {k["id"]: k for k in jl(INST / "results/e3r/keys/inst3r-coherence.jsonl")}
sets = {s["set_id"]: s for s in json.loads((INST / "inputs/e3r_items.json").read_text())["sets"]}
real = sorted(i for i, k in keys.items() if k["kind"] == "real")
pick = [next(i for i in real if ans[i]["label"] == "coherent" and keys[i]["band"] == "deep" and not keys[i].get("identical_read_set")),
        next(i for i in real if ans[i]["label"] == "mixed" and keys[i]["band"] == "low"),
        next(i for i in real if keys[i].get("identical_read_set") and keys[i]["n_distinct_token_strings"] >= 4),
        next(i for i in sorted(keys) if keys[i]["kind"] == "same_doc" and ans[i]["label"] == "mixed"),
        next(i for i in sorted(keys) if keys[i]["kind"] == "mixed" and ans[i]["label"] == "coherent")]
out = []
for i in pick:
    k, r = keys[i], req[i]
    marked = re.findall(r"⟦(.*?)⟧", r["user"])[1:]  # the first bracket pair is the instruction's example "like this"
    if k["kind"] == "real":
        s = sets[k["set_id"]]
        want = [c["token_string"] for c in s["contexts"] if c["rank"] in k["read_ranks"]]
        want_sorted_by = "the set's contexts at the read ranks, rank order"
    else:
        want = k.get("token_strings")
        want_sorted_by = "the key's token strings"
    norm = lambda t: t.replace("\n", "↵")
    out.append({"id": i, "kind": k["kind"], "set_id": k.get("set_id"), "band": k["band"], "n_passages_in_request": r["user"].count("\n- "),
                "marked_tokens_in_request": marked, "items_token_strings": want, "match": [norm(x) for x in want] == marked if want else None,
                "match_as_multiset": sorted(norm(x) for x in want) == sorted(marked) if want else None, "compared_with": want_sorted_by,
                "label": ans[i]["label"], "why": ans[i]["why"], "identical_read_set": k.get("identical_read_set")})
(HERE / "recount_e3r_samples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for o in out:
    print(json.dumps({k: o[k] for k in ("id", "kind", "set_id", "band", "n_passages_in_request", "match", "match_as_multiset", "label")}, ensure_ascii=False))
    print("  marked:", o["marked_tokens_in_request"])
    print("  why:", o["why"])
