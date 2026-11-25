"""Claim 3: pointer_1 part 1, from runs.jsonl generated texts and pairs.json golds, classified here (not the job's outcome field,
not results/pointer_1/flags.py). Classes: follow (generated starts with the source gold), stay (starts with the base gold),
no_edit (the text before the first quote is the sentence, or a cut-off prefix of it that includes all of w1, the base operand),
both (del_word: the text before the first quote is the base gold with w2 removed exactly as the builder removed it in the source gold)."""
import json, collections
import numpy as np

D = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/pointer/pointer_1/out"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_pointer_1.json"
P = json.load(open(f"{D}/pairs.json"))
pr, pairs = P["prompts"], {p["id"]: p for p in P["pairs"]}
runs = [json.loads(l) for l in open(f"{D}/runs.jsonl")]
PTS = ["input", "1", "3", "5", "7", "9", "11", "13", "15"]


def removed(sent, gold, strict=True):
    """(start, end) of the span of ' '+sent that the gold changes (common prefix and suffix); strict: the gold only lacks it."""
    a = " " + sent
    i = 0
    while i < min(len(a), len(gold)) and a[i] == gold[i]:
        i += 1
    j = 0
    while j < min(len(a), len(gold)) - i and a[-1 - j] == gold[-1 - j]:
        j += 1
    assert not strict or a[:i] + a[len(a) - j:] == gold, (sent, gold)
    return i, len(a) - j


def classify(r):
    p = pairs[r["pair"]]
    b, s = pr[p["base"]], pr[p["source"]]
    gb, gs, g = b["gold"], s["gold"], r["generated"]
    f, st = g.startswith(gs), g.startswith(gb)
    assert not (f and st)
    own = "follow" if f else "stay" if st else "other"
    sent = b["word_or_sentence"]
    text = g.split('"')[0]
    full = " " + sent
    cls = own
    if own == "other":
        w1_end = removed(sent, gb, strict=r["task"] == "del_word")[1]          # end of the w1 span in ' '+sent
        if text.rstrip() == full.rstrip() or (full.startswith(text) and len(text) >= w1_end):
            cls = "no_edit"
        elif r["task"] == "del_word":
            i0, i1 = removed(sent, gs)                     # w2's span in ' '+sent
            j0, j1 = removed(sent, gb)                     # w1's span
            keep = [k for k in range(len(full)) if not (i0 <= k < i1 or j0 <= k < j1)]
            both = "".join(full[k] for k in keep)
            if text.rstrip() == both.rstrip():
                cls = "both"
    return own, cls


out = {"stored_outcome_mismatch": 0, "part1": {}, "del_word_point9": {}, "by_point": {}, "items": {}, "samples": []}
p1 = [r for r in runs if r["part"] == "part1" and r["donor"] is None]
for r in p1:
    own, cls = classify(r)
    r["own"], r["cls"] = own, cls
    if own != r["outcome"]:
        out["stored_outcome_mismatch"] += 1
for host in ("F", "S+P0", "O+P0"):
    rr = [r for r in p1 if r["host"] == host]
    out["items"][host] = {t: sorted({pairs[r["pair"]]["dev"] for r in rr if r["task"] == t}) for t in ("del_word", "sub_word", "ins_word")}
    out["part1"][host] = {}
    for site in ("operand", "w1", "w2", "last", "control"):
        out["part1"][host][site] = {}
        for pt in PTS:
            c = [r for r in rr if r["site"] == site and r["point"] == pt]
            out["part1"][host][site][pt] = {"n": len(c), "follow": sum(r["own"] == "follow" for r in c) / len(c) if c else None,
                                            "stay": sum(r["own"] == "stay" for r in c) / len(c) if c else None}
    for site in ("w1", "w2"):
        out["by_point"][f"{host}|{site}"] = {}
        for pt in PTS:
            c = [r for r in rr if r["site"] == site and r["point"] == pt and r["task"] == "del_word"]
            out["by_point"][f"{host}|{site}"][pt] = dict(collections.Counter(r["cls"] for r in c), n=len(c))
# the job's own 21-of-24 'other' cell and interval: S+P0 w1 point 9, all tasks
c = [r for r in p1 if r["host"] == "S+P0" and r["site"] == "w1" and r["point"] == "9"]
other = [r["own"] == "other" for r in c]
devs = sorted({pairs[r["pair"]]["dev"] for r in c})
cnt = np.array([sum(pairs[r["pair"]]["dev"] == d for r in c) for d in devs])
hit = np.array([sum(pairs[r["pair"]]["dev"] == d and r["own"] == "other" for r in c) for d in devs])
idx = np.random.default_rng(0).integers(0, len(devs), (10000, len(devs)))
out["S+P0_w1_9_other"] = {"other": int(sum(other)), "n": len(c), "sentences": len(devs),
                          "interval_10000_seed0": [float(x) for x in np.percentile(hit[idx].sum(1) / cnt[idx].sum(1), [2.5, 97.5])]}
for r in p1:
    if r["task"] == "del_word" and r["point"] == "9" and r["site"] in ("w1", "w2", "control") and pairs[r["pair"]]["dev"] == "dev:del_word:0055":
        out["samples"].append({k: r[k] for k in ("host", "pair", "site", "point", "own", "cls", "generated")})
json.dump(out, open(OUT, "w"), indent=1)
print("stored outcome mismatches", out["stored_outcome_mismatch"])
for host in ("F", "S+P0", "O+P0"):
    print(host, "operand follow", [out["part1"][host]["operand"][p]["follow"] for p in PTS])
    print(host, "last follow max", max(out["part1"][host]["last"][p]["follow"] for p in PTS), "min stay", min(out["part1"][host]["last"][p]["stay"] for p in PTS),
          "control follow max", max(out["part1"][host]["control"][p]["follow"] for p in PTS), "min stay", min(out["part1"][host]["control"][p]["stay"] for p in PTS))
    for site in ("w1", "w2"):
        print(host, site, "del_word", {p: out["by_point"][f"{host}|{site}"][p] for p in PTS})
    print(host, "items", out["items"][host])
print(out["S+P0_w1_9_other"])
for s in out["samples"]:
    print(s)
