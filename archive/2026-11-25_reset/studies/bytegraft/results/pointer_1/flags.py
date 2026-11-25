"""pointer_1, part 1: what the model wrote when one candidate word's rows came from the other prompt (stored runs, no GPU).
python flags.py <folder with pairs.json and runs.jsonl> > flags.json
Classes per run: stay (base's answer), follow (source's answer), no_edit (the sentence copied; a cut-off copy counts when the text
written is a prefix of the sentence at least 60% of its length), both (del_word only: both candidate words removed), else."""
import json, sys, collections
d = sys.argv[1]
P = json.load(open(f"{d}/pairs.json")); pr = P["prompts"]; pairs = {p["id"]: p for p in P["pairs"]}
rows = [json.loads(l) for l in open(f"{d}/runs.jsonl")]
def cls(r):
    if r["outcome"] in ("stay", "follow"): return r["outcome"]
    p = pairs[r["pair"]]; sent = pr[p["base"]]["word_or_sentence"].strip()
    g = r["generated"].split('"')[0].strip()
    if g == sent or (len(g) >= 0.6 * len(sent) and sent.startswith(g)): return "no_edit"
    if r["task"] == "del_word":
        both = " ".join(w for w in sent.split() if w not in (p["w1"], p["w2"]))
        if g == both: return "both"
    return "else"
out = {}
pts = ["input", "1", "3", "5", "7", "9", "11", "13", "15"]
for host in ("F", "S+P0", "O+P0"):
    for task in ("all", "del_word", "sub_word", "ins_word"):
        for site in ("operand", "w1", "w2", "last"):
            for pt in pts:
                rr = [r for r in rows if r["part"] == "part1" and r["host"] == host and r["site"] == site and r["point"] == pt
                      and r["donor"] is None and (task == "all" or r["task"] == task)]
                c = collections.Counter(cls(r) for r in rr)
                out[f"{host}|{task}|{site}|{pt}"] = {"n": len(rr), **{k: c.get(k, 0) for k in ("stay", "follow", "no_edit", "both", "else")}}
json.dump(out, sys.stdout, indent=0)
