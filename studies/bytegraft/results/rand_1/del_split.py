"""rand_1, del_char ("delete every instance of a letter"): accuracy split by whether the deleted letter ends a patch in the prompt
(stored rows, no GPU).   python del_split.py <folder with rows.jsonl> > del_split.json
Only items whose deleted letter occurs once in the string are split (the count of the others is given). Cells: every such target;
targets that are not the string's last letter (the models often drop the last letter); targets that are the last letter."""
import json, sys, collections
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/rows.jsonl")]
out = {}
def add(key, r):
    c = out.setdefault(key, {"n": 0, "correct": 0}); c["n"] += 1; c["correct"] += bool(r["correct"])
for r in rows:
    if r["task"] != "del_char" or r["source_ends"] is None: continue
    u, g = r["unit"], r["gold"].strip()
    gone = [ch for ch in set(u) if u.replace(ch, "") == g]
    assert len(gone) == 1, (u, g)
    ks = [i for i, ch in enumerate(u) if ch == gone[0]]
    if len(ks) != 1:
        add(f"{r['model']}|{r['condition']}|letter_occurs_more_than_once", r); continue
    k = ks[0]; where = "ends_patch" if k in r["source_ends"] else "inside_patch"; last = k == len(u) - 1
    add(f"{r['model']}|{r['condition']}|all|{where}", r)
    add(f"{r['model']}|{r['condition']}|{'last_letter' if last else 'not_last'}|{where}", r)
for c in out.values(): c["accuracy"] = round(c["correct"] / c["n"], 3)
json.dump(dict(sorted(out.items())), sys.stdout, indent=0)
