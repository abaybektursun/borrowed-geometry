"""Print letters_1's tables from local copies of its metrics.json, predictions.npz and items.jsonl.

    for f in metrics.json predictions.npz items.jsonl; do aws s3 cp \\
        s3://pg-lineage-769063704696/results/bytegraft/probe/letters_1/out/$f <dir>/ --profile fuelos --region us-east-1; done
    python3 letters_1_tables.py <dir>/metrics.json <dir>/predictions.npz <dir>/items.jsonl > letters_1_tables.txt

Every table is the deciding set (held-out words of 6 or more letters) unless named. "val" is the job's own rule: the best layer of a
site chosen per target on the ridge probe's validation accuracy (key `best`). "test max" is the highest test accuracy over layers
(key `results`), which picks the layer on the scored words and so reads higher.
"""
import json
import sys

import numpy as np

COLS = ["pos+1", "pos+2", "pos+3", "middle", "pos-3", "pos-2", "pos-1", "has_e"]
SITES = [("S", "ctrl_own_byte"), ("F", "ctrl_own_byte"), ("S", "enc_last"), ("F", "enc_last"), ("S", "last"), ("F", "last"),
         ("O", "last"), ("S", "mean"), ("F", "mean"), ("O", "mean")]

m = json.load(open(sys.argv[1]))
pred = np.load(sys.argv[2], allow_pickle=False)
B, R = m["best"], m["results"]


def one(rows, **kw):
    hit = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(hit) == 1, (kw, len(hit))
    return hit[0]


def best(model, site, target, probe="ridge", control=None):
    return one(B, model=model, site=site, target=target, probe=probe, control=control, set="deciding")


def by_layer(model, site, target, probe="ridge"):
    rows = [r for r in R if r["model"] == model and r["site"] == site and r["target"] == target and r["probe"] == probe
            and r["control"] is None and r["set"] == "deciding"]
    return sorted(rows, key=lambda r: r["layer"])


def line(label, cells):
    print(f"{label:24s}" + "".join(f"{c:>12s}" for c in cells))


s = m["steps"]
print(f"status {m['status']}; positive control: line {m['positive_control']['min']}, passed {m['positive_control']['passed']}")
print(f"split by {m['split']['by']}: {m['split']['stems']} stems, {m['split']['stems_on_both_sides']} on both sides; "
      f"fit {m['split']['fit']}, test {m['split']['test']}, deciding test words {m['split']['deciding_test_words']}")
print(f"rows per word, 0 to 5 (S, F): {s['read_S']['rows_per_word']}, {s['read_F']['rows_per_word']}; "
      f"O tokens per word: {s['words']['o_tokens_per_word']}")
print(f"seconds per forward: O {s['read_O']['s_per_forward']}, S {s['read_S']['s_per_forward']}, F {s['read_F']['s_per_forward']}")
print(f"words whose last byte closes a patch: S {m['closing']['S']['all_words']} of {m['closing']['S']['of']}, "
      f"F {m['closing']['F']['all_words']} of {m['closing']['F']['of']}")

for title, rule in (("ridge, layer by val", "val"), ("ridge, layer by test max", "test")):
    print(f"\n{title} (accuracy; layer in brackets)")
    line("", COLS)
    line("majority", [f"{best('S', 'last', t)['majority']:.3f}" for t in COLS])
    for model, site in SITES:
        cells = []
        for t in COLS:
            if site == "ctrl_own_byte" and t == "has_e":
                cells.append("-")
            elif rule == "val" or site in ("ctrl_own_byte", "enc_last"):
                r = best(model, site, t)
                cells.append(f"{r['acc']:.3f}" + (f" [{r['layer']}]" if r["layer"] is not None else ""))
            else:
                r = max(by_layer(model, site, t), key=lambda x: x["acc"])
                cells.append(f"{r['acc']:.3f} [{r['layer']}]")
        line(f"{model} {site}", cells)

print("\nMLP at the val layer, and MLP minus ridge")
line("", COLS)
gap = []
for model, site in SITES:
    cells = []
    for t in COLS:
        if site == "ctrl_own_byte" and t == "has_e":
            cells.append("-")
            continue
        a, b = best(model, site, t, "mlp")["acc"], best(model, site, t)["acc"]
        gap.append((round(a - b, 3), model, site, t))
        cells.append(f"{a:.3f}")
    line(f"{model} {site}", cells)
gap.sort()
print(f"MLP minus ridge over these cells: lowest {gap[:3]}; highest {gap[-3:]}")

print("\nrandom-embedding control (ridge), middle column; majority %.3f" % best("S", "last", "middle")["majority"])
for model, site in SITES[2:]:
    print(f"  {model} {site}: {best(model, site, 'middle', control='random')['acc']:.3f}")

print("\nmiddle letters by layer (ridge, states 0 to 16)")
for site in ("last", "mean"):
    for model in "SFO":
        rows = by_layer(model, site, "middle")
        assert [r["layer"] for r in rows] == list(range(17))
        print(f"  {model} {site:4s} " + " ".join(f"{r['acc']:.3f}" for r in rows))

print("\npositive control (own byte), by word source, ridge")
for model in "SF":
    print(f"  {model}: " + ", ".join(f"{t} {best(model, 'ctrl_own_byte', t)['by_source']['published']:.3f} / "
                                     f"{best(model, 'ctrl_own_byte', t)['by_source']['train_words']:.3f}" for t in COLS[:-1])
          + "  (published / train_words)")
print("records below the line:")
for f in m["positive_control"]["failed"]:
    print(f"  {f['model']} {f['probe']:5s} {f['target']:7s} {f['acc']:.3f} on {f['n_words']} words")

items = {x["word"]: x for x in (json.loads(t) for t in open(sys.argv[3]).read().split("\n") if t)}
words = pred["test_words"]
print("own byte (ridge) on deciding test words, split by O tokens per word: accuracy (words)")
for model in "SF":
    for t, at in (("pos-1", -1), ("pos-2", -2)):
        hit = {}
        for i, w in enumerate(map(str, words)):
            if len(w) >= 6:
                key = (items[w]["source"], "one token" if len(items[w]["O_tokens"]) == 1 else "2+ tokens")
                ok = chr(ord("a") + int(pred[f"{model}|ctrl_own_byte|None|None|ridge|{t}"][i])) == w[at]
                hit.setdefault(key, []).append(ok)
        print(f"  {model} {t}: " + ", ".join(f"{k[0]} {k[1]} {np.mean(v):.3f} ({len(v)})" for k, v in sorted(hit.items())))

r = best("F", "last", "middle")
right = wrong = None
for i, w in enumerate(words):
    if len(w) < 6:
        continue
    for k in range(3, len(w) - 1):
        guess = chr(ord("a") + int(pred[f"F|last|{r['layer']}|None|ridge|pos+{k}"][i]))
        if guess == w[k - 1] and right is None:
            right = (str(w), k, w[k - 1], guess)
        if guess != w[k - 1] and wrong is None:
            wrong = (str(w), k, w[k - 1], guess)
print(f"\nF last, middle, layer {r['layer']}, acc {r['acc']:.3f} on {r['n_letters']} letters: "
      f"right (word, position, true, predicted) {right}; wrong {wrong}")
