"""Readers: a model reads passages and labels them. Request sets for the Message Batches API with blind ids, the two constructed controls, gate
coh, and the collection of the answers. This module writes request files and reads response files; the transport is infra/pg/neurons_llm.py
(run-batch, collect-batch), which this module does not replace.

Replaces (logic moved here, behaviour unchanged): studies/reuse/scripts/judge_items.py (one_line, the marked passage, user_text, coh_user_text,
the id numbering and the record-order coin, the request rows and the answer key) and judge_verdict.py (judge_labels, control_gate, the gate coh
record), and the per-study copies in studies/instruments/scripts/judge_items_e0*.py and judge_items_e3r.py.

Model names come only from a settings file (default infra/pg/settings/anthropic_opus55_high.json, the user's order of 2026-11-04 14:19 CST); no
model id is written in this module. A request line is neurons_llm's: {"id", "role", "model", "temperature", "max_tokens", "system", "user",
"schema"}. Ids are blind: one default_rng(seed) permutation numbers the items <role>:<prefix>:<6 digits>, so an id does not tell its kind, and
for a pair item one coin from the same generator puts either set first as Record A. The answer key is written apart from the requests.
Controls: a group constructed one way (same-token sets coherent, related halves) and a group constructed the other way (mixed sets, unrelated
pairs), each of n sets. Gate coh: at least 0.85 of each group labelled as constructed, declines in the denominator.
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = REPO / "infra/pg/settings/anthropic_opus55_high.json"
REQUEST_KEYS = ("id", "role", "model", "temperature", "max_tokens", "system", "user", "schema")
GATE_SHARE, MAX_TOKENS = 0.85, 8000
MARK = ("⟦", "⟧")
FORMAT_PAIR = "In every passage one token is marked ⟦like this⟧, and ↵ stands for a line break. The first set is Record A, the second Record B."
FORMAT_ONE = "In every passage one token is marked ⟦like this⟧, and ↵ stands for a line break. The set is Record A."


def label_schema(labels: tuple) -> dict:
    return {"type": "object", "properties": {"label": {"type": "string", "enum": list(labels)}, "why": {"type": "string"}},
            "required": ["label", "why"], "additionalProperties": False}


def settings(path=DEFAULT_SETTINGS) -> dict:
    s = json.loads(pathlib.Path(path).read_text())
    assert s.get("backend") and isinstance(s.get("models"), dict) and "temperature" in s, f"{path}: not a settings file"
    return {**s, "path": str(path)}


def one_line(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "↵")


def marked(tokens, offsets, t: int, decode, before: int, after: int) -> str:
    """The passage around global token t inside its document: `before` tokens, the token marked ⟦ ⟧, `after` tokens; line breaks as ↵."""
    d = int(np.searchsorted(offsets, t, side="right") - 1)
    s, e = int(offsets[d]), int(offsets[d + 1])
    assert s <= t < e, f"token {t} outside the corpus"
    dec = lambda a, b: one_line(decode([int(x) for x in tokens[a:b]]))
    return dec(max(s, t - before), t) + MARK[0] + dec(t, t + 1) + MARK[1] + dec(t + 1, min(e, t + 1 + after))


def user_pair(question: str, a: list, b: list) -> str:
    bullets = lambda xs: "\n".join(f"- {x}" for x in xs)
    return f"{question}\n{FORMAT_PAIR}\n\nRecord A:\n{bullets(a)}\n\nRecord B:\n{bullets(b)}\n"


def user_one(question: str, xs: list) -> str:
    return question + "\n" + FORMAT_ONE + "\n\nRecord A:\n" + "\n".join(f"- {x}" for x in xs) + "\n"


def request(rid: str, role: str, st: dict, system: str, user: str, schema: dict, max_tokens: int = MAX_TOKENS) -> dict:
    assert rid.startswith(role + ":"), f"{rid}: an id starts with its role"
    model = st["models"][role]
    assert isinstance(model, str) and model, f"{st['path']}: no model for role {role}"
    return {"id": rid, "role": role, "model": model, "temperature": float(st["temperature"]), "max_tokens": int(max_tokens), "system": system,
            "user": user, "schema": schema}


def build(items: list, question: str, system: str, labels: tuple, st: dict, prefix: str, role: str = "judge", seed: int = 0) -> tuple:
    """items: {"kind", "source", "constructed" (None for a real item), "texts": [set] or [set A, set B], ...}. Returns (requests, keys), both in
    id order. One generator: a permutation numbers the ids, then one coin per pair item (in item order) picks the record order."""
    rng = np.random.default_rng(seed)
    number = rng.permutation(len(items))
    pair = [len(it["texts"]) == 2 for it in items]
    assert all(len(it["texts"]) in (1, 2) for it in items) and len(set(pair)) == 1, "every item holds one set, or every item two"
    first = rng.integers(0, 2, len(items)) if pair[0] else np.zeros(len(items), int)
    reqs, keys = [], []
    for i, it in enumerate(items):
        rid = f"{role}:{prefix}:{number[i]:06d}"
        order = [0, 1][:: 1 if first[i] == 0 else -1] if pair[0] else [0]
        texts = [it["texts"][j] for j in order]
        user = user_pair(question, *texts) if pair[0] else user_one(question, texts[0])
        reqs.append(request(rid, role, st, system, user, label_schema(labels)))
        keys.append({"id": rid, "kind": it["kind"], "source": it["source"], "constructed": it.get("constructed"), "record_order": order,
                     **{k: v for k, v in it.items() if k not in ("kind", "source", "constructed", "texts")}})
    by = sorted(range(len(items)), key=lambda i: reqs[i]["id"])
    return [reqs[i] for i in by], [keys[i] for i in by]


def write(explain, batch: str, reqs: list, keys: list) -> dict:
    """explain/requests/<batch>.jsonl (what neurons_llm sends) and explain/keys/<batch>.jsonl (the answer key, never sent)."""
    out = {}
    for sub, rows in (("requests", reqs), ("keys", keys)):
        p = pathlib.Path(explain) / sub / f"{batch}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        out[sub] = str(p)
    return out


def collect(explain, batch: str, keys: list, labels: tuple) -> tuple:
    """({id: label} answered, {id: row} declined): every key id in exactly one of them, every answer one of the labels."""
    rd = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    answered = {}
    for r in rd(pathlib.Path(explain) / "responses" / f"{batch}.jsonl"):
        obj = json.loads(r["text"])
        assert obj["label"] in labels and isinstance(obj.get("why"), str) and r["id"] not in answered, (r["id"], obj)
        answered[r["id"]] = obj["label"]
    dp = pathlib.Path(explain) / "responses" / f"{batch}.declined.jsonl"
    declined = {r["id"]: r for r in rd(dp)} if dp.exists() else {}
    ids = {k["id"] for k in keys}
    assert set(answered) <= ids and set(declined) <= ids and not set(answered) & set(declined), "a response id is not a key, or is twice"
    left = ids - set(answered) - set(declined)
    assert not left, f"BATCH_INCOMPLETE: {len(left)} items neither answered nor declined, e.g. {sorted(left)[:3]}; run collect-batch first"
    return answered, declined


def control_gate(keys: list, answered: dict, groups: tuple, n: int) -> dict:
    """Per control group (kind, constructed label): the share labelled as constructed, declines in the denominator; pass at GATE_SHARE."""
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}
    gate = {}
    for kind, want in groups:
        ks = [k for k in keys if k["kind"] == kind]
        assert len(ks) == n and all(k["constructed"] == want for k in ks), (kind, len(ks), n)
        got = collections.Counter(lab[k["id"]] for k in ks)
        gate[kind] = {"constructed": want, "n": len(ks), "labelled_as_constructed": got[want], "declined": got["declined"], "share": got[want] / len(ks),
                      "pass": got[want] / len(ks) >= GATE_SHARE, "counts": dict(got)}
    gate["pass"] = all(gate[k]["pass"] for k, _ in groups)
    gate["rule"] = f"at least {GATE_SHARE} of each control group labelled as constructed, declines in the denominator"
    return gate


def selfcheck() -> dict:
    import tempfile
    out = {}
    st = settings()
    assert set(st["models"]) >= {"judge", "clusterer"} and st["models"]["judge"] == st["models"]["clusterer"], st["models"]
    toks, offs = np.arange(30), np.array([0, 12, 30])
    p = marked(toks, offs, 13, lambda ids: "".join(chr(97 + i % 26) for i in ids), 3, 2)
    assert p == "m⟦n⟧op", p
    items = ([{"kind": "same_token", "source": f"s{i}", "constructed": "coherent", "texts": [["a", "b"]]} for i in range(4)]
             + [{"kind": "mixed", "source": f"m{i}", "constructed": "mixed", "texts": [["c", "d"]]} for i in range(4)]
             + [{"kind": "J", "source": f"j{i}", "constructed": None, "texts": [["e\nf"]]} for i in range(4)])
    reqs, keys = build(items, "Q?", "S", ("coherent", "mixed"), st, "dry")
    assert [r["id"] for r in reqs] == sorted(r["id"] for r in reqs) and all(tuple(r) == REQUEST_KEYS for r in reqs)
    assert len({r["id"] for r in reqs}) == 12 and all(r["model"] == st["models"]["judge"] for r in reqs)
    assert [k["kind"] for k in keys] != [it["kind"] for it in items], "ids in item order would tell the kind"
    pair = [{"kind": "primary", "source": f"p{i}", "texts": [["x"], ["y"]]} for i in range(20)]
    pr, pk = build(pair, "Q?", "S", ("related", "unrelated"), st, "dry")
    assert {tuple(k["record_order"]) for k in pk} == {(0, 1), (1, 0)} and "Record B:" in pr[0]["user"]
    out["requests"] = f"ids blind and sorted, record order by coin, the model from {pathlib.Path(st['path']).name} for every role"
    d = pathlib.Path(tempfile.mkdtemp())
    write(d, "b", reqs, keys)
    kind = {k["id"]: k["kind"] for k in keys}
    good = {"same_token": "coherent", "mixed": "mixed", "J": "coherent"}
    rows = [{"id": r["id"], "model": r["model"], "text": json.dumps({"label": good[kind[r["id"]]], "why": "."}), "utc": "x"} for r in reqs[1:]]
    (d / "responses").mkdir()
    (d / "responses" / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "responses" / "b.declined.jsonl").write_text(json.dumps({"id": reqs[0]["id"]}) + "\n")
    ans, dec = collect(d, "b", keys, ("coherent", "mixed"))
    g = control_gate(keys, ans, (("same_token", "coherent"), ("mixed", "mixed")), 4)
    flipped = {i: {"coherent": "mixed", "mixed": "coherent"}[v] for i, v in ans.items()}
    bad = control_gate(keys, flipped, (("same_token", "coherent"), ("mixed", "mixed")), 4)
    assert len(ans) == 11 and len(dec) == 1 and not bad["pass"] and min(g[k]["share"] for k in ("same_token", "mixed")) >= 0.75
    out["gate_coh"] = f"labels as constructed: shares {g['same_token']['share']:.2f}, {g['mixed']['share']:.2f} (one decline counted); flipped labels fail"
    return out
