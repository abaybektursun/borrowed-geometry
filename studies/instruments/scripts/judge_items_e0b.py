"""INSTRUMENTS E0b request set (SPEC_instruments.md, "After freeze 0: E0 unblinded", E0b). Builds the request file for `neurons_llm.py run-batch`;
sends nothing. The same adapter as judge_items_e0.py over studies/reuse/scripts/judge_items.py (imported, not edited): SPEC3 Stage 1's question,
system line, format line, schema, max_tokens and 64/16 render; model, temperature and effort from infra/pg/settings/anthropic_sonnet55_high.json.

    <harvest venv python> studies/instruments/scripts/judge_items_e0b.py
        # reads studies/instruments/inputs/e0b_items.json; writes studies/instruments/results/e0b/explain/requests/inst0b-retest.jsonl,
        # results/e0b/keys/inst0b-retest.jsonl and results/e0b/manifest.json

Items in canonical order: group i (spec3_same_token, SPEC3 id order), group ii (same_doc, items order). Ids: numpy default_rng(seed 2) permutation ->
judge:inst0b:<6 digits>; the key is written apart from the requests.
Group i: the user text is built from the items' verbatim passages and asserted byte-identical to SPEC3's request; the whole request, id aside, is
asserted equal to SPEC3's (role, model, temperature, max_tokens, system, user, schema). Group ii: rendered by judge_items.Corpus.marked, each marked
token asserted equal to the items' string.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import judge_items as JI  # noqa: E402
import build_items_e0b as BB  # noqa: E402

BATCH, PREFIX, SEED = "inst0b-retest", "inst0b", 2
E0 = REPO / "studies/instruments/results/e0"


def usage_calibration(estimated_input: int, usage_path: pathlib.Path, what: str) -> dict:
    use = BB.B0.read_jsonl(usage_path)
    billed_in = sum(u["prompt_tokens"] + (u["cache_creation_input_tokens"] or 0) + (u["cache_read_input_tokens"] or 0) for u in use)
    billed_out = sum(u["completion_tokens"] for u in use)
    return {"what": what, "estimated_input_tokens": estimated_input, "billed_input_tokens": billed_in,
            "billed_over_estimated_input": billed_in / estimated_input, "billed_output_tokens_per_request_mean": billed_out / len(use),
            "n_requests": len(use), "usage": JI.rel(usage_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e0b_items.json"))
    ap.add_argument("--settings", default=str(REPO / "infra/pg/settings/anthropic_sonnet55_high.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e0b"))
    a = ap.parse_args()
    assert f'Question, fixed: "{JI.COH_QUESTION}"' in (REPO / "studies/reuse/SPEC3_phase0.md").read_text(), "the coherence question differs from SPEC3 §3"
    out = pathlib.Path(a.out)
    req_path, key_path = out / "explain" / "requests" / f"{BATCH}.jsonl", out / "keys" / f"{BATCH}.jsonl"
    assert not req_path.exists() and not key_path.exists(), f"{out}: a request set is already there; remove it to rebuild"
    items, settings = json.loads(pathlib.Path(a.items).read_text()), json.loads(pathlib.Path(a.settings).read_text())
    assert settings["backend"] == "anthropic" and settings["effort"] == "high", (a.settings, settings["backend"], settings["effort"])
    e0_man = json.loads((E0 / "manifest.json").read_text())
    assert (settings["models"]["judge"], settings["temperature"]) == (e0_man["settings"]["model"], e0_man["settings"]["temperature"]), "settings differ from E0's"
    assert (e0_man["question"], e0_man["system"], e0_man["schema"], e0_man["max_tokens"]) == (JI.COH_QUESTION, JI.COH_SYSTEM, JI.COH_SCHEMA, JI.MAX_TOKENS)
    assert tuple(items["window"]) == BB.WINDOW == (64, 16), items["window"]
    corpus = JI.Corpus(BB.CORPUS, *BB.WINDOW)
    assert corpus.sha == items["corpus_sha256"], (corpus.sha, items["corpus_sha256"])
    spec3_req = {r["id"]: r for r in BB.B0.read_jsonl(BB.SPEC3_REQ)}
    model, temp = settings["models"]["judge"], settings["temperature"]
    make = lambda rid, text: JI.make_request(rid, "judge", model, temp, JI.MAX_TOKENS, JI.COH_SYSTEM, JI.coh_user_text(JI.COH_QUESTION, text), JI.COH_SCHEMA)

    # ------------------------------------------------------------------------ rows, canonical order
    rows = []
    for s in items["spec3_same_token"]:
        old = spec3_req[s["spec3_id"]]
        assert JI.coh_user_text(JI.COH_QUESTION, s["passages"]).encode() == old["user"].encode(), (s["spec3_id"], "user text not byte-identical to SPEC3's")
        new = make("judge:check", s["passages"])
        assert {k: v for k, v in new.items() if k != "id"} == {k: v for k, v in old.items() if k != "id"}, (s["spec3_id"], "request differs from SPEC3's")
        rows.append({"kind": "spec3_same_token", "group": "i", "text": s["passages"], "tok": s["tok"], "doc": s["doc"],
                     "token_strings": [BB.marked_string(p) for p in s["passages"]],
                     "key": {"spec3_id": s["spec3_id"], "source": s["source"], "pole": s["pole"], "layer": s["layer"], "band": s["band"],
                             "tercile": s["tercile"], "token_id": s["token_id"], "token_string": s["token_string"]}})
    for s in items["same_doc"]:
        text = [corpus.marked(int(x["tok"])) for x in s["contexts"]]
        for x, t in zip(s["contexts"], text):
            assert BB.marked_string(t) == x["token_string"] == s["token_string"] and x["doc"] == s["doc"], (s["from_set"], x, t[-120:])
        rows.append({"kind": "same_doc", "group": "ii", "text": text, "tok": [int(x["tok"]) for x in s["contexts"]],
                     "doc": [int(x["doc"]) for x in s["contexts"]], "token_strings": [x["token_string"] for x in s["contexts"]],
                     "key": {"from_set": s["from_set"], "source": s["source"], "pole": s["pole"], "layer": s["layer"], "band": s["band"],
                             "token_string": s["token_string"], "ranks": [int(x["rank"]) for x in s["contexts"]], "n_matching": s["n_matching"],
                             "n_cluster": s["n_cluster"], "min_gap_tokens": s["min_gap_tokens"],
                             "is_e0_same_token_control": s["is_e0_same_token_control"]}})
    cnt = collections.Counter(r["kind"] for r in rows)
    assert cnt == {"spec3_same_token": 30, "same_doc": 30}, cnt
    assert all(JI.MIN_SIDE <= len(r["text"]) <= JI.CAP for r in rows)
    n = len(rows)

    # ------------------------------------------------------------------------ ids, requests and keys
    number = np.random.default_rng(SEED).permutation(n)
    reqs, keys = [], []
    for i, r in enumerate(rows):
        rid = f"judge:{PREFIX}:{number[i]:06d}"
        reqs.append(make(rid, r["text"]))
        keys.append({"id": rid, "kind": r["kind"], "group": r["group"], "constructed": "coherent", "n": len(r["text"]), **r["key"],
                     "tok": r["tok"], "doc": r["doc"], "token_strings": r["token_strings"]})
    by_id = sorted(range(n), key=lambda i: reqs[i]["id"])
    for path, rs in ((req_path, [reqs[i] for i in by_id]), (key_path, [keys[i] for i in by_id])):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs), encoding="utf-8")

    # ------------------------------------------------------------------------ manifest with the token and dollar estimate (judge_items' formula)
    tin = np.array([len(q["system"]) + len(q["user"]) for q in reqs]) / JI.CHARS_PER_TOKEN
    out_expected = JI.OUT_EXPECTED_V2
    est = {"chars_per_token": JI.CHARS_PER_TOKEN, "input_tokens_total": int(tin.sum()), "input_tokens_per_request_mean": float(tin.mean()),
           "input_tokens_per_request_max": float(tin.max()), "output_tokens_per_request_expected": out_expected, "output_tokens_per_request_high": JI.OUT_HIGH,
           "dollars_expected": float(tin.sum() / 1e6 * JI.PRICE_IN + n * out_expected / 1e6 * JI.PRICE_OUT),
           "dollars_high": float(tin.sum() / 1e6 * JI.PRICE_IN + n * JI.OUT_HIGH / 1e6 * JI.PRICE_OUT),
           "dollars_ceiling_max_tokens": float(tin.sum() / 1e6 * JI.PRICE_IN + n * JI.MAX_TOKENS / 1e6 * JI.PRICE_OUT),
           "prices": f"${JI.PRICE_IN} / ${JI.PRICE_OUT} per M input / output tokens (Sonnet 5.5 Batch); input counted uncached",
           "calibration_phase0": usage_calibration(json.loads((BB.PHASE0 / "manifest.json").read_text())["estimate"]["input_tokens_total"],
                                                   BB.PHASE0 / "explain/responses/reuse3-coherence.usage.jsonl", "SPEC3 Stage 1, chars/2.54 estimate against billed"),
           "calibration_e0": usage_calibration(e0_man["estimate"]["input_tokens_total"], E0 / "explain/responses/inst0-coherence.usage.jsonl",
                                               "E0 (1,187 requests, 1,186 answered), chars/2.54 estimate against billed")}
    by_band = {k: dict(sorted(collections.Counter(x["band"] for x in keys if x["kind"] == k).items())) for k in cnt}
    man = {"batch": BATCH, "n_requests": n, "counts": dict(cnt), "counts_by_band": by_band, "question": JI.COH_QUESTION,
           "window": {"before": BB.WINDOW[0], "after": BB.WINDOW[1]}, "system": JI.COH_SYSTEM, "format_line": JI.COH_FORMAT, "schema": JI.COH_SCHEMA,
           "max_tokens": JI.MAX_TOKENS, "seed": SEED,
           "order": f"canonical order: spec3_same_token (SPEC3 id order), same_doc (items order); id rng numpy default_rng(seed {SEED}): permutation -> "
                    f"judge:{PREFIX}:<6 digits>; one set per request",
           "text": {"spec3_same_token": "SPEC3's passages verbatim; user text and the whole request (id aside) asserted equal to SPEC3's",
                    "same_doc": f"judge_items.Corpus.marked at {BB.WINDOW[0]}/{BB.WINDOW[1]}, marked token checked against the items",
                    "corpus_sha256": corpus.sha},
           "settings": {"path": JI.rel(a.settings), "sha256": JI.sha256(a.settings), "model": model, "effort": settings["effort"], "temperature": temp},
           "items": {"path": JI.rel(a.items), "sha256": JI.sha256(a.items)},
           "spec3_requests": {"path": JI.rel(BB.SPEC3_REQ), "sha256": JI.sha256(BB.SPEC3_REQ)},
           "imports": {"studies/reuse/scripts/judge_items.py": JI.sha256(JI.__file__), "infra/pg/neurons_llm.py": JI.sha256(REPO / "infra/pg/neurons_llm.py"),
                       "studies/instruments/scripts/build_items_e0b.py": JI.sha256(BB.__file__)},
           "requests": {"path": JI.rel(req_path), "sha256": JI.sha256(req_path)}, "keys": {"path": JI.rel(key_path), "sha256": JI.sha256(key_path)},
           "estimate": est, "spec": "studies/instruments/SPEC_instruments.md, After freeze 0: E0 unblinded (E0b)"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{n} requests ({dict(cnt)}), by band {by_band}; group i user text byte-identical to SPEC3's on 30 of 30; "
          f"{sum(len(r['text']) for r in rows if r['group'] == 'ii')} group ii marked tokens equal the items' strings")
    print(f"input {est['input_tokens_total']:,} tokens ({est['input_tokens_per_request_mean']:.0f} mean, {est['input_tokens_per_request_max']:.0f} max per request, "
          f"{JI.CHARS_PER_TOKEN} chars/token); output {out_expected} expected / {JI.OUT_HIGH} high per request; ${est['dollars_expected']:.2f} expected, "
          f"${est['dollars_high']:.2f} high, ${est['dollars_ceiling_max_tokens']:.2f} if every reply used max_tokens {JI.MAX_TOKENS}")
    for c in (est["calibration_phase0"], est["calibration_e0"]):
        print(f"calibration, {c['what']}: billed input / estimated {c['billed_over_estimated_input']:.3f}; billed output "
              f"{c['billed_output_tokens_per_request_mean']:.0f} per request over {c['n_requests']}")
    print("JUDGE_ITEMS_E0B_OK", JI.rel(req_path), "model from settings:", model)


if __name__ == "__main__":
    main()
