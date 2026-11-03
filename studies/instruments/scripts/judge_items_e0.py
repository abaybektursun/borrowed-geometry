"""INSTRUMENTS E0 request set (studies/instruments/SPEC_instruments.md §5.2, the reader). Builds the request file for `neurons_llm.py run-batch`;
sends nothing. A thin adapter over studies/reuse/scripts/judge_items.py (imported, not edited): the SPEC3 Stage 1 coherence question verbatim, its
system line, format line, schema, max_tokens, the 64/16 render (judge_items.Corpus.marked), make_request, and the token and dollar estimate.

    <harvest venv python> studies/instruments/scripts/judge_items_e0.py
        # reads studies/instruments/inputs/e0_items.json; writes studies/instruments/results/e0/explain/requests/inst0-coherence.jsonl,
        # results/e0/keys/inst0-coherence.jsonl and results/e0/manifest.json

Items in canonical order: the real sets (e0_items.json order, each its first 12 contexts by rank), the same-token controls, the mixed controls.
Ids: numpy default_rng(seed 1) permutation -> judge:inst0:<6 digits>, so an id does not tell its kind; the key is written apart from the requests.
Every rendered passage's marked token must equal the marked-token string the items file records for that context.
Settings: model, temperature and effort from infra/pg/settings/anthropic_sonnet55_high.json (the judge role); no model name is typed here.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
import judge_items as JI  # noqa: E402

BATCH, PREFIX, SEED = "inst0-coherence", "inst0", 1
WINDOW = JI.MODES["coherence"][1]                       # (64, 16), SPEC3 Stage 1
PHASE0 = REPO / "studies/reuse/results/phase0/coherence"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e0_items.json"))
    ap.add_argument("--corpus", default="/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus")
    ap.add_argument("--settings", default=str(REPO / "infra/pg/settings/anthropic_sonnet55_high.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e0"))
    a = ap.parse_args()
    assert WINDOW == (64, 16), WINDOW
    assert f'Question, fixed: "{JI.COH_QUESTION}"' in (REPO / "studies/reuse/SPEC3_phase0.md").read_text(), "the coherence question differs from SPEC3 §3"
    out = pathlib.Path(a.out)
    req_path, key_path = out / "explain" / "requests" / f"{BATCH}.jsonl", out / "keys" / f"{BATCH}.jsonl"
    assert not req_path.exists() and not key_path.exists(), f"{out}: a request set is already there; remove it to rebuild"
    items, settings = json.loads(pathlib.Path(a.items).read_text()), json.loads(pathlib.Path(a.settings).read_text())
    assert settings["backend"] == "anthropic" and settings["effort"] == "high", (a.settings, settings["backend"], settings["effort"])
    corpus = JI.Corpus(pathlib.Path(a.corpus), *WINDOW)
    assert corpus.sha == items["corpus_sha256"], (corpus.sha, items["corpus_sha256"], "the corpus differs from the one the items were built on")

    # ------------------------------------------------------------------------ rows, canonical order
    rows = []
    for s in items["sets"]:
        rows.append({"kind": "real", "constructed": None, "ctx": s["contexts"][:items["cap"]],
                     "key": {"set_id": s["set_id"], "source": s["source"], "member_of": s["member_of"], "pole": s["pole"], "layer": s["layer"],
                             "band": s["band"], "c": s["c"], "name": s["name"], "echo": s["echo"], "n_contexts": s["n_contexts"]}})
    for c in items["controls"]:
        rows.append({"kind": c["kind"], "constructed": c["constructed"], "ctx": c["contexts"],
                     "key": {"band": c["band"], "from_sets": c["from_sets"], "pole": c["pole"], "token_string": c["token_string"],
                             **({"from_side": [x["side"] for x in c["contexts"]]} if c["kind"] == "mixed" else {})}})
    cnt = collections.Counter(r["kind"] for r in rows)
    assert cnt["same_token"] == cnt["mixed"] == JI.N_CONTROL and cnt["real"] == len(items["sets"]), cnt
    n = len(rows)

    # ------------------------------------------------------------------------ text: rendered, the marked token checked against the items
    for r in rows:
        assert JI.MIN_SIDE <= len(r["ctx"]) <= JI.CAP, (r["key"], len(r["ctx"]))
        r["text"] = [corpus.marked(int(x["tok"])) for x in r["ctx"]]
        for x, t in zip(r["ctx"], r["text"]):
            assert t.count("⟦") == 1 and t.split("⟦", 1)[1].rsplit("⟧", 1)[0] == x["token_string"], (r["key"], x, t[-120:])

    # ------------------------------------------------------------------------ ids, requests and keys
    number = np.random.default_rng(SEED).permutation(n)
    reqs, keys = [], []
    for i, r in enumerate(rows):
        rid = f"judge:{PREFIX}:{number[i]:06d}"
        reqs.append(JI.make_request(rid, "judge", settings["models"]["judge"], settings["temperature"], JI.MAX_TOKENS, JI.COH_SYSTEM,
                                    JI.coh_user_text(JI.COH_QUESTION, r["text"]), JI.COH_SCHEMA))
        keys.append({"id": rid, "kind": r["kind"], "constructed": r["constructed"], "n": len(r["ctx"]), **r["key"],
                     "tok": [int(x["tok"]) for x in r["ctx"]], "doc": [int(x["doc"]) for x in r["ctx"]],
                     "token_strings": [x["token_string"] for x in r["ctx"]]})
    by_id = sorted(range(n), key=lambda i: reqs[i]["id"])
    for path, rs in ((req_path, [reqs[i] for i in by_id]), (key_path, [keys[i] for i in by_id])):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs), encoding="utf-8")

    # ------------------------------------------------------------------------ manifest with the token and dollar estimate (judge_items' formula)
    chars = np.array([len(q["system"]) + len(q["user"]) for q in reqs])
    tin = chars / JI.CHARS_PER_TOKEN
    out_expected = JI.OUT_EXPECTED_V2
    est = {"chars_per_token": JI.CHARS_PER_TOKEN, "input_tokens_total": int(tin.sum()), "input_tokens_per_request_mean": float(tin.mean()),
           "input_tokens_per_request_max": float(tin.max()), "output_tokens_per_request_expected": out_expected, "output_tokens_per_request_high": JI.OUT_HIGH,
           "dollars_expected": float(tin.sum() / 1e6 * JI.PRICE_IN + n * out_expected / 1e6 * JI.PRICE_OUT),
           "dollars_high": float(tin.sum() / 1e6 * JI.PRICE_IN + n * JI.OUT_HIGH / 1e6 * JI.PRICE_OUT),
           "dollars_ceiling_max_tokens": float(tin.sum() / 1e6 * JI.PRICE_IN + n * JI.MAX_TOKENS / 1e6 * JI.PRICE_OUT),
           "prices": f"${JI.PRICE_IN} / ${JI.PRICE_OUT} per M input / output tokens (Sonnet 5.5 Batch); input counted uncached: the shared prefix before "
                     "'Record A:' is under the cacheable minimum"}
    p0_man = json.loads((PHASE0 / "manifest.json").read_text())
    p0_use = [json.loads(x) for x in (PHASE0 / "explain/responses/reuse3-coherence.usage.jsonl").read_text().splitlines() if x.strip()]
    billed_in = sum(u["prompt_tokens"] + (u["cache_creation_input_tokens"] or 0) + (u["cache_read_input_tokens"] or 0) for u in p0_use)
    billed_out = sum(u["completion_tokens"] for u in p0_use)
    est["calibration_phase0"] = {"what": "SPEC3 Stage 1 (same question, window, render, model and effort): its chars/2.54 estimate against its billed usage",
                                 "estimated_input_tokens": p0_man["estimate"]["input_tokens_total"], "billed_input_tokens": billed_in,
                                 "billed_over_estimated_input": billed_in / p0_man["estimate"]["input_tokens_total"],
                                 "billed_output_tokens_per_request_mean": billed_out / len(p0_use), "n_requests": len(p0_use)}
    cnt_band = {k: dict(sorted(collections.Counter(x["band"] for x, r in zip(keys, rows) if r["kind"] == k).items())) for k in cnt}
    man = {"batch": BATCH, "n_requests": n, "counts": dict(cnt), "counts_by_band": cnt_band, "question": JI.COH_QUESTION,
           "window": {"before": WINDOW[0], "after": WINDOW[1]}, "system": JI.COH_SYSTEM, "format_line": JI.COH_FORMAT, "schema": JI.COH_SCHEMA,
           "max_tokens": JI.MAX_TOKENS, "seed": SEED,
           "order": f"canonical order: real sets (items order), same_token, mixed; id rng numpy default_rng(seed {SEED}): permutation -> id numbers "
                    f"judge:{PREFIX}:<6 digits>; one set per request",
           "text": {"render": f"judge_items.Corpus.marked (neurons_explain.render before={WINDOW[0]}, after={WINDOW[1]}): ⟦ ⟧ around the token, ↵ for a line break",
                    "marked_token_checked_against_items": sum(len(r["ctx"]) for r in rows), "corpus": a.corpus, "corpus_sha256": corpus.sha},
           "settings": {"path": JI.rel(a.settings), "sha256": JI.sha256(a.settings), "model": settings["models"]["judge"], "effort": settings["effort"],
                        "temperature": settings["temperature"]},
           "items": {"path": JI.rel(a.items), "sha256": JI.sha256(a.items)},
           "imports": {"studies/reuse/scripts/judge_items.py": JI.sha256(JI.__file__), "infra/pg/neurons_llm.py": JI.sha256(REPO / "infra/pg/neurons_llm.py"),
                       "studies/reuse/SPEC3_phase0.md": JI.sha256(REPO / "studies/reuse/SPEC3_phase0.md")},
           "requests": {"path": JI.rel(req_path), "sha256": JI.sha256(req_path)}, "keys": {"path": JI.rel(key_path), "sha256": JI.sha256(key_path)},
           "estimate": est,
           "samples": {k: {"id": reqs[i]["id"], "user_head": reqs[i]["user"][:600]} for k in cnt for i in [next(i for i, r in enumerate(rows) if r["kind"] == k)]},
           "spec": "studies/instruments/SPEC_instruments.md §5.2 (E0)"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    c = est["calibration_phase0"]
    print(f"{n} requests ({dict(cnt)}), by band {cnt_band}; {man['text']['marked_token_checked_against_items']} marked tokens equal the items' strings")
    print(f"input {est['input_tokens_total']:,} tokens ({est['input_tokens_per_request_mean']:.0f} mean, {est['input_tokens_per_request_max']:.0f} max per request, "
          f"{JI.CHARS_PER_TOKEN} chars/token); output {out_expected} expected / {JI.OUT_HIGH} high per request; ${est['dollars_expected']:.2f} expected, "
          f"${est['dollars_high']:.2f} high, ${est['dollars_ceiling_max_tokens']:.2f} if every reply used max_tokens {JI.MAX_TOKENS}")
    print(f"calibration on SPEC3 Stage 1: billed input / estimated input {c['billed_over_estimated_input']:.3f} ({c['billed_input_tokens']:,} / "
          f"{c['estimated_input_tokens']:,}); billed output {c['billed_output_tokens_per_request_mean']:.0f} per request over {c['n_requests']}")
    print("JUDGE_ITEMS_E0_OK", JI.rel(req_path))


if __name__ == "__main__":
    main()
