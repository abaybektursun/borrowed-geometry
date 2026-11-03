"""INSTRUMENTS E3r request set (studies/instruments/SPEC_instruments.md §5.2, the reader; E3's reader stage). Builds the request file for
`neurons_llm.py run-batch`; sends nothing. The same adapter as judge_items_e0.py over studies/reuse/scripts/judge_items.py (imported, not edited):
SPEC3 Stage 1's question, system line, format line, schema, max_tokens and 64/16 render; model, temperature and effort from
infra/pg/settings/anthropic_sonnet55_high.json, asserted equal to E0's manifest (no model name is typed here).

    <harvest venv python> studies/instruments/scripts/judge_items_e3r.py
        # reads studies/instruments/inputs/e3r_items.json; writes studies/instruments/results/e3r/explain/requests/inst3r-coherence.jsonl,
        # results/e3r/keys/inst3r-coherence.jsonl and results/e3r/manifest.json

Items in canonical order: the driver sets (e3r_items.json order, each its first 12 contexts by rank), the same_doc controls, the mixed controls.
Ids: numpy default_rng(seed 3) permutation -> judge:inst3r:<6 digits>, so an id does not tell its kind; the key is written apart from the requests.
Every rendered passage's marked token must equal the marked-token string the items file records for that context.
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
import judge_items_e0b as JB  # noqa: E402

BATCH, PREFIX, SEED = "inst3r-coherence", "inst3r", 3
WINDOW = JI.MODES["coherence"][1]                       # (64, 16), SPEC3 Stage 1
INST = REPO / "studies/instruments"
E0, E0B = INST / "results/e0", INST / "results/e0b"
REAL_KEY = ("set_id", "pole", "layer", "band", "cluster_bank", "sources", "v", "n_contexts", "read_ranks", "n_distinct_token_strings",
            "n_distinct_token_strings_all", "best_c", "best_jaccard", "coincides", "coincides_with", "coincides_with_labelled_set", "identical_read_set")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(INST / "inputs/e3r_items.json"))
    ap.add_argument("--corpus", default=str(JB.BB.CORPUS))
    ap.add_argument("--settings", default=str(REPO / "infra/pg/settings/anthropic_sonnet55_high.json"))
    ap.add_argument("--out", default=str(INST / "results/e3r"))
    a = ap.parse_args()
    assert WINDOW == (64, 16), WINDOW
    assert f'Question, fixed: "{JI.COH_QUESTION}"' in (REPO / "studies/reuse/SPEC3_phase0.md").read_text(), "the coherence question differs from SPEC3 §3"
    out = pathlib.Path(a.out)
    req_path, key_path = out / "explain" / "requests" / f"{BATCH}.jsonl", out / "keys" / f"{BATCH}.jsonl"
    assert not req_path.exists() and not key_path.exists(), f"{out}: a request set is already there; remove it to rebuild"
    items, settings = json.loads(pathlib.Path(a.items).read_text()), json.loads(pathlib.Path(a.settings).read_text())
    assert settings["backend"] == "anthropic" and settings["effort"] == "high", (a.settings, settings["backend"], settings["effort"])
    e0_man = json.loads((E0 / "manifest.json").read_text())
    model, temp = settings["models"]["judge"], settings["temperature"]
    assert (model, temp, settings["effort"]) == (e0_man["settings"]["model"], e0_man["settings"]["temperature"], e0_man["settings"]["effort"]), "settings differ from E0's"
    assert (e0_man["question"], e0_man["system"], e0_man["format_line"], e0_man["schema"], e0_man["max_tokens"]) == \
           (JI.COH_QUESTION, JI.COH_SYSTEM, JI.COH_FORMAT, JI.COH_SCHEMA, JI.MAX_TOKENS), "question, system, format, schema or max_tokens differ from E0's"
    corpus = JI.Corpus(pathlib.Path(a.corpus), *WINDOW)
    assert corpus.sha == items["corpus_sha256"], (corpus.sha, items["corpus_sha256"], "the corpus differs from the one the items were built on")

    # ------------------------------------------------------------------------ rows, canonical order
    rows = []
    for s in items["sets"]:
        rows.append({"kind": "real", "constructed": None, "ctx": s["contexts"][:items["cap"]], "key": {k: s[k] for k in REAL_KEY}})
    for c in items["controls"]:
        extra = {"from_side": [x["side"] for x in c["contexts"]], "from_poles": [x["pole"] for x in c["contexts"]]} if c["kind"] == "mixed" else \
                {k: c[k] for k in ("doc", "n_matching", "n_cluster", "min_gap_tokens", "pole_in_e0b_group_ii", "equal_to_e0b_set")}
        rows.append({"kind": c["kind"], "constructed": c["constructed"], "ctx": c["contexts"],
                     "key": {"band": c["band"], "from_sets": c["from_sets"], "pole": c["pole"], "token_string": c["token_string"], **extra}})
    cnt = collections.Counter(r["kind"] for r in rows)
    assert cnt["same_doc"] == cnt["mixed"] == JI.N_CONTROL and cnt["real"] == len(items["sets"]), cnt
    n = len(rows)

    # ------------------------------------------------------------------------ text: rendered, the marked token checked against the items
    for r in rows:
        assert JI.MIN_SIDE <= len(r["ctx"]) <= JI.CAP, (r["key"], len(r["ctx"]))
        r["text"] = [corpus.marked(int(x["tok"])) for x in r["ctx"]]
        for x, t in zip(r["ctx"], r["text"]):
            assert JB.BB.marked_string(t) == x["token_string"], (r["key"], x, t[-120:])

    # ------------------------------------------------------------------------ ids, requests and keys
    number = np.random.default_rng(SEED).permutation(n)
    reqs, keys = [], []
    for i, r in enumerate(rows):
        rid = f"judge:{PREFIX}:{number[i]:06d}"
        reqs.append(JI.make_request(rid, "judge", model, temp, JI.MAX_TOKENS, JI.COH_SYSTEM, JI.coh_user_text(JI.COH_QUESTION, r["text"]), JI.COH_SCHEMA))
        keys.append({"id": rid, "kind": r["kind"], "constructed": r["constructed"], "n": len(r["ctx"]), **r["key"],
                     "tok": [int(x["tok"]) for x in r["ctx"]], "doc": [int(x["doc"]) for x in r["ctx"]],
                     "token_strings": [x["token_string"] for x in r["ctx"]]})
    by_id = sorted(range(n), key=lambda i: reqs[i]["id"])
    for path, rs in ((req_path, [reqs[i] for i in by_id]), (key_path, [keys[i] for i in by_id])):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs), encoding="utf-8")

    # ------------------------------------------------------------------------ manifest with the token and dollar estimate (judge_items' formula)
    tin = np.array([len(q["system"]) + len(q["user"]) for q in reqs]) / JI.CHARS_PER_TOKEN
    out_expected = JI.OUT_EXPECTED_V2
    e0b_man = json.loads((E0B / "manifest.json").read_text())
    est = {"chars_per_token": JI.CHARS_PER_TOKEN, "input_tokens_total": int(tin.sum()), "input_tokens_per_request_mean": float(tin.mean()),
           "input_tokens_per_request_max": float(tin.max()), "output_tokens_per_request_expected": out_expected, "output_tokens_per_request_high": JI.OUT_HIGH,
           "dollars_expected": float(tin.sum() / 1e6 * JI.PRICE_IN + n * out_expected / 1e6 * JI.PRICE_OUT),
           "dollars_high": float(tin.sum() / 1e6 * JI.PRICE_IN + n * JI.OUT_HIGH / 1e6 * JI.PRICE_OUT),
           "dollars_ceiling_max_tokens": float(tin.sum() / 1e6 * JI.PRICE_IN + n * JI.MAX_TOKENS / 1e6 * JI.PRICE_OUT),
           "prices": f"${JI.PRICE_IN} / ${JI.PRICE_OUT} per M input / output tokens (Sonnet 5.5 Batch); input counted uncached",
           "calibration_phase0": JB.usage_calibration(json.loads((JB.BB.PHASE0 / "manifest.json").read_text())["estimate"]["input_tokens_total"],
                                                      JB.BB.PHASE0 / "explain/responses/reuse3-coherence.usage.jsonl", "SPEC3 Stage 1, chars/2.54 estimate against billed"),
           "calibration_e0": JB.usage_calibration(e0_man["estimate"]["input_tokens_total"], E0 / "explain/responses/inst0-coherence.usage.jsonl",
                                                  "E0, chars/2.54 estimate against billed"),
           "calibration_e0b": JB.usage_calibration(e0b_man["estimate"]["input_tokens_total"], E0B / "explain/responses/inst0b-retest.usage.jsonl",
                                                   "E0b, chars/2.54 estimate against billed")}
    by_band = {k: dict(sorted(collections.Counter(x["band"] for x in keys if x["kind"] == k).items())) for k in cnt}
    man = {"batch": BATCH, "n_requests": n, "counts": dict(cnt), "counts_by_band": by_band, "question": JI.COH_QUESTION,
           "window": {"before": WINDOW[0], "after": WINDOW[1]}, "system": JI.COH_SYSTEM, "format_line": JI.COH_FORMAT, "schema": JI.COH_SCHEMA,
           "max_tokens": JI.MAX_TOKENS, "seed": SEED,
           "order": f"canonical order: driver sets (items order), same_doc, mixed; id rng numpy default_rng(seed {SEED}): permutation -> id numbers "
                    f"judge:{PREFIX}:<6 digits>; one set per request",
           "text": {"render": f"judge_items.Corpus.marked at {WINDOW[0]}/{WINDOW[1]}: ⟦ ⟧ around the token, ↵ for a line break",
                    "marked_token_checked_against_items": sum(len(r["ctx"]) for r in rows), "corpus": a.corpus, "corpus_sha256": corpus.sha},
           "settings": {"path": JI.rel(a.settings), "sha256": JI.sha256(a.settings), "model": model, "effort": settings["effort"], "temperature": temp},
           "items": {"path": JI.rel(a.items), "sha256": JI.sha256(a.items)},
           "imports": {"studies/reuse/scripts/judge_items.py": JI.sha256(JI.__file__), "infra/pg/neurons_llm.py": JI.sha256(REPO / "infra/pg/neurons_llm.py"),
                       "studies/instruments/scripts/judge_items_e0b.py": JI.sha256(JB.__file__)},
           "requests": {"path": JI.rel(req_path), "sha256": JI.sha256(req_path)}, "keys": {"path": JI.rel(key_path), "sha256": JI.sha256(key_path)},
           "estimate": est,
           "samples": {k: {"id": reqs[i]["id"], "user_head": reqs[i]["user"][:600]} for k in cnt for i in [next(i for i, r in enumerate(rows) if r["kind"] == k)]},
           "spec": "studies/instruments/SPEC_instruments.md §5.2 (E3's reader stage), After freeze 0b"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{n} requests ({dict(cnt)}), by band {by_band}; {man['text']['marked_token_checked_against_items']} marked tokens equal the items' strings")
    print(f"input {est['input_tokens_total']:,} tokens ({est['input_tokens_per_request_mean']:.0f} mean, {est['input_tokens_per_request_max']:.0f} max per request, "
          f"{JI.CHARS_PER_TOKEN} chars/token); output {out_expected} expected / {JI.OUT_HIGH} high per request; ${est['dollars_expected']:.2f} expected, "
          f"${est['dollars_high']:.2f} high, ${est['dollars_ceiling_max_tokens']:.2f} if every reply used max_tokens {JI.MAX_TOKENS}")
    for c in (est["calibration_phase0"], est["calibration_e0"], est["calibration_e0b"]):
        print(f"calibration, {c['what']}: billed input / estimated {c['billed_over_estimated_input']:.3f}; billed output "
              f"{c['billed_output_tokens_per_request_mean']:.0f} per request over {c['n_requests']}")
    print("JUDGE_ITEMS_E3R_OK", JI.rel(req_path), "model from settings:", model)


if __name__ == "__main__":
    main()
