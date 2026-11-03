"""INSTRUMENTS E0b items (studies/instruments/SPEC_instruments.md, "After freeze 0: E0 unblinded", the E0b paragraph). Offline: JSON and the local
corpus copy's tokens and tokenizer; no model, no API.

    <harvest venv python> studies/instruments/scripts/build_items_e0b.py     # writes studies/instruments/inputs/e0b_items.json

Two control groups, both coherent by construction, for one blind batch with the SPEC3 Stage 1 question and window unchanged:
  spec3_same_token  (group i) SPEC3 Stage 1's 30 same-token sets (results/phase0/coherence keys, kind same_token), their passages copied verbatim
                    from SPEC3's request file: the user text parsed into its bullet lines, rebuilt with judge_items.coh_user_text and asserted
                    byte-identical to SPEC3's; every passage also re-rendered from the corpus (64/16) and asserted equal to the copy.
  same_doc          (group ii) from E0's real sets (inputs/e0_items.json, all contexts of each cluster): a cluster's passages whose marked-token
                    string AND document id are identical, at least 6 of them (the most frequent (string, document) pair; ties by first rank),
                    capped at 12 in rank order. 30 drawn with numpy default_rng(seed 2), at most one per pole, per-band quotas as even as the
                    candidate poles allow (build_items_e0.even_quota; 15 low, 15 deep when the pool allows); per band (low, then deep) one
                    permutation of the candidates sorted by set id, a candidate taken unless its pole is already taken.
Rendering is E0's (judge_items.Corpus.marked at 64/16); the request builder renders group ii and checks each marked token against the items.
"""
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import judge_items as JI  # noqa: E402
import build_items_e0 as B0  # noqa: E402

PHASE0 = REPO / "studies/reuse/results/phase0/coherence"
SPEC3_REQ = PHASE0 / "explain/requests/reuse3-coherence.jsonl"
SPEC3_KEYS = PHASE0 / "keys/reuse3-coherence.jsonl"
E0_ITEMS = REPO / "studies/instruments/inputs/e0_items.json"
CORPUS = B0.CORPUS
OUT = REPO / "studies/instruments/inputs/e0b_items.json"
SEED, N_GROUP, MIN_N, CAP = 2, 30, 6, 12
WINDOW = JI.MODES["coherence"][1]
PREFIX_TEXT = f"{JI.COH_QUESTION}\n{JI.COH_FORMAT}\n\nRecord A:\n"


def split_passages(user: str) -> list:
    """The bullet lines of a coherence request's user text, split on newline only (a passage may hold U+2029); the rebuild must be byte-identical."""
    assert user.startswith(PREFIX_TEXT) and user.endswith("\n"), user[:200]
    lines = user[len(PREFIX_TEXT):-1].split("\n")
    assert all(x.startswith("- ") for x in lines), [x[:40] for x in lines if not x.startswith("- ")]
    ps = [x[2:] for x in lines]
    assert JI.coh_user_text(JI.COH_QUESTION, ps) == user, "the rebuilt user text differs from the request's"
    return ps


def marked_string(passage: str) -> str:
    assert passage.count("⟦") == 1, passage[-120:]
    return passage.split("⟦", 1)[1].rsplit("⟧", 1)[0]


def main():
    assert WINDOW == (64, 16), WINDOW
    corpus = JI.Corpus(CORPUS, *WINDOW)
    doc_of = lambda t: int(np.searchsorted(corpus.offsets, t, side="right") - 1)

    # ------------------------------------------------------------------ group i: SPEC3's 30 same-token sets, verbatim
    keys = [k for k in B0.read_jsonl(SPEC3_KEYS) if k["kind"] == "same_token"]
    assert len(keys) == N_GROUP and all(k["constructed"] == "coherent" for k in keys), len(keys)
    req = {r["id"]: r for r in B0.read_jsonl(SPEC3_REQ)}
    spec3 = []
    for k in sorted(keys, key=lambda k: k["id"]):
        r = req[k["id"]]
        assert (r["system"], r["schema"], r["max_tokens"]) == (JI.COH_SYSTEM, JI.COH_SCHEMA, JI.MAX_TOKENS), k["id"]
        ps = split_passages(r["user"])
        assert len(ps) == k["n"] == len(k["tok"]), (k["id"], len(ps), k["n"])
        for p, t in zip(ps, k["tok"]):
            assert corpus.marked(int(t)) == p, (k["id"], t, "the corpus re-render differs from SPEC3's passage")
            assert int(corpus.tokens[int(t)]) == k["token_id"] and marked_string(p) == k["token_string"], (k["id"], t)
        pole = k["source"].split(":")[0]
        L = B0.parse(pole)[0]
        spec3.append({"group": "spec3_same_token", "spec3_id": k["id"], "source": k["source"], "pole": pole, "layer": L,
                      "band": "low" if L <= 3 else "deep", "tercile": k["tercile"], "token_id": k["token_id"], "token_string": k["token_string"],
                      "n": len(ps), "tok": [int(t) for t in k["tok"]], "doc": [doc_of(int(t)) for t in k["tok"]], "passages": ps,
                      "user_sha256": hashlib.sha256(r["user"].encode()).hexdigest()})

    # ------------------------------------------------------------------ group ii: same token, same document, from E0's real sets
    e0 = json.loads(E0_ITEMS.read_text())
    assert e0["corpus_sha256"] == corpus.sha, "E0's items were built on another corpus"
    st_ctl = {(c["pole"], tuple(x["tok"] for x in c["contexts"])) for c in e0["controls"] if c["kind"] == "same_token"}
    cands, multi = [], 0
    for s in e0["sets"]:
        assert [x["rank"] for x in s["contexts"]] == s["exemplar_ranks"], s["set_id"]
        cnt = collections.Counter((x["token_string"], x["doc"]) for x in s["contexts"])
        multi += sum(v >= MIN_N for v in cnt.values()) > 1
        (ts, d), n_top = cnt.most_common(1)[0]
        if n_top >= MIN_N:
            ctx = [x for x in s["contexts"] if (x["token_string"], x["doc"]) == (ts, d)][:CAP]
            cands.append({"set_id": s["set_id"], "source": s["source"], "pole": s["pole"], "layer": s["layer"], "band": s["band"],
                          "token_string": ts, "doc": d, "n_matching": n_top, "n_cluster": s["n_contexts"], "contexts": ctx})
    cand_poles = {b: len({c["pole"] for c in cands if c["band"] == b}) for b in B0.BANDS}
    quota = B0.even_quota(cand_poles, N_GROUP)
    rng = np.random.default_rng(SEED)
    same_doc = []
    for b in B0.BANDS:
        cb, used = sorted((c for c in cands if c["band"] == b), key=lambda c: c["set_id"]), set()
        for i in rng.permutation(len(cb)):
            if len(used) == quota[b]:
                break
            if cb[i]["pole"] in used:
                continue
            used.add(cb[i]["pole"])
            c = cb[i]
            gaps = np.diff(sorted(x["tok"] for x in c["contexts"]))
            same_doc.append({"group": "same_doc", "from_set": c["set_id"], "source": c["source"], "pole": c["pole"], "layer": c["layer"],
                             "band": b, "token_string": c["token_string"], "doc": c["doc"], "n_matching": c["n_matching"],
                             "n_cluster": c["n_cluster"], "n": len(c["contexts"]), "contexts": c["contexts"], "min_gap_tokens": int(gaps.min()),
                             "is_e0_same_token_control": (c["pole"], tuple(x["tok"] for x in c["contexts"])) in st_ctl})
        assert len(used) == quota[b], (b, len(used), quota[b])
    assert len(same_doc) == N_GROUP and all(MIN_N <= s["n"] <= CAP for s in same_doc)
    assert all(len({x["doc"] for x in s["contexts"]}) == 1 and len({x["token_string"] for x in s["contexts"]}) == 1 for s in same_doc)

    # ------------------------------------------------------------------ counts, sources, write
    span = WINDOW[0] + 1 + WINDOW[1]
    counts = {"spec3_same_token": len(spec3), "spec3_same_token_by_band": dict(collections.Counter(s["band"] for s in spec3)),
              "spec3_same_token_by_tercile": dict(sorted(collections.Counter(s["tercile"] for s in spec3).items())),
              "spec3_same_token_single_document": sum(len(set(s["doc"])) == 1 for s in spec3),
              "same_doc": len(same_doc), "same_doc_by_band": dict(collections.Counter(s["band"] for s in same_doc)),
              "same_doc_by_source": dict(collections.Counter(s["source"] for s in same_doc)),
              "same_doc_candidates": len(cands), "same_doc_candidates_by_band": dict(collections.Counter(c["band"] for c in cands)),
              "same_doc_candidate_poles_by_band": cand_poles, "same_doc_quota": quota,
              "clusters_with_two_qualifying_pairs": multi,
              "same_doc_n_passages": dict(sorted(collections.Counter(s["n"] for s in same_doc).items())),
              f"same_doc_sets_with_overlapping_windows_gap_under_{span}": sum(s["min_gap_tokens"] < span for s in same_doc),
              "same_doc_sets_equal_to_an_e0_same_token_control": sum(s["is_e0_same_token_control"] for s in same_doc),
              "poles_in_both_groups": len({s["pole"] for s in spec3} & {s["pole"] for s in same_doc})}
    inputs = [SPEC3_REQ, SPEC3_KEYS, E0_ITEMS, CORPUS / "manifest.json", CORPUS / "tok/olmo3/tokens.npy", CORPUS / "tok/olmo3/doc_offsets.npy",
              CORPUS / "tok/olmo3/tokenizer/tokenizer.json", CORPUS / "tok/olmo3/tokenizer/tokenizer_config.json",
              pathlib.Path(JI.__file__), pathlib.Path(B0.__file__)]
    rules = {"spec3_same_token": "SPEC3 Stage 1's 30 same-token sets (phase0 coherence keys, kind same_token), passages copied verbatim from its request "
                                 "file; the user text rebuilt from them is byte-identical to SPEC3's and each passage equals its corpus re-render (64/16)",
             "same_doc": f"from E0's real sets (all contexts of a cluster): the most frequent (marked-token string, document id) pair with at least "
                         f"{MIN_N} passages gives one set of those passages, rank order, capped at {CAP}; {N_GROUP} drawn, at most one per pole, "
                         "per-band quotas as even as the candidate poles allow; per band (low, deep) one permutation of the candidates sorted by set "
                         f"id, numpy default_rng(seed {SEED})",
             "band": "low = layers 0 to 3, deep = 4 to 31"}
    obj = {"spec": "studies/instruments/SPEC_instruments.md, After freeze 0: E0 unblinded (E0b)", "script": "studies/instruments/scripts/build_items_e0b.py",
           "seed": SEED, "cap": CAP, "min_contexts": MIN_N, "window": list(WINDOW), "rules": rules, "counts": counts,
           "sources_sha256": {B0.rel(p): B0.sha256(p) for p in inputs}, "corpus_sha256": corpus.sha, "spec3_same_token": spec3, "same_doc": same_doc}
    body = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    OUT.write_bytes(body)
    for k, v in counts.items():
        print(f"{k}: {v}")
    print("E0B_ITEMS_OK", B0.rel(OUT), "sha256", hashlib.sha256(body).hexdigest())


if __name__ == "__main__":
    main()
