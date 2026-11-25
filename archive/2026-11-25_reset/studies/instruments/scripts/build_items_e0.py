"""INSTRUMENTS E0 items (studies/instruments/SPEC_instruments.md §5.2, the reader stage E0). Offline: JSON, npz and the local corpus copy's tokens
and tokenizer; no model, no API.

    <harvest venv python> studies/instruments/scripts/build_items_e0.py     # writes studies/instruments/inputs/e0_items.json and manifest_e0_<sha12>.json

Real sets: every clusterer cluster with at least 6 contexts, sample 0, of
  lowlayer  the low-layer set's 128 poles (studies/reuse/results/lowlayer/clusters/explain/clusters.jsonl); a rank indexes the grid's T_15 topk bank
            (grid/1/out/t15_step1413814/topk/layer_<L>.npz, tok[neuron, 0 for + / 1 for -, rank]), checked equal to the clusterer's own positions.npz
  w4        the third set's poles (studies/reuse/inputs/birthobject_items.json, cases[].pole) and the dating set's (dating_items.json, cases[].pole), their
            partitions in W4's bank o7_s_v2 (clusters.jsonl); a rank indexes W4's positions.npz row, checked equal to the grid's T_15 topk
A set is the cluster's contexts in rank order, capped at 12 by rank (SPEC3's cap); its read ranks are the first 12. Layer band: low = layers 0 to 3,
deep = 4 to 31. Dedup: a set whose (pole, sorted read ranks) equals a set SPEC3 Stage 1 read (results/phase0/coherence keys: the primary O* ceiling
halves and J sets, their tok mapped to ranks through W4's positions row) is dropped and recorded.
Controls, blind in the same batch, one rng seed 1, drawn from the kept E0 sets:
  same_token  coherent by construction: a set's cluster (all its contexts) whose most frequent marked-token string occurs in at least 6 passages gives
              one set of those passages (cap 12, rank order); 30 drawn, at most one per pole, the per-band quotas as even as the candidate poles allow;
              per band one permutation of the candidates sorted by set id, a candidate taken unless its pole is already taken.
  mixed       mixed by construction: per band 15 pairs of sets from two different neurons of that band, no pole used twice, the two first-6-by-rank
              passage lists sharing no marked-token string; per band one permutation of the band's sets sorted by set id, each untaken set paired with
              the first later qualifying set; the 12 passages permuted within the set.
Marked-token string: the corpus tokenizer's decode of the one token, a line break shown as ↵ (judge_items.one_line).
"""
import collections
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
import judge_items as JI  # noqa: E402

HV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest")
EX = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-explain")
W4 = EX / "bank/w4/o7_s_v2/explain"
LOW = REPO / "studies/reuse/results/lowlayer/clusters/explain"
GRID_T15 = HV / "bank/neurons/w3/grid/1/out/t15_step1413814"
CORPUS = HV / "bank/neurons/w1/q4b/1/out/corpus/corpus"
THIRD = REPO / "studies/reuse/inputs/birthobject_items.json"
DATING = REPO / "studies/reuse/inputs/dating_items.json"
PHASE0_KEYS = REPO / "studies/reuse/results/phase0/coherence/keys/reuse3-coherence.jsonl"
OUT = REPO / "studies/instruments/inputs"
MIN_N, CAP, SEED, N_CONTROL, N_MIXED_SIDE = 6, 12, 1, 30, 6
BANDS = ("low", "deep")
POLE = re.compile(r"L(\d+)N(\d+)([+-])")


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    return JI.rel(p)


def parse(pole: str) -> tuple[int, int, str]:
    L, n, s = POLE.fullmatch(pole).groups()
    return int(L), int(n), s


def read_jsonl(p) -> list:
    with open(p, encoding="utf-8") as f:                       # file iteration, as neurons_llm.read_jsonl; str.splitlines also splits at U+2029
        return [json.loads(x) for x in f if x.strip()]


def sample0(path) -> dict:
    rows = [r for r in read_jsonl(path) if int(r["sample"]) == 0]
    out = {r["pole"]: r for r in rows}
    assert len(out) == len(rows), (path, "a pole with two sample-0 rows")
    return out


def even_quota(n_poles: dict, total: int) -> dict:
    """Per-band quotas summing to `total`, as even as the candidate poles allow (judge_items' tercile rule over bands)."""
    quota = {b: 0 for b in BANDS}
    while sum(quota.values()) < total:
        room = [b for b in BANDS if quota[b] < n_poles[b]]
        assert room, (n_poles, f"fewer than {total} poles can supply a control")
        quota[min(room, key=lambda b: (quota[b], BANDS.index(b)))] += 1
    return quota


def main():
    corpus = JI.Corpus(CORPUS, 64, 16)
    tok_string = lambda t: JI.one_line(corpus.tok.decode([int(corpus.tokens[t])]))
    doc_of = lambda t: int(np.searchsorted(corpus.offsets, t, side="right") - 1)
    grid = {}

    def grid_row(pole):
        L, n, s = parse(pole)
        if L not in grid:
            grid[L] = np.load(GRID_T15 / "topk" / f"layer_{L:02d}.npz")["tok"]
        return grid[L][n, 0 if s == "+" else 1]

    # ------------------------------------------------------------------ the pole lists and their 50 positions per rank
    low = sample0(LOW / "clusters.jsonl")
    low_pos = dict(zip(json.loads((LOW / "positions_poles.json").read_text()), np.load(LOW / "positions.npz")["tok"]))
    assert set(low) == set(low_pos) and len(low) == 128, (len(low), len(low_pos))
    w4 = sample0(W4 / "clusters.jsonl")
    w4_pos = dict(zip(json.loads((W4 / "positions_poles.json").read_text()), np.load(W4 / "positions.npz")["tok"]))
    member = collections.defaultdict(list)
    for name, path in (("third", THIRD), ("dating", DATING)):
        for p in sorted({c["pole"] for c in json.loads(path.read_text())["cases"]}):
            member[p].append(name)
    assert set(member) <= set(w4) and set(member) <= set(w4_pos), sorted(set(member) - set(w4) - set(w4_pos))[:5]
    assert not set(member) & set(low), "a pole is in both the low-layer set and the third or dating set"
    pos = {}
    for src, poles, own in (("lowlayer", sorted(low), low_pos), ("w4", sorted(member), w4_pos)):
        for p in poles:
            g = grid_row(p)
            assert g.shape == (50,) and np.array_equal(g, own[p]), (src, p, "the clusterer's positions differ from the grid's T_15 topk")
            pos[p] = [int(t) for t in g]

    # ------------------------------------------------------------------ the sets SPEC3 Stage 1 read (dedup)
    read = {}
    p0 = read_jsonl(PHASE0_KEYS)
    for k in p0:
        if k["kind"] not in ("J", "ceiling_half"):
            continue
        pole = k["source"].split(":")[0] if k["kind"] == "J" else k["source"].split("__")[0]
        rank_of = {t: r for r, t in enumerate(w4_pos[pole])}
        key = (pole, tuple(sorted(rank_of[int(t)] for t in k["tok"])))
        read.setdefault(key, []).append({"id": k["id"], "kind": k["kind"], "source": k["source"]})
    n_read = collections.Counter(k["kind"] for k in p0)
    assert (n_read["J"], n_read["ceiling_half"]) == (150, 258), n_read

    # ------------------------------------------------------------------ real sets
    sets, dropped, small = [], [], collections.Counter()
    for src, table in (("lowlayer", low), ("w4", w4)):
        poles = sorted(low) if src == "lowlayer" else sorted(member)
        for p in poles:
            L, n, s = parse(p)
            for c in table[p]["clusters"]:
                ranks = sorted(int(r) for r in c["exemplar_ranks"])
                assert len(set(ranks)) == len(ranks) and all(0 <= r < 50 for r in ranks), (p, c["c"])
                if len(ranks) < MIN_N:
                    small[src] += 1
                    continue
                ctx = [{"rank": r, "tok": pos[p][r], "doc": doc_of(pos[p][r]), "token_id": int(corpus.tokens[pos[p][r]]),
                        "token_string": tok_string(pos[p][r])} for r in ranks]
                row = {"set_id": f"{src}:{p}:c{c['c']}", "source": src, "member_of": ["lowlayer"] if src == "lowlayer" else member[p], "pole": p,
                       "layer": L, "neuron": n, "sign": s, "band": "low" if L <= 3 else "deep", "c": int(c["c"]), "name": c["name"],
                       "echo": bool(c["echo"]), "exemplar_ranks": ranks, "n_contexts": len(ranks), "read_ranks": ranks[:CAP], "contexts": ctx}
                hit = read.get((p, tuple(ranks[:CAP])))
                if hit:
                    dropped.append({"set_id": row["set_id"], "pole": p, "read_ranks": ranks[:CAP], "phase0": hit})
                    continue
                sets.append(row)
    assert len({r["set_id"] for r in sets}) == len(sets)

    # ------------------------------------------------------------------ controls (one rng, seed 1)
    rng = np.random.default_rng(SEED)
    cands = []
    for r in sets:
        cnt = collections.Counter(x["token_string"] for x in r["contexts"])
        top, n_top = cnt.most_common(1)[0]
        if n_top >= MIN_N:
            cands.append({"set_id": r["set_id"], "pole": r["pole"], "band": r["band"], "token_string": top,
                          "contexts": [x for x in r["contexts"] if x["token_string"] == top][:CAP]})
    cand_poles = {b: len({c["pole"] for c in cands if c["band"] == b}) for b in BANDS}
    st_quota = even_quota(cand_poles, N_CONTROL)
    controls = []
    for b in BANDS:
        cb, used = sorted((c for c in cands if c["band"] == b), key=lambda c: c["set_id"]), set()
        for i in rng.permutation(len(cb)):
            if len(used) == st_quota[b]:
                break
            if cb[i]["pole"] in used:
                continue
            used.add(cb[i]["pole"])
            controls.append({"kind": "same_token", "constructed": "coherent", "band": b, "from_sets": [cb[i]["set_id"]], "pole": cb[i]["pole"],
                             "token_string": cb[i]["token_string"], "contexts": cb[i]["contexts"]})
        assert len(used) == st_quota[b], (b, len(used), st_quota[b])
    mx_quota = even_quota({b: len({r["pole"] for r in sets if r["band"] == b}) // 2 for b in BANDS}, N_CONTROL)
    for b in BANDS:
        sb, used, pairs = sorted((r for r in sets if r["band"] == b), key=lambda r: r["set_id"]), set(), []
        perm = list(rng.permutation(len(sb)))
        for ii, i in enumerate(perm):
            if len(pairs) == mx_quota[b]:
                break
            a = sb[i]
            if a["pole"] in used:
                continue
            sa = {x["token_string"] for x in a["contexts"][:N_MIXED_SIDE]}
            for j in perm[ii + 1:]:
                o = sb[j]
                if o["pole"] in used or (o["layer"], o["neuron"]) == (a["layer"], a["neuron"]):
                    continue
                if sa & {x["token_string"] for x in o["contexts"][:N_MIXED_SIDE]}:
                    continue
                used |= {a["pole"], o["pole"]}
                pairs.append((a, o))
                break
        assert len(pairs) == mx_quota[b], (b, len(pairs), mx_quota[b])
        for a, o in pairs:
            ctx = [{**x, "side": "A", "pole": a["pole"]} for x in a["contexts"][:N_MIXED_SIDE]] + \
                  [{**x, "side": "B", "pole": o["pole"]} for x in o["contexts"][:N_MIXED_SIDE]]
            ctx = [ctx[i] for i in rng.permutation(len(ctx))]
            controls.append({"kind": "mixed", "constructed": "mixed", "band": b, "from_sets": [a["set_id"], o["set_id"]], "pole": None,
                             "token_string": None, "contexts": ctx})

    # ------------------------------------------------------------------ counts, sources, write
    cnt = lambda rows, f: dict(sorted(collections.Counter(f(r) for r in rows).items()))
    counts = {"sets": len(sets), "sets_by_source": cnt(sets, lambda r: r["source"]), "sets_by_band": cnt(sets, lambda r: r["band"]),
              "sets_by_source_band": cnt(sets, lambda r: f"{r['source']}/{r['band']}"),
              "sets_by_membership": cnt(sets, lambda r: "+".join(r["member_of"])),
              "poles": len({r["pole"] for r in sets}),
              "poles_by_source_band": {f"{s}/{b}": len({r["pole"] for r in sets if (r["source"], r["band"]) == (s, b)}) for s in ("lowlayer", "w4") for b in BANDS},
              "poles_in_lists": {"lowlayer": len(low), "third": sum("third" in v for v in member.values()),
                                 "dating": sum("dating" in v for v in member.values())},
              "poles_without_a_set": sorted((set(low) | set(member)) - {r["pole"] for r in sets}),
              "clusters_under_min": dict(small), "dedup_dropped": len(dropped), "dedup_dropped_by_phase0_kind": cnt(dropped, lambda d: d["phase0"][0]["kind"]),
              "n_contexts_quantiles_0_33_67_100": [float(x) for x in np.quantile([r["n_contexts"] for r in sets], [0, 1 / 3, 2 / 3, 1])],
              "sets_capped": sum(r["n_contexts"] > CAP for r in sets), "echo_sets": sum(r["echo"] for r in sets),
              "controls": cnt(controls, lambda c: f"{c['kind']}/{c['band']}"),
              "same_token_candidates": len(cands), "same_token_candidate_poles_by_band": cand_poles}
    inputs = [LOW / "clusters.jsonl", LOW / "positions.npz", LOW / "positions_poles.json", W4 / "clusters.jsonl", W4 / "positions.npz",
              W4 / "positions_poles.json", THIRD, DATING, PHASE0_KEYS, CORPUS / "manifest.json", CORPUS / "tok/olmo3/tokens.npy",
              CORPUS / "tok/olmo3/doc_offsets.npy", CORPUS / "tok/olmo3/tokenizer/tokenizer.json", CORPUS / "tok/olmo3/tokenizer/tokenizer_config.json",
              GRID_T15 / "manifest.json", *[GRID_T15 / "topk" / f"layer_{L:02d}.npz" for L in sorted(grid)]]
    sources = {rel(p): sha256(p) for p in inputs}
    rules = {"real": f"every clusterer cluster with at least {MIN_N} contexts, sample 0, of the low-layer set's poles and of the third and dating sets' "
                     f"poles (W4 o7_s_v2); contexts in rank order, read ranks the first {CAP}; band low = layers 0 to 3, deep = 4 to 31",
             "dedup": "drop a set whose (pole, sorted read ranks) equals a SPEC3 Stage 1 set (phase0 coherence keys, kinds J and ceiling_half; tok mapped "
                      "to ranks through W4's positions row)",
             "same_token": f"a kept set's cluster (all its contexts) whose most frequent marked-token string occurs in at least {MIN_N} passages gives one "
                           f"set of those passages (cap {CAP}, rank order); {N_CONTROL} drawn, at most one per pole, per-band quotas as even as the "
                           "candidate poles allow, per band one permutation of the candidates sorted by set id",
             "mixed": f"per band {N_CONTROL // 2} pairs (quotas as even as the bands allow) of kept sets from two different neurons of the band, no pole "
                      f"used twice, the two first-{N_MIXED_SIDE}-by-rank passage lists sharing no marked-token string; per band one permutation of the "
                      f"band's sets sorted by set id, each untaken set paired with the first later qualifying set; the {2 * N_MIXED_SIDE} passages "
                      "permuted within the set",
             "rng": f"one numpy default_rng(seed {SEED}): the same-token draw (low band, then deep), then the mixed draw (low, then deep: the band's "
                    "permutation, then one permutation per pair)",
             "marked_token_string": "judge_items.one_line(tokenizer.decode([token id])), a line break shown as ↵"}
    obj = {"spec": "studies/instruments/SPEC_instruments.md §5.2 (E0)", "script": "studies/instruments/scripts/build_items_e0.py", "seed": SEED,
           "cap": CAP, "min_contexts": MIN_N, "rules": rules, "counts": counts, "sources_sha256": sources, "corpus_sha256": corpus.sha,
           "sets": sets, "controls": controls, "dedup_dropped": dropped}
    body = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    sha = hashlib.sha256(body).hexdigest()
    h = hashlib.sha256()
    h.update(b"e0_items.json\0" + hashlib.sha256(body).digest())
    sha12 = h.hexdigest()[:12]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e0_items.json").write_bytes(body)
    man = {"sha12": sha12, "script": obj["script"], "files": {"e0_items.json": {"sha256": sha, "bytes": len(body)}}, "counts": counts,
           "sources_sha256": sources, "rules": rules, "set_ids": [r["set_id"] for r in sets]}
    (OUT / f"manifest_e0_{sha12}.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for k in ("sets", "sets_by_source", "sets_by_band", "sets_by_source_band", "sets_by_membership", "poles", "poles_by_source_band", "poles_in_lists",
              "poles_without_a_set", "clusters_under_min", "dedup_dropped", "dedup_dropped_by_phase0_kind", "n_contexts_quantiles_0_33_67_100",
              "sets_capped", "echo_sets", "controls", "same_token_candidates", "same_token_candidate_poles_by_band"):
        print(f"{k}: {counts[k]}")
    print("sha256", sha)
    print("E0_ITEMS_OK", sha12, f"{len(sets)} sets on {counts['poles']} poles, {len(controls)} controls, {len(dropped)} dropped as already read")


if __name__ == "__main__":
    main()
