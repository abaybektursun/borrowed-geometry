"""INSTRUMENTS E1b items (studies/instruments/SPEC_instruments.md §3.6). Offline: the two harvest banks' JSON and npz only; no model, no forward.

    <harvest venv python> studies/instruments/scripts/build_items_e1b.py   # writes studies/instruments/inputs/e1b_items.json and manifest_e1b_<sha12>.json

Per model (g4 = google/gemma-3-4b-pt, q4b = Qwen/Qwen3-4B-Base), from its harvest bank on the shared corpus (bank/neurons/w1/<key>/1/out/<key>:
poles/poles.json = the sampled neurons, both poles; samples/contexts.jsonl = each sampled pole's top-50 with the global token index, its document,
the decoded marked token and a; poles/positions.npz and exemplar_a.npz, asserted equal to contexts.jsonl):
  planted   56 two-neuron pairs drawn as SPEC4 drew its planted pairs (UNITE PREREG §4: two random neurons of one layer, a_plant = a_A + λ a_B,
            λ = A's 25th-ranked top-k a over B's), with numpy default_rng(4): per tercile, SPEC4's counts 18, 20, 18; the candidates are every
            unordered same-layer pair of sampled neurons in the tercile's layers (layer >= 1, so the pole has upstream neurons; A the lower index;
            both + poles), visited in rng.permutation order; a pair is kept when neither neuron is in a kept pair and both sides reach 12 contexts.
            Side J = A's top-50 in rank order and side O = B's, each dropping a context whose marked token (decoded string) or document occurs among
            the other neuron's top-50, then keeping one context per document, capped at 12 (SPEC4: 12 per side, shared marked tokens dropped; E1b:
            separate documents). SPEC4's split of one scan of a_plant needs a corpus forward; here each side is its own neuron's top contexts.
  terciles  floor(3 L / n_layers): the banks carry no per-neuron rank statistic, so layer thirds (on Olmo's 32 layers this is SPEC4's 0-10, 11-21,
            22-31).
  singles   30 single poles for the instrument gate, default_rng(5): 15 layers drawn from the layers with at least two eligible neurons, two neurons
            per layer, one pole per neuron (its sign drawn among the eligible ones); eligible = a sampled pole of a neuron in no pair, layer >= 1,
            with 12 contexts from separate documents in its top-50 (rank order, one per document). The two singles of a layer are each other's
            partner: the partner's own set is the gates' failing input ("the sets of a different pole").
  known     3 + poles (one per tercile; the first in poles.json order, layer >= 1, in no pair and no single): their first 16 top-50 positions and the
            bank's a there (the activation known number at the full window prefix, jobs.reuse_ablate.Job.known's rule); a_wrong = the next known
            pole's bank a (its failing input).
  background 200 corpus positions with seed 0 by unite_route.background_positions's construction (it seeds default_rng(1000 + t_index), so
            t_index = -1000), over the model's n_tokens_windowed; window position 0 excluded.
Every input file is hashed into sources.
"""
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from infra.pg import unite_route as UR  # noqa: E402

HV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1")
MODELS = {"g4": {"repo": "google/gemma-3-4b-pt", "arch": "gemma3", "nh_key": "G4"}, "q4b": {"repo": "Qwen/Qwen3-4B-Base", "arch": "qwen3", "nh_key": "Q4B"}}
OUT = REPO / "studies/instruments/inputs"
CAP, N_KNOWN_CTX = 12, 16
PAIR_SEED, SINGLE_SEED, BG_SEED = 4, 5, 0
PAIRS_BY_TERCILE = (18, 20, 18)                    # SPEC4's 56 planted pairs by tercile (setting_items.json)
N_SINGLE_LAYERS = 15
LAMBDA_RANK = 24                                   # the 25th-ranked top-k value
CORPUS = "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus"


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def tercile(L: int, n_layers: int) -> int:
    return 3 * L // n_layers


def parse(p: str):
    L, n, s = p[1:].split("N")[0], p.split("N")[1][:-1], p[-1]
    return int(L), int(n), s


def valid(ctx: list, sign: str) -> list:
    return [c for c in ctx if c["tok"] >= 0 and np.isfinite(c["a"]) and (c["a"] > 0 if sign == "+" else c["a"] < 0)]


def one_per_doc(ctx: list, drop_tok=frozenset(), drop_doc=frozenset(), cap: int = CAP) -> list:
    out, seen = [], set()
    for c in ctx:
        if c["token"] in drop_tok or c["doc"] in drop_doc or c["doc"] in seen:
            continue
        out.append(c)
        seen.add(c["doc"])
        if len(out) == cap:
            break
    return out


def side_rec(prefix: str, ctx: list) -> dict:
    return {f"{prefix}_tok": [c["tok"] for c in ctx], f"{prefix}_rank": [c["rank"] for c in ctx], f"{prefix}_doc": [c["doc"] for c in ctx],
            f"{prefix}_token": [c["token"] for c in ctx], f"{prefix}_a_bank": [c["a"] for c in ctx]}


def build(key: str) -> tuple[dict, dict]:
    d = HV / key / "1" / "out" / key
    files = {x: d / x for x in ("manifest.json", "controls.json", "poles/poles.json", "poles/positions.npz", "poles/exemplar_a.npz",
                                 "samples/contexts.jsonl", "samples/sample_draw.json")}
    man = json.loads(files["manifest.json"].read_text())
    spec = MODELS[key]
    assert man["repo"] == spec["repo"] and man["model_type"] == spec["arch"] and man["window"] == UR.HARVEST_WINDOW, (key, man["repo"], man["model_type"])
    nL = int(man["n_layers"])
    poles = json.loads(files["poles/poles.json"].read_text())
    rows = [json.loads(x) for x in files["samples/contexts.jsonl"].read_text().splitlines() if x.strip()]
    assert [r["pole"] for r in rows] == poles, "contexts.jsonl is not in poles.json order"
    pos, ex = np.load(files["poles/positions.npz"])["tok"], np.load(files["poles/exemplar_a.npz"])["a"]
    for i, r in enumerate(rows):
        assert [c["tok"] for c in r["topk"]] == pos[i, :len(r["topk"])].tolist() and (pos[i, len(r["topk"]):] < 0).all(), r["pole"]
        assert [c["a"] for c in r["topk"]] == ex[i, :len(r["topk"])].tolist(), r["pole"]
    ctx = {r["pole"]: r["topk"] for r in rows}
    neurons = sorted({parse(p)[:2] for p in poles})
    by_layer = collections.defaultdict(list)
    for L, n in neurons:
        by_layer[L].append(n)

    # ---------------------------------------------------------------- planted pairs
    rng = np.random.default_rng(PAIR_SEED)
    planted, used = [], set()
    for t, want in enumerate(PAIRS_BY_TERCILE):
        cands = [(L, a, b) for L in sorted(by_layer) if L >= 1 and tercile(L, nL) == t for i, a in enumerate(by_layer[L]) for b in by_layer[L][i + 1:]]
        kept = 0
        for i in rng.permutation(len(cands)):
            if kept == want:
                break
            L, a, b = cands[i]
            if (L, a) in used or (L, b) in used:
                continue
            ca, cb = valid(ctx[f"L{L:02d}N{a}+"], "+"), valid(ctx[f"L{L:02d}N{b}+"], "+")
            if len(ca) <= LAMBDA_RANK or len(cb) <= LAMBDA_RANK:
                continue
            J = one_per_doc(ca, frozenset(c["token"] for c in cb), frozenset(c["doc"] for c in cb))
            O = one_per_doc(cb, frozenset(c["token"] for c in ca), frozenset(c["doc"] for c in ca))
            if len(J) < CAP or len(O) < CAP:
                continue
            assert not ({c["doc"] for c in J} & {c["doc"] for c in O}) and not ({c["token"] for c in J} & {c["token"] for c in O})
            lam = float(ca[LAMBDA_RANK]["a"] / cb[LAMBDA_RANK]["a"])
            planted.append({"unit": f"PL{L:02d}_{len(planted):02d}", "layer": L, "tercile": t, "a": a, "b": b, "lam": lam,
                            "a_rank25": ca[LAMBDA_RANK]["a"], "b_rank25": cb[LAMBDA_RANK]["a"], **side_rec("J", J), **side_rec("O", O)})
            used |= {(L, a), (L, b)}
            kept += 1
        assert kept == want, (key, t, kept, want, "the tercile has too few valid pairs")

    # ---------------------------------------------------------------- singles
    elig = collections.defaultdict(dict)
    for p in poles:
        L, n, s = parse(p)
        if L >= 1 and (L, n) not in used:
            side = one_per_doc(valid(ctx[p], s))
            if len(side) == CAP:
                elig[L].setdefault(n, {})[s] = side
    rng = np.random.default_rng(SINGLE_SEED)
    lay = sorted(L for L in elig if len(elig[L]) >= 2)
    assert len(lay) >= N_SINGLE_LAYERS, (key, len(lay))
    singles = []
    for L in sorted(rng.choice(lay, N_SINGLE_LAYERS, replace=False).tolist()):
        two = sorted(rng.choice(sorted(elig[L]), 2, replace=False).tolist())
        got = []
        for n in two:
            signs = sorted(elig[L][n])
            s = signs[int(rng.integers(len(signs)))]
            got.append({"pole": f"L{L:02d}N{n}{s}", "layer": L, "neuron": n, "sign": s, "tercile": tercile(L, nL), **side_rec("J", elig[L][n][s])})
        got[0]["partner"], got[1]["partner"] = got[1]["pole"], got[0]["pole"]
        singles += got
    taken = used | {(s["layer"], s["neuron"]) for s in singles}

    # ---------------------------------------------------------------- the activation known number
    kp = []
    for t in (0, 1, 2):
        p = next(p for p in poles if p.endswith("+") and parse(p)[0] >= 1 and tercile(parse(p)[0], nL) == t and parse(p)[:2] not in taken
                 and len(valid(ctx[p], "+")) >= N_KNOWN_CTX)
        kp.append(p)
    ktok = [[c["tok"] for c in ctx[p][:N_KNOWN_CTX]] for p in kp]
    ka = [[c["a"] for c in ctx[p][:N_KNOWN_CTX]] for p in kp]
    known = {"poles": kp, "tok": ktok, "a_bank": ka, "a_wrong": [ka[(i + 1) % 3] for i in range(3)], "n_ctx": N_KNOWN_CTX,
             "wrong_rule": "the next known pole's bank a (cyclic)", "rule": "the first + pole per tercile in poles.json order, layer >= 1, in no pair or single"}

    # ---------------------------------------------------------------- background positions
    nw = int(man["n_tokens_windowed"])
    bg = UR.background_positions(BG_SEED - 1000, nw, UR.HARVEST_WINDOW)["e1"]
    assert (bg % UR.HARVEST_WINDOW != 0).all() and bg.max() < nw and len(set(bg.tolist())) == 200

    rec = {"model_key": key, "repo": man["repo"], "revision": man["revision"], "arch": spec["arch"], "nh_key": spec["nh_key"], "tokname": man["tokname"],
           "n_layers": nL, "width": int(man["width"]), "hidden": int(man["hidden"]), "bos_id": man["bos_id"], "window": int(man["window"]),
           "n_tokens_windowed": nw, "tokens_sha256": man["tokens_sha256"], "corpus_manifest_sha256": man["corpus_manifest_sha256"], "act_fn_measured": man["act_fn_measured"],
           "planted": planted, "singles": singles, "known": known,
           "background": {"positions": bg.tolist(), "seed": BG_SEED, "rule": "unite_route.background_positions(t_index=-1000) -> default_rng(0); window position 0 excluded"},
           "counts": {"planted": len(planted), "planted_by_tercile": [sum(p["tercile"] == t for p in planted) for t in (0, 1, 2)],
                      "planted_layers": sorted({p["layer"] for p in planted}), "singles": len(singles), "single_layers": sorted({s["layer"] for s in singles}),
                      "singles_by_sign": dict(collections.Counter(s["sign"] for s in singles)), "sampled_neurons": len(neurons),
                      "lambda_median": float(np.median([p["lam"] for p in planted])), "lambda_range": [min(p["lam"] for p in planted), max(p["lam"] for p in planted)]}}
    src = {f"{key}/{k}": {"path": str(v), "sha256": sha256(v)} for k, v in files.items()}
    return rec, src


def main():
    models, sources = {}, {}
    for key in MODELS:
        models[key], s = build(key)
        sources.update(s)
    rules = {"planted": "SPEC4's planted construction per tercile (18, 20, 18), seed 4; sides = each neuron's own top-50, separate documents, shared marked tokens dropped, 12 per side",
             "terciles": "floor(3 L / n_layers) (layer thirds; no rank statistic in the banks)", "singles": "15 layers x 2 neurons, seed 5; partner = the other single of the layer",
             "known": "3 + poles, 16 contexts, full window prefix; a_wrong = the next known pole's bank a", "background": "200 positions, seed 0, unite_route.background_positions's construction"}
    obj = {"models": models, "rules": rules, "corpus": CORPUS, "sources": sources, "script": "studies/instruments/scripts/build_items_e1b.py"}
    body = json.dumps(obj, sort_keys=True).encode()
    sha = hashlib.sha256(body).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e1b_items.json").write_bytes(body)
    man = {"sha256": sha, "bytes": len(body), "s3": "s3://pg-lineage-769063704696/results/instruments/e1b/inputs/e1b_items.json", "sources": sources,
           "counts": {k: v["counts"] for k, v in models.items()}, "rules": rules}
    (OUT / f"manifest_e1b_{sha[:12]}.json").write_text(json.dumps(man, indent=1))
    for k, v in models.items():
        print(k, json.dumps(v["counts"]))
    print("BUILD_ITEMS_E1B_OK", sha)


if __name__ == "__main__":
    main()
