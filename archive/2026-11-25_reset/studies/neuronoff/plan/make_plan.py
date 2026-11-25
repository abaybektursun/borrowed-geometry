"""NEURONOFF plan builder (SPEC §4). Laptop only: reads banked arrays and JSON, never a model.

    python3 -I studies/neuronoff/plan/make_plan.py --out studies/neuronoff/plan [--n-pairs 100] [--no-prompts]

Writes, per model, pairs_<M>.json (classes and roles; read by the analysis) and plan_<M>.json (no classes;
read by the GPU job), plus budget.json (token counts per pole; SPEC §12). Fails loud on any surprise.
"""
import argparse
import hashlib
import json
import pathlib
import re

import numpy as np

HARVEST = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1")
VERDICT = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-explain/bank/w5/verdict")
CORPUS = HARVEST / "q4b/1/out/corpus/corpus"
S3_CORPUS = "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus"
CELLS = {
    "Q4B": {"dir": "q4b/1/out/q4b", "repo": "Qwen/Qwen3-4B-Base", "tokname": "qwen3", "branch": None},
    "G4": {"dir": "g4/1/out/g4", "repo": "google/gemma-3-4b-pt", "tokname": "gemma3", "branch": None},
    "O7": {"dir": "o7_t15/1/out/o7_t15", "repo": "allenai/Olmo-3-1025-7B", "tokname": "olmo3",
           "branch": "stage1-step1413814"},
}
ARM_B = {  # SPEC §5.1: verified against the verdict file 2026-10-25 (all class ONE)
    "G4": [("L07N10202-", "React useEffect"), ("L06N599+", "Python import ... as"), ("L08N7823+", "SQL REFERENCES")],
    "Q4B": [("L11N5238+", "SQL FOREIGN KEY"), ("L27N2924-", "Angular"), ("L08N3398-", "HTML title attribute"),
            ("L04N5165+", "TeX")],
    "O7": [],
}
SEED = 20261025
CALIPER = float(np.log(1.5))
N_HELDOUT = 100
EXPLAINER_TOP = 30           # the explainer saw ranks 0..29 (SPEC_D1 §2.2)
RENDER_BEFORE, RENDER_AFTER = 256, 16   # the explainer's rendered window (SPEC_D1 §2.1 W0 amendment)
WINDOW = 2048
COLLATERAL_WINDOWS = 16
PC_CONTEXTS = 10
RULE = ("same layer; ONE pole matched to an UNK pole (UNK-F or UNK-N) of the parent verdict; variables density = "
        "the parent's stats density (tokens with |a| >= 0.01 max|a|) / n_tokens_scored, meanabs = mean |a| over the "
        "pole's sign tokens from the harvest histogram "
        "(geometric bin centres), ho_med = median |a_banked| over the pole's 100 held-out contexts; distance d = max "
        "over the three of |log(x_one / x_ctrl)|; caliper d <= log 1.5; within each layer ONE poles in numpy "
        "default_rng(20261025) order each take the nearest unused UNK pole; the feasible pairs are shuffled with the "
        "same generator and the first N kept, and the controls of the dropped pairs return to the pool; each kept control then takes the nearest unused UNK pole of its layer "
        "(same distance and caliper) as its null partner; kept controls left without a partner are then paired with "
        "each other within a layer by the same distance and caliper; before any of this, each Arm B target takes the two nearest "
        "UNK poles of its layer by the same distance with no caliper (d is recorded; SPEC §5.2)")
MATCH_VARS = ("density", "meanabs", "ho_med")
REPORT_VARS = ("density", "meanabs", "ho_med", "rate")
POLE_RE = re.compile(r"^L(\d+)N(\d+)([+-])$")
EDGES = 10.0 ** np.linspace(-6, 4, 401)
CENTRES = np.sqrt(EDGES[:-1] * EDGES[1:])


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def parse(p):
    m = POLE_RE.match(p)
    assert m, p
    return int(m[1]), int(m[2]), (0 if m[3] == "+" else 1)


def heldout_rows(tok_row, a_row, topk_tok, offsets, n_windowed):
    """SPEC §4.3: ranks 30.. of top1000, minus contexts inside the explainer's rendered window of any of the
    30 contexts it saw, minus contexts with no next token inside the window; the first 100 in rank order."""
    seen = set(int(t) for t in tok_row[:EXPLAINER_TOP]) | set(int(t) for t in topk_tok[:EXPLAINER_TOP])
    seen = np.array(sorted(t for t in seen if t >= 0))
    seen_doc = np.searchsorted(offsets, seen, "right") - 1
    rows = []
    for r in range(EXPLAINER_TOP, tok_row.shape[0]):
        t = int(tok_row[r])
        if t < 0:
            break
        if t % WINDOW == WINDOW - 1 or t + 1 >= n_windowed:
            continue
        d = int(np.searchsorted(offsets, t, "right") - 1)
        near = (seen_doc == d) & (seen - RENDER_BEFORE <= t) & (t <= seen + RENDER_AFTER)
        if near.any():
            continue
        rows.append({"rank": r, "tok": t, "a_banked": float(a_row[r])})
        if len(rows) == N_HELDOUT:
            break
    return rows


def own_tokens(rows, bos):
    """Forward tokens for one pass over the held-out windows (each window up to its last held-out position)."""
    last = {}
    for x in rows:
        w = x["tok"] // WINDOW
        last[w] = max(last.get(w, 0), x["tok"] % WINDOW)
    return sum(p + 1 + bos for p in last.values()), len(last)


def build(model, n_pairs, prompts_dir):
    c = CELLS[model]
    hd = HARVEST / c["dir"]
    man = json.loads((hd / "manifest.json").read_text())
    ctl = json.loads((hd / "controls.json").read_text())
    poles = json.loads((hd / "poles" / "poles.json").read_text())
    pidx = {p: i for i, p in enumerate(poles)}
    t1k = np.load(hd / "poles" / "top1000.npz")
    T, A = t1k["tok"], t1k["a"]
    tokdir = CORPUS / "tok" / c["tokname"]
    offsets = np.load(tokdir / "doc_offsets.npy")
    bos = 0 if man["bos_id"] is None else 1
    assert man["window"] == WINDOW
    n_windowed, n_scored = man["n_tokens_windowed"], man["n_tokens_scored"]
    vpath = VERDICT / "samples" / f"q1_{model}_poles.jsonl"
    recs = {r["pole"]: r for r in map(json.loads, vpath.read_text().rstrip("\n").split("\n"))}
    stats, topk, rows = {}, {}, {}
    for p, r in recs.items():
        L, N, s = parse(p)
        if L not in stats:
            stats[L] = np.load(hd / "stats" / f"layer_{L:02d}.npz")
            topk[L] = np.load(hd / "topk" / f"layer_{L:02d}.npz")["tok"]
        st = stats[L]
        h = st["hist"][N, s].astype(np.float64)
        n = h.sum()
        j = pidx[p]
        ho = heldout_rows(T[j], A[j], topk[L][N, s], offsets, n_windowed) if (T[j] >= 0).sum() == 1000 else []
        rows[p] = {"pole": p, "layer": L, "neuron": N, "sign": 1 if s == 0 else -1, "class": r["class"],
                   "unk_part": r.get("unk_part"), "rate": float(n / n_scored),
                   "density": float(st["density"][N, s] / n_scored),
                   "class_stable": r["class_theta_minus"] == r["class"] == r["class_theta_plus"],
                   "explainer_model": r.get("explainer_model"), "tercile": r.get("tercile"),
                   "meanabs": float((h * CENTRES).sum() / n) if n else 0.0,
                   "ho_med": float(np.median(np.abs([x["a_banked"] for x in ho]))) if ho else 0.0,
                   "banked_max_abs": float(st["max_abs"][N, s]), "heldout": ho}
    ok = lambda p: (len(rows[p]["heldout"]) == N_HELDOUT and rows[p]["density"] > 0 and rows[p]["meanabs"] > 0
                    and rows[p]["ho_med"] > 0)
    rng = np.random.default_rng(SEED)
    dist = lambda a, b: max(abs(np.log(rows[a][k] / rows[b][k])) for k in MATCH_VARS)
    unk = {p for p in rows if rows[p]["class"] == "UNK" and ok(p)}
    used = set()

    def nearest(p, pool, caliper=CALIPER):
        cand = sorted((dist(p, q), q) for q in pool if q not in used and rows[q]["layer"] == rows[p]["layer"])
        return cand[0] if cand and (caliper is None or cand[0][0] <= caliper) else None

    arm_b = []
    for p, label in ARM_B[model]:
        assert p in rows, f"{model} {p}: not in the verdict file"
        assert rows[p]["class"] == "ONE", f"{model} {p}: class {rows[p]['class']}"
        assert ok(p), f"{model} {p}: no full held-out set"
        used.add(p)
        c1 = nearest(p, unk, caliper=None)
        assert c1, f"{model} {p}: no UNK pole in its layer"
        used.add(c1[1])
        c2 = nearest(p, unk, caliper=None)
        assert c2, f"{model} {p}: no second UNK pole in its layer"
        used.add(c2[1])
        arm_b.append({"pole": p, "label": label, "ctrl1": c1[1], "ctrl2": c2[1], "d1": c1[0], "d2": c2[0]})
    ones = [p for p in rows if rows[p]["class"] == "ONE" and ok(p) and p not in used]
    feasible = []
    for L in sorted({rows[p]["layer"] for p in ones}):
        layer_ones = sorted(p for p in ones if rows[p]["layer"] == L)
        for i in rng.permutation(len(layer_ones)):
            p = layer_ones[i]
            m = nearest(p, unk)
            if m:
                used.add(m[1])
                feasible.append((p, m[1], m[0]))
    order = rng.permutation(len(feasible))
    kept = [feasible[i] for i in order[:n_pairs]]
    for _, q, _ in [feasible[i] for i in order[n_pairs:]]:
        used.discard(q)                       # controls of dropped pairs return to the pool
    pairs, nulls = [], []
    for k, (p, q, d) in enumerate(kept):
        pairs.append({"pair_id": f"{model}-A{k + 1:03d}", "layer": rows[p]["layer"], "one": p, "ctrl": q, "d": d,
                      "log_density_ratio": float(np.log(rows[p]["density"] / rows[q]["density"])),
                      "class_stable": bool(rows[p]["class_stable"] and rows[q]["class_stable"]),
                      "explainer_one": rows[p]["explainer_model"], "explainer_ctrl": rows[q]["explainer_model"],
                      "vars_one": {v: rows[p][v] for v in REPORT_VARS},
                      "vars_ctrl": {v: rows[q][v] for v in REPORT_VARS}})
    for x in pairs:
        m = nearest(x["ctrl"], unk)
        if m:
            used.add(m[1])
            nulls.append({"pair_id": f"{model}-N{len(nulls) + 1:03d}", "layer": x["layer"], "ctrl": x["ctrl"],
                          "extra": m[1], "d": m[0], "source": "extra",
                          "vars_ctrl": {v: rows[x["ctrl"]][v] for v in REPORT_VARS},
                          "vars_extra": {v: rows[m[1]][v] for v in REPORT_VARS}})
    # second null source at no GPU cost: two kept controls of one layer that got no extra partner, same rule
    paired = {x["ctrl"] for x in nulls}
    ctrls = [x["ctrl"] for x in pairs]
    for q in ctrls:
        if q in paired:
            continue
        cand = sorted((dist(q, r), r) for r in ctrls if r != q and r not in paired
                      and rows[r]["layer"] == rows[q]["layer"])
        if cand and cand[0][0] <= CALIPER:
            r = cand[0][1]
            paired |= {q, r}
            nulls.append({"pair_id": f"{model}-N{len(nulls) + 1:03d}", "layer": rows[q]["layer"], "ctrl": q,
                          "extra": r, "d": cand[0][0], "source": "control-control",
                          "vars_ctrl": {v: rows[q][v] for v in REPORT_VARS},
                          "vars_extra": {v: rows[r][v] for v in REPORT_VARS}})
    extra_of = {x["ctrl"]: x["extra"] for x in nulls if x.get("source") != "control-control"}
    run_a = []
    for x in pairs:
        run_a += [x["one"], x["ctrl"]] + ([extra_of[x["ctrl"]]] if x["ctrl"] in extra_of else [])
    run_b = [q for b in arm_b for q in (b["pole"], b["ctrl1"], b["ctrl2"])]
    assert len(set(run_a)) == len(run_a) and not set(run_a) & set(run_b)
    inputs = {"verdict_poles": {"path": str(vpath), "sha256": sha(vpath)},
              "harvest_manifest": {"path": str(hd / "manifest.json"), "sha256": sha(hd / "manifest.json")},
              "top1000": {"path": str(hd / "poles/top1000.npz"), "sha256": sha(hd / "poles/top1000.npz")},
              "doc_offsets": {"path": str(tokdir / "doc_offsets.npy"), "sha256": sha(tokdir / "doc_offsets.npy")}}
    elig_one = [p for p in rows if rows[p]["class"] == "ONE" and ok(p) and p not in {x["pole"] for x in arm_b}]
    elig_unk = sorted(unk)
    kept_one = [x["one"] for x in pairs]
    medv = lambda ps: {v: float(np.median([rows[p][v] for p in ps])) for v in REPORT_VARS}
    estimand = {"statement": "ONE poles inside UNK's energy and layer range (same layer, all three matching variables "
                             "within a factor 1.5 of an available UNK pole)",
                "n_one_eligible": len(elig_one), "n_one_feasible": len(feasible),
                "n_one_unmatched": len(elig_one) - len(feasible), "n_one_kept": len(kept_one),
                "n_unk_eligible": len(elig_unk),
                "median_vars": {"eligible_one": medv(elig_one), "kept_one": medv(kept_one),
                                "eligible_unk": medv(elig_unk)},
                "n_pairs_class_stable": sum(x["class_stable"] for x in pairs)}
    pairs_doc = {"schema": "neuronoff/pairs/v2", "model_key": model, "seed": SEED, "rule": RULE,
                 "match_vars": list(MATCH_VARS), "estimand": estimand,
                 "caliper_log": CALIPER, "inputs": inputs, "n_feasible_pairs": len(feasible),
                 "pairs": pairs, "null_pairs": nulls, "arm_b": arm_b}
    plan_poles = {}
    for p in run_b:
        plan_poles[p] = {"layer": rows[p]["layer"], "neuron": rows[p]["neuron"], "sign": rows[p]["sign"], "arm": "B",
                         "banked_max_abs": rows[p]["banked_max_abs"], "heldout": [],
                         "match_vars": {v: rows[p][v] for v in REPORT_VARS}}
    budget = {}
    for p in run_a:
        plan_poles[p] = {"layer": rows[p]["layer"], "neuron": rows[p]["neuron"], "sign": rows[p]["sign"], "arm": "A",
                         "banked_max_abs": rows[p]["banked_max_abs"], "heldout": rows[p]["heldout"],
                         "match_vars": {v: rows[p][v] for v in REPORT_VARS}}
        own, nwin = own_tokens(rows[p]["heldout"], bos)
        pc, _ = own_tokens(rows[p]["heldout"][:PC_CONTEXTS], bos)
        first, _ = own_tokens(rows[p]["heldout"][:1], bos)
        budget[p] = {"own_two_passes": 2 * own, "positive_control": pc, "identity_two_passes": 2 * first,
                     "collateral": COLLATERAL_WINDOWS * (WINDOW + bos), "n_windows": nwin}
    plan_arm_b = []
    for b in arm_b:
        rec = {"pole": b["pole"], "ctrl1": b["ctrl1"], "ctrl2": b["ctrl2"], "prompts": []}
        if prompts_dir is not None:
            lines = (prompts_dir / f"{b['pole']}.jsonl").read_text().split("\n")
            recs_b = [json.loads(x) for x in lines if x.strip()]
            assert len(recs_b) == 20, f"{b['pole']}: {len(recs_b)} prompts"
            for i, x in enumerate(recs_b):
                assert set(x) == {"prompt", "target", "target_position", "continuation"}, x.keys()
                assert x["target_position"] == "end" and x["continuation"].startswith(x["target"])
                rec["prompts"].append({"i": i, **x})
        plan_arm_b.append(rec)
    plan = {"schema": "neuronoff/plan/v2", "model_key": model, "repo": c["repo"], "revision_expected": man["revision"],
            "branch": c["branch"], "tokname": c["tokname"], "window": WINDOW, "bos_id": man["bos_id"],
            "corpus": S3_CORPUS, "corpus_tokens_sha256": man["tokens_sha256"],
            "known": {"nll_corpus_first_120k": ctl["nll_corpus_first_120k"]["mean_nll"], "n_targets": 120000,
                      "source": str(hd / "controls.json")},
            "collateral": {"n_windows": COLLATERAL_WINDOWS},
            "positive_control": {"n_contexts": PC_CONTEXTS, "floor_nats": 0.05, "ceiling_nats": 15.0},
            "reproduction": {"median_rel_tol": 0.03, "p95_rel_tol": 0.15},
            "floor_slices": [2048, 512, 128, 64, 16],
            "order": run_b + run_a, "poles": plan_poles, "arm_b": plan_arm_b,
            "sampling": {"n_samples": 20, "temperature": 0.7, "top_k": 0, "top_p": 1.0, "max_new_tokens": 128,
                         "seed_rule": "torch.manual_seed(base_seed + 1000 * i) before the batch of 20 for prompt i; "
                                      "the same seed in every condition", "base_seed": SEED}}
    return pairs_doc, plan, budget, estimand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pairs", type=int, default=100)
    ap.add_argument("--models", default="Q4B,G4,O7")
    ap.add_argument("--no-prompts", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    prompts = None if a.no_prompts else out.parent / "prompts"
    summary = {}
    for m in a.models.split(","):
        pairs_doc, plan, budget, est = build(m, a.n_pairs, prompts)
        (out / f"pairs_{m}.json").write_text(json.dumps(pairs_doc, indent=1) + "\n")
        (out / f"plan_{m}.json").write_text(json.dumps(plan) + "\n")
        tot = {k: sum(v[k] for v in budget.values()) for k in next(iter(budget.values()))}
        summary[m] = {"estimand": est, "n_pairs": len(pairs_doc["pairs"]),
                      "n_null_pairs": len(pairs_doc["null_pairs"]), "n_arm_a_poles": len(budget),
                      "tokens": tot, "tokens_total": sum(v for k, v in tot.items() if k != "n_windows"),
                      "plan_sha256": sha(out / f"plan_{m}.json")}
        print(m, json.dumps(summary[m]))
    (out / "budget.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
