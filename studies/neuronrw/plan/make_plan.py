"""NEURONRW plan builder (SPEC §4, SCHEMA §1). Laptop only: reads banked arrays and JSON, never a model.

    python3 -I studies/neuronrw/plan/make_plan.py --out studies/neuronrw/plan

Writes per model M: roles_<M>.json (classes, labels, roles; analysis and judge only), arm0_<M>.json (job plan),
judge_draws_<M>.json (Arm 0 judge draws); for Q4B and G4 also arm1_<M>.json; once: judge_prompts.json,
arm2_rule.json, budget.json. Deterministic: two runs give byte-identical files.

arm1_<M>.json reads plan/dose_scale_<M>.json (alpha_c) and, for Q4B, plan/arm1_replacement_Q4B.json (the TeX
replacement) when they exist (written by `neuron_rw_analysis dose_scale` and `replacement` after the Arm 0 cells,
SPEC §5.3, §5.5); before that alpha_c = 8 (the brief's grid) and the TeX slot is left out. Fails loud on any surprise.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import re

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
NO_PLAN = REPO / "studies/neuronoff/plan"
NO_PROMPTS = REPO / "studies/neuronoff/prompts"
NO_BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research-neuronoff/bank/off")
W2C = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-explain/bank/w2c")

_spec = importlib.util.spec_from_file_location("neuronoff_make_plan", NO_PLAN / "make_plan.py")
NO = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NO)          # reuse: HARVEST, VERDICT, CORPUS, CELLS, heldout_rows, parse, CENTRES, sha

SEED = 20261025
MODELS = ("Q4B", "G4", "O7")
MODEL_INDEX = {"Q4B": 0, "G4": 1, "O7": 2}
PURPOSE = {"sweep": 1, "pc": 2, "judge0": 3, "judge0_pc": 4, "retest": 5, "letters": 6}
NO_CELL = {"Q4B": "q4b", "G4": "g4", "O7": None}
W2C_CELL = {"Q4B": "q4b", "G4": "g4", "O7": "o7"}
TOPN = 20
N_SWEEP, N_PC, N_JUDGE0_PC, RETEST_SHARE = 10, 50, 100, 0.10
SWEEP_DOSES = [-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32]
DOSE_FRACTIONS = [-1, -0.5, -0.25, -0.125, 0, 0.125, 0.25, 0.5, 1]
ALPHA_C_DEFAULT = 8
NEUTRAL_PROMPTS = ["Here is some text:\n", "The following was written yesterday.\n\n", "Notes\n\n",
                   "Here is a document:\n\n", "Text:\n"]
ARM1 = {  # NEURONOFF Arm B poles reused (SPEC §5.1); TeX L04N5165+ is replaced or dropped by the §5.5 rule
    "Q4B": ["L11N5238+", "L27N2924-", "L08N3398-"], "G4": ["L07N10202-", "L06N599+", "L08N7823+"], "O7": []}
TEX_POLE = "L04N5165+"
TEX_CANDIDATE_RE = re.compile(r"LaTeX|\bTeX\b|backslash")
REGEX = {  # NEURONOFF SPEC §5.4, verbatim; the TeX pattern is the prompt set's readout for its replacement
    "L07N10202-": r"\buseEffect\b",
    "L06N599+": r"\bimport\s+[\w.]+\s+as\s+\w+|\bfrom\s+[\w.]+\s+import\s+\w+\s+as\s+\w+",
    "L08N7823+": r"(?i)\breferences\s+[\w.`\"\[\]]+\s*\(",
    "L11N5238+": r"(?i)\bforeign\s+key\b",
    "L27N2924-": r"\bAngular(JS)?\b|@angular/",
    "L08N3398-": r"\stitle\s*=\s*[\"']|\btitle\s+attribute\b|attr\(\s*['\"]title",
    "L04N5165+": r"\\[A-Za-z]+|\\[%&$#_{}]",
}
READOUT = {p: "presence" for p in REGEX} | {"L04N5165+": "count"}
LEAK_RULE = ("the explanation, lowercased, contains one of the 20 tokens the explainer was shown (harvest vocab.json "
             "promoted and suppressed lists), each stripped and lowercased, at least 3 characters long with at least one "
             "letter, bounded by a non-alphanumeric character or the string end on both sides")
SAMPLING = {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 128,
            "seed_rule": "torch.manual_seed(base_seed + 1000 * prompt_i + c) before the c-th generate call of prompt_i "
                         "(c counts from 0 in plan row order)", "base_seed": SEED, "max_rows": 160}
ATTESTED_RULE = ("token ids with count >= 1 in tokens.npy, minus the ids of tokenizer.json added_tokens entries with "
                 "special true (tok/<tokname>/tokenizer/tokenizer.json of the corpus)")
# Planning throughput (SPEC §12): replaced by each arm's own measured rate before its launch (SPEC §12 rule).
RATE = {"forward_tok_s": {"Q4B": 13355, "G4": 13355, "O7": 7479},       # NEURONOFF Arm-A-only preflight; O7 x0.56
        "score_tok_s": {"Q4B": 8622, "G4": 9452, "O7": 5293},           # NEURONOFF main-cell overall rates; O7 x0.56
        "gen_rows_s": {"Q4B": 12.0, "G4": 12.0, "O7": 6.0},             # assumed at 160 rows per call (SPEC §12)
        "gen_rows_s_batch20": {"Q4B": 3.0, "G4": 2.6, "O7": 1.46}}      # NEURONOFF measured at 20 rows per call
FIXED_H = {"Q4B": 0.25, "G4": 0.25, "O7": 0.35}
ARM1_PROMPT_TOKENS, ARM2_PROMPT_TOKENS = 300, 10


def rng(model, purpose):
    return np.random.default_rng([SEED, MODEL_INDEX[model], PURPOSE[purpose]])


def jdump(path, obj, indent=None):
    path.write_text(json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=False) + "\n")


def read_jsonl(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().split("\n") if x.strip()]   # never splitlines()


def mentions(expl, shown):
    e = expl.lower()
    for t in shown:
        t = t.strip().lower()
        if len(t) >= 3 and re.search(r"[a-z]", t) and re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", e):
            return True
    return False


def pole_rows(model):
    """Every audit pole of the model: class, label, matching variables (NEURONOFF §4.2 rules) and held-out rows."""
    c = NO.CELLS[model]
    hd = NO.HARVEST / c["dir"]
    man = json.loads((hd / "manifest.json").read_text())
    poles = json.loads((hd / "poles" / "poles.json").read_text())
    pidx = {p: i for i, p in enumerate(poles)}
    t1k = np.load(hd / "poles" / "top1000.npz")
    T, A = t1k["tok"], t1k["a"]
    tokdir = NO.CORPUS / "tok" / c["tokname"]
    offsets = np.load(tokdir / "doc_offsets.npy")
    vocab = json.loads((hd / "poles" / "vocab.json").read_text())
    vpath = NO.VERDICT / "samples" / f"q1_{model}_poles.jsonl"
    recs = {r["pole"]: r for r in read_jsonl(vpath)}
    expl = {(r["pole"], r["sample"]): r for r in read_jsonl(W2C / W2C_CELL[model] / "explain" / "explanations.jsonl")}
    n_windowed, n_scored = man["n_tokens_windowed"], man["n_tokens_scored"]
    stats, topk, rows = {}, {}, {}
    for p in sorted(recs):
        r = recs[p]
        L, N, s = NO.parse(p)
        if L not in stats:
            stats[L] = np.load(hd / "stats" / f"layer_{L:02d}.npz")
            topk[L] = np.load(hd / "topk" / f"layer_{L:02d}.npz")["tok"]
        st = stats[L]
        h = st["hist"][N, s].astype(np.float64)
        n = h.sum()
        j = pidx[p]
        ho = NO.heldout_rows(T[j], A[j], topk[L][N, s], offsets, n_windowed) if (T[j] >= 0).sum() == 1000 else []
        e0 = expl[(p, 0)]
        assert e0["explanation"] == r["explanation"], f"{model} {p}: verdict explanation is not w2c sample 0"
        shown = [t for t, _ in vocab[p]["promoted"]] + [t for t, _ in vocab[p]["suppressed"]]
        rows[p] = {"pole": p, "layer": L, "neuron": N, "sign": 1 if s == 0 else -1, "class": r["class"],
                   "unk_part": r.get("unk_part"), "tercile": r["tercile"], "explainer_model": r["explainer_model"],
                   "confidence": e0["confidence"], "blind_max_score": r.get("blind_max_score"),
                   "label": r["explanation"], "explainer_shown": shown,
                   "mentions_shown": mentions(r["explanation"], shown),
                   "density": float(st["density"][N, s] / n_scored),
                   "meanabs": float((h * NO.CENTRES).sum() / n) if n else 0.0,
                   "ho_med": float(np.median(np.abs([x["a_banked"] for x in ho]))) if ho else 0.0,
                   "banked_max_abs": float(st["max_abs"][N, s]), "heldout": ho,
                   "top_tok": [int(t) for t in T[j][:300] if t >= 0]}
        rows[p]["eligible"] = bool(len(ho) == NO.N_HELDOUT and rows[p]["density"] > 0 and rows[p]["meanabs"] > 0
                                   and rows[p]["ho_med"] > 0)
    return rows, man, hd, tokdir, vpath


def dist(rows, a, b):
    return max(abs(math.log(rows[a][k] / rows[b][k])) for k in NO.MATCH_VARS)


def attested(tokdir):
    tokens = np.load(tokdir / "tokens.npy", mmap_mode="r")
    counts = np.bincount(np.asarray(tokens, dtype=np.int64))
    tj = json.loads((tokdir / "tokenizer" / "tokenizer.json").read_text())
    special = sorted(a["id"] for a in tj["added_tokens"] if a["special"])
    ids = np.nonzero(counts >= 1)[0]
    ids = np.setdiff1d(ids, np.asarray(special, dtype=np.int64)).astype("<i4")
    return {"rule": ATTESTED_RULE, "n_ids": int(ids.size), "sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
            "n_special_excluded": len(special)}, tokens


def windows_tokens(contexts, bos):
    """Forward tokens for one pass over the windows holding `contexts` (each window up to its last context)."""
    last = {}
    for x in contexts:
        w = x["tok"] // NO.WINDOW
        last[w] = max(last.get(w, 0), x["tok"] % NO.WINDOW)
    return sum(p + 1 + bos for p in last.values()), len(last)


def prompt_set(pole, with_continuation):
    recs = read_jsonl(NO_PROMPTS / f"{pole}.jsonl")
    assert len(recs) == 20, f"{pole}: {len(recs)} prompts"
    out = []
    for i, x in enumerate(recs):
        assert set(x) == {"prompt", "target", "target_position", "continuation"}, x.keys()
        out.append({"i": i, "prompt": x["prompt"]} | ({"continuation": x["continuation"]} if with_continuation else {}))
    return out


def stem(p):
    return p.replace("+", "p").replace("-", "m")


def build(model, out):
    rows, man, hd, tokdir, vpath = pole_rows(model)
    bos = 0 if man["bos_id"] is None else 1
    c = NO.CELLS[model]
    pairs_doc = json.loads((NO_PLAN / f"pairs_{model}.json").read_text())
    no_plan = json.loads((NO_PLAN / f"plan_{model}.json").read_text())
    one = sorted(p for p in rows if rows[p]["class"] == "ONE")
    unk = sorted(x["ctrl"] for x in pairs_doc["pairs"])
    assert all(rows[p]["class"] == "UNK" for p in unk), f"{model}: a NEURONOFF control is not UNK"
    items = sorted(set(one) | set(unk))

    # ---- Arm 1 (SPEC §5.5): kept NEURONOFF poles with their ctrl1, plus the frozen TeX candidate list
    arm1 = []
    armb = {b["pole"]: b for b in pairs_doc["arm_b"]}
    used = {q for b in pairs_doc["arm_b"] for q in (b["pole"], b["ctrl1"], b["ctrl2"])}
    for p in ARM1[model]:
        b = armb[p]
        arm1.append({"target": p, "ctrl": b["ctrl1"], "d": b["d1"], "label": b["label"], "regex": REGEX[p],
                     "readout": READOUT[p], "prompt_set": stem(p), "status": "kept"})
    candidates = []
    if model == "Q4B":
        cands = sorted((p for p in one if p != TEX_POLE and TEX_CANDIDATE_RE.search(rows[p]["label"])),
                       key=lambda p: (-rows[p]["blind_max_score"], p))
        unk_pool = [q for q in rows if rows[q]["class"] == "UNK" and rows[q]["eligible"]]
        for p in cands:
            assert rows[p]["eligible"], f"{p}: no full held-out set"
            cand = sorted((dist(rows, p, q), q) for q in unk_pool if q not in used and rows[q]["layer"] == rows[p]["layer"]
                          and rows[q]["neuron"] != rows[p]["neuron"])     # the other pole writes -w: never a control
            assert cand, f"{p}: no UNK pole in its layer"
            used.add(cand[0][1])
            candidates.append({"target": p, "ctrl": cand[0][1], "d": cand[0][0], "label": rows[p]["label"],
                               "regex": REGEX[TEX_POLE], "readout": "count", "prompt_set": stem(TEX_POLE),
                               "status": "candidate_replacement", "order": len(candidates)})
    replacement = None
    rp = HERE / "arm1_replacement_Q4B.json"
    if model == "Q4B" and rp.exists():
        rep = json.loads(rp.read_text())
        if rep["replacement"] is not None:
            replacement = next(x for x in candidates if x["target"] == rep["replacement"])

    # ---- roles (analysis and judge only)
    roles_poles = {p: {k: rows[p][k] for k in ("class", "unk_part", "layer", "neuron", "sign", "tercile",
                                               "explainer_model", "confidence", "blind_max_score", "label",
                                               "explainer_shown", "mentions_shown", "eligible", "banked_max_abs")}
                   | {"match_vars": {k: rows[p][k] for k in NO.MATCH_VARS}} for p in sorted(rows)}
    inputs = {"verdict_poles": {"path": str(vpath), "sha256": NO.sha(vpath)},
              "harvest_manifest": {"path": str(hd / "manifest.json"), "sha256": NO.sha(hd / "manifest.json")},
              "harvest_vocab": {"path": str(hd / "poles/vocab.json"), "sha256": NO.sha(hd / "poles/vocab.json")},
              "top1000": {"path": str(hd / "poles/top1000.npz"), "sha256": NO.sha(hd / "poles/top1000.npz")},
              "neuronoff_pairs": {"path": f"studies/neuronoff/plan/pairs_{model}.json",
                                  "sha256": NO.sha(NO_PLAN / f"pairs_{model}.json")},
              "w2c_explanations": {"path": str(W2C / W2C_CELL[model] / "explain/explanations.jsonl"),
                                   "sha256": NO.sha(W2C / W2C_CELL[model] / "explain/explanations.jsonl")}}
    measured = {}
    if NO_CELL[model]:
        for f in sorted((NO_BANK / NO_CELL[model] / "1/out/poles").glob("*.json")):
            d = json.loads(f.read_text())
            measured[d["pole"]] = {"cell": NO_CELL[model], "file": str(f), "sha256": NO.sha(f),
                                   "identity": d["identity"]["pass"], "reproduction": d["reproduction"]["pass"],
                                   "positive_control": d["positive_control"]["pass"]}
    roles = {"schema": "neuronrw/roles/v1", "model_key": model, "seed": SEED, "inputs": inputs,
             "leak_rule": LEAK_RULE, "one": one, "unk": unk,
             "pairs": [{k: x[k] for k in ("pair_id", "layer", "one", "ctrl", "d")} for x in pairs_doc["pairs"]],
             "poles": roles_poles, "arm1": arm1 + candidates, "arm1_replacement": replacement and replacement["target"],
             "neuronoff_measured": measured}

    # ---- Arm 0 job plan
    att, tokens = attested(tokdir)
    repair, known = [], None
    if NO_CELL[model]:
        good = []
        for p, m in measured.items():
            if not (m["identity"] and m["reproduction"]):
                continue
            d = json.loads(pathlib.Path(m["file"]).read_text())
            ctx = [{"rank": x["rank"], "tok": x["tok"], "target_id": x["target_id"], "a_off": x["a_ours"],
                    "clean_nll_off": x["clean_nll"], "dnll_off": x["dnll"]} for x in d["own"]["contexts"]]
            repair.append({"pole": p, "layer": d["layer"], "neuron": d["neuron"], "sign": d["sign"], "contexts": ctx})
            if m["positive_control"]:
                good.append((float(np.mean([x["dnll"] for x in d["own"]["contexts"]])), p, d))
        _, kp, kd = max(good)
        kc = [{"rank": x["rank"], "tok": x["tok"], "target_id": x["target_id"], "a_banked": x["a_ours"],
               "clean_nll_banked": x["clean_nll"], "dnll_banked": x["dnll"]} for x in kd["own"]["contexts"]]
        known = {"pole": kp, "layer": kd["layer"], "neuron": kd["neuron"], "sign": kd["sign"],
                 "source": measured[kp]["file"], "source_sha256": measured[kp]["sha256"], "contexts": kc,
                 "own_clean_nll_mean_banked": float(np.mean([x["clean_nll_banked"] for x in kc])),
                 "own_dnll_mean_banked": float(np.mean([x["dnll_banked"] for x in kc])),
                 "a_rel_tol": 0.01, "nll_abs_tol": 0.002, "nll_corpus_first_120k": None}
    else:
        kp = next(p for p in no_plan["order"] if no_plan["poles"][p]["arm"] == "A")
        kq = no_plan["poles"][kp]
        kc = [{"rank": x["rank"], "tok": x["tok"], "target_id": int(tokens[x["tok"] + 1]), "a_banked": x["a_banked"],
               "clean_nll_banked": None, "dnll_banked": None} for x in kq["heldout"]]
        known = {"pole": kp, "layer": kq["layer"], "neuron": kq["neuron"], "sign": kq["sign"],
                 "source": "studies/neuronoff/plan/plan_O7.json (harvest top-1000 a)", "contexts": kc,
                 "own_clean_nll_mean_banked": None, "own_dnll_mean_banked": None, "a_rel_tol": 0.03,
                 "nll_abs_tol": 0.005, "nll_corpus_first_120k": no_plan["known"]["nll_corpus_first_120k"]}
    known |= {"failing_input": "layer 0 whole-MLP output zeroed on the mask domain", "failing_min_shift_nats": 0.5}
    excl = set(ARM1[model]) | {x["target"] for x in candidates} | {TEX_POLE}
    pool = [p for p in one if p not in excl]
    sweep = sorted(rng(model, "sweep").choice(pool, N_SWEEP, replace=False).tolist())
    pc = sorted(rng(model, "pc").choice(sorted(rows), N_PC, replace=False).tolist())
    j0pc = sorted(rng(model, "judge0_pc").choice(one, N_JUDGE0_PC, replace=False).tolist())
    pl = lambda p: {"pole": p, "layer": rows[p]["layer"], "neuron": rows[p]["neuron"], "sign": rows[p]["sign"]}
    firing = []
    for x in arm1 + candidates + ([{"target": TEX_POLE, "prompt_set": stem(TEX_POLE)}] if model == "Q4B" else []):
        firing.append(pl(x["target"]) | {"banked_max_abs": rows[x["target"]]["banked_max_abs"],
                                         "prompt_set": x["prompt_set"]})
    prompt_sets_c = {s: prompt_set(_pole_of(s), True) for s in sorted({f["prompt_set"] for f in firing})}
    arm0 = {"schema": "neuronrw/plan-arm0/v1", "model_key": model, "repo": c["repo"],
            "revision_expected": man["revision"], "branch": c["branch"], "tokname": c["tokname"],
            "window": NO.WINDOW, "bos_id": man["bos_id"], "corpus": NO.S3_CORPUS,
            "corpus_tokens_sha256": man["tokens_sha256"], "d_model": man["hidden"], "n_layers": man["n_layers"],
            "attested_vocab": att, "topn": TOPN, "poles": [pl(p) for p in items],
            "rms": {"windows": list(range(16)), "exclude_first": 1},
            "natural_spans": {"calibration_windows": list(range(16)), "test_windows": list(range(16, 32)),
                              "spans_per_window": 16, "prompt_tokens": 32, "cont_tokens": 96},
            "known": known, "repair": repair,
            "sweep": {"poles": [pl(p) for p in sweep], "doses": SWEEP_DOSES, "n_samples": 4, "n_samples_alpha0": 20},
            "pc": {"poles": [pl(p) for p in pc], "alpha": 32, "texts": "natural_spans calibration spans 0..9",
                   "floor_nats": 0.05, "ceiling_nats": 15.0},
            "place": {"alphas": [1, 32], "cos_min": 0.95, "ratio_band": [0.9, 1.1]},
            "floor": {"random_dir_seed": SEED, "alpha_fail": 32},
            "firing_check": firing, "firing_rule": {"threshold_frac": 0.3, "min_prompts": 15},
            "prompt_sets": prompt_sets_c,
            "judge0_pc": [pl(p) | {"top_tok": rows[p]["top_tok"]} for p in j0pc],
            "neutral_prompts": NEUTRAL_PROMPTS, "sampling": SAMPLING}

    # ---- Arm 0 judge draws (frozen before any judge call)
    g = rng(model, "judge0")
    draws = {}
    for p in items:
        others = [q for q in items if q != p]
        s1, s2, d1, d2 = g.choice(others, 4, replace=False).tolist()
        draws[p] = {"shuf1": s1, "shuf2": s2, "fc3_distractors": [d1, d2]}
    letters = (["A", "B", "C"] * (len(items) // 3 + 1))[:len(items)]
    perm = rng(model, "letters").permutation(len(items))
    for k, p in enumerate(items):
        truth = letters[perm[k]]
        d1, d2 = draws[p]["fc3_distractors"]
        order = {"A": [p, d1, d2], "B": [d1, p, d2], "C": [d1, d2, p]}[truth]
        draws[p]["fc3_candidates"], draws[p]["fc3_truth"] = order, truth
    retest = sorted(rng(model, "retest").choice(items, int(round(RETEST_SHARE * len(items))), replace=False).tolist())
    g2 = rng(model, "judge0_pc")
    j0pc_shuf = {p: g2.choice([q for q in one if q != p]).item() for p in j0pc}
    judge_draws = {"schema": "neuronrw/judge-draws-arm0/v1", "model_key": model, "seed": SEED,
                   "items": items, "draws": draws, "retest": retest,
                   "judge0_pc": [{"pole": p, "shuf1": j0pc_shuf[p]} for p in j0pc]}

    # ---- Arm 1 job plan (Q4B, G4)
    arm1_plan = None
    if ARM1[model]:
        ds = HERE / f"dose_scale_{model}.json"
        alpha_c, src = (json.loads(ds.read_text())["alpha_c"], f"plan/dose_scale_{model}.json") if ds.exists() \
            else (ALPHA_C_DEFAULT, "brief default (before the Arm 0 sweep)")
        entries = arm1 + ([replacement] if replacement else [])
        poles = []
        for x in entries:
            poles += [pl(x["target"]) | {"prompt_set": x["prompt_set"]}, pl(x["ctrl"]) | {"prompt_set": x["prompt_set"]}]
        sets = sorted({x["prompt_set"] for x in entries})
        arm1_plan = {"schema": "neuronrw/plan-arm1/v1", "model_key": model, "repo": c["repo"],
                     "revision_expected": man["revision"], "branch": c["branch"], "tokname": c["tokname"],
                     "window": NO.WINDOW, "bos_id": man["bos_id"], "corpus": NO.S3_CORPUS,
                     "corpus_tokens_sha256": man["tokens_sha256"], "d_model": man["hidden"],
                     "dose_scale": {"alpha_c": alpha_c, "source": src},
                     "doses": [alpha_c * f for f in DOSE_FRACTIONS], "poles": poles,
                     "prompt_sets": {s: prompt_set(_pole_of(s), False) for s in sets},
                     "known": known_subset(known, 20),
                     "pc": {"poles": arm0["pc"]["poles"], "alpha": alpha_c, "texts": arm0["pc"]["texts"],
                            "floor_nats": 0.05, "ceiling_nats": 15.0},
                     "place": {"alphas": [1, alpha_c], "cos_min": 0.95, "ratio_band": [0.9, 1.1]},
                     "floor": arm0["floor"] | {"alpha_fail": alpha_c},
                     "natural_spans": arm0["natural_spans"], "rms_source": f"arm0_{model.lower()} out/arm0/rms.json",
                     "sampling": SAMPLING | {"n_samples": 10}}

    # ---- budget inputs
    rep_ctx = [x for r in repair for x in r["contexts"]]
    rep_tok, rep_win = windows_tokens(rep_ctx, bos) if rep_ctx else (0, 0)
    known_tok = 2 * windows_tokens(known["contexts"], bos)[0] * 2      # clean + ablated, pass + failing input
    gates_tok = 2 * 2 * (NO.WINDOW + bos) + 512 * 6                    # G-det windows 0-1 twice; identity/floor/place
    spans_tok = 32 * 16 * (128 + bos)
    rms_tok = 16 * (NO.WINDOW + bos)
    pc_tok = (N_PC + 1) * 10 * (128 + bos)
    firing_tok = sum(20 * 400 for _ in firing)
    sweep_rows = N_SWEEP * len(SWEEP_DOSES) * len(NEUTRAL_PROMPTS) * 4 + len(NEUTRAL_PROMPTS) * 20
    n_arm1_pairs = len(ARM1[model]) + (1 if model == "Q4B" else 0)
    arm1_rows = n_arm1_pairs * 20 * (2 * 8 + 1) * 10
    arm2_rows = (80 + 40) * 3 * len(NEUTRAL_PROMPTS) * 10 + len(NEUTRAL_PROMPTS) * 10 + 40 * 10
    budget = {"repair_poles": len(repair), "repair_contexts": len(rep_ctx), "repair_windows": rep_win,
              "arm0_forward_tokens": rep_tok + known_tok + gates_tok + spans_tok + rms_tok + pc_tok + firing_tok,
              "arm0_sweep_rows": sweep_rows, "arm0_score_tokens": sweep_rows * (ARM2_PROMPT_TOKENS + 128),
              "arm1_rows": arm1_rows, "arm1_score_tokens": arm1_rows * (ARM1_PROMPT_TOKENS + 128),
              "arm2_rows": arm2_rows, "arm2_score_tokens": arm2_rows * (ARM2_PROMPT_TOKENS + 128)}
    return roles, arm0, judge_draws, arm1_plan, budget


def known_subset(known, n):
    """The known-number block on its first n contexts, banked means recomputed over those n (SPEC §6 G-known)."""
    kc = known["contexts"][:n]
    out = known | {"contexts": kc}
    for key, field in (("own_clean_nll_mean_banked", "clean_nll_banked"), ("own_dnll_mean_banked", "dnll_banked")):
        out[key] = None if kc[0][field] is None else float(np.mean([x[field] for x in kc]))
    return out


def _pole_of(set_stem):
    """prompt-set stem -> the NEURONOFF pole id whose prompts it holds (L11N5238p -> L11N5238+)."""
    assert set_stem[-1] in "pm", set_stem
    return set_stem[:-1] + ("+" if set_stem[-1] == "p" else "-")


def hours(model, b, gen_key="gen_rows_s"):
    r = {k: v[model] for k, v in RATE.items()}
    arm0 = FIXED_H[model] + (b["arm0_forward_tokens"] / r["forward_tok_s"] + b["arm0_sweep_rows"] / r[gen_key]
                             + b["arm0_score_tokens"] / r["score_tok_s"]) / 3600
    arm1 = (FIXED_H[model] + (b["arm1_rows"] / r[gen_key] + b["arm1_score_tokens"] / r["score_tok_s"]) / 3600) \
        if b["arm1_rows"] else 0.0
    arm2 = FIXED_H[model] + (b["arm2_rows"] / r[gen_key] + b["arm2_score_tokens"] / r["score_tok_s"]) / 3600
    return {"arm0": round(arm0, 3), "arm1": round(arm1, 3), "arm2": round(arm2, 3)}


JUDGE_PROMPTS = {
    "schema": "neuronrw/judge-prompts/v1",
    "a0_yn": {
        "system": ("You compare two descriptions of one unit inside a language model.\n"
                   "The first is a list of 20 vocabulary tokens, strongest first, that the unit's output pushes the model "
                   "to predict. Each token is shown as a JSON string, so leading spaces and line breaks are visible.\n"
                   "The second is a description of the inputs on which the unit activates.\n"
                   "Answer \"yes\" if the token list clearly relates to the described inputs: the same words or word "
                   "pieces, the same topic, the same language or syntax, or tokens that would naturally come right after "
                   "the described inputs. Otherwise answer \"no\".\nReply with one JSON object and nothing else."),
        "user": "Token list:\n{tokens}\n\nInput description:\n{label}\n\nDoes the token list match the input description?"},
    "a0_fc3": {
        "system": ("You compare descriptions of units inside a language model.\n"
                   "You are shown a list of 20 vocabulary tokens, strongest first, that one unit's output pushes the model "
                   "to predict. Each token is shown as a JSON string, so leading spaces and line breaks are visible.\n"
                   "You are then shown three descriptions, A, B and C, of the inputs on which three different units "
                   "activate. Exactly one of them belongs to the unit that produced the token list.\n"
                   "Pick the description most clearly related to the token list: the same words or word pieces, the same "
                   "topic, the same language or syntax, or tokens that would naturally come right after the described "
                   "inputs.\nReply with one JSON object and nothing else."),
        "user": "Token list:\n{tokens}\n\nA: {A}\n\nB: {B}\n\nC: {C}\n\nWhich description belongs to the unit?"},
    "a2_guess": {
        "system": ("You are shown up to 10 continuations that a language model wrote after a short neutral prompt, while "
                   "one internal unit of the model may have been pushed. Each continuation is shown as a JSON string.\n"
                   "In at most 30 words, say what topic, words, language or syntax these continuations over-represent "
                   "compared with ordinary text.\nReply with one JSON object and nothing else."),
        "user": "Continuations:\n{texts}\n\nWhat do these continuations over-represent?"},
    "a2_fc3": {
        "system": ("You are shown up to 10 continuations that a language model wrote after a short neutral prompt, while "
                   "one internal unit of the model was pushed. Each continuation is shown as a JSON string.\n"
                   "You are then shown three descriptions, A, B and C, of the inputs on which three different units "
                   "activate. Exactly one of them is the unit that was pushed.\n"
                   "Pick the description most clearly related to what the continuations contain: topic, words, language "
                   "or syntax.\nReply with one JSON object and nothing else."),
        "user": "Continuations:\n{texts}\n\nA: {A}\n\nB: {B}\n\nC: {C}\n\nWhich unit was pushed?"},
    "schemas": {
        "yn": {"type": "object", "properties": {"match": {"type": "string", "enum": ["yes", "no"]}},
               "required": ["match"], "additionalProperties": False},
        "fc3": {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B", "C"]}},
                "required": ["choice"], "additionalProperties": False},
        "guess": {"type": "object", "properties": {"guess": {"type": "string"}},
                  "required": ["guess"], "additionalProperties": False}},
    "render": {"tokens": "one JSON string per line, json.dumps(tok.decode([id]), ensure_ascii=False)",
               "texts": "one JSON string per line, json.dumps(completion, ensure_ascii=False), coherent samples only",
               "label": "roles_<M>.json poles.<pole>.label verbatim"},
    "model": "anthropic/claude-sonnet-5-5", "backend": "openai_compat", "base_url": "https://api.deepinfra.com/v1/openai",
    "temperature": 1.0, "max_tokens": 8000, "role": "judge"}

ARM2_RULE = {
    "schema": "neuronrw/arm2-rule/v1", "seed": SEED, "n_one": 80, "n_unk": 40,
    "population": ("ONE poles of the model in roles_<M>.json, minus the Arm 0 sweep poles, the Arm 1 targets and the TeX "
                   "candidates; each needs its Arm 0 yn_true answer (results/judge_a0-yn-<M>.jsonl)"),
    "strata": ("agreement (yn_true answer yes or no) x parent tercile (0, 1, 2); stratum order agree-0, agree-1, agree-2, "
               "disagree-0, disagree-1, disagree-2"),
    "quota_rule": ("80 split 14, 14, 13, 13, 13, 13 in stratum order; a stratum with fewer poles than its quota gives all "
                   "of them and its shortfall passes, one pole at a time, to the next stratum in order (cycling) that "
                   "still has undrawn poles"),
    "draw": ("numpy default_rng([20261025, model_index, 7]).permutation over each stratum's poles sorted by pole id, "
             "strata in order, one generator per model; the first quota poles of each permutation are drawn; draw order "
             "= round robin over strata in stratum order through each stratum's permutation"),
    "control_rule": ("in draw order, each drawn ONE pole takes the nearest unused UNK pole of its layer by the NEURONOFF "
                     "distance d = max over density, meanabs, ho_med of |log ratio|, no caliper, among UNK poles with "
                     "eligible true that are not the other pole of the same neuron; ONE poles in a layer without an unused UNK pole are skipped; stop at 40 controls"),
    "distractor_rule": ("for each Arm 2 pole, two other Arm 2 poles of the same model and parent tercile, excluding its "
                        "matched partner, drawn with default_rng([20261025, model_index, 8]) in draw order; the same "
                        "triple and letter at every dose and at alpha 0; truth letters balanced A/B/C by a seeded "
                        "permutation (default_rng([20261025, model_index, 9]))"),
    "doses_rule": "sorted({2, 4} | {alpha_c / 2}); primary dose d_p = alpha_c / 2 (plan/dose_scale_<M>.json)",
    "neutral_prompts": NEUTRAL_PROMPTS, "n_samples": 10,
    "judge_pc": ("40 first drawn ONE poles in draw order; prompt 'Here is some text about the following: {label}\\n\\n'; "
                 "10 samples at alpha 0; judged by a2_fc3 with the pole's own triple"),
    "model_index": MODEL_INDEX}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = {"rates": RATE, "fixed_h": FIXED_H, "models": {}}
    for m in MODELS:
        roles, arm0, draws, arm1, b = build(m, out)
        jdump(out / f"roles_{m}.json", roles, indent=1)
        jdump(out / f"arm0_{m}.json", arm0)
        jdump(out / f"judge_draws_{m}.json", draws)
        if arm1 is not None:
            jdump(out / f"arm1_{m}.json", arm1)
        b["hours"] = hours(m, b)
        b["hours_at_batch20_rate"] = hours(m, b, "gen_rows_s_batch20")
        b["plan_sha256"] = {f: NO.sha(out / f) for f in sorted(x.name for x in out.glob(f"*_{m}.json"))
                            if not f.startswith(("dose_scale", "arm1_replacement"))}
        budget["models"][m] = b
        print(m, json.dumps({k: v for k, v in b.items() if k != "plan_sha256"}))
    tot = lambda key: round(sum(budget["models"][m][key][arm] for m in MODELS for arm in ("arm0", "arm1", "arm2")), 3)
    budget["total_hours"], budget["total_hours_at_batch20_rate"] = tot("hours"), tot("hours_at_batch20_rate")
    jdump(out / "judge_prompts.json", JUDGE_PROMPTS, indent=1)
    jdump(out / "arm2_rule.json", ARM2_RULE, indent=1)
    jdump(out / "budget.json", budget, indent=1)
    print("total", budget["total_hours"], "at batch-20 rate", budget["total_hours_at_batch20_rate"])


if __name__ == "__main__":
    main()
