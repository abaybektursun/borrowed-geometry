"""NEURONRW plan builder (SPEC §4, SCHEMA §1). Laptop only: reads banked arrays and JSON, never a model.

    <python with numpy and tokenizers> -I studies/neuronrw/plan/make_plan.py --out studies/neuronrw/plan [--state DIR] [--results DIR]

(A20: the G-judge0 firing-token counts decode with the corpus tokenizer file through the `tokenizers` package, so the
system python3 without it no longer runs this file; the laptop venv `nvenv` has both.)

Writes per model M: roles_<M>.json (classes, labels, roles; analysis and judge only), arm0_<M>.json (job plan),
judge_draws_<M>.json (Arm 0 judge draws), reexplain_<M>.jsonl (RE-EXPLAIN requests, SPEC §5.0); for Q4B and G4 also
arm1_<M>.json; once: judge_prompts.json, arm2_rule.json, budget.json. Deterministic: two runs give byte-identical files.

State read when present (`--state`, default this folder): dose_scale_<M>.json (alpha_c) and arm1_replacement_Q4B.json
(written by `neuron_rw_analysis dose_scale` and `replacement` after the Arm 0 cells, SPEC §5.3, §5.5); before that
alpha_c = 8 (the brief's grid) and the TeX slot is left out. arm2_<M>.json is written, and roles_<M>.json gains its
`arm2` block, only when dose_scale_<M>.json and `--results`/judge_a0-yn-<M>.jsonl and reexplain_<M>.jsonl exist
(SPEC §5.7). The judge and re-explainer model ID and the judge max_tokens are read from the parent's record files,
never typed (SPEC §5.8). Fails loud on any surprise.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import re

import numpy as np
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
NO_PLAN = REPO / "studies/neuronoff/plan"
NO_PROMPTS = REPO / "studies/neuronoff/prompts"
NO_BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research-neuronoff/bank/off")
EXPLAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-explain")
W2C = EXPLAIN / "bank/w2c"
JUDGE_RECORD = EXPLAIN / "bank/w4/o7_gate_v2_sonnet_js/explain/responses/w4j-judge-s0.backend.json"
JUDGE_REQUESTS = EXPLAIN / "bank/w4/o7_gate_v2_sonnet_js/explain/requests/w4j-judge-s0.jsonl"

_spec = importlib.util.spec_from_file_location("neuronoff_make_plan", NO_PLAN / "make_plan.py")
NO = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NO)          # reuse: HARVEST, VERDICT, CORPUS, CELLS, heldout_rows, parse, CENTRES, sha

SEED = 20261025
MODELS = ("Q4B", "G4", "O7")
MODEL_INDEX = {"Q4B": 0, "G4": 1, "O7": 2}
PURPOSE = {"sweep": 1, "pc": 2, "judge0": 3, "judge0_pc": 4, "retest": 5, "letters": 6,
           "arm2_draw": 7, "arm2_distractors": 8, "arm2_letters": 9, "judge0_pc_spare": 14,
           "a22_pairs": 16, "a22_one": 17, "a22_retest": 18, "a22_judge0_pc": 19}
# A22 (judge-step budget $30): subsample, task lists, gates, judged Arm 2 prompts and the cost rule, written into
# judge_draws_<M>.json -> a22 and judge_prompts.json -> arm2_judged, budget; the judge builder and the analysis read
# them from there.
A22 = {"n_pairs": 50, "n_one_extra": 50, "tasks": {"ONE": ["yn_true", "yn_shuf1", "yn_shuf2", "yn_fixed"],
                                                    "UNK": ["yn_true", "yn_shuf1", "yn_shuf2"]},
       "secondary_tasks": {"with_vocab": ["yn_true"], "original": ["yn_true"]}, "judge0_pc_n": 50,
       "retest_share": 0.10, "retest_tasks": ["yn_true", "yn_shuf1"], "g_n_arm0": 140}
A22_ARM2 = {"n_prompts": 2, "seed": [SEED, 15], "retest_share": 0.10, "retest_tasks": ["fc3_steer", "fc3_alpha0"],
            "retest_seed_purpose": 13, "worst_case_doses": 3}
A22_BUDGET = {"limit_usd": 50.0, "stop_usd": 48.0, "usd_per_m_input": 2.0, "usd_per_m_output": 10.0,   # A28: limit raised by $20
              "a2_extra_input_tokens": 1400}
FIRING_MAX, FIRING_MIN = 20, 10      # A20: top 20 distinct decoded strings by frequency, floor 10
ARM2_QUOTA = (("agree-0", 14), ("agree-1", 14), ("agree-2", 13), ("disagree-0", 13), ("disagree-1", 13),
              ("disagree-2", 13))
N_ARM2_UNK, N_LABEL_PROMPT = 40, 40
SYS_CLAUSE = (", and the ten\nvocabulary items its output most promotes and most suppresses (the direct effect of the "
              "neuron's\noutput weights read through the unembedding).")
SYS_BULLET = ("- The promoted and suppressed vocabulary is the output view. In the last layer, suppressing one token\n"
              "  is a common motif (the model holds a word in mind without saying it yet).\n")
USER_VOCAB = ("Output vocabulary, most promoted: ", "Output vocabulary, most suppressed: ")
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
SAMPLING = {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 128,
            "seed_rule": "torch.manual_seed(base_seed + 1000 * prompt_i + c) before the c-th generate call of prompt_i "
                         "(c counts from 0 in plan row order)", "base_seed": SEED, "max_rows": 160}
COHERENCE = {"split_seed": "default_rng([20261025, model_index, 12]).permutation; first half calibrates, second half tests",
             "lo_pct": 2.5, "hi_pct": 97.5, "min_new_tokens": 8, "passing_min_share": 0.90}
ATTESTED_RULE = ("token ids with count >= 1 in tokens.npy, minus the ids of tokenizer.json added_tokens entries with "
                 "special true (tok/<tokname>/tokenizer/tokenizer.json of the corpus)")
# Planning throughput (SPEC §12): replaced by each arm's own measured rate before its launch (SPEC §12 rule).
RATE = {"forward_tok_s": {"Q4B": 13355, "G4": 13355, "O7": 7479},       # NEURONOFF Arm-A-only preflight; O7 x0.56
        "score_tok_s": {"Q4B": 8622, "G4": 9452, "O7": 5293},           # NEURONOFF main-cell overall rates; O7 x0.56
        "gen_rows_s": {"Q4B": 12.0, "G4": 12.0, "O7": 6.0},             # assumed at 160 rows per call (SPEC §12)
        "gen_rows_s_batch20": {"Q4B": 3.0, "G4": 2.6, "O7": 1.46}}      # NEURONOFF measured at 20 rows per call
FIXED_H = {"Q4B": 0.25, "G4": 0.25, "O7": 0.35}
PROBE_ROWS = 2 * 160            # Arm 1 throughput probe inside the Arm 0 job (SPEC §12)
ARM1_PROMPT_TOKENS, ARM2_PROMPT_TOKENS = 300, 10


def rng(model, purpose):
    return np.random.default_rng([SEED, MODEL_INDEX[model], PURPOSE[purpose]])


def same_neuron(rows, a, b):
    """The two poles of one neuron: the other pole writes -w, so it is never a control or a draw partner."""
    return rows[a]["layer"] == rows[b]["layer"] and rows[a]["neuron"] == rows[b]["neuron"]


def judge_settings():
    """Judge and re-explainer model, backend, temperature and max_tokens, read from the parent's own records."""
    rec = json.loads(JUDGE_RECORD.read_text())
    assert rec["backend"] == "openai_compat", rec["backend"]
    assert len(rec["reported_models"]) == 1, rec["reported_models"]
    m = rec["reported_models"][0]
    assert rec["settings"]["models"]["judge"] == m == rec["settings"]["models"]["explainer"], rec["settings"]["models"]
    reqs = read_jsonl(JUDGE_REQUESTS)
    mt = {r["max_tokens"] for r in reqs}
    assert len(mt) == 1 and {r["model"] for r in reqs} == {m}, (mt, {r["model"] for r in reqs})
    return {"model": m, "backend": rec["backend"], "base_url": rec["settings"]["base_url"],
            "key_env": rec["settings"]["key_env"], "temperature": rec["settings"]["temperature"],
            "response_format": rec["settings"]["response_format"], "max_tokens": mt.pop(),
            "sources": {"model_backend_temperature": {"path": str(JUDGE_RECORD), "sha256": NO.sha(JUDGE_RECORD),
                                                      "keys": "reported_models[0]; settings"},
                        "max_tokens": {"path": str(JUDGE_REQUESTS), "sha256": NO.sha(JUDGE_REQUESTS)}}}


def reexplain_requests(model, poles, judge, keep_vocab=False):
    """RE-EXPLAIN (SPEC §5.0): the parent's explainer request for each pole, verbatim except the two output-vocabulary
    lines of the user text and the two system passages that describe them; model from the parent's judge record.
    keep_vocab=True (A16, the B1 variant): the parent request verbatim with only the model replaced."""
    path = W2C / W2C_CELL[model] / "explain/requests/c1-explainer.jsonl"
    reqs = {r["id"]: r for r in read_jsonl(path)}
    out = []
    for p in poles:
        r = reqs[f"explainer:{p}:0"]
        assert r["role"] == "explainer", r["role"]
        if keep_vocab:
            out.append({"id": f"explainer:rxv:{p}", "role": "explainer", "model": judge["model"], "temperature": r["temperature"],
                        "max_tokens": r["max_tokens"], "system": r["system"], "user": r["user"], "schema": r["schema"]})
            continue
        system = r["system"]
        assert system.count(SYS_CLAUSE) == 1 and system.count(SYS_BULLET) == 1, f"{p}: system passages not found once"
        system = system.replace(SYS_CLAUSE, ".").replace(SYS_BULLET, "")
        lines = r["user"].split("\n")
        for pre in USER_VOCAB:
            assert sum(x.startswith(pre) for x in lines) == 1, f"{p}: {pre!r} not found once"
        user = "\n".join(x for x in lines if not x.startswith(USER_VOCAB))
        assert "Output vocabulary" not in user and "most suppresses" not in system and "suppressed vocabulary" not in system
        out.append({"id": f"explainer:rx:{p}", "role": "explainer", "model": judge["model"], "temperature": r["temperature"],
                    "max_tokens": r["max_tokens"], "system": system, "user": user, "schema": r["schema"]})
    return out, path


def jdump(path, obj, indent=None):
    path.write_text(json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=False) + "\n")


def read_jsonl(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().split("\n") if x.strip()]   # never splitlines()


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
                   "density": float(st["density"][N, s] / n_scored),
                   "meanabs": float((h * NO.CENTRES).sum() / n) if n else 0.0,
                   "ho_med": float(np.median(np.abs([x["a_banked"] for x in ho]))) if ho else 0.0,
                   "banked_max_abs": float(st["max_abs"][N, s]), "heldout": ho,
                   "top_tok": [int(t) for t in T[j] if t >= 0]}                    # top 1,000 (A20)
        rows[p]["eligible"] = bool(len(ho) == NO.N_HELDOUT and rows[p]["density"] > 0 and rows[p]["meanabs"] > 0
                                   and rows[p]["ho_med"] > 0)
    return rows, man, hd, tokdir, vpath


def stratified(pool, n, stratum, gen):
    """A22: proportional quotas over the strata of `pool` (largest remainder, ties to the lower stratum), then the first
    quota of gen.permutation(the stratum's members in pool order), strata in sorted order; returns the drawn members,
    sorted."""
    groups = {}
    for x in pool:
        groups.setdefault(stratum(x), []).append(x)
    keys = sorted(groups)
    exact = {k: n * len(groups[k]) / len(pool) for k in keys}
    quota = {k: int(math.floor(exact[k])) for k in keys}
    for k in sorted(keys, key=lambda k: (-(exact[k] - quota[k]), k))[:n - sum(quota.values())]:
        quota[k] += 1
    return sorted(x for k in keys for x in gen.permutation(groups[k]).tolist()[:quota[k]])


def firing_set(strings):
    """A20: the distinct decoded strings of a pole's top-1,000 positions (given in rank order), ranked by frequency over
    the positions, ties by best rank; (the top FIRING_MAX, the number of distinct strings). The job's rule is the same
    (neuron_rw.firing_set; tests/test_neuron_rw.py asserts they agree)."""
    count, first = {}, {}
    for k, s in enumerate(strings):
        count[s] = count.get(s, 0) + 1
        first.setdefault(s, k)
    return sorted(count, key=lambda s: (-count[s], first[s]))[:FIRING_MAX], len(count)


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


def build(model, out, state, results, judge):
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
        assert not same_neuron(rows, p, b["ctrl1"]), f"{p}: control {b['ctrl1']} is the other pole of the same neuron"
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
                          and not same_neuron(rows, p, q))
            assert cand, f"{p}: no UNK pole in its layer"
            assert not same_neuron(rows, p, cand[0][1])
            used.add(cand[0][1])
            candidates.append({"target": p, "ctrl": cand[0][1], "d": cand[0][0], "label": rows[p]["label"],
                               "regex": REGEX[TEX_POLE], "readout": "count", "prompt_set": stem(TEX_POLE),
                               "status": "candidate_replacement", "order": len(candidates)})
    replacement = None
    rp = state / "arm1_replacement_Q4B.json"
    if model == "Q4B" and rp.exists():
        rep = json.loads(rp.read_text())
        if rep["replacement"] is not None:
            replacement = next(x for x in candidates if x["target"] == rep["replacement"])

    # ---- roles (analysis and judge only)
    roles_poles = {p: {k: rows[p][k] for k in ("class", "unk_part", "layer", "neuron", "sign", "tercile",
                                               "explainer_model", "confidence", "blind_max_score", "label",
                                               "explainer_shown", "eligible", "banked_max_abs")}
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
             "one": one, "unk": unk, "reexplain_poles": sorted(p for p in rows if rows[p]["class"] in ("ONE", "UNK")),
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
    j0pc_drawn = sorted(rng(model, "judge0_pc").choice(one, N_JUDGE0_PC, replace=False).tolist())
    # A20: firing-token counts with the corpus tokenizer file the job decodes with; a drawn pole below FIRING_MIN is
    # replaced by the next ONE pole of default_rng([20261025, model_index, 14]).permutation(ONE outside the drawn 100)
    # with at least FIRING_MIN, given its own shuf1 (§5.1 rule) from the same generator after the permutation.
    tok_path = tokdir / "tokenizer" / "tokenizer.json"
    tk = Tokenizer.from_file(str(tok_path))
    n_distinct = lambda p: firing_set([tk.decode([int(tokens[t])], skip_special_tokens=False) for t in rows[p]["top_tok"]])[1]  # noqa: E731
    g14 = rng(model, "judge0_pc_spare")
    spare = iter(g14.permutation([p for p in one if p not in set(j0pc_drawn)]).tolist())
    nd, replaced = {}, []
    for p in j0pc_drawn:
        nd[p] = n_distinct(p)
        if nd[p] >= FIRING_MIN:
            continue
        skipped = []
        while True:
            q = next(spare)                                       # StopIteration: no eligible spare, fail loud
            nd[q] = n_distinct(q)
            if nd[q] >= FIRING_MIN:
                break
            skipped.append({"pole": q, "n_distinct": nd[q]})
        replaced.append({"original": p, "n_distinct_original": nd[p], "replacement": q, "n_distinct_replacement": nd[q],
                         "spares_skipped": skipped,
                         "reason": f"fewer than {FIRING_MIN} distinct decoded strings in the top-1,000 positions (A20)"})
    j0pc = sorted(set(j0pc_drawn) - {x["original"] for x in replaced} | {x["replacement"] for x in replaced})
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
            "gen_gate": {"alphas": [1, 32], "steps": [1, 2, 3], "cos_min": 0.95, "ratio_band": [0.9, 1.1],
                         "poles": "first 3 pc poles", "prompt": "neutral prompt 0", "rows": 4},
            "floor": {"random_dir_seed": SEED, "alpha_fail": 32},
            "repair_rule": {"total_t_only": "one extra forward per context: the pole zeroed at the context position only",
                            "direct_primary": "scale frozen at the post-MLP norm (Gemma 3, Olmo 3) and at the final norm",
                            "direct_secondary": ["post-MLP norm recomputed, final frozen", "final norm recomputed"]},
            "throughput_probe": ({"prompt_set": stem(ARM1[model][0]), "prompt_i": 0, "rows": 160, "calls": 2,
                                  "prompt": prompt_set(ARM1[model][0], False)[0]["prompt"]} if ARM1[model] else None),
            "coherence": COHERENCE,
            "firing_check": firing, "firing_rule": {"threshold_frac": 0.3, "min_prompts": 15},
            "prompt_sets": prompt_sets_c,
            "judge0_pc": [pl(p) | {"top_tok": rows[p]["top_tok"], "n_distinct": nd[p]} for p in j0pc],
            "judge0_pc_rule": {"positions": "the pole's top 1,000 harvested positions",
                               "set": f"distinct decoded strings ranked by frequency, ties by best rank, top {FIRING_MAX}",
                               "min_distinct": FIRING_MIN, "max_tokens": FIRING_MAX,
                               "tokenizer": {"path": f"tok/{c['tokname']}/tokenizer/tokenizer.json", "sha256": NO.sha(tok_path)},
                               "replacement_order": "default_rng([20261025, model_index, 14]).permutation of the ONE "
                                                    "poles outside the drawn 100 (A20)"},
            "judge0_pc_replacements": replaced,
            "neutral_prompts": NEUTRAL_PROMPTS, "sampling": SAMPLING}

    # ---- Arm 0 judge draws (frozen before any judge call)
    g = rng(model, "judge0")
    draws = {}
    one_by_t = {t: [q for q in one if rows[q]["tercile"] == t] for t in (0, 1, 2)}
    for p in items:
        others = [q for q in one_by_t[rows[p]["tercile"]] if q != p and not same_neuron(rows, p, q)]
        s1, s2, fx, d1, d2 = g.choice(others, 5, replace=False).tolist()
        draws[p] = {"shuf1": s1, "shuf2": s2, "fixed_list": fx, "fc3_distractors": [d1, d2]}
    letters = (["A", "B", "C"] * (len(items) // 3 + 1))[:len(items)]
    perm = rng(model, "letters").permutation(len(items))
    for k, p in enumerate(items):
        truth = letters[perm[k]]
        d1, d2 = draws[p]["fc3_distractors"]
        order = {"A": [p, d1, d2], "B": [d1, p, d2], "C": [d1, d2, p]}[truth]
        draws[p]["fc3_candidates"], draws[p]["fc3_truth"] = order, truth
    retest = sorted(rng(model, "retest").choice(items, int(round(RETEST_SHARE * len(items))), replace=False).tolist())
    g2 = rng(model, "judge0_pc")
    shuf_of = lambda g, p: g.choice([q for q in one_by_t[rows[p]["tercile"]] if q != p and not same_neuron(rows, p, q)]).item()  # noqa: E731
    j0pc_shuf = {p: shuf_of(g2, p) for p in j0pc_drawn}                   # the frozen draw, unchanged by A20
    j0pc_shuf |= {x["replacement"]: shuf_of(g14, x["replacement"]) for x in replaced}
    judge_draws = {"schema": "neuronrw/judge-draws-arm0/v2", "model_key": model, "seed": SEED,
                   "rule": ("shuf1, shuf2 (shuffled labels), fixed_list (another pole's list against this pole's label) "
                            "and the two fc3 distractors: five distinct ONE poles of the item's parent tercile, never the "
                            "item or the other pole of its neuron, default_rng([20261025, model_index, 3]).choice in "
                            "item order"),
                   "items": items, "draws": draws, "retest": retest,
                   "judge0_pc": [{"pole": p, "shuf1": j0pc_shuf[p]} for p in j0pc]}
    # ---- A22: the judged subsample (the GPU job still banks every item; the cut happens at judge build)
    terc = lambda p: rows[p]["tercile"]  # noqa: E731
    by_id = {x["pair_id"]: x for x in pairs_doc["pairs"]}
    pair_ids = stratified(sorted(by_id), A22["n_pairs"], lambda i: terc(by_id[i]["one"]), rng(model, "a22_pairs"))
    in_pairs = {by_id[i]["one"] for i in pair_ids}
    extra = stratified([p for p in one if p not in in_pairs], A22["n_one_extra"], terc, rng(model, "a22_one"))
    sub = sorted(in_pairs | {by_id[i]["ctrl"] for i in pair_ids} | set(extra))
    assert len(sub) == 2 * A22["n_pairs"] + A22["n_one_extra"], f"{model}: subsample overlaps itself"
    j0pc_sub = stratified(j0pc, A22["judge0_pc_n"], terc, rng(model, "a22_judge0_pc"))
    n_re = int(round(A22["retest_share"] * len(sub)))
    judge_draws["a22"] = {
        **A22, "rule": ("SPEC §14.2 A22: n_pairs NEURONOFF pairs stratified by the ONE pole's parent tercile "
                        "(default_rng([20261025, model_index, 16]).permutation within each stratum over pairs sorted by "
                        "pair_id), n_one_extra further ONE poles not in a drawn pair (tercile strata, "
                        "default_rng([20261025, model_index, 17])), judge0_pc_n of the judge0_pc poles (tercile strata, "
                        "default_rng([20261025, model_index, 19])); proportional quotas by largest remainder; retest = "
                        "round(retest_share x items) items by default_rng([20261025, model_index, 18]).choice, sorted"),
        "seeds": {"pairs": [SEED, MODEL_INDEX[model], 16], "one_extra": [SEED, MODEL_INDEX[model], 17],
                  "retest": [SEED, MODEL_INDEX[model], 18], "judge0_pc": [SEED, MODEL_INDEX[model], 19]},
        "pairs": pair_ids, "one_extra": extra, "items": sub,
        "judge0_pc_poles": j0pc_sub,
        "retest": sorted(rng(model, "a22_retest").choice(sub, n_re, replace=False).tolist())}

    # ---- Arm 1 job plan (Q4B, G4)
    arm1_plan = None
    if ARM1[model]:
        ds = state / f"dose_scale_{model}.json"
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
                     "gen_gate": arm0["gen_gate"] | {"alphas": [1, alpha_c]},
                     "floor": arm0["floor"] | {"alpha_fail": alpha_c}, "coherence": COHERENCE,
                     "natural_spans": arm0["natural_spans"], "rms_source": f"arm0_{model.lower()} out/arm0/rms.json",
                     "sampling": SAMPLING | {"n_samples": 10}}

    # ---- RE-EXPLAIN requests (SPEC §5.0)
    rx, rx_path = reexplain_requests(model, roles["reexplain_poles"], judge)
    rxv, _ = reexplain_requests(model, one, judge, keep_vocab=True)      # A16: B1 variant, ONE poles only
    roles["inputs"]["parent_explainer_requests"] = {"path": str(rx_path), "sha256": NO.sha(rx_path)}

    # ---- Arm 2 (SPEC §5.7), only once its inputs exist
    arm2_plan = build_arm2(model, rows, one, sweep, excl, arm0, known, man, c, state, results, roles)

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
    tonly_tok = sum(x["tok"] % NO.WINDOW + 1 + bos for x in rep_ctx)    # t-only total effect, one forward per context
    probe_rows = PROBE_ROWS if ARM1[model] else 0
    budget = {"repair_poles": len(repair), "repair_contexts": len(rep_ctx), "repair_windows": rep_win,
              "arm0_forward_tokens": rep_tok + known_tok + gates_tok + spans_tok + rms_tok + pc_tok + firing_tok,
              "arm0_tonly_tokens": tonly_tok,
              "arm0_sweep_rows": sweep_rows + probe_rows,
              "arm0_score_tokens": sweep_rows * (ARM2_PROMPT_TOKENS + 128) + probe_rows * (ARM1_PROMPT_TOKENS + 128),
              "arm1_rows": arm1_rows, "arm1_score_tokens": arm1_rows * (ARM1_PROMPT_TOKENS + 128),
              "arm2_rows": arm2_rows, "arm2_score_tokens": arm2_rows * (ARM2_PROMPT_TOKENS + 128)}
    budget["reexplain_requests"], budget["reexplain_vocab_requests"] = len(rx), len(rxv)
    return roles, arm0, judge_draws, arm1_plan, arm2_plan, (rx, rxv), budget


def build_arm2(model, rows, one, sweep, excl, arm0, known, man, c, state, results, roles):
    """SPEC §5.7: strata, quotas, draw, controls, distractors and label prompts. None until the inputs exist."""
    ds, yn, rxf = state / f"dose_scale_{model}.json", results / f"judge_a0-yn-{model}.jsonl", results / f"reexplain_{model}.jsonl"
    if not (ds.exists() and yn.exists() and rxf.exists()):
        return None
    mi = MODEL_INDEX[model]
    alpha_c = json.loads(ds.read_text())["alpha_c"]
    ans = {}
    for r in read_jsonl(yn):
        if r["task"] == "yn_true" and r["label_set"] == "reexplained" and not r["preflight"]:
            assert r["pole"] not in ans, f"{model} {r['pole']}: two yn_true answers"
            assert r["answer"] in ("yes", "no"), r["answer"]
            ans[r["pole"]] = r["answer"]
    labels = {r["pole"]: r["explanation"] for r in read_jsonl(rxf)}
    pop = [p for p in one if p not in excl and p not in sweep and p in ans and p in labels]
    key = lambda p: f"{'agree' if ans[p] == 'yes' else 'disagree'}-{rows[p]['tercile']}"
    order = [s for s, _ in ARM2_QUOTA]
    g7 = np.random.default_rng([SEED, mi, PURPOSE["arm2_draw"]])
    perms = {}
    for s in order:
        members = sorted(p for p in pop if key(p) == s)
        perms[s] = [members[i] for i in g7.permutation(len(members))]
    take = {s: min(q, len(perms[s])) for s, q in ARM2_QUOTA}
    short, k = sum(q for _, q in ARM2_QUOTA) - sum(take.values()), 0
    while short > 0:
        assert any(take[s] < len(perms[s]) for s in order), f"{model}: population smaller than the quota"
        s = order[k % len(order)]
        k += 1
        if take[s] < len(perms[s]):
            take[s], short = take[s] + 1, short - 1
    drawn, pos = [], {s: 0 for s in order}
    while len(drawn) < sum(take.values()):
        for s in order:
            if pos[s] < take[s]:
                drawn.append((perms[s][pos[s]], s))
                pos[s] += 1
    unk_pool = sorted(q for q in rows if rows[q]["class"] == "UNK" and rows[q]["eligible"] and q in labels)
    used, partner = set(), {}
    for p, _ in drawn:
        if len(used) == N_ARM2_UNK:
            break
        if not rows[p]["eligible"]:
            continue
        cand = sorted((dist(rows, p, q), q) for q in unk_pool if q not in used and rows[q]["layer"] == rows[p]["layer"]
                      and not same_neuron(rows, p, q))
        if cand:
            q = cand[0][1]
            assert not same_neuron(rows, p, q)
            used.add(q)
            partner[p], partner[q] = q, p
    entries = [{"pole": p, "role": "ONE", "stratum": s, "matched": partner.get(p), "draw_index": i}
               for i, (p, s) in enumerate(drawn)]
    entries += [{"pole": q, "role": "UNK", "stratum": None, "matched": partner[q], "draw_index": None}
                for p, _ in drawn if p in partner for q in [partner[p]]]
    g8 = np.random.default_rng([SEED, mi, PURPOSE["arm2_distractors"]])
    one_by_t = {t: [q for q in one if rows[q]["tercile"] == t and q in labels] for t in (0, 1, 2)}
    for e in entries:
        p = e["pole"]
        pool = [q for q in one_by_t[rows[p]["tercile"]] if q != p and q != e["matched"] and not same_neuron(rows, p, q)]
        e["distractors"] = g8.choice(pool, 2, replace=False).tolist()
    letters = (["A", "B", "C"] * (len(entries) // 3 + 1))[:len(entries)]
    perm = np.random.default_rng([SEED, mi, PURPOSE["arm2_letters"]]).permutation(len(entries))
    for k, e in enumerate(entries):
        d1, d2 = e.pop("distractors")
        e["truth"] = letters[perm[k]]
        e["candidates"] = {"A": [e["pole"], d1, d2], "B": [d1, e["pole"], d2], "C": [d1, d2, e["pole"]]}[e["truth"]]
    roles["arm2"] = entries
    roles["inputs"]["judge_a0_yn"] = {"path": str(yn), "sha256": NO.sha(yn)}
    roles["inputs"]["reexplain"] = {"path": str(rxf), "sha256": NO.sha(rxf)}
    doses = sorted({2.0, 4.0, alpha_c / 2})
    pl = lambda p: {"pole": p, "layer": rows[p]["layer"], "neuron": rows[p]["neuron"], "sign": rows[p]["sign"]}
    return {"schema": "neuronrw/plan-arm2/v1", "model_key": model, "repo": c["repo"],
            "revision_expected": man["revision"], "branch": c["branch"], "tokname": c["tokname"],
            "window": NO.WINDOW, "bos_id": man["bos_id"], "corpus": NO.S3_CORPUS,
            "corpus_tokens_sha256": man["tokens_sha256"], "d_model": man["hidden"],
            "dose_scale": {"alpha_c": alpha_c, "source": f"plan/dose_scale_{model}.json"}, "doses": doses,
            "primary_dose": alpha_c / 2, "poles": [pl(e["pole"]) for e in entries],
            "neutral_prompts": NEUTRAL_PROMPTS,
            "label_prompts": [pl(p) | {"prompt": f"Here is some text about the following: {labels[p]}\n\n"}
                              for p, _ in drawn[:N_LABEL_PROMPT]],
            "known": known_subset(known, 20),
            "pc": {"poles": arm0["pc"]["poles"], "alpha": alpha_c, "texts": arm0["pc"]["texts"], "floor_nats": 0.05,
                   "ceiling_nats": 15.0},
            "place": {"alphas": [1, max(doses)], "cos_min": 0.95, "ratio_band": [0.9, 1.1]},
            "gen_gate": arm0["gen_gate"] | {"alphas": [1, max(doses)]},
            "floor": arm0["floor"] | {"alpha_fail": max(doses)}, "coherence": COHERENCE,
            "natural_spans": arm0["natural_spans"], "rms_source": f"arm0_{model.lower()} out/arm0/rms.json",
            "sampling": SAMPLING | {"n_samples": 10},
            "draw": {"rule_sha256": hashlib.sha256(json.dumps(ARM2_RULE, sort_keys=True).encode()).hexdigest(),
                     "judge_a0_yn_sha256": NO.sha(yn), "reexplain_sha256": NO.sha(rxf),
                     "n_population": len(pop), "take": take}}


def reexplain_lines(rx):
    """The canonical JSON-lines text of the RE-EXPLAIN requests (neurons_llm request format)."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rx)


def reexplain_manifest(model, rx_pair, roles, judge):
    """Small committed record of the RE-EXPLAIN batch; the requests themselves (about 23 MB per model) are rebuilt by
    `neuron_rw_judge build --step RX`, which calls reexplain_requests() and asserts requests_sha256 (SPEC §5.0)."""
    rx, rxv = rx_pair
    return {"schema": "neuronrw/reexplain-manifest/v2", "model_key": model, "batch": f"rx-{model}",
            "n_requests": len(rx), "requests_sha256": hashlib.sha256(reexplain_lines(rx).encode("utf-8")).hexdigest(),
            "ids": [r["id"] for r in rx], "model": judge["model"], "model_source": judge["sources"],
            "with_vocab": {"batch": f"rxv-{model}", "n_requests": len(rxv),
                           "requests_sha256": hashlib.sha256(reexplain_lines(rxv).encode("utf-8")).hexdigest(),
                           "ids": [r["id"] for r in rxv],
                           "edits": "none: the parent explainer request verbatim, vocabulary lines kept; only the model "
                                    "replaced (B1 variant, SPEC A16)"},
            "parent_requests": roles["inputs"]["parent_explainer_requests"],
            "edits": {"user": f"delete the lines starting with {list(USER_VOCAB)}",
                      "system": [f"replace {SYS_CLAUSE!r} with '.'", f"delete {SYS_BULLET!r}"],
                      "kept_verbatim": "temperature, max_tokens, schema, every other line"}}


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
    arm0 = FIXED_H[model] + ((b["arm0_forward_tokens"] + b["arm0_tonly_tokens"]) / r["forward_tok_s"]
                             + b["arm0_sweep_rows"] / r[gen_key] + b["arm0_score_tokens"] / r["score_tok_s"]) / 3600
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
               "label": ("primary: results/reexplain_<M>.jsonl explanation verbatim (label_set reexplained); "
                         "secondary: roles_<M>.json poles.<pole>.label verbatim (label_set original)")},
    "role": "judge"}

ARM2_RULE = {
    "schema": "neuronrw/arm2-rule/v1", "seed": SEED, "n_one": 80, "n_unk": 40,
    "population": ("ONE poles of the model in roles_<M>.json, minus the Arm 0 sweep poles, the Arm 1 targets and the TeX "
                   "candidates; each needs its Arm 0 yn_true answer on the re-explained label (results/judge_a0-yn-<M>.jsonl, "
                   "label_set reexplained, preflight false) and a re-explained label (results/reexplain_<M>.jsonl)"),
    "strata": ("agreement (yn_true answer yes or no) x parent tercile (0, 1, 2); stratum order agree-0, agree-1, agree-2, "
               "disagree-0, disagree-1, disagree-2"),
    "quota_rule": ("80 split 14, 14, 13, 13, 13, 13 in stratum order; a stratum with fewer poles than its quota gives all "
                   "of them; the total shortfall is then given one pole at a time to the strata in stratum order, "
                   "cycling from agree-0, skipping strata with no undrawn pole"),
    "draw": ("numpy default_rng([20261025, model_index, 7]).permutation over each stratum's poles sorted by pole id, "
             "strata in order, one generator per model; the first quota poles of each permutation are drawn; draw order "
             "= round robin over strata in stratum order through each stratum's permutation"),
    "control_rule": ("in draw order, each drawn ONE pole takes the nearest unused UNK pole of its layer by the NEURONOFF "
                     "distance d = max over density, meanabs, ho_med of |log ratio|, no caliper, among UNK poles with "
                     "eligible true and a re-explained label, never the other pole of the same neuron (asserted); "
                     "ineligible ONE poles and ONE poles in a layer without an unused UNK pole are skipped; stop at 40"),
    "distractor_rule": ("for each Arm 2 pole (ONE poles in draw order, then UNK controls in the same order), two ONE poles "
                        "of the same model and parent tercile with a re-explained label, never the pole, its matched "
                        "partner or the other pole of its neuron, default_rng([20261025, model_index, 8]).choice; the same "
                        "triple and letter at every dose and at alpha 0; truth letters balanced A/B/C by "
                        "default_rng([20261025, model_index, 9]).permutation"),
    "labels": "re-explained labels (results/reexplain_<M>.jsonl) in every judge request and label prompt",
    "retest_seed": "default_rng([20261025, model_index, 13]) draws 10% of the a2-fc3 cells",
    "g_n": "at least 0.7 of the drawn ONE poles contribute at d_p, at every budget ladder step",
    "doses_rule": "sorted({2, 4} | {alpha_c / 2}); primary dose d_p = alpha_c / 2 (plan/dose_scale_<M>.json)",
    "neutral_prompts": NEUTRAL_PROMPTS, "n_samples": 10,
    "judge_pc": ("40 first drawn ONE poles in draw order; prompt 'Here is some text about the following: {label}\\n\\n' "
                 "with the re-explained label; "
                 "10 samples at alpha 0; judged by a2_fc3 with the pole's own triple"),
    "model_index": MODEL_INDEX}


def arm2_judged():
    """A22: the neutral prompts Arm 2 judges (fc3 cells and guesses), default_rng([20261025, 15]).choice(5, 2), sorted."""
    pr = sorted(np.random.default_rng(A22_ARM2["seed"]).choice(len(NEUTRAL_PROMPTS), A22_ARM2["n_prompts"], replace=False).tolist())
    return {"rule": "SPEC §14.2 A22: default_rng([20261025, 15]).choice(5, 2, replace=False), sorted; every pole, dose and "
                    "alpha = 0; retest = round(retest_share x the fc3_steer and fc3_alpha0 requests) by "
                    "default_rng([20261025, model_index, 13]).choice",
            "prompts": pr, "guess_prompts": pr, **{k: A22_ARM2[k] for k in ("retest_share", "retest_tasks", "retest_seed_purpose")}}


def a22_budget(out):
    """A22 cost rule and the worst-case call counts per step (three Arm 2 doses), from the written judge draws."""
    a0 = 0
    for m in MODELS:
        d = json.loads((out / f"judge_draws_{m}.json").read_text())["a22"]
        cls = json.loads((out / f"roles_{m}.json").read_text())["poles"]
        n_one = sum(cls[p]["class"] == "ONE" for p in d["items"])
        a0 += n_one * len(d["tasks"]["ONE"]) + (len(d["items"]) - n_one) * len(d["tasks"]["UNK"]) + \
            n_one * sum(len(v) for v in d["secondary_tasks"].values()) + 2 * d["judge0_pc_n"] + len(d["retest"]) * len(d["retest_tasks"])
    n_arm2 = sum(n for _, n in ARM2_QUOTA) + N_ARM2_UNK
    fc3 = n_arm2 * (1 + A22_ARM2["worst_case_doses"]) * A22_ARM2["n_prompts"]
    a2 = len(MODELS) * (fc3 + n_arm2 * A22_ARM2["n_prompts"] + N_LABEL_PROMPT + int(round(A22_ARM2["retest_share"] * fc3)))
    j0 = 20 * 5 + 20 * 2                       # §9.5: the first 20 Arm 0 items x 5 primary + 20 G-judge0 pairs (frozen)
    j2 = 20 * (len(NEUTRAL_PROMPTS) + 1)       # §9.5: the first 20 Arm 2 ONE poles, alpha = 0 on every prompt + label
    calls = {"J0": j0, "A0": a0, "J2": j2, "A2": a2}
    return {**A22_BUDGET, "calls_worst_case": calls, "calls_worst_case_total": sum(calls.values()),
            "rule": ("SPEC §14.2 A22 (5): price every call from usage.jsonl at usd_per_m_input / usd_per_m_output; after J0 "
                     "the rest is projected (Arm 0 calls at J0's mean yn cost, Arm 2 calls at J0's mean fc3 cost plus "
                     "a2_extra_input_tokens) and Arm 0 does not start if spent + projection > stop_usd; no step (A0, J2, "
                     "A2) starts if spent + its projected cost > stop_usd; after J2, Arm 2 is projected from J2's mean cost")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=str(HERE), help="folder holding dose_scale_<M>.json, arm1_replacement_Q4B.json")
    ap.add_argument("--results", default=str(REPO / "studies/neuronrw/results"),
                    help="folder holding judge_a0-yn-<M>.jsonl and reexplain_<M>.jsonl")
    a = ap.parse_args()
    out, state, results = pathlib.Path(a.out), pathlib.Path(a.state), pathlib.Path(a.results)
    out.mkdir(parents=True, exist_ok=True)
    judge = judge_settings()
    budget = {"rates": RATE, "fixed_h": FIXED_H, "models": {}}
    for m in MODELS:
        roles, arm0, draws, arm1, arm2, rx, b = build(m, out, state, results, judge)
        jdump(out / f"roles_{m}.json", roles, indent=1)
        jdump(out / f"arm0_{m}.json", arm0)
        jdump(out / f"judge_draws_{m}.json", draws)
        jdump(out / f"reexplain_{m}.json", reexplain_manifest(m, rx, roles, judge), indent=1)     # rx = (rx, rxv)
        if arm1 is not None:
            jdump(out / f"arm1_{m}.json", arm1)
        if arm2 is not None:
            jdump(out / f"arm2_{m}.json", arm2)
        b["hours"] = hours(m, b)
        b["hours_at_batch20_rate"] = hours(m, b, "gen_rows_s_batch20")
        b["plan_sha256"] = {f: NO.sha(out / f) for f in sorted(x.name for x in out.glob(f"*_{m}.json*"))
                            if not f.startswith(("dose_scale", "arm1_replacement"))}
        budget["models"][m] = b
        print(m, json.dumps({k: v for k, v in b.items() if k != "plan_sha256"}))
    tot = lambda key: round(sum(budget["models"][m][key][arm] for m in MODELS for arm in ("arm0", "arm1", "arm2")), 3)
    budget["total_hours"], budget["total_hours_at_batch20_rate"] = tot("hours"), tot("hours_at_batch20_rate")
    jdump(out / "judge_prompts.json", JUDGE_PROMPTS | {"judge": judge, "arm2_judged": arm2_judged(),
                                                       "budget": a22_budget(out)}, indent=1)
    jdump(out / "arm2_rule.json", ARM2_RULE, indent=1)
    jdump(out / "budget.json", budget, indent=1)
    print("total", budget["total_hours"], "at batch-20 rate", budget["total_hours_at_batch20_rate"])


if __name__ == "__main__":
    main()
