"""SPEC9 SAMEWEIGHTS verdict (studies/reuse/SPEC9_sameweights.md §2, §4-§8, §10). Offline, NumPy only, on the sameweights bank.

    python3 studies/reuse/scripts/verdict_sameweights.py --run studies/reuse/results/sameweights/<n>       (the directory holding t15/)
    failing inputs, each must make its target fail: --failing-input known_next_case | capture_wrong_layer | swap_same_neuron | room_shuffled

NEW/REUSED register (every name below was checked against the tree on branch research/sameweights; the dry run exercises each):
  REUSED studies/reuse/scripts/verdict.py: REPO, rel, sha256, boot(rows, stat, art) (bootstrap over neurons through unite_stats.boot_neurons, rows
      keyed by "neuron", 2,000 draws, seed 0, 95% percentile), med_of(key), readable(b), N_BOOT 2000, SEED 0.
  REUSED studies/reuse/scripts/verdict2.py: gate(value, passes, fi_value, fi_failed, fi_input, identity, reason, art, **kw) -> {.., ok = pass and
      failing_input_failed}.
  REUSED studies/reuse/scripts/verdict_birth.py: key_of(j) "<pole>__c<c>", split_of(j) "<pole>__c<ceiling c>", mask_from(members, n_up, W).
  REUSED studies/reuse/scripts/verdict_dating.py: load_gates(gates, run, M, steps, mode) (the known_number, completeness and capture_identity records
      of a load's metrics.json with their failing inputs, the capture identity at ID_TOL 1e-5; mode capture_wrong_layer reads layer L-1), share(key).
  REUSED studies/reuse/scripts/sniper_items.py: CORPUS (the harvest corpus directory; --doc-offsets defaults to CORPUS / doc_offsets.npy).
  REUSED files: --items studies/reuse/inputs/birth_items.json (primary[*] and fresh[*]: job, pole, c, layer, tercile, birth, J_tok, O_tok, ceiling
      {c, sides_tok} or null); --birth-verdict studies/reuse/results/birth/verdict_birth.json (cases.primary_birth[*] and cases.fresh_birth[*]: job,
      cancelled; rules.S1.s.value 0.12 on the fresh cases, rules.S3.s.value 0.12 on the primary, rules.S1.null_s.p95 0.06); --spec6-bank
      studies/reuse/results/generic/1/generic/t15 (prebirth/<case>__J.npz and __O.npz: t, side, pole, tok, D_layer [50] int16, D_neuron [50] int32;
      SPEC6's T_15 bank; in this worktree it is absent, in ../interp_research-reuse it is an untracked local pull, on S3 under
      results/reuse/generic/1/out/generic/t15); --doc-offsets the harvest corpus's doc_offsets.npy (as build_items_birthobject.py reads it); --spec
      studies/reuse/SPEC9_sameweights.md (§7 rows and §10 rows asserted verbatim).
  NEW bank (infra/aws_pg/jobs/reuse_sameweights.py), <run>/t15/: metrics.json (stage "sameweights", t "T_15", status "done", items_sha256, width,
      known_number, completeness, capture_identity, swap_validity, known_spec6, exclusion, high_background, n_to_read, n_done, timing_s,
      download_and_corpus_s, load_s, cases {job: s_O, s_swap_k, s_O_swap_k, aP_mean, known {J, O} (primary), path}, ceiling {split: s, path});
      high_background.json (n_up, n_entries, count, members [layer, neuron, ā]); swaps.json (swaps {job: [3 source jobs]}); samples/cases.json;
      sets/<case>.npz (job, pole, layer, t, sets, swap_jobs [3], swap_poles [3]; per set X of J, O, swap_1..3: tok_X, D_layer_X, D_neuron_X, D_in_B_X,
      top_idx_X, top_A_X, top_abar_X, aP_X, aP_mean_X); ceiling/<split>.npz (split, pole, layer, c, t, sets; per side side1, side2 the same set fields
      without aP).
  NEW here: check_complete, the draw of the swaps re-implemented from the spec's words (default_rng(9), cases in item order, rng.choice over the pool
      on another neuron, 3 without replacement) and compared with the banked draw, the same-neuron failing input, first_outside (D' rebuilt from the
      top-200 bank and B_t), the room's cross-split shuffle, the shared-document flag (the items carry none: their `flagged` field is UNITE's judge
      decoy test, SPEC.md §4), the rules W2 and W2f, the §8 restricted read, grid.

Bank. Before any number: metrics.json says stage sameweights, t T_15, status done and the items' sha256 and holds every gate record; every case of
both sets has its sets npz, every distinct primary ceiling split its ceiling npz, every primary case its two SPEC6 prebirth files; high_background.json,
swaps.json, samples/cases.json, the birth verdict with every case and the doc offsets exist. Otherwise exit 4 and nothing is written. Every npz's
job, pole, layer and J and O* contexts are asserted equal to the items'; every overlap recomputed from the npz is asserted equal to metrics.json.
Quantities (§2). D'(X) = the banked top 50 with B_t excluded. s_O = |D'(J) ∩ D'(O*)| / 50; s_swap_k = |D'(J) ∩ D'(swap_k)| / 50; s_swap = their mean
over k = 1..3; d = s_O - s_swap per case; s_O_swap = the mean over k of |D'(O*) ∩ D'(swap_k)| / 50. Live: SPEC4's live flags at birth (the birth
verdict's primary_birth and fresh_birth rows, not cancelled). Neuron = the pole without its sign.
Gates (§5), each with its value, its failing input and an identity value; under a failing-input flag the input is put in place of the value:
    known_number, completeness, capture_identity (capture_wrong_layer): the job's records (verdict_dating.load_gates).
    known_spec6 (known_next_case): median over the primary cases of |D'(X) ∩ D'_SPEC6(X)| / 50 for X = J and for X = O*, each at least 0.90; failing
        input the next case's SPEC6 set (item order, cyclic); identity SPEC6's sets against themselves. Equal to the job's record, case by case.
    exclusion: no member of any banked D' in B_t (recomputed member by member from high_background.json, and every D_in_B flag False); B_t holds
        round(0.01 n_entries) members (3,412 on O7); every D' equals the first 50 entries outside B_t of its own top-200 bank. Failing input
        (computed every time): the unexcluded rankings (the first 50 of every top-200 bank) against B_t: members found. Identity: B_t's members.
    swap_validity (swap_same_neuron): every case's three swap sources equal this verdict's draw, are three distinct other cases on another neuron,
        and each swapped set's contexts equal its source's capped J contexts in the items; value the number of cases with a problem. Failing input:
        per case swap_1 replaced by a case on P's own neuron (the first other case on it in item order, else the case itself). Identity: each case's
        own J contexts checked against its items' J_tok (mismatches).
    room (room_shuffled): median over the primary ceiling splits of |D'(side 1) ∩ D'(side 2)| / 50 minus 0.060, at least 0.20. Failing input: the
        side-2 sets shuffled across splits (numpy default_rng(0).permutation over the splits in sorted order). Identity: side 1 against itself.
    A failed gate stamps every rule "not read" (§5).
Rules (§6). W2 on the live primary cases, W2f on the live fresh cases (W2f decides): the median over live cases of d, bootstrap over neurons
(2,000 draws, seed 0, 95% percentile); interval above 0.03 (lo > 0.03) -> H_weights refuted (the overlap is specific to the two clusters); below
0.03 (hi < 0.03) -> H_specific refuted; containing 0.03 -> not separated. The line is half of SPEC4's two-neuron null' 95th percentile (0.060, read
from the birth verdict and asserted).
Reported, no rule, per set: s_swap's median with interval against 0.060 (above when lo > 0.060: the two-neuron null under-states what two context
sets on one pole share); the share of live cases with s_O > s_swap; the per-swap overlaps (median per swap index) and the per-case spread (max - min
of the three, median); s_O_swap; s_O at T_15 beside SPEC4's s' at birth (0.120 fresh, rules.S1; 0.120 primary, rules.S3); §8's restricted read
(per case only the swaps on which P's mean a_P is at least a tenth of its mean a_P on J; cases with none dropped and counted; d, its interval and its
reading against 0.03); the shared-document flag (J and O* share a document: the marked tokens' documents by searchsorted(doc_offsets, tok,
"right"), build_items_birthobject.py's rule), its count and d on the cases without one; GPU hours from metrics.json.
Samples: the job's three sample cases (prompts and marked tokens of J, O*, swap_1, their D') with s_O, s_swap and d recomputed here; per set the live
case with the largest d and the one with the smallest, with every set's D' and a_P means (samples/sameweights_samples.json).
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/.
Exit: 0 every gate passed; 1 a gate failed (named), or under a failing-input flag its target failed as it must; 3 a failing-input flag's target
passed (the verdict cannot fail: broken); 4 the bank is incomplete.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sniper_items as SI  # noqa: E402  (CORPUS: the harvest corpus directory)
import verdict as V  # noqa: E402  (boot, med_of, readable, N_BOOT, SEED)
import verdict2 as V2  # noqa: E402  (gate)
import verdict_birth as VB  # noqa: E402  (key_of, split_of, mask_from)
import verdict_dating as VD  # noqa: E402  (load_gates, share)
from verdict import REPO, rel, sha256  # noqa: E402

M = 50
CAP = 12
N_SWAP, SWAP_SEED = 3, 9
SETS = ("J", "O") + tuple(f"swap_{k}" for k in range(1, N_SWAP + 1))
KNOWN_LINE = 0.90                # §4
NULL_P95 = 0.060                 # SPEC4's two-neuron null' 95th percentile (rules.S1.null_s.p95)
ROOM_LINE = 0.20                 # §5
W_LINE = 0.03                    # §6
ACT_FRAC = 0.1                   # §8
GPU_CAP = 0.8                    # §7
FRAC = 0.01
STEP = "t15"
MODES = ("known_next_case", "capture_wrong_layer", "swap_same_neuron", "room_shuffled")
TARGETS = {"known_next_case": ["known_spec6"], "capture_wrong_layer": [f"capture_identity {STEP}"], "swap_same_neuron": ["swap_validity"], "room_shuffled": ["room"]}
PRED = [  # SPEC9 §7, verbatim; each row is asserted to be in the spec
    ("s_O", "| s_O primary at T_15; fresh | 0.12 [0.10, 0.14]; 0.12 [0.08, 0.16] | outside [0.04, 0.25] |"),
    ("s_swap", "| s_swap primary; fresh | 0.02 [0.01, 0.04]; 0.02 [0.01, 0.04] | outside [0.00, 0.10] |"),
    ("d", "| d primary (W2); fresh (W2f) | 0.09 [0.06, 0.12]; 0.09 [0.05, 0.13] | outside [0.00, 0.20] |"),
    ("share", "| share of cases with s_O > s_swap, fresh | 0.80 [0.70, 0.88] | outside [0.5, 0.95] |"),
    ("known", "| known number (median overlap with SPEC6's sets) | 0.96 [0.92, 1.00] | under 0.90 |"),
    ("gpu", "| GPU hours (one load, captures only) | 0.25 [0.15, 0.45] | over 0.8 |")]
GRID_ROWS = ["| W2 | | |", "| W2f | | |", "| gates | | |", "| GPU hours | | |"]   # §10, verbatim


def stop(missing: list):
    print("SAMEWEIGHTS_BANK_INCOMPLETE: the bank lacks what SPEC9 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def capped(toks) -> list:
    return [int(t) for t in list(toks)[:CAP]]


def neuron_of(pole: str) -> str:
    return pole[:-1]


def ov(A, B) -> float:
    return len(set(map(tuple, A)) & set(map(tuple, B))) / M


def set_of(z, x: str) -> list:
    return list(zip(z[f"D_layer_{x}"].astype(int).tolist(), z[f"D_neuron_{x}"].astype(int).tolist()))


def first_outside(z, x: str, mask: np.ndarray, W: int):
    """The first 50 entries of the set's top-200 bank outside B_t (None when the bank holds fewer than 50 outside), and the first 50 entries."""
    lk = [(int(i // W), int(i % W)) for i in z[f"top_idx_{x}"]]
    out = [p for p in lk if not mask[p]][:M]
    return (out if len(out) == M else None), lk[:M]


def draw(cases: list) -> dict:
    """SPEC9 §2's swap draw, written here from the spec's words: one default_rng(9); per case in item order three distinct cases drawn without
    replacement from the cases on another neuron, in item order."""
    rng = np.random.default_rng(SWAP_SEED)
    out = {}
    for j in cases:
        pool = [c["job"] for c in cases if neuron_of(c["pole"]) != neuron_of(j["pole"])]
        out[j["job"]] = [pool[int(i)] for i in rng.choice(len(pool), N_SWAP, replace=False)]
    return out


def check_complete(d: pathlib.Path, items: dict, isha: str, spec6: pathlib.Path, bv: pathlib.Path, docs: pathlib.Path) -> list:
    miss = []
    p = d / "metrics.json"
    if not p.exists():
        return [f"{rel(p)}: no metrics.json"]
    mt = json.loads(p.read_text())
    for k, want in (("stage", "sameweights"), ("t", "T_15"), ("status", "done"), ("items_sha256", isha)):
        if mt.get(k) != want:
            miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
    for k in ("known_number", "completeness", "capture_identity", "swap_validity", "known_spec6", "exclusion", "high_background", "width"):
        if k not in mt:
            miss.append(f"{rel(p)}: no {k} record")
    for f in ("high_background.json", "swaps.json", "samples/cases.json"):
        if not (d / f).exists():
            miss.append(f"{rel(d)}/{f}")
    for c in items["primary"] + items["fresh"]:
        r = mt.get("cases", {}).get(c["job"])
        if r is None or not (d / r.get("path", "-")).exists():
            miss.append(f"{rel(p)}: case {c['job']} (sets npz)")
    for key in sorted({VB.split_of(j) for j in items["primary"] if j["ceiling"] is not None}):
        r = mt.get("ceiling", {}).get(key)
        if r is None or not (d / r.get("path", "-")).exists():
            miss.append(f"{rel(p)}: ceiling split {key}")
    for j in items["primary"]:
        for x in ("J", "O"):
            q = spec6 / "prebirth" / f"{VB.key_of(j)}__{x}.npz"
            if not q.exists():
                miss.append(f"{rel(q)} (SPEC6's T_15 bank)")
    if not bv.exists():
        miss.append(f"{rel(bv)} (SPEC4's birth verdict)")
    else:
        b = json.loads(bv.read_text())["cases"]
        for s, k in (("primary", "primary_birth"), ("fresh", "fresh_birth")):
            have = {r["job"] for r in b.get(k, [])}
            miss += [f"{rel(bv)}: {k} lacks {c['job']}" for c in items[s] if c["job"] not in have]
    if not docs.exists():
        miss.append(f"{rel(docs)} (doc offsets)")
    return miss


def w_rule(rows: list, art) -> dict:
    b = V.boot(rows, V.med_of("d"), art)
    if not V.readable(b):
        v = "cannot be read"
    elif b["lo"] > W_LINE:
        v = "H_weights refuted: the interval is above 0.03 (the overlap is specific to the two clusters)"
    elif b["hi"] < W_LINE:
        v = "H_specific refuted: the interval is below 0.03"
    else:
        v = "not separated: the interval contains 0.03"
    return {**b, "line": W_LINE, "statistic": "median over live cases of d = s_O - s_swap", "n_cases": len(rows), "verdict": v}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the directory holding t15/")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/birth_items.json"))
    ap.add_argument("--birth-verdict", default=str(REPO / "studies/reuse/results/birth/verdict_birth.json"), help="SPEC4's verdict: the live flags at birth")
    ap.add_argument("--spec6-bank", default=str(REPO / "studies/reuse/results/generic/1/generic/t15"), help="SPEC6's T_15 step directory (prebirth/)")
    ap.add_argument("--doc-offsets", default=str(SI.CORPUS / "doc_offsets.npy"))
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC9_sameweights.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/sameweights"))
    ap.add_argument("--failing-input", choices=MODES, default=None)
    return ap


def main():
    a = parser().parse_args()
    mode = a.failing_input
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    spec = pathlib.Path(a.spec).read_text()
    for _, row in PRED:
        assert row in spec, ("SPEC9 §7 row not found verbatim", row)
    for row in GRID_ROWS:
        assert row in spec, ("SPEC9 §10 row not found verbatim", row)
    items = json.loads(pathlib.Path(a.items).read_text())
    isha = sha256(a.items)
    P, F = items["primary"], items["fresh"]
    cases = P + F
    by = {c["job"]: c for c in cases}
    pset = {j["job"] for j in P}
    assert len(by) == len(cases), "a job id repeats across the sets"
    run, spec6, bvp, docp = pathlib.Path(a.run), pathlib.Path(a.spec6_bank), pathlib.Path(a.birth_verdict), pathlib.Path(a.doc_offsets)
    d = run / STEP
    miss = check_complete(d, items, isha, spec6, bvp, docp)
    if miss:
        stop(miss)
    mt = json.loads((d / "metrics.json").read_text())
    W = int(mt["width"])
    hb = json.loads((d / "high_background.json").read_text())
    mask = VB.mask_from(hb["members"], hb["n_up"], W)
    bv = json.loads(bvp.read_text())
    assert abs(bv["rules"]["S1"]["null_s"]["p95"] - NULL_P95) < 1e-12 and abs(bv["rules"]["S3"]["null_s"]["p95"] - NULL_P95) < 1e-12, \
        ("SPEC4's two-neuron null' 95th percentile is not 0.060", bv["rules"]["S1"]["null_s"]["p95"])
    cancelled = {r["job"]: bool(r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
    offsets = np.load(docp)
    doc = lambda toks: set(np.searchsorted(offsets, np.asarray(toks, np.int64), "right").tolist())
    art_cases = [rel(d / "metrics.json"), rel(d / "sets") + "/*.npz", rel(bvp)]

    # ------------------------------------------------------------------------ every case: D' per set, overlaps, a_P means, exclusion scan
    rows, Dsets = [], {}
    ex = {"n_sets": 0, "n_members": 0, "n_in_B": 0, "n_flagged": 0, "n_not_first_outside": 0, "n_bank_short": 0, "fi_found": 0, "fi_sets_with_B": 0}

    def scan(z, x):
        D = set_of(z, x)
        fo, top50 = first_outside(z, x, mask, W)
        ex["n_sets"] += 1
        ex["n_members"] += len(D)
        ex["n_in_B"] += int(sum(mask[p] for p in D))
        ex["n_flagged"] += int(z[f"D_in_B_{x}"].sum())
        ex["n_bank_short"] += int(fo is None)
        ex["n_not_first_outside"] += int(fo is not None and fo != D)
        n0 = int(sum(mask[p] for p in top50))
        ex["fi_found"] += n0
        ex["fi_sets_with_B"] += int(n0 > 0)
        return D

    for c in cases:
        r = mt["cases"][c["job"]]
        z = np.load(d / r["path"])
        assert str(z["job"]) == c["job"] and str(z["pole"]) == c["pole"] and int(z["layer"]) == c["layer"], (r["path"], "the npz is of another case")
        assert [str(x) for x in z["sets"]] == list(SETS), (r["path"], [str(x) for x in z["sets"]])
        assert z["tok_J"].tolist() == capped(c["J_tok"]) and z["tok_O"].tolist() == capped(c["O_tok"]), (r["path"], "the J or O* contexts are not the items'")
        D = {x: scan(z, x) for x in SETS}
        Dsets[c["job"]] = D
        sk = [ov(D["J"], D[f"swap_{k}"]) for k in range(1, N_SWAP + 1)]
        so = [ov(D["O"], D[f"swap_{k}"]) for k in range(1, N_SWAP + 1)]
        s_O = ov(D["J"], D["O"])
        aP = {x: float(z[f"aP_mean_{x}"]) for x in SETS}
        assert s_O == r["s_O"] and sk == r["s_swap_k"] and so == r["s_O_swap_k"], (c["job"], "an overlap differs from metrics.json")
        assert all(abs(aP[x] - float(np.mean(z[f"aP_{x}"]))) <= 1e-12 and abs(aP[x] - r["aP_mean"][x]) <= 1e-12 for x in SETS), (c["job"], "a_P means differ")
        act = [aP[f"swap_{k}"] >= ACT_FRAC * aP["J"] for k in range(1, N_SWAP + 1)]
        kept = [s for s, ok in zip(sk, act) if ok]
        rows.append({"job": c["job"], "pole": c["pole"], "neuron": neuron_of(c["pole"]), "layer": c["layer"], "tercile": c["tercile"],
                     "set": "primary" if c["job"] in pset else "fresh", "live": not cancelled[c["job"]], "s_O": s_O, "s_swap_k": sk, "s_swap": float(np.mean(sk)),
                     "d": s_O - float(np.mean(sk)), "s_O_swap_k": so, "s_O_swap": float(np.mean(so)), "o_gt_swap": s_O > float(np.mean(sk)),
                     "swap_range": max(sk) - min(sk), "aP_mean": aP, "act_ok": act, "n_act_ok": len(kept),
                     "d_restricted": s_O - float(np.mean(kept)) if kept else None, "aP_J_nonpositive": aP["J"] <= 0,
                     "swaps": [str(s) for s in z["swap_jobs"]], "swap_tok": {k: z[f"tok_swap_{k}"].tolist() for k in range(1, N_SWAP + 1)}, "tok_J": z["tok_J"].tolist(),
                     "shares_document": bool(doc(capped(c["J_tok"])) & doc(capped(c["O_tok"]))), "path": rel(d / r["path"])})
    R = {x["job"]: x for x in rows}

    # ------------------------------------------------------------------------ the ceiling splits
    splits = sorted({VB.split_of(j) for j in P if j["ceiling"] is not None})
    side = {}
    for key in splits:
        r = mt["ceiling"][key]
        z = np.load(d / r["path"])
        assert str(z["split"]) == key and [str(x) for x in z["sets"]] == ["side1", "side2"], (r["path"], "the npz is of another split")
        j = next(j for j in P if VB.split_of(j) == key)
        assert [z["tok_side1"].tolist(), z["tok_side2"].tolist()] == [capped(t) for t in j["ceiling"]["sides_tok"]], (key, "the sides are not the items'")
        side[key] = {x: scan(z, x) for x in ("side1", "side2")}
        assert ov(side[key]["side1"], side[key]["side2"]) == r["s"], (key, "s differs from metrics.json")

    # ------------------------------------------------------------------------ gates
    gates = {}
    VD.load_gates(gates, run, {STEP: mt}, [(STEP, 15)], mode)
    # known number against SPEC6's T_15 sets
    S6 = {}
    for j in P:
        S6[j["job"]] = {}
        for x, toks in (("J", j["J_tok"]), ("O", j["O_tok"])):
            z6 = np.load(spec6 / "prebirth" / f"{VB.key_of(j)}__{x}.npz")
            assert str(z6["t"]) == "T_15" and str(z6["pole"]) == j["pole"] and z6["tok"].tolist() == capped(toks), (j["job"], x, "SPEC6's npz is not this case's")
            S6[j["job"]][x] = list(zip(z6["D_layer"].astype(int).tolist(), z6["D_neuron"].astype(int).tolist()))
    pj = [j["job"] for j in P]
    kn = {x: [ov(Dsets[q][x], S6[q][x]) for q in pj] for x in ("J", "O")}
    assert all(mt["cases"][q]["known"][x] == kn[x][i] for x in ("J", "O") for i, q in enumerate(pj)), "the job's known-number record differs from SPEC6's local bank"
    kn_val = {x: float(np.median(v)) for x, v in kn.items()}
    kn_fi = {x: float(np.median([ov(Dsets[pj[i]][x], S6[pj[(i + 1) % len(pj)]][x]) for i in range(len(pj))])) for x in ("J", "O")}
    kn_id = {x: float(np.median([ov(S6[q][x], S6[q][x]) for q in pj])) for x in ("J", "O")}
    v = kn_fi if mode == "known_next_case" else kn_val
    gates["known_spec6"] = V2.gate(v, min(v.values()) >= KNOWN_LINE, kn_fi, max(kn_fi.values()) < KNOWN_LINE, "the next case's SPEC6 set (item order, cyclic)", kn_id,
                                   "SPEC6's sets against themselves", art_cases + [rel(spec6 / "prebirth") + "/*.npz"], line=KNOWN_LINE, n_cases=len(pj),
                                   min_overlap={x: float(np.min(v_)) for x, v_ in kn.items()}, job_record={k: mt["known_spec6"][k] for k in ("value", "pass")},
                                   statistic="median over primary cases of |D'(X) ∩ D'_SPEC6(X)| / 50, X = J and O*, each at least 0.90",
                                   reading="the next case's SPEC6 sets" if mode == "known_next_case" else "the case's own SPEC6 sets")
    # exclusion
    n_ent = int(hb["n_up"]) * W
    count_ok = hb["count"] == round(FRAC * n_ent) == len(hb["members"]) and hb["n_entries"] == n_ent
    ex_val = {"n_in_B": ex["n_in_B"], "n_flagged": ex["n_flagged"], "n_not_first_outside": ex["n_not_first_outside"], "B_count": hb["count"]}
    gates["exclusion"] = V2.gate(ex_val, ex["n_in_B"] == 0 and ex["n_flagged"] == 0 and ex["n_not_first_outside"] == 0 and count_ok, ex["fi_found"], ex["fi_found"] > 0,
                                 "the unexcluded rankings (the first 50 of every top-200 bank) against B_t: members found", int(mask.sum()),
                                 "B_t's members against B_t: every member found", art_cases + [rel(d / "ceiling") + "/*.npz", rel(d / "high_background.json")],
                                 n_sets=ex["n_sets"], n_members=ex["n_members"], n_bank_short=ex["n_bank_short"], fi_sets_with_B=ex["fi_sets_with_B"],
                                 count_rule=f"round({FRAC} x {n_ent}) = {round(FRAC * n_ent)}", count_ok=bool(count_ok), job_record=mt["exclusion"])
    # swap validity
    want = draw(cases)
    sn = {}
    for j in cases:
        same = [c["job"] for c in cases if neuron_of(c["pole"]) == neuron_of(j["pole"]) and c["job"] != j["job"]]
        sn[j["job"]] = (same or [j["job"]])[0]

    def problems(j, srcs, toks) -> list:
        out = [] if len(set(srcs)) == len(srcs) else ["two swaps name one case"]
        for k, s in enumerate(srcs, 1):
            if s == j["job"] or neuron_of(by[s]["pole"]) == neuron_of(j["pole"]):
                out.append(f"swap_{k} {s} is on P's neuron")
            if toks[k] != capped(by[s]["J_tok"]):
                out.append(f"swap_{k}'s contexts are not {s}'s J contexts")
        return out

    bad = {}
    for j in cases:
        r = R[j["job"]]
        bad[j["job"]] = (["the banked draw is not default_rng(9)'s"] if r["swaps"] != want[j["job"]] else []) + problems(j, r["swaps"], r["swap_tok"])
    fi = {j["job"]: problems(j, [sn[j["job"]]] + R[j["job"]]["swaps"][1:], {1: capped(by[sn[j["job"]]]["J_tok"]), **{k: R[j["job"]]["swap_tok"][k] for k in (2, 3)}})
          for j in cases}
    n_bad, n_fi = sum(bool(x) for x in bad.values()), sum(bool(x) for x in fi.values())
    n_id = sum(R[j["job"]]["tok_J"] != capped(j["J_tok"]) for j in cases)
    v = n_fi if mode == "swap_same_neuron" else n_bad
    gates["swap_validity"] = V2.gate(v, v == 0, n_fi, n_fi > 0, "per case swap_1 replaced by a case on P's own neuron (the first other case on it in item order, else the case)",
                                     n_id, "each case's own J contexts checked against its items' J_tok: mismatches", art_cases + [rel(d / "swaps.json"), rel(a.items)],
                                     n_cases=len(cases), problems=[f"{q}: {p}" for q, ps in bad.items() for p in ps][:20], job_record={k: mt["swap_validity"][k] for k in ("value", "pass")},
                                     n_swap_sources_distinct=len({s for r in rows for s in r["swaps"]}),
                                     reading="the same-neuron swap in place of swap_1" if mode == "swap_same_neuron" else "the banked swaps")
    # room
    s_ceil = [ov(side[k]["side1"], side[k]["side2"]) for k in splits]
    perm = np.random.default_rng(0).permutation(len(splits))
    s_sh = [ov(side[splits[i]]["side1"], side[splits[int(perm[i])]]["side2"]) for i in range(len(splits))]
    room, room_fi = float(np.median(s_ceil)) - NULL_P95, float(np.median(s_sh)) - NULL_P95
    room_id = float(np.median([ov(side[k]["side1"], side[k]["side1"]) for k in splits])) - NULL_P95
    v = room_fi if mode == "room_shuffled" else room
    gates["room"] = V2.gate(v, v >= ROOM_LINE, room_fi, room_fi < ROOM_LINE, "the side-2 sets shuffled across splits (default_rng(0).permutation, splits in sorted order)",
                            room_id, "side 1 against itself, minus 0.060", [rel(d / "metrics.json"), rel(d / "ceiling") + "/*.npz"], line=ROOM_LINE, null_p95=NULL_P95,
                            ceiling_median=float(np.median(s_ceil)), shuffled_median=float(np.median(s_sh)), n_splits=len(splits),
                            n_fixed_points=int((perm == np.arange(len(splits))).sum()), spec4_reading="0.38 - 0.06",
                            reading="the shuffled halves" if mode == "room_shuffled" else "the splits' own halves")
    failed = [k for k, g in gates.items() if not g["ok"]]

    # ------------------------------------------------------------------------ rules (§6)
    live = {s: [r for r in rows if r["set"] == s and r["live"]] for s in ("primary", "fresh")}
    rules = {}
    for name, s in (("W2", "primary"), ("W2f", "fresh")):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else {**w_rule(live[s], art_cases), "set": s, "decides": name == "W2f"}

    # ------------------------------------------------------------------------ reported, no rule
    s4 = {"primary": bv["rules"]["S3"]["s"]["value"], "fresh": bv["rules"]["S1"]["s"]["value"]}
    rep = {"gates_failed": failed}
    for s, rs in live.items():
        rr = [r for r in rs if r["d_restricted"] is not None]
        nd = [r for r in rs if not r["shares_document"]]
        sw = V.boot(rs, V.med_of("s_swap"), art_cases)
        rep[s] = {"n_live": len(rs), "n_cases": sum(r["set"] == s for r in rows),
                  "s_O_T15": {**V.boot(rs, V.med_of("s_O"), art_cases), "spec4_s_prime_at_birth": s4[s]},
                  "s_swap": {**sw, "null_p95": NULL_P95, "above_null_p95": V.readable(sw) and sw["lo"] > NULL_P95},
                  "share_s_O_gt_s_swap": V.boot(rs, VD.share("o_gt_swap"), art_cases),
                  "per_swap_median": [float(np.median([r["s_swap_k"][k] for r in rs])) for k in range(N_SWAP)],
                  "per_case_spread_median": float(np.median([r["swap_range"] for r in rs])), "per_case_spread_max": float(max(r["swap_range"] for r in rs)),
                  "s_O_swap": V.boot(rs, V.med_of("s_O_swap"), art_cases), "d": V.boot(rs, V.med_of("d"), art_cases),
                  "restricted": {**V.boot(rr, V.med_of("d_restricted"), art_cases), "n_cases": len(rr), "n_dropped": len(rs) - len(rr),
                                 "n_swaps_kept": sum(r["n_act_ok"] for r in rs), "n_swaps": N_SWAP * len(rs), "n_aP_J_nonpositive": sum(r["aP_J_nonpositive"] for r in rs),
                                 "rule": "per case only the swaps with P's mean a_P at least 0.1 of its mean a_P on J; d_restricted = s_O - their mean s_swap_k"},
                  "shared_document": {"n_sharing": sum(r["shares_document"] for r in rs), "d_without": V.boot(nd, V.med_of("d"), art_cases), "n_without": len(nd),
                                      "rule": "J and O* share a document: searchsorted(doc_offsets, marked token, 'right') of the capped contexts intersect"}}
        rq = rep[s]["restricted"]
        rq["reading"] = ("cannot be read" if not V.readable(rq) else "above 0.03" if rq["lo"] > W_LINE else "below 0.03" if rq["hi"] < W_LINE else "contains 0.03")
        dw = rep[s]["shared_document"]["d_without"]
        rep[s]["shared_document"]["reading"] = ("cannot be read" if not V.readable(dw) else "above 0.03" if dw["lo"] > W_LINE else "below 0.03" if dw["hi"] < W_LINE
                                                else "contains 0.03")
    wall = mt.get("download_and_corpus_s", 0) + mt.get("load_s", 0) + mt["timing_s"].get("wall_after_load", float("nan"))
    rep["gpu_hours"] = {"job_wall_hours": float(wall) / 3600 if np.isfinite(wall) else None, "captures": mt.get("captures"), "tokens_forwarded": mt.get("tokens_forwarded"),
                        "memory_max_allocated_gb": mt.get("memory_max_allocated_gb"), "device_name": mt.get("device_name"),
                        "note": "download + load + after-load seconds from metrics.json; the billed instance time is the launcher's record"}

    # ------------------------------------------------------------------------ samples
    sc = json.loads((d / "samples" / "cases.json").read_text())
    samples = {"job_samples": {q: {**x, "verdict_s_O": R[q]["s_O"], "verdict_s_swap": R[q]["s_swap"], "verdict_d": R[q]["d"]} for q, x in sc.items()}, "extremes": {}}
    for s, rs in live.items():
        for tag, r in (("largest_d", max(rs, key=lambda r: (r["d"], r["job"]))), ("smallest_d", min(rs, key=lambda r: (r["d"], r["job"])))):
            samples["extremes"][f"{s}_{tag}"] = {k: r[k] for k in ("job", "pole", "s_O", "s_swap_k", "s_swap", "d", "aP_mean", "swaps", "shares_document", "path")} | \
                {"D": {x: [list(p) for p in Dsets[r["job"]][x]] for x in SETS}}

    # ------------------------------------------------------------------------ the §7 predictions
    f3 = lambda x: "null" if x is None or not np.isfinite(x) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    within = lambda x, lo, hi: x is not None and np.isfinite(x) and lo <= x <= hi
    both = lambda k, lo, hi: "landed" if all(within(rep[s][k]["value"], lo, hi) for s in ("primary", "fresh")) else "refuted"
    note = f" (gates failed: {', '.join(failed)})" if failed else ""

    def pred(name):
        if name == "s_O":
            return f"{iv(rep['primary']['s_O_T15'])}; {iv(rep['fresh']['s_O_T15'])}", both("s_O_T15", 0.04, 0.25) + note
        if name == "s_swap":
            return f"{iv(rep['primary']['s_swap'])}; {iv(rep['fresh']['s_swap'])}", both("s_swap", 0.00, 0.10) + note
        if name == "d":
            if failed:
                return "not read", "not read: gates failed " + ", ".join(failed)
            return f"{iv(rules['W2'])}; {iv(rules['W2f'])}", "landed" if all(within(rules[n]["value"], 0.00, 0.20) for n in ("W2", "W2f")) else "refuted"
        if name == "share":
            b = rep["fresh"]["share_s_O_gt_s_swap"]
            return iv(b), ("landed" if within(b["value"], 0.5, 0.95) else "refuted") + note
        if name == "known":
            return f"J {f3(kn_val['J'])}, O* {f3(kn_val['O'])}", "refuted" if min(kn_val.values()) < KNOWN_LINE else "landed"
        h = rep["gpu_hours"]["job_wall_hours"]
        return (f3(h) + " h of job wall time", "refuted" if h > GPU_CAP else "landed") if h is not None else ("not in the bank", "not read here")
    preds = [{"row": row, "observed": pred(k)[0], "outcome": pred(k)[1]} for k, row in PRED]

    # ------------------------------------------------------------------------ outputs
    count = {"primary": len(P), "fresh": len(F), "primary_live": len(live["primary"]), "fresh_live": len(live["fresh"]),
             "neurons": {s: len({r["neuron"] for r in live[s]}) for s in live}, "splits": len(splits), "sets_scanned": ex["n_sets"],
             "captures": mt.get("captures"), "tokens_forwarded": mt.get("tokens_forwarded")}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": isha, "birth_verdict": rel(bvp), "spec6_bank": rel(spec6), "doc_offsets": rel(docp),
                      "spec": rel(a.spec), "n_boot": V.N_BOOT, "seed": V.SEED, "failing_input_mode": mode, "pg_git_sha": mt.get("pg_git_sha"),
                      "device_name": mt.get("device_name")},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds,
           "cases": [{k: x for k, x in r.items() if k not in ("swap_tok", "tok_J")} for r in rows], "splits": {k: {"s": s_} for k, s_ in zip(splits, s_ceil)}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    enc = lambda x: rel(x) if isinstance(x, pathlib.Path) else int(x) if isinstance(x, (np.integer, np.bool_)) else float(x)
    (out / "verdict_sameweights.json").write_text(json.dumps(res, indent=1, default=enc))
    (out / "samples" / "sameweights_samples.json").write_text(json.dumps(samples, indent=1, default=enc))
    (out / "GRID9.md").write_text(grid(res, rel(out / "verdict_sameweights.json")))

    g4 = lambda x: "null" if x is None else json.dumps(x, default=enc) if isinstance(x, dict) else f"{x:.4g}"
    print(count_line(count))
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])} -> "
              f"{'pass' if g['ok'] else 'FAIL'}{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    for name, r in rules.items():
        print(f"RULE {name}: " + ("not read: gates failed " + ", ".join(r["gates_failed"]) if r["verdict"] == "not read" else f"{iv(r)} -> {r['verdict']}"))
    for p in preds:
        print(f"PREDICTION {p['row']} observed {p['observed']} -> {p['outcome']}")
    if mode:
        hit = {n: not gates[n]["ok"] for n in TARGETS[mode]}
        if all(hit.values()) and all(r["verdict"] == "not read" for r in rules.values()):
            print(f"FAILING_INPUT {mode}: {len(hit)} target(s) failed, as each must ({', '.join(hit)}); gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, h in hit.items() if not h)} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_SAMEWEIGHTS_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_SAMEWEIGHTS_OK", rel(out / "verdict_sameweights.json"))


def count_line(c: dict) -> str:
    return (f"Cases {c['primary']} primary ({c['primary_live']} live on {c['neurons']['primary']} neurons) and {c['fresh']} fresh ({c['fresh_live']} live on "
            f"{c['neurons']['fresh']} neurons); ceiling splits {c['splits']}; sets scanned {c['sets_scanned']}; captures {c['captures']}, tokens {c['tokens_forwarded']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep = r["gates"], r["rules"], r["reported"]
    mode = r["inputs"]["failing_input_mode"]
    nr = lambda n: R[n]["verdict"] == "not read"
    rv = lambda n: "not read (gates failed: " + ", ".join(R[n]["gates_failed"]) + ")" if nr(n) else R[n]["verdict"]
    rd = lambda n, s: "not read" if nr(n) else (f"median d {iv(R[n])} over {R[n]['n_cases']} live cases on {R[n]['n_neurons']} neurons; s_O {iv(rep[s]['s_O_T15'])}, "
                                                 f"s_swap {iv(rep[s]['s_swap'])}")
    gh = rep["gpu_hours"]["job_wall_hours"]
    obs = {"W2": (rd("W2", "primary"), rv("W2")), "W2f": (rd("W2f", "fresh"), rv("W2f")),
           "gates": (f"{sum(x['ok'] for x in g.values())} of {len(g)} pass", "all pass" if all(x["ok"] for x in g.values()) else "FAIL: " + ", ".join(k for k, x in g.items() if not x["ok"])),
           "GPU hours": (f3(gh) + " h job wall time" if gh is not None else "not in the bank", r["predictions"][-1]["outcome"])}
    L = [count_line(r["count"]), "", f"# SPEC9 SAMEWEIGHTS verdict: §10 grid and §7 predictions{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons (the pole without its sign), "
         "2,000 draws, seed 0. s_O = |D'(J) ∩ D'(O*)| / 50; s_swap = the mean over three swapped sets of |D'(J) ∩ D'(swap)| / 50; d = s_O - s_swap; live = "
         "SPEC4's live flags at birth.", "", "| rule | reading | outcome |", "|---|---|---|"]
    for row in GRID_ROWS:
        name = row.strip("|").split("|")[0].strip()
        o, v = obs[name]
        L.append(f"| {name} | {o} | {v} |")
    L += ["", "| quantity | predicted | refuted if | observed | outcome |", "|---|---|---|---|---|"]
    for p in r["predictions"]:
        cells = [x.strip() for x in p["row"].strip("|").split("|")]
        L.append(f"| {cells[0]} | {cells[1]} | {cells[2]} | {p['observed']} | {p['outcome']} |")
    L += ["", "Reported, no rule (live cases):", "", "| quantity | primary | fresh |", "|---|---|---|"]
    q = lambda f: f"| {f[0]} | {f[1](rep['primary'])} | {f[1](rep['fresh'])} |"
    for f in (("s_O at T_15 (SPEC4's s' at birth)", lambda x: f"{iv(x['s_O_T15'])} ({f3(x['s_O_T15']['spec4_s_prime_at_birth'])})"),
              ("s_swap against 0.060", lambda x: f"{iv(x['s_swap'])}: {'above' if x['s_swap']['above_null_p95'] else 'not above'}"),
              ("share with s_O > s_swap", lambda x: iv(x["share_s_O_gt_s_swap"])),
              ("per-swap medians swap_1, swap_2, swap_3", lambda x: ", ".join(f3(v) for v in x["per_swap_median"])),
              ("per-case spread of the three (median; max)", lambda x: f"{f3(x['per_case_spread_median'])}; {f3(x['per_case_spread_max'])}"),
              ("D'(O*) against the swaps", lambda x: iv(x["s_O_swap"])),
              ("d on swaps with P's mean a_P >= 0.1 of J's (§8)", lambda x: f"{iv(x['restricted'])} ({x['restricted']['n_cases']} cases, {x['restricted']['n_dropped']} dropped; "
                                                                       f"{x['restricted']['n_swaps_kept']} of {x['restricted']['n_swaps']} swaps): {x['restricted']['reading']}"),
              ("J and O* share a document; d without", lambda x: f"{x['shared_document']['n_sharing']} of {x['n_live']}; {iv(x['shared_document']['d_without'])} "
                                                                 f"({x['shared_document']['n_without']} cases): {x['shared_document']['reading']}")):
        L.append(q(f))
    L += ["", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    js = lambda x: json.dumps(x) if isinstance(x, dict) else x
    for name, x in g.items():
        L.append(f"| {name} | {js(x['value'])} | {x['failing_input']['input']}: {js(x['failing_input']['value'])} | {js(x['identity']['value'])} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
