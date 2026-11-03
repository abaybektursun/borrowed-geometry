"""SPEC10 SHAREDINPUTS verdict (studies/reuse/SPEC10_sharedinputs.md §2-§7, §10). Offline, NumPy only, on the sharedinputs bank.

    python3 studies/reuse/scripts/verdict_sharedinputs.py --run studies/reuse/results/sharedinputs/<n>       (the directory holding t15/)
    failing inputs, each must make its target fail: --failing-input known_next_case | capture_wrong_layer | positive_random | cancel_swapped | k_is_j

NEW/REUSED register (every name below was checked against the tree on branch research/sharedinputs; the dry run exercises each):
  REUSED studies/reuse/scripts/verdict.py: REPO, rel, sha256, boot(rows, stat, art) (bootstrap over neurons through unite_stats.boot_neurons, rows
      keyed by "neuron", 2,000 draws, seed 0, 95% percentile), med_of(key), readable(b), fall_stats(before, after) (the job fall: mean over contexts
      with a_P > 0, as infra/pg/reuse_ablate.job_fall), cancel(own, rand, n_pos) (SPEC §2: own' < 2 |random'| or fewer than 3 contexts with a_P > 0),
      close(x, y) (1e-6), FALL_FIELDS, FLOOR 0.25, N_BOOT 2000, SEED 0.
  REUSED studies/reuse/scripts/verdict2.py: gate(value, passes, fi_value, fi_failed, fi_input, identity, reason, art, **kw) -> {.., ok = pass and
      failing_input_failed}.
  REUSED studies/reuse/scripts/verdict_birth.py: key_of(j) "<pole>__c<c>", mask_from(members, n_up, W).
  REUSED studies/reuse/scripts/verdict_dating.py: load_gates(gates, run, M, steps, mode) (the known_number, completeness and capture_identity records
      of a load's metrics.json with their failing inputs, the capture identity at ID_TOL 1e-5; mode capture_wrong_layer reads layer L-1), share(key).
  REUSED infra/pg/unite_stats.py: CANCEL_MAX 0.40 (SPEC4's cancel share line).
  REUSED files: --items studies/reuse/inputs/birth_items.json (primary[*] and fresh[*]: job, pole, c, o_star, layer, J_tok, O_tok); --birth-verdict
      studies/reuse/results/birth/verdict_birth.json (cases.primary_birth[*] and cases.fresh_birth[*]: job, cancelled; its sha256 must equal the
      job's birth_verdict_sha256); --spec6-falls studies/reuse/results/generic/1/generic/t15/falls (<case>__own__g1__free.npz and
      <case>__cross__g1__free.npz: unit, pole, arm, exclusion, scale, tok, a_before [n], a_after [n]; SPEC6's T_15 bank, tracked in git); --spec
      studies/reuse/SPEC10_sharedinputs.md (§7 rows and §10 rows asserted verbatim).
  NEW bank (infra/aws_pg/jobs/reuse_sharedinputs.py), <run>/t15/: metrics.json (stage "sharedinputs", t "T_15", status "done", items_sha256,
      birth_verdict_sha256, width, known_number, completeness, capture_identity, k_validity, known_spec6, exclusion, identity_arm, high_background,
      n_to_read, n_done, timing_s, download_and_corpus_s, load_s, cases {job: falls {arm: mean, median, n_pos, n, a_before_mean, a_after_mean, read_c,
      set_c, path}, I_O, d, known (primary)}); cases.json (cases [{job, set, pole, c, o_star, K [{c, pole, tok, sibling, carriers}]}]);
      high_background.json (n_up, n_entries, count, members [layer, neuron, ā]); samples/cases.json; samples/arms.jsonl; falls/<case>__<arm>.npz for
      arm in identity, own, crossO, crossK_c<k>, random (read on J) and Kown_c<k>, reverse_c<k> (read on K): tok, arm [1], a_before [n], a_after [1, n],
      set_layer [1, 100], set_neuron [1, 100] (-1 padding), set_in_B [1, 100], job, pole, read_c, set_c, and for a ranked set top_idx [200].
  NEW here: check_complete; contexts_of and expected_cases, the case list re-implemented from §3's and §5's words and compared with the banked
      cases.json (and, in the dry run, with jobs.reuse_sharedinputs.case_list on the real items); names_of (the npz of a case); k_checks (§5's K
      checks, run on the banked K and on the failing input alike); set_list; first_outside (D' rebuilt from the top-200 bank and B_t); x_rule (X1 and
      X1f); the reported items; grid.

Bank. Before any number: metrics.json says stage sharedinputs, t T_15, status done, the items' sha256 and the birth verdict's sha256 and holds every
gate record; cases.json, high_background.json, samples/cases.json and samples/arms.jsonl exist; every case of this verdict's list has every falls npz
its K imply; every primary case of the list has its two SPEC6 falls. Otherwise exit 4 and nothing is written. Every fall is recomputed from its npz
(verdict.fall_stats) and must equal metrics.json within 1e-6; every npz's arm, job, pole, read_c and set_c are asserted; the set ablated by own equals
the set of every reverse arm, and each crossK set equals its Kown set.
Quantities (§2). Per case: own' = Δ(D'(J); J), cross_O = Δ(D'(O*); J), cross_K = Δ(D'(K); J) per K, random' = Δ(random'; J); I_O = cross_O/own',
I_K = the mean over the case's K of cross_K/own', d = I_O - I_K. K's own fall = Δ(D'(K); K); the reverse arm = Δ(D'(J); K) and its ratio Δ(D'(J); K)
/ Δ(D'(K); K), each averaged over the case's K. Listed: the cases of §3 (SPEC4's live flags at birth). Live: listed and not cancelled at this load by
SPEC4's cancel rule on own' and random' (SPEC4: live = read at that load and not cancelled). Neuron = the pole without its sign.
Gates (§5), each with its value, its failing input and an identity value; under a failing-input flag the input is put in place of the value:
    known_number, completeness, capture_identity (capture_wrong_layer): the job's records (verdict_dating.load_gates).
    known_spec6 (known_next_case): median over the primary cases of |fall here - SPEC6's fall| over own' and cross_O, at most 0.01; failing input the
        next case's SPEC6 falls (case-list order, cyclic); identity SPEC6's falls against themselves. Equal to the job's record.
    exclusion: no member of any banked set in B_t (recomputed member by member from high_background.json, and every set_in_B flag False); B_t holds
        round(0.01 n_entries) members; every ranked D' equals the first 50 entries outside B_t of its own top-200 bank. Failing input (computed every
        time): the unexcluded rankings (the first 50 of every top-200 bank) against B_t: members found. Identity: B_t's members.
    positive_control primary, fresh (positive_random): own' median over the set's listed cases at least 0.25; failing input random'; identity the
        median identity-arm fall.
    cancel_share primary, fresh (cancel_swapped): the share of the set's listed cases cancelled by SPEC4's rule under 0.40; failing input own' and
        random' swapped.
    k_validity (k_is_j): the banked case list equals this verdict's; every K is a cluster (c or o_star) of a live case on the case's pole, not J and not
        O* by index, no index twice, and its Kown and reverse reads are on its own cluster's capped contexts; every J read is on the case's capped J
        contexts. Value: the number of cases with a problem. Failing input: every K replaced by J (J's index, J's contexts). Identity: each case's J
        reads checked against its items' J_tok (mismatches).
    A failed gate stamps every rule "not read" (§5).
Rules (§6). X1 on the live primary cases, X1f on the live fresh cases (X1f decides): the median over live cases of d, bootstrap over neurons (2,000
draws, seed 0, 95% percentile); interval above 0.05 (lo > 0.05) -> H_shared refuted (the dependence names the older task); below 0.05 (hi < 0.05) ->
H_old refuted (the dependence is shared); containing 0.05 -> not separated.
Reported, no rule, per set: I_O and I_K with intervals (I_O beside SPEC6's re-read 0.302); the share of live cases with I_O > I_K; K's own fall; the
reverse arm and its ratio; the sibling split (d with I_K over the sibling K only, and over the non-sibling K only; a sibling K is the J of a live case
whose o_star is the case's); cross_K per K (median over every K read); d over every listed case (the cancel rule not applied); the absolute falls;
the largest |a_before| difference between two arms read on the same contexts; GPU hours from metrics.json.
Samples: the job's three sample cases with I_O, I_K and d recomputed here; per set the live case with the largest d and the one with the smallest,
with every arm's fall, its sets and the own' and cross_O contexts (prompts, marked tokens, a_P before and after) from samples/arms.jsonl
(samples/sharedinputs_samples.json).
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
import verdict as V  # noqa: E402  (boot, med_of, readable, fall_stats, cancel, close, FALL_FIELDS, FLOOR, N_BOOT, SEED)
import verdict2 as V2  # noqa: E402  (gate)
import verdict_birth as VB  # noqa: E402  (key_of, mask_from)
import verdict_dating as VD  # noqa: E402  (load_gates, share)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402  (CANCEL_MAX)

M = 50
CAP = 12
KNOWN_LINE = 0.01                # §4
FLOOR = V.FLOOR                  # §5 positive control, 0.25
CANCEL_MAX = US.CANCEL_MAX       # §5 cancel share, 0.40
X_LINE = 0.05                    # §6
SPEC6_I = 0.302                  # §6 reported: SPEC6's re-read of I' at T_15 (free scale, finite cases)
GPU_CAP = 1.2                    # §7
FRAC = 0.01
STEP = "t15"
MODES = ("known_next_case", "capture_wrong_layer", "positive_random", "cancel_swapped", "k_is_j")
TARGETS = {"known_next_case": ["known_spec6"], "capture_wrong_layer": [f"capture_identity {STEP}"],
           "positive_random": ["positive_control primary", "positive_control fresh"], "cancel_swapped": ["cancel_share primary", "cancel_share fresh"],
           "k_is_j": ["k_validity"]}
PRED = [  # SPEC10 §7, verbatim; each row is asserted to be in the spec
    ("I_O", "| I_O primary; fresh | 0.29 [0.23, 0.35]; 0.26 [0.18, 0.34] | outside [0.10, 0.50] |"),
    ("I_K", "| I_K primary; fresh | 0.26 [0.18, 0.33]; 0.24 [0.15, 0.33] | outside [0.05, 0.50] |"),
    ("d", "| d primary (X1); fresh (X1f) | 0.03 [−0.03, 0.09]; 0.02 [−0.05, 0.09] | outside [−0.15, 0.25] |"),
    ("share", "| share with I_O > I_K, fresh | 0.55 [0.42, 0.68] | outside [0.3, 0.9] |"),
    ("Kown", "| K's own fall (positive control for K) | 0.50 [0.42, 0.58] | under 0.25 |"),
    ("gpu", "| GPU hours (one load) | 0.4 [0.25, 0.7] | over 1.2 |")]
GRID_ROWS = ["| X1 | | |", "| X1f | | |", "| gates | | |", "| GPU hours | | |"]   # §10, verbatim


def stop(missing: list):
    print("SHAREDINPUTS_BANK_INCOMPLETE: the bank lacks what SPEC10 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def capped(toks) -> list:
    return [int(t) for t in list(toks)[:CAP]]


def neuron_of(pole: str) -> str:
    return pole[:-1]


def ratio(x: float, y: float) -> float:
    return x / y if y != 0 else float("nan")


def arm_key(name: str) -> str:
    return "identity" if name == "identity" else f"{name}_direct_m{M}"


def names_of(Ks: list) -> list:
    """The falls npz names of a case with cluster indices Ks: read on J, then on each K."""
    return ["identity", "own", "crossO"] + [f"crossK_c{k}" for k in Ks] + ["random"] + [n for k in Ks for n in (f"Kown_c{k}", f"reverse_c{k}")]


def contexts_of(items: dict) -> dict:
    """{(pole, cluster index): capped contexts}: J_tok belong to cluster c, O_tok to cluster o_star; the items must give one list per cluster."""
    out = {}
    for x in items["primary"] + items["fresh"]:
        for cl, t in ((x["c"], x["J_tok"]), (x["o_star"], x["O_tok"])):
            assert out.setdefault((x["pole"], cl), capped(t)) == capped(t), (x["job"], cl, "two context lists for one cluster")
    return out


def expected_cases(items: dict, live: dict) -> list:
    """§3 and §5 in this verdict's words: a live case A keeps every cluster index that is the J (c) or the O* (o_star) of another live case on A's
    pole and is neither A's c nor A's o_star, once per index; cases with none are dropped. [(job, sorted K)], items' order, primary then fresh."""
    allc = items["primary"] + items["fresh"]
    out = []
    for a in allc:
        if not live[a["job"]]:
            continue
        Ks = sorted({cl for b in allc if b["pole"] == a["pole"] and b["job"] != a["job"] and live[b["job"]] for cl in (b["c"], b["o_star"])} - {a["c"], a["o_star"]})
        if Ks:
            out.append((a["job"], Ks))
    return out


def k_checks(c: dict, k: int, pole: str, reads: list, live_clusters: set, ctx: dict) -> list:
    """§5's K validity for one K of case c: k its cluster index, pole the pole it was read on, reads the context lists it was read on."""
    out = [] if pole == c["pole"] else [f"is on pole {pole}, not {c['pole']}"]
    out += ["is J by index"] if k == c["c"] else []
    out += ["is O* by index"] if k == c["o_star"] else []
    out += [] if (c["pole"], k) in live_clusters else ["is not a cluster of a live case on the pole"]
    out += [] if all(t == ctx.get((c["pole"], k)) for t in reads) else ["is not read on its own cluster's contexts"]
    return [f"K c{k} {p}" for p in out]


def set_list(z) -> list:
    return [(int(l), int(k)) for l, k in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0]


def first_outside(z, mask: np.ndarray, W: int):
    """The first 50 entries of the npz's top-200 bank outside B_t (None when fewer than 50 lie outside), and the first 50 entries."""
    lk = [(int(i // W), int(i % W)) for i in z["top_idx"]]
    out = [p for p in lk if not mask[p]][:M]
    return (out if len(out) == M else None), lk[:M]


def check_complete(d: pathlib.Path, items: dict, isha: str, bvp: pathlib.Path, spec6: pathlib.Path) -> list:
    miss = []
    if not bvp.exists():
        return [f"{rel(bvp)} (SPEC4's birth verdict)"]
    b = json.loads(bvp.read_text())["cases"]
    for s, k in (("primary", "primary_birth"), ("fresh", "fresh_birth")):
        have = {r["job"] for r in b.get(k, [])}
        miss += [f"{rel(bvp)}: {k} lacks {c['job']}" for c in items[s] if c["job"] not in have]
    if miss:
        return miss
    p = d / "metrics.json"
    if not p.exists():
        return [f"{rel(p)}: no metrics.json"]
    mt = json.loads(p.read_text())
    for k, want in (("stage", "sharedinputs"), ("t", "T_15"), ("status", "done"), ("items_sha256", isha), ("birth_verdict_sha256", sha256(bvp))):
        if mt.get(k) != want:
            miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
    for k in ("known_number", "completeness", "capture_identity", "k_validity", "known_spec6", "exclusion", "identity_arm", "high_background", "width"):
        if k not in mt:
            miss.append(f"{rel(p)}: no {k} record")
    for f in ("cases.json", "high_background.json", "samples/cases.json", "samples/arms.jsonl"):
        if not (d / f).exists():
            miss.append(f"{rel(d)}/{f}")
    live = {r["job"]: not r["cancelled"] for k in ("primary_birth", "fresh_birth") for r in b[k]}
    by = {c["job"]: c for c in items["primary"] + items["fresh"]}
    pset = {c["job"] for c in items["primary"]}
    for job, Ks in expected_cases(items, live):
        if job not in mt.get("cases", {}):
            miss.append(f"{rel(p)}: case {job}")
        key = VB.key_of(by[job])
        miss += [f"{rel(d)}/falls/{key}__{n}.npz" for n in names_of(Ks) if not (d / "falls" / f"{key}__{n}.npz").exists()]
        if job in pset:
            miss += [f"{rel(spec6)}/{key}__{x}__g1__free.npz (SPEC6's T_15 falls)" for x in ("own", "cross") if not (spec6 / f"{key}__{x}__g1__free.npz").exists()]
    return miss


def x_rule(rows: list, art) -> dict:
    b = V.boot(rows, V.med_of("d"), art)
    if not V.readable(b):
        v = "cannot be read"
    elif b["lo"] > X_LINE:
        v = "H_shared refuted: the interval is above 0.05 (the dependence names the older task)"
    elif b["hi"] < X_LINE:
        v = "H_old refuted: the interval is below 0.05 (the dependence is shared)"
    else:
        v = "not separated: the interval contains 0.05"
    return {**b, "line": X_LINE, "statistic": "median over live cases of d = I_O - I_K", "n_cases": len(rows), "verdict": v}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the directory holding t15/")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/birth_items.json"))
    ap.add_argument("--birth-verdict", default=str(REPO / "studies/reuse/results/birth/verdict_birth.json"), help="SPEC4's verdict: the live flags at birth")
    ap.add_argument("--spec6-falls", default=str(REPO / "studies/reuse/results/generic/1/generic/t15/falls"), help="SPEC6's T_15 falls directory")
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC10_sharedinputs.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/sharedinputs"))
    ap.add_argument("--failing-input", choices=MODES, default=None)
    return ap


def main():
    a = parser().parse_args()
    mode = a.failing_input
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    spec = pathlib.Path(a.spec).read_text()
    for _, row in PRED:
        assert row in spec, ("SPEC10 §7 row not found verbatim", row)
    for row in GRID_ROWS:
        assert row in spec, ("SPEC10 §10 row not found verbatim", row)
    items = json.loads(pathlib.Path(a.items).read_text())
    isha = sha256(a.items)
    P, F = items["primary"], items["fresh"]
    by = {c["job"]: c for c in P + F}
    pset = {j["job"] for j in P}
    assert len(by) == len(P) + len(F), "a job id repeats across the sets"
    run, spec6, bvp = pathlib.Path(a.run), pathlib.Path(a.spec6_falls), pathlib.Path(a.birth_verdict)
    d = run / STEP
    miss = check_complete(d, items, isha, bvp, spec6)
    if miss:
        stop(miss)
    mt = json.loads((d / "metrics.json").read_text())
    cj = json.loads((d / "cases.json").read_text())
    W = int(mt["width"])
    hb = json.loads((d / "high_background.json").read_text())
    mask = VB.mask_from(hb["members"], hb["n_up"], W)
    bv = json.loads(bvp.read_text())
    live_b = {r["job"]: not r["cancelled"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
    ctx = contexts_of(items)
    exp = expected_cases(items, live_b)
    live_clusters = {(x["pole"], cl) for x in P + F if live_b[x["job"]] for cl in (x["c"], x["o_star"])}
    art_cases = [rel(d / "metrics.json"), rel(d / "falls") + "/*.npz", rel(bvp)]

    # ------------------------------------------------------------------------ every case: falls recomputed, sets scanned, K checked
    rows, sets_of, Kprob, Jmis = [], {}, {}, {}
    ex = {"n_sets": 0, "n_members": 0, "n_in_B": 0, "n_flagged": 0, "n_not_first_outside": 0, "n_bank_short": 0, "fi_found": 0, "fi_sets_with_B": 0}
    ab_diff = 0.0
    for job, Ks in exp:
        c = by[job]
        key = VB.key_of(c)
        r = mt["cases"][job]
        Z = {n: np.load(d / "falls" / f"{key}__{n}.npz") for n in names_of(Ks)}
        Fs, S = {}, {}
        for n, z in Z.items():
            rc = int(n.split("_c")[1]) if n.startswith(("Kown_c", "reverse_c")) else c["c"]
            fixed = {"identity": -1, "random": -1, "own": c["c"], "crossO": c["o_star"]}
            sc = fixed[n] if n in fixed else c["c"] if n.startswith("reverse_c") else int(n.split("_c")[1])
            assert [str(x) for x in z["arm"]] == [arm_key(n)] and str(z["job"]) == job and str(z["pole"]) == c["pole"], (key, n, "the npz is of another arm or case")
            assert (int(z["read_c"]), int(z["set_c"])) == (rc, sc), (key, n, int(z["read_c"]), int(z["set_c"]), "read_c or set_c is not the arm's")
            st = V.fall_stats(z["a_before"], z["a_after"][0])
            for f in V.FALL_FIELDS:
                assert V.close(st[f], r["falls"][n][f]), (job, n, f, st[f], r["falls"][n][f], "npz and metrics.json disagree")
            Fs[n] = st
            S[n] = set_list(z)
            flags = int(z["set_in_B"].sum())
            ex["n_flagged"] += flags
            if n == "identity":
                continue
            ex["n_sets"] += 1
            ex["n_members"] += len(S[n])
            ex["n_in_B"] += int(sum(mask[p] for p in S[n]))
            if n != "random":
                fo, top50 = first_outside(z, mask, W)
                ex["n_bank_short"] += int(fo is None)
                ex["n_not_first_outside"] += int(fo is not None and fo != S[n])
                n0 = int(sum(mask[p] for p in top50))
                ex["fi_found"] += n0
                ex["fi_sets_with_B"] += int(n0 > 0)
        for k in Ks:
            assert S[f"reverse_c{k}"] == S["own"] and np.array_equal(Z[f"reverse_c{k}"]["top_idx"], Z["own"]["top_idx"]), (job, k, "reverse does not ablate D'(J)")
            assert S[f"Kown_c{k}"] == S[f"crossK_c{k}"] and np.array_equal(Z[f"Kown_c{k}"]["top_idx"], Z[f"crossK_c{k}"]["top_idx"]), (job, k, "Kown and crossK differ")
        jn = [n for n in names_of(Ks) if not n.startswith(("Kown_c", "reverse_c"))]
        Jmis[job] = sum(Z[n]["tok"].tolist() != capped(c["J_tok"]) for n in jn)
        for grp in [jn] + [[f"Kown_c{k}", f"reverse_c{k}"] for k in Ks]:
            ab_diff = max(ab_diff, max(float(np.abs(Z[n]["a_before"].astype(np.float64) - Z[grp[0]]["a_before"]).max()) for n in grp))
        Kprob[job] = [p for k in Ks for p in k_checks(c, k, str(Z[f"Kown_c{k}"]["pole"]), [Z[n]["tok"].tolist() for n in (f"Kown_c{k}", f"reverse_c{k}")],
                                                   live_clusters, ctx)]
        Kprob[job] += [f"{Jmis[job]} J reads not on the case's J contexts"] if Jmis[job] else []
        own, rnd = Fs["own"]["mean"], Fs["random"]["mean"]
        IK = {k: ratio(Fs[f"crossK_c{k}"]["mean"], own) for k in Ks}
        I_O, I_K = ratio(Fs["crossO"]["mean"], own), float(np.mean(list(IK.values())))
        sib = {k: any(x["pole"] == c["pole"] and x["c"] == k and live_b[x["job"]] and x["o_star"] == c["o_star"] for x in P + F) for k in Ks}
        Kown = {k: Fs[f"Kown_c{k}"]["mean"] for k in Ks}
        rev = {k: Fs[f"reverse_c{k}"]["mean"] for k in Ks}
        cn = V.cancel(own, rnd, Fs["own"]["n_pos"])
        sw = V.cancel(rnd, own, Fs["own"]["n_pos"])
        ks, kn = [IK[k] for k in Ks if sib[k]], [IK[k] for k in Ks if not sib[k]]
        row = {"job": job, "pole": c["pole"], "neuron": neuron_of(c["pole"]), "set": "primary" if job in pset else "fresh", "layer": c["layer"], "c": c["c"],
               "o_star": c["o_star"], "K": Ks, "n_K": len(Ks), "falls": {n: v["mean"] for n, v in Fs.items()}, "own": own, "crossO": Fs["crossO"]["mean"], "random": rnd,
               "identity": Fs["identity"]["mean"], "crossK": {k: Fs[f"crossK_c{k}"]["mean"] for k in Ks}, "I_K_each": IK, "I_O": I_O, "I_K": I_K, "d": I_O - I_K,
               "o_gt_k": I_O > I_K, "Kown": Kown, "Kown_mean": float(np.mean(list(Kown.values()))), "reverse": rev, "reverse_mean": float(np.mean(list(rev.values()))),
               "rev_ratio": float(np.mean([ratio(rev[k], Kown[k]) for k in Ks])), "sibling": sib, "d_sib": I_O - float(np.mean(ks)) if ks else None,
               "d_non": I_O - float(np.mean(kn)) if kn else None, "cancelled": cn["cancelled"], "cancelled_swapped": sw["cancelled"], "n_pos": Fs["own"]["n_pos"],
               "key": key}
        row["live"] = not row["cancelled"]
        assert V.close(I_O, r["I_O"]) and V.close(row["d"], r["d"]), (job, "I_O or d differs from metrics.json")
        rows.append(row)
        sets_of[job] = {n: [list(p) for p in s] for n, s in S.items() if n != "identity"}
    R = {x["job"]: x for x in rows}

    # ------------------------------------------------------------------------ gates
    gates = {}
    VD.load_gates(gates, run, {STEP: mt}, [(STEP, 15)], mode)
    # known number against SPEC6's T_15 free-scale falls
    pr = [x for x in rows if x["set"] == "primary"]
    s6 = {}
    for x in pr:
        j = by[x["job"]]
        s6[x["job"]] = {}
        for arm in ("own", "cross"):
            z6 = np.load(spec6 / f"{x['key']}__{arm}__g1__free.npz")
            assert (str(z6["pole"]), str(z6["arm"]), str(z6["exclusion"]), str(z6["scale"])) == (j["pole"], arm, "g1", "free"), (x["job"], arm, "SPEC6's npz is not this arm")
            assert z6["tok"].tolist() == capped(j["J_tok"]), (x["job"], arm, "SPEC6's contexts are not the case's")
            s6[x["job"]][arm] = V.fall_stats(z6["a_before"], z6["a_after"])["mean"]
    n6 = len(pr)
    ours = [x[f] for x in pr for f in ("own", "crossO")]
    theirs = [s6[x["job"]][f] for x in pr for f in ("own", "cross")]
    nxt = [s6[pr[(i + 1) % n6]["job"]][f] for i in range(n6) for f in ("own", "cross")]
    kv, kf = float(np.median(np.abs(np.subtract(ours, theirs)))), float(np.median(np.abs(np.subtract(ours, nxt))))
    kid = float(np.median(np.abs(np.subtract(theirs, theirs))))
    assert abs(kv - mt["known_spec6"]["value"]) <= 1e-9, (kv, mt["known_spec6"]["value"], "the job's known-number record differs from SPEC6's local falls")
    v = kf if mode == "known_next_case" else kv
    gates["known_spec6"] = V2.gate(v, v <= KNOWN_LINE, kf, kf > KNOWN_LINE, "the next case's SPEC6 falls (case-list order, cyclic)", kid, "SPEC6's falls against themselves",
                                   art_cases + [rel(spec6) + "/*__g1__free.npz"], line=KNOWN_LINE, n_cases=n6,
                                   max_abs_diff=float(np.max(np.abs(np.subtract(ours, theirs)))), job_record={k: mt["known_spec6"][k] for k in ("value", "pass")},
                                   statistic="median over primary cases of |fall here - SPEC6's T_15 free-scale fall| over own' and cross_O, at most 0.01",
                                   reading="the next case's SPEC6 falls" if mode == "known_next_case" else "the case's own SPEC6 falls")
    # exclusion
    n_ent = int(hb["n_up"]) * W
    count_ok = hb["count"] == round(FRAC * n_ent) == len(hb["members"]) and hb["n_entries"] == n_ent
    ex_val = {"n_in_B": ex["n_in_B"], "n_flagged": ex["n_flagged"], "n_not_first_outside": ex["n_not_first_outside"], "n_bank_short": ex["n_bank_short"], "B_count": hb["count"]}
    gates["exclusion"] = V2.gate(ex_val, ex["n_in_B"] == 0 and ex["n_flagged"] == 0 and ex["n_not_first_outside"] == 0 and ex["n_bank_short"] == 0 and count_ok,
                                 ex["fi_found"], ex["fi_found"] > 0, "the unexcluded rankings (the first 50 of every top-200 bank) against B_t: members found",
                                 int(mask.sum()), "B_t's members against B_t: every member found", art_cases + [rel(d / "high_background.json")],
                                 n_sets=ex["n_sets"], n_members=ex["n_members"], fi_sets_with_B=ex["fi_sets_with_B"],
                                 count_rule=f"round({FRAC} x {n_ent}) = {round(FRAC * n_ent)}", count_ok=bool(count_ok), job_record=mt["exclusion"])
    # positive control and cancel share, per set, over the listed cases
    for s in ("primary", "fresh"):
        rs = [x for x in rows if x["set"] == s]
        own_m, rnd_m, id_m = (float(np.median([x[f] for x in rs])) for f in ("own", "random", "identity"))
        v = rnd_m if mode == "positive_random" else own_m
        gates[f"positive_control {s}"] = V2.gate(v, v >= FLOOR, rnd_m, rnd_m < FLOOR, "random' in place of own': median fall under 0.25", id_m,
                                                 "the median identity-arm fall", art_cases, floor=FLOOR, n_cases=len(rs), own_median=own_m,
                                                 reading="random'" if mode == "positive_random" else "own'")
        sh, shf = float(np.mean([x["cancelled"] for x in rs])), float(np.mean([x["cancelled_swapped"] for x in rs]))
        v = shf if mode == "cancel_swapped" else sh
        gates[f"cancel_share {s}"] = V2.gate(v, v < CANCEL_MAX, shf, shf >= CANCEL_MAX, "own' and random' swapped", None,
                                             "the cancel rule compares own' and random'; the identity arm is neither", art_cases, line=CANCEL_MAX,
                                             n_cancelled=sum(x["cancelled"] for x in rs), n_cases=len(rs), share_unswapped=sh,
                                             reading="own' and random' swapped" if mode == "cancel_swapped" else "the bank")
    # K validity
    banked = {x["job"]: x for x in cj["cases"]}
    want = dict(exp)
    prob = {}
    for job, Ks in exp:
        b = banked.get(job)
        p = list(Kprob[job])
        if b is None:
            p.append("the bank's case list lacks it")
        else:
            bk = [k["c"] for k in b["K"]]
            p += [] if bk == Ks else [f"the bank's K are {bk}, the rule gives {Ks}"]
            p += [f"the bank's K c{k['c']} is on pole {k['pole']}" for k in b["K"] if k["pole"] != by[job]["pole"]]
            p += [f"the bank's K c{k['c']} carries other contexts" for k in b["K"] if k["c"] in Ks and list(k["tok"]) != ctx[(by[job]["pole"], k["c"])]]
            p += [] if len(set(bk)) == len(bk) else ["two K name one cluster"]
        prob[job] = p
    for job in banked:
        if job not in want:
            prob[job] = ["the bank lists a case the rule does not"]
    fi = {job: k_checks(by[job], by[job]["c"], by[job]["pole"], [capped(by[job]["J_tok"])], live_clusters, ctx) for job, _ in exp}
    n_bad, n_fi = sum(bool(x) for x in prob.values()), sum(bool(x) for x in fi.values())
    n_id = sum(Jmis.values())
    v = n_fi if mode == "k_is_j" else n_bad
    gates["k_validity"] = V2.gate(v, v == 0, n_fi, n_fi == len(exp) > 0, "every K replaced by J (J's cluster index, J's contexts)", n_id,
                                  "each case's J reads checked against its items' J_tok: mismatches", art_cases + [rel(d / "cases.json"), rel(a.items)],
                                  n_cases=len(exp), n_K=sum(len(k) for _, k in exp), problems=[f"{q}: {x}" for q, ps in prob.items() for x in ps][:20],
                                  job_record={k: mt["k_validity"][k] for k in ("value", "pass")},
                                  reading="J in place of every K" if mode == "k_is_j" else "the banked K")
    failed = [k for k, g in gates.items() if not g["ok"]]

    # ------------------------------------------------------------------------ rules (§6)
    live = {s: [x for x in rows if x["set"] == s and x["live"]] for s in ("primary", "fresh")}
    rules = {}
    for name, s in (("X1", "primary"), ("X1f", "fresh")):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else {**x_rule(live[s], art_cases), "set": s, "decides": name == "X1f"}

    # ------------------------------------------------------------------------ reported, no rule
    rep = {"gates_failed": failed, "a_before_max_abs_diff_same_contexts": ab_diff}
    for s, rs in live.items():
        ls = [x for x in rows if x["set"] == s]
        rsib, rnon = [x for x in rs if x["d_sib"] is not None], [x for x in rs if x["d_non"] is not None]
        io = V.boot(rs, V.med_of("I_O"), art_cases)
        rep[s] = {"n_listed": len(ls), "n_live": len(rs), "n_cancelled": len(ls) - len(rs), "n_neurons": len({x["neuron"] for x in rs}),
                  "I_O": {**io, "spec6_reread": SPEC6_I, "spec6_inside": V.readable(io) and io["lo"] <= SPEC6_I <= io["hi"]},
                  "I_K": V.boot(rs, V.med_of("I_K"), art_cases), "share_I_O_gt_I_K": V.boot(rs, VD.share("o_gt_k"), art_cases),
                  "K_own_fall": V.boot(rs, V.med_of("Kown_mean"), art_cases), "reverse_fall": V.boot(rs, V.med_of("reverse_mean"), art_cases),
                  "reverse_ratio": V.boot(rs, V.med_of("rev_ratio"), art_cases),
                  "sibling": {**V.boot(rsib, V.med_of("d_sib"), art_cases), "n_cases": len(rsib), "n_K": sum(sum(x["sibling"].values()) for x in rs)},
                  "non_sibling": {**V.boot(rnon, V.med_of("d_non"), art_cases), "n_cases": len(rnon), "n_K": sum(len(x["K"]) - sum(x["sibling"].values()) for x in rs)},
                  "cross_K_per_K_median": float(np.median([v_ for x in rs for v_ in x["crossK"].values()])) if rs else None,
                  "n_K_reads": sum(len(x["K"]) for x in rs), "d_all_listed": V.boot(ls, V.med_of("d"), art_cases),
                  "falls_median": {f: float(np.median([x[f] for x in rs])) if rs else None for f in ("own", "crossO", "random", "identity")}}
    wall = mt.get("download_and_corpus_s", 0) + mt.get("load_s", 0) + mt["timing_s"].get("wall_after_load", float("nan"))
    rep["gpu_hours"] = {"job_wall_hours": float(wall) / 3600 if np.isfinite(wall) else None, "forwards": mt.get("forwards"), "captures": mt.get("captures"),
                        "tokens_forwarded": mt.get("tokens_forwarded"), "memory_max_allocated_gb": mt.get("memory_max_allocated_gb"), "device_name": mt.get("device_name"),
                        "note": "download + load + after-load seconds from metrics.json; the billed instance time is the launcher's record"}

    # ------------------------------------------------------------------------ samples
    sc = json.loads((d / "samples" / "cases.json").read_text())
    samples = {"job_samples": {q: {**x, "verdict_I_O": R[q]["I_O"], "verdict_I_K": R[q]["I_K"], "verdict_d": R[q]["d"]} for q, x in sc.items()}, "extremes": {}}
    ext = {}
    for s, rs in live.items():
        if rs:
            ext[f"{s}_largest_d"] = max(rs, key=lambda x: (x["d"], x["job"]))
            ext[f"{s}_smallest_d"] = min(rs, key=lambda x: (x["d"], x["job"]))
    units = {f"{x['key']}__{n}": tag for tag, x in ext.items() for n in ("own", "crossO")}
    found = {}
    with open(d / "samples" / "arms.jsonl") as fh:
        for line in fh:
            sm = json.loads(line)
            if sm["unit"] in units:
                found[sm["unit"]] = [{k: cx[k] for k in ("tok", "prompt", "marked_token", "a_before", "a_after", "fall")} for cx in sm["contexts"]]
    for tag, x in ext.items():
        samples["extremes"][tag] = {k: x[k] for k in ("job", "pole", "K", "I_O", "I_K", "I_K_each", "d", "falls", "sibling", "Kown", "reverse")} | \
            {"sets": sets_of[x["job"]], "contexts": {n: found.get(f"{x['key']}__{n}") for n in ("own", "crossO")}}

    # ------------------------------------------------------------------------ the §7 predictions
    f3 = lambda x: "null" if x is None or not np.isfinite(x) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    within = lambda x, lo, hi: x is not None and np.isfinite(x) and lo <= x <= hi
    both = lambda k, lo, hi: "landed" if all(within(rep[s][k]["value"], lo, hi) for s in ("primary", "fresh")) else "refuted"
    note = f" (gates failed: {', '.join(failed)})" if failed else ""

    def pred(name):
        if name in ("I_O", "I_K"):
            return f"{iv(rep['primary'][name])}; {iv(rep['fresh'][name])}", both(name, *((0.10, 0.50) if name == "I_O" else (0.05, 0.50))) + note
        if name == "d":
            if failed:
                return "not read", "not read: gates failed " + ", ".join(failed)
            return f"{iv(rules['X1'])}; {iv(rules['X1f'])}", "landed" if all(within(rules[n]["value"], -0.15, 0.25) for n in ("X1", "X1f")) else "refuted"
        if name == "share":
            b = rep["fresh"]["share_I_O_gt_I_K"]
            return iv(b), ("landed" if within(b["value"], 0.3, 0.9) else "refuted") + note
        if name == "Kown":
            ok = all(rep[s]["K_own_fall"]["value"] is not None and rep[s]["K_own_fall"]["value"] >= 0.25 for s in ("primary", "fresh"))
            return f"{iv(rep['primary']['K_own_fall'])}; {iv(rep['fresh']['K_own_fall'])}", ("landed" if ok else "refuted") + note
        h = rep["gpu_hours"]["job_wall_hours"]
        return (f3(h) + " h of job wall time", "refuted" if h > GPU_CAP else "landed") if h is not None else ("not in the bank", "not read here")
    preds = [{"row": row, "observed": pred(k)[0], "outcome": pred(k)[1]} for k, row in PRED]

    # ------------------------------------------------------------------------ outputs
    count = {"primary": sum(x["set"] == "primary" for x in rows), "fresh": sum(x["set"] == "fresh" for x in rows), "primary_live": len(live["primary"]),
             "fresh_live": len(live["fresh"]), "neurons": {s: len({x["neuron"] for x in live[s]}) for s in live}, "K_reads": sum(len(k) for _, k in exp),
             "K_per_case": sorted({len(k) for _, k in exp}), "sets_scanned": ex["n_sets"], "forwards": mt.get("forwards"), "tokens_forwarded": mt.get("tokens_forwarded")}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": isha, "birth_verdict": rel(bvp), "birth_verdict_sha256": sha256(bvp), "spec6_falls": rel(spec6),
                      "spec": rel(a.spec), "n_boot": V.N_BOOT, "seed": V.SEED, "failing_input_mode": mode, "pg_git_sha": mt.get("pg_git_sha"), "device_name": mt.get("device_name")},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds,
           "cases": [{k: (v_ if not isinstance(v_, dict) else {str(kk): vv for kk, vv in v_.items()}) for k, v_ in x.items()} for x in rows]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    enc = lambda x: rel(x) if isinstance(x, pathlib.Path) else int(x) if isinstance(x, (np.integer, np.bool_)) else float(x)
    (out / "verdict_sharedinputs.json").write_text(json.dumps(res, indent=1, default=enc))
    (out / "samples" / "sharedinputs_samples.json").write_text(json.dumps(samples, indent=1, default=enc))
    (out / "GRID10.md").write_text(grid(res, rel(out / "verdict_sharedinputs.json")))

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
        print("VERDICT_SHAREDINPUTS_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_SHAREDINPUTS_OK", rel(out / "verdict_sharedinputs.json"))


def count_line(c: dict) -> str:
    return (f"Cases {c['primary']} primary ({c['primary_live']} live on {c['neurons']['primary']} neurons) and {c['fresh']} fresh ({c['fresh_live']} live on "
            f"{c['neurons']['fresh']} neurons); K reads {c['K_reads']} ({'-'.join(map(str, (c['K_per_case'][0], c['K_per_case'][-1])))} per case); sets scanned "
            f"{c['sets_scanned']}; forwards {c['forwards']}, tokens {c['tokens_forwarded']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep = r["gates"], r["rules"], r["reported"]
    mode = r["inputs"]["failing_input_mode"]
    nr = lambda n: R[n]["verdict"] == "not read"
    rv = lambda n: "not read (gates failed: " + ", ".join(R[n]["gates_failed"]) + ")" if nr(n) else R[n]["verdict"]
    rd = lambda n, s: "not read" if nr(n) else (f"median d {iv(R[n])} over {R[n]['n_cases']} live cases on {R[n]['n_neurons']} neurons; I_O {iv(rep[s]['I_O'])}, "
                                                 f"I_K {iv(rep[s]['I_K'])}")
    gh = rep["gpu_hours"]["job_wall_hours"]
    obs = {"X1": (rd("X1", "primary"), rv("X1")), "X1f": (rd("X1f", "fresh"), rv("X1f")),
           "gates": (f"{sum(x['ok'] for x in g.values())} of {len(g)} pass", "all pass" if all(x["ok"] for x in g.values()) else "FAIL: " + ", ".join(k for k, x in g.items() if not x["ok"])),
           "GPU hours": (f3(gh) + " h job wall time" if gh is not None else "not in the bank", r["predictions"][-1]["outcome"])}
    L = [count_line(r["count"]), "", f"# SPEC10 SHAREDINPUTS verdict: §10 grid and §7 predictions{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons (the pole without its sign), "
         "2,000 draws, seed 0. Falls: the mean over contexts with a_P > 0 of 1 - a_P(ablated)/a_P(clean), mean replacement, free scale, B_t excluded. "
         "I_O = Δ(D'(O*); J)/Δ(D'(J); J); I_K = the mean over the case's K of Δ(D'(K); J)/Δ(D'(J); J); d = I_O - I_K; live = SPEC4's live flags at birth "
         "and not cancelled at this load.", "", "| rule | reading | outcome |", "|---|---|---|"]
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
    for f in (("listed; live; cancelled at this load; neurons", lambda x: f"{x['n_listed']}; {x['n_live']}; {x['n_cancelled']}; {x['n_neurons']}"),
              ("I_O (SPEC6's re-read 0.302 inside?)", lambda x: f"{iv(x['I_O'])} ({'yes' if x['I_O']['spec6_inside'] else 'no'})"),
              ("I_K", lambda x: iv(x["I_K"])),
              ("share with I_O > I_K", lambda x: iv(x["share_I_O_gt_I_K"])),
              ("K's own fall Δ(D'(K); K)", lambda x: iv(x["K_own_fall"])),
              ("reverse fall Δ(D'(J); K); its ratio to K's own fall", lambda x: f"{iv(x['reverse_fall'])}; {iv(x['reverse_ratio'])}"),
              ("d over sibling K only (cases; K)", lambda x: f"{iv(x['sibling'])} ({x['sibling']['n_cases']}; {x['sibling']['n_K']})"),
              ("d over non-sibling K only (cases; K)", lambda x: f"{iv(x['non_sibling'])} ({x['non_sibling']['n_cases']}; {x['non_sibling']['n_K']})"),
              ("cross_K, median over every K read", lambda x: f"{f3(x['cross_K_per_K_median'])} ({x['n_K_reads']} reads)"),
              ("d over every listed case (no cancel rule)", lambda x: iv(x["d_all_listed"])),
              ("median falls own', cross_O, random', identity", lambda x: ", ".join(f3(x["falls_median"][k]) for k in ("own", "crossO", "random", "identity")))):
        L.append(q(f))
    L += ["", f"Largest |a_before| difference between two arms read on the same contexts: {rep['a_before_max_abs_diff_same_contexts']:.3g}.",
          "", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    js = lambda x: json.dumps(x) if isinstance(x, dict) else x
    for name, x in g.items():
        L.append(f"| {name} | {js(x['value'])} | {x['failing_input']['input']}: {js(x['failing_input']['value'])} | {js(x['identity']['value'])} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
