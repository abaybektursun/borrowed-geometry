"""SPEC11 SHAREDBIRTH verdict (studies/reuse/SPEC11_sharedbirth.md §2-§8, §10). Offline, NumPy only, on the sharedbirth bank.

    python3 studies/reuse/scripts/verdict_sharedbirth.py --run studies/reuse/results/sharedbirth/<n>       (the directory holding t07/ .. t13/)
    failing inputs, each must make its target fail: --failing-input known_next_case | capture_wrong_layer | positive_random | cancel_swapped | k_born_later

NEW/REUSED register (every name below was checked against the tree on branch research/sharedbirth; the dry run exercises each):
  REUSED studies/reuse/scripts/verdict.py: REPO, rel, sha256, boot(rows, stat, art) (bootstrap over neurons through unite_stats.boot_neurons, rows
      keyed by "neuron", 2,000 draws, seed 0, 95% percentile), med_of(key), readable(b), fall_stats(before, after) (the job fall: mean over contexts
      with a_P > 0), cancel(own, rand, n_pos) (SPEC4 §2: own' < 2 |random'| or fewer than 3 contexts with a_P > 0), close(x, y) (1e-6), FALL_FIELDS,
      FLOOR 0.25, N_BOOT 2000, SEED 0.
  REUSED studies/reuse/scripts/verdict2.py: gate(value, passes, fi_value, fi_failed, fi_input, identity, reason, art, **kw) -> {.., ok = pass and
      failing_input_failed}.
  REUSED studies/reuse/scripts/verdict_birth.py: key_of(j) "<pole>__c<c>", mask_from(members, n_up, W).
  REUSED studies/reuse/scripts/verdict_dating.py: load_gates(gates, run, M, steps, mode) (per load: the known_number, completeness and capture_identity
      records of its metrics.json with their failing inputs; mode capture_wrong_layer reads layer L-1), share(key).
  REUSED studies/reuse/scripts/verdict_sharedinputs.py (SPEC10's verdict): expected_cases(items, live) (SPEC10's case list from §3's words),
      contexts_of(items), k_checks(c, k, pole, reads, live_clusters, ctx) (SPEC10's K checks), names_of(Ks) (a case's npz names), set_list(z),
      first_outside(z, mask, W), capped, neuron_of, ratio, arm_key.
  REUSED infra/pg/unite_stats.py: CANCEL_MAX 0.40 (SPEC4's cancel share line).
  REUSED files: --items studies/reuse/inputs/birth_items.json (primary[*] and fresh[*]: job, pole, c, o_star, layer, birth, J_tok, O_tok); --birth-verdict
      studies/reuse/results/birth/verdict_birth.json (cases.primary_birth[*] and cases.fresh_birth[*]: job, cancelled, I; rules.R1c.I.value); --cases-t15
      studies/reuse/results/sharedinputs/1/t15/cases.json (SPEC10's case list: cases[*].job, K[*].c; tracked); --birth-run studies/reuse/results/birth/1
      (SPEC4's birth-load banks t<nn>/falls/<case>.npz: tok, arm [6], a_before [n], a_after [6, n]; the falls are untracked, the metrics tracked);
      --spec studies/reuse/SPEC11_sharedbirth.md (§7 rows and §10 rows asserted verbatim).
  NEW bank (infra/aws_pg/jobs/reuse_sharedbirth.py), <run>/t<nn>/ for each load with a listed case: metrics.json (stage "sharedbirth", t "T_<n>", status
      "done", items_sha256, birth_verdict_sha256, cases_t15_sha256, width, known_number, completeness, capture_identity, k_validity, known_spec4, exclusion,
      identity_arm, high_background, timing_s, download_and_corpus_s, load_s, cases {job: falls {arm: mean, median, n_pos, n, a_before_mean,
      a_after_mean, read_c, set_c, path}, I_O, d, t_b, known (primary)}); cases.json (cases [{job, set, pole, c, o_star, t_b, K [{c, pole, tok, sibling,
      carriers, birth}], K_dropped [..]}], dropped_cases); high_background.json (n_up, n_entries, count, members); samples/cases.json; samples/arms.jsonl;
      falls/<case>__<arm>.npz for arm in identity, own, crossO, crossK_c<k>, random (read on J) and Kown_c<k>, reverse_c<k> (read on K), SPEC10's layout.
  NEW here: own_births, expected (SPEC10's list with §2's existence condition: K kept when its own case's birth is at or before t_b or it has no own case),
      later (the existence check, run on the banked K and on the failing input alike), check_complete, y_rule (Y1 and Y1f; the K-own-fall restriction
      reported with it), the reported items (I_O against SPEC4's per-case I, the overlaps, the activation on K, the births by load), grid (GRID11.md).

Bank. Before any number: SPEC4's birth verdict covers every case of the items; SPEC10's banked case list equals expected_cases on these items; for every
load holding a listed case, metrics.json says stage sharedbirth, its t, status done, the items', birth verdict's and SPEC10 list's sha256 and holds every
gate record; cases.json, high_background.json, samples/cases.json and samples/arms.jsonl exist; every listed case born there has every falls npz its K
imply; every primary case has SPEC4's birth-load npz at its load. Otherwise exit 4 and nothing is written. Every fall is recomputed from its npz and
must equal metrics.json within 1e-6; every npz's arm, job, pole, read_c and set_c are asserted; reverse ablates own's set and each crossK its Kown set.
Quantities (§2), at t_b(J), the load of the case: own' = Δ(D'(J); J), cross_O = Δ(D'(O*); J), cross_K = Δ(D'(K); J) per existing K, random' = Δ(random';
J); I_O = cross_O/own', I_K = the mean over the case's existing K of cross_K/own', d = I_O - I_K. K's own fall = Δ(D'(K); K); the reverse arm = Δ(D'(J);
K) and its ratio to K's own fall, averaged over the case's K. Listed: SPEC10's cases (SPEC4's live flags at birth) with at least one K existing at t_b.
Live: listed and not cancelled at the load by SPEC4's cancel rule on own' and random'. Neuron = the pole without its sign.
Gates (§5), each with its value, its failing input and an identity value; under a failing-input flag the input is put in place of the value:
    known_number, completeness, capture_identity (capture_wrong_layer) per load: the job's records (verdict_dating.load_gates).
    known_spec4 (known_next_case): median over the primary cases, pooled over the loads in list order, of |fall here - SPEC4's birth-load fall| over own'
        and cross_O, at most 0.01; failing input the next case's SPEC4 falls (cyclic); identity SPEC4's falls against themselves. Each load's job record
        equals this verdict's value on that load's primary cases.
    exclusion: no member of any banked set in its load's B_t (recomputed member by member), every set_in_B flag False, each B_t holds round(0.01
        n_entries) members, every ranked D' equals the first 50 entries outside B_t of its own top-200 bank. Failing input (computed every time): the
        unexcluded rankings (the first 50 of every top-200 bank) against B_t: members found. Identity: B_t's members, summed over the loads.
    positive_control primary, fresh (positive_random): own' median over the set's listed cases at least 0.25; failing input random'; identity the median
        identity-arm fall.
    cancel_share primary, fresh (cancel_swapped): the share of the set's listed cases cancelled at their load under 0.40; failing input own' and random'
        swapped.
    k_validity (k_born_later): the banked case lists (cases.json of every load: K kept and dropped, dropped cases) equal this verdict's; every kept K
        passes SPEC10's checks (a cluster of a live case on the pole, not J and not O* by index, no index twice, read on its own cluster's capped
        contexts) and §2's existence condition from the items' births; every J read is on the case's capped J contexts. Value: the number of cases with
        a problem. Failing input: every K of SPEC10's list put back (the K born after t_b included): cases with a problem. Identity: each case's J reads
        checked against its items' J_tok (mismatches).
    A failed gate stamps every rule "not read" (§5).
Rules (§6). Y1 on the live primary cases, Y1f on the live fresh cases (Y1f decides), pooled over the loads: the median over live cases of d, bootstrap
over neurons (2,000 draws, seed 0, 95% percentile); interval above 0.05 (lo > 0.05) -> H_shared-at-birth refuted; below 0.05 (hi < 0.05) ->
H_old-at-birth refuted; containing 0.05 -> not separated.
Reported, no rule (§6, §8), per set: I_O and I_K with intervals; I_O against SPEC4's per-case I at birth on the same cases (verdict_birth.json, R1c's
cases) and R1c's value; the share with I_O > I_K; K's own fall (per case and per K) and the count under 0.25; the same median and interval read only on
K with own fall at least 0.25 (§8), beside the rule; the reverse arm and its ratio; the sibling split (a sibling K is the J of a live case whose o_star
is the case's); the overlap of D'(K) with D'(O*) and with D'(J), sibling and non-sibling K apart; the pole's mean a_P on K's contexts and on J's;
cross_K per K; d over every listed case (no cancel rule); the absolute falls; the births by load; the pooled d (both sets); GPU hours from metrics.json.
Samples: each load's sample cases with I_O, I_K and d recomputed here; per set the live case with the largest d and the one with the smallest, with
every arm's fall, its sets and the own' and cross_O contexts from its load's samples/arms.jsonl (samples/sharedbirth_samples.json).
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
import verdict_sharedinputs as VS  # noqa: E402  (expected_cases, contexts_of, k_checks, names_of, set_list, first_outside, capped, neuron_of, ratio, arm_key)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402  (CANCEL_MAX)

M = 50
KNOWN_LINE = 0.01                # §4
FLOOR = V.FLOOR                  # §5 positive control, 0.25
CANCEL_MAX = US.CANCEL_MAX       # §5 cancel share, 0.40
Y_LINE = 0.05                    # §6, SPEC10's line
KOWN_MIN = 0.25                  # §8: the reading restricted to K with own fall at least 0.25
GPU_CAP = 2.0                    # §7
FRAC = 0.01
MODES = ("known_next_case", "capture_wrong_layer", "positive_random", "cancel_swapped", "k_born_later")
PRED = [  # SPEC11 §7, verbatim; each row is asserted to be in the spec
    ("I_O", "| I_O primary; fresh (SPEC4 read 0.207 and 0.257 on all cases) | 0.21 [0.15, 0.28]; 0.25 [0.17, 0.34] | outside [0.05, 0.50] |"),
    ("I_K", "| I_K primary; fresh | 0.19 [0.12, 0.28]; 0.22 [0.13, 0.33] | outside [0.03, 0.50] |"),
    ("d", "| d primary (Y1); fresh (Y1f) | 0.02 [−0.05, 0.09]; 0.02 [−0.06, 0.10] | outside [−0.15, 0.25] |"),
    ("Kown", "| K's own fall at t_b(J) | 0.45 [0.35, 0.55] | under 0.25 |"),
    ("gpu", "| GPU hours (seven loads) | 0.7 [0.4, 1.2] | over 2.0 |")]
GRID_ROWS = ["| Y1 | | |", "| Y1f | | |", "| gates | | |", "| GPU hours | | |"]   # §10, verbatim


def stop(missing: list):
    print("SHAREDBIRTH_BANK_INCOMPLETE: the bank lacks what SPEC11 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def step_of(t: int) -> str:
    return f"t{t:02d}"


def own_births(items: dict) -> dict:
    """{(pole, c): birth}: a cluster's own case is the case of the items on its pole whose J (c) it is."""
    return {(x["pole"], x["c"]): x["birth"] for x in items["primary"] + items["fresh"]}


def later(pole: str, t_b: int, Ks: list, kb: dict) -> list:
    """§2's existence check: the K of Ks whose own case was born after t_b (a K with no own case is only an O* and exists)."""
    return [f"K c{k} born at T_{kb[(pole, k)]}, after t_b T_{t_b}" for k in Ks if (pole, k) in kb and kb[(pole, k)] > t_b]


def expected(items: dict, live: dict) -> list:
    """§2 and §3 in this verdict's words: every case of SPEC10's list (expected_cases) at t_b = its items' birth, its K split into those that exist at
    t_b (own case born at or before t_b, or no own case) and those born later. [{job, t_b, K, K_dropped}], SPEC10's order."""
    by, kb = {x["job"]: x for x in items["primary"] + items["fresh"]}, own_births(items)
    out = []
    for job, Ks in VS.expected_cases(items, live):
        p, tb = by[job]["pole"], by[job]["birth"]
        gone = {k for k in Ks if (p, k) in kb and kb[(p, k)] > tb}
        out.append({"job": job, "t_b": tb, "K": [k for k in Ks if k not in gone], "K_dropped": [k for k in Ks if k in gone]})
    return out


def check_complete(run: pathlib.Path, steps: list, listed: list, by: dict, pset: set, isha: str, bsha: str, csha: str, brun: pathlib.Path) -> list:
    miss = []
    for s, t in steps:
        d = run / s
        p = d / "metrics.json"
        if not p.exists():
            miss.append(f"{rel(p)}: no metrics.json")
            continue
        mt = json.loads(p.read_text())
        for k, want in (("stage", "sharedbirth"), ("t", f"T_{t}"), ("status", "done"), ("items_sha256", isha), ("birth_verdict_sha256", bsha), ("cases_t15_sha256", csha)):
            if mt.get(k) != want:
                miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
        for k in ("known_number", "completeness", "capture_identity", "k_validity", "known_spec4", "exclusion", "identity_arm", "high_background", "width"):
            if k not in mt:
                miss.append(f"{rel(p)}: no {k} record")
        for f in ("cases.json", "high_background.json", "samples/cases.json", "samples/arms.jsonl"):
            if not (d / f).exists():
                miss.append(f"{rel(d)}/{f}")
        for e in listed:
            if e["t_b"] != t:
                continue
            if e["job"] not in mt.get("cases", {}):
                miss.append(f"{rel(p)}: case {e['job']}")
            key = VB.key_of(by[e["job"]])
            miss += [f"{rel(d)}/falls/{key}__{n}.npz" for n in VS.names_of(e["K"]) if not (d / "falls" / f"{key}__{n}.npz").exists()]
            if e["job"] in pset and not (brun / s / "falls" / f"{key}.npz").exists():
                miss.append(f"{rel(brun / s / 'falls' / (key + '.npz'))} (SPEC4's birth-load falls)")
    return miss


def y_rule(rows: list, key: str, art) -> dict:
    b = V.boot(rows, V.med_of(key), art)
    if not V.readable(b):
        v = "cannot be read"
    elif b["lo"] > Y_LINE:
        v = "H_shared-at-birth refuted: the interval is above 0.05 (at the birth the dependence names the older cluster's drivers)"
    elif b["hi"] < Y_LINE:
        v = "H_old-at-birth refuted: the interval is below 0.05 (at the birth the dependence is shared)"
    else:
        v = "not separated: the interval contains 0.05"
    return {**b, "line": Y_LINE, "statistic": f"median over live cases of {key}", "n_cases": len(rows), "verdict": v}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the directory holding t07/ .. t13/")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/birth_items.json"))
    ap.add_argument("--birth-verdict", default=str(REPO / "studies/reuse/results/birth/verdict_birth.json"), help="SPEC4's verdict: live flags and per-case I at birth")
    ap.add_argument("--cases-t15", default=str(REPO / "studies/reuse/results/sharedinputs/1/t15/cases.json"), help="SPEC10's case list")
    ap.add_argument("--birth-run", default=str(REPO / "studies/reuse/results/birth/1"), help="SPEC4's birth banks: t<nn>/falls/<case>.npz")
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC11_sharedbirth.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/sharedbirth"))
    ap.add_argument("--failing-input", choices=MODES, default=None)
    return ap


def main():
    a = parser().parse_args()
    mode = a.failing_input
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    spec = pathlib.Path(a.spec).read_text()
    for _, row in PRED:
        assert row in spec, ("SPEC11 §7 row not found verbatim", row)
    for row in GRID_ROWS:
        assert row in spec, ("SPEC11 §10 row not found verbatim", row)
    items = json.loads(pathlib.Path(a.items).read_text())
    isha = sha256(a.items)
    P, F = items["primary"], items["fresh"]
    by = {c["job"]: c for c in P + F}
    pset = {j["job"] for j in P}
    assert len(by) == len(P) + len(F), "a job id repeats across the sets"
    run, bvp, c15p, brun = pathlib.Path(a.run), pathlib.Path(a.birth_verdict), pathlib.Path(a.cases_t15), pathlib.Path(a.birth_run)
    for p, what in ((bvp, "SPEC4's birth verdict"), (c15p, "SPEC10's case list")):
        if not p.exists():
            stop([f"{rel(p)} ({what})"])
    bv = json.loads(bvp.read_text())
    have = {r["job"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"].get(k, [])}
    miss = [f"{rel(bvp)}: lacks {c['job']}" for c in P + F if c["job"] not in have]
    if miss:
        stop(miss)
    live_b = {r["job"]: not r["cancelled"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
    I4 = {r["job"]: r["I"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
    c15 = json.loads(c15p.read_text())
    assert [(c["job"], [k["c"] for k in c["K"]]) for c in c15["cases"]] == VS.expected_cases(items, live_b), "SPEC10's banked case list differs from its rule on these items"
    exp = expected(items, live_b)
    listed = [e for e in exp if e["K"]]
    steps = [(step_of(t), t) for t in sorted({e["t_b"] for e in listed})]
    miss = check_complete(run, steps, listed, by, pset, isha, sha256(bvp), sha256(c15p), brun)
    if miss:
        stop(miss)
    MT = {s: json.loads((run / s / "metrics.json").read_text()) for s, _ in steps}
    CJ = {s: json.loads((run / s / "cases.json").read_text()) for s, _ in steps}
    HB = {s: json.loads((run / s / "high_background.json").read_text()) for s, _ in steps}
    W = int(MT[steps[0][0]]["width"])
    assert all(int(m["width"]) == W for m in MT.values()), "the loads report different widths"
    MASK = {s: VB.mask_from(h["members"], h["n_up"], W) for s, h in HB.items()}
    ctx = VS.contexts_of(items)
    kb = own_births(items)
    live_clusters = {(x["pole"], cl) for x in P + F if live_b[x["job"]] for cl in (x["c"], x["o_star"])}
    art_cases = [rel(run / s / "metrics.json") for s, _ in steps] + [rel(run) + "/t*/falls/*.npz", rel(bvp), rel(c15p)]

    # ------------------------------------------------------------------------ every listed case at its load: falls recomputed, sets scanned, K checked
    rows, sets_of, Kprob, Jmis = [], {}, {}, {}
    ex = {"n_sets": 0, "n_members": 0, "n_in_B": 0, "n_flagged": 0, "n_not_first_outside": 0, "n_bank_short": 0, "fi_found": 0, "fi_sets_with_B": 0}
    ab_diff = 0.0
    for e in listed:
        job, Ks, tb = e["job"], e["K"], e["t_b"]
        s = step_of(tb)
        d, mt, mask = run / s, MT[s], MASK[s]
        c = by[job]
        key = VB.key_of(c)
        r = mt["cases"][job]
        Z = {n: np.load(d / "falls" / f"{key}__{n}.npz") for n in VS.names_of(Ks)}
        Fs, S = {}, {}
        for n, z in Z.items():
            rc = int(n.split("_c")[1]) if n.startswith(("Kown_c", "reverse_c")) else c["c"]
            fixed = {"identity": -1, "random": -1, "own": c["c"], "crossO": c["o_star"]}
            sc = fixed[n] if n in fixed else c["c"] if n.startswith("reverse_c") else int(n.split("_c")[1])
            assert [str(x) for x in z["arm"]] == [VS.arm_key(n)] and str(z["job"]) == job and str(z["pole"]) == c["pole"], (s, key, n, "the npz is of another arm or case")
            assert (int(z["read_c"]), int(z["set_c"])) == (rc, sc), (s, key, n, int(z["read_c"]), int(z["set_c"]), "read_c or set_c is not the arm's")
            st = V.fall_stats(z["a_before"], z["a_after"][0])
            for f in V.FALL_FIELDS:
                assert V.close(st[f], r["falls"][n][f]), (s, job, n, f, st[f], r["falls"][n][f], "npz and metrics.json disagree")
            Fs[n] = st
            S[n] = VS.set_list(z)
            ex["n_flagged"] += int(z["set_in_B"].sum())
            if n == "identity":
                continue
            ex["n_sets"] += 1
            ex["n_members"] += len(S[n])
            ex["n_in_B"] += int(sum(mask[p] for p in S[n]))
            if n != "random":
                fo, top50 = VS.first_outside(z, mask, W)
                ex["n_bank_short"] += int(fo is None)
                ex["n_not_first_outside"] += int(fo is not None and fo != S[n])
                n0 = int(sum(mask[p] for p in top50))
                ex["fi_found"] += n0
                ex["fi_sets_with_B"] += int(n0 > 0)
        for k in Ks:
            assert S[f"reverse_c{k}"] == S["own"] and np.array_equal(Z[f"reverse_c{k}"]["top_idx"], Z["own"]["top_idx"]), (job, k, "reverse does not ablate D'(J)")
            assert S[f"Kown_c{k}"] == S[f"crossK_c{k}"] and np.array_equal(Z[f"Kown_c{k}"]["top_idx"], Z[f"crossK_c{k}"]["top_idx"]), (job, k, "Kown and crossK differ")
        jn = [n for n in VS.names_of(Ks) if not n.startswith(("Kown_c", "reverse_c"))]
        Jmis[job] = sum(Z[n]["tok"].tolist() != VS.capped(c["J_tok"]) for n in jn)
        for grp in [jn] + [[f"Kown_c{k}", f"reverse_c{k}"] for k in Ks]:
            ab_diff = max(ab_diff, max(float(np.abs(Z[n]["a_before"].astype(np.float64) - Z[grp[0]]["a_before"]).max()) for n in grp))
        Kprob[job] = [p for k in Ks for p in VS.k_checks(c, k, str(Z[f"Kown_c{k}"]["pole"]), [Z[n]["tok"].tolist() for n in (f"Kown_c{k}", f"reverse_c{k}")],
                                                      live_clusters, ctx)]
        Kprob[job] += later(c["pole"], tb, Ks, kb)
        Kprob[job] += [f"{Jmis[job]} J reads not on the case's J contexts"] if Jmis[job] else []
        own, rnd = Fs["own"]["mean"], Fs["random"]["mean"]
        IK = {k: VS.ratio(Fs[f"crossK_c{k}"]["mean"], own) for k in Ks}
        I_O, I_K = VS.ratio(Fs["crossO"]["mean"], own), float(np.mean(list(IK.values())))
        sib = {k: any(x["pole"] == c["pole"] and x["c"] == k and live_b[x["job"]] and x["o_star"] == c["o_star"] for x in P + F) for k in Ks}
        Kown = {k: Fs[f"Kown_c{k}"]["mean"] for k in Ks}
        rev = {k: Fs[f"reverse_c{k}"]["mean"] for k in Ks}
        Kr = [k for k in Ks if Kown[k] >= KOWN_MIN]
        cn = V.cancel(own, rnd, Fs["own"]["n_pos"])
        sw = V.cancel(rnd, own, Fs["own"]["n_pos"])
        ks, kn = [IK[k] for k in Ks if sib[k]], [IK[k] for k in Ks if not sib[k]]
        ov = lambda A, B: len(set(A) & set(B)) / M
        row = {"job": job, "pole": c["pole"], "neuron": VS.neuron_of(c["pole"]), "set": "primary" if job in pset else "fresh", "layer": c["layer"], "c": c["c"],
               "o_star": c["o_star"], "t_b": tb, "step": s, "K": Ks, "K_dropped": e["K_dropped"], "K_birth": {k: kb.get((c["pole"], k)) for k in Ks}, "n_K": len(Ks),
               "falls": {n: v["mean"] for n, v in Fs.items()}, "own": own, "crossO": Fs["crossO"]["mean"], "random": rnd, "identity": Fs["identity"]["mean"],
               "crossK": {k: Fs[f"crossK_c{k}"]["mean"] for k in Ks}, "I_K_each": IK, "I_O": I_O, "I_K": I_K, "d": I_O - I_K, "o_gt_k": I_O > I_K,
               "Kown": Kown, "Kown_mean": float(np.mean(list(Kown.values()))), "reverse": rev, "reverse_mean": float(np.mean(list(rev.values()))),
               "rev_ratio": float(np.mean([VS.ratio(rev[k], Kown[k]) for k in Ks])), "sibling": sib,
               "d_sib": I_O - float(np.mean(ks)) if ks else None, "d_non": I_O - float(np.mean(kn)) if kn else None,
               "K_strong": Kr, "d_strong": I_O - float(np.mean([IK[k] for k in Kr])) if Kr else None,
               "s_JO": ov(S["own"], S["crossO"]), "s_KO": {k: ov(S[f"crossK_c{k}"], S["crossO"]) for k in Ks}, "s_KJ": {k: ov(S[f"crossK_c{k}"], S["own"]) for k in Ks},
               "aP_J": float(np.mean(Z["own"]["a_before"])), "aP_K": {k: float(np.mean(Z[f"Kown_c{k}"]["a_before"])) for k in Ks},
               "I_spec4": I4[job], "cancelled": cn["cancelled"], "cancelled_swapped": sw["cancelled"], "n_pos": Fs["own"]["n_pos"], "key": key}
        row["live"] = not row["cancelled"]
        row["I_O_minus_spec4"] = abs(I_O - I4[job])
        assert V.close(I_O, r["I_O"]) and V.close(row["d"], r["d"]) and r["t_b"] == tb, (job, "I_O, d or t_b differs from metrics.json")
        rows.append(row)
        sets_of[job] = {n: [list(p) for p in ss] for n, ss in S.items() if n != "identity"}
    R = {x["job"]: x for x in rows}

    # ------------------------------------------------------------------------ gates
    gates = {}
    VD.load_gates(gates, run, MT, steps, mode)
    # known number against SPEC4's birth-load falls, pooled over the loads in list order
    pr = [x for x in rows if x["set"] == "primary"]
    s4 = {}
    for x in pr:
        z4 = np.load(brun / x["step"] / "falls" / f"{x['key']}.npz")
        arms = [str(v) for v in z4["arm"]]
        assert z4["tok"].tolist() == VS.capped(by[x["job"]]["J_tok"]), (x["job"], "SPEC4's contexts are not the case's")
        s4[x["job"]] = {f: V.fall_stats(z4["a_before"], z4["a_after"][arms.index(f"{f}_direct_m{M}")])["mean"] for f in ("own", "cross")}
    n4 = len(pr)
    ours = [x[f] for x in pr for f in ("own", "crossO")]
    theirs = [s4[x["job"]][f] for x in pr for f in ("own", "cross")]
    nxt = [s4[pr[(i + 1) % n4]["job"]][f] for i in range(n4) for f in ("own", "cross")]
    kv, kf = float(np.median(np.abs(np.subtract(ours, theirs)))), float(np.median(np.abs(np.subtract(ours, nxt))))
    kid = float(np.median(np.abs(np.subtract(theirs, theirs))))
    per_load = {}
    for s, _ in steps:
        rec = MT[s]["known_spec4"]
        here = [x for x in pr if x["step"] == s]
        if not here:
            assert rec["read"] is False, (s, "the job read a known number at a load with no primary case")
            per_load[s] = None
            continue
        v_ = float(np.median(np.abs(np.subtract([x[f] for x in here for f in ("own", "crossO")], [s4[x["job"]][f] for x in here for f in ("own", "cross")]))))
        assert abs(v_ - rec["value"]) <= 1e-9, (s, v_, rec["value"], "the job's known-number record differs from SPEC4's local falls")
        per_load[s] = {"value": v_, "n_cases": len(here)}
    v = kf if mode == "known_next_case" else kv
    gates["known_spec4"] = V2.gate(v, v <= KNOWN_LINE, kf, kf > KNOWN_LINE, "the next case's SPEC4 falls (list order over the loads, cyclic)", kid, "SPEC4's falls against themselves",
                                   art_cases + [rel(brun) + "/t*/falls/*.npz"], line=KNOWN_LINE, n_cases=n4, per_load=per_load,
                                   max_abs_diff=float(np.max(np.abs(np.subtract(ours, theirs)))),
                                   statistic="median over primary cases of |fall here - SPEC4's birth-load fall| over own' and cross_O, at most 0.01",
                                   reading="the next case's SPEC4 falls" if mode == "known_next_case" else "the case's own SPEC4 falls")
    # exclusion over every load
    count_ok = {}
    for s, h in HB.items():
        n_ent = int(h["n_up"]) * W
        count_ok[s] = bool(h["count"] == round(FRAC * n_ent) == len(h["members"]) and h["n_entries"] == n_ent)
    ex_val = {"n_in_B": ex["n_in_B"], "n_flagged": ex["n_flagged"], "n_not_first_outside": ex["n_not_first_outside"], "n_bank_short": ex["n_bank_short"],
              "B_count": {s: h["count"] for s, h in HB.items()}}
    gates["exclusion"] = V2.gate(ex_val, ex["n_in_B"] == 0 and ex["n_flagged"] == 0 and ex["n_not_first_outside"] == 0 and ex["n_bank_short"] == 0 and all(count_ok.values()),
                                 ex["fi_found"], ex["fi_found"] > 0, "the unexcluded rankings (the first 50 of every top-200 bank) against B_t: members found",
                                 int(sum(m_.sum() for m_ in MASK.values())), "every load's B_t members against its B_t: every member found",
                                 art_cases + [rel(run / s / "high_background.json") for s, _ in steps], n_sets=ex["n_sets"], n_members=ex["n_members"],
                                 fi_sets_with_B=ex["fi_sets_with_B"], count_ok=count_ok, job_records={s: MT[s]["exclusion"]["pass"] for s, _ in steps})
    # positive control and cancel share, per set, over the listed cases
    for st_ in ("primary", "fresh"):
        rs = [x for x in rows if x["set"] == st_]
        own_m, rnd_m, id_m = (float(np.median([x[f] for x in rs])) for f in ("own", "random", "identity"))
        v = rnd_m if mode == "positive_random" else own_m
        gates[f"positive_control {st_}"] = V2.gate(v, v >= FLOOR, rnd_m, rnd_m < FLOOR, "random' in place of own': median fall under 0.25", id_m,
                                                   "the median identity-arm fall", art_cases, floor=FLOOR, n_cases=len(rs), own_median=own_m,
                                                   reading="random'" if mode == "positive_random" else "own'")
        sh, shf = float(np.mean([x["cancelled"] for x in rs])), float(np.mean([x["cancelled_swapped"] for x in rs]))
        v = shf if mode == "cancel_swapped" else sh
        gates[f"cancel_share {st_}"] = V2.gate(v, v < CANCEL_MAX, shf, shf >= CANCEL_MAX, "own' and random' swapped", None,
                                               "the cancel rule compares own' and random'; the identity arm is neither", art_cases, line=CANCEL_MAX,
                                               n_cancelled=sum(x["cancelled"] for x in rs), n_cases=len(rs), share_unswapped=sh,
                                               reading="own' and random' swapped" if mode == "cancel_swapped" else "the bank")
    # K validity: the banked lists, SPEC10's checks and §2's existence condition
    prob = {e["job"]: list(Kprob[e["job"]]) for e in listed}
    for s, t in steps:
        banked = {x["job"]: x for x in CJ[s]["cases"]}
        want = {e["job"]: e for e in listed if e["t_b"] == t}
        for job, e in want.items():
            b = banked.get(job)
            if b is None:
                prob[job].append(f"{s}/cases.json lacks it")
                continue
            bk, bd = [k["c"] for k in b["K"]], [k["c"] for k in b["K_dropped"]]
            prob[job] += [] if (bk, bd) == (e["K"], e["K_dropped"]) else [f"the bank keeps {bk} and drops {bd}, the rule keeps {e['K']} and drops {e['K_dropped']}"]
            prob[job] += [] if b["t_b"] == t else [f"the bank's t_b is {b['t_b']}"]
            prob[job] += [f"the bank's K c{k['c']} is on pole {k['pole']}" for k in b["K"] if k["pole"] != by[job]["pole"]]
            prob[job] += [f"the bank's K c{k['c']} carries other contexts" for k in b["K"] if list(k["tok"]) != ctx.get((by[job]["pole"], k["c"]))]
            prob[job] += [f"the bank's K c{k['c']} has birth {k['birth']}, the items {kb.get((by[job]['pole'], k['c']))}" for k in b["K"] + b["K_dropped"]
                          if k["birth"] != kb.get((by[job]["pole"], k["c"]))]
            prob[job] += [] if len(set(bk)) == len(bk) else ["two K name one cluster"]
        prob.update({f"{s}:{job}": ["the bank lists a case the rule does not list at this load"] for job in banked if job not in want})
        bdc, wdc = sorted(x["job"] for x in CJ[s]["dropped_cases"]), sorted(e["job"] for e in exp if not e["K"] and e["t_b"] == t)
        if bdc != wdc:
            prob[f"{s}:dropped_cases"] = [f"the bank drops {bdc}, the rule drops {wdc}"]
    fi = {e["job"]: later(by[e["job"]]["pole"], e["t_b"], e["K"] + e["K_dropped"], kb) for e in exp}
    n_bad, n_fi = sum(bool(x) for x in prob.values()), sum(bool(x) for x in fi.values())
    n_id = sum(Jmis.values())
    v = n_fi if mode == "k_born_later" else n_bad
    gates["k_validity"] = V2.gate(v, v == 0, n_fi, n_fi > 0, "every K of SPEC10's list put back (the K born after t_b included)", n_id,
                                  "each case's J reads checked against its items' J_tok: mismatches", art_cases + [rel(run) + "/t*/cases.json", rel(a.items)],
                                  n_cases=len(listed), n_K=sum(len(e["K"]) for e in listed), n_K_dropped=sum(len(e["K_dropped"]) for e in exp),
                                  n_cases_with_a_dropped_K=sum(bool(e["K_dropped"]) for e in exp), problems=[f"{q}: {x}" for q, ps in prob.items() for x in ps][:20],
                                  job_records={s: MT[s]["k_validity"]["value"] for s, _ in steps},
                                  reading="SPEC10's K, the later-born put back" if mode == "k_born_later" else "the banked K")
    failed = [k for k, g in gates.items() if not g["ok"]]

    # ------------------------------------------------------------------------ rules (§6)
    live = {st_: [x for x in rows if x["set"] == st_ and x["live"]] for st_ in ("primary", "fresh")}
    rules = {}
    for name, st_ in (("Y1", "primary"), ("Y1f", "fresh")):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else {**y_rule(live[st_], "d", art_cases), "set": st_, "decides": name == "Y1f"}

    # ------------------------------------------------------------------------ reported, no rule
    med = lambda xs: float(np.median(xs)) if len(xs) else None
    r1c = bv["rules"]["R1c"]["I"]["value"]
    rep = {"gates_failed": failed, "a_before_max_abs_diff_same_contexts": ab_diff, "R1c_value": r1c}
    for st_, rs in live.items():
        ls = [x for x in rows if x["set"] == st_]
        rsib, rnon, rstr = [x for x in rs if x["d_sib"] is not None], [x for x in rs if x["d_non"] is not None], [x for x in rs if x["d_strong"] is not None]
        kall = [(x, k) for x in rs for k in x["K"]]
        rep[st_] = {"n_listed": len(ls), "n_live": len(rs), "n_cancelled": len(ls) - len(rs), "n_neurons": len({x["neuron"] for x in rs}),
                    "I_O": V.boot(rs, V.med_of("I_O"), art_cases), "I_K": V.boot(rs, V.med_of("I_K"), art_cases),
                    "spec4": {"I": V.boot(rs, V.med_of("I_spec4"), art_cases + [rel(bvp)]), "abs_diff_median": med([x["I_O_minus_spec4"] for x in rs]),
                              "R1c_value": r1c, "note": "SPEC4's per-case I at birth (verdict_birth.json) on the same live cases; R1c's value is SPEC4's median over its live primary cases at birth"},
                    "share_I_O_gt_I_K": V.boot(rs, VD.share("o_gt_k"), art_cases), "K_own_fall": V.boot(rs, V.med_of("Kown_mean"), art_cases),
                    "K_own_fall_per_K": med([x["Kown"][k] for x, k in kall]), "n_K_under_0.25": sum(x["Kown"][k] < KOWN_MIN for x, k in kall),
                    "strong_K_reading": {**y_rule(rstr, "d_strong", art_cases), "n_K": sum(len(x["K_strong"]) for x in rstr),
                                         "note": "reported, no decision: d with I_K over the K whose own fall is at least 0.25 (§8); the frozen rule (§6) reads every K"},
                    "reverse_fall": V.boot(rs, V.med_of("reverse_mean"), art_cases), "reverse_ratio": V.boot(rs, V.med_of("rev_ratio"), art_cases),
                    "sibling": {**V.boot(rsib, V.med_of("d_sib"), art_cases), "n_cases": len(rsib), "n_K": sum(x["sibling"][k] for x, k in kall)},
                    "non_sibling": {**V.boot(rnon, V.med_of("d_non"), art_cases), "n_cases": len(rnon), "n_K": sum(not x["sibling"][k] for x, k in kall)},
                    "overlap": {"K_O_sibling": med([x["s_KO"][k] for x, k in kall if x["sibling"][k]]), "K_O_non_sibling": med([x["s_KO"][k] for x, k in kall if not x["sibling"][k]]),
                                "K_J_sibling": med([x["s_KJ"][k] for x, k in kall if x["sibling"][k]]), "K_J_non_sibling": med([x["s_KJ"][k] for x, k in kall if not x["sibling"][k]]),
                                "J_O": med([x["s_JO"] for x in rs]), "unit": "|D'(X) ∩ D'(Y)| / 50, median over K reads (J_O over cases)"},
                    "a_P_mean": {"on_K": med([x["aP_K"][k] for x, k in kall]), "on_J": med([x["aP_J"] for x in rs]),
                                 "unit": "the pole's mean clean a_P over the read contexts, median over K reads (on_J over cases)"},
                    "cross_K_per_K_median": med([x["crossK"][k] for x, k in kall]), "n_K_reads": len(kall), "d_all_listed": V.boot(ls, V.med_of("d"), art_cases),
                    "falls_median": {f: med([x[f] for x in rs]) for f in ("own", "crossO", "random", "identity")}}
    both = live["primary"] + live["fresh"]
    rep["pooled"] = {"d": V.boot(both, V.med_of("d"), art_cases), "K_own_fall": V.boot(both, V.med_of("Kown_mean"), art_cases), "n_live": len(both)}
    rep["births_by_load"] = {f"T_{t}": {"primary": sum(x["set"] == "primary" for x in rows if x["t_b"] == t), "fresh": sum(x["set"] == "fresh" for x in rows if x["t_b"] == t),
                                        "primary_live": sum(x["set"] == "primary" for x in both if x["t_b"] == t), "fresh_live": sum(x["set"] == "fresh" for x in both if x["t_b"] == t),
                                        "K_reads": sum(len(e["K"]) for e in listed if e["t_b"] == t)} for _, t in steps}
    rep["dropped"] = {"K": sum(len(e["K_dropped"]) for e in exp), "cases": [{"job": e["job"], "t_b": e["t_b"], "K_dropped": e["K_dropped"]} for e in exp if not e["K"]],
                      "K_by_case": {e["job"]: e["K_dropped"] for e in exp if e["K_dropped"]}}
    walls = {s: m.get("download_and_corpus_s", 0) + m.get("load_s", 0) + m["timing_s"].get("wall_after_load", float("nan")) for s, m in MT.items()}
    tot = float(sum(walls.values()))
    rep["gpu_hours"] = {"job_wall_hours": tot / 3600 if np.isfinite(tot) else None, "per_load_hours": {s: w / 3600 for s, w in walls.items()},
                        "forwards": sum(m.get("forwards", 0) for m in MT.values()), "captures": sum(m.get("captures", 0) for m in MT.values()),
                        "tokens_forwarded": sum(m.get("tokens_forwarded", 0) for m in MT.values()),
                        "memory_max_allocated_gb": max(m.get("memory_max_allocated_gb") or 0 for m in MT.values()), "device_name": sorted({str(m.get("device_name")) for m in MT.values()}),
                        "note": "download + load + after-load seconds from each load's metrics.json, summed; the billed instance time is the launcher's record"}

    # ------------------------------------------------------------------------ samples
    samples = {"job_samples": {}, "extremes": {}}
    for s, _ in steps:
        for q, x in json.loads((run / s / "samples" / "cases.json").read_text()).items():
            samples["job_samples"][q] = {**x, "load": s, "verdict_I_O": R[q]["I_O"], "verdict_I_K": R[q]["I_K"], "verdict_d": R[q]["d"]}
    ext = {}
    for st_, rs in live.items():
        if rs:
            ext[f"{st_}_largest_d"] = max(rs, key=lambda x: (x["d"], x["job"]))
            ext[f"{st_}_smallest_d"] = min(rs, key=lambda x: (x["d"], x["job"]))
    found = {}
    for s in sorted({x["step"] for x in ext.values()}):
        units = {f"{x['key']}__{n}" for x in ext.values() if x["step"] == s for n in ("own", "crossO")}
        with open(run / s / "samples" / "arms.jsonl") as fh:
            for line in fh:
                sm = json.loads(line)
                if sm["unit"] in units:
                    found[(s, sm["unit"])] = [{k: cx[k] for k in ("tok", "prompt", "marked_token", "a_before", "a_after", "fall")} for cx in sm["contexts"]]
    for tag, x in ext.items():
        samples["extremes"][tag] = {k: x[k] for k in ("job", "pole", "t_b", "K", "K_dropped", "I_O", "I_K", "I_K_each", "d", "falls", "sibling", "Kown", "reverse")} | \
            {"sets": sets_of[x["job"]], "contexts": {n: found.get((x["step"], f"{x['key']}__{n}")) for n in ("own", "crossO")}}

    # ------------------------------------------------------------------------ the §7 predictions
    f3 = lambda x: "null" if x is None or not np.isfinite(x) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    within = lambda x, lo, hi: x is not None and np.isfinite(x) and lo <= x <= hi
    note = f" (gates failed: {', '.join(failed)})" if failed else ""

    def pred(name):
        if name in ("I_O", "I_K"):
            lo, hi = (0.05, 0.50) if name == "I_O" else (0.03, 0.50)
            ok = all(within(rep[s_][name]["value"], lo, hi) for s_ in ("primary", "fresh"))
            return f"{iv(rep['primary'][name])}; {iv(rep['fresh'][name])}", ("landed" if ok else "refuted") + note
        if name == "d":
            if failed:
                return "not read", "not read: gates failed " + ", ".join(failed)
            return f"{iv(rules['Y1'])}; {iv(rules['Y1f'])}", "landed" if all(within(rules[n]["value"], -0.15, 0.25) for n in ("Y1", "Y1f")) else "refuted"
        if name == "Kown":
            b = rep["pooled"]["K_own_fall"]
            return iv(b) + " (both sets pooled)", ("landed" if b["value"] is not None and b["value"] >= 0.25 else "refuted") + note
        h = rep["gpu_hours"]["job_wall_hours"]
        return (f3(h) + " h of job wall time over the loads", "refuted" if h > GPU_CAP else "landed") if h is not None else ("not in the bank", "not read here")
    preds = [{"row": row, "observed": pred(k)[0], "outcome": pred(k)[1]} for k, row in PRED]

    # ------------------------------------------------------------------------ outputs
    count = {"primary": sum(x["set"] == "primary" for x in rows), "fresh": sum(x["set"] == "fresh" for x in rows), "primary_live": len(live["primary"]),
             "fresh_live": len(live["fresh"]), "neurons": {st_: len({x["neuron"] for x in live[st_]}) for st_ in live}, "K_reads": sum(len(e["K"]) for e in listed),
             "K_per_case": sorted({len(e["K"]) for e in listed}), "K_dropped": rep["dropped"]["K"], "cases_dropped": len(rep["dropped"]["cases"]),
             "loads": [s for s, _ in steps], "births": [rep["births_by_load"][f"T_{t}"]["primary"] + rep["births_by_load"][f"T_{t}"]["fresh"] for _, t in steps],
             "sets_scanned": ex["n_sets"], "forwards": rep["gpu_hours"]["forwards"], "tokens_forwarded": rep["gpu_hours"]["tokens_forwarded"]}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": isha, "birth_verdict": rel(bvp), "birth_verdict_sha256": sha256(bvp), "cases_t15": rel(c15p),
                      "cases_t15_sha256": sha256(c15p), "birth_run": rel(brun), "spec": rel(a.spec), "n_boot": V.N_BOOT, "seed": V.SEED, "failing_input_mode": mode,
                      "pg_git_sha": sorted({str(m.get("pg_git_sha")) for m in MT.values()})},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds,
           "cases": [{k: (v_ if not isinstance(v_, dict) else {str(kk): vv for kk, vv in v_.items()}) for k, v_ in x.items()} for x in rows]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    enc = lambda x: rel(x) if isinstance(x, pathlib.Path) else int(x) if isinstance(x, (np.integer, np.bool_)) else float(x)
    (out / "verdict_sharedbirth.json").write_text(json.dumps(res, indent=1, default=enc))
    (out / "samples" / "sharedbirth_samples.json").write_text(json.dumps(samples, indent=1, default=enc))
    (out / "GRID11.md").write_text(grid(res, rel(out / "verdict_sharedbirth.json")))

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
        targets = {"known_next_case": ["known_spec4"], "capture_wrong_layer": [f"capture_identity {s}" for s, _ in steps],
                   "positive_random": ["positive_control primary", "positive_control fresh"], "cancel_swapped": ["cancel_share primary", "cancel_share fresh"],
                   "k_born_later": ["k_validity"]}[mode]
        hit = {n: not gates[n]["ok"] for n in targets}
        if all(hit.values()) and all(r["verdict"] == "not read" for r in rules.values()):
            print(f"FAILING_INPUT {mode}: {len(hit)} target(s) failed, as each must ({', '.join(hit)}); gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, h in hit.items() if not h)} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_SHAREDBIRTH_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_SHAREDBIRTH_OK", rel(out / "verdict_sharedbirth.json"))


def count_line(c: dict) -> str:
    return (f"Cases {c['primary']} primary ({c['primary_live']} live on {c['neurons']['primary']} neurons) and {c['fresh']} fresh ({c['fresh_live']} live on "
            f"{c['neurons']['fresh']} neurons) at their birth; K reads {c['K_reads']} ({c['K_per_case'][0]}-{c['K_per_case'][-1]} per case); K dropped (born "
            f"later) {c['K_dropped']}, SPEC10 cases dropped {c['cases_dropped']}; births {', '.join(map(str, c['births']))} over {', '.join(c['loads'])}; sets scanned "
            f"{c['sets_scanned']}; forwards {c['forwards']}, tokens {c['tokens_forwarded']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep = r["gates"], r["rules"], r["reported"]
    mode = r["inputs"]["failing_input_mode"]
    nr = lambda n: R[n]["verdict"] == "not read"
    rv = lambda n: "not read (gates failed: " + ", ".join(R[n]["gates_failed"]) + ")" if nr(n) else R[n]["verdict"]
    rd = lambda n, s: "not read" if nr(n) else (f"median d {iv(R[n])} over {R[n]['n_cases']} live cases on {R[n]['n_neurons']} neurons; I_O {iv(rep[s]['I_O'])}, "
                                                 f"I_K {iv(rep[s]['I_K'])}; read on K with own fall >= 0.25 only: {iv(rep[s]['strong_K_reading'])}")
    gh = rep["gpu_hours"]["job_wall_hours"]
    obs = {"Y1": (rd("Y1", "primary"), rv("Y1")), "Y1f": (rd("Y1f", "fresh"), rv("Y1f")),
           "gates": (f"{sum(x['ok'] for x in g.values())} of {len(g)} pass", "all pass" if all(x["ok"] for x in g.values()) else "FAIL: " + ", ".join(k for k, x in g.items() if not x["ok"])),
           "GPU hours": (f3(gh) + " h job wall time over the loads" if gh is not None else "not in the bank", r["predictions"][-1]["outcome"])}
    L = [count_line(r["count"]), "", f"# SPEC11 SHAREDBIRTH verdict: §10 grid and §7 predictions{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons (the pole without its sign), "
         "2,000 draws, seed 0, pooled over the loads. Falls at the case's birth checkpoint t_b(J): the mean over contexts with a_P > 0 of 1 - a_P(ablated)/"
         "a_P(clean), mean replacement, free scale, that checkpoint's B_t excluded. I_O = Δ(D'(O*); J)/Δ(D'(J); J); I_K = the mean over the case's K that exist "
         "at t_b(J) of Δ(D'(K); J)/Δ(D'(J); J); d = I_O - I_K; live = SPEC4's live flags at birth and not cancelled at t_b(J).", "",
         "| rule | reading | outcome |", "|---|---|---|"]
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
    for f in (("listed; live; cancelled at the birth load; neurons", lambda x: f"{x['n_listed']}; {x['n_live']}; {x['n_cancelled']}; {x['n_neurons']}"),
              ("I_O", lambda x: iv(x["I_O"])),
              (f"SPEC4's per-case I at birth, same cases (SPEC4's R1c: {f3(rep['R1c_value'])}); median per-case abs difference to I_O",
               lambda x: f"{iv(x['spec4']['I'])}; {f3(x['spec4']['abs_diff_median'])}"),
              ("I_K", lambda x: iv(x["I_K"])),
              ("share with I_O > I_K", lambda x: iv(x["share_I_O_gt_I_K"])),
              ("K's own fall Δ(D'(K); K), per case; per K; K under 0.25", lambda x: f"{iv(x['K_own_fall'])}; {f3(x['K_own_fall_per_K'])}; {x['n_K_under_0.25']}"),
              ("d read on K with own fall >= 0.25 only (cases; K)", lambda x: f"{iv(x['strong_K_reading'])} ({x['strong_K_reading']['n_cases']}; {x['strong_K_reading']['n_K']})"),
              ("reverse fall Δ(D'(J); K); its ratio to K's own fall", lambda x: f"{iv(x['reverse_fall'])}; {iv(x['reverse_ratio'])}"),
              ("d over sibling K only (cases; K)", lambda x: f"{iv(x['sibling'])} ({x['sibling']['n_cases']}; {x['sibling']['n_K']})"),
              ("d over non-sibling K only (cases; K)", lambda x: f"{iv(x['non_sibling'])} ({x['non_sibling']['n_cases']}; {x['non_sibling']['n_K']})"),
              ("overlap D'(K) with D'(O*): sibling K; non-sibling K", lambda x: f"{f3(x['overlap']['K_O_sibling'])}; {f3(x['overlap']['K_O_non_sibling'])}"),
              ("overlap D'(K) with D'(J): sibling K; non-sibling K", lambda x: f"{f3(x['overlap']['K_J_sibling'])}; {f3(x['overlap']['K_J_non_sibling'])}"),
              ("overlap D'(J) with D'(O*)", lambda x: f3(x["overlap"]["J_O"])),
              ("pole's mean clean a_P on K's contexts; on J's", lambda x: f"{f3(x['a_P_mean']['on_K'])}; {f3(x['a_P_mean']['on_J'])}"),
              ("cross_K, median over every K read", lambda x: f"{f3(x['cross_K_per_K_median'])} ({x['n_K_reads']} reads)"),
              ("d over every listed case (no cancel rule)", lambda x: iv(x["d_all_listed"])),
              ("median falls own', cross_O, random', identity", lambda x: ", ".join(f3(x["falls_median"][k]) for k in ("own", "crossO", "random", "identity")))):
        L.append(q(f))
    L += ["", f"Pooled over both sets: d {iv(rep['pooled']['d'])}, K's own fall {iv(rep['pooled']['K_own_fall'])} ({rep['pooled']['n_live']} live cases).", "",
          "| load | primary listed (live) | fresh listed (live) | K reads |", "|---|---|---|---|"]
    for t, b in rep["births_by_load"].items():
        L.append(f"| {t} | {b['primary']} ({b['primary_live']}) | {b['fresh']} ({b['fresh_live']}) | {b['K_reads']} |")
    L += ["", f"K dropped as born after t_b(J): {rep['dropped']['K']}; SPEC10 cases left with no K: {len(rep['dropped']['cases'])}.",
          f"Largest |a_before| difference between two arms read on the same contexts: {rep['a_before_max_abs_diff_same_contexts']:.3g}.",
          "", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    js = lambda x: json.dumps(x) if isinstance(x, dict) else x
    for name, x in g.items():
        L.append(f"| {name} | {js(x['value'])} | {x['failing_input']['input']}: {js(x['failing_input']['value'])} | {js(x['identity']['value'])} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
