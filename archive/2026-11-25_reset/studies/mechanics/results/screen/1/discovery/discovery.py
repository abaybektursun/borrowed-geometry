"""MECHANICS screen run 1, discovery stage (SPEC §6). Exploratory: nothing here changes a rule's reading.

Reads the bank read-only: contexts/*.jsonl, families.json, exploratory_families.json, verdict_mechanics.json from the bank directory, and
signatures.npz, flagged.npz (untracked; read from the job worktree, sha256 checked against verdict_mechanics.json).
Writes discovery_stats.json, digest_<family>.txt (what the analyst read) and, with --render, the per-neuron blocks of DISCOVERY_mechanics.md
from notes.json.

Run: python3 -I discovery.py [--render]
"""
import collections, hashlib, json, pathlib, re, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BANK = HERE.parent
NPZ = pathlib.Path("/Users/abaybektursun/projects/interp_research-clean-neurons/studies/mechanics/results/screen/1")
HW = 2048
N_OPEN = 20
FAMS = ("induction", "position", "first", "token", "random")
SIGS = ("E", "E_early", "E_abl", "P", "T", "U", "R", "R_nat", "F", "w_norm", "wu_std_ratio", "wu_skew", "wu_kurtosis", "wu_mean")
FUNC = set("the of and to in a is that for it with as was on be by are this or at from an not have has but which you we they he she his her their "
           "its were will can all would there been one if more also when what who so do".split())
CODE_CH = set("{}[];=<>")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load():
    v = json.loads((BANK / "verdict_mechanics.json").read_text())
    for f in ("signatures.npz", "flagged.npz"):
        assert sha(NPZ / f) == v["files_sha256"][f], f
    for f in ("families.json",):
        assert sha(BANK / f) == v["files_sha256"][f], f
    S = dict(np.load(NPZ / "signatures.npz"))
    F = dict(np.load(NPZ / "flagged.npz"))
    fam = json.loads((BANK / "families.json").read_text())
    ex = json.loads((BANK / "exploratory_families.json").read_text())
    return v, S, F, fam, ex


def pole_id(L, k, sg):
    return f"L{L:02d}N{k}{sg}"


def rows_of(pid):
    return [json.loads(l) for l in (BANK / "contexts" / f"{pid}.jsonl").read_text().splitlines()]


def text_of(r):
    return r["before"] + r["token"] + r["after"]


def feats(r):
    t = text_of(r)
    letters = [c for c in t if c.isalpha()]
    nonascii = sum(ord(c) > 127 for c in letters) / max(1, len(letters))
    words = re.findall(r"[A-Za-z]+", t)
    func = sum(w.lower() in FUNC for w in words) / max(1, len(words))
    code = sum(c in CODE_CH for c in t) >= 3
    return {"repeat": bool(r["repeat"]), "linebreak_run": bool(re.search(r"\n[ \t]*\n", t)), "code_punct": code,
            "non_latin_or_accented": nonascii >= 0.2, "latin_low_function_words": (len(words) >= 10 and func < 0.03 and not code and nonascii < 0.2),
            "single_char_token": len(r["token"].strip()) <= 1, "whitespace_token": r["token"].strip() == ""}


def run_at_end(w):
    """Longest run of tokens ending at the last position t that also occurs ending at an earlier position j < t; (length, lag t - j).
    Length counts the marked token: length >= 3 is the bank's repeat flag (the 3-gram occurs earlier)."""
    w = np.asarray(w, np.int64)
    t = w.size - 1
    best, lag = 0, 0
    for j in np.flatnonzero(w[:t] == w[t])[::-1]:  # nearest first: ties keep the shortest lag
        n = 1
        while j - n >= 0 and w[t - n] == w[j - n]:
            n += 1
        if n > best:
            best, lag = n, int(t - j)
    return best, lag


def choose_pole(fam, L, k, S, F, fidx):
    if fam in ("induction", "random"):
        return "+"
    if fam == "position":
        b = S["bins_A"][L, k]
        return "+" if b[np.argmax(np.abs(b))] > 0 else "-"
    j = fidx[(L, k)]
    if fam == "first":
        return "+" if F["posmean_A"][j, :4].mean() > 0 else "-"
    if fam == "token":
        im, c = F["idmean"][j], F["id_count"]
        d = im - (im * c).sum() / c.sum()
        return "+" if d[np.argmax(np.abs(d))] > 0 else "-"
    raise ValueError(fam)


def esc(s):
    s = s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in s)  # other control and line-separator characters, shown escaped


def quote(r, n=120, after=24):
    a = esc(r["after"])[:after]
    tk = "⟦" + esc(r["token"]) + "⟧"
    b = esc(r["before"])
    room = n - len(tk) - len(a)
    b = b[-room:] if room > 0 else ""
    q = b + tk + a
    assert len(q) <= n, len(q)
    return q


def neuron_record(fam, L, k, S, F, fidx, idstr):
    sg = choose_pole(fam, L, k, S, F, fidx)
    pid = pole_id(L, k, sg)
    rows = rows_of(pid)
    assert len(rows) == 50, (pid, len(rows))
    fe = [feats(r) for r in rows]
    runs = [run_at_end(r["window_ids"]) for r in rows]
    assert all((n >= 3) == r["repeat"] for (n, _), r in zip(runs, rows)), pid  # the run measure agrees with the bank's flag
    sig = {s: float(S[s][L, k]) for s in SIGS}
    sig["E_abl_over_E"] = sig["E_abl"] / sig["E"] if sig["E"] > 0 else None
    rec = {"family": fam, "pole": pid, "layer": L, "neuron": k, "sign": sg, "sig": sig,
           "share": {key: float(np.mean([f[key] for f in fe])) for key in fe[0]},
           "n_docs": len({r["doc"] for r in rows}),
           "wpos": [int(r["tok"]) % HW for r in rows],
           "marked": collections.Counter(r["token"] for r in rows).most_common(5),
           "prev": collections.Counter(idstr.get(r["window_ids"][-2], f"id{r['window_ids'][-2]}") if len(r["window_ids"]) > 1 else "<start>"
                                       for r in rows).most_common(3),
           "runs": runs, "short_window": int(sum(len(r["window_ids"]) < 256 for r in rows))}
    if (L, k) in fidx:
        j = fidx[(L, k)]
        s = float(S["s"][L, k])
        pr = F["posmean_rep"][j] / s
        rec["mean_over_s"] = {"pass1": float(pr[:128].mean()), "pass2": float(pr[128:].mean()), "A": float((F["posmean_A"][j] / s).mean()),
                              "A_pos0_8": [float(x) for x in F["posmean_A"][j, :9] / s], "absA_pos0_8": [float(x) for x in F["posabs_A"][j, :9] / s]}
        if fam == "token":
            im, c = F["idmean"][j], F["id_count"]
            order = np.argsort(-im if sg == "+" else im)[:5]
            ids = F["narrow_ids"][order]
            rec["narrow_top_ids"] = [[int(i), idstr.get(int(i), f"id{int(i)}"), float(im[o] / s)] for i, o in zip(ids, order)]
            rec["marked_ids_in_narrow"] = float(np.mean([r["marked_id"] in set(F["narrow_ids"].tolist()) for r in rows]))
    return rec, rows


def digest(rec, rows):
    sg = rec["sig"]
    out = [f"== {rec['pole']} [{rec['family']}] E {sg['E']:.2f} early {sg['E_early']:.2f} abl/E "
           f"{(sg['E_abl_over_E'] if sg['E_abl_over_E'] is not None else float('nan')):.2f} P {sg['P']:.2f} T {sg['T']:.3f} U {sg['U']:.3f} "
           f"R {sg['R']:.2f} Rnat {sg['R_nat']:.2f} F {sg['F']:.2f} | wu_std {sg['wu_std_ratio']:.3f} skew {sg['wu_skew']:.2f} kurt {sg['wu_kurtosis']:.1f} "
           f"wnorm {sg['w_norm']:.2f}"]
    if "mean_over_s" in rec:
        m = rec["mean_over_s"]
        out.append(f"   mean a/s: pass1 {m['pass1']:.2f} pass2 {m['pass2']:.2f} A {m['A']:.2f}; A pos0-8 " + " ".join(f"{x:.2f}" for x in m["A_pos0_8"]))
    sh = rec["share"]
    w = np.array(rec["wpos"])
    lens = [n for n, _ in rec["runs"]]
    out.append(f"   docs {rec['n_docs']}/50 repeat {sh['repeat']:.2f} nl {sh['linebreak_run']:.2f} code {sh['code_punct']:.2f} nonlat {sh['non_latin_or_accented']:.2f} "
               f"lowfunc {sh['latin_low_function_words']:.2f} 1ch {sh['single_char_token']:.2f} ws {sh['whitespace_token']:.2f} | wpos med {int(np.median(w))} "
               f"<16 {np.mean(w < 16):.2f} <256 {np.mean(w < 256):.2f} | run med {np.median(lens):.0f} max {max(lens)} short_win {rec['short_window']}")
    out.append(f"   marked {rec['marked']} prev {rec['prev']}")
    if "narrow_top_ids" in rec:
        out.append(f"   narrow top ids {rec['narrow_top_ids']} marked-in-narrow {rec['marked_ids_in_narrow']:.2f}")
    for i in (0, 1, 2, 3, 4, 5, 12, 20, 30, 40, 49):
        r = rows[i]
        out.append(f"   r{i:02d} w{int(r['tok']) % HW:4d} run{rec['runs'][i][0]:3d} lag{rec['runs'][i][1]:4d} a{r['a']:+.2f} | {quote(r, 110, 20)}")
    return "\n".join(out)


def family_shares(fam, cells, S, F, fidx):
    acc = collections.defaultdict(list)
    tokc = collections.Counter()
    for L, k in cells:
        sg = choose_pole(fam, L, k, S, F, fidx)
        rows = rows_of(pole_id(L, k, sg))
        for r in rows:
            for key, val in feats(r).items():
                acc[key].append(val)
            acc["wpos_lt16"].append(int(r["tok"]) % HW < 16)
            w = r["window_ids"]
            acc["token_seen_earlier"].append(w[-1] in w[:-1])
            acc["template_slot"].append(len(w) >= 3 and not r["repeat"] and any(w[j] == w[-3] and w[j + 1] == w[-2] for j in range(len(w) - 3)))
            tokc[r["token"]] += 1
    return {key: float(np.mean(v)) for key, v in acc.items()} | {"n_contexts": len(acc["repeat"])}, tokc.most_common(15)


def main(render):
    v, S, F, fam, ex = load()
    fidx = {(int(L), int(k)): j for j, (L, k) in enumerate(zip(F["layer"], F["neuron"]))}
    idstr = {}
    for p in sorted((BANK / "contexts").glob("*.jsonl")):
        for l in p.read_text().splitlines():
            r = json.loads(l)
            idstr.setdefault(r["marked_id"], r["token"])
    lists = {"induction": fam["families"]["induction"], "position": fam["families"]["position"], "first": fam["families"]["first"],
             "token": ex["token_detector_top300_by_T"]}
    rnd = fam["families"]["random"]
    pick = np.random.default_rng(0).choice(len(rnd), N_OPEN, replace=False)
    opened = {f: [tuple(c) for c in lists[f][:N_OPEN]] for f in lists} | {"random": [tuple(rnd[i]) for i in pick]}
    full = {f: [tuple(c) for c in lists[f]] for f in lists} | {"random": [tuple(c) for c in rnd]}
    stats = {"note": "exploratory (SPEC §6); nothing here changes a rule's reading", "npz_dir": str(NPZ),
             "npz_sha256": {f: v["files_sha256"][f] for f in ("signatures.npz", "flagged.npz")}, "id_strings_known": len(idstr),
             "pole_rule": {"induction": "+ (E > 0 by construction; R3's pole)", "random": "+ (R3's pole); 20 drawn by default_rng(0).choice(300, 20, replace=False)",
                           "position": "sign of the 8-bin mean on set A with the largest |value|", "first": "sign of the mean a over positions 0-3 on set A",
                           "token": "sign of the narrow-set id mean deviating most from the count-weighted mean"},
             "definitions": {"linebreak_run": "two newlines with only spaces or tabs between, anywhere in the 64-before/16-after text",
                             "code_punct": "at least 3 characters from { } [ ] ; = < > in the text",
                             "non_latin_or_accented": "at least 20% of the text's letters are non-ASCII",
                             "latin_low_function_words": "at least 10 ASCII words, under 3% of them in a 50-word English function-word list, not code_punct, under 20% non-ASCII",
                             "single_char_token": "the marked token stripped of whitespace has at most 1 character",
                             "run": "longest token run ending at the marked token that also ends at an earlier window position (length counts the marked token; lag = distance between the two ends); length >= 3 equals the bank's repeat flag (asserted)"},
             "families": {}}
    digests = {}
    for f in FAMS:
        recs, dig = [], []
        for L, k in opened[f]:
            rec, rows = neuron_record(f, L, k, S, F, fidx, idstr)
            recs.append(rec)
            dig.append(digest(rec, rows))
        digests[f] = dig
        sh300, tok300 = family_shares(f, full[f], S, F, fidx)
        runs = [x for rec in recs for x in rec["runs"]]
        lens = np.array([n for n, _ in runs])
        lags = np.array([g for n, g in runs if n >= 3])
        rl = np.array([n for n, _ in runs if n >= 3])
        layers = [L for L, _ in full[f]]
        stats["families"][f] = {
            "opened": [list(c) for c in opened[f]], "opened_poles": [r["pole"] for r in recs],
            "share_opened": {key: float(np.mean([r["share"][key] for r in recs])) for key in recs[0]["share"]},
            "share_300": sh300, "marked_top15_300": tok300,
            "marked_top10_opened": collections.Counter(t for r in recs for t, c in r["marked"] for _ in range(c)).most_common(10),
            "layer_hist_300": np.bincount(layers, minlength=32).tolist(),
            "run_opened": {"median_len_all": float(np.median(lens)), "share_len_ge3": float(np.mean(lens >= 3)), "share_len_ge8": float(np.mean(lens >= 8)),
                           "n_ge3": int(lens.size and (lens >= 3).sum()),
                           "median_lag_ge3": float(np.median(lags)) if lags.size else None, "q25_q75_lag_ge3": [float(np.percentile(lags, 25)), float(np.percentile(lags, 75))] if lags.size else None,
                           "median_len_ge3": float(np.median(rl)) if rl.size else None, "q25_q75_len_ge3": [float(np.percentile(rl, 25)), float(np.percentile(rl, 75))] if rl.size else None},
            "wpos_opened": {"median": float(np.median([w for r in recs for w in r["wpos"]])), "share_lt16": float(np.mean([w < 16 for r in recs for w in r["wpos"]])),
                            "share_lt256": float(np.mean([w < 256 for r in recs for w in r["wpos"]]))},
            "neurons": recs}
        (HERE / f"digest_{f}.txt").write_text("\n".join(dig) + "\n")
    # induction: the sign of the activation on random text, pass 1 against pass 2 (300 members, units of s)
    ind = [fidx[tuple(c)] for c in full["induction"]]
    s_ind = np.array([S["s"][L, k] for L, k in full["induction"]])
    p1 = F["posmean_rep"][ind, :128].mean(1) / s_ind
    p2 = F["posmean_rep"][ind, 128:].mean(1) / s_ind
    stats["induction_sign"] = {"n": len(ind), "share_pass1_negative": float(np.mean(p1 < 0)), "share_pass2_positive": float(np.mean(p2 > 0)),
                               "share_neg_to_less_neg": float(np.mean((p1 < 0) & (p2 < 0))), "share_crosses_zero": float(np.mean((p1 < 0) & (p2 > 0))),
                               "share_pos_to_more_pos": float(np.mean((p1 >= 0) & (p2 > p1))),
                               "median_pass1": float(np.median(p1)), "median_pass2": float(np.median(p2)),
                               "median_R": float(np.median([S["R"][L, k] for L, k in full["induction"]])),
                               "median_R_random_family": float(np.median([S["R"][L, k] for L, k in full["random"]])),
                               "median_Rnat": float(np.median([S["R_nat"][L, k] for L, k in full["induction"]])),
                               "median_Rnat_random_family": float(np.median([S["R_nat"][L, k] for L, k in full["random"]])),
                               "share_R_gt_1": float(np.mean([S["R"][L, k] > 1 for L, k in full["induction"]]))}
    # induction: late-layer members against the random family on the weight side (entropy-neuron signature: low wu_std_ratio, high w_norm)
    late = [(L, k) for L, k in full["induction"] if L >= 28]
    late_r = [(L, k) for L, k in full["random"] if L >= 28]
    allv = S["valid"]
    stats["induction_late_weight"] = {"n_late_induction": len(late), "n_late_random": len(late_r),
                                      **{f"{q}_{g}": float(np.median([S[q][L, k] for L, k in cells])) for q in ("wu_std_ratio", "w_norm", "wu_kurtosis", "wu_skew")
                                         for g, cells in (("late_induction", late), ("late_random", late_r))},
                                      **{f"{q}_layers28_31_all": float(np.median(S[q][28:][allv[28:]])) for q in ("wu_std_ratio", "w_norm", "wu_kurtosis", "wu_skew")}}
    # first-positions family: profile over positions 0..8 (set A), 10 top neurons, units of s, signed and absolute
    prof = []
    for L, k in full["first"][:10]:
        j = fidx[(L, k)]
        s = float(S["s"][L, k])
        absA = F["posabs_A"][j] / s
        sgn = F["posmean_A"][j] / s
        rest = float(absA[4:].mean())
        prof.append({"cell": [L, k], "F": float(S["F"][L, k]), "abs_0_8": [round(float(x), 3) for x in absA[:9]], "signed_0_8": [round(float(x), 3) for x in sgn[:9]],
                     "abs_mean_4_255": round(rest, 3), "abs0_over_abs1": float(absA[0] / absA[1]), "abs1_over_rest": float(absA[1] / rest), "abs3_over_rest": float(absA[3] / rest)})
    stats["first_profile"] = prof
    fl = [fidx[tuple(c)] for c in full["first"]]
    s_fl = np.array([S["s"][L, k] for L, k in full["first"]])
    absA = F["posabs_A"][fl] / s_fl[:, None]
    rest = absA[:, 4:].mean(1)
    peak = absA[:, :4].max(1)
    half = np.array([int(np.argmax(a[np.argmax(a[:4]):] <= 0.5 * pk)) + int(np.argmax(a[:4])) for a, pk in zip(absA, peak)])  # first position after the peak at or below half of it
    stats["first_profile_300"] = {"median_abs0_over_rest": float(np.median(absA[:, 0] / rest)), "median_abs1_over_rest": float(np.median(absA[:, 1] / rest)),
                                  "median_abs2_over_rest": float(np.median(absA[:, 2] / rest)), "median_abs3_over_rest": float(np.median(absA[:, 3] / rest)),
                                  "median_abs4_over_rest": float(np.median(absA[:, 4] / rest)), "median_abs8_over_rest": float(np.median(absA[:, 8] / rest)),
                                  "median_abs16_over_rest": float(np.median(absA[:, 16] / rest)), "median_abs32_over_rest": float(np.median(absA[:, 32] / rest)),
                                  "median_half_position": float(np.median(half)), "q10_q90_half_position": [float(np.percentile(half, 10)), float(np.percentile(half, 90))],
                                  "share_pos0_spike (abs1 < 0.5 abs0)": float(np.mean(absA[:, 1] < 0.5 * absA[:, 0])),
                                  "share_plateau (half position >= 16)": float(np.mean(half >= 16)),
                                  "share_decay (neither)": float(np.mean(~(absA[:, 1] < 0.5 * absA[:, 0]) & (half < 16))),
                                  "share_sign_flip_pos0_vs_rest": float(np.mean(np.sign(F["posmean_A"][fl, 0]) != np.sign(F["posmean_A"][fl, 4:].mean(1)))),
                                  "layer_hist_all_F_ge_3": (S["valid"] & (S["F"] >= 3)).sum(1).tolist()}
    # unexpected_x: signatures only, against the population and against a layer-matched draw
    v_ = S["valid"]
    ux = v_ & (S["R"] >= 0.3) & ~(S["E"] > 0.2) & ~(S["P"] > 0.2) & ~(S["U"] > 0.10) & ~(S["F"] >= 3) & ~(S["T"] >= 0.9)
    assert int(ux.sum()) == ex["counts"]["unexpected_x"] and ux.sum(1).tolist() == ex["unexpected_x_by_layer"]
    rng = np.random.default_rng(0)
    match = np.zeros_like(ux)
    for L in range(32):
        n = int(ux[L].sum())
        pool = np.flatnonzero(v_[L] & ~ux[L])
        match[L, rng.choice(pool, n, replace=False)] = True
    sm = S["bins_A"].mean(-1)  # signed mean a / s on set A
    derived = {"signed_mean_A": sm, "abs_signed_over_R": np.abs(sm) / S["R"], "R_over_Rnat": S["R"] / S["R_nat"]}
    qs = ("R", "R_nat", "R_over_Rnat", "signed_mean_A", "abs_signed_over_R", "T", "U", "P", "F", "E", "E_early", "exceed_nat", "s", "w_norm", "wu_std_ratio",
          "wu_kurtosis", "wu_skew", "wu_mean", "wu_std_ratio_eff", "wu_kurtosis_eff", "wu_skew_eff")
    def q3(x):
        return [round(float(np.percentile(x, p)), 4) for p in (10, 50, 90)]
    uxs = {"n": int(ux.sum()), "by_layer": ux.sum(1).tolist(), "percentiles": "10th, 50th, 90th", "quantities": {}}
    for q in qs:
        arr = derived[q] if q in derived else S[q]
        uxs["quantities"][q] = {"unexpected_x": q3(arr[ux]), "layer_matched": q3(arr[match]), "all": q3(arr[v_])}
    uxs["share_signed_same_sign_ge_0.9"] = {g: float(np.mean(derived["abs_signed_over_R"][m] >= 0.9)) for g, m in (("unexpected_x", ux), ("layer_matched", match), ("all", v_))}
    uxs["share_R_gt_Rnat"] = {g: float(np.mean(derived["R_over_Rnat"][m] > 1)) for g, m in (("unexpected_x", ux), ("layer_matched", match), ("all", v_))}
    uxs["share_R_ge_1"] = {g: float(np.mean(S["R"][m] >= 1)) for g, m in (("unexpected_x", ux), ("layer_matched", match), ("all", v_))}
    uxs["share_T_lt_0.5"] = {g: float(np.mean(S["T"][m] < 0.5)) for g, m in (("unexpected_x", ux), ("layer_matched", match), ("all", v_))}
    sgn = np.sign(sm)
    uxs["bins_A_times_sign_median_by_bin"] = {g: [round(float(np.median((S["bins_A"][..., b] * sgn)[m])), 4) for b in range(8)]
                                              for g, m in (("unexpected_x", ux), ("layer_matched", match))}
    uxs["bins_A_times_sign_first_over_last_median"] = {g: float(np.median(((S["bins_A"][..., 0] * sgn) / (S["bins_A"][..., 7] * sgn))[m])) for g, m in (("unexpected_x", ux), ("layer_matched", match))}
    uxs["share_E_lt_minus_0.1"] = {g: float(np.mean(S["E"][m] < -0.1)) for g, m in (("unexpected_x", ux), ("layer_matched", match), ("all", v_))}
    uxs["unexpected_x_in_token_detector_or_flagged"] = int(sum((int(L), int(k)) in fidx for L, k in zip(*np.nonzero(ux))))
    stats["unexpected_x"] = uxs
    # window start against document start, for contexts in the first 16 window positions (all 300 members, the family's pole)
    ws = {}
    for f in FAMS:
        n_w = n_d = 0
        for L, k in full[f]:
            for r in rows_of(pole_id(L, k, choose_pole(f, L, k, S, F, fidx))):
                if int(r["tok"]) % HW < 16:
                    n_w += 1
                    n_d += r["pos"] < 16
        ws[f] = {"n_wpos_lt16": n_w, "of_which_doc_pos_lt16": n_d}
    stats["window_start_vs_document_start"] = ws
    # gibberish-offset neurons: R against the other signatures over all valid neurons
    R, E = S["R"], S["E"]
    def cnt(m):
        return int((m & v_).sum())
    stats["negative_E"] = {"N_E_lt_-0.2": cnt(E < -0.2), "N_E_null_lt_-0.2": cnt(S["E_null"] < -0.2), "N_E_early_lt_-0.2": cnt(S["E_early"] < -0.2),
                           "N_E_early_null_lt_-0.2": cnt(S["E_early_null"] < -0.2), "layer_hist_E_lt_-0.2": (v_ & (E < -0.2)).sum(1).tolist(),
                           "median_R_E_lt_-0.2": float(np.median(R[v_ & (E < -0.2)])), "median_R_E_gt_0.2": float(np.median(R[v_ & (E > 0.2)])),
                           "share_R_ge_0.5_E_lt_-0.2": float(np.mean(R[v_ & (E < -0.2)] >= 0.5)), "share_R_ge_0.5_E_gt_0.2": float(np.mean(R[v_ & (E > 0.2)] >= 0.5))}
    xt = {}
    for lo in (0.5, 1.0):
        m = v_ & (R >= lo)
        xt[f"R_ge_{lo}"] = {"n": cnt(m), "share_E_gt_0.2": float(np.mean(E[m] > 0.2)), "share_E_lt_-0.2": float(np.mean(E[m] < -0.2)),
                            "share_P_gt_0.2": float(np.mean(S["P"][m] > 0.2)), "share_F_ge_3": float(np.mean(S["F"][m] >= 3)), "share_T_ge_0.9": float(np.mean(S["T"][m] >= 0.9)),
                            "share_unexpected_x": float(np.mean(ux[m])), "share_abs_signed_over_R_ge_0.9": float(np.mean(derived["abs_signed_over_R"][m] >= 0.9)),
                            "layer_hist": m.sum(1).tolist()}
    m = v_ & (S["P"] > 0.2)
    xt["P_gt_0.2"] = {"n": cnt(m), "share_R_ge_0.5": float(np.mean(R[m] >= 0.5)), "share_R_ge_1": float(np.mean(R[m] >= 1)),
                      "share_ramp (|bin0| < 0.5 median |bin1..7|)": float(np.mean(np.abs(S["bins_A"][m][:, 0]) < 0.5 * np.median(np.abs(S["bins_A"][m][:, 1:]), 1)))}
    stats["R_crosstab"] = xt
    # induction family: repeat rate (+ pole, 50 contexts) against R
    rr = np.array([np.mean([r["repeat"] for r in rows_of(pole_id(L, k, "+"))]) for L, k in full["induction"]])
    Ri = np.array([S["R"][L, k] for L, k in full["induction"]])
    def rank(x):
        return np.argsort(np.argsort(x)).astype(float)
    hi, lo_ = Ri >= 0.5, Ri < 0.3
    stats["induction_repeat_vs_R"] = {"n_R_ge_0.5": int(hi.sum()), "n_R_lt_0.3": int(lo_.sum()), "median_repeat_R_ge_0.5": float(np.median(rr[hi])),
                                      "median_repeat_R_lt_0.3": float(np.median(rr[lo_])), "mean_repeat_R_ge_0.5": float(rr[hi].mean()), "mean_repeat_R_lt_0.3": float(rr[lo_].mean()),
                                      "spearman_R_repeat": float(np.corrcoef(rank(Ri), rank(rr))[0, 1]),
                                      "share_pass1_lt_-0.5": float(np.mean(p1 < -0.5)), "median_pass2_given_pass1_lt_-0.5": float(np.median(p2[p1 < -0.5]))}
    rng3 = np.random.default_rng(0)
    diffs = [np.median(rng3.choice(rr[hi], hi.sum())) - np.median(rng3.choice(rr[lo_], lo_.sum())) for _ in range(2000)]
    stats["induction_repeat_vs_R"]["median_diff_R_ge_0.5_minus_R_lt_0.3_boot95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    # the random-token offset on the repeated set: second half (pass 2) over first half (pass 1), against the same halves of set A
    off = {}
    for lo in (0.5, 1.0):
        m = v_ & (R >= lo)
        rep = S["bins_rep"][m]
        A = S["bins_A"][m]
        r_rep = rep[:, 4:].mean(1) / rep[:, :4].mean(1)
        r_A = A[:, 4:].mean(1) / A[:, :4].mean(1)
        sgn_off = np.sign(A.mean(1))
        big = np.abs(E[m]) > 0.2
        off[f"R_ge_{lo}"] = {"n": int(m.sum()), "median_pass2_over_pass1_repeated": float(np.median(r_rep)), "median_second_over_first_half_A": float(np.median(r_A)),
                             "share_pass2_over_pass1_lt_0.5": float(np.mean(r_rep < 0.5)), "share_A_halves_ratio_lt_0.5": float(np.mean(r_A < 0.5)),
                             "n_absE_gt_0.2": int(big.sum()), "share_sign_E_opposite_offset_given_absE_gt_0.2": float(np.mean(np.sign(E[m][big]) == -sgn_off[big]))}
    stats["offset_on_repeat"] = off
    # banked neurons with E < -0.2: repeat rates of both poles against the random family
    neg = [(int(L), int(k)) for L, k in zip(F["layer"], F["neuron"]) if S["valid"][L, k] and S["E"][L, k] < -0.2]
    rp = {sg: np.array([np.mean([r["repeat"] for r in rows_of(pole_id(L, k, sg))]) for L, k in neg]) for sg in "+-"}
    rnd_rp = {sg: np.array([np.mean([r["repeat"] for r in rows_of(pole_id(L, k, sg))]) for L, k in full["random"]]) for sg in "+-"}
    stats["negative_E"]["banked"] = {"n": len(neg), "median_repeat_plus": float(np.median(rp["+"])), "median_repeat_minus": float(np.median(rp["-"])),
                                     "random_family_median_repeat_plus": float(np.median(rnd_rp["+"])), "random_family_median_repeat_minus": float(np.median(rnd_rp["-"])),
                                     "median_R": float(np.median([S["R"][L, k] for L, k in neg])),
                                     "families": collections.Counter(f for L, k in neg for f, mm in zip(F["families"], F["member"][fidx[(L, k)]]) if mm).most_common()}
    # first-positions family: absolute level at positions 0-3 (units of s) and R against all neurons of the same layers
    lvl = absA[:, :4].mean(1)
    lays = sorted({L for L, _ in full["first"]})
    lm = np.zeros_like(v_)
    rng2 = np.random.default_rng(1)
    for L in range(32):
        n = sum(1 for l, _ in full["first"] if l == L)
        if n:
            lm[L, rng2.choice(np.flatnonzero(v_[L]), n, replace=False)] = True
    stats["first_level"] = {"median_abs_0_3_over_s": float(np.median(lvl)), "share_abs_0_3_lt_0.05": float(np.mean(lvl < 0.05)), "share_abs_0_3_lt_0.1": float(np.mean(lvl < 0.1)),
                            "abs_0_3_top20": [round(float(x), 3) for x in lvl[:20]],
                            "median_R_first_family": float(np.median([S["R"][L, k] for L, k in full["first"]])), "median_R_layer_matched": float(np.median(S["R"][lm])),
                            "median_wu_kurtosis_first_family": float(np.median([S["wu_kurtosis"][L, k] for L, k in full["first"]])),
                            "median_wu_kurtosis_layer_matched": float(np.median(S["wu_kurtosis"][lm])),
                            "share_wu_kurtosis_gt_5_first_family": float(np.mean([S["wu_kurtosis"][L, k] > 5 for L, k in full["first"]])),
                            "share_wu_kurtosis_gt_5_layer_matched": float(np.mean(S["wu_kurtosis"][lm] > 5))}
    # token detectors: layers of all T >= 0.9, distinct marked strings per pole
    td = v_ & (S["T"] >= 0.9)
    dist = [len({r["token"] for r in rows_of(pole_id(L, k, choose_pole("token", L, k, S, F, fidx)))}) for L, k in full["token"]]
    distr = [len({r["token"] for r in rows_of(pole_id(L, k, "+"))}) for L, k in full["random"]]
    stats["token_detectors"] = {"n": cnt(td), "layer_hist": td.sum(1).tolist(), "median_distinct_marked_strings_300": float(np.median(dist)),
                                "median_distinct_marked_strings_top20": float(np.median(dist[:20])), "median_distinct_marked_strings_random_300": float(np.median(distr))}
    (HERE / "discovery_stats.json").write_text(json.dumps(stats, indent=1, default=str))
    if render:
        do_render(stats)
    for f in FAMS:
        st = stats["families"][f]
        print(f, "opened", json.dumps(st["share_opened"]), "\n  300", json.dumps(st["share_300"]), "\n  run", json.dumps(st["run_opened"]),
              "\n  wpos", json.dumps(st["wpos_opened"]), "\n  marked300", st["marked_top15_300"][:10])
    print("induction_sign", json.dumps(stats["induction_sign"]))
    print("induction_late_weight", json.dumps(stats["induction_late_weight"]))
    print("first_profile_300", json.dumps(stats["first_profile_300"]))
    for p in stats["first_profile"]:
        print("first", p["cell"], "F", round(p["F"], 1), "abs0-8", p["abs_0_8"], "rest", p["abs_mean_4_255"], "signed0-8", p["signed_0_8"])
    print("unexpected_x", json.dumps({k: v for k, v in uxs.items() if k != "quantities"}))
    print("window_start_vs_document_start", json.dumps(stats["window_start_vs_document_start"]))
    for key in ("negative_E", "R_crosstab", "induction_repeat_vs_R", "offset_on_repeat", "first_level", "token_detectors"):
        print(key, json.dumps(stats[key]))
    for q, d in uxs["quantities"].items():
        print("  ", q, d)


def label_crosstab(stats, notes):
    """The analyst's own label (unblinded): is the opened pole dominated by incoherent text? Against R and the sign of the random-text offset."""
    S = dict(np.load(NPZ / "signatures.npz"))
    groups = collections.defaultdict(lambda: [0, 0])
    fam = {}
    for f in FAMS:
        recs = stats["families"][f]["neurons"]
        fam[f] = [sum(notes[r["pole"]]["inc"] for r in recs), len(recs)]
        for r in recs:
            L, k = r["layer"], r["neuron"]
            R, off = float(S["R"][L, k]), float(S["bins_A"][L, k].mean())
            same = (off > 0) == (r["sign"] == "+")
            g = "R_lt_0.3" if R < 0.3 else ("R_0.3_to_0.5" if R < 0.5 else ("R_ge_0.5_pole_same_sign_as_offset" if same else "R_ge_0.5_pole_opposite_sign"))
            groups[g][0] += notes[r["pole"]]["inc"]
            groups[g][1] += 1
    return {"by_family_incoherent_of_n": fam, "by_R_group_incoherent_of_n": dict(groups),
            "note": "one analyst's label after reading 11 contexts per neuron, not blind to R; neurons opened in two families count twice"}


def do_render(stats):
    notes = json.loads((HERE / "notes.json").read_text())
    stats["incoherent_labels"] = label_crosstab(stats, notes)
    (HERE / "discovery_stats.json").write_text(json.dumps(stats, indent=1, default=str))
    print("incoherent_labels", json.dumps(stats["incoherent_labels"]))
    doc = HERE / "DISCOVERY_mechanics.md"
    text = doc.read_text()
    for f in FAMS:
        lines = []
        for rec in stats["families"][f]["neurons"]:
            pid = rec["pole"]
            n = notes[pid]
            rows = rows_of(pid)
            sg = rec["sig"]
            extra = f", E_early {sg['E_early']:.2f}, E_abl/E {sg['E_abl_over_E']:.2f}" if f == "induction" else ""
            sigtxt = (f"E {sg['E']:.2f}{extra}, P {sg['P']:.2f}, T {sg['T']:.3f}, U {sg['U']:.3f}, R {sg['R']:.2f}, R_nat {sg['R_nat']:.2f}, F {sg['F']:.1f}; "
                      f"repeat {rec['share']['repeat']:.2f}, {rec['n_docs']} documents")
            qs = "; ".join("``" + quote(rows[i]) + "``" for i in n["q"])
            lines.append(f"- **{pid}** (layer {rec['layer']}, pole {rec['sign']}; {sigtxt}). {n['common']} Ranks {', '.join(map(str, n['q']))}: {qs}")
        block = "\n".join(lines)
        a, b = f"<!-- neurons:{f} -->", f"<!-- /neurons:{f} -->"
        assert text.count(a) == 1 and text.count(b) == 1, f
        text = text[:text.index(a) + len(a)] + "\n" + block + "\n" + text[text.index(b):]
    doc.write_text(text)


if __name__ == "__main__":
    main("--render" in sys.argv[1:])
