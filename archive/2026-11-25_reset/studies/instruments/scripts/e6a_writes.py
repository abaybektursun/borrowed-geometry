"""INSTRUMENTS E6a: the always-on units' writes, count-matched (studies/instruments/SPEC_instruments.md, section "E6", part E6a). Offline, on E5's
T5 bank and the pairs' member lists; NumPy (and matplotlib for the figure). No model, no forward.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/e6a_writes.py \
        [--banks <the results/ dir holding e5/1/t5/t5, e5/1/t12/e5/pairs, e1b/1/<mk>/e1b/<mk>/pairs>] [--out studies/instruments/results/e6]
    failing inputs, each must make its gate fail: --failing-input recompute_next_layer | positive_control_halved

Items. The high-background members of the side-J unexcluded cross sets that E5's T5 banked (t5/<mk>.npz: members, ā, ||d_k||, s and the residual
rms at 200 positions, the write): Olmo-3 34 (E1's 56 pairs, member lists from E5's t12 pair npz `set_members_*`), gemma-3-4b-pt 189 and
Qwen3-4B-Base 61 (E1b's 56 pairs, `set_J_members_*`).
The write in consistent units (erratum E5-b; READ_e5 items 12 to 14): w_k(x) = ||ā_k d_k|| s_l(x) / ||h_l(x)||, the write vector's length over the
residual vector's length at the member's layer and position, both L2 norms. T5 banked |ā_k| ||d_k|| s_l(x) / rms(h_l(x)) with rms = ||h|| / sqrt(d),
so w_k(x) = write / sqrt(d), d the model's hidden size (from the items files). Per member the median over the 200 positions.
Measurements (Olmo = o7 against X in {g4, q4b}):
  (i)   per member, count-matched: median of Olmo's 34 over the median of X's top 34 by write; the ratio of medians with a bootstrap over members
        (each draw resamples Olmo's members and X's members independently with replacement and takes X's top 34 of the resample; 2,000 draws,
        seed 0; percentiles 2.5, 97.5). Reported beside it: the unmatched ratio (all of X's members).
  (ii)  per pair, count-matched: S_k = the sum of the k largest member writes of the pair's cross set, k = 1, 2, 3, over pairs with at least k
        members; the ratio of Olmo's median S_k to X's, bootstrap over pairs (each model's pairs resampled independently; 2,000 draws, seed 0).
        Reported: the sum over all members (unmatched).
Readings (three-way, the spec's lines): the interval's lower end above 1.5 -> "Olmo's units write more"; the upper end below 1.2 -> "they do
not"; otherwise "not separated". The headline reading is (i) per X; (ii) is read with the same lines and reported. Prediction: not separated.
Gates (each with its failing input):
  recompute          per model |ā| ||d|| s / rms recomputed from the banked factors equals the banked write to 1e-5 relative. Failing input
                     recompute_next_layer: the rms of the next layer (l + 1, the last layer kept) in place of the member's layer's.
  positive_control   the same bootstrap on X's members scaled so the matched ratio's point is 2.0 (a planted 2x) reads "Olmo's units write more"
                     for both X in (i), and a planted 1.0 (the identity pair) has its point at 1.0; the planted value's interval is the measured
                     interval times 2.0 over the measured point, so the control says whether these spreads can read a true 2x. Failing input
                     positive_control_halved: a planted 1.0 in place of 2.0 must not read "write more".
A failed gate cancels the readings (exit 4); a failing input that does not fail exits 1; an incomplete bank exits 5 with nothing written.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
BANKS = REPO / "studies/instruments/results"
MODELS = ("o7", "g4", "q4b")
OTHERS = ("g4", "q4b")
NAMES = {"o7": "Olmo-3-7B (T_15)", "g4": "gemma-3-4b-pt", "q4b": "Qwen3-4B-Base"}
N_BOOT, SEED = 2000, 0
HI, LO = 1.5, 1.2
KS = (1, 2, 3)
PLANT = 2.0
TOL = 1e-5
WORDS = ("Olmo's units write more", "they do not", "not separated")
PRED = "not separated (the read found 1.12 count-matched and 2.0 per set)"
FAILING = {"recompute_next_layer": "recompute", "positive_control_halved": "positive_control"}


def paths(banks: pathlib.Path) -> dict:
    return {"t5": banks / "e5/1/t5/t5", "pairs": {"o7": banks / "e5/1/t12/e5/pairs", "g4": banks / "e1b/1/g4/e1b/g4/pairs", "q4b": banks / "e1b/1/q4b/e1b/q4b/pairs"},
            "member_key": {"o7": "set_members", "g4": "set_J_members", "q4b": "set_J_members"}}


def hidden_sizes() -> dict:
    e5 = json.loads((REPO / "studies/instruments/inputs/e5_items.json").read_text())
    e1b = json.loads((REPO / "studies/instruments/inputs/e1b_items.json").read_text())
    return {"o7": int(e5["models"]["o7"]["hidden"]), **{mk: int(e1b["models"][mk]["hidden"]) for mk in OTHERS}}


def check_complete(P: dict) -> list:
    miss = [f"t5: {P['t5'] / f'{mk}.npz'}" for mk in MODELS if not (P["t5"] / f"{mk}.npz").exists()]
    for mk in MODELS:
        n = len(list(P["pairs"][mk].glob("*.npz"))) if P["pairs"][mk].exists() else 0
        if n != 56:
            miss.append(f"pairs {mk}: {n} npz in {P['pairs'][mk]}, not 56")
    return miss


# ------------------------------------------------------------------------------------------ the writes
def load_model(P: dict, mk: str, d: int, fi: str | None) -> dict:
    """Per member the median over positions of w = write / sqrt(d); the recompute gate's value and its failing input's."""
    z = np.load(P["t5"] / f"{mk}.npz")
    L = z["members_layer"].astype(int)
    ab, dn = np.abs(z["abar"].astype(np.float64)), z["dnorm"].astype(np.float64)
    s, r = z["s"].astype(np.float64), z["rms"].astype(np.float64)
    write = z["write"].astype(np.float64)
    re = ab[None] * dn[None] * s[:, L] / r[:, L]
    nxt = np.minimum(L + 1, r.shape[1] - 1)
    re_bad = ab[None] * dn[None] * s[:, L] / r[:, nxt]
    err = float(np.abs(re - write).max() / np.abs(write).max())
    err_bad = float(np.abs(re_bad - write).max() / np.abs(write).max())
    w = np.median((re_bad if fi == "recompute_next_layer" else write) / np.sqrt(d), 0)
    return {"w": w, "keys": {(int(l), int(k)): j for j, (l, k) in enumerate(zip(L, z["members_neuron"]))}, "layers": L, "d": d,
            "recompute": {"value": err, "failing_input": err_bad}}


def pair_members(P: dict, mk: str, keys: dict, w: np.ndarray) -> dict:
    """{pair: sorted descending member writes of the pair's side-J unexcluded cross set}; every member must be in the T5 bank."""
    out, k = {}, P["member_key"][mk]
    for f in sorted(P["pairs"][mk].glob("*.npz")):
        z = np.load(f)
        ms = [(int(l), int(n)) for l, n in zip(z[f"{k}_layer"], z[f"{k}_neuron"])]
        assert all(m in keys for m in ms), (mk, f.name, "a pair's member is not in the T5 bank")
        out[f.stem] = np.sort([w[keys[m]] for m in ms])[::-1]
    return out


# ------------------------------------------------------------------------------------------ statistics
def top_median(x: np.ndarray, n: int) -> float:
    return float(np.median(np.sort(x)[-n:]))


def boot_ratio(a: np.ndarray, b: np.ndarray, stat_a, stat_b, seed: int = SEED) -> dict:
    """stat_a(a) / stat_b(b) with a, b resampled independently with replacement; 2,000 draws; percentiles 2.5 and 97.5."""
    rng = np.random.default_rng(seed)
    pt = stat_a(a) / stat_b(b)
    d = np.array([stat_a(a[rng.integers(0, a.size, a.size)]) / stat_b(b[rng.integers(0, b.size, b.size)]) for _ in range(N_BOOT)])
    return {"value": float(pt), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "n_a": int(a.size), "n_b": int(b.size)}


def three_way(d: dict) -> str:
    if d["lo"] > HI:
        return WORDS[0]
    if d["hi"] < LO:
        return WORDS[1]
    return WORDS[2]


def planted(d: dict, value: float) -> dict:
    """The measured ratio's bootstrap with X's members scaled so the point is `value`: every draw scales by the same constant."""
    c = value / d["value"]
    return {"value": value, "lo": d["lo"] * c, "hi": d["hi"] * c}


def measure(W: dict, pairs: dict) -> dict:
    o = W["o7"]["w"]
    n = o.size
    out = {"per_member": {}, "per_pair": {}, "summary": {}}
    for mk in MODELS:
        w = W[mk]["w"]
        out["summary"][mk] = {"n_members": int(w.size), "median": float(np.median(w)), "p90": float(np.percentile(w, 90)), "max": float(w.max()),
                              f"top{n}_median": top_median(w, n), "n_pairs_with_members": sum(len(v) > 0 for v in pairs[mk].values()),
                              "member_layer_median": float(np.median(W[mk]["layers"])), "hidden": W[mk]["d"]}
    for X in OTHERS:
        x = W[X]["w"]
        assert x.size >= n, (X, x.size, n, "fewer members than Olmo's: the count match is not defined")
        m = boot_ratio(o, x, np.median, lambda v: top_median(v, n))
        out["per_member"][X] = {"matched": m, "unmatched": boot_ratio(o, x, np.median, np.median), "count": n}
        pp = {}
        for k in KS:
            a = np.array([v[:k].sum() for v in pairs["o7"].values() if len(v) >= k])
            b = np.array([v[:k].sum() for v in pairs[X].values() if len(v) >= k])
            pp[f"S{k}"] = boot_ratio(a, b, np.median, np.median)
        a = np.array([v.sum() for v in pairs["o7"].values() if len(v)])
        b = np.array([v.sum() for v in pairs[X].values() if len(v)])
        pp["S_all_unmatched"] = boot_ratio(a, b, np.median, np.median)
        out["per_pair"][X] = pp
    return out


def gates(W: dict, M: dict, fi: str | None) -> dict:
    g = {}
    v = {mk: W[mk]["recompute"]["value"] for mk in MODELS}
    vb = {mk: W[mk]["recompute"]["failing_input"] for mk in MODELS}
    fails = all(x > TOL for x in vb.values())
    g["recompute"] = {"value": vb if fi == "recompute_next_layer" else v, "pass": (not fails) if fi == "recompute_next_layer" else all(x <= TOL for x in v.values()),
                      "tol": TOL, "failing_input": {"input": "the rms of the next layer in place of the member's layer's", "value": vb}, "failing_input_failed": fails,
                      "identity": None, "rule": "max |recomputed - banked write| / max |banked write| <= 1e-5 per model"}
    pc = {X: planted(M["per_member"][X]["matched"], PLANT) for X in OTHERS}
    one = {X: planted(M["per_member"][X]["matched"], 1.0) for X in OTHERS}
    reads = {X: three_way(pc[X]) for X in OTHERS}
    reads1 = {X: three_way(one[X]) for X in OTHERS}
    fired = all(r == WORDS[0] for r in reads.values())
    halved_fires = any(r == WORDS[0] for r in reads1.values())
    use = fi == "positive_control_halved"
    g["positive_control"] = {"value": one if use else pc, "reading": reads1 if use else reads, "pass": halved_fires if use else fired,
                             "failing_input": {"input": "a planted 1.0 in place of 2.0", "value": one, "reading": reads1}, "failing_input_failed": not halved_fires,
                             "identity": {"value": {X: one[X]["value"] for X in OTHERS}, "reason": "the planted 1.0 (the identity pair) has its point at 1.0"},
                             "rule": "the matched ratio's bootstrap with X's members scaled to a planted 2.0 reads 'Olmo's units write more' for both X"}
    return g


def exit_code(G: dict, fi: str | None) -> tuple[int, str]:
    if fi:
        t = FAILING[fi]
        if G[t]["pass"]:
            return 1, f"FAILING_INPUT {fi}: gate {t} passed under its failing input: the gate cannot fail"
        return 4, f"FAILING_INPUT {fi}: gate {t} failed, as it must; readings cancelled"
    bad = [k for k, g in G.items() if g["failing_input_failed"] is False]
    if bad:
        return 1, f"a failing input did not fail: {bad}"
    failed = [k for k, g in G.items() if not g["pass"]]
    if failed:
        return 4, f"gates failed: {failed}; readings cancelled"
    return 0, "full read"


def iv(d: dict) -> str:
    return f"{d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


# ------------------------------------------------------------------------------------------ the figure
def figure(W: dict, M: dict, R: dict, out: pathlib.Path, dry: bool, cancelled: str | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
    import figures_e5 as F5  # style, point, hline, stamp and the palette, unchanged
    n = W["o7"]["w"].size
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.3})
    for x in (ax_a, ax_b):
        F5.style(x)
    rng = np.random.default_rng(0)
    for i, mk in enumerate(MODELS):
        w = np.sort(W[mk]["w"])
        top = np.zeros(w.size, bool)
        top[-n:] = True
        jit = rng.uniform(-0.18, 0.18, w.size)
        ax_a.scatter(i + jit[~top], w[~top], s=12, color=F5.GREY, edgecolor="none")
        ax_a.scatter(i + jit[top], w[top], s=16, color=F5.SERIES[i], edgecolor="white", linewidth=0.4)
        m = float(np.median(w[top]))
        ax_a.plot([i - 0.3, i + 0.3], [m, m], color=F5.INK, lw=1.6)
        ax_a.annotate(f"top-{n} median {m:.4f}", (i, m), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5, color=F5.INK2)
    ax_a.set_yscale("log")
    ax_a.set_xticks(range(3), [f"{NAMES[mk]}\nn {W[mk]['w'].size}" for mk in MODELS], fontsize=8)
    ax_a.set_ylabel("member write ||ā d|| s / ||h|| (median over 200 positions)", fontsize=8.5, color=F5.INK)
    ax_a.set_title(f"a  per-member writes; coloured: the top {n} by write (grey: the rest)", loc="left", fontsize=9.5, color=F5.INK)
    rows = []
    for X in OTHERS:
        rows.append((f"member\ntop {n}", M["per_member"][X]["matched"], True))
        for k in KS:
            rows.append((f"pair\nlargest {k}", M["per_pair"][X][f"S{k}"], False))
    for i, (lab, d, head) in enumerate(rows):
        F5.point(ax_b, i, d, F5.SERIES[0] if head else F5.INK2, ms=8 if head else 6)
        ax_b.annotate(f"{d['value']:.2f}", (i, d["hi"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=F5.INK2)
    for i, X in enumerate(OTHERS):
        pc = planted(M["per_member"][X]["matched"], PLANT)
        j = i * (1 + len(KS))
        ax_b.errorbar(j + 0.25, pc["value"], yerr=[[pc["value"] - pc["lo"]], [pc["hi"] - pc["value"]]], fmt="D", ms=5, color=F5.SERIES[1], elinewidth=1.2,
                      label="planted 2.0 (positive control)" if i == 0 else None)
    F5.hline(ax_b, HI, "1.5")
    F5.hline(ax_b, LO, "1.2")
    ax_b.axhline(1.0, color=F5.GREY, lw=0.8)
    ax_b.set_yscale("log")
    ax_b.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    for i, X in enumerate(OTHERS):
        ax_b.text(i * (1 + len(KS)) + len(KS) / 2, -0.17, f"Olmo / {NAMES[X]}", transform=ax_b.get_xaxis_transform(), ha="center", fontsize=8.5, color=F5.INK)
    ax_b.set_ylabel("ratio of medians, Olmo over the other model", fontsize=8.5, color=F5.INK)
    ax_b.set_title("b  count-matched ratios (2,000 bootstrap draws, seed 0); lines 1.5 and 1.2", loc="left", fontsize=9.5, color=F5.INK)
    ax_b.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax_b.text(0.0, -0.27, "readings (per member, the headline): " + "; ".join(f"{NAMES[X]}: {R[X]}" for X in OTHERS), transform=ax_b.transAxes, fontsize=8,
              color=F5.INK, wrap=True)
    if cancelled:
        F5.stamp(ax_b, cancelled)
    if dry:
        F5.stamp(ax_a, "DRY RUN: fabricated bank")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e6a.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------ main
def run(banks: pathlib.Path, out: pathlib.Path, fi: str | None, d: dict | None = None, dry: bool = False) -> int:
    P = paths(banks)
    miss = check_complete(P)
    if miss:
        print("E6A_BANK_INCOMPLETE: nothing is computed or written.", file=sys.stderr)
        for x in miss:
            print("  missing:", x, file=sys.stderr)
        return 5
    d = d or hidden_sizes()
    W = {mk: load_model(P, mk, d[mk], fi) for mk in MODELS}
    pairs = {mk: pair_members(P, mk, W[mk]["keys"], W[mk]["w"]) for mk in MODELS}
    M = measure(W, pairs)
    G = gates(W, M, fi)
    code, why = exit_code(G, fi)
    R = {X: three_way(M["per_member"][X]["matched"]) for X in OTHERS}
    Rp = {X: {f"S{k}": three_way(M["per_pair"][X][f"S{k}"]) for k in KS} for X in OTHERS}
    cancel = [k for k, g in G.items() if not g["pass"] or g["failing_input_failed"] is False]
    stamp = lambda r: f"cancelled: gates {cancel}" if (cancel or fi) else r
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {"inputs": {"banks": str(banks), "hidden": d, "n_boot": N_BOOT, "seed": SEED, "failing_input": fi, "git": git,
                      "spec": "studies/instruments/SPEC_instruments.md, section E6, part E6a"},
           "units": "w = ||ā_k d_k|| s_l(x) / ||h_l(x)|| (L2 over L2), the median over E5's 200 positions per member; = T5's write / sqrt(d)",
           "exit": code, "exit_reason": why, "gates": G, "lines": {"above": HI, "below": LO}, "prediction": PRED,
           "readings": {X: {"reading": stamp(R[X]), "reading_if_read": R[X], "ratio": M["per_member"][X]["matched"]} for X in OTHERS},
           "readings_per_pair_reported": {X: {k: stamp(v) for k, v in Rp[X].items()} for X in OTHERS}, "measured": M,
           "per_member_writes": {mk: {"w": W[mk]["w"].tolist(), "members": sorted(W[mk]["keys"], key=W[mk]["keys"].get)} for mk in MODELS}}
    out.mkdir(parents=True, exist_ok=True)
    name = f"failing_input_{fi}/e6a_writes.json" if fi else "e6a_writes.json"
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    if not fi:
        figure(W, M, {X: rec["readings"][X]["reading_if_read"] + (" (if read)" if code else "") for X in OTHERS}, out / "figures", dry,
               f"{why}: a planted 2.0 reads {iv(planted(M['per_member']['g4']['matched'], PLANT))} against gemma" if code else None)
    for k, g in G.items():
        print(f"GATE {k}: {g['value']} -> {'pass' if g['pass'] else 'FAIL'} (failing input: {g['failing_input']['input']} -> "
              f"{'fails' if g['failing_input_failed'] else 'DOES NOT FAIL'})")
    n = W["o7"]["w"].size
    for mk in MODELS:
        s = M["summary"][mk]
        print(f"REPORTED {mk}: n {s['n_members']} median {s['median']:.5f} p90 {s['p90']:.5f} max {s['max']:.5f} top-{n} median {s[f'top{n}_median']:.5f} "
              f"(d {s['hidden']})")
    for X in OTHERS:
        pm = M["per_member"][X]
        rr = rec["readings"][X]
        print(f"RULE E6a(i) Olmo / {X} top-{pm['count']} per member: {iv(pm['matched'])} lines 1.5 / 1.2 -> {rr['reading']}"
              + (f" (if read: {rr['reading_if_read']})" if rr["reading"] != rr["reading_if_read"] else ""))
        print(f"REPORTED E6a(i) Olmo / {X} unmatched: {iv(pm['unmatched'])}")
        for k in KS:
            d_ = M["per_pair"][X][f"S{k}"]
            print(f"REPORTED E6a(ii) Olmo / {X} per pair largest {k}: {iv(d_)} (pairs {d_['n_a']} / {d_['n_b']}) -> {rec['readings_per_pair_reported'][X][f'S{k}']}"
                  f" (if read: {Rp[X][f'S{k}']})")
        print(f"REPORTED E6a(ii) Olmo / {X} per pair all members (unmatched): {iv(M['per_pair'][X]['S_all_unmatched'])}")
        print(f"CONTROL planted 2.0 vs {X}: {iv(planted(pm['matched'], PLANT))} -> {three_way(planted(pm['matched'], PLANT))}; "
              f"planted 1.0: {iv(planted(pm['matched'], 1.0))} -> {three_way(planted(pm['matched'], 1.0))}")
    print(why)
    print(f"E6A exit {code}")
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", default=str(BANKS))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e6"))
    ap.add_argument("--hidden", default=None, help="o7,g4,q4b hidden sizes (the dry run's fabricated bank); default from the items files")
    ap.add_argument("--dry", action="store_true", help="stamp the figure DRY RUN")
    ap.add_argument("--failing-input", default=None, choices=sorted(FAILING))
    a = ap.parse_args()
    d = dict(zip(MODELS, (int(x) for x in a.hidden.split(",")))) if a.hidden else None
    sys.exit(run(pathlib.Path(a.banks), pathlib.Path(a.out), a.failing_input, d, a.dry))


if __name__ == "__main__":
    main()
