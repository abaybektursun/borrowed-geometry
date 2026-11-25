"""INSTRUMENTS E1 items (studies/instruments/SPEC_instruments.md §3.2; amendment 6 of "Amendments before freeze 1"). Offline: JSON and npz only; no
model, no forward.

    <harvest venv python> studies/instruments/scripts/build_items_e1.py   # writes studies/instruments/inputs/e1_items.json and manifest_e1_<sha12>.json

Nothing new is drawn on Olmo. From SPEC4's inputs and bank:
  planted   the 56 planted pairs of studies/reuse/inputs/birth_items.json (unit, layer, tercile, a, b, lam, J_tok, O_tok: the same poles, contexts and
            12-context caps SPEC4 read), asserted to be the 56 units of verdict_birth.json pairs_T15; each carries SPEC4's T_15 I (excluded), I with
            shuffled labels and s.
  primary   the 150 primary cases of birth_items.json (job, pole, c, layer, neuron, sign, tercile, J_tok, O_tok, capped at 12 by rank as SPEC4 reads
            them), asserted to be the 150 jobs of verdict_birth.json cases.primary_T15; each carries SPEC4's T_15 own', cross', random' falls, I' and
            the cancel flag.
  fresh     empty (the parent job's background reads the key).
  known     birth_items.json's known block (the parent job's activation known number at T_15).
  known_numbers  the frozen targets of the E1 known-number gate (0.163, 0.065, 0.294, tolerance 0.02) beside the artifacts' exact values:
            before_nulls.json T15_full_side_unexcluded, verdict_birth.json reported.nulls.T15 and reported.I_prime.T15_primary.
  spec4_B_t SPEC4's T_15 high-background set (results/birth/1/t15/high_background.json), [layer, neuron] per member, so the job can report its own
            B_t's agreement.
  regime    amendment 6, classified before any forward from the grid bank's T_15 stats (grid/1/out/t15_step1413814/stats/layer_<L>.npz), for every
            member of SPEC4's T_15 B_t (3,412; the members that enter the pairs' cross sets are among them):
              the bank's field `density` (neurons_harvest.finalize_layer; manifest density_rule "every token in the bin holding 0.01*max_abs and
              above (bin resolution)") is per pole (neuron x sign): the count of tokens of that sign whose |a| lies in the bin holding 0.01 x the
              pole's top-1 |a| or above. It is a count, against the pole's top activation, not "the share of corpus tokens on which |a| exceeds a
              tenth of q999". So both are banked, and the regime uses the second:
              density_share = (tokens, both signs, in the bin holding q999 / 10 and above) / (tokens, both signs), where h = hist[k, 0] + hist[k, 1]
              (log10|a|, 400 bins over 1e-6..1e4, 40 per decade), q999 = the upper edge of the bin holding the ceil(0.999 n)-th smallest |a|
              (neurons_harvest.hist_quantile_edge's rule on h) and q999 / 10 is that edge 40 bins lower; sparse if density_share < 0.05, else dense.
            Banked per member: layer, neuron, ā (SPEC4's T_15 bank), density_share, q999 (both signs), the bank's density, q999 and n_pole_tokens per
            sign, the bank-rule share (density / n_pole_tokens per sign), the regime, and whether SPEC6's T_15 bank found it in a pair's side-1 cross set
            (results/generic/1/generic/t15/samples/members_alone.json).
Every input file is hashed into sources.
"""
import hashlib
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
HV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest")
GRID_T15 = HV / "bank/neurons/w3/grid/1/out/t15_step1413814"
BIRTH_ITEMS = REPO / "studies/reuse/inputs/birth_items.json"
VERDICT_BIRTH = REPO / "studies/reuse/results/birth/verdict_birth.json"
BEFORE_NULLS = REPO / "studies/reuse/results/birth/before_nulls.json"
HB_T15 = REPO / "studies/reuse/results/birth/1/t15/high_background.json"
SPEC6_MEMBERS = REPO / "studies/reuse/results/generic/1/generic/t15/samples/members_alone.json"
OUT = REPO / "studies/instruments/inputs"
CAP = 12
TARGETS = {"N_mean_unexcluded": 0.163, "N_mean_excluded": 0.065, "I_excluded_mean": 0.294}
KNOWN_TOL = 0.02
SPARSE_LINE = 0.05
BINS_PER_DECADE = 40


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    p = pathlib.Path(p)
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def q999_bin(h: np.ndarray) -> int:
    """The bin holding the ceil(0.999 n)-th smallest |a| (neurons_harvest.hist_quantile_edge's rule)."""
    n = int(h.sum())
    k = max(int(np.ceil(0.999 * n)), 1)
    return int(min((np.cumsum(h) < k).sum(), h.size - 1))


def regime_of(stats: dict, k: int, edges: np.ndarray) -> dict:
    h = stats["hist"][k].astype(np.int64).sum(0)
    n = int(h.sum())
    b = q999_bin(h)
    thr = max(b + 1 - BINS_PER_DECADE, 0)
    q999 = float(edges[b + 1])
    assert thr == 0 or abs(edges[thr] / (q999 / 10) - 1) < 1e-4, (k, edges[thr], q999)
    share = float(h[thr:].sum() / n)
    npt = stats["n_pole_tokens"][k].astype(np.int64)
    dens = stats["density"][k].astype(np.int64)
    return {"density_share": share, "q999": q999, "n_tokens": n, "bank_density": dens.tolist(), "bank_q999": stats["q999"][k].astype(float).tolist(),
            "bank_n_pole_tokens": npt.tolist(), "bank_density_share": (dens / np.maximum(npt, 1)).tolist(),
            "regime": "sparse" if share < SPARSE_LINE else "dense"}


def main():
    items = json.loads(BIRTH_ITEMS.read_text())
    vb = json.loads(VERDICT_BIRTH.read_text())
    bn = json.loads(BEFORE_NULLS.read_text())
    hb = json.loads(HB_T15.read_text())
    s6 = json.loads(SPEC6_MEMBERS.read_text())
    p15 = vb["pairs_T15"]
    assert {p["unit"] for p in items["planted"]} == set(p15) and len(p15) == 56, "the planted pairs are not SPEC4's 56 T_15 pairs"
    planted = []
    for p in items["planted"]:
        q = p15[p["unit"]]
        assert q["layer"] == p["layer"] and q["tercile"] == p["tercile"], p["unit"]
        planted.append({k: p[k] for k in ("unit", "layer", "tercile", "a", "b", "lam")} | {"J_tok": p["J_tok"][:CAP], "O_tok": p["O_tok"][:CAP],
                       "spec4": {"I_excluded": q["I_full"]["t15"], "I_shuffled": q["I_sh"]["t15"], "s": q["s"]["t15"]}})
    c15 = {c["job"]: c for c in vb["cases"]["primary_T15"]}
    assert {j["job"] for j in items["primary"]} == set(c15) and len(c15) == 150, "the primary cases are not SPEC4's 150 T_15 cases"
    primary = []
    for j in items["primary"]:
        c = c15[j["job"]]
        assert c["pole"] == j["pole"] and c["layer"] == j["layer"], j["job"]
        primary.append({k: j[k] for k in ("job", "pole", "c", "layer", "neuron", "sign", "tercile")} | {"J_tok": j["J_tok"][:CAP], "O_tok": j["O_tok"][:CAP],
                       "spec4": {"own": c["falls"]["own"]["mean"], "cross": c["falls"]["cross"]["mean"], "random": c["falls"]["random"]["mean"],
                                 "I": c["I"], "cancelled": c["cancelled"]}})
    seen = {(int(x[0]), int(x[1])) for v in s6.values() for x in v["members"]}
    edges = None
    by_layer = {}
    for l, k, _ in hb["members"]:
        by_layer.setdefault(int(l), []).append(int(k))
    members, stats_sha = [], {}
    for l in sorted(by_layer):
        path = GRID_T15 / "stats" / f"layer_{l:02d}.npz"
        z = np.load(path)
        stats = {f: z[f] for f in ("hist", "density", "q999", "n_pole_tokens")}
        e = z["hist_edges"].astype(np.float64)
        assert edges is None or np.array_equal(edges, e), "the layers' histogram edges differ"
        edges = e
        stats_sha[rel(path)] = sha256(path)
        for k in by_layer[l]:
            members.append({"layer": l, "neuron": k, **regime_of(stats, k, edges)})
    abar = {(int(l), int(k)): float(a) for l, k, a in hb["members"]}
    for m in members:
        m["abar"] = abar[(m["layer"], m["neuron"])]
        m["seen_spec6_cross_side1"] = (m["layer"], m["neuron"]) in seen
    assert len(members) == hb["count"] == 3412 and seen <= {(m["layer"], m["neuron"]) for m in members}, "SPEC6's members are not all in SPEC4's B_t"
    manifest = json.loads((GRID_T15 / "manifest.json").read_text())
    nulls = vb["reported"]["nulls"]["T15"]
    ip = vb["reported"]["I_prime"]["T15_primary"]
    out = {"planted": planted, "primary": primary, "fresh": [], "known": items["known"],
           "known_numbers": {"targets": TARGETS, "tol": KNOWN_TOL,
                             "exact": {"N_mean_unexcluded": bn["T15_full_side_unexcluded"]["value"], "N_mean_excluded": nulls["value"], "I_excluded_mean": ip["value"]},
                             "rule": "N: verdict2.planted_ref on the pairs' side-1 I = cross D(side 2) / own D(side 1), one load, terciles 1/3 each; I: median over the live cases"},
           "spec4_B_t": [[int(l), int(k)] for l, k, _ in hb["members"]],
           "regime": {"line": SPARSE_LINE, "members": members,
                      "rule": "density_share = tokens (both signs) in the bin holding q999/10 and above over all tokens, q999 of the merged |a| histogram; sparse if < 0.05",
                      "bank_density_rule": manifest["density_rule"], "grid": rel(GRID_T15), "grid_tokens_sha256": manifest["tokens_sha256"],
                      "n_tokens_scored": manifest["n_tokens_scored"]},
           "sources": {"grid": items["sources"]["grid"], "birth_items": rel(BIRTH_ITEMS), "birth_items_sha256": sha256(BIRTH_ITEMS),
                       "verdict_birth": rel(VERDICT_BIRTH), "verdict_birth_sha256": sha256(VERDICT_BIRTH), "before_nulls": rel(BEFORE_NULLS),
                       "before_nulls_sha256": sha256(BEFORE_NULLS), "high_background_t15": rel(HB_T15), "high_background_t15_sha256": sha256(HB_T15),
                       "spec6_members": rel(SPEC6_MEMBERS), "spec6_members_sha256": sha256(SPEC6_MEMBERS), "grid_stats_sha256": stats_sha,
                       "grid_manifest_sha256": sha256(GRID_T15 / "manifest.json")}}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "e1_items.json"
    p.write_text(json.dumps(out))
    sha = sha256(p)
    sp = [m for m in members if m["seen_spec6_cross_side1"]]
    counts = {"planted": len(planted), "primary": len(primary), "B_t": len(members), "B_t_sparse": sum(m["regime"] == "sparse" for m in members),
              "spec6_cross_members": len(sp), "spec6_cross_members_sparse": sum(m["regime"] == "sparse" for m in sp),
              "primary_J_contexts": sum(len(j["J_tok"]) for j in primary)}
    (OUT / f"manifest_e1_{sha[:12]}.json").write_text(json.dumps({"items": rel(p), "items_sha256": sha, "counts": counts, "sources": out["sources"]}, indent=1))
    print(f"E1_ITEMS {rel(p)} sha256 {sha}: {json.dumps(counts)}")
    print("  SPEC6 cross members (layer, neuron, density_share, regime):",
          [(m["layer"], m["neuron"], round(m["density_share"], 4), m["regime"]) for m in sorted(sp, key=lambda m: (m["layer"], m["neuron"]))])


if __name__ == "__main__":
    main()
