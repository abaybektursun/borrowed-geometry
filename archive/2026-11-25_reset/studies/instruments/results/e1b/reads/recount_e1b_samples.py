"""Reader's check of E1b's 54 sample lines per model against the npz banks, values.npz, the items and the harvest bank (own code).
Writes recount_e1b_samples.json beside this file."""
import json
import pathlib

import numpy as np

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e1b/1")
HERE = pathlib.Path(__file__).resolve().parent
ITEMS = HERE.parents[2] / "inputs" / "e1b_items.json"
HV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1")
DRAWS = ("res0", "res1", "res2", "res3")


def fall(b, a):
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean())


def main():
    items = json.loads(ITEMS.read_text())
    out = {}
    for mk in ("g4", "q4b"):
        d = MAIN / mk
        vals = np.load(d / "values.npz")
        abar, med, draws = vals["abar"], vals["median"], vals["draws"]
        B = {(int(m[0]), int(m[1])) for m in json.loads((d / "high_background.json").read_text())["members"]}
        ctx_rows = {json.loads(l)["pole"]: json.loads(l) for l in (HV / mk / "1/out" / mk / "samples/contexts.jsonl").read_text().splitlines() if l.strip()}
        it = items["models"][mk]
        P = {p["unit"]: p for p in it["planted"]}
        S = {s["pole"]: s for s in it["singles"]}
        lines = [json.loads(l) for l in (d / "samples" / f"e1b_{mk}.jsonl").read_text().splitlines() if l.strip()]
        err = {"members": 0.0, "abar": 0.0, "written": 0.0, "a_before": 0.0, "a_after": 0.0, "fall": 0.0, "job_fall": 0.0}
        bad = {"set_mismatch": 0, "tok_mismatch": 0, "harvest_rank_mismatch": 0, "marked_token_mismatch": 0, "prompt_not_ending_in_token": 0}
        rel_bank, n_B_in_cross_u, sample_units, n = [], {}, set(), 0
        for x in lines:
            n += 1
            if x["kind"] == "pair":
                u = x["pair"]
                sample_units.add(u)
                z = np.load(d / "e1b" / mk / "pairs" / f"{u}.npz")
                key = f"set_J_{x['arm']}_{x['construction']}"
                arms = [str(a) for a in z["J_arms"]]
                vals_ = x["draws"]
                aft = [z["J_a_after"][arms.index(f"{x['arm']}_{x['construction']}__{w}")] for w in vals_]
                it_side = (P[u]["J_tok"], P[u]["J_rank"], P[u]["J_token"], P[u]["J_a_bank"])
                pole = f"L{P[u]['layer']:02d}N{P[u]['a']}+"
                if x["arm"] == "cross" and x["construction"] == "u" and x["value"] == "mean":
                    n_B_in_cross_u[u] = sum((int(l), int(k)) in B for l, k in zip(z["set_J_cross_u_layer"], z["set_J_cross_u_neuron"]))
            else:
                u = x["pole"]
                z = np.load(d / "e1b" / mk / "singles" / f"{u}.npz")
                key = f"set_J_{x['arm']}"
                arms = [str(a) for a in z["J_arms"]]
                vals_ = ["mean"]
                aft = [z["J_a_after"][arms.index(f"{x['arm']}__mean")]]
                it_side = (S[u]["J_tok"], S[u]["J_rank"], S[u]["J_token"], S[u]["J_a_bank"])
                pole = u
            mem = [(int(m[0]), int(m[1])) for m in x["members"]]
            npz_set = list(zip(z[f"{key}_layer"].tolist(), z[f"{key}_neuron"].tolist()))
            bad["set_mismatch"] += int(mem != npz_set)
            for m in x["members"]:
                l, k = int(m[0]), int(m[1])
                err["abar"] = max(err["abar"], abs(m[2] - float(abar[l, k])))
                want = [0.0 if w == "zero" else float(abar[l, k]) if w == "mean" else float(med[l, k]) if w == "median" else float(draws[DRAWS.index(w), l, k]) for w in vals_]
                got = m[3] if isinstance(m[3], list) else [m[3]]
                err["written"] = max(err["written"], max(abs(a - b) for a, b in zip(got, want)))
            b = z["J_a_before"].astype(np.float64)
            toks = z["J_tok"].tolist()
            bad["tok_mismatch"] += int([c["tok"] for c in x["contexts"]] != toks or toks != list(it_side[0])[:12])
            hv = {c["tok"]: c for c in ctx_rows[pole]["topk"]}
            for i, c in enumerate(x["contexts"]):
                err["a_before"] = max(err["a_before"], abs(c["a_before"] - b[i]))
                ca = c["a_after"] if isinstance(c["a_after"], list) else [c["a_after"]]
                cf = c["fall"] if isinstance(c["fall"], list) else [c["fall"]]
                for j, a in enumerate(aft):
                    err["a_after"] = max(err["a_after"], abs(ca[j] - float(a[i])))
                    err["fall"] = max(err["fall"], abs(cf[j] - (b[i] - float(a[i])) / b[i]))
                h = hv.get(c["tok"])
                bad["harvest_rank_mismatch"] += int(h is None or h["rank"] != it_side[1][i])
                bad["marked_token_mismatch"] += int(h is None or h["token"] != c["marked_token"] or c["marked_token"] != it_side[2][i])
                bad["prompt_not_ending_in_token"] += int(not c["prompt"].endswith(c["marked_token"]))
                if h is not None and x["kind"] == "single":
                    rel_bank.append(abs(b[i] - h["a"]) / abs(h["a"]))
            jf = x["job_fall"] if isinstance(x["job_fall"], list) else [x["job_fall"]]
            for j, a in enumerate(aft):
                err["job_fall"] = max(err["job_fall"], abs(jf[j] - fall(b, a.astype(np.float64))))
        out[mk] = {"n_lines": n, "max_abs_diff": err, "counts": bad, "sample_pairs": sorted(sample_units),
                   "sample_pair_layers": sorted({P[u]["layer"] for u in sample_units}), "B_members_in_sample_pairs_J_cross_u": n_B_in_cross_u,
                   "singles_a_before_vs_bank_rel_median": float(np.median(rel_bank)) if rel_bank else None,
                   "singles_a_before_vs_bank_rel_max": float(np.max(rel_bank)) if rel_bank else None}
    (HERE / "recount_e1b_samples.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
