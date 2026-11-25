"""DRY RUN ONLY. A fabricated E3 bank in instruments_e3.py's format, to exercise driver_partition.py, verdict_e3.py and figures_e3.py without a GPU.
Never an input of the real verdict: the directory must sit under a `dryrun` directory and metrics.json carries "fabricated": true.

    uv run --no-project --with numpy python studies/instruments/scripts/dryrun_fabricate_e3.py --plant {input,token,none} --out studies/instruments/results/e3/dryrun/fab_<plant>

60 poles (30 at layers 1-3, 24 of them low-layer-bank poles; 30 at layers 4-31), 50 contexts each, C with 2 to 6 clusters (one pole with 1 cluster,
one with an echo cluster), C1 = C with 15% of labels redrawn, 400 upstream columns per pole of which 20 carry B_t flags on the deep poles. rng seed 0.
Known number: the 20 poles at positions 30-49 are the known cases; J = the first 12 ranks of the pole's largest C cluster; D'(J) = the top 50 of the
sum over J of the full fabricated A with every fabricated B_t column excluded (the exact read, so the job's overlap is 1); the job's reversed-order read
is the same on ranks 49 - J. The known cases draw nothing from the rng, so the banks are those of the earlier fabricator.
  input   A rows = the row's C cluster's sparse positive direction + noise; on deep poles the 20 B_t columns carry large values unrelated to C
          (|N(0, 10)| per row and column, so the unmasked V follows them); marked tokens drawn from 25 strings independently of C. Expected: R1 H_input holds, R2 holds, H_boring
          refuted, the masked D above the unmasked D on the deep poles.
  token   A rows noise; marked token = one string per C cluster (K = C). Expected: R1 H_token holds, R2 refuted.
  none    A rows noise; tokens independent. Expected: R1 not separated, H_boring not refuted.
"""
import argparse
import json
import pathlib

import numpy as np

W, N, N_COL, N_B, K_TOP = 11008, 50, 400, 20, 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", choices=("input", "token", "none"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    assert "dryrun" in out.parts, f"{out}: fabricated banks go under a dryrun directory only"
    (out / "bank" / "e3").mkdir(parents=True, exist_ok=True)
    (out / "bank" / "samples").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    layers = [int(x) for x in rng.integers(1, 4, 30)] + [int(x) for x in rng.integers(4, 32, 30)]
    pool = [f" w{i}" for i in range(25)]
    poles, samples, known, known_B = [], [], [], []
    for i, L in enumerate(layers):
        pole = f"L{L:02d}N{1000 + i}{'+-'[i % 2]}"
        k = 1 if i == 7 else int(rng.integers(2, 7))
        C = np.concatenate([np.arange(k), rng.integers(k, size=N - k)])
        rng.shuffle(C)
        C1 = np.where(rng.random(N) < 0.15, rng.integers(k, size=N), C)
        C1 = C if len(np.unique(C1)) < k else C1
        toks = [f" t{c}" for c in C] if a.plant == "token" else [pool[j] for j in rng.integers(len(pool), size=N)]
        cols = np.sort(rng.choice(L * W, N_COL, replace=False))
        Bcol = np.zeros(N_COL, bool)
        if L >= 4:
            Bcol[rng.choice(N_COL, N_B, replace=False)] = True
        X = np.abs(rng.normal(0, 0.3, (N, N_COL)))
        if a.plant == "input":
            dirs = np.zeros((k, N_COL))
            for j in range(k):
                dirs[j, rng.choice(np.flatnonzero(~Bcol), 40, replace=False)] = rng.uniform(1.0, 2.0, 40)
            X = X + dirs[C]
            X[:, Bcol] += np.abs(rng.normal(0, 10.0, (N, int(Bcol.sum()))))
        order = np.argsort(-X, axis=1, kind="stable")[:, :K_TOP]
        top_idx = cols[order]
        U = np.unique(top_idx)
        keep = np.searchsorted(cols, U)
        A_U = X[:, keep]
        scale = np.abs(A_U).max(1)
        top_A = np.take_along_axis(X, order, 1).astype(np.float32)
        top_a = rng.uniform(0.5, 2.0, top_A.shape).astype(np.float32)
        top_c = (top_A / top_a).astype(np.float32)
        clusters = lambda lab: [{"c": int(c), "name": f"fabricated {c}", "ranks": np.flatnonzero(lab == c).tolist(), "echo": bool(i == 11 and c == 0)} for c in np.unique(lab)]
        ctx = [{"rank": r, "tok": int(10_000 * i + r), "doc": int(i), "token_id": 0, "token_string": toks[r], "a_bank": 1.0} for r in range(N)]
        p = {"pole": pole, "layer": L, "neuron": 1000 + i, "sign": "+-"[i % 2], "band": "low" if L <= 3 else "deep", "sources": ["fabricated"],
             "cluster_bank": "lowlayer" if i < 24 else "w4", "C": clusters(C), "C1": clusters(C1), "contexts": ctx}
        poles.append(p)
        np.savez_compressed(out / "bank" / "e3" / f"{pole}.npz", t="T_15", pole=pole, layer=L, width=W, rank=np.arange(N), tok=np.asarray([c["tok"] for c in ctx]),
                            doc=np.full(N, i), token_id=np.zeros(N, np.int64), token_json=np.asarray([json.dumps(s) for s in toks]), gP=np.ones(N, np.float32),
                            uP=np.ones(N, np.float32), aP=np.ones(N), top_idx=top_idx, top_A=top_A, top_a=top_a, top_c=top_c,
                            top_c_wrong=(top_c * rng.uniform(0.5, 1.5, top_c.shape)).astype(np.float32), U=U, A_U=(A_U / scale[:, None]).astype(np.float16),
                            A_U_scale=scale.astype(np.float32), U_in_B=Bcol[keep], A_norm=np.linalg.norm(X, axis=1).astype(np.float32),
                            U_energy=np.ones(N, np.float32), ac_rel=np.zeros(N), ac_rel_wrong=np.ones(N))
        known_B += [[int(c // W), int(c % W)] for c in cols[Bcol]]
        if 30 <= i < 50:
            def top50(J):
                score = np.where(Bcol, -np.inf, X[J].sum(0))
                return [[int(c // W), int(c % W)] for c in cols[np.argsort(-score, kind="stable")[:50]]]
            big = int(np.argmax(np.bincount(C)))
            J = np.flatnonzero(C == big)[:12].tolist()
            D = top50(J)
            ov = lambda S: len({tuple(x) for x in S} & {tuple(x) for x in D}) / 50
            known.append(({"pole": pole, "c": big, "J_ranks": J, "D": D, "bank": "fabricated", "bank_sha256": "fabricated"},
                          {"c": big, "n_J": len(J), "overlap": ov(top50(J)), "failing_input_overlap": ov(top50([N - 1 - r for r in J])), "bank": "fabricated"}))
        if i in (0, 5, 30, 40, 50):
            samples.append({"pole": pole, "layer": L, "sign": p["sign"], "band": p["band"], "sources": p["sources"], "t": "T_15",
                            "contexts": [{"rank": r, "tok": c["tok"], "token_string": c["token_string"], "aP": 1.0, "a_bank": 1.0, "before": "", "token": c["token_string"],
                                          "after": ""} for r, c in enumerate(ctx)],
                            "drivers": [], "C": p["C"], "V": None, "K": None, "driver_clusters": None, "reader": None, "fabricated": True})
    cases = {c["pole"]: rec for c, rec in known}
    ov = [c["overlap"] for c in cases.values()]
    fo = [c["failing_input_overlap"] for c in cases.values()]
    m = {"fabricated": True, "plant": a.plant, "status": "done", "known_cases": cases,
         "known_number": {"median_overlap": float(np.median(ov)), "failing_input_median_overlap": float(np.median(fo)), "pass": bool(np.median(ov) >= 0.9),
                          "failing_input_failed": bool(np.median(fo) < 0.9)},
         "ac": {"max_rel": 1e-7, "failing_input_min_of_max_rel": 0.5, "pass": True, "failing_input_failed": True, "tol": 1e-5}}
    (out / "bank" / "metrics.json").write_text(json.dumps(m, indent=1))
    (out / "bank" / "samples" / "e3.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    items = {"t": "T_15", "fabricated": True, "poles": poles, "sample_poles": [s["pole"] for s in samples],
             "known": {"cases": [c for c, _ in known], "B_t_members": known_B, "B_t_path": "fabricated", "m": 50, "line": 0.9}}
    (out / "items.json").write_text(json.dumps(items))
    print(f"DRYRUN_FABRICATED {out}: plant {a.plant}, {len(poles)} poles, {len(samples)} sample poles, {len(cases)} known cases (job's overlap median "
          f"{np.median(ov):.3f}, reversed order {np.median(fo):.3f})")


if __name__ == "__main__":
    main()
