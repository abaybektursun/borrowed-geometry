"""Build data.js for the depth-off page from the banked rollout rows, and print every number the page
quotes beside the value it is expected to have.

    python3 studies/depthoff/pages/depth_off/extract.py

The artifacts live on the `depthoff` branch, not in this checkout. They are read with `git show` at one
resolved commit (printed first, and recorded in README.md): results/loop/*/1/out/rollouts.json,
results/loop/*/1/out/metrics.json and results/verdict.json under studies/depthoff/.
Writes data.js next to this file. Fails loud on any mismatch with the pairing it assumes.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REF = "depthoff"                              # branch that holds the banked artifacts
LOOP = "studies/depthoff/results/loop"


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(HERE), *args], check=True, capture_output=True, text=True).stdout


COMMIT = git("rev-parse", REF).strip()


def show_json(path: str):
    return json.loads(git("show", f"{COMMIT}:{path}"))


ROLLOUTS = sorted(p for p in git("ls-tree", "--full-tree", "-r", "--name-only", COMMIT, LOOP).split()
                  if p.endswith("/1/out/rollouts.json"))
METRICS = [p.replace("rollouts.json", "metrics.json") for p in ROLLOUTS]
VERDICT = "studies/depthoff/results/verdict.json"

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SUITE_LABEL = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal",
               "libero_10": "Long"}
ARMS = ["ON", "NOGEN", "ON2", "ZERO"]         # depth on, depth off, depth on run again, gate forced to 0
# The paper's reported per-suite rates for this checkpoint (MolmoAct2, arXiv 2605.02881, Table 8),
# order spatial, object, goal, long. Not the 98.4/100/98.0/96.6 in depthoff_rules.py (another checkpoint).
PAPER = {"libero_spatial": 98.8, "libero_object": 99.8, "libero_goal": 98.5, "libero_10": 95.4}
PAPER_NO_DEPTH_AVG, PAPER_DEPTH_AVG = 97.2, 98.1
BOOT_N, BOOT_SEED = 2000, 0


def check(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'DIFF'} {name:<52} got {got!s:<28} expected {want}")
    return ok


def main() -> int:
    print(f"reading {REF} at commit {COMMIT}")
    rows = []
    for path in ROLLOUTS:
        rows += show_json(path)
    print(f"read {len(rows)} rows from {len(ROLLOUTS)} files")
    print("row keys:", sorted(k for k in rows[0] if k != "eef_path"), "| meta keys:", sorted(rows[0]["meta"]))

    by = {}
    for r in rows:
        if r["condition"] not in ARMS:
            continue                          # the 10 positive-control rows are not on the page
        assert r["arm"] == r["condition"], r["pair_id"]
        assert r["pair_id"] == f"{r['suite']}/{r['task_id']}/ep{r['episode']}", r["pair_id"]
        assert r["episode_index_used"] == r["episode"], r["pair_id"]
        key = (r["condition"], r["pair_id"])
        assert key not in by, f"duplicate row {key}"
        by[key] = r

    pair_sets = {a: {p for (c, p) in by if c == a} for a in ARMS}
    pairs = sorted(pair_sets["ON"],
                   key=lambda p: (SUITES.index(p.split("/")[0]), int(p.split("/")[1]), int(p.split("/")[2][2:])))
    for a in ARMS:
        assert pair_sets[a] == pair_sets["ON"], f"{a} does not cover the same episodes as ON"
    ok = check("episodes per arm, identical sets across 4 arms", {a: len(pair_sets[a]) for a in ARMS},
               {a: 200 for a in ARMS})

    succ = {a: np.array([int(bool(by[(a, p)]["success"])) for p in pairs]) for a in ARMS}
    suite_of = np.array([SUITES.index(p.split("/")[0]) for p in pairs])

    want_suite = {"ON": [49, 50, 48, 47], "NOGEN": [49, 50, 47, 49], "ON2": [50, 50, 47, 49]}
    want_total = {"ON": 194, "NOGEN": 195, "ON2": 196}
    for a in ["ON", "NOGEN", "ON2"]:
        ok &= check(f"{a} successes per suite (spatial, object, goal, long)",
                    [int(succ[a][suite_of == i].sum()) for i in range(4)], want_suite[a])
        ok &= check(f"{a} successes total", int(succ[a].sum()), want_total[a])

    def discord(a, b):
        return int(((succ[a] == 1) & (succ[b] == 0)).sum()), int(((succ[a] == 0) & (succ[b] == 1)).sum())
    ok &= check("ON vs NOGEN discordant (ON only, NOGEN only)", discord("ON", "NOGEN"), (4, 5))
    ok &= check("ON vs ON2 discordant total", sum(discord("ON", "ON2")), 6)
    print(f"     ON vs ON2 split (ON only, ON2 only) = {discord('ON', 'ON2')}")

    # Paired bootstrap over episodes: each resample draws 200 episode indices with replacement and keeps
    # each episode's (ON, NOGEN) outcomes together; difference = rate(ON) - rate(NOGEN) in points;
    # interval = 2.5th and 97.5th percentiles (numpy default method) of 2,000 draws, numpy default_rng(0).
    def boot(a, b, n, seed):
        idx = np.random.default_rng(seed).integers(0, len(pairs), size=(n, len(pairs)))
        draws = (succ[a][idx].mean(axis=1) - succ[b][idx].mean(axis=1)) * 100.0
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return round(float((succ[a].mean() - succ[b].mean()) * 100), 2), round(float(lo), 2), round(float(hi), 2)
    diff = boot("ON", "NOGEN", BOOT_N, BOOT_SEED)
    ok &= check(f"ON - NOGEN points [95%], {BOOT_N} resamples seed {BOOT_SEED}", diff, (-0.5, -3.5, 2.5))
    verdict = show_json(VERDICT)
    frozen = verdict["decided"]["frozen"]
    v = verdict["decided"]["arms"]["NOGEN"]["rule1"]["diff_on_minus_arm"]
    ok &= check(f"same, frozen rule ({frozen['bootstrap_n']} resamples seed {frozen['seed']})",
                boot("ON", "NOGEN", frozen["bootstrap_n"], frozen["seed"]), (v["point"], v["lo"], v["hi"]))

    per_call = {a: np.array([by[(a, p)]["seconds"] / by[(a, p)]["meta"]["calls"] for p in pairs]) for a in ARMS}
    med = {a: round(float(np.median(per_call[a])), 4) for a in ARMS}
    lat = verdict["latency"]
    ok &= check("median s/call ON2 (depth on, repeat run)", round(med["ON2"], 3), 2.157)
    ok &= check("median s/call NOGEN (depth off)", round(med["NOGEN"], 3), 0.980)
    ok &= check("same medians in verdict.json latency", (med["ON2"], med["NOGEN"]),
                (lat["_depth_cost"]["on2_seconds_per_call"], lat["_depth_cost"]["nogen_seconds_per_call"]))
    print(f"     median s/call ON (first depth-on run) = {med['ON']:.4f}; ZERO = {med['ZERO']:.4f}")
    exact = {a: float(np.median(per_call[a])) for a in ARMS}
    saving = round(100 * (exact["ON2"] - exact["NOGEN"]) / exact["ON2"], 2)
    ok &= check("saving of the medians, percent (verdict.json)", saving, lat["_depth_cost"]["saving_pct"])
    unrounded = 100 * (exact["ON2"] - exact["NOGEN"]) / exact["ON2"]
    print(f"     unrounded saving {unrounded:.4f} %, so 54.6 to one decimal; CLOSEOUT and the brief write 54.5")
    ratio = per_call["NOGEN"] / per_call["ON2"]
    ok &= check("per-episode NOGEN/ON2 ratio median", round(float(np.median(ratio)), 3), 0.461)
    ok &= check("per-episode NOGEN/ON2 ratio range", (round(float(ratio.min()), 3), round(float(ratio.max()), 3)),
                (0.383, 0.579))
    print(f"     episodes with NOGEN faster per call than ON2: {int((ratio < 1).sum())} of {len(pairs)}")
    r_on = per_call["NOGEN"] / per_call["ON"]
    print(f"     per-episode NOGEN/ON ratio median {np.median(r_on):.3f}, range {r_on.min():.3f} to {r_on.max():.3f}")

    empty = {a: sum(by[(a, p)]["meta"]["n_short_grid_calls"] == by[(a, p)]["meta"]["calls"] for p in pairs)
             for a in ["NOGEN", "ON"]}
    ok &= check("n_short_grid_calls == calls, NOGEN / ON", (empty["NOGEN"], empty["ON"]), (200, 0))
    graphs = [show_json(m)["stages"]["model"] for m in METRICS]
    ok &= check("metrics.json stages.model.cuda_graph, 4 suites", [g["cuda_graph"] for g in graphs], ["off"] * 4)
    print(f"     model snapshot: {sorted({g['snapshot'].rsplit('/', 1)[-1] for g in graphs})}")
    caps = {by[("ON", p)]["meta"]["steps_cap"] for p in pairs}
    print(f"     step caps seen: {sorted(caps)}")

    episodes = []
    for p in pairs:
        suite, task, ep = p.split("/")
        episodes.append([SUITES.index(suite), int(task), int(ep[2:])]
                        + [int(bool(by[(a, p)]["success"])) for a in ARMS]
                        + [int(by[(a, p)]["n_steps"]) for a in ARMS]
                        + [round(by[(a, p)]["seconds"] / by[(a, p)]["meta"]["calls"], 3) for a in ARMS])
    data = {
        "source": f"{LOOP}/*/1/out/rollouts.json at {REF} {COMMIT}, built by extract.py",
        "commit": COMMIT,
        "suites": [{"key": s, "label": SUITE_LABEL[s], "cap": 520 if s == "libero_10" else 220,
                    "paper": PAPER[s]} for s in SUITES],
        "arms": {"ON": "Depth on", "NOGEN": "Depth off", "ON2": "Depth on, run again",
                 "ZERO": "Depth generated, gate forced to 0 (not shown)"},
        "cols": ["suite", "task", "init"] + [f"ok_{a}" for a in ARMS] + [f"steps_{a}" for a in ARMS]
                + [f"spc_{a}" for a in ARMS],
        "episodes": episodes,
        "diff": {"point": diff[0], "lo": diff[1], "hi": diff[2], "margin": 5.0,
                 "resamples": BOOT_N, "seed": BOOT_SEED},
        "median_spc": med,
        "saving_pct": saving,
        "ratio_off_over_on2": {"median": round(float(np.median(ratio)), 3), "min": round(float(ratio.min()), 3),
                               "max": round(float(ratio.max()), 3), "faster": int((ratio < 1).sum())},
        "paper_avg": {"with_depth": PAPER_DEPTH_AVG, "without_depth": PAPER_NO_DEPTH_AVG},
    }
    out = HERE / "data.js"
    out.write_text("window.DEPTH_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print("ALL CHECKS PASS" if ok else "SOME CHECKS DIFFER: read the DIFF lines")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
