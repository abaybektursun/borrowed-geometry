"""REALIZEDNULL analysis (SPEC §9.2 N5): gates and thresholds on D, the G-NOLEAK script check, the one unblinding.

    python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/pg1_full_a1 --phase discovery
    python3 scripts/realizednull_analyze.py --run-dir … [--topup-run-dir <R4 dir>] --phase unblind \
        --thresholds-sha256 <the value committed in JOURNAL.md>
    python3 scripts/realizednull_analyze.py --synthetic all        (or one case name)

A run directory is the job's out/ (infra/aws_pg/jobs/realizednull_pg1.py, N3) synced locally without sealed/
until the unblind step, with job.log copied beside it (G-NOLEAK reads it). N3 writes N1's job-side gate
input as metrics.json → job_metrics; N5 adds `run` and `pre1_reference`, which the job cannot know. Every rule
lives in N1 (infra/pg/realizednull_core.py).
Session 2 (SPEC §3.8): a cell directory of infra/vast/cells/realizednull_q14.py (N7) is read the same way. N1's
family_of(env.json) picks the parameter set (pg1 or q14): the families the run must contain and their draw-count
keys, G-ENV's attention, G-EMATCH's k/d floor, the layer count, and the preflight; for q14, N5 adds the cell's
g14pre.json to job_metrics and N1 reads G14-PRE again against GB-3's verdict JSON.

Discovery (§9.4 step 5): every gate on D (windows n_construct–97, n_construct from env.json → args; 64 under SPEC
§0.4 P7, so D = 64–97; G-ID1/3 on 0–97), the G-NOLEAK scan, thresholds.json
(δ, ε_M, f_H2, the power figures, h2_reachable_at_1.30, the top-up rule), discovery.json (the D-window θ_E,
θ_M or Δ_M, θ_R, θ_T, labelled DISCOVERY) and controls.json. Nothing under sealed/ is opened.
Top-up (§6.5, §9.4 step 7): each --topup-run-dir (an R4 directory) is merged into the decision run before any
gate: its draws for the families in its topup_families are appended at its slot_offset, in the per-window Y
(each run's arms against that run's own `none`) and in job_metrics; the decision run keeps its preflight arms,
positive controls and readout-validity numbers. A top-up whose band cost on D differs from the decision run's
by more than G-CROSSJOB's 0.005 in ln is not pooled ("R4 draws do not count"). A top-up directory alone is
refused.
Unblind (§9.5 step 2): G-SEAL first (the thresholds sha256 must be on a line a commit added to JOURNAL.md),
then the run files are checked unchanged since discovery, then the sealed per-window NLL is read once and
pooled the same way: G-ID1/3 and G-BOOT on windows 98–195, the §6.4 tree through N1's verdict, verdict.json,
exploratory.json (§3.7, §7) and registry.json (every number in verdict.json → script, input hashes,
DISCOVERY / CONFIRMATORY / EXPLORATORY; every figure → its script and verdict.json's hash).
Synthetic (§9.3 step 5): run directories in N3's format, in a temporary folder, that reach every §6.4 label
and every gate failure N5 can evaluate; both phases run on each, and the branch table is printed.
"""
import argparse
import copy
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np
from scipy import stats as sps

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.pg import gutenberg_core as G  # noqa: E402
from infra.pg import realizednull_core as R  # noqa: E402
from infra.pg.conserved_core_probes import bh_adjust  # noqa: E402

SCRIPT = "scripts/realizednull_analyze.py"
FIG_SCRIPT = "scripts/realizednull_figures.py"
JOURNAL = ROOT / "studies" / "realizednull" / "JOURNAL.md"
F0 = 98                                           # first confirmation window (§4.2)
R_WIN = list(range(0, F0))
WKEY = re.compile(r"_w(\d+)_(\d+)")
OUTPUTS = {"thresholds.json", "discovery.json", "controls.json", "verdict.json", "registry.json",
           "exploratory.json"}
PROGRESS_KEYS = {"stage", "arm", "arms_done", "n_done", "n_arms", "skipped", "utc"}   # N3's progress.json
NOT_SYNCED = {"banks.npz", "grams_c.npz"}         # excluded by the §9.4 step 2 and §9.5 step 1 syncs; N5 reads neither
N_PERM = 10_000                                   # §7 sign-flip permutations

# family → (operation, comparator arm, family whose validity rule applies (None: every draw that ran
# counts)). Draw s of family f is the arm f"{f}_s{s}". Which families a run holds, and the env.json → args key
# of each draw count, are the run's parameter set's (N1 family_of: PG1_ARGS, Q14_ARGS).
FAMILIES = {
    "em": ("zero", "band", "em"), "em_mean": ("mean", "band_mean", "em"),
    "rt": ("zero", "band", "rt"), "emt": ("zero", "band", "emt"),
    "spec": ("zero", "band", None), "rtall": ("zero", "band", "rtall"),
    "rthalf": ("zero", "band", "rthalf"), "rt2x": ("zero", "band", "rt2x"),
    "haar": ("zero", "band", None), "em_zt": ("zero_text", "band_zt", "em"),
    "rt_zt": ("zero_text", "band_zt", "rt"), "rt_mean": ("mean", "band_mean", "rt"),
    "spec_mean": ("mean", "band_mean", None),
    "haar_mean": ("mean", "band_mean", None),
}
TOPUP_FAMS = {"em": ("em", "em_mean"), "em_mean": ("em", "em_mean"), "rt": ("rt",), "emt": ("emt",)}  # N3 draw_slots
SINGLES = ("band", "band_dup", "band_zt", "band_mean", "ident_zero", "ident_mean", "topenergy32", "topsigma32",
           "bottomsigma32", "anti32", "topenergy32_mean", "topsigma32_mean")
K1 = ("none_causal", "none_bidir", "none_prefixlm")
STAT_OF = {fam: stat for stat, fam in R.STAT_FAMILY.items()}
CONFIRMATORY_ARMS = ("band", "band_mean", "ident_zero", "ident_mean")
N_FAMS = ("em", "emt", "rt", "rthalf", "rt2x", "rtall", "haar")      # bases whose realized N is carried here
P_FAMS = ("spec", "rtall", "rthalf", "rt2x", "haar", "em_zt", "rt_zt", "rt_mean", "spec_mean", "haar_mean")
P_SINGLES = ("band_zt", "band_mean", "topenergy32", "topsigma32", "bottomsigma32", "anti32", "topenergy32_mean",
             "topsigma32_mean")
LABELS = {"DISCOVERY": "computed on windows 0–97 (C and D as discovery.json → windows records them) or frozen "
                       "before unblinding",
          "CONFIRMATORY": "a confirmatory statistic (θ_E, θ_M or Δ_M, θ_R, θ_T), its inputs or its gates on "
                          "windows 98–195",
          "EXPLORATORY": "any other number over windows 98–195 (§3.7, §7)"}


# =====================================================================================================
# Small helpers
# =====================================================================================================

def wkey(name, windows):
    return f"{name}_w{windows[0]}_{windows[-1]}"


def splits(n_construct):
    """C = windows 0 … n_construct − 1 and D = n_construct … 97 (§4.2), n_construct from env.json → args, as the
    job's splits() takes it from --n-construct (SPEC §0.4 P7: 64)."""
    if not 0 < n_construct < F0:
        raise ValueError(f"n_construct {n_construct}: C and D must both be non-empty below window {F0} (§4.2)")
    return list(range(n_construct)), list(range(n_construct, F0))


def span(windows):
    return f"{windows[0]}-{windows[-1]}"


def sha256_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def git(*args, cwd=ROOT):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout


def read_json(path):
    return json.loads(pathlib.Path(path).read_text())


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"not JSON-serializable: {type(x).__name__}")


def write_json(path, obj):
    """JSON with Python's Infinity/NaN extensions, which read back exactly: N1's G-BRACKET:M record carries the
    floor −inf by design when G-MDENOM fires, and a non-finite cost stays visible as written, never replaced.
    Returns the sha256 of the bytes written."""
    text = json.dumps(obj, indent=1, default=_jsonable) + "\n"
    pathlib.Path(path).write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def leaves(obj, path=""):
    """Every scalar of a JSON document with its path (keys joined by '.', list items as [i])."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def numbers(obj):
    return [(p, v) for p, v in leaves(obj) if isinstance(v, (int, float)) and not isinstance(v, bool)]


def _pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def _f(x, spec=".4f"):
    return "n/a" if x is None else format(x, spec)


def _rel(path):
    p = pathlib.Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def analysis_commit():
    return {"commit_sha": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}


def run_files(run_dir):
    """The run's own files outside sealed/ and figures/, without N5's outputs, hidden files and the two
    unsynced arrays (NOT_SYNCED), so discovery and unblind hash the same set whether or not they are present."""
    run_dir = pathlib.Path(run_dir)
    out = []
    for p in sorted(run_dir.rglob("*")):
        rel = p.relative_to(run_dir)
        if p.is_file() and rel.parts[0] not in ("sealed", "figures") and rel.as_posix() not in OUTPUTS \
                and rel.as_posix() not in NOT_SYNCED and not rel.name.startswith("."):
            out.append(rel.as_posix())
    return out


def input_hashes(run_dir):
    return {rel: sha256_file(pathlib.Path(run_dir) / rel) for rel in run_files(run_dir)}


# =====================================================================================================
# §6.1 G-NOLEAK (script check) and G-SEAL
# =====================================================================================================

def _reaches_F(m):
    return int(m.group(1)) >= F0 or int(m.group(2)) >= F0


def _walk(obj, where, leaks, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            leaks += [f"{where}: key {here} covers windows {m.group(1)}-{m.group(2)}"
                      for m in WKEY.finditer(str(k)) if _reaches_F(m)]
            if k in ("window", "windows", "index"):
                ws = v if isinstance(v, list) else [v]
                bad = [w for w in ws if isinstance(w, int) and not isinstance(w, bool) and w >= F0]
                if bad:
                    leaks.append(f"{where}: {here} names windows {bad[:5]}")
            _walk(v, where, leaks, here)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk(v, where, leaks, f"{path}[{i}]")


def noleak_scan(run_dir):
    """G-NOLEAK as a script (§6.1, RC10), over every file of the run outside sealed/:
    (1) no key carries a window range _w{lo}_{hi} reaching window 98; (2) no `window`, `windows` or `index`
    field names a window ≥ 98; (3) every per-arm statistic in metrics.json → arms carries its window range,
    and every key of progress.json is a registered bookkeeping key or carries one; (4) no line of job.log
    names a window range reaching 98. Returns the leaks found (empty when clean)."""
    run_dir = pathlib.Path(run_dir)
    if not (run_dir / "job.log").is_file():
        raise FileNotFoundError(f"{run_dir}/job.log is missing: copy s3://…/<prefix>/job.log beside out/ "
                                "before the discovery phase (G-NOLEAK reads it)")
    leaks = []
    for rel in run_files(run_dir):
        p = run_dir / rel
        if rel == "job.log":
            for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                leaks += [f"job.log:{i}: {m.group(0)}" for m in WKEY.finditer(line) if _reaches_F(m)]
        elif p.suffix == ".json":
            _walk(json.loads(p.read_text()), rel, leaks)
        elif p.suffix == ".jsonl":
            for i, line in enumerate(p.read_text().splitlines(), 1):
                if line.strip():
                    _walk(json.loads(line), f"{rel}:{i}", leaks)
    m = read_json(run_dir / "metrics.json")
    leaks += [f"metrics.json: arms.{arm}.{k} carries no window range"
              for arm, s in m["arms"].items() for k in s if not WKEY.search(k)]
    leaks += [f"progress.json: key {k} is not a bookkeeping key and carries no window range"
              for k in read_json(run_dir / "progress.json") if k not in PROGRESS_KEYS and not WKEY.search(k)]
    return leaks


def seal_check(run_dir, sha, journal=JOURNAL):
    """G-SEAL (§6.1, §9.7), before any file under sealed/ is opened: sha256(thresholds.json) equals the given
    value, and that value is on a line a commit added to JOURNAL.md (`git log -p`). Raises otherwise."""
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(f"G-SEAL: {sha!r} is not a sha256 hex digest")
    got = sha256_file(pathlib.Path(run_dir) / "thresholds.json")
    if got != sha:
        raise RuntimeError(f"G-SEAL: sha256(thresholds.json) = {got}, not the given {sha}")
    journal = pathlib.Path(journal)
    log = git("log", "-p", "--format=commit %H", "--", journal.name, cwd=journal.parent)
    if not any(ln.startswith("+") and not ln.startswith("+++") and sha in ln for ln in log.splitlines()):
        raise RuntimeError(f"G-SEAL: {sha} is on no line a commit added to {journal}; commit it first "
                           "(§9.4 step 8). Nothing under sealed/ was read.")


# =====================================================================================================
# Reading runs (N3's out/), top-up pooling, N1's job-side input
# =====================================================================================================

def read_nll(path):
    """{arm: {op, nll: {window: NLL_sum}, ntok: {window: ntok}}} from one per-window JSONL (§10.1)."""
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["arm"] in out:
            raise ValueError(f"{path}: arm {r['arm']} has two lines")
        if not len(r["windows"]) == len(r["nll_sum"]) == len(r["ntok"]):
            raise ValueError(f"{path}: arm {r['arm']}: windows, nll_sum and ntok differ in length")
        out[r["arm"]] = {"op": r["op"], "nll": dict(zip(r["windows"], r["nll_sum"])),
                         "ntok": dict(zip(r["windows"], r["ntok"]))}
    return out


def Y_of(rows, windows):
    """Y(arm, w) = (NLL_sum(arm, w) − NLL_sum(none, w)) / ntok(w) (§2.1), every arm of one run, on `windows`."""
    none = rows["none"]
    out = {}
    for arm, r in rows.items():
        missing = [w for w in windows if w not in r["nll"]]
        if missing:
            raise ValueError(f"{arm}: no NLL for windows {missing[:5]}")
        nt = [r["ntok"][w] for w in windows]
        if nt != [none["ntok"][w] for w in windows]:
            raise ValueError(f"{arm}: ntok differs from none's")
        out[arm] = G.dnll_per_window([r["nll"][w] for w in windows], [none["nll"][w] for w in windows], nt)
    return out


def ppl_of(rows, arm, windows):
    """exp(Σ NLL_sum / Σ ntok) over the windows (gutenberg_gb1.py:199)."""
    r = rows[arm]
    return math.exp(sum(r["nll"][w] for w in windows) / sum(r["ntok"][w] for w in windows))


def _probe(p):
    return {k: p[k] for k in ("d_before", "d_after", "r_prior", "r_self")}


def read_run(run_dir):
    """One run directory as N3 (or N7) writes it, with its parameter set from env.json. Refuses the smoke and a
    stopped job, and cross-checks the job's per-arm summaries (metrics.json → arms) against the per-window NLL."""
    d = pathlib.Path(run_dir)
    env, probes, metrics, ast = (read_json(d / f) for f in ("env.json", "mask_probe.json", "metrics.json",
                                                             "arm_stats.json"))
    params = R.family_of(env)
    if metrics["smoke"]:
        raise ValueError(f"{d} is the smoke (R1): N5 analyses R2–R5; read the smoke gates in metrics.json "
                         "(§9.3 step 7)")
    if metrics["stopped"] is not None:
        raise ValueError(f"{d}: the job stopped at {metrics['stopped']}; §6.6 decides; nothing to analyse")
    a = env["args"]
    if a["n_windows"] < F0 + 49:
        raise ValueError(f"{d}: n_windows {a['n_windows']} (§4.2)")
    C, D = splits(a["n_construct"])
    rows = read_nll(d / "window_nll_rd.jsonl")
    if set(metrics["arms"]) != set(rows):
        raise ValueError(f"{d}: metrics.json and window_nll_rd.jsonl list different arms: "
                         f"{sorted(set(metrics['arms']) ^ set(rows))[:5]}")
    Y_R = Y_of(rows, R_WIN)
    for arm, s in metrics["arms"].items():
        for key, val in ((wkey("ppl", R_WIN), ppl_of(rows, arm, R_WIN)),
                         (wkey("c", D), float(Y_R[arm][len(C):].mean()))):
            if not math.isclose(s[key], val, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{d}: metrics.json arms.{arm}.{key} = {s[key]}, the per-window NLL gives {val}")
    return {"dir": d, "env": env, "params": params, "probes": probes, "metrics": metrics, "arm_stats": ast,
            "rows": rows, "Y_R": Y_R, "C": C, "D": D,
            "topup": [f for f in metrics["topup_families"].split(",") if f]}


def validity(jm, n, params):
    """Which draw indices count (§6.1): G-EMATCH (at the parameter set's k/d floor) for EM; construction,
    G-MATCH and G-GEN for the RT family and EM_T; derived families (em_zt, em_mean, rt_zt, rt_mean) follow their
    basis; spec and Haar always count. The same rules as N1's gates(); the analysis checks them against its
    G-DRAWS counts. n: the run's families and their draw counts."""
    em = [rows is None or not any(r["e_target"] >= params["ematch_floor"]
                                  and abs(r["e_realized"] - r["e_target"]) > R.EMATCH_TOL * r["e_target"]
                                  for r in rows) for rows in jm["ematch"]]
    base = {"em": em}
    for fam in params["constructed"]:
        base[fam] = [bool(r["matched"]) and R._match_ok(v) and R._gen_ok(g)
                     for r, v, g in zip(jm["construction"][fam], jm["verify_C"][fam], jm["gen_D"][fam])]
    return {fam: [True] * n[fam] if FAMILIES[fam][2] is None else base[FAMILIES[fam][2]][:n[fam]] for fam in n}


def pivots(jm, n, params):
    src = {"rt_zt": "rt", "rt_mean": "rt"}
    out = {}
    for fam in n:
        b = src.get(fam, fam)
        out[fam] = ([bool(r["pivot"]) for r in jm["construction"][b]][:n[fam]] if b in params["constructed"]
                    else [False] * n[fam])
    return out


def load_run(run_dir, topup_dirs=(), r2_run_dir=None):
    """The decision run with every top-up merged into it (§6.5): N1's job_metrics with `run` and
    `pre1_reference` added, draw counts, validity, pivot flags, arm_stats with the top-up bases, and the
    pooling plan. A top-up counts iff |ln(c_D(band, top-up) / c_D(band, decision run))| ≤ 0.005 (G-CROSSJOB);
    one that does not count is recorded and not pooled."""
    run = read_run(run_dir)
    if run["topup"]:
        raise ValueError(f"{run['dir']} is a top-up run (R4: topup_families {run['metrics']['topup_families']!r}, "
                         f"slot_offset {run['env']['args']['slot_offset']}). Alone it has no preflight arms, no "
                         "positive controls and no other families: pass it as --topup-run-dir beside its decision "
                         "run's --run-dir (§6.5, §9.4 step 7)")
    env, params = run["env"], run["params"]
    n = {fam: env["args"][key] for fam, key in params["args"].items()}
    ran = set(run["metrics"]["arms"]) | set(run["metrics"]["skipped"])
    missing = [f"{f}_s{i}" for f in n for i in range(n[f]) if f"{f}_s{i}" not in ran]
    extra = sorted(a for a in ran if a.rsplit("_s", 1)[0] in FAMILIES and a.rsplit("_s", 1)[0] not in n)
    if missing or extra:
        raise ValueError(f"{run['dir']}: family {params['name']} needs draws it did not run or skip "
                         f"{missing[:5]}, and has draws of families outside it {extra[:5]}")
    jm = copy.deepcopy(run["metrics"]["job_metrics"])
    if len(jm["ematch"]) != n["em"]:
        raise ValueError(f"job_metrics → ematch has {len(jm['ematch'])} slots, args {params['args']['em']} is "
                         f"{n['em']}")
    jm["run"], jm["pre1_reference"] = "R2", None
    if params["name"] == "q14":
        jm["g14pre"] = read_json(run["dir"] / "g14pre.json")
    if r2_run_dir is not None:
        if env["mask"] != "causal":
            raise ValueError(f"R3 is R2 with --mask causal (§2.4); this run has --mask {env['mask']}")
        jm["run"] = "R3"
        jm["pre1_reference"] = read_json(pathlib.Path(r2_run_dir) / "metrics.json")["arms"]["none_causal"][
            wkey("ppl", R_WIN)]
    ast = copy.deepcopy(run["arm_stats"])
    c_band = run["metrics"]["arms"]["band"][wkey("c", run["D"])]
    ups = []
    for t in topup_dirs:
        up = read_run(t)
        if not up["topup"]:
            raise ValueError(f"--topup-run-dir {up['dir']} is not a top-up run (its topup_families is empty)")
        for k in ("instance_type", "mask", "forced_masks"):
            if up["env"][k] != env[k]:
                raise ValueError(f"{up['dir']}: {k} {up['env'][k]!r} differs from the decision run's {env[k]!r} (§6.5)")
        if up["C"] != run["C"]:
            raise ValueError(f"{up['dir']}: n_construct {len(up['C'])} differs from the decision run's {len(run['C'])} "
                             "(§6.5: the same C)")
        fams = sorted({f for x in up["topup"] for f in TOPUP_FAMS[x]})
        off = up["env"]["args"]["slot_offset"]
        ujm = up["metrics"]["job_metrics"]
        if [f for f in fams if n[f] != off]:
            raise ValueError(f"{up['dir']}: its slots start at {off}, but {fams} hold {[n[f] for f in fams]} draws")
        extra = [f for f in params["constructed"] if f not in fams and ujm["construction"][f]]
        if extra or ("em" not in fams and ujm["ematch"]):
            raise ValueError(f"{up['dir']}: draws for families outside topup_families: {extra or ['em']}")
        k = {f: len(ujm["ematch"]) if f in ("em", "em_mean") else len(ujm["construction"][f]) for f in fams}
        c_up = up["metrics"]["arms"]["band"][wkey("c", run["D"])]
        x = abs(math.log(c_up / c_band))
        counts = x <= R.CROSSJOB_MAX
        arms = [f"{f}_s{s}" for f in fams for s in range(off, off + k[f])]
        if counts:
            for f in fams:
                n[f] += k[f]
            if "em" in fams:
                jm["ematch"] += ujm["ematch"]
            for f in fams:
                if f in params["constructed"]:
                    for key in ("construction", "verify_C", "gen_D"):
                        jm[key][f] += ujm[key][f]
            for split in (wkey("C", run["C"]), wkey("D", run["D"])):
                ast["per_basis"][split].update({b: v for b, v in up["arm_stats"]["per_basis"][split].items()
                                                if b in arms})
        ups.append({"dir": up["dir"], "rows": up["rows"], "families": fams, "slot_offset": off,
                    "arms": arms if counts else [], "c_D_band": c_up, "crossjob": x, "counts": counts})
    return {**run, "jm": jm, "n": n, "valid": validity(jm, n, params), "pivot": pivots(jm, n, params),
            "arm_stats": ast, "ups": ups}


def topup_record(run):
    return [{"dir": _rel(u["dir"]), "families": u["families"], "slot_offset": u["slot_offset"],
             "arms": u["arms"], "c_D_band": u["c_D_band"], "crossjob": u["crossjob"], "counts": u["counts"]}
            for u in run["ups"]]


def split_Y(run, windows=None, sealed=False):
    """Per-window Y on one split, each arm against its own run's `none`; every counted top-up adds its
    draws. Returns (Y, rows by arm, windows, own): `own` maps each pooled top-up draw to its own run's
    comparator Y (band or band_mean), so its ratio is computed within that run (§6.5). With sealed=True the
    windows are the sealed block."""
    rel = "sealed/window_nll_confirm.jsonl"
    rows = read_nll(run["dir"] / rel) if sealed else run["rows"]
    if windows is None:
        windows = sorted(rows["none"]["nll"])
        if windows[0] < F0 or windows != list(range(windows[0], windows[-1] + 1)):
            raise ValueError(f"sealed windows {windows[0]}–{windows[-1]} are not a contiguous block from {F0}")
    Y = Y_of(rows, windows)
    by_arm = dict(rows)
    own = {}
    for u in run["ups"]:
        if u["arms"]:
            urows = read_nll(u["dir"] / rel) if sealed else u["rows"]
            uY = Y_of(urows, windows)
            for a in u["arms"]:
                if a in uY:
                    Y[a], by_arm[a] = uY[a], urows[a]
                    own[a] = uY[FAMILIES[a.rsplit("_s", 1)[0]][1]]
    return Y, by_arm, windows, own


# =====================================================================================================
# Per-split summaries
# =====================================================================================================

def boot_index(W):
    """One window resample per replicate, shared by every arm of a split (§2.1 seed)."""
    return np.random.default_rng(R.BOOT_SEED).integers(0, W, (R.N_BOOT, W))


def family_split(fam, Y, rows, windows, valid, n, idx, pivot, own):
    """One family on one split: per draw the cost c (nats/token) with its window-bootstrap interval, the
    perplexity, the ratio r_d to the comparator with its paired window-bootstrap interval (§7); over the
    counted draws the decision interval (N1), sd(ln r_d) and the leave-one-draw-out range of θ.
    A pooled top-up draw's comparator is its own run's (`own`, §6.5). N1's decision interval takes one
    comparator, so such a draw enters it scaled by c(comparator) / c(own comparator): its point ratio, and so
    θ and the log-t interval, are its within-run ratio; the bootstrap resamples the decision run's comparator.
    c_own (each draw's own run's comparator cost) and scale are what stats_of reads; a decision-run draw has
    c_own = c(comparator) and scale 1.0."""
    op, comp, _ = FAMILIES[fam]
    arms = [f"{fam}_s{i}" for i in range(n)]
    yb = Y[comp]
    cb, rep_b = float(yb.mean()), yb[idx].mean(axis=1)
    c, c_ci, r, r_ci, ppl, scale, c_own = [], [], [], [], [], [], []
    for a in arms:
        if a not in Y:
            for lst in (c, c_ci, r, r_ci, ppl, scale, c_own):
                lst.append(None)
            continue
        co, rep_o = (float(own[a].mean()), own[a][idx].mean(axis=1)) if a in own else (cb, rep_b)
        c_own.append(co)
        pos = rep_o > 0
        rep = Y[a][idx].mean(axis=1)
        c.append(float(Y[a].mean()))
        c_ci.append(_pct(rep))
        ppl.append(ppl_of(rows, a, windows))
        r.append(c[-1] / co if co > 0 else None)
        r_ci.append(_pct(rep[pos] / rep_o[pos]) if co > 0 and pos.any() else None)
        scale.append(cb / co if a in own else 1.0)
    used = [i for i in range(n) if valid[i] and c[i] is not None]
    interval = (R.decision_interval(np.array([Y[arms[i]] * scale[i] for i in used]), yb) if len(used) >= 2
                else None)
    lr = (np.log([r[i] for i in used]) if len(used) >= 2 and all(r[i] is not None and r[i] > 0 for i in used)
          else None)
    loo = None
    if lr is not None and lr.size >= 3:
        m = (lr.sum() - lr) / (lr.size - 1)
        loo = [math.exp(m.min()), math.exp(m.max())]
    return {"op": op, "comparator": comp, "c_comparator": cb, "arms": arms, "valid": list(valid), "c": c,
            "c_own": c_own, "scale": scale, "c_ci": c_ci, "ppl": ppl, "r": r, "r_ci": r_ci, "used": used,
            "interval": interval,
            "s": None if lr is None else float(lr.std(ddof=1)), "loo": loo, "pivot": list(pivot),
            "bracket_flagged": []}


def arm_split(Y, rows, windows, idx):
    return {a: {"c": float(Y[a].mean()), "c_ci": _pct(Y[a][idx].mean(axis=1)), "ppl": ppl_of(rows, a, windows)}
            for a in ("none",) + SINGLES + K1 if a in Y}


def id_max(Y):
    return {a: float(np.max(np.abs(Y[a]))) for a in ("ident_zero", "ident_mean")}


def boot_of(fams):
    """G-BOOT's input per statistic from the split's decision intervals. A family with fewer than two counted
    draws has no interval: it enters with zero degenerate replicates, recorded as not formed; its G-DRAWS
    fails in every such case, so no label rests on it."""
    out, formed = {}, {}
    for stat, fam in R.STAT_FAMILY.items():
        iv = fams[fam]["interval"]
        formed[stat] = iv is not None
        out[stat] = ({"n_degenerate": iv["n_degenerate"], "n_boot": iv["n_boot"]} if iv is not None
                     else {"n_degenerate": 0, "n_boot": R.N_BOOT})
    return out, formed


def pseudo(fam, Y):
    """G-PSEUDO's f_H2 (§6.1) on the counted draws of a family. Fewer than three counted draws: not formed,
    entered as 0.0 and recorded as not formed (its G-DRAWS fails in every such case)."""
    u = [fam["arms"][i] for i in fam["used"]]
    if len(u) < 3:
        return {"f_H2": 0.0, "beyond_draws": [], "D": len(u), "formed": False}
    return {**R.pseudo_band_calibration(np.array([Y[a] for a in u]), R.DELTA0), "formed": True}


def stats_of(fams, arms, fires):
    """The statistics N1's verdict reads (§6.4): E, R, T, and M or Δ_M by G-MDENOM; x_band; x_rt over the
    counted RT draws (left empty when one of their costs is not positive: G-BOOT:R then fails first).
    A pooled top-up draw enters x_rt and Δ_M within its own run (§6.5), as its ratio does: x_rt as
    ln(c_d · scale_d), scale_d = c(band) / c_own(band), and its Δ_M term as c_d − c_own(band_mean); the
    decision run's draws enter as their costs."""
    st = {"E": fams["em"]["interval"], "R": fams["rt"]["interval"], "T": fams["emt"]["interval"], "M": None,
          "Delta_M": None}
    if fires:
        em, cm = fams["em_mean"], arms["band_mean"]["c"]
        u = em["used"]
        if len(u) >= 2:
            m, lo, hi = R.difference_interval(np.array([em["c"][i] + (cm - em["c_own"][i]) for i in u]), cm)
            st["Delta_M"] = {"mean": m, "lo": lo, "hi": hi}
    else:
        st["M"] = fams["em_mean"]["interval"]
    cb, rt = arms["band"]["c"], fams["rt"]
    st["x_band"] = math.log(cb) if cb > 0 else None
    cr = [rt["c"][i] * rt["scale"][i] for i in rt["used"]]
    st["x_rt"] = [math.log(x) for x in cr] if all(x > 0 for x in cr) else []
    return st


def flag_brackets(fams, g):
    for fam, f in fams.items():
        gid = f"G-BRACKET:{STAT_OF[fam]}" if fam in STAT_OF else f"G-BRACKET:{fam}"
        f["bracket_flagged"] = g[gid]["value"]["flagged"] if gid in g else []


def N_section(ast, C, D, n_layers):
    """The realized perturbation N on T (summed over layers and per layer) on C, and summed on D (§3.6); the band
    carries one N per layer of the family."""
    Cb, Db = ast["per_basis"][wkey("C", C)], ast["per_basis"][wkey("D", D)]
    band = np.asarray(Cb["band"]["N_T"], dtype=np.float64)
    if band.shape != (n_layers,):
        raise ValueError(f"arm_stats.json: the band's N_T has shape {band.shape}, the family has {n_layers} layers")
    keep = [b for b in sorted(Cb) if b == "band" or b.rsplit("_s", 1)[0] in N_FAMS]
    return {"heavy_layers": [int(L) for L in np.flatnonzero(band >= R.HEAVY_FRAC * band.sum())],
            "bases": {b: {"C_layers": list(Cb[b]["N_T"]), "C_sum": Cb[b]["N_T_sum"], "D_sum": Db[b]["N_T_sum"]}
                      for b in keep}}


def preflight(run, g):
    """The preflight record: G-PRE1 against GB-1 with the native and forced-mask ppl(none) for pg1; for q14
    (text-only, no image block, forced masks off, §3.8) G14-PRE against GB-3 and the text probe."""
    probes, rows = run["probes"], run["rows"]
    if run["params"]["name"] == "q14":
        return {"ppl_w0_97": {"none": ppl_of(rows, "none", R_WIN)}, "text_only": True,
                "probes": {"native": _probe(probes["native"]), "forced": {}},
                "native_mode": g["G-MASK"]["value"]["native"], "decision_mode": g["G-MASK"]["value"]["decision_mode"],
                "forced_masks": g["G-MASK"]["value"]["forced_masks"], "selftest": g["G-MASK"]["value"]["selftest"],
                "G14-PRE": g["G14-PRE"]}
    return {"ppl_w0_97": {a: ppl_of(rows, a, R_WIN) for a in ("none",) + K1 if a in rows},
            "gb1_ppl_none": R.GB1_PPL_Q["none"],
            "pre1_band": [R.GB1_PPL_Q["none"] * (1 - R.REL_PRE), R.GB1_PPL_Q["none"] * (1 + R.REL_PRE)],
            "frozen_band": list(R.PPL_NONE_BAND),
            "probes": {"native": _probe(probes["native"]),
                       "forced": {m: _probe(p) for m, p in probes.get("forced", {}).items()}},
            "image_sees_text": bool(probes["native"]["image_sees_text"]),
            "native_mode": g["G-MASK"]["value"]["native"], "decision_mode": g["G-MASK"]["value"]["decision_mode"],
            "forced_masks": g["G-MASK"]["value"]["forced_masks"], "selftest": g["G-MASK"]["value"]["selftest"],
            "G-PRE1": g["G-PRE1"]}


def bank_samples(sample_dir, fams):
    """Principle 6: the real input, target, prediction and probability beside the scores, for one right and
    one wrong top-1 example, for none, band, band_mean and the first counted EM, RT, EM_T and EM-mean draw.
    A scored arm without its sample file raises."""
    arms = ["none", "band", "band_mean"] + [fams[f]["arms"][fams[f]["used"][0]]
                                            for f in ("em", "rt", "emt", "em_mean") if fams[f]["used"]]
    out = {}
    for arm in arms:
        doc = read_json(pathlib.Path(sample_dir) / f"{arm}.json")
        out[arm] = {"op": doc["op"], "examples": doc["examples"],
                    "windows": [{k: w[k] for k in ("role", "index", "text_seen", "n_text", "ntok", "Y", "n_right")}
                                for w in doc["windows"]]}
    return out


# =====================================================================================================
# §3.7 and §7 exploratory analyses (labelled EXPLORATORY; DISCOVERY when on D)
# =====================================================================================================

def dose_curve(fams, arms, Nb):
    """§3.7: ln c on ln N (N = the summed realized perturbation on T, on C) over the counted RT, RT_half and
    RT2x draws; a draw whose cost interval includes 0 is excluded before the fit (DRAFT App. D). Slope b with
    a draw-bootstrap percentile interval; the band's N_eq / N(band) from the fitted line."""
    pts = []
    for fam in ("rthalf", "rt", "rt2x"):
        f = fams[fam]
        for i in f["used"]:
            a = f["arms"][i]
            pts.append({"arm": a, "family": fam, "N": Nb[a]["C_sum"], "c": f["c"][i], "c_ci": f["c_ci"][i],
                        "in_fit": f["c_ci"][i][0] > 0})
    fit = [p for p in pts if p["in_fit"]]
    out = {"points": pts, "n_fit": len(fit), "a": None, "b": None, "b_ci": None, "n_boot_degenerate": None,
           "N_eq_over_N_band": None}
    x = np.log([p["N"] for p in fit])
    y = np.log([p["c"] for p in fit])
    if len(fit) >= 3 and np.ptp(x) > 0:
        b, a = np.polyfit(x, y, 1)
        idx = np.random.default_rng(R.BOOT_SEED).integers(0, len(fit), (R.N_BOOT, len(fit)))
        xs, ys = x[idx], y[idx]
        vx = xs.var(axis=1)
        ok = vx > 0
        cov = ((xs - xs.mean(axis=1, keepdims=True)) * (ys - ys.mean(axis=1, keepdims=True))).mean(axis=1)
        out.update(a=float(a), b=float(b), b_ci=_pct(cov[ok] / vx[ok]), n_boot_degenerate=int((~ok).sum()))
        cb = arms["band"]["c"]
        if b > 0 and cb > 0:
            out["N_eq_over_N_band"] = math.exp((math.log(cb) - a) / b) / Nb["band"]["C_sum"]
    out["placed"] = [{"arm": a, "family": fam, "N": Nb[a]["C_sum"], "c": fams[fam]["c"][i]}
                     for fam in ("em", "emt", "haar") for i, a in enumerate(fams[fam]["arms"])
                     if i in fams[fam]["used"] and a in Nb]
    out["placed"].append({"arm": "band", "family": "band", "N": Nb["band"]["C_sum"], "c": arms["band"]["c"]})
    return out


def p_table(fams, arms, Y):
    """§7: every other arm against `band`. One-sample t on ln r_d for draw families; a 10,000-permutation
    paired sign flip on Y(arm, w) − Y(band, w) for single arms; Benjamini–Hochberg at q = 0.10."""
    cb = arms["band"]["c"]
    rows = []
    for fam in [x for x in P_FAMS if x in fams]:
        f = fams[fam]
        c = np.array([f["c"][i] for i in f["used"]])
        ok = c.size >= 2 and cb > 0 and bool(np.all(c > 0))
        lr = np.log(c / cb) if ok else None
        ok = ok and float(lr.std()) > 0
        rows.append({"arm": fam, "kind": "draws", "n": int(c.size),
                     "ratio": float(np.exp(lr.mean())) if ok else None,
                     "p": float(sps.ttest_1samp(lr, 0.0).pvalue) if ok else None})
    signs = np.random.default_rng(R.BOOT_SEED).choice([-1.0, 1.0], (N_PERM, Y["band"].size))
    for arm in P_SINGLES:
        dlt = Y[arm] - Y["band"]
        null = np.abs(signs @ dlt) / dlt.size
        rows.append({"arm": arm, "kind": "single", "n": 1, "ratio": arms[arm]["c"] / cb if cb > 0 else None,
                     "p": (1 + int((null >= abs(dlt.mean())).sum())) / (N_PERM + 1)})
    q = iter(bh_adjust([r["p"] for r in rows if r["p"] is not None]))
    for r in rows:
        r["p_bh"] = float(next(q)) if r["p"] is not None else None
        r["bh_reject_q10"] = r["p_bh"] is not None and r["p_bh"] <= 0.10
    return rows


def exploratory(fams, arms, Y, N):
    Nb = N["bases"]
    em = fams["em"]
    q = [Nb[em["arms"][i]]["C_sum"] / Nb["band"]["C_sum"] for i in em["used"]]
    ratio = float(np.median(q)) if q else None
    iv = em["interval"]
    rule = None
    if ratio is not None and iv is not None and iv["theta"] is not None:     # gutenberg_gb2c_o1twin.py:149-154
        rule = ("MECHANISM-FAILS" if ratio <= 1.0 else "MECHANISM-EXPLAINS" if iv["lo"] <= ratio <= iv["hi"]
                else "MECHANISM-DIRECTIONAL")
    cost = {a: f["c"][i] for f in fams.values() for i, a in enumerate(f["arms"]) if f["c"][i] is not None}
    cost.update({a: v["c"] for a, v in arms.items()})
    trip = [("band", "band", "band_zt", "band_mean")]
    trip += [(f"{b}_s{s}", f"{b}_s{s}", f"{b}_zt_s{s}", f"{b}_mean_s{s}")
             for b in ("em", "rt") for s in range(len(fams[f"{b}_zt"]["arms"]))]
    decomp = []
    for name, z, zt, m in trip:
        cz, czt, cm = cost.get(z), cost.get(zt), cost.get(m)
        decomp.append({"arm": name, "zero": cz, "zero_text": czt, "mean": cm,
                       "prefix_part": None if cz is None or czt is None else cz - czt,
                       "text_mean_part": None if czt is None or cm is None else czt - cm})
    return {"dose": dose_curve(fams, arms, Nb),
            "gb2c_rule": {"N_em_over_band_C": ratio, "per_draw": q, "theta_E": iv, "label": rule,
                          "pooling": "median over counted EM draws (GB-2c pooled by median)"},
            "zero_vs_mean": decomp,
            "position_sets": {k: fams[f]["interval"] for k, f in (("theta_R", "rt"), ("theta_rtall", "rtall"),
                                                                  ("theta_E", "em"), ("theta_T", "emt"))
                              if f in fams},
            "table": p_table(fams, arms, Y)}


# =====================================================================================================
# Discovery phase (§9.4 step 5)
# =====================================================================================================

def discovery_side(run_dir, topup_dirs=(), r2_run_dir=None):
    run = load_run(run_dir, topup_dirs, r2_run_dir)
    jm, n, valid = run["jm"], run["n"], run["valid"]
    D = run["D"]
    Y, rows, _, own = split_Y(run, D)
    idx = boot_index(len(D))
    fams = {f: family_split(f, Y, rows, D, valid[f], n[f], idx, run["pivot"][f], own) for f in n}
    arms = arm_split(Y, rows, D, idx)
    leaks = noleak_scan(run["dir"]) + [f"{_rel(u['dir'])}: {x}" for u in run["ups"] for x in noleak_scan(u["dir"])]
    pb = {f: pseudo(fams[f], Y) for f in ("rt", "emt")}
    boot, boot_formed = boot_of(fams)
    dc = {"c_D": {a: arms[a]["c"] for a in ("band", "band_dup", "ident_mean", "topenergy32", "topsigma32_mean")},
          "c_D_draws": {f: fams[f]["c"] for f in fams},
          "Y_band_mean_D": [float(x) for x in Y["band_mean"]],
          "id_max": id_max(run["Y_R"]), "id_windows": "0-97", "boot": boot, "f_H2": pb["rt"]["f_H2"],
          "noleak": {"leaks": leaks}, "planned_draws": {s: n[f] for s, f in R.STAT_FAMILY.items()},
          "families": {s: {"s": fams[f]["s"], "D": len(fams[f]["used"])} for s, f in R.STAT_FAMILY.items()}}
    if run["ups"]:
        dc["c_D_band_R4"] = max(run["ups"], key=lambda u: u["crossjob"])["c_D_band"]
    g = R.gates(jm, dc, run["params"])
    for s, f in R.STAT_FAMILY.items():
        if g[f"G-DRAWS:{s}"]["value"]["valid"] != sum(valid[f]):
            raise RuntimeError(f"N5's draw validity for {f} ({sum(valid[f])}) differs from N1's G-DRAWS:{s} "
                               f"({g[f'G-DRAWS:{s}']['value']['valid']})")
    if run["ups"] and g["G-CROSSJOB"]["pass"] != all(u["counts"] for u in run["ups"]):
        raise RuntimeError("N5's pooling decision differs from N1's G-CROSSJOB")
    flag_brackets(fams, g)
    th = R.thresholds_from_controls(dc)
    th["f_H2_formed"] = pb["rt"]["formed"]
    formed = {"boot": boot_formed, "f_H2": pb["rt"]["formed"]}
    return run, Y, fams, arms, dc, g, th, pb, formed


def discovery(run_dir, topup_dirs=(), r2_run_dir=None, quiet=False):
    d = pathlib.Path(run_dir)
    inputs = input_hashes(d)
    run, Y, fams, arms, dc, g, th, pb, formed = discovery_side(d, topup_dirs, r2_run_dir)
    sha = write_json(d / "thresholds.json", th)
    N = N_section(run["arm_stats"], run["C"], run["D"], run["params"]["n_layers"])
    doc = {"label": "DISCOVERY", "phase": "discovery", "run": run["jm"]["run"], "run_dir": _rel(d),
           "windows": {"C": span(run["C"]), "D": span(run["D"]), "G-ID1/3": span(R_WIN)}, "inputs": inputs,
           "topup_inputs": {_rel(u["dir"]): input_hashes(u["dir"]) for u in run["ups"]},
           "topups": topup_record(run), "analysis": analysis_commit(), "thresholds_sha256": sha,
           "gates_input": dc, "gates": g, "valid": run["valid"], "n": run["n"], "formed": formed,
           "families": fams, "arms": arms, "statistics": stats_of(fams, arms, g["G-MDENOM"]["fires"]),
           "pseudo_band": pb, "noleak": dc["noleak"]["leaks"], "preflight": preflight(run, g), "N": N,
           "exploratory": exploratory(fams, arms, Y, N),
           "samples": bank_samples(d / "samples" / "discovery", fams)}
    write_json(d / "discovery.json", doc)
    write_json(d / "controls.json", {"phase": "discovery", "windows": doc["windows"], "gates": g})
    if not quiet:
        _print_discovery(doc, th, sha)
    return sha, doc


def _print_discovery(doc, th, sha):
    w = doc["windows"]
    print(f"REALIZEDNULL discovery (DISCOVERY, D = windows {w['D']}, C = {w['C']}; G-ID1/3 on {w['G-ID1/3']})")
    for u in doc["topups"]:
        print(f"  top-up {u['dir']}: families {u['families']} from slot {u['slot_offset']}, "
              f"|ln band ratio| {u['crossjob']:.5f}, {'pooled' if u['counts'] else 'NOT pooled (G-CROSSJOB)'}")
    for gid, r in doc["gates"].items():
        if not r["pass"]:
            print(f"  FAIL {gid}: {r['label']} (gating={r['gating']})")
    for stat in ("E", "M", "R", "T"):
        iv = doc["statistics"][stat]
        if iv is not None and iv["theta"] is not None:
            print(f"  θ_{stat} on D = {iv['theta']:.4f} [{iv['lo']:.4f}, {iv['hi']:.4f}]")
    if doc["statistics"]["Delta_M"] is not None:
        dm = doc["statistics"]["Delta_M"]
        print(f"  Δ_M on D = {dm['mean']:.5f} [{dm['lo']:.5f}, {dm['hi']:.5f}]")
    print(f"  f_H2 = {th['f_H2']}, eps_M = {th['eps_M']}, p_control_rule_at_1 = {th['p_control_rule_at_1']}, "
          f"h2_reachable_at_1.30 = {th['h2_reachable_at_1.30']}, top-up = {th['topup']}")
    for leak in doc["noleak"]:
        print(f"  G-NOLEAK LEAK: {leak}")
    print(f"thresholds.json sha256 {sha}")


# =====================================================================================================
# Unblind phase (§9.5 step 2)
# =====================================================================================================

def _iv(d):
    return None if d is None or d.get("theta", d.get("mean")) is None else d


def _gm(f, split="F"):
    c = [f[split]["c"][i] for i in f[split]["used"]]
    return float(np.exp(np.mean(np.log(c)))) if c and all(x > 0 for x in c) else None


def figure_blocks(doc):
    """F1–F5 (§10.3): the claim (title), the number and its interval, the null drawn on the panel, and the
    caption's raw costs. A block whose statistic was not formed has number None; the figures script raises."""
    fam, arm, num = doc["families"], doc["arms"], doc["numbers"]
    st, delta, label = num["stats"], num["delta"], doc["label"]
    cF = lambda a: arm[a]["F"]["c"]
    nF = doc["provenance"]["n_windows_F"]
    n_layers = len(doc["N"]["bases"]["band"]["C_layers"])
    gms = [f"{name} {_f(_gm(fam[f]), spec)}" for name, f, spec in (
        ("EM", "em", ".4f"), ("RT", "rt", ".4f"), ("EM_T", "emt", ".4f"), ("spec", "spec", ".4f"),
        ("RT_all", "rtall", ".4f"), ("Haar", "haar", ".5f")) if f in fam]
    raw = (f"Windows {doc['provenance']['windows_F']} ({nF} windows); costs c in nats/token, ppl in brackets: "
           f"none ppl {arm['none']['F']['ppl']:.3f}; band {cF('band'):.4f} ({arm['band']['F']['ppl']:.3f}); "
           f"band_mean {cF('band_mean'):.4f}; band_zt {cF('band_zt'):.4f}; geometric mean over counted draws: "
           f"{', '.join(gms)}.")
    out = {}
    r_ = _iv(st["R"])
    pi, xb = num["PI"], num["x_band"]
    out["F1"] = {
        "label": "CONFIRMATORY",
        "claim": None if r_ is None else (
            f"{label}: θ_R = {r_['theta']:.3f} [{r_['lo']:.3f}, {r_['hi']:.3f}] (RT/band, "
            f"{len(fam['rt']['F']['used'])} RT draws) against [1/δ, δ] = [{1 / delta:.3f}, {delta:.3f}]"),
        "number": None if r_ is None else r_["theta"], "interval": None if r_ is None else [r_["lo"], r_["hi"]],
        "null": {"haar_r": fam["haar"]["F"]["r"], "margin": [1 / delta, delta],
                 "rt_PI_ratio": None if pi is None else [math.exp(pi[0] - xb), math.exp(pi[1] - xb)]},
        "caption": raw + " Bars: per-draw 95% window-bootstrap intervals. Thick bar and diamond: decision "
                         "interval and θ. Dashed: RT 95% prediction interval for one draw. Hollow: the draw does "
                         "not count. ×: φ pivot. Ring: G-BRACKET flag on D."}
    if doc["gates"]["G-MDENOM"]["fires"]:
        dm = _iv(st["Delta_M"])
        out["F2"] = {"label": "CONFIRMATORY",
                     "claim": None if dm is None else (
                         f"Δ_M = {dm['mean']:.4f} [{dm['lo']:.4f}, {dm['hi']:.4f}] nats/token (EM_mean − band_mean)"
                         f" against ε_M = {num['eps_M']:.4f}; G-MDENOM fired; label {label}"),
                     "number": None if dm is None else dm["mean"],
                     "interval": None if dm is None else [dm["lo"], dm["hi"]]}
    else:
        m_ = _iv(st["M"])
        out["F2"] = {"label": "CONFIRMATORY",
                     "claim": None if m_ is None else (
                         f"θ_M = {m_['theta']:.3f} [{m_['lo']:.3f}, {m_['hi']:.3f}] (EM/band under mean-ablation)"
                         f" against δ = {delta:.3f}; label {label}"),
                     "number": None if m_ is None else m_["theta"],
                     "interval": None if m_ is None else [m_["lo"], m_["hi"]]}
    out["F2"]["null"] = {"haar_c": fam["haar"]["F"]["c"], "haar_mean_c": fam["haar_mean"]["F"]["c"],
                         "eps_M": num["eps_M"]}
    out["F2"]["caption"] = raw + (" Points: per-draw costs under zero-ablation, zero-ablation at text "
                                  "positions only, and mean-ablation; band costs as horizontal ticks; Haar "
                                  "draws under each operation are the floor.")
    dose = doc["exploratory"]["F"]["dose"]
    out["F3"] = {"label": "EXPLORATORY",
                 "claim": None if dose["b"] is None else (
                     f"dose slope b = {dose['b']:.2f} [{dose['b_ci'][0]:.2f}, {dose['b_ci'][1]:.2f}] for ln c on "
                     f"ln N over {dose['n_fit']} RT-family draws; band N_eq/N = {_f(dose['N_eq_over_N_band'], '.3f')}"),
                 "number": dose["b"], "interval": dose["b_ci"],
                 "null": {"slope": 0.0, "haar": [p for p in dose["placed"] if p["family"] == "haar"]},
                 "caption": raw + f" N: realized query perturbation summed over the {n_layers} layers, on T, on "
                                  f"windows {doc['provenance']['windows_C']} (squared query units). Line: "
                                  "least-squares fit over the RT, RT_half and RT2x draws whose cost interval "
                                  "excludes 0."}
    Nb = doc["N"]["bases"]
    nb_c, nb_d = Nb["band"]["C_sum"], Nb["band"]["D_sum"]
    rt_used = [a for i, a in enumerate(fam["rt"]["F"]["arms"]) if i in fam["rt"]["F"]["used"]]
    rtC = [Nb[a]["C_sum"] / nb_c for a in rt_used]
    rtD = [Nb[a]["D_sum"] / nb_d for a in rt_used]
    emtC = [Nb[a]["C_sum"] / nb_c for i, a in enumerate(fam["emt"]["F"]["arms"]) if i in fam["emt"]["F"]["used"]]
    out["F4"] = {"label": "DISCOVERY",
                 "claim": None if not rtC else (
                     f"RT draws match the band's summed N on C: median ratio {np.median(rtC):.4f}, range "
                     f"[{min(rtC):.4f}, {max(rtC):.4f}] over {len(rtC)} draws; on D [{min(rtD):.4f}, {max(rtD):.4f}]"),
                 "number": float(np.median(rtC)) if rtC else None,
                 "interval": [min(rtC), max(rtC)] if rtC else None,
                 "null": {"emt_ratio_C": emtC, "tolerance": {"construct": 0.005, "G-MATCH": 0.01, "G-GEN": 0.05}},
                 "caption": f"N(band) summed over layers on T: {nb_c:.4g} on C (windows "
                            f"{doc['provenance']['windows_C']}), {nb_d:.4g} on D ({doc['provenance']['windows_D']}); "
                            f"heavy layers (≥ 1% of N*): {doc['N']['heavy_layers']}. EM_T draws are matched "
                            "on text input energy, not on N."}
    pf = doc["preflight"]
    p_none = pf["ppl_w0_97"]["none"]
    if "G14-PRE" in pf:                                  # session 2 (§3.8, §6.1 G14-PRE)
        g14 = pf["G14-PRE"]
        gv, gb3 = g14["value"], g14["value"]["rows"]["none"]["gb3_ppl"]
        tol = gv["ppl_rel_tol"]
        out["F5"] = {"label": "DISCOVERY",
                     "claim": (f"ppl(none) on windows 0–97 = {p_none:.4f} against GB-3's {gb3:.4f}; band ΔNLL "
                               f"{gv['band_dnll']['dnll']:.5f} against {gv['band_dnll']['gb3']:.5f}; E/C "
                               f"{gv['E_over_C']['E_over_C']:.3f} against {gv['E_over_C']['gb3']:.3f} (G14-PRE "
                               f"{'passes' if g14['pass'] else 'fails'}); native mask mode {pf['native_mode']}"),
                     "number": p_none, "interval": [gb3 * (1 - tol), gb3 * (1 + tol)],
                     "null": {"gb3_ppl_none": gb3, "rel_by_arm": {a: r["rel"] for a, r in gv["rows"].items()}},
                     "caption": ("Text probe: d_before {d_before:.3g}, d_after {d_after:.3g}; ").format(
                         **pf["probes"]["native"]) + "text-only model, no image block (§3.8); forced masks "
                                                     f"{pf['forced_masks']}."}
        return out
    out["F5"] = {"label": "DISCOVERY",
                 "claim": (f"ppl(none) on windows 0–97 = {p_none:.4f} against GB-1's {pf['gb1_ppl_none']:.4f} "
                           f"(G-PRE1 {'passes' if pf['G-PRE1']['pass'] else 'fails'}); native mask mode "
                           f"{pf['native_mode']}; decision mode {pf['decision_mode']}"),
                 "number": p_none, "interval": pf["pre1_band"],
                 "null": {"gb1_ppl_none": pf["gb1_ppl_none"], "frozen_band": pf["frozen_band"]},
                 "caption": ("Text probe: d_before {d_before:.3g}, d_after {d_after:.3g}; image probe: r_prior "
                             "{r_prior:.3g}, r_self {r_self:.3g}; ").format(**pf["probes"]["native"])
                            + f"image_sees_text {pf['image_sees_text']}; forced masks {pf['forced_masks']}, "
                              f"self-tests {pf['selftest']}."}
    return out


def label_of(path, doc):
    """The registry label of one number in verdict.json, from where it sits (§10.4)."""
    parts = re.split(r"[.\[]", path)
    top = parts[0]
    if top == "numbers":
        return "DISCOVERY" if parts[1] in ("delta", "eps_M", "power") else "CONFIRMATORY"
    if top == "gates":
        gid = parts[1]
        if gid.startswith("G-BOOT:"):
            return "CONFIRMATORY"
        if gid in ("G-ID1", "G-ID3"):
            return "CONFIRMATORY" if doc["gates"][gid]["value"]["windows"] == "98-195" else "DISCOVERY"
        return "DISCOVERY"
    if top in ("families", "arms"):
        name, split = parts[1], parts[2]
        if split == "D":
            return "DISCOVERY"
        keep = R.STAT_FAMILY.values() if top == "families" else CONFIRMATORY_ARMS
        return "CONFIRMATORY" if name in keep else "EXPLORATORY"
    if top == "exploratory":
        return "DISCOVERY" if parts[1] == "D" else "EXPLORATORY"
    if top == "figures":
        return doc["figures"][parts[1]]["label"]
    return {"discovery_statistics": "DISCOVERY", "N": "DISCOVERY", "preflight": "DISCOVERY", "topups": "DISCOVERY",
            "systematic": "CONFIRMATORY", "samples": "CONFIRMATORY", "provenance": "CONFIRMATORY"}[top]


def registry(doc, verdict_sha, inputs_D, inputs_F):
    sets = {"DISCOVERY": inputs_D, "CONFIRMATORY": {**inputs_D, **inputs_F}, "EXPLORATORY": {**inputs_D, **inputs_F}}
    rows = []
    for p, v in numbers(doc):
        lab = label_of(p, doc)
        rows.append({"path": p, "value": v, "label": lab, "script": SCRIPT, "inputs": lab})
    figs = [{"figure": k, "label": b["label"], "script": FIG_SCRIPT, "inputs": {"verdict.json": verdict_sha}}
            for k, b in doc["figures"].items()]
    return {"script": SCRIPT, "analysis": doc["provenance"]["analysis"], "labels": LABELS,
            "input_sets": sets, "verdict.json": verdict_sha, "rows": rows, "figures": figs}


def unblind(run_dir, sha, topup_dirs=(), r2_run_dir=None, journal=JOURNAL, quiet=False):
    d = pathlib.Path(run_dir)
    seal_check(d, sha, journal)                                    # G-SEAL: nothing under sealed/ before this
    disc = read_json(d / "discovery.json")
    now = {"inputs": input_hashes(d), "topup_inputs": {_rel(t): input_hashes(t) for t in topup_dirs}}
    for key in ("inputs", "topup_inputs"):
        if now[key] != disc[key]:
            raise RuntimeError(f"run files ({key}) changed since the discovery phase, or the --topup-run-dir list "
                               "differs from discovery's")
    th = read_json(d / "thresholds.json")
    redo = {**R.thresholds_from_controls(disc["gates_input"]), "f_H2_formed": disc["formed"]["f_H2"]}
    if json.loads(json.dumps(redo)) != th:
        raise RuntimeError("thresholds.json does not follow from discovery.json's gate inputs")
    run = load_run(d, topup_dirs, r2_run_dir)
    if run["valid"] != disc["valid"] or json.loads(json.dumps(topup_record(run))) != disc["topups"]:
        raise RuntimeError("draw validity or the top-up pooling differs from the discovery phase")
    inputs_F = {"sealed/window_nll_confirm.jsonl": sha256_file(d / "sealed" / "window_nll_confirm.jsonl")}
    inputs_F.update({f"{_rel(u['dir'])}/sealed/window_nll_confirm.jsonl":
                     sha256_file(u["dir"] / "sealed" / "window_nll_confirm.jsonl") for u in run["ups"] if u["arms"]})
    Y, rows, wf, own = split_Y(run, sealed=True)
    idx = boot_index(len(wf))
    fams = {f: family_split(f, Y, rows, wf, run["valid"][f], run["n"][f], idx, run["pivot"][f], own)
            for f in run["n"]}
    for f in fams:
        fams[f]["bracket_flagged"] = disc["families"][f]["bracket_flagged"]        # G-BRACKET reads D
    arms = arm_split(Y, rows, wf, idx)
    boot, boot_formed = boot_of(fams)
    dc = {**disc["gates_input"], "id_max": id_max(Y), "id_windows": "98-195", "boot": boot}
    g = R.gates(run["jm"], dc, run["params"])
    for gid in ("G-ID1", "G-ID3"):                     # a failure on 0–97 stands: the hook is not an identity
        if not disc["gates"][gid]["pass"]:
            g[gid] = disc["gates"][gid]
    st = stats_of(fams, arms, g["G-MDENOM"]["fires"])
    v = R.verdict(st, g, th, run["params"])
    expl_F = exploratory(fams, arms, Y, disc["N"])
    sdir = d / "sealed" / "samples"
    samples = bank_samples(sdir, fams)
    inputs_F.update({f"sealed/samples/{a}.json": sha256_file(sdir / f"{a}.json") for a in samples})
    sysm = {}
    for stat in ("E", "M", "R", "T"):
        a, b = _iv(st[stat]), _iv(disc["statistics"][stat])
        sysm[stat] = None if a is None or b is None else abs(math.log(a["theta"]) - math.log(b["theta"]))
    doc = {"phase": "unblind", "label": v["label"], "notes": v["notes"], "numbers": v["numbers"], "gates": g,
           "formed": {"boot": boot_formed, "f_H2": disc["formed"]["f_H2"]}, "topups": disc["topups"],
           "families": {f: {"D": disc["families"][f], "F": fams[f]} for f in fams},
           "arms": {a: {"D": disc["arms"][a], "F": arms.get(a)} for a in disc["arms"]},
           "discovery_statistics": disc["statistics"], "systematic": sysm, "N": disc["N"],
           "preflight": disc["preflight"], "exploratory": {"D": disc["exploratory"], "F": expl_F},
           "samples": samples,
           "provenance": {"run": run["jm"]["run"], "run_dir": _rel(d),
                          "job_commit": run["env"]["provenance"]["commit_sha"], "analysis": analysis_commit(),
                          "thresholds_sha256": sha, "windows_C": disc["windows"]["C"],
                          "windows_D": disc["windows"]["D"], "windows_F": f"{wf[0]}-{wf[-1]}", "n_windows_F": len(wf)}}
    doc["figures"] = figure_blocks(doc)
    vsha = write_json(d / "verdict.json", doc)
    write_json(d / "exploratory.json", {"label": "EXPLORATORY", "D": disc["exploratory"], "F": expl_F})
    inputs_D = {**disc["inputs"], **{f"{k}/{f}": h for k, hs in disc["topup_inputs"].items() for f, h in hs.items()}}
    write_json(d / "registry.json", registry(doc, vsha, inputs_D, inputs_F))
    if not quiet:
        print(f"REALIZEDNULL verdict: {v['label']}  notes: {v['notes']}  (stopped at {v['numbers']['stopped_at']})")
        for stat in ("E", "M", "Delta_M", "R", "T"):
            iv = _iv(st[stat])
            if iv is not None:
                c = iv.get("theta", iv.get("mean"))
                print(f"  {stat} on F = {c:.5f} [{iv['lo']:.5f}, {iv['hi']:.5f}]")
    return doc


# =====================================================================================================
# Synthetic run directories in N3's format (§9.3 step 5)
# =====================================================================================================

NW, NTOK = 196, 511
SYN_ARGS = {"n_windows": NW, "n_construct": 32, "draws_em": 40, "draws_spec": 5, "draws_haar": 5, "draws_rt": 40,
            "draws_rtall": 5, "draws_dose": 3, "draws_emt": 40, "draws_zt": 5, "draws_mean_rt": 5,
            "draws_mean_spec": 3, "draws_mean_haar": 3, "topup_families": "", "slot_offset": 0, "seed": 20261101,
            "mask": "native", "forced_masks": "on", "smoke": False}
SYN_PROBES = {"causal": (0.0, 1.5, 0.0, 0.2), "bidir": (0.9, 1.5, 0.04, 0.2), "prefixlm": (0.0, 1.5, 0.04, 0.2),
              "unresolved": (0.01, 1.5, 0.0, 0.2)}
SYN_N = {"band": 1.0, "em": 2.6, "emt": 1.8, "rt": 1.0, "rthalf": 0.5, "rt2x": 2.0, "rtall": 1.02, "haar": 0.05,
         "spec": 2.4}
SYN_Q = {"rt": ("N_T", 1.0), "rtall": ("N_all", 1.0), "rthalf": ("N_T", 0.5), "rt2x": ("N_T", 2.0), "emt": ("E_T", 1.0)}
THETA_D = {"E": 2.9, "M": 2.9, "R": 1.0, "T": 2.9}


def _z(n):
    z = sps.norm.ppf((np.arange(n) + 0.5) / n)
    return (z - z.mean()) / z.std(ddof=1)


def _syn_record(fam, s, z, prof):
    N = list(SYN_N[fam] * prof * (1 + 0.001 * z))
    return {"N": N, "N_sum": float(np.sum(N)), "family": ["top"] * 18, "m": [64] * 18, "draws": [1] * 18,
            "pivot": False, "matched": True, "reachable": True, "unreachable_layers": [], "redraw": 0,
            "exhausted": False, "seconds": 0.1, "fail_reason": None, "family_name": fam, "slot": s, "base_seed": 0,
            "wall_seconds": 0.1}


def _syn_state(plant):
    """Planted per-window Y for every arm (draw d of a planted family costs θ·exp(s·z_d) times the band in every
    window, z_d standardized normal quantiles, so θ and sd(ln r) are exact on each split) and the job-side
    records. _syn_write sets the C windows of the banked-basis arms so their ΔNLL on 0–97 equals GB-1's
    (G-PRE2–4)."""
    w = np.arange(NW)
    sb, sm = 1 + 0.2 * np.sin(w), 1 + 0.2 * np.cos(w)
    Y = {}

    def put(arm, cD, cF, shape):
        Y[arm] = np.concatenate([cD * shape[:F0], cF * shape[F0:]])

    for a in ("ident_zero", "ident_mean"):
        put(a, 0.0, 0.0, sb)
    put("band", 0.15, 0.15, sb)
    put("band_dup", 0.15, 0.15, sb)
    put("band_zt", 0.12, 0.12, sb)
    put("band_mean", 0.0 if plant.get("mdenom") else 0.10, 0.0 if plant.get("mdenom") else 0.10, sm)
    for a, c in (("topenergy32", 6.2), ("topsigma32", 4.1), ("bottomsigma32", 5e-4), ("anti32", 4.08)):
        put(a, c, c, sb)
    for a, c in (("topenergy32_mean", 0.5), ("topsigma32_mean", 2.0)):
        put(a, c, c, sm)
    fams = {"em": (0.15, sb, 40, "E"), "em_mean": (0.10, sm, 40, "M"), "rt": (0.15, sb, 40, "R"),
            "emt": (0.15, sb, 40, "T"), "spec": (0.39, sb, 5, None), "rtall": (0.153, sb, 5, None),
            "rthalf": (0.075, sb, 3, None), "rt2x": (0.30, sb, 3, None), "haar": (0.0075, sb, 5, None),
            "em_zt": (0.30, sb, 5, None), "rt_zt": (0.12, sb, 5, None), "rt_mean": (0.10, sm, 5, None),
            "spec_mean": (0.25, sm, 3, None), "haar_mean": (0.004, sm, 3, None)}
    for fam, (lvl, shape, n, stat) in fams.items():
        tF, sF = plant.get("F", {}).get(stat, (THETA_D[stat], 0.10)) if stat else (1.0, 0.05)
        tD, sD = (THETA_D[stat], plant.get("sD", {}).get(stat, sF)) if stat else (1.0, 0.05)
        for i, z in enumerate(_z(n)):
            put(f"{fam}_s{i}", lvl * tD * math.exp(sD * z), lvl * tF * math.exp(sF * z), shape)
    if plant.get("mdenom"):
        for i, c in enumerate(plant["em_mean_c"]):
            Y[f"em_mean_s{i}"][F0:] = c
    if "rt_D_logs" in plant:
        for i, x in enumerate(plant["rt_D_logs"]):
            Y[f"rt_s{i}"][:F0] = 0.15 * math.exp(x) * sb[:F0]
    for a, c in (("none_causal", 0.0), ("none_bidir", 0.4), ("none_prefixlm", 0.01)):
        Y[a] = np.full(F0, c)
    prof = np.concatenate([[1e-4], np.linspace(1.0, 3.0, 17)])
    cons, match, gen = {}, {}, {}
    for fam, n in (("rt", 40), ("rtall", 5), ("rthalf", 3), ("rt2x", 3), ("emt", 40)):
        for s, z in enumerate(_z(n)):
            name = f"{fam}_s{s}"
            cons[name] = _syn_record(fam, s, z, prof)
            match[name] = gen[name] = 1.0
    env = {"transformers": "5.9.0", "torch": "2.12.0", "numpy": "2.4.6", "cuda": "12.8", "gpu_name": "NVIDIA L4",
           "instance_type": "g6.xlarge", "_attn_implementation": "eager", "mask": "native", "forced_masks": "on",
           "args": dict(SYN_ARGS), "provenance": {"program": "realizednull", "commit_sha": "synthetic"},
           "base": f"{R.PG1_BASE}@synthetic"}
    return {"Y": Y, "ppl_none": plant.get("ppl_none", R.GB1_PPL_Q["none"]), "pre": dict(plant.get("pre", {})),
            "env": env, "native": "causal", "cons": cons, "match": match, "gen": gen,
            "ematch": {s: [0.0205] * 18 if s >= 3 else None for s in range(40)}, "prof": prof,
            "band_q": {"N_T": prof, "N_all": 1.5 * prof, "E_T": 0.3 * prof}, "readout_missing": None,
            "plant_metrics": {}}


def _syn_probe(case):
    d_before, d_after, r_prior, r_self = SYN_PROBES[case]
    return {"d_before": d_before, "d_after": d_after, "r_prior": r_prior, "r_self": r_self, "image_sees_text": False,
            "mode": R.mask_probe_verdict(d_before, d_after, r_prior, r_self)}


def _syn_sample(arm, op, wins):
    """One §10.1 sample file: three windows through N1's sample_record (with role) and N3's right/wrong examples."""
    tgt, top_n, top_a = [5, 6, 7], [5, 9, 7], [5, 9, 9]
    p_n, p_a = [0.6, 0.2, 0.5], [0.5, 0.1, 0.4]
    s_n, s_a = ["▁a", "▁x", "▁c"], ["▁a", "▁x", "▁x"]
    recs = []
    for role, w in zip(("max", "min", "common"), wins):
        window = {"index": w, "text_seen": f"<image>×256 <bos> synthetic window {w} a b c\n", "n_text": 4,
                  "target_ids": tgt, "target_strs": ["▁a", "▁b", "▁c"]}
        recs.append({"role": role, **R.sample_record(window, np.log(p_n), np.log(p_a), (top_n, s_n, [0.6, 0.3, 0.5]),
                                                     (top_a, s_a, [0.5, 0.3, 0.45]))})

    def ex(i):
        return {"window": wins[2], "scored_index": i, "position": 257 + i, "target_id": tgt[i],
                "target": ["▁a", "▁b", "▁c"][i], "logp_target_none": math.log(p_n[i]), "top1_none": s_n[i],
                "p_top1_none": [0.6, 0.3, 0.5][i], "right_none": top_n[i] == tgt[i],
                "logp_target_arm": math.log(p_a[i]), "top1_arm": s_a[i], "p_top1_arm": [0.5, 0.3, 0.45][i],
                "right_arm": top_a[i] == tgt[i]}
    return {"arm": arm, "op": op, "basis": arm, "basis_source": "synthetic", "seed": None, "basis_sha256": None,
            "before_model": "synthetic", "after_model": "synthetic", "windows": recs,
            "examples": {"arm": {"right": ex(0), "wrong": ex(1)}, "none": {"right": ex(0), "wrong": ex(1)}}}


def _rv(summ, gm, gg, gem, D):
    """N3's readout_validity: a part with any missing number is None (G-READOUT)."""
    def present(x):
        return x if all(v is not None for _, v in leaves(x)) and x != {} else None
    c = lambda a: summ.get(a, {}).get(wkey("c", D))
    y = lambda a: summ.get(a, {}).get(wkey("max_abs_Y", R_WIN))
    identity = {wkey("max_abs_Y_ident_zero", R_WIN): y("ident_zero"), wkey("max_abs_Y_ident_mean", R_WIN):
                y("ident_mean"), wkey("c_band", D): c("band"), wkey("c_band_dup", D): c("band_dup")}
    pz = {wkey("c_topenergy32", D): c("topenergy32"),
          wkey("c_haar", D): {a: c(a) for a in summ if re.fullmatch(r"haar_s\d+", a)} or None}
    pm = {wkey("c_topsigma32_mean", D): c("topsigma32_mean"),
          wkey("c_haar_mean", D): {a: c(a) for a in summ if re.fullmatch(r"haar_mean_s\d+", a)} or None}
    part = lambda fit, pos: {"fit": present(fit), "positive_control": present(pos), "identity": present(identity)}
    return {"E": part({"G-EMATCH": gem}, pz), "M": part({"G-EMATCH": gem}, pm),
            "R": part({"G-MATCH": gm["rt"], "G-GEN": gg["rt"]}, pz),
            "T": part({"G-MATCH": gm["emt"], "G-GEN": gg["emt"]}, pz)}


def _syn_write(d, st):
    """Write a run directory as N3 writes out/ (plus job.log beside it), job_metrics in N1's shapes."""
    for sub in ("sealed/samples", "samples/discovery"):
        (d / sub).mkdir(parents=True)
    w = np.arange(NW)
    nll_none = NTOK * (math.log(st["ppl_none"]) + 0.05 * (np.cos(w) - np.cos(w[:F0]).mean()))
    Y = st["Y"]
    C, D = splits(st["env"]["args"]["n_construct"])
    nc = len(C)
    for arm, gb1 in R.PRE_ARMS.items():
        if arm in Y:
            t = st["pre"].get(arm, math.log(R.GB1_PPL_Q[gb1] / R.GB1_PPL_Q["none"]))
            Y[arm][:nc] = (F0 * t - Y[arm][nc:F0].sum()) / nc
    ok = {n: r["matched"] and not r["exhausted"] for n, r in st["cons"].items()}
    skip = {n for n, good in ok.items() if not good}
    skip |= {f"rt_{k}_s{n.split('_s')[1]}" for n in skip if n.startswith("rt_s") for k in ("zt", "mean")}
    if st["env"]["forced_masks"] == "off":
        skip |= set(K1)
    order = ["none"] + [a for a in K1 if a in Y and a not in skip] + [a for a in Y if a not in K1 and a not in skip]
    nll = {"none": nll_none}
    nll.update({a: nll_none[:Y[a].size] + Y[a] * NTOK for a in order[1:]})
    op = {a: "none" if a == "none" or a in K1 else "mean" if "mean" in a else "zero_text" if "_zt" in a else "zero"
          for a in order}
    summ = {}
    with open(d / "window_nll_rd.jsonl", "w") as frd, open(d / "sealed" / "window_nll_confirm.jsonl", "w") as fs:
        for a in order:
            x = nll[a]
            frd.write(json.dumps({"arm": a, "op": op[a], "windows": R_WIN, "nll_sum": list(x[:F0]),
                                  "ntok": [NTOK] * F0}) + "\n")
            if x.size > F0:
                fs.write(json.dumps({"arm": a, "op": op[a], "windows": list(range(F0, NW)),
                                     "nll_sum": list(x[F0:]), "ntok": [NTOK] * (NW - F0)}) + "\n")
            y = G.dnll_per_window(x[:F0], nll_none[:F0], [NTOK] * F0)
            summ[a] = {wkey("ppl", R_WIN): math.exp(x[:F0].sum() / (NTOK * F0)),
                       wkey("dnll", R_WIN): (x[:F0].sum() - nll_none[:F0].sum()) / (NTOK * F0),
                       wkey("max_abs_Y", R_WIN): float(np.max(np.abs(y))), wkey("c", D): float(y[nc:].mean())}
    for a, extra in st["plant_metrics"].items():
        summ[a].update(extra)
    slots = sorted(st["ematch"])
    ematch = [None if st["ematch"][s] is None else [{"e_target": 0.02, "e_realized": e} for e in st["ematch"][s]]
              for s in slots]
    gem = {"n": sum(r is not None for r in ematch), "n_pass": sum(
        r is not None and all(abs(x["e_realized"] - 0.02) <= 0.002 for x in r) for r in ematch)}
    jm_c, jm_v, jm_g, gm, gg = {}, {}, {}, {}, {}
    for fam, (q, dose) in SYN_Q.items():
        names = sorted((n for n, r in st["cons"].items() if r["family_name"] == fam), key=lambda n: st["cons"][n]["slot"])
        ref = dose * st["band_q"][q]
        jm_c[fam] = [st["cons"][n] for n in names]
        jm_v[fam] = [{"N": list(st["match"][n] * ref), "targets": list(ref)} if ok[n] else None for n in names]
        jm_g[fam] = [{"N_sum": 100.0 * st["gen"][n], "target_sum": 100.0} if ok[n] else None for n in names]
        gm[fam] = {"n": len(names) or None, "n_pass": sum(ok[n] and abs(st["match"][n] - 1) <= 0.01 for n in names)}
        gg[fam] = {"n": len(names) or None, "n_pass": sum(ok[n] and abs(st["gen"][n] - 1) <= 0.05 for n in names)}
    rv = _rv(summ, gm, gg, gem, D)
    if st["readout_missing"]:
        stat, key = st["readout_missing"]
        rv[stat][key] = None
    env = st["env"]
    native = _syn_probe(st["native"])
    probes = {"native": native}
    if env["forced_masks"] == "on":
        probes["forced"] = {m: {**_syn_probe(m), "pass": True} for m in R.MODES}
    jm = {"env": {k: env[k] for k in R.ENV_KEYS + ("_attn_implementation",)}, "mask": env["mask"],
          "mask_probe": {"native": _probe(native), "forced_masks": env["forced_masks"],
                         "forced": {m: _probe(p) for m, p in probes.get("forced", {}).items()}},
          "ematch": ematch, "construction": jm_c, "verify_C": jm_v, "gen_D": jm_g,
          "ppl_R": {a: s[wkey("ppl", R_WIN)] for a, s in summ.items()}, "readout_validity": rv}
    a = env["args"]
    skipped = {x: "synthetic: basis not constructed" for x in sorted(skip)}
    metrics = {"program": "realizednull", "job": "realizednull_pg1", "smoke": False, "mask": env["mask"],
               "forced_masks": env["forced_masks"], "topup_families": a["topup_families"],
               "slot_offset": a["slot_offset"], "n_windows": NW, "corpus": {}, "provenance": env["provenance"],
               "stopped": None, "gates": {}, "arms": summ, "arms_done": order, "skipped": skipped,
               "readout_validity": rv, "job_metrics": jm}
    write_json(d / "metrics.json", metrics)
    write_json(d / "env.json", env)
    write_json(d / "mask_probe.json", probes)
    perC, perD = {}, {}
    for b in ["band"] + [x for x in order if re.fullmatch(r"(em|emt|rt|rthalf|rt2x|rtall|haar|spec)_s\d+", x)]:
        fam, s = (b.rsplit("_s", 1)[0], int(b.rsplit("_s", 1)[1])) if b != "band" else ("band", 0)
        N = list(st["cons"][b]["N"]) if b in st["cons"] else list(SYN_N[fam] * st["prof"] * (1 + 0.002 * (s % 7)))
        perC[b] = {"N_T": N, "N_T_sum": float(np.sum(N)), "E_T_sum": 0.3 * float(np.sum(N))}
        perD[b] = {"N_T_sum": 1.01 * float(np.sum(N))}
    write_json(d / "arm_stats.json", {"per_basis": {wkey("C", C): perC, wkey("D", D): perD},
                                      "construction": st["cons"],
                                      wkey("band_hook", C): {k: list(v) for k, v in st["band_q"].items()}})
    cover = {}
    for x in order:
        write_json(d / "samples" / "discovery" / f"{x}.json", _syn_sample(x, op[x], [nc + 1, nc + 2, nc]))
        cover[x] = {"open": f"samples/discovery/{x}.json"}
        if nll[x].size > F0:
            write_json(d / "sealed" / "samples" / f"{x}.json", _syn_sample(x, op[x], [99, 100, 98]))
            cover[x]["sealed"] = f"sealed/samples/{x}.json"
    write_json(d / "samples" / "coverage.json", {"arms": cover, "skipped": skipped})
    write_json(d / "progress.json", {"stage": "arms", "arm": order[-1], "arms_done": order, "n_done": len(order),
                                     "n_arms": len(order), "skipped": skipped, "utc": "synthetic"})
    (d / "events.jsonl").write_text("".join(json.dumps({"stage": s, "utc": "synthetic"}) + "\n"
                                            for s in ("start", "model_load", "model_loaded", "done")))
    (d / "job.log").write_text("".join(f"[realizednull] {x} op={op[x]} " + " ".join(
        f"{k}={v:.6g}" for k, v in sorted(summ[x].items())) + "\n" for x in order) + "REALIZEDNULL_PG1_OK\n")


def build_synthetic(d, plant):
    st = _syn_state(plant)
    for edit in plant.get("edits", ()):
        edit(st)
    _syn_write(pathlib.Path(d), st)


def build_topup(d, family, offset=40, n=20, theta=1.0, s=0.30, band_scale=1.0):
    """A synthetic top-up run (R4, §6.5) as N3's roster writes it: none, K1, band, band_dup, band_mean and
    the identity arms, plus `n` new draws of the listed family at slots offset … offset + n − 1. band_scale
    multiplies the band's cost on D (G-CROSSJOB's failing input)."""
    st = _syn_state({})
    keep = ("band", "band_dup", "band_mean", "ident_zero", "ident_mean") + K1
    w = np.arange(NW)
    sb, sm = 1 + 0.2 * np.sin(w), 1 + 0.2 * np.cos(w)
    Y = {a: st["Y"][a] for a in keep}
    Y["band"][st["env"]["args"]["n_construct"]:F0] *= band_scale
    level = {"em": (0.435, sb), "em_mean": (0.29, sm), "rt": (0.15, sb), "emt": (0.435, sb)}
    for fam in TOPUP_FAMS[family]:
        lvl, shape = level[fam]
        for i, z in enumerate(_z(n)):
            Y[f"{fam}_s{offset + i}"] = lvl * theta * math.exp(s * z) * shape
    st["Y"] = Y
    st["cons"] = ({f"{family}_s{offset + i}": {**_syn_record(family, offset + i, z, st["prof"])}
                   for i, z in enumerate(_z(n))} if family in ("rt", "emt") else {})
    st["match"] = st["gen"] = {k: 1.0 for k in st["cons"]}
    st["ematch"] = {offset + i: [0.0205] * 18 for i in range(n)} if family in ("em", "em_mean") else {}
    st["env"]["args"].update(topup_families=family, slot_offset=offset)
    _syn_write(pathlib.Path(d), st)


# --- edits: each changes one thing on a baseline that passes every gate ---------------------------------

def _set_env(**kw):
    return lambda st: st["env"].update(kw)


def _Y(arm, lo, hi, value):
    def edit(st):
        st["Y"][arm][lo:hi] = value
    return edit


def _scale(arm, lo, hi, factor):
    def edit(st):
        st["Y"][arm][lo:hi] *= factor
    return edit


def _draws(fam, slots, lo, hi, value):
    def edit(st):
        for s in slots:
            st["Y"][f"{fam}_s{s}"][lo:hi] = value
    return edit


def _noisy_F(arm, c):
    """A draw whose window-resampled mean cost on F is non-positive in about a third of replicates (G-BOOT)."""
    def edit(st):
        u = np.sin(7.0 * np.arange(NW - F0))
        st["Y"][arm][F0:] = c + 0.5 * (u - u.mean()) / u.std()
    return edit


def _cons(fam, slots, **kw):
    def edit(st):
        for s in slots:
            st["cons"][f"{fam}_s{s}"].update(kw)
    return edit


def _match(fam, slots, v, which="match"):
    def edit(st):
        for s in slots:
            st[which][f"{fam}_s{s}"] = v
    return edit


def _ematch(slots, layer, value):
    def edit(st):
        for s in slots:
            st["ematch"][s][layer] = value
    return edit


def _mask(native, forced_masks):
    def edit(st):
        st["native"] = native
        st["env"]["forced_masks"] = forced_masks
    return edit


def _readout(stat, key):
    def edit(st):
        st["readout_missing"] = (stat, key)
    return edit


def _plant_metric(arm, key, value):
    def edit(st):
        st["plant_metrics"].setdefault(arm, {})[key] = value
    return edit


INV = 1 / 1.3
_PSEUDO_X = 0.05 * np.random.default_rng(3).standard_normal(40)
_PSEUDO_X[:3], _PSEUDO_X[3:6] = 1.0, -1.0
UNREACH = {f: _cons(f, range({"rt": 40, "emt": 40, "rtall": 5}.get(f, 3)), reachable=False, matched=False,
                    unreachable_layers=[0]) for f in ("rt", "emt", "rthalf", "rt2x", "rtall")}
T_Q = ["T-QUANTITY"]

# name → (plant, expected label, expected notes, gate checked in the unblind gates or None)
# The §6.4 branch cases mirror N2's VERDICT_CASES; the gate cases feed each gate one registered failing input.
CASES = {
    "RUN-DOES-NOT-COUNT": ({"edits": [_set_env(_attn_implementation="sdpa")]}, "RUN-DOES-NOT-COUNT (G-ENV)", [],
                           "G-ENV"),
    "E-DOES-NOT-COUNT": ({"edits": [_ematch(range(3, 12), 0, 0.03)]}, "E-DOES-NOT-COUNT (G-DRAWS:E)", [], "G-DRAWS:E"),
    "H0-WINDOWS": ({"F": {"E": (1.0, 0.10)}}, "H0-WINDOWS", [], None),
    "INCONCLUSIVE-E": ({"F": {"E": (1.14, 0.10)}}, "INCONCLUSIVE-E", [], None),
    "UNDERPOWERED-E": ({"F": {"E": (1.14, 0.10)}, "sD": {"E": 1.0}}, "UNDERPOWERED-E", [], None),
    "M-DOES-NOT-COUNT": ({"edits": [_Y("topsigma32_mean", 32, F0, 25.0)]}, "CONTROL-RULE",
                         ["M-DOES-NOT-COUNT (G-MEANPOS)"] + T_Q, "G-MEANPOS"),
    "H0-MEAN (theta_M)": ({"F": {"M": (1.0, 0.10)}}, "H0-MEAN", [], None),
    "H0-MEAN (Delta_M)": ({"mdenom": True, "em_mean_c": 0.0005 + 0.0001 * _z(40)}, "H0-MEAN", [], "G-MDENOM"),
    "INCONCLUSIVE-M (Delta_M)": ({"mdenom": True, "em_mean_c": 0.002 + 0.001 * _z(40)}, "CONTROL-RULE",
                                 ["INCONCLUSIVE-M"] + T_Q, "G-MDENOM"),
    "INCONCLUSIVE-M (theta_M)": ({"F": {"M": (1.14, 0.10)}}, "CONTROL-RULE", ["INCONCLUSIVE-M"] + T_Q, None),
    "UNDERPOWERED-M": ({"F": {"M": (1.14, 0.10)}, "sD": {"M": 1.0}}, "CONTROL-RULE", ["UNDERPOWERED-M"] + T_Q, None),
    "RT-DOES-NOT-COUNT": ({"edits": [UNREACH["rt"]]}, "RT-DOES-NOT-COUNT (G-REACH:rt, G-DRAWS:R)", [], "G-REACH:rt"),
    "DOSE-DOES-NOT-COUNT": ({"edits": [UNREACH["rthalf"], UNREACH["rt2x"]]}, "CONTROL-RULE",
                            ["DOSE-DOES-NOT-COUNT"] + T_Q, "G-REACH:rthalf"),
    "CONTROL-RULE": ({}, "CONTROL-RULE", T_Q, None),
    "LOW-POWER": ({"sD": {"R": 0.30}}, "CONTROL-RULE", ["LOW-POWER"] + T_Q, None),
    "INCONCLUSIVE-R (RULE-MISCALIBRATED)": ({"F": {"R": (1.3, 0.10)}, "rt_D_logs": _PSEUDO_X},
                                            "INCONCLUSIVE-R (RULE-MISCALIBRATED)", [], "G-PSEUDO"),
    "BEYOND-CHEAPER": ({"F": {"R": (1.3, 0.10)}}, "BEYOND-CHEAPER", [], None),
    "BEYOND-COSTLIER": ({"F": {"R": (INV, 0.10)}}, "BEYOND-COSTLIER", [], None),
    "UNDERPOWERED-R (H2-UNREACHABLE)": ({"F": {"R": (1.3, 0.25)}}, "UNDERPOWERED-R (H2-UNREACHABLE)", [], None),
    "BEYOND-WITHIN-SPREAD": ({"F": {"R": (1.3, 0.25)}, "sD": {"R": 0.05}}, "BEYOND-WITHIN-SPREAD", [], None),
    "UNDERPOWERED-R (H1-POWER)": ({"F": {"R": (1.14, 0.10)}, "sD": {"R": 0.30}}, "UNDERPOWERED-R (H1-POWER)", [], None),
    "INCONCLUSIVE-R": ({"F": {"R": (1.14, 0.10)}}, "INCONCLUSIVE-R", [], None),
    "T-DOES-NOT-COUNT": ({"edits": [UNREACH["emt"]]}, "CONTROL-RULE", ["T-DOES-NOT-COUNT (G-REACH:emt, G-DRAWS:T)"],
                         "G-REACH:emt"),
    "T-QUANTITY": ({"F": {"T": (2.9, 0.10)}}, "CONTROL-RULE", ["T-QUANTITY"], None),
    "T-CHEAPER": ({"F": {"T": (1 / 2.9, 0.10)}}, "CONTROL-RULE", ["T-CHEAPER"], None),
    "T-POSITIONS-OR-SCHEME": ({"F": {"T": (1.0, 0.10)}}, "CONTROL-RULE", ["T-POSITIONS-OR-SCHEME"], None),
    "T-INCONCLUSIVE": ({"F": {"T": (1.14, 0.10)}}, "CONTROL-RULE", ["T-INCONCLUSIVE"], None),
    "T-UNDERPOWERED": ({"F": {"T": (1.14, 0.10)}, "sD": {"T": 1.0}}, "CONTROL-RULE", ["T-UNDERPOWERED"], None),
    "MASK-UNKNOWN": ({"edits": [_mask("bidir", "off")]}, "CONTROL-RULE", ["MASK-UNKNOWN"] + T_Q, "G-MASK"),
    "SEAL-BROKEN": ({"edits": [_plant_metric("band", "c_w0_195", 0.15)]}, "CONTROL-RULE", T_Q + ["SEAL-BROKEN"],
                    "G-NOLEAK"),
    # gate failures not already reached above
    "G-ENV missing version": ({"edits": [_set_env(transformers="")]}, "RUN-DOES-NOT-COUNT (G-ENV)", [], "G-ENV"),
    "G-MASK unresolved probe": ({"edits": [_mask("unresolved", "on")]}, "CONTROL-RULE", T_Q, "G-MASK"),
    "G-PRE1": ({"ppl_none": 22.10}, "RUN-DOES-NOT-COUNT (G-PRE1)", [], "G-PRE1"),
    "G-PRE2": ({"pre": {"band": 0.1555}}, "RUN-DOES-NOT-COUNT (G-PRE2)", [], "G-PRE2"),
    "G-PRE3": ({"pre": {"em_s0": 0.4635}}, "RUN-DOES-NOT-COUNT (G-PRE3)", [], "G-PRE3"),
    "G-PRE4": ({"pre": {"spec_s1": 0.30}}, "RUN-DOES-NOT-COUNT (G-PRE4)", [], "G-PRE4"),
    "G-ID1 on 0-97": ({"edits": [_Y("ident_zero", 40, 41, 2e-3)]}, "RUN-DOES-NOT-COUNT (G-ID1)", [], "G-ID1"),
    "G-ID1 on 98-195": ({"edits": [_Y("ident_zero", 150, 151, 2e-3)]}, "RUN-DOES-NOT-COUNT (G-ID1)", [], "G-ID1"),
    "G-ID3 on 0-97": ({"edits": [_Y("ident_mean", 40, 41, 2e-3)]}, "RUN-DOES-NOT-COUNT (G-ID3)", [], "G-ID3"),
    "G-ID3 on 98-195": ({"edits": [_Y("ident_mean", 150, 151, 2e-3)]}, "RUN-DOES-NOT-COUNT (G-ID3)", [], "G-ID3"),
    "G-ID2": ({"edits": [_scale("band_dup", 32, F0, 1.03)]}, "RUN-DOES-NOT-COUNT (G-ID2)", [], "G-ID2"),
    "G-SCALE": ({"edits": [_draws("haar", range(5), 32, F0, 0.15)]}, "RUN-DOES-NOT-COUNT (G-SCALE)", [], "G-SCALE"),
    "G-POS": ({"edits": [_Y("topenergy32", 32, F0, 0.05)]}, "RUN-DOES-NOT-COUNT (G-POS)", [], "G-POS"),
    "G-BRACKET:E": ({"edits": [_draws("em", range(10, 15), 32, F0, 7.0)]}, "E-DOES-NOT-COUNT (G-BRACKET:E)", [],
                    "G-BRACKET:E"),
    "G-BRACKET:M": ({"edits": [_draws("em_mean", range(10, 15), 32, F0, 3.0)]}, "CONTROL-RULE",
                    ["M-DOES-NOT-COUNT (G-BRACKET:M)"] + T_Q, "G-BRACKET:M"),
    "G-BRACKET:R": ({"edits": [_draws("rt", range(10, 13), 32, F0, 7.0), _draws("rt", range(13, 15), 32, F0, 0.001)]},
                    "RT-DOES-NOT-COUNT (G-BRACKET:R)", [], "G-BRACKET:R"),
    "G-BRACKET:T": ({"edits": [_draws("emt", range(10, 15), 32, F0, 7.0)]}, "CONTROL-RULE",
                    ["T-DOES-NOT-COUNT (G-BRACKET:T)"], "G-BRACKET:T"),
    "G-BRACKET:spec (exploratory)": ({"edits": [_draws("spec", (3, 4), 32, F0, 7.0)]}, "CONTROL-RULE", T_Q,
                                     "G-BRACKET:spec"),
    "G-EMATCH one draw": ({"edits": [_ematch([5], 2, 0.025)]}, "CONTROL-RULE", T_Q, "G-EMATCH"),
    "G-REACH:rthalf": ({"edits": [UNREACH["rthalf"]]}, "CONTROL-RULE", T_Q, "G-REACH:rthalf"),
    "G-REACH:rtall": ({"edits": [UNREACH["rtall"]]}, "CONTROL-RULE", T_Q, "G-REACH:rtall"),
    "G-MATCH one draw": ({"edits": [_match("rt", [5], 1.02)]}, "CONTROL-RULE", T_Q, "G-MATCH:rt"),
    "G-DRAWS:R": ({"edits": [_match("rt", range(9), 1.02)]}, "RT-DOES-NOT-COUNT (G-DRAWS:R)", [], "G-DRAWS:R"),
    "G-DRAWS:T": ({"edits": [_match("emt", range(9), 1.02)]}, "CONTROL-RULE", ["T-DOES-NOT-COUNT (G-DRAWS:T)"],
                  "G-DRAWS:T"),
    "G-GEN one draw": ({"edits": [_match("rt", [6], 1.06, "gen")]}, "CONTROL-RULE", T_Q, "G-GEN:rt"),
    "G-PIVOT:rt": ({"edits": [_cons("rt", range(11), pivot=True)]}, "RT-DOES-NOT-COUNT (G-PIVOT:rt)", [], "G-PIVOT:rt"),
    "G-PIVOT:emt": ({"edits": [_cons("emt", range(11), pivot=True)]}, "CONTROL-RULE", ["T-DOES-NOT-COUNT (G-PIVOT:emt)"],
                    "G-PIVOT:emt"),
    "G-EXHAUST:rt": ({"edits": [_cons("rt", range(11), matched=False, exhausted=True, redraw=3)]},
                     "RT-DOES-NOT-COUNT (G-EXHAUST:rt, G-DRAWS:R)", [], "G-EXHAUST:rt"),
    "G-DOSE flat": ({"edits": [_draws("rthalf", range(3), 32, F0, 0.15)]}, "RT-DOES-NOT-COUNT (G-DOSE)", [], "G-DOSE"),
    "G-BOOT:E on 98-195": ({"edits": [_noisy_F("em_s20", 0.02)]}, "E-DOES-NOT-COUNT (G-BOOT:E)", [], "G-BOOT:E"),
    "G-BOOT:M on 98-195": ({"edits": [_noisy_F("em_mean_s20", 0.02)]}, "CONTROL-RULE",
                           ["M-DOES-NOT-COUNT (G-BOOT:M)"] + T_Q, "G-BOOT:M"),
    "G-BOOT:R on 98-195": ({"edits": [_noisy_F("rt_s20", 0.02)]}, "RT-DOES-NOT-COUNT (G-BOOT:R)", [], "G-BOOT:R"),
    "G-BOOT:T on 98-195": ({"edits": [_noisy_F("emt_s20", 0.02)]}, "CONTROL-RULE", ["T-DOES-NOT-COUNT (G-BOOT:T)"],
                           "G-BOOT:T"),
    "G-READOUT:R": ({"edits": [_readout("R", "identity")]}, "RT-DOES-NOT-COUNT (G-READOUT:R)", [], "G-READOUT:R"),
    "G-SEAL": ({}, "refused before reading sealed/", [], "G-SEAL"),
}
# Gates N5 cannot reach: G-PRE0 (smoke only; N5 refuses the smoke). G-DRAWS:M shares G-DRAWS:E's validity rule
# (G-EMATCH), so it fails only together with G-DRAWS:E. G-CROSSJOB is reached by the top-up test, not by a case.
NOT_REACHED = {"G-PRE0": "smoke-only gate; N5 refuses a smoke run",
               "G-DRAWS:M": "fails only with G-DRAWS:E (shared G-EMATCH validity)",
               "G-CROSSJOB": "needs a top-up run: scripts/test_realizednull_scripts.py::test_topup_pools_draws"}


def _journal_repo(root):
    repo = root / "journal_repo"
    (repo / "studies" / "realizednull").mkdir(parents=True)
    j = repo / "studies" / "realizednull" / "JOURNAL.md"
    j.write_text("# synthetic journal\n")
    git("init", "-q", cwd=repo)
    git("add", "studies/realizednull/JOURNAL.md", cwd=repo)
    git("-c", "user.name=synthetic", "-c", "user.email=synthetic@localhost", "commit", "-q", "-m", "start", cwd=repo)
    return j


def commit_sha(journal, name, sha):
    """Append the thresholds sha256 to a journal and commit it (§9.4 step 8, in a synthetic repo)."""
    with open(journal, "a") as f:
        f.write(f"- synthetic {name}: thresholds sha256 {sha}\n")
    git("add", journal.name, cwd=journal.parent)
    git("-c", "user.name=synthetic", "-c", "user.email=synthetic@localhost", "commit", "-q", "-m", name,
        cwd=journal.parent)


def run_case(name, root, journal):
    """Build one synthetic run, run both phases, and return its row of the branch table."""
    plant, label, notes, gate = CASES[name]
    d = root / re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    build_synthetic(d, plant)
    sha, _ = discovery(d, quiet=True)
    if name == "G-SEAL":
        (d / "sealed" / "window_nll_confirm.jsonl").unlink()           # a read of F would fail differently
        p = subprocess.run([sys.executable, str(ROOT / SCRIPT), "--run-dir", str(d), "--phase", "unblind",
                            "--thresholds-sha256", sha], capture_output=True, text=True, cwd=ROOT)
        refused = p.returncode != 0 and "G-SEAL" in p.stderr and "FileNotFoundError" not in p.stderr
        reached = label if refused else f"NOT REFUSED (exit {p.returncode})"
        return {"case": name, "gate": gate, "expected": label, "reached": reached, "notes": [],
                "gate_result": "refuses" if refused else "PASSES", "samples": "-", "ok": refused}
    commit_sha(journal, name, sha)
    v = unblind(d, sha, journal=journal, quiet=True)
    g = v["gates"].get(gate) if gate else None
    if gate == "G-MDENOM":
        gate_ok, word = bool(g["fires"]), "fires"
    elif gate == "G-MASK":
        gate_ok, word = (not g["pass"]) or g["mask_unknown"], "fails" if not g["pass"] else "unknown"
    else:
        gate_ok, word = gate is None or not g["pass"], "-" if gate is None else "fails"
    rw = all(s["examples"]["arm"]["right"] is not None and s["examples"]["arm"]["wrong"] is not None
             for s in v["samples"].values())
    return {"case": name, "gate": gate, "expected": f"{label} {notes}", "reached": v["label"], "notes": v["notes"],
            "gate_result": word if gate_ok else "PASSES", "samples": f"{len(v['samples'])} arms" if rw else "MISSING",
            "ok": v["label"] == label and v["notes"] == notes and gate_ok and rw}


def synthetic(which, root):
    root = pathlib.Path(root)
    names = list(CASES) if which == "all" else [which]
    unknown = [n for n in names if n not in CASES]
    if unknown:
        raise ValueError(f"unknown synthetic case {unknown}; choose 'all' or one of {list(CASES)}")
    journal = _journal_repo(root)
    rows = [run_case(n, root, journal) for n in names]
    print(f"    {'case':36} {'gate':15} {'gate is':8} {'samples':8} {'label reached':36} notes")
    for r in rows:
        print(f"{'ok ' if r['ok'] else 'BAD'} {r['case']:36} {str(r['gate']):15} {r['gate_result']:8} "
              f"{r['samples']:8} {r['reached']:36} {r['notes']}")
    if which == "all":
        for gate, why in NOT_REACHED.items():
            print(f"--  {gate:36} not reached by a case: {why}")
    print(f"synthetic run directories (samples with one right and one wrong token in each): {root}")
    bad = [r["case"] for r in rows if not r["ok"]]
    if bad:
        raise SystemExit(f"synthetic cases not reaching their registered label: {bad}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="REALIZEDNULL analysis (SPEC §9.2 N5)")
    ap.add_argument("--run-dir", help="the decision run's directory (R2, R3 or R5)")
    ap.add_argument("--phase", choices=("discovery", "unblind"))
    ap.add_argument("--thresholds-sha256")
    ap.add_argument("--topup-run-dir", action="append", default=[],
                    help="a top-up run (R4, §6.5) pooled into --run-dir; repeatable; give the same list to both phases")
    ap.add_argument("--r2-run-dir", help="R3 only: R2's run directory, whose none_causal ppl is R3's G-PRE1 reference")
    ap.add_argument("--synthetic", help="'all' or one case name")
    a = ap.parse_args(argv)
    if a.synthetic:
        synthetic(a.synthetic, tempfile.mkdtemp(prefix="realizednull_synthetic_"))
    elif a.phase == "discovery":
        discovery(a.run_dir, a.topup_run_dir, a.r2_run_dir)
    elif a.phase == "unblind":
        if not a.thresholds_sha256:
            raise SystemExit("--phase unblind needs --thresholds-sha256 (G-SEAL)")
        unblind(a.run_dir, a.thresholds_sha256, a.topup_run_dir, a.r2_run_dir)
    else:
        raise SystemExit("give --phase with --run-dir, or --synthetic")


if __name__ == "__main__":
    main()
