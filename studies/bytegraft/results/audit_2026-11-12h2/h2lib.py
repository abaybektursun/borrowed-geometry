"""AUDIT h2: shared engine. Each run's driver rebuilds the run's inputs from its stored rows, imports the job's own code at the run's
commit (`git archive` of infra/ into a scratch folder), and calls the job's own result functions under five draw schemes:

  job        the job's `task_draws` as it ran (per-task seed [SEED, byte sum of the task name]: ins_word and sub_word share 869,
             ins_char and sub_char 839, so with equal item counts each pair is resampled at the same positions)
  ind2000    independent per task: numpy default_rng([SEED, *t.encode()]), 2,000 draws (the job's count)
  ind10000   the same seed, 10,000 draws
  seed s     s = 1..50: default_rng([SEED + s, *t.encode()]), 2,000 draws

Every interval and every string in the driver's results is collected by path. The job-scheme results are compared with the stored
metrics path by path (the reproduction check). numpy is needed: the job's draws are numpy's.
"""
import collections
import importlib
import json
import pathlib
import subprocess
import sys

import numpy as np

REPO = "/Users/abaybektursun/projects/interp_research-bytegraft-audit"
EDIT = ("del_word", "ins_word", "sub_word", "swap_word")
N_SEEDS = 50


def code_tree(commit: str, root: str) -> str:
    """infra/ at `commit`, extracted once under root/<commit>/; the folder to put on sys.path."""
    dest = pathlib.Path(root) / commit
    if not (dest / "infra").exists():
        dest.mkdir(parents=True, exist_ok=True)
        arch = subprocess.run(["git", "-C", REPO, "archive", commit, "infra"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=arch, check=True)
    return str(dest)


def import_jobs(commit: str, root: str, names: list) -> list:
    sys.path.insert(0, code_tree(commit, root))
    return [importlib.import_module(f"infra.aws_pg.jobs.{n}") for n in names]


def jl(p: str) -> list:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def make_draws(seed_of, draws: int):
    def task_draws(items: list) -> dict:
        by = collections.defaultdict(list)
        for k, x in enumerate(items):
            by[x["task"]].append(k)
        return {t: (np.array(v), np.random.default_rng(seed_of(t)).integers(0, len(v), (draws, len(v)))) for t, v in sorted(by.items())}
    return task_draws


def schemes(seed: int, job_fn) -> list:
    out = [("job", job_fn), ("ind2000", make_draws(lambda t: [seed, *t.encode()], 2000)),
           ("ind10000", make_draws(lambda t: [seed, *t.encode()], 10000))]
    return out + [(f"seed{s}", make_draws(lambda t, s=s: [seed + s, *t.encode()], 2000)) for s in range(1, N_SEEDS + 1)]


def intervals(x, path: str = "", out=None) -> dict:
    out = {} if out is None else out
    if isinstance(x, dict):
        if "lo" in x and "hi" in x and isinstance(x["lo"], (int, float)):
            out[path] = {"mean": x.get("mean", x.get("share")), "lo": x["lo"], "hi": x["hi"]}
            return out
        for k, v in x.items():
            intervals(v, f"{path}/{k}", out)
    elif isinstance(x, (list, tuple)):
        for k, v in enumerate(x):
            intervals(v, f"{path}[{k}]", out)
    return out


def strings(x, path: str = "", out=None) -> dict:
    out = {} if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            strings(v, f"{path}/{k}", out)
    elif isinstance(x, (list, tuple)):
        if all(isinstance(v, str) for v in x):
            out[path] = " | ".join(x)
        else:
            for k, v in enumerate(x):
                strings(v, f"{path}[{k}]", out)
    elif isinstance(x, str):
        out[path] = x
    return out


def run(name: str, compute, patch_targets: list, job_fn, seed: int, stored: dict, out_path: str) -> dict:
    """compute() returns the run's results (paths as in `stored` where the job stored them). patch_targets: modules whose global
    `task_draws` the job's functions call. Writes and returns {intervals: {path: {...}}, strings: {path: {...}}, reproduction: {...}}."""
    per = {}
    for sname, fn in schemes(seed, job_fn):
        for m in patch_targets:
            m.task_draws = fn
        per[sname] = compute()
    for m in patch_targets:
        m.task_draws = job_fn
    iv = {s: intervals(r) for s, r in per.items()}
    st = {s: strings(r) for s, r in per.items()}
    siv, sst = intervals(stored), strings(stored)
    common = sorted(set(iv["job"]) & set(siv))
    worst = max((max(abs(iv["job"][p][k] - siv[p][k]) for k in ("lo", "hi")) for p in common), default=None)
    bad = [p for p in common if max(abs(iv["job"][p][k] - siv[p][k]) for k in ("lo", "hi")) > 1e-9]
    sdiff = [p for p in sorted(set(st["job"]) & set(sst)) if st["job"][p] != sst[p]]
    seeds = [f"seed{s}" for s in range(1, N_SEEDS + 1)]
    res = {"run": name, "reproduction": {"interval_paths_compared": len(common), "max_abs_end_difference": worst, "differ_over_1e-9": bad[:20],
                                         "string_paths_compared": len(set(st["job"]) & set(sst)), "strings_differ": sdiff[:20]},
           "intervals": {}, "strings": {}}
    for p, v in iv["job"].items():
        lo_s, hi_s = [iv[s][p]["lo"] for s in seeds], [iv[s][p]["hi"] for s in seeds]
        res["intervals"][p] = {"stored": siv.get(p), "job": v, "ind2000": iv["ind2000"][p], "ind10000": iv["ind10000"][p],
                               "seeds_lo": [float(np.median(lo_s)), min(lo_s), max(lo_s)], "seeds_hi": [float(np.median(hi_s)), min(hi_s), max(hi_s)]}
    for p, v in st["job"].items():
        res["strings"][p] = {"stored": sst.get(p), "job": v, "ind2000": st["ind2000"][p], "ind10000": st["ind10000"][p],
                             "seeds": dict(collections.Counter(st[s][p] for s in seeds))}
    json.dump(res, open(out_path, "w"), indent=1, ensure_ascii=False)
    print(name, json.dumps(res["reproduction"]))
    return res
