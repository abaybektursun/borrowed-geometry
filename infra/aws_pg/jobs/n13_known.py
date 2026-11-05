"""N13 R0, the known number (studies/next/07_PICKS/N13_SPEC.md §6.1 G-KNOWN, §9.4 S2 step 2; studies/next/07_PICKS/N13_MATH_TASK.md).

    python -m infra.aws_pg.jobs.n13_known --setup-dir <setup out> --out <dir> [--allowance-min M --proj-tok-s T]

Runs olmes (allenai/olmes at 5a51f502…, its own venv with vllm 0.11.0) on the base at main:
    olmes --model allenai/Olmo-3-1025-7B --revision a81bae42… --model-type vllm --task minerva_math::olmes:n4:v2 --gpus 1 --output-dir <out>/olmes
While olmes runs, out/metrics.json is rewritten every 60 s (elapsed, olmes files written). Then:
  - read_primary: the aggregate task minerva_math::olmes:n4:v2 in metrics-all.jsonl, field primary_score (= primary_score_macro over the
    7 subjects); pass_at_1_micro is recorded and never read as the score; a directory without the aggregate primary_score stops the job;
  - G-KNOWN: |100 * primary_score - 40.0| <= 1.6;
  - the failing input: n13_olmes_rescore under the olmes venv rescores the same predictions with olmes' own Minerva scorer against a
    derangement of the golds within each subject (seed 0); it must score < 10.0. The same rescorer with the true golds must reproduce
    olmes' per-document pass_at_1 exactly (the identity pair of the rescorer);
  - samples.jsonl: 5 documents scored right and 5 scored wrong, with the prompt as the model saw it, the four continuations and the gold.
Exit 0 only when G-KNOWN passes, its failing input fails and the identity rescore matches; exit 3 otherwise, so the pipeline stops
before the smoke (the stop rule of N13_SPEC.md §6.5: "stop before S3").
Fail-loud: no try/except, no fallback.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

from infra.pg import n13_plan as P

SUITE = "minerva_math::olmes:n4:v2"
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")
SUBJECT_SIZES = {"algebra": 1187, "counting_and_probability": 474, "geometry": 479, "intermediate_algebra": 903, "number_theory": 540,
                 "prealgebra": 871, "precalculus": 546}
TARGET, TOL, DERANGED_MAX = 40.0, 1.6, 10.0
BASE_REPO, BASE_REV = "allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"
OLMES_BIN = "/opt/olmes-venv/bin/olmes"
OLMES_PY = "/opt/olmes-venv/bin/python"
EXPECTED = {
    "suite_tasks": [f"minerva_math_{t}::olmes:n4:v2" for t in SUBJECTS],
    "suite_primary_metric": "macro",
    "task": {"split": "test", "primary_metric": "pass_at_1", "num_shots": 4, "fewshot_source": "Minerva:MATH:fixed",
             "generation_kwargs": {"max_gen_toks": 1024, "temperature": 0.6, "top_p": 0.6, "do_sample": True,
                                   "stop_sequences": ["Problem:", "\n\n"], "repeats": 4},
             "metric_kwargs": {"pass_at_ks": [1, 2, 4], "maj_at_ks": [1, 2, 4]}},
    "math_task_types": list(SUBJECTS),
    "dataset_path": "EleutherAI/hendrycks_math",
    "pins": {"vllm": "0.11.0", "lm_eval": "0.4.3", "antlr4-python3-runtime": "4.11"},
    "model_defaults": {"chat_model": False, "max_length": 2048},
}


def command(out_dir, model_type: str = "vllm") -> list:
    """model_type "hf" only under §0.3 item 1's branch (vLLM 0.11.0 cannot load the base), as a relaunch; the artifact names it."""
    return [OLMES_BIN, "--model", BASE_REPO, "--revision", BASE_REV, "--model-type", model_type, "--task", SUITE, "--gpus", "1",
            "--output-dir", str(out_dir)]


def release(v: str) -> tuple:
    """A numeric version's release tuple with trailing zeros dropped, so "4.11" equals "4.11.0" (PEP 440). olmes pins
    antlr4-python3-runtime==4.11 and pip installs 4.11.0 (s2setup-02 stopped on the string comparison)."""
    t = [int(x) for x in v.split(".")]
    while t and t[-1] == 0:
        t.pop()
    return tuple(t)


def tolerance() -> dict:
    """One reading's sampling SE bound: p(1-p) <= 1/4 per sample, 4 samples, subject weights 1/7; the difference of two readings; x3."""
    var = sum(1 / (16 * n) for n in SUBJECT_SIZES.values()) / 49
    se = 100 * math.sqrt(var)
    return {"se_one_reading": se, "se_difference": math.sqrt(2) * se, "three_se_difference": 3 * math.sqrt(2) * se, "tol": TOL}


# ------------------------------------------------------------------------------------------------ the olmes task config
def _literal(node):
    return ast.literal_eval(node)


def static_config(olmes_dir) -> dict:
    """Read the Minerva task configs from the olmes source without running it (ast only)."""
    d = pathlib.Path(olmes_dir)
    suites = ast.parse((d / "oe_eval/configs/task_suites.py").read_text())
    tasks = ast.parse((d / "oe_eval/configs/tasks.py").read_text())
    types = ast.parse((d / "oe_eval/data/math_task_types.py").read_text())
    cfg = {}
    for n in ast.walk(suites):
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript) and isinstance(n.targets[0].slice, ast.Constant) \
                and n.targets[0].slice.value == SUITE:
            keys = {k.value: v for k, v in zip(n.value.keys, n.value.values)}
            comp = keys["tasks"]
            fmt = "".join(p.value if isinstance(p, ast.Constant) else "{" + p.value.id + "}" for p in comp.elt.values)
            cfg["suite_task_format"] = fmt
            cfg["suite_task_iter"] = comp.generators[0].iter.id
            cfg["suite_primary_metric"] = _literal(keys["primary_metric"])
            cfg["suite_line"] = n.lineno
    for n in ast.walk(tasks):
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript) and isinstance(n.targets[0].slice, ast.JoinedStr):
            parts = [p.value if isinstance(p, ast.Constant) else "{}" for p in n.targets[0].slice.values]
            if "".join(parts) == "minerva_math_{}::olmes:n4:v2":
                v = _literal(n.value) if all(not isinstance(x, ast.JoinedStr) for x in ast.walk(n.value)) else None
                if v is None:
                    v = {k.value: (None if isinstance(val, ast.JoinedStr) else _literal(val)) for k, val in zip(n.value.keys, n.value.values)}
                cfg["task"] = {k: v[k] for k in v if k != "task_name"}
                cfg["task_line"] = n.lineno
    for n in ast.walk(types):
        if isinstance(n, ast.Assign) and n.targets[0].id == "MATH_TASK_TYPES":
            cfg["math_task_types"] = _literal(n.value)
    mm = (d / "oe_eval/tasks/oe_eval_tasks/minerva_math.py").read_text()
    cfg["dataset_path"] = re.search(r'"dataset_path":\s*"([^"]+)"', mm).group(1)
    pp = (d / "pyproject.toml").read_text()
    cfg["pins"] = {k: re.search(rf'"{re.escape(k)}==([^"]+)"', pp).group(1) for k in EXPECTED["pins"]}
    dc = ast.parse((d / "oe_eval/default_configs.py").read_text())
    for n in ast.walk(dc):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "MODEL_DEFAULTS":
            md = {k.value: val for k, val in zip(n.value.keys, n.value.values)}
            cfg["model_defaults"] = {k: _literal(md[k]) for k in EXPECTED["model_defaults"]}
    lp = (d / "oe_eval/launch.py").read_text()
    cfg["launch_flags"] = sorted(set(re.findall(r'_parser\.add_argument\(\s*"(--[a-z0-9-]+)"', lp)))
    return cfg


def dynamic_config() -> dict:
    """The same fields read from the installed olmes package (run under the olmes venv on the instance)."""
    from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
    from oe_eval.configs.tasks import TASK_CONFIGS
    from oe_eval.data.math_task_types import MATH_TASK_TYPES
    from oe_eval.default_configs import MODEL_DEFAULTS
    import importlib.metadata as md
    s = TASK_SUITE_CONFIGS[SUITE]
    t = dict(TASK_CONFIGS[f"minerva_math_{SUBJECTS[0]}::olmes:n4:v2"])
    t.pop("task_name")
    every = all({k: v for k, v in TASK_CONFIGS[x].items() if k != "task_name"} == t for x in s["tasks"])
    return {"suite_tasks": s["tasks"], "suite_primary_metric": s["primary_metric"], "task": t, "all_subtasks_equal": every,
            "math_task_types": MATH_TASK_TYPES, "model_defaults": {k: MODEL_DEFAULTS[k] for k in EXPECTED["model_defaults"]},
            "pins": {k: md.version(k) for k in EXPECTED["pins"]}}


def check_config(cfg: dict) -> dict:
    """G-KNOWN's configuration half: the olmes task, line by line against EXPECTED (= N13_MATH_TASK.md)."""
    rows = {}
    if "suite_tasks" in cfg:
        rows["suite_tasks"] = cfg["suite_tasks"] == EXPECTED["suite_tasks"]
    else:
        rows["suite_tasks"] = [cfg["suite_task_format"].format(task_type=t) for t in cfg["math_task_types"]] == EXPECTED["suite_tasks"]
    rows["suite_primary_metric"] = cfg["suite_primary_metric"] == EXPECTED["suite_primary_metric"]
    for k, v in EXPECTED["task"].items():
        rows[f"task.{k}"] = cfg["task"].get(k) == v
    rows["math_task_types"] = cfg["math_task_types"] == EXPECTED["math_task_types"]
    if "dataset_path" in cfg:
        rows["dataset_path"] = cfg["dataset_path"] == EXPECTED["dataset_path"]
    rows["pins"] = set(cfg["pins"]) == set(EXPECTED["pins"]) and all(release(cfg["pins"][k]) == release(v) for k, v in EXPECTED["pins"].items())
    rows["model_defaults"] = cfg["model_defaults"] == EXPECTED["model_defaults"]
    if "all_subtasks_equal" in cfg:
        rows["all_subtasks_equal"] = cfg["all_subtasks_equal"]
    if "launch_flags" in cfg:
        used = [x for x in command("X") if x.startswith("--")]
        rows["command_flags_accepted"] = all(f in cfg["launch_flags"] for f in used)
    return {"rows": rows, "pass": all(rows.values()), "failed_rows": [k for k, v in rows.items() if not v]}


# ------------------------------------------------------------------------------------------------ reading olmes outputs
def read_primary(olmes_dir) -> dict:
    rows = [json.loads(l) for l in (pathlib.Path(olmes_dir) / "metrics-all.jsonl").read_text().splitlines() if l.strip()]
    agg = [r for r in rows if r["task_name"] == SUITE]
    assert len(agg) == 1, f"expected one aggregate row for {SUITE}, found {len(agg)}"
    m = agg[0]["metrics"]
    assert "primary_score" in m, f"the aggregate row holds no primary_score (keys: {sorted(m)})"
    assert agg[0]["task_config"].get("primary_metric") == "macro", agg[0]["task_config"].get("primary_metric")
    subs = {r["task_name"]: r for r in rows if r["task_name"] in [f"minerva_math_{t}" for t in SUBJECTS]}
    assert sorted(subs) == sorted(f"minerva_math_{t}" for t in SUBJECTS), sorted(subs)
    per = {t: subs[f"minerva_math_{t}"]["metrics"]["primary_score"] for t in SUBJECTS}
    sizes = {t: subs[f"minerva_math_{t}"]["num_instances"] for t in SUBJECTS}
    macro = sum(per.values()) / len(per)
    assert abs(macro - m["primary_score"]) < 1e-9, (macro, m["primary_score"])
    return {"primary_score": m["primary_score"], "primary_score_macro": m.get("primary_score_macro"), "pass_at_1_micro": m.get("pass_at_1_micro"),
            "per_subject": per, "num_instances": sizes, "sizes_match": sizes == SUBJECT_SIZES, "n_total": agg[0]["num_instances"]}


def g_known(primary: float, deranged: float, identity_ok: bool) -> dict:
    v = 100 * primary
    return {"value": v, "target": TARGET, "tol": TOL, "pass": bool(abs(v - TARGET) <= TOL),
            "failing_input": {"what": "the same predictions rescored by olmes' scorer against a derangement of the golds within each subject "
                                      "(seed 0)", "value": deranged, "failed": bool(deranged < DERANGED_MAX)},
            "identity": {"what": "the same rescorer with the true golds reproduces olmes' per-document pass_at_1", "pass": identity_ok}}


def samples(olmes_dir, n_each: int = 5) -> list:
    d = pathlib.Path(olmes_dir)
    out = []
    for t in SUBJECTS:
        pf = sorted(d.glob(f"task-*-minerva_math_{t}-predictions.jsonl"))
        rf = sorted(d.glob(f"task-*-minerva_math_{t}-requests.jsonl"))
        assert len(pf) == 1 and len(rf) == 1, (t, pf, rf)
        ctx = {}
        for l in rf[0].read_text().splitlines():
            r = json.loads(l)
            ctx.setdefault(r["doc_id"], r["request"]["context"])
        for l in pf[0].read_text().splitlines():
            r = json.loads(l)
            out.append({"subject": t, "doc_id": r["doc_id"], "native_id": r.get("native_id"), "pass_at_1": r["metrics"]["pass_at_1"],
                        "label": r["label"], "prompt": ctx[r["doc_id"]], "continuations": [x["continuation"] for x in r["model_output"]],
                        "model_answers": [x.get("model_answer") for x in r["model_output"]]})
    right = [s for s in out if s["pass_at_1"] == 1][:n_each]
    wrong = [s for s in out if s["pass_at_1"] == 0][:n_each]
    return [{**s, "scored": "right"} for s in right] + [{**s, "scored": "wrong"} for s in wrong]


def write(out: pathlib.Path, m: dict):
    m["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, out / "metrics.json")


def run(a, olmes_cmd=None, rescore_py=None) -> int:
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = {"step": "r0_known", "status": "running", "suite": SUITE, "target": TARGET, "tol": TOL, "tolerance": tolerance()}
    proj = P.ASSUME["olmes_load_min"] + P.ASSUME["r0_tokens"] / a.proj_tok_s / 60
    m["park"] = P.park_check(out, a.allowance_min, proj)
    if m["park"]["parked"]:
        m["status"] = "parked"
        write(out, m)
        return 0
    od = out / "olmes"
    cmd = olmes_cmd or command(od, a.model_type)
    m["command"] = cmd
    write(out, m)
    t0 = time.time()
    env = os.environ.copy()
    # olmes' launcher runs "python -m oe_eval.run_eval" through /bin/sh; the AMI has no "python" on PATH (s2setup-03: exit 127).
    env["PATH"] = f"{pathlib.Path(OLMES_BIN).parent}:{env['PATH']}"
    p = subprocess.Popen(cmd, env=env)
    while p.poll() is None:
        m["elapsed_s"] = round(time.time() - t0, 1)
        m["olmes_files"] = sorted(x.name for x in od.glob("*")) if od.exists() else []
        write(out, m)
        time.sleep(a.poll_s)
    m["elapsed_s"] = round(time.time() - t0, 1)
    m["olmes_returncode"] = p.returncode
    write(out, m)
    assert p.returncode == 0, f"olmes exited {p.returncode}"
    r = read_primary(od)
    m["read"] = r
    write(out, m)
    py = rescore_py or OLMES_PY
    rs = out / "rescore.json"
    subprocess.run([py, "-m", "infra.aws_pg.jobs.n13_olmes_rescore", "--dir", str(od), "--seed", "0", "--out", str(rs),
                    "--scorer", a.scorer, "--tokenizer", a.tokenizer or ""], check=True, env=os.environ.copy())
    res = json.loads(rs.read_text())
    m["rescore"] = {k: res[k] for k in ("deranged_macro", "identity_macro", "identity_docs_equal", "n_docs", "scorer", "context_tokens")}
    m["G-KNOWN"] = g_known(r["primary_score"], 100 * res["deranged_macro"], res["identity_docs_equal"])
    with open(out / "samples.jsonl", "w") as f:
        for s in samples(od):
            f.write(json.dumps(s) + "\n")
    g = m["G-KNOWN"]
    ok = g["pass"] and g["failing_input"]["failed"] and g["identity"]["pass"] and r["sizes_match"]
    m["status"] = "done" if ok else "failed_gate"
    write(out, m)
    print(f"GATE G-KNOWN: {g['value']:.2f} vs {TARGET} +- {TOL}: {'pass' if g['pass'] else 'FAIL'}; deranged {g['failing_input']['value']:.2f} "
          f"({'failed' if g['failing_input']['failed'] else 'DID NOT FAIL'}); identity rescore {g['identity']['pass']}", flush=True)
    return 0 if ok else 3


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--setup-dir")
    ap.add_argument("--allowance-min", type=float, default=None)
    ap.add_argument("--proj-tok-s", type=float, default=P.ASSUME["tok_s"][1])
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--scorer", default="olmes", choices=("olmes", "string"))
    ap.add_argument("--model-type", default="vllm", choices=("vllm", "hf"))
    ap.add_argument("--tokenizer", default=None, help="a tokenizer dir for the context-length count (the base snapshot)")
    ap.add_argument("--print-olmes-config", action="store_true")
    return ap


def main():
    a = parser().parse_args()
    if a.print_olmes_config:
        print(json.dumps(dynamic_config()))
        return
    from infra.pg.humboldt_core import hf_setup
    hf_setup()
    if a.setup_dir and a.tokenizer is None:
        a.tokenizer = json.loads((pathlib.Path(a.setup_dir) / "setup.json").read_text())["snapshots"]["base"]
    sys.exit(run(a))


if __name__ == "__main__":
    main()
