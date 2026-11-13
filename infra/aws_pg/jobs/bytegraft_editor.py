"""One BYTEGRAFT editor run on one g6e.2xlarge (SPEC 9): fetch inputs, set up the sandbox, run the loop.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_editor --type g6e.2xlarge \
        --weights models--allenai--Bolmo-1B-Stage1,... --s3-prefix results/bytegraft/<round>/<run>/attempt_<n> \
        --args " --run <run> --backend anthropic --cap 1000000 --start-patch s3://... --notes s3://... --route userns \
                 --season 1 --round 3 --check-s3 s3://.../bank/season_1/scorer/check_r3.jsonl --seed 1 --C-F 57.2 --C-S 26.2 ..." --json --detach

Everything the loop writes lands in --out, which run_job.sh syncs to S3 every 30 s. On a resumable exit (75)
metrics.json says so, and the relaunch uses a fresh prefix attempt_<n+1> with --resume-from <old out prefix>.

The job has no deadline (v2.5): the instance lives on the renewal in run_job.sh, which moves the scheduled stop while
the loop, kernel or scorer shows progress, and the loop touches out/loop_alive while it waits on the API. The allotments of SPEC 9.3 are
measured by the scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from infra.aws_pg.jobs import bytegraft_sandbox as sandbox
from infra.pg.bytegraft_scorer import copy_logs
from infra.pg.bytegraft_loop import ANGLES, EXIT_RESUMABLE, GOAL_SHA256

REPO = Path(__file__).resolve().parents[3]
BANK_FILES = {"dev": "dev.jsonl", "probe": "probe.jsonl", "guard_proxy": "guard_proxy.jsonl", "d_c": "d_c.jsonl",
              "d_o": "d_o.jsonl", "train_words": "train_words.txt", "train_rand_words": "train_rand_words.txt",
              "vocab": "vocab.txt"}
LIB_FILES = ("bytegraft_lib.py", "bytegraft_kernel.py", "bytegraft_models.py", "bytegraft_items.py",
             "bytegraft_score.py", "bytegraft_fit.py", "bytegraft_neuronmap.py")
MODEL = "claude-opus-5-5"     # SPEC 9.4, verified at platform.claude.com 2026-11-05; the default of --model
EFFORT = "high"
CAPTURE_NAME = ".cell_output"


def kernel_startup(config_path: str) -> str:
    """Boot before the star import: `core` is bound at import time. Then each library function the editor holds, by its name or as
    `bytegraft_lib.<fn>`, appends its calls to tool_use.jsonl in scratch (adoptions A10; review of 2026-11-08, C5)."""
    return ("import sys, infra.pg.bytegraft_lib as bytegraft_lib; sys.modules['bytegraft_lib'] = bytegraft_lib; "
            f"bytegraft_lib.boot({config_path!r}); from infra.pg.bytegraft_lib import *; "
            "from infra.pg.bytegraft_kernel import record_calls as _record_calls; "
            "_record_calls(globals(), bytegraft_lib.__all__, bytegraft_lib.cfg['scratch'] + '/tool_use.jsonl', module=bytegraft_lib)")


def run_config(*, run: str, attempt: int, out, private, outbox, config_path, goal: dict, cap: int, s_key: str = "stage1_1b",
               core: str, backend: str, script=None, f: float = 1.0, dev: str, start_patch: str, check: dict,
               kernel: dict, python: list, env, earlier_notes: str = "", bank_paths: str = "",
               notes_withheld: bool = False, eta: float = 1.0, ladder_best=None, resume_from=None, goal_version: int = 2,
               device: str = "cuda", threads: int = 2, float_drift: bool = False, gpu_sampler: bool = True,
               key_name: str = "unrecorded", s_override=None, scratch=None, angle: str = "none", attribution_offered: bool = False,
               model: str = MODEL, r1: bool = False) -> dict:
    """Every number here is SPEC 9.3 and 9.4. The dry run overrides single fields to reach each path quickly. `scratch` is the
    kernel's scratch as the scorer sees it, where the tool-use record and patch_reasons.jsonl are; a run with no kernel has none.
    `angle` names the suggested first angle of the goal text (`bytegraft_loop.ANGLES`). `attribution_offered` puts `attribution`
    in the TOOLS text (`attribution_flag`). `r1` marks the known-answer run R1: the scorer reads F and S on `dev` first, for the goal
    text and the pass rule (`bytegraft_scorer.Scorer.r1_bases`)."""
    if angle not in ANGLES:
        raise ValueError(f"unknown angle {angle!r}")
    return {"run": run, "attempt": attempt, "out": str(out), "private": str(private), "outbox": str(outbox),
            "config": str(config_path), "repo": str(REPO), "python": python, "env": env, "core": core, "s_key": s_key,
            "s_override": s_override, "scratch": None if scratch is None else str(scratch), "angle": angle,
            "attribution_offered": bool(attribution_offered),
            "device": device, "threads": threads, "backend": backend, "script": script, "model": model, "r1": bool(r1), "effort": EFFORT,
            "max_tokens": 64000, "goal": goal, "goal_version": goal_version, "goal_sha256": GOAL_SHA256[goal_version], "cap": cap,
            "dev": dev, "start_patch": start_patch,
            "check": check, "eta": eta, "ladder_best": ladder_best, "float_drift": float_drift,
            "limits": {"seconds": 7200.0 * f, "checks": 3, "dollars": 25.0, "turns": 250},
            "handoff_tokens": 300_000, "handoff_turns": 3, "notes_chars": 20_000, "final_turns": 5, "refusal_limit": 4,
            "health_check_s": 300.0, "idle_checks": 3, "grace_s": 30.0, "tick_s": 10.0, "output_cap": 10_000, "api_wait_s": 3600.0,
            "retry_base_s": 2.0, "kernel": kernel, "gpu_sampler": gpu_sampler, "key_name": key_name,
            "earlier_notes": earlier_notes, "bank_paths": bank_paths, "notes_withheld": notes_withheld, "resume_from": resume_from}


def attribution_flag(bank: Path, withheld: bool) -> dict:
    """Whether the TOOLS text names `attribution` and the kernel's config holds its check (SPEC v2.6 §3.8; review of 2026-11-08, C2):
    only when round 1 stage A's check on the real model, written to the data folder as `attribution.json`, offered it (Spearman
    against exact ablation at least 0.7). With no data folder or no such file there it is not offered, and the record says why."""
    path = bank / "attribution.json"
    if withheld or not path.is_file():
        return {"offered": False, "why": "no data folder" if withheld else "no attribution.json in the data folder", "record": None}
    rec = json.loads(path.read_text())
    return {"offered": bool(rec["attribution_offered"]), "why": f"stage A: Spearman {rec['attribution_spearman']}", "record": rec}


def folder_given(goal_version: int, withheld: bool, mount: bool) -> bool:
    """Whether the goal text names the editor's data folder: only when one is given and not withheld. Goal text v2 names the folder
    in its own body, so v2 without one is refused (the known-answer run R1 runs v3 with no folder; v4 names the folder only through
    its template keys, so it runs either way)."""
    given = mount and not withheld
    if goal_version == 2 and not given:
        raise ValueError("goal text v2 says the data folder holds a map of the neurons: give --mount-s3, or run --goal-version 3")
    return given


def dev_rows_match(rows_path: Path, dev_path: Path, earlier: dict, s_key: str) -> None:
    """Raises unless rows read by an earlier run (`--dev-rows-from`) are this run's: that run's S is the pin `s_key` with no override,
    and the rows hold this run's `dev` items, id and gold bytes, in order."""
    import pandas as pd
    from infra.pg.bytegraft_items import read_jsonl
    if earlier["s_key"] != s_key or earlier["s_override"]:
        raise ValueError(f"--dev-rows-from: that run's S differs (s_key {earlier['s_key']}, override {earlier['s_override']})")
    rows = pd.read_parquet(rows_path)
    if [(i, bytes(g)) for i, g in zip(rows["id"], rows["gold"])] != [(x["id"], x["gold"].encode("utf-8")) for x in read_jsonl(dev_path)]:
        raise ValueError(f"--dev-rows-from: {rows_path.name} holds other items than this run's dev")


def fill_script(steps: list, sets: list) -> list:
    """The script backend's steps with each `<<NAME>>` in a python cell replaced by the value of a NAME=VALUE in `sets`
    (`--script-set`). A NAME the script does not hold, or a placeholder left unfilled, raises."""
    values = dict(s.split("=", 1) for s in sets)
    text = json.dumps(steps)
    for name, value in values.items():
        if f"<<{name}>>" not in text:
            raise ValueError(f"--script-set {name}: the script has no <<{name}>>")
        text = text.replace(f"<<{name}>>", value)
    if "<<" in text and ">>" in text.split("<<", 1)[1]:
        raise ValueError(f"the script still holds a placeholder: {text.split('<<', 1)[1].split('>>', 1)[0]}")
    return json.loads(text)


def s3_get(uri: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    verb = ["sync", uri, str(dest)] if uri.endswith("/") else ["cp", uri, str(dest)]
    subprocess.run(["aws", "s3", *verb, "--only-show-errors"], check=True)


def fetch_bank(a, inputs: Path) -> None:
    """dev, probe, guard_proxy, D_c, D_o and the word lists, hashed against bank/manifest.json, before bwrap starts."""
    s3_get(f"{a.bank_s3.rstrip('/')}/manifest.json", inputs / "manifest.json")
    want = json.loads((inputs / "manifest.json").read_text())
    for file in BANK_FILES.values():
        s3_get(f"{a.bank_s3.rstrip('/')}/{file}", inputs / file)
        got = hashlib.sha256((inputs / file).read_bytes()).hexdigest()
        if got != want[file]:
            raise RuntimeError(f"{file}: sha256 {got} != manifest {want[file]}")


def kernel_files(lib: Path) -> None:
    """The kernel gets the helper library and core and not the repo."""
    dest = lib / "infra" / "pg"
    dest.mkdir(parents=True)
    (lib / "infra" / "__init__.py").touch()
    (dest / "__init__.py").touch()
    for file in LIB_FILES:
        shutil.copyfile(REPO / "infra" / "pg" / file, dest / file)


def start_patch(a, inputs: Path) -> Path:
    dest = inputs / "start"
    if a.start_patch == "empty":
        from infra.pg import bytegraft_models
        dest.mkdir()
        bytegraft_models.Patch(ops=[], arrays={}).write(dest)
    else:
        s3_get(a.start_patch.rstrip("/") + "/", dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--backend", choices=("anthropic", "script"), default="anthropic")
    ap.add_argument("--script", default=None, help="steps for the script backend, a path in the repo")
    ap.add_argument("--script-set", action="append", default=[], help="NAME=VALUE for a <<NAME>> placeholder in the script's cells")
    ap.add_argument("--script-input", action="append", default=[], help="an S3 file the script's cells read, copied before the kernel starts "
                    "to its inputs as /work/in/script_input/<the file's name> (the components refit mode reads an earlier components run's files)")
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--start-patch", default="empty", help="S3 prefix of a patch, or empty")
    ap.add_argument("--notes", default=None, help="notes from earlier runs: an S3 file, or a file in the repo")
    ap.add_argument("--notes-withheld", action="store_true", help="no earlier notes and no editor's data folder")
    ap.add_argument("--seed", type=int, default=1, help="kernel seed")
    ap.add_argument("--check-s3", required=True, help="the item-set build job's scorer/check_r<k>.jsonl; no seed reaches this instance")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--eta", type=float, required=True, help="Ladder step, SPEC 5.4")
    ap.add_argument("--ladder-best", type=float, default=None)
    for name in ("--C-F", "--C-S", "--C-P0", "--t-dev", "--t-fit"):
        ap.add_argument(name, type=float, required=True)
    ap.add_argument("--chain", required=True, help="how P0 was made, for the goal text")
    ap.add_argument("--f", type=float, required=True, help="L40S slowdown from J0b")
    ap.add_argument("--float-drift", action="store_true", help="G-IDENT stamped FLOAT-DRIFT")
    ap.add_argument("--goal-version", type=int, default=2, choices=(1, 2, 3, 4, 5, 6, 7), help="SPEC 9.5 text; 3 for the known-answer run R1; 4 to 6 for runs from S, with or without a data folder; 5 to 7 need --beat; 6 adds the rank-1 write; 7 starts from a stored low-rank patch and compresses it, its --beat file with the components script's curve")
    ap.add_argument("--s-override", default=None, help="S3 URI of a safetensors state that stands in for S: the control run R1's defective F")
    ap.add_argument("--planted", default=None, help="S3 URI of the planted list beside --s-override (look2's out/planted.json), for R1's reason scores")
    ap.add_argument("--angle", default="none", choices=tuple(ANGLES), help="the suggested first angle in the goal text, v2 only")
    ap.add_argument("--route", choices=sandbox.ROUTES, required=True, help="the sandbox mode J0c chose")
    ap.add_argument("--python-kernel", required=True)
    ap.add_argument("--python-scorer", required=True)
    ap.add_argument("--python-loop", required=True, help="a venv with anthropic")
    ap.add_argument("--venvs", required=True, help="comma list bound read-only into the sandbox")
    ap.add_argument("--hf", default="/opt/hf-cache/hf")
    ap.add_argument("--bank-s3", required=True, help="the item-set folder results/bytegraft/bank/season_<k>/ as an S3 URI")
    ap.add_argument("--mount-s3", default=None, help="the round's read-only editor's data folder as an S3 URI")
    ap.add_argument("--key-param", default=None, help="SSM parameter of the API key, for the anthropic backend")
    ap.add_argument("--key-name", default="key 1", help="for the spend-log row")
    ap.add_argument("--model", default=MODEL, help="the editor's model id (SPEC 9.4); each turn records the id the API answered with")
    ap.add_argument("--dev-bases", action="store_true", help="read F and S on dev before the first turn and put them in the goal text, as R1 "
                    "does (the scorer's R1 reads, out/r1_dev.json; metrics.json then carries r1_pass, the 2-point read against F); the "
                    "start patch must be empty")
    ap.add_argument("--resume-from", default=None, help="S3 URI of the last attempt's out/")
    ap.add_argument("--beat", default=None, help="goal texts v5 to v7: a JSON file, in the repo or on S3, naming the patch to beat, "
                                                  "{name, dev, N, check_gain, context (optional)}; v7 also its \"curve\" (beat_from_run.py --curve)")
    ap.add_argument("--dev-rows-from", default=None, help="an earlier editor run's out/ (S3 prefix) whose --dev-bases rows of S and F on "
                                                          "dev go to the kernel's inputs, as --dev-bases puts them there, when S and dev match")
    ap.add_argument("--s-check-rows", default=None, help="an earlier editor run's out/ (S3 prefix): its S rows on `check`, used in place of "
                                                         "that read when its S and this run's `check` items match (Scorer.given_rows)")
    ap.add_argument("--work", default="/work/job")
    ap.add_argument("--limit-seconds", type=float, default=None, help="coordination tests only: kernel seconds")
    ap.add_argument("--limit-turns", type=int, default=None, help="coordination tests only")
    ap.add_argument("--limit-dollars", type=float, default=None, help="coordination tests only")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing

    if a.notes_withheld and a.notes:
        raise ValueError("--notes with --notes-withheld")
    if bool(a.s_override) != bool(a.planted):
        raise ValueError("--s-override and --planted go together: R1 scores the editor's reasons against the planted list")
    folder = folder_given(a.goal_version, a.notes_withheld, bool(a.mount_s3))
    if (a.goal_version in (5, 6, 7)) != bool(a.beat):
        raise ValueError("--beat goes with goal texts v5 to v7 and only with them: they name the patch to beat")

    out, work = Path(a.out), Path(a.work)
    private = work / "private"
    inputs, lib, bank = work / "in", work / "lib", work / "bank"
    for d in (out, private, inputs, lib, bank):
        d.mkdir(parents=True, exist_ok=True)
    os.chmod(private, 0o700)
    fetch_bank(a, inputs)
    for uri in a.script_input:
        s3_get(uri, inputs / "script_input" / uri.rstrip("/").rsplit("/", 1)[1])
    override = None
    if a.s_override:
        s3_get(a.s_override, inputs / "s_override.safetensors")
        override = str(inputs / "s_override.safetensors")
        s3_get(a.planted, private / "planted.json")
    kernel_files(lib)
    start = start_patch(a, inputs)
    if a.mount_s3 and not a.notes_withheld:
        s3_get(a.mount_s3.rstrip("/") + "/", bank)
    earlier = ""
    if a.notes:
        if a.notes.startswith("s3://"):
            s3_get(a.notes, private / "notes.md")
        else:
            shutil.copyfile(REPO / a.notes, private / "notes.md")
        earlier = (private / "notes.md").read_text()
    s3_get(a.check_s3, private / "check.jsonl")
    check = {"file": str(private / "check.jsonl")}
    s_check = None
    if a.s_check_rows:
        s_check = {"rows": str(private / "s_check_rows.parquet"), "config": str(private / "s_check_config.json")}
        s3_get(a.s_check_rows.rstrip("/") + "/S_check/items.parquet", Path(s_check["rows"]))
        s3_get(a.s_check_rows.rstrip("/") + "/config.json", Path(s_check["config"]))
    resume_from = None
    if a.resume_from:
        resume_from = private / "resume_from"
        s3_get(a.resume_from.rstrip("/") + "/", resume_from)

    sandbox.ensure_bwrap()
    sandbox.set_apparmor()
    if a.route == "rootns":
        sandbox.egress_rule()
    quota = work / "quota"
    sandbox.mount_quota(work / "quota.img", quota, sandbox.QUOTA_GB)
    scratch, outbox = quota / "scratch", quota / "outbox"
    for d in (scratch, outbox):
        d.mkdir()
        os.chown(d, sandbox.KERNEL_UID if a.route == "rootns" else 0, sandbox.KERNEL_UID if a.route == "rootns" else 0)
    cgroup = sandbox.make_cgroup("bytegraft_kernel")

    in_box = {k: f"/work/in/{v}" for k, v in BANK_FILES.items()}
    flag = attribution_flag(bank, a.notes_withheld or not a.mount_s3)
    kernel_json = inputs / "kernel.json"
    kernel_json.write_text(json.dumps({**in_box, "core": "real", "seed": a.seed, "device": "cuda", "outbox": "/work/outbox",
                                       "scratch": "/work/scratch", "start_patch": "/work/in/start",
                                       "attribution_check": flag["record"] if flag["offered"] else None,
                                       **({"s_override": "/work/in/s_override.safetensors"} if override else {})}))
    paths = sandbox.Paths(str(scratch), str(outbox), str(inputs), str(bank), str(lib), a.hf, tuple(a.venvs.split(",")))
    worker = [a.python_kernel, "-m", "infra.pg.bytegraft_kernel", "--capture", f"/work/scratch/{CAPTURE_NAME}",
              "--startup", kernel_startup("/work/in/kernel.json")]
    # bwrap's pid 1 inside the sandbox may keep its parent's environment, so the parent gets no key either
    scorer_env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    kernel = {"argv": sandbox.in_cgroup(cgroup, sandbox.bwrap_argv(a.route, paths, worker)), "capture_dir": str(scratch),
              "control": {"kind": "cgroup", "path": str(cgroup)}, "env": sandbox.scrubbed_env(), "cwd": None, "stderr": str(out / "kernel.stderr.log")}

    bank_note = "" if a.notes_withheld else ("Your data folder, read-only, at /work/bank: BOARD_editor.md (the results table), lessons.jsonl, archive patches, "
                                             "tensors.parquet, neurons.npz, swap_map.json, layer_map.json, the neuron map and the copy-effect map in neurons_topk/ "
                                             "(top_contexts reads it), round 1 stage A's records in rounds/R1/stage_a*.json, the slice reads, the reader runs' "
                                             "DIAGNOSIS.md, SVDs of the delta, deep/.")
    if not folder:
        bank_note = ""            # no data folder was given, so the goal text names none
    script = None
    if a.script:
        script = str(private / "script.json")
        Path(script).write_text(json.dumps(fill_script(json.loads((REPO / a.script).read_text()), a.script_set)))
    config_path = private / "config.json"
    goal = {"cap": a.cap, "C_F": a.C_F, "C_S": a.C_S, "chain": a.chain, "C_P0": a.C_P0, "t_dev": a.t_dev, "t_fit": a.t_fit}
    cfg = run_config(run=a.run, attempt=a.attempt, out=out, private=private, outbox=outbox, config_path=config_path, goal=goal,
                     cap=a.cap, core="real", backend=a.backend, script=script, f=a.f,
                     dev=str(inputs / BANK_FILES["dev"]), start_patch=str(start), check=check, kernel=kernel, python=[a.python_scorer], env=scorer_env, earlier_notes=earlier, bank_paths=bank_note,
                     notes_withheld=a.notes_withheld, eta=a.eta, ladder_best=a.ladder_best,
                     resume_from=str(resume_from) if resume_from else None, goal_version=a.goal_version, s_override=override,
                     float_drift=a.float_drift, key_name=a.key_name, scratch=scratch, angle=a.angle,
                     attribution_offered=flag["offered"], model=a.model, r1=bool(a.planted) or a.dev_bases)
    cfg["attribution"] = flag
    cfg["s_check_rows"] = s_check
    if a.beat and a.beat.startswith("s3://"):
        s3_get(a.beat, private / "beat.json")
    cfg["beat"] = json.loads((private / "beat.json" if a.beat.startswith("s3://") else REPO / a.beat).read_text()) if a.beat else None
    if a.dev_rows_from:       # S's and F's rows on dev from an earlier run, for goal text v4, in place of reading them again
        if a.dev_bases:
            raise ValueError("--dev-rows-from and --dev-bases both give the dev rows")
        s3_get(a.dev_rows_from.rstrip("/") + "/config.json", private / "dev_rows_config.json")
        for name in ("S", "F"):
            dest = inputs / f"dev_rows_{name}.parquet"
            s3_get(f"{a.dev_rows_from.rstrip('/')}/{name}_dev/items.parquet", dest)
            dev_rows_match(dest, inputs / BANK_FILES["dev"], json.loads((private / "dev_rows_config.json").read_text()), cfg["s_key"])
        cfg["dev_rows"] = True
    for key, value in (("seconds", a.limit_seconds), ("turns", a.limit_turns), ("dollars", a.limit_dollars)):
        if value is not None:
            cfg["limits"][key] = value
    config_path.write_text(json.dumps(cfg))
    public = {**{k: v for k, v in cfg.items() if k != "env"}, "kernel": {k: v for k, v in kernel.items() if k != "env"}}
    (out / "config.json").write_text(json.dumps(public, indent=1))

    loop_env = dict(os.environ)
    if a.backend == "anthropic":
        loop_env["ANTHROPIC_API_KEY"] = subprocess.run(
            ["aws", "ssm", "get-parameter", "--name", a.key_param, "--with-decryption", "--query", "Parameter.Value",
             "--output", "text", "--region", "us-east-1"], check=True, capture_output=True, text=True).stdout.strip()
    loop = subprocess.Popen([a.python_loop, "-m", "infra.pg.bytegraft_loop", "--config", str(config_path)], cwd=REPO, env=loop_env)
    code = loop.wait()
    status = {0: "finished", EXIT_RESUMABLE: "resumable"}.get(code, "failed")

    logs = copy_logs(scratch, out)        # the loop copies them after every tool call too; this is the last copy
    r1 = None
    if a.planted:
        from infra.pg import bytegraft_board as W
        r1 = W.r1_reasons(W.read_jsonl(out / "manifest.jsonl"), W.read_jsonl(out / "patch_reasons.jsonl"),
                          json.loads((private / "planted.json").read_text())["neurons"])
    meter = json.loads((out / "meter.json").read_text())
    result = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
    (out / "metrics.json").write_text(json.dumps({"status": status, "exit_code": code, "attempt": a.attempt, "meter": meter,
                                                  "goal_version": a.goal_version, "goal_sha256": GOAL_SHA256[a.goal_version],
                                                  "angle": a.angle, "fit_log": logs["fit_log.jsonl"], "logs": logs, "r1_reasons": r1,
                                                  "r1_pass": result.get("r1_pass"), "failed_step": result.get("failed_step")},
                                                 indent=1))
    sys.exit(code)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
