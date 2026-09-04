"""MENDELEEV launcher (§11, §12.1): roster cells → one server-side job per (row, kind), lane-aware, with
the roster updated to RUNNING + a live handle at launch and to DONE/FAILED at collection. Local, weight-free.

  python scripts/matrix_launch.py plan --session S1                 # print the job table (default: dry)
  python scripts/matrix_launch.py go   --session S1 [--groups 2_beh,5c_beh] [--smoke]
  python scripts/matrix_launch.py collect                           # read STATUS markers over EVERY session, mark DONE/FAILED
  python scripts/matrix_launch.py collect --session S4               # ... or restrict it to one
  python scripts/matrix_launch.py mark --group 2_beh --status FAILED --why "..."

A group = every roster cell one job produces. Behaviour: all behaviour columns of a row in ONE job (one model
load). Graft: pass 1 → pass 2 → W in ONE job (the bracketing rule is frozen; no human between passes).
Recovery: one job per (row, recipe, arm). AWS jobs go through `infra/aws_pg/pg run` with the §11.1 type
ladder; Vast jobs print the manifest + `controller.py rent` line (the operator runs it; the watchdog tracks it).
Fresh S3 prefix per attempt: results/mdl/<session>/<group>/<attempt>."""
import argparse
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import matrix_s3 as MS  # noqa: E402
from infra.pg import matrix_models as MM  # noqa: E402 (weight-free: heavy imports are inside its functions)

ROSTER = ROOT / "studies/lineage/cross-lineage/results/mendeleev_roster.json"
PG = ROOT / "infra/aws_pg/pg"
BUCKET = "pg-lineage-769063704696"
TYPES = "g6e.2xlarge,g6e.4xlarge"
BEH_COLS = ["S", "S-k", "F1", "F2", "F3", "F4", "F5", "H", "K", "K-shuffle-null", "RFP", "ppl", "U", "A", "TQ", "P", "O", "K-posctrl",
            "ppl-rerun",
            # §6.10 unlearning readouts on the WMDP eval split. `matrix_behaviour.ALL_COLS` has produced
            # them since 2026-09-03 and `matrix_roster_build` emits the row-7 cells, but this list did
            # not name them, so `gid_kind` fell through to the `<row>_<col>` default of kind `other` —
            # NO-JOB, a pack `pack_cmd` asserts against, and two cells that could NEVER have launched.
            # They are off `matrix_behaviour.DEFAULT_COLS`, so only an explicit `--cols` buys them, and
            # only the row-7 behaviour cell loads the parent whose S_W/K_W margin the recovery job's
            # dose-0 identity gate and its S_W_rec/K_W_rec fractions read.
            "S_W", "K_W"]
COL_ARG = {"K-shuffle-null": "K-null", "K-posctrl": "K", "ppl-rerun": "ppl"}
# `ppl-rerun` is the §6.5 forward fix re-measuring ONE column on a row whose other columns are unaffected
# (2026-09-03). It gets its OWN group id (`<row>_ppl`, not `<row>_beh`) for two reasons: the row's real
# behaviour group must stay matchable in its own queue slot, and a re-run must never take the place of an
# unrun science pack in the fill order.
RERUN_COLS = {"ppl-rerun": "ppl"}
# Every repo in the S3 weight cache. ONE list, in `matrix_models` (the module the jobs themselves import
# and the module that writes `s3_cached` into every manifest) — duplicating it here is how the two copies
# drifted, five repos against the bucket's fifteen. Each cached dir holds exactly one snapshot whose sha
# equals the pinned matrix_models.KNOWN sha, so a synced dir resolves offline at the revision the jobs ask
# for. `verify_s3_cache()` re-reads the bucket at launch time: the listing, not the list, is the authority.
S3_CACHED_REPOS = MM.S3_CACHED
# row -> the HF cache dirs `pg run --weights` syncs, DERIVED from that row's own repos (org/name ->
# models--org--name); never hand-written, so it cannot name a dir the cache does not hold. A row absent
# here launches --no-weights and re-downloads every model from the hub — that is what stalled two Vast
# rentals on 2026-09-03, and why this map now covers every row the cache can serve. A row whose repos are
# only PARTLY cached lists the cached ones: the rest download from the hub in-job (the matrix jobs call
# hf_online_setup, which flips run_job.sh's HF_HUB_OFFLINE=1 back off), so the fallback is per-model.
S3_CACHED = {row: ",".join("models--" + r.replace("/", "--")
                           for r in MM.row_repos(row) if r in S3_CACHED_REPOS)
             for row in MM.ROWS}
S3_CACHED = {row: dirs for row, dirs in S3_CACHED.items() if dirs}
BUDGET_MIN = {"beh": 300, "graft": 420, "rec": 480, "noether": 300}   # noether: 3.0 est GPU-h, its own docstring says 300


def verify_s3_cache():
    """Fail loud if a repo we flag as cached is not in the bucket right now; note anything the bucket
    holds that no row claims.

    `matrix_models.S3_CACHED` is hand-written, and `pg run --weights` copies it into the job manifest as
    provenance, so a stale entry cannot mis-launch (an absent dir just falls back to the hub) but it
    makes the manifest record something false. The bucket is the authority and it is read AT USE TIME —
    the same rule `scripts/matrix_vast.py:weights_plan` applies on the Vast lane."""
    r = subprocess.run(["aws", "s3", "ls", f"s3://{BUCKET}/weights/hf/hub/", "--profile", "fuelos",
                        "--region", "us-east-1"], capture_output=True, text=True)
    assert r.returncode == 0, f"cannot list the weight cache: {r.stderr.strip()[:300]}"
    have = {ln.split("PRE ", 1)[1].rstrip("/") for ln in r.stdout.splitlines() if " PRE " in ln}
    claimed = {"models--" + repo.replace("/", "--"): repo for repo in S3_CACHED_REPOS}
    stale = sorted(claimed[d] for d in claimed if d not in have)
    assert not stale, (f"matrix_models.S3_CACHED claims {stale}, which s3://{BUCKET}/weights/hf/hub/ does "
                       "not hold — the bucket is the authority; fix the list before launching")
    behind = sorted(d for d in have - set(claimed) if d.startswith("models--"))
    if behind:
        print(f"  note: the weight cache also holds {behind}, which matrix_models.S3_CACHED does not name")
    return have


def s3_text(key: str) -> str:
    r = subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{key}", "-", "--profile", "fuelos",
                        "--region", "us-east-1"], capture_output=True, text=True)
    assert r.returncode == 0, f"resolved {key} but could not read it: {r.stderr.strip()[:200]}"
    return r.stdout.strip()


def attempt_root(artifact: str) -> str:
    """`results/mdl/<session>/<group>/<attempt>` — the deepest prefix that belongs to ONE attempt.

    Both AWS layouts agree on the first five segments, and that is the whole point:
      pack    results/mdl/S3/1b-pi0_beh_1b-pi0_graft/rs1/out/1b-pi0_beh -> .../rs1
      single  results/mdl/S4/3b_beh/pinfix1                             -> itself
    A Vast artifact (`results/mdl/mendeleev_<rental>/cells/<cid>`) is also five segments, so it maps to
    itself and the Vast branches below, which must reach the RENTAL root, keep using `find_up`."""
    return "/".join(artifact.rstrip("/").split("/")[:5])


def _this_attempt(artifact: str, name: str):
    """`name` under THIS attempt's prefix, or None. Never a sibling attempt's copy.

    `MS.find_up` climbs two levels, which is exactly right for the pack layout (`<attempt>/out/<gid>` ->
    `<attempt>`) and exactly wrong for the single-group one, where the roster artifact IS the attempt
    prefix — two levels then land on `<session>/<group>`, the sibling-attempt trap `matrix_s3.find_up`
    documents and forbids. The level bound alone cannot close it, because the same bound has to mean two
    different depths on the two layouts. Anchoring on the attempt prefix does.

    Caught live on 2026-09-03: a relaunched `3b_beh/pinfix1` was marked FAILED three minutes after launch
    from the previous attempt's `3b_beh/rs1/STATUS`, with its instance still running and no marker of its
    own anywhere. Before the session fix above this was invisible, because `collect` never looked."""
    return MS.find(attempt_root(artifact), name)


def cell_outcome(artifact: str):
    """(status, reason) for one artifact prefix; (None, reason) while it is still in flight.

    The two lanes signal completion differently, and NEITHER key is built by string surgery on the
    artifact handle — both are resolved by listing (`scripts/matrix_s3`):
      AWS   `STATUS` at the JOB prefix, whose body ends `exit=<n>`. It is resolved under THIS attempt's
            root (`_this_attempt`), which covers both AWS layouts — the pack lane's cell artifact sits two
            levels below it, the single-group lane's artifact IS it — and can never reach a sibling
            attempt's marker, which a level-counting climb does on the single-group lane.
      Vast  NO STATUS is ever written. A cell is done when `cells/<cid>/_done.json` exists (run_cells
            writes it only after re-listing S3 and verifying every artifact's size), and the rental is
            over when `_rental_complete.json` sits at the rental root. A rental that completed without
            this cell's `_done.json` means the cell did not bank — that is a FAILED cell, not a pending one.
    The old code read `split("/out/")[0] + "/STATUS"`, which on the Vast lane names a marker that lane
    never writes: every Vast cell stayed RUNNING for ever.

    A marker under `attempts/<n>/` belongs to a SUPERSEDED attempt (watchdog.archive_attempt moves the
    dead attempt's markers there before a respawn), so it is never read as this attempt's outcome.

    A PACK instance runs SEVERAL steps behind ONE STATUS, so the pack marker is the pipeline's exit and
    not any single step's: on 2026-09-03 `5c_beh+5c_graft` banked a complete `5c_beh` (returncode 0,
    stage `done`, samples present) and then died in `5c_graft` on an argparse error, and the pack STATUS
    `exit=1` marked all 13 finished behaviour cells FAILED — 82 min of good GPU work queued for a re-run
    it did not need. `out/pipeline_status.json` carries each step's OWN state and returncode, so it is
    the per-step authority and is read first; a step still `running`, or one the pipeline aborted before
    reaching, is absent or unfinished here and falls through to the pack marker as before."""
    ps = _this_attempt(artifact, "pipeline_status.json")
    gid = artifact.rstrip("/").rsplit("/", 1)[-1]
    if ps is not None and "/attempts/" not in ps:
        mine = [s for s in json.loads(s3_text(ps)).get("steps", []) if s.get("name") == gid]
        if mine and mine[0].get("state") in ("ok", "failed"):
            st = mine[0]["state"]
            return ("DONE" if st == "ok" else "FAILED"), \
                   f"pipeline step {gid} {st} (rc={mine[0].get('returncode')})"
    key = _this_attempt(artifact, "STATUS")
    if key is not None and "/attempts/" not in key:
        body = s3_text(key)
        return ("DONE" if body.endswith("exit=0") else "FAILED"), f"STATUS {body}"
    if MS.find(artifact, "_done.json") is not None:
        return "DONE", "vast _done.json (artifacts banked and size-verified)"
    comp = MS.find_up(artifact, "_rental_complete.json")
    if comp is not None and "/attempts/" not in comp:
        ec = json.loads(s3_text(comp)).get("exit_code")
        return "FAILED", f"rental complete with no _done.json for this cell (exit_code={ec})"
    return None, "no STATUS, no _done.json, no _rental_complete.json"


def load():
    return json.loads(ROSTER.read_text())


def save(r):
    ROSTER.write_text(json.dumps(r, indent=1))
    subprocess.run([sys.executable, str(ROOT / "scripts/matrix_check.py")], check=True, capture_output=True)


def gid_kind(row, col):
    """(group_id, kind) for ONE roster cell, or None for a column that produces no job.

    The one place a cell's group id is decided. `groups_for` applies it to NEW cells; `roster_gids`
    applies it to every cell whatever its status, which is what lets `fill` tell "this pack is already
    running or done" apart from "this pack name matches nothing in the roster"."""
    if col in RERUN_COLS:
        return f"{row}_{RERUN_COLS[col]}", "beh"
    if col in BEH_COLS:
        return f"{row}_beh", "beh"
    if col in ("G", "W"):
        return f"{row}_graft", "graft"
    if col == "NOETHER-W1":
        # The delegated NOETHER wave-1 sweep (spec 2026-09-02_noether_spec.md, claim C12). Its group
        # id is `noether_W1` — NOT the `<row>_<col>` default, which produced `2_NOETHER-W1` of kind
        # `other`: a name the QUEUE's own `("S7", "noether_W1")` entry could never match and a kind
        # `pack_cmd` refuses. The entry was a silent no-op (`fill` read an unmatched pack as
        # "already running or done" and moved on), so the cell would never have launched. That silence
        # is now impossible: `queue_defects` prints an UNMATCHED warning for any such entry.
        # W2/W3 stay `other` on purpose: they are a different job (aligned diffs + gemma-3 controls,
        # §S10) that does not exist yet, and they depend on this cell.
        return "noether_W1", "noether"
    if col.startswith("REC") or col in ("REH", "GB", "SUB", "IM", "recipe-invariance"):
        if col == "recipe-invariance":
            return None                       # offline (matrix_verdicts), no job
        return f"{row}_{col.replace('REC-', 'rec_').replace('-', '_')}", "rec"
    return f"{row}_{col}", "other"


def roster_gids(r):
    """{group_id: {session: {status: n}}} over EVERY cell, whatever its status.

    `groups_for` returns NEW cells only, so a pack absent from it is ambiguous. This resolves the
    ambiguity: present here under the queued session = already RUNNING/DONE/VOID/PARKED; absent = a
    name that can never fire."""
    out = {}
    for c in r["cells"]:
        gk = gid_kind(c["row"], c["col"])
        if gk is None:
            continue
        d = out.setdefault(gk[0], {}).setdefault(c["session"], {})
        d[c["status"]] = d.get(c["status"], 0) + 1
    return out


def queue_defects(r):
    """Every QUEUE group id that matches NO roster cell in its queued session — it can never launch.

    Returned as [(session, gid, sessions_that_do_hold_it)] and printed loudly by `fill`. Checked over
    the WHOLE queue, before and independently of the capacity loop, so a dead entry is reported even
    when the quota is full and the loop breaks early."""
    known = roster_gids(r)
    return [(sess, gid, sorted(known.get(gid, {})))
            for sess, pack in QUEUE for gid in pack.split("+") if sess not in known.get(gid, {})]


def _launch_stamp() -> dict:
    """What code this cell was launched with, and when.

    The roster records status and artifact but nothing about PROVENANCE, so a FAILED cell is
    indistinguishable from a cell that failed on code we have since fixed. That cost real time three
    times on 2026-09-03/04 — a stale STATUS marker closing a live job, a mid-run partial artifact scored
    as a result, and a pre-fix traceback read as a recurrence — and each was resolved by hand-comparing
    a launch tag against a commit time. With this stamped, `sha` older than the fix means "stale, requeue
    and ignore", and `sha` at HEAD means "the fix did not work", which are opposite actions.
    """
    import datetime
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True)
    return {"launched_sha": sha.stdout.strip() or "unknown",
            "launched_at": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}


def groups_for(r, session):
    """Return {group_id: {"kind", "row", "lane", "cells": [...], "module", "args"}} for NEW cells of a session."""
    g = {}
    for c in r["cells"]:
        if c["session"] != session or c["status"] != "NEW":
            continue
        row, col = c["row"], c["col"]
        gk = gid_kind(row, col)
        if gk is None:
            continue
        gid, kind = gk
        e = g.setdefault(gid, {"kind": kind, "row": row, "lane": c["lane"], "cells": [], "cols": []})
        e["cells"].append(c["id"]); e["cols"].append(col)
    for gid, e in g.items():
        row = e["row"]
        if e["kind"] == "beh":
            want = {COL_ARG.get(x, x) for x in e["cols"]}
            # S/K always: preflight + confirmation half + S-k rule. The exception is a single-column
            # re-run, where the letter readouts are already banked from the original job and re-buying
            # them would cost GPU time for nothing. The C1 preflight and the secondary head are readouts
            # of THOSE columns, so they come off with them (the preflight asserts S/K are present).
            rerun = all(x in RERUN_COLS for x in e["cols"])
            cols = sorted(want if rerun else want | {"S", "K"})
            e["module"] = "infra.aws_pg.jobs.matrix_behaviour"
            e["args"] = f"--row {row} --cols {','.join(cols)} --halves discovery,confirmation"
            if row == "2" and not rerun:
                e["args"] += " --preflight-c1 studies/lineage/cross-lineage/results/carrel_metrics.json"
            if row.startswith("1b") and not rerun:
                e["args"] += " --secondary-head"      # π0 own head primary, PG1 head secondary (§1.2, confound 7)
        elif e["kind"] == "graft":
            e["module"] = "infra.aws_pg.jobs.matrix_graft"
            # `--transplant`, NOT `--then-transplant`: matrix_graft's parser has no such flag and argparse
            # exits rc=2 before a single weight loads. That typo cost two packs on 2026-09-03 — `2_graft`
            # (whole instance wasted) and `5c_beh+5c_graft` (the K positive control's graft half, after
            # 82 min of behaviour work had already banked). `--then-pass2 --transplant` is exactly the
            # pair matrix_graft's own self-test drives (its `--dryrun` block), so a dry-run covers it.
            # `--transplant` only when this group actually OWNS a W cell. Row 3c-ER has G and no W (the
            # spec runs the transplant only where a loss exists, §3), so the flat template would have
            # bought an unrostered transplant pass on every 3c-ER graft. Every row that has both keeps
            # the frozen bracketing (pass 1 → pass 2 → W in ONE job, no human between passes).
            e["args"] = f"--row {row} --pass 1 --stride 2 --then-pass2" + (" --transplant" if "W" in e["cols"] else "")
        elif e["kind"] == "rec":
            col = e["cols"][0]
            recipe = "r512" if "r512" in col else ("r64" if "r64" in col else ("full" if "full" in col else "r512"))
            arm = "scratch" if col.endswith("scratch") else ("healthy" if "healthy" in col else (
                "permuted" if "permuted" in col else ("reh" if col == "REH" else "rec")))
            # `--sub` ALONE cannot launch: `matrix_recovery._parse` asserts
            # "--sub needs --unrelated-adapter (the binding D9 null; Haar alone cannot fail)" and the job
            # dies before a weight loads. The reason is scientific, not clerical — two gradient updates
            # on ONE base share that base's input-covariance directions, so a Haar-random null has no
            # way to fail and the overlap statistic would be cannot-fail (confound 35). The binding null
            # is an UNRELATED UPDATE on the same base: the arithmetic IM adapter. Spec §6.6 —
            # "S2 runs `IM-arith` before `SUB` on row 2, S5 likewise on row 3b" — which is why the QUEUE
            # orders `<row>_IM` before `<row>_SUB` inside one pack. The placeholder is resolved by
            # `pack_cmd` against the IM step's own output directory in the SAME instance.
            sub = {"GB": " --gb", "IM": " --im all",
                   "SUB": " --sub --unrelated-adapter {im_arith_adapter}"}.get(col, "")
            # `--adam-offload` on full-FT: the spec's FALLBACK branch, now taken because its condition
            # fired. §11.2 placed row-2 full-FT on the L40S at "≈ 38 GB nominal on-GPU" (decoder scope
            # 2.0 B, not the whole 3 B) and named offload as the fallback IF that OOMs. It OOMed, on the
            # artifact: `results/mdl/S2/2_rec_full_2_rec_full_scratch/a145137` died in
            # `gemma2.Gemma2RMSNorm.forward` with "CUDA out of memory. Tried to allocate 22.00 MiB. GPU 0
            # has a total capacity of 44.39 GiB of which 7.31 MiB is free" — 43.74 GiB already allocated,
            # i.e. the nominal estimate was optimistic by the width of the Adam state. Taking a
            # pre-specified branch on its stated trigger is not an improvisation; passing it up front
            # would have been.
            offload = " --adam-offload" if recipe == "full" else ""
            e["module"] = "infra.aws_pg.jobs.matrix_recovery"
            e["args"] = f"--row {row} --recipe {recipe} --arm {arm}{sub}{offload} --behaviour-metrics s3://{BUCKET}/results/mdl/{{beh_prefix}}/out/metrics.json"
        elif e["kind"] == "noether":
            # No args: every knob (band 10,12,14 · stride 2 · ranks 1,8,64,512 · n_per_subject 5 ·
            # seed 1337) already defaults to the value frozen in the NOETHER spec §5-§6, and run_job.sh
            # appends `--out`. The pair it builds is `build_before_after(pg_key="PG")` =
            # paligemma2-3b-pt-224 with its decoder reset to gemma-2-2b — exactly `MM.row_repos("2")`,
            # so the row-2 weight-cache entry syncs the right snapshots. NOTE: this job has no `--smoke`
            # flag; a `fill --smoke` reaching this pack dies at argparse (loud, not silent).
            e["module"] = "infra.aws_pg.jobs.noether_sweep"
            e["args"] = ""
        else:
            e["module"], e["args"] = "(manual: " + ",".join(e["cols"]) + ")", ""
    return g


def needs_vision_train(args_list) -> bool:
    """Does any step in this launch need the VQAv2 TRAIN split on the instance?

    `run_job.sh` restores it only under `PG_DATASETS_VISION=1` (3.71 GB — the six
    `train-*-of-00136` shards plus their arrow build). Absent that flag the job re-pulls them from the
    hub mid-run, at GPU prices; present it for every pack, every job pays 3.71 GB it does not read.
    The condition mirrors `matrix_recovery._real_context` EXACTLY — `if ctx.arm == "reh" or a.im` —
    because that is the one place the split is loaded; a launcher rule that is merely similar to the
    job's would restore for the wrong packs in one direction or the other. The 200 SCORED rows are a
    different artifact (`eval_subsets`, always restored, no flag) — this is the training pool.
    """
    return any(" --arm reh" in x or " --im " in x or x.rstrip().endswith(" --im") for x in args_list)


def _with_vision(run: str, args_list) -> str:
    """`pg run` reads PG_DATASETS_VISION off the LAUNCHING shell (infra/aws_pg/pg.render_user_data) and
    passes it into the instance's user-data, so setting it on the command is what reaches the box."""
    return ("PG_DATASETS_VISION=1 " + run) if needs_vision_train(args_list) else run


def types_for(args_or_steps) -> str:
    """Instance types this work may land on.

    `--adam-offload` moves the fp32 Adam state to HOST RAM, so a full-FT job that OOMed on the GPU can
    then be killed by the host OOM-killer instead — which is exactly what happened: row 2's full-FT died
    on the GPU at 44.39 GiB, took the spec's offload fallback, and came back `rc=-9` (SIGKILL, no
    traceback) on a g6e.2xlarge. That box has 32 GiB of host RAM and the offloaded state for a ~2.0 B
    trained scope is ~24 GB before anything else is resident. g6e.4xlarge is the same L40S with 64 GiB,
    so offloaded work is pinned there rather than being allowed to race for whichever type has capacity.
    Everything else keeps the full fallback list, because narrowing it would make every other cell wait
    on one pool."""
    return "g6e.4xlarge" if "--adam-offload" in (args_or_steps or "") else TYPES


def cmd_for(gid, e, session, attempt, smoke, r=None):
    prefix = f"results/mdl/{session}/{gid}/{attempt}"
    if r is not None:                      # the single-group launch path gets the same dependency gate
        assert_deps(r, e["cells"], f"group {gid}", in_pack=set(e["cells"]))
    args = e["args"] + (" --smoke" if smoke else "")
    if e["lane"].startswith("vast"):
        return prefix, f"# VAST lane: manifest infra/vast/manifests/mdl_{gid}.json → python3 infra/vast/controller.py plan/rent ; cell args: {e['module']} {args}"
    w = S3_CACHED.get(e["row"])
    weights = f" --weights {w}" if w else " --no-weights"
    return prefix, _with_vision(f"{PG} run {e['module']} --args \" {args}\" --type {types_for(args)}{weights} --s3-prefix {prefix} "
                                f"--budget-min {BUDGET_MIN.get(e['kind'], 300)} --json --detach", [args])


def pack_cmd(pack, g, r, session, attempt, smoke):
    """Several groups → ONE instance running infra.aws_pg.jobs.pipeline (server-side sequencing; the
    laptop never chains arms). steps.json is uploaded to the pack's prefix; each step writes out/<gid>/."""
    gids = pack.split("+")
    prefix = f"results/mdl/{session}/{pack.replace('+', '_')}/{attempt}"
    # A dependency the roster declares is a GATE, not a note: refuse the pack, naming what is unmet.
    cells = pack_cells(g, gids)
    assert_deps(r, cells, f"pack {pack}", in_pack=set(cells))
    steps, weights, budget = [], set(), 0
    for gid in gids:
        e = g[gid]
        assert not e["lane"].startswith("vast") and e["kind"] != "other", f"{gid} is not an AWS job"
        args = e["args"] + (" --smoke" if smoke else "")
        if "{beh_prefix}" in args:
            beh = f"{e['row']}_beh"
            if beh in gids:
                args = args.replace(f"s3://{BUCKET}/results/mdl/{{beh_prefix}}/out/metrics.json", f"out/{beh}/metrics.json")
            else:
                # DONE, not merely "has an artifact": `matrix_recovery._load_behaviour` asserts
                # cols.S/K for both models on both halves before it loads a weight, and the behaviour
                # job writes metrics.json incrementally, so a RUNNING behaviour cell can hand this job a
                # half-written file and buy a boot for nothing.
                done = [c for c in r["cells"] if c["row"] == e["row"] and c["col"] == "S"
                        and c["status"] == "DONE" and c.get("artifact")]
                assert done, (f"{gid}: row {e['row']} has no DONE behaviour cell "
                              f"({[c['status'] for c in r['cells'] if c['row'] == e['row'] and c['col'] == 'S']}) "
                              "— run the behaviour job first (`fill` defers this pack by itself)")
                # `artifact` means two different things and only one of them fits the template's
                # trailing `/out/metrics.json`. A PACK-launched behaviour cell records the step's own
                # directory, `<prefix>/out/<gid>` (cmd_fill), whose metrics.json is right there —
                # verified on S3: results/mdl/S1b/5c_beh_5c_graft/op23/out/5c_beh/metrics.json. A
                # single-group launch records the JOB PREFIX (cmd_for), whose metrics.json is one `out/`
                # below. Substituting the placeholder alone gave the pack case `.../out/2_beh/out/
                # metrics.json` — a key that does not exist, so `_load_behaviour`'s `aws s3 cp` would
                # exit non-zero and abort the pipeline after the instance had already booted. Every
                # behaviour cell in the QUEUE is pack-launched, so this was the live case, not the edge.
                art = done[0]["artifact"]
                mj = f"s3://{BUCKET}/{art}/metrics.json" if "/out/" in art else f"s3://{BUCKET}/{art}/out/metrics.json"
                args = args.replace(f"s3://{BUCKET}/results/mdl/{{beh_prefix}}/out/metrics.json", mj)
        if "{im_arith_adapter}" in args:
            # The D9 null is a FILE the IM step writes on this same instance: `run_im` puts task `arith`
            # under <step out>/im/arith/, and `save_dose_weights` writes adapters/im_<task>/weights.pt
            # there. Steps run in pack order with cwd = the job root and --out out/<step name>/, the same
            # convention `{beh_prefix}` uses for `out/<gid>/metrics.json`. There is no cross-instance
            # form: `deltas_from_file` does `torch.load(path)` on a local path, so an s3:// URI would not
            # load — the IM step must ride in this pack, which is exactly how the QUEUE names it.
            im = f"{e['row']}_IM"
            assert im in gids, (f"{gid}: --sub needs the arithmetic IM adapter (spec §6.6) and only the "
                                f"{im} step writes it, on this instance's local disk. Pack it as "
                                f"'{im}+{gid}' — {gid} cannot launch alone.")
            args = args.replace("{im_arith_adapter}", f"out/{im}/im/arith/adapters/im_arith/weights.pt")
        steps.append({"name": gid, "module": e["module"], "args": args})
        if S3_CACHED.get(e["row"]):
            weights.update(S3_CACHED[e["row"]].split(","))
        budget += BUDGET_MIN.get(e["kind"], 300)
    steps_path = ROOT / "studies/lineage/cross-lineage/results/mdl_steps" / f"{session}_{pack.replace('+', '_')}_{attempt}.json"
    steps_path.parent.mkdir(parents=True, exist_ok=True); steps_path.write_text(json.dumps(steps, indent=1))
    w = f" --weights {','.join(sorted(weights))}" if weights else " --no-weights"
    up = f"aws s3 cp {steps_path} s3://{BUCKET}/{prefix}/steps.json --profile fuelos --region us-east-1"
    run = _with_vision(f"{PG} run infra.aws_pg.jobs.pipeline --args \" --steps-s3 s3://{BUCKET}/{prefix}/steps.json\" --type {types_for(json.dumps(steps))}{w} "
                       f"--s3-prefix {prefix} --budget-min {min(budget, 1380)} --json --detach",
                       [st["args"] for st in steps])
    return prefix, gids, up, run


def unmet_deps(r, cell_ids, in_pack=()):
    """[(cell_id, dep_id, dep_status)] for every `depends_on` target of `cell_ids` that is not DONE.
    A dependency riding in the SAME pack (`in_pack`) is sequenced ahead by the pipeline and is exempt.

    DEFECT (2026-09-03 adversarial audit). `depends_on` (and `conditional_on`) are written onto 93 cells
    by `matrix_roster_build` and were read by NOTHING — so "the knowledge-readout gate (5c:K-posctrl)
    licenses every recovery cell" and "W is conditional on G finding a band" were prose in a JSON file,
    not gates. A dependency that cannot refuse a launch is a comment.

    DONE is the bar, exactly as written. A dep that is VOID or FAILED does not silently pass as
    "finished": it is named with its status so an operator decides, which is the fail-loud behaviour —
    a VOID K positive control means every K cell downstream of it is VOID, not licensed. An unknown dep
    id is reported too; a roster that names a cell that does not exist must not launch quietly."""
    by_id = {c["id"]: c for c in r["cells"]}
    out = []
    for cid in cell_ids:
        for dep in (by_id.get(cid, {}).get("depends_on") or []):
            if dep in in_pack:
                continue
            st = by_id[dep]["status"] if dep in by_id else "NO SUCH CELL IN THE ROSTER"
            if st != "DONE":
                out.append((cid, dep, st))
    return out


def assert_deps(r, cell_ids, what, in_pack=()):
    """Refuse to build a launch command for a cell whose dependencies are unmet. Every launch path
    (`fill`, `go --pack`, `go --groups`) goes through `pack_cmd` or `cmd_for`, and both call this."""
    bad = unmet_deps(r, cell_ids, in_pack)
    assert not bad, (
        f"{what}: REFUSING to launch — unmet `depends_on` (the bar is DONE):\n" +
        "\n".join(f"    {cid} depends on {dep}, which is {st}" for cid, dep, st in bad) +
        "\n  Run the dependency first (`fill` defers such a pack by itself), or, if it is VOID/FAILED, "
        "decide explicitly: a dependency that did not finish does not license the cell that needs it.")


def pack_cells(g, gids):
    return [cid for gid in gids for cid in g[gid]["cells"]]


def dep_pending(r, g, gids):
    """The `fill`-loop form of the same gate: DEFER a pack with unmet dependencies instead of aborting
    the whole fill, so the rest of the queue keeps launching (the `beh_pending` pattern)."""
    cells = pack_cells(g, gids)
    return unmet_deps(r, cells, in_pack=set(cells))


def beh_pending(r, g, gids):
    """[(gid, row, status)] for every group in this pack that needs a BANKED behaviour metrics.json the
    roster does not have yet.

    `pack_cmd` asserts on this, which would abort the WHOLE fill and take every later pack with it. The
    QUEUE is ordered behaviour-before-recovery, so the right response is to DEFER this pack and keep
    filling: the dependency lands when that behaviour cell is collected. A row whose behaviour rides in
    the SAME pack is not pending — the pipeline sequences it and the arg becomes `out/<row>_beh/…`."""
    out = []
    for gid in gids:
        if "{beh_prefix}" not in g[gid]["args"] or f"{g[gid]['row']}_beh" in gids:
            continue
        row = g[gid]["row"]
        s = [c for c in r["cells"] if c["row"] == row and c["col"] == "S"]
        if not any(c["status"] == "DONE" and c.get("artifact") for c in s):
            out.append((gid, row, "/".join(sorted({c["status"] for c in s})) or "no S cell"))
    return out


# Wave order: each entry is (session, pack). A pack runs as ONE self-sequencing instance. Dependencies are
# respected by ordering: the K positive control (5c) precedes every recovery pack; a row's behaviour cell
# precedes its recovery pack (which needs the behaviour metrics for the dose-0 identity check).
QUEUE = [
    ("S1", "2_beh"),                                   # the MDE + the I1 re-measurement at full n
    ("S1b", "5c_beh+5c_graft"),                        # K positive control (gates every recovery cell)
    ("S3", "1a_beh+1a_graft"),                         # gemma-1 lineage: does the band replicate a generation earlier
    ("S3", "ctrl-g1_beh+ctrl-g2_beh"),                 # the two benign controls
    # The transplant column W is NOT a separate group: `gid_kind` folds cols G and W into the one
    # `<row>_graft` gid, so `2_graft` already carries both cells. The entry used to read
    # `2_graft+2_W`, and `2_W` (like `3b_W` below) matched no roster cell — so every `fill` printed
    # "QUEUE DEFECT: S2/2_W, S5/3b_W can never fire" for two names that were only redundant aliases
    # of a group the same entry already launches. A defect line that fires on correct config trains
    # the reader to ignore it, and the whole point of that line is the misspelling it caught on
    # 2026-09-03 (`2_REC_permuted_label_ctrl`). Removed 2026-09-03 so the line means something; every
    # other graft entry in this QUEUE already names `<row>_graft` alone.
    ("S2", "2_graft"),                                 # row-2 graft + transplant, re-run with samples
    ("S3", "2-10B_beh"),
    ("S4", "3a_beh"),
    ("S4", "3b_beh"),
    ("S8", "5_beh+5b_beh"),
    ("S3", "1b-pi0_beh+1b-pi0_graft"),
    ("S3", "1b-pi05_beh+1b-pi05_graft"),
    ("S4", "3c-ER_beh+3c-Act_beh"),
    ("S6", "7a_beh+7a_graft"),
    ("S2", "2_IM+2_SUB"),
    ("S2", "2_rec_r512+2_REH+2_GB"),
    # `2_rec_permuted_label_ctrl`, lower-case: `gid_kind` lower-cases the REC- prefix, so the
    # upper-case spelling matched no roster cell and `fill` read the whole pack as coverage while the
    # permuted-label control could never launch. Caught by the UNMATCHED warning on 2026-09-03.
    ("S2", "2_rec_r64+2_rec_permuted_label_ctrl"),
    ("S5", "3b_graft"),                                # + the W cell: see the `2_graft` note above
    # ---- 2026-09-03: the 34 groups (46 NEW cells) NO queue entry named ------------------------------
    # `matrix_check.py --coverage` enumerates every NEW cell, maps it through `gid_kind` (the same
    # function `groups_for` uses) and lists the groups the QUEUE misses. It found 46 unnamed cells: they
    # would never have launched and nothing would have said so. Order below: grafts (they need only the
    # row's behaviour, which is queued above) → row-2 recovery (the MDE row, 3B, cheapest) → the other
    # 3B rows → 3b (4B) → 3c-Act → 7a (the unlearning ladder). Recovery packs are ≤ 2 groups so the
    # pack budget stays under `pack_cmd`'s 1380-min cap.
    ("S5", "3c-Act_graft+3c-ER_graft"),
    ("S2", "2_rec_r512_scratch+2_rec_r64_scratch"),    # the fair-scratch twins of the two LoRA arms
    ("S2", "2_rec_full+2_rec_full_scratch"),
    ("S2", "2_rec_healthy_trained"),                   # the teaching ceiling
    ("S3", "1a_rec_r512"),
    ("S3", "1b-pi0_rec_r512"),
    # NOT `2-10B_rec_r512_scratch`: spec §11.2 (corrected 2026-09-03) puts the 10B r512 recovery at
    # ≈ 51 GB — "it does not fit the L40S" — and `infra/vast/manifests/mdl_rec_r512_row2-10B.json`
    # already runs the rec arm AND its fair-scratch twin in ONE Hopper rental (one 10B pair load). The
    # roster carried lane `aws` on the scratch twin alone; that lane was corrected to `vast80` rather
    # than queued here, or the pack would have booted an L40S to OOM.
    ("S5", "3b_rec_r512+3b_rec_r512_scratch"),
    ("S5", "3b_rec_r64+3b_rec_r64_scratch"),
    ("S5", "3b_rec_healthy_trained+3b_rec_permuted_label_ctrl"),
    ("S5", "3b_REH+3b_GB"),
    ("S5", "3b_IM+3b_SUB"),
    ("S5", "3c-Act_rec_r512+3c-Act_rec_r512_scratch"),
    ("S6", "7a_rec_r512+7a_rec_r512_scratch"),
    ("S7", "noether_W1"),
    # ---- §6.5 forward-fix re-runs (2026-09-03), LAST on purpose ------------------------------------
    # The ppl column of these four rows was banked by jobs that launched before the shell-forward fix
    # (`7ba3ee34`); their OTHER columns are unaffected and stay banked, so each re-run is ONE column
    # (`--cols ppl`, group `<row>_ppl`). They sit after every unrun science pack because a
    # re-measurement of a known-broken instrument must never displace a measurement never yet made.
    ("S3", "1a_ppl"),
    ("S1", "2_ppl"),
    ("S3", "2-10B_ppl"),
    ("S1b", "5c_ppl"),
    # The two benign-control rows join the same band (2026-09-03). Their ppl was never read through a
    # shell — these are plain LM->LM hops — so the shell forward was not the defect; they are VOID
    # because they were measured under the NO-START-TOKEN protocol this program VOIDed in August
    # (RESEARCH_INDEX.md:133), and the corrected reading reverses ctrl-g2's hop from a 4.7x perplexity
    # *improvement* to mild degradation. One instance for both, as their original behaviour pack was.
    ("S3", "ctrl-g1_ppl+ctrl-g2_ppl"),
]
G_VCPU_QUOTA = 32    # us-east-1 running on-demand G quota, in vCPUs
VCPU = {"xlarge": 4, "2xlarge": 8, "4xlarge": 16, "8xlarge": 32}
MIN_VCPU = 8         # smallest type we launch (g6e.2xlarge)
# Every EC2 state that still holds on-demand G-quota vCPUs. An instance sits in `shutting-down` for
# 1-2 minutes after self-termination and keeps its vCPUs the whole time.
QUOTA_STATES = ("pending", "running", "shutting-down", "stopping")


def free_slots(verbose=True):
    """Free G capacity in vCPUs, NOT in instances, counted over every quota-holding state.

    Two miscounts have already been paid for here, both of which read a full quota as a dry pool:
    (1) counting instances against a fixed 4 reported "1 free" while 8+8+16 = 32 had already filled
    the quota; (2) reading `pg ps`, which lists only pending+running, reported "16 vCPU free" while
    two instances were still in `shutting-down` and every launch died with VcpuLimitExceeded.
    So this asks EC2 directly for all of QUOTA_STATES and prints the states it counted."""
    q = subprocess.run(["aws", "ec2", "describe-instances", "--profile", "fuelos", "--region", "us-east-1",
                        "--filters", "Name=tag:app,Values=pg-lineage",
                        "Name=instance-state-name,Values=" + ",".join(QUOTA_STATES),
                        "--query", "Reservations[].Instances[].[InstanceType,State.Name]",
                        "--output", "text"], capture_output=True, text=True)
    assert q.returncode == 0, f"describe-instances failed: {q.stderr.strip()[:300]}"
    tagged = [l.split() for l in q.stdout.split("\n") if l.strip()]
    # ONLY G-FAMILY INSTANCES HOLD G QUOTA. The `app=pg-lineage` tag is also carried by the CPU
    # seeders (`seed_launch_cpu.sh`, `seed_launch_datasets_cpu.sh` — m7g.medium), because the
    # pg-scheduler-role's reaper condition requires it. Those run on the STANDARD on-demand quota and
    # take nothing from the 32 G vCPUs. Before this filter a running seeder crashed `free_slots` with
    # `KeyError: 'medium'` — i.e. the whole fill loop, science included, died on the presence of a
    # $0.04/h box that was not competing with it (hit 2026-09-03 by the dataset seeder). The size
    # lookup stays strict for the G instances themselves: an unknown g6e size must still fail loud.
    live = [(t, st) for t, st in tagged if t.split(".", 1)[0].startswith("g")]
    if verbose and len(live) != len(tagged):
        other = ", ".join(sorted(t for t, st in tagged if not t.split(".", 1)[0].startswith("g")))
        print(f"  not G-quota, not counted: {other}")
    used = sum(VCPU[t.split(".", 1)[1]] for t, _ in live)
    if verbose:
        by_state = {}
        for t, st in live:
            by_state.setdefault(st, []).append(t)
        shown = ", ".join(f"{st}: {len(v)}x ({sum(VCPU[t.split('.', 1)[1]] for t in v)} vCPU)"
                          for st, v in sorted(by_state.items())) or "none"
        print(f"  G-quota states counted [{'/'.join(QUOTA_STATES)}] -> {shown}")
    return max(0, G_VCPU_QUOTA - used), used, len(live)


def cmd_fill(r, smoke, attempt, dry):
    """Launch the next queued packs into every free quota slot. Skips (quietly) a pack whose cells are
    all already RUNNING/DONE/VOID/PARKED, DEFERS (loudly) one whose behaviour dependency has not banked
    yet, warns LOUDLY about a pack that matches no roster cell at all, and stops at the first pack that
    cannot launch (capacity), so a dry pool does not burn the queue. Idempotent: safe to run on a timer.

    Returns the list of unmatched QUEUE entries, [(session, gid, sessions_that_do_hold_it)] — empty when
    the queue is clean. A caller can act on a non-empty return; the queue entry that produced it is a
    dead entry that launches nothing while looking exactly like coverage (`noether_W1` sat in the QUEUE
    for hours that way on 2026-09-03)."""
    unmatched = queue_defects(r)
    for sess, gid, elsewhere in unmatched:
        where = f"its cells sit in session(s) {','.join(elsewhere)}" if elsewhere else "no roster cell maps to it"
        print(f"  !! UNMATCHED QUEUE ENTRY: ({sess!r}, {gid!r}) matches nothing in session {sess} — {where}."
              f" It can NEVER launch and it is NOT coverage — fix the QUEUE entry or the cell's session/column.")
    free, used, live = free_slots()
    print(f"capacity: {live} instances, {used}/{G_VCPU_QUOTA} vCPU used, {free} vCPU free")
    launched = []
    known = roster_gids(r)
    for sess, pack in QUEUE:
        if free < MIN_VCPU:
            print(f"quota full ({used}/{G_VCPU_QUOTA} vCPU): {free} free < {MIN_VCPU} for the smallest type")
            break
        g = groups_for(r, sess)
        gids = [x for x in pack.split("+") if x in g]
        if not gids:
            # No NEW cells. Either the pack is done/in flight (quiet skip) or its name matches nothing
            # in the roster (already shouted about above) — never conflate the two.
            have = {x: known.get(x, {}).get(sess) for x in pack.split("+")}
            if all(have.values()):
                done = "; ".join(f"{x}: " + ", ".join(f"{k} {n}" for k, n in sorted(v.items()))
                                 for x, v in have.items())
                print(f"  skip [{sess} {pack}]: no NEW cells ({done})")
            continue
        pending = beh_pending(r, g, gids)
        if pending:
            print(f"  defer [{sess} {pack}]: " + "; ".join(
                f"{gid} needs row {row}'s behaviour metrics, which is {st}" for gid, row, st in pending))
            continue
        deps = dep_pending(r, g, gids)
        if deps:
            # The roster's own `depends_on`, ENFORCED (2026-09-03 audit). `pack_cmd` asserts on this,
            # which would take the whole fill down; here it defers, so the rest of the queue keeps going.
            print(f"  defer [{sess} {pack}]: unmet depends_on — " + "; ".join(
                f"{cid} needs {dep}, which is {st}" for cid, dep, st in deps))
            continue
        prefix, gids2, up, run = pack_cmd("+".join(gids), g, r, sess, attempt, smoke)
        print(f"[{sess} {pack}] {sum(len(g[x]['cells']) for x in gids2)} cells -> {prefix}")
        if dry:
            continue
        subprocess.run(up, shell=True, check=True)
        out = subprocess.run(run, shell=True, capture_output=True, text=True)
        if out.returncode != 0:
            print("  capacity/launch failure, stopping the fill:", out.stderr.strip()[-200:]); break
        j = json.loads([l for l in out.stdout.splitlines() if l.startswith("{")][-1])
        for gid in gids2:
            for c in r["cells"]:
                if c["id"] in g[gid]["cells"]:
                    c["status"] = "RUNNING"; c["artifact"] = f"{prefix}/out/{gid}"; c.update(_launch_stamp())
                    c["handle"] = j.get("instance_id"); c["group"] = gid
        save(r); launched.append((pack, j.get("instance_id")))
        free, used, live = free_slots()      # re-read: --type is a list, so the size launched is not known here
        print(f"  capacity now: {used}/{G_VCPU_QUOTA} vCPU used, {free} free")
    print("launched:", launched or "nothing")
    if unmatched:
        print(f"QUEUE DEFECT: {len(unmatched)} queue entr{'y' if len(unmatched) == 1 else 'ies'} can never fire: "
              + ", ".join(f"{sess}/{gid}" for sess, gid, _ in unmatched))
    return unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "go", "collect", "mark", "fill"])
    ap.add_argument("--pack", default="", help="comma list of '+'-joined group ids, each pack = one instance")
    # `plan`/`go` act on ONE session and keep defaulting to S1 (`fill` reads the session off each QUEUE
    # entry and never consults this flag at all). `collect` does NOT: a terminal
    # marker is a fact about a finished job, not about a session, and the roster runs S1..S8 at once. With
    # a per-session default `collect` swept only S1 — which has held no RUNNING cell since wave 1 — so it
    # printed `{}` while 128 cells in S2..S8 sat on written STATUS markers for ever, over-reporting work in
    # flight and never folding a finished result. `--session` stays available as an explicit FILTER.
    ap.add_argument("--session", default=None,
                    help="plan/go: the session to act on (default S1). collect: optional filter; "
                         "the default sweeps EVERY session, because a STATUS marker closes its cells "
                         "whatever session queued them.")
    ap.add_argument("--groups", default="")
    ap.add_argument("--attempt", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--group"); ap.add_argument("--status"); ap.add_argument("--why", default="")
    a = ap.parse_args()
    r = load()
    if a.cmd in ("fill", "go"):
        verify_s3_cache()      # the launch writes `--weights` into the manifest: it must be true NOW
    if a.cmd == "fill":
        # A non-empty return is a dead queue entry: reported, never silent. The exit code stays 0 so a
        # timer loop keeps filling the rest of the queue; the caller acts on the QUEUE DEFECT line.
        cmd_fill(r, a.smoke, a.attempt or time.strftime("%m%d%H%M"), dry=False)
        return
    if a.cmd == "mark":
        for c in r["cells"]:
            if c.get("group") == a.group:
                c["status"] = a.status; c["reason"] = a.why
        save(r); print("marked", a.group, a.status); return
    if a.cmd == "collect":
        def mine(c):
            return (c["status"] == "RUNNING" and c.get("artifact")
                    and (a.session is None or c["session"] == a.session))
        arts = sorted({c["artifact"] for c in r["cells"] if mine(c)})
        scope = f"session {a.session}" if a.session else f"all sessions ({len(set(c['session'] for c in r['cells'] if mine(c)))})"
        print(f"collect: {len(arts)} RUNNING artifact prefix(es) over {scope}")
        outcome = {p: cell_outcome(p) for p in arts}          # every S3 read happens BEFORE the roster write
        r = load()          # re-read: a background fill loop may have rewritten the roster while we listed
        closed = 0
        for c in r["cells"]:
            if mine(c) and c["artifact"] in outcome:
                st, why = outcome[c["artifact"]]
                if st is None:
                    continue
                c["status"], c["reason"] = st, why
                closed += 1
        save(r)
        print(json.dumps({p: list(v) for p, v in outcome.items()}, indent=1))
        pend = [p for p, (st, _) in outcome.items() if st is None]
        print(f"closed {closed} cell(s); {len(pend)} prefix(es) still in flight")
        if pend:
            print(f"no completion signal yet, still RUNNING: {pend}")
        return
    session = a.session or "S1"          # plan/go act on ONE session; collect above sweeps them all
    g = groups_for(r, session)
    attempt = a.attempt or time.strftime("%m%d%H%M")
    if a.pack:
        for pack in a.pack.split(","):
            prefix, gids, up, run = pack_cmd(pack, g, r, session, attempt, a.smoke)
            print(f"\n[PACK {pack}] {sum(len(g[x]['cells']) for x in gids)} cells → {prefix}\n  {up}\n  {run}")
            if a.cmd == "go":
                subprocess.run(up, shell=True, check=True)
                out = subprocess.run(run, shell=True, capture_output=True, text=True)
                print(out.stdout.strip()[-1500:], out.stderr.strip()[-1500:])
                assert out.returncode == 0, f"launch failed for pack {pack}"
                j = json.loads([l for l in out.stdout.splitlines() if l.startswith("{")][-1])
                for gid in gids:
                    for c in r["cells"]:
                        if c["id"] in g[gid]["cells"]:
                            c["status"] = "RUNNING"; c["artifact"] = f"{prefix}/out/{gid}"; c["handle"] = j.get("instance_id"); c["group"] = gid; c.update(_launch_stamp())
                save(r)
        if a.cmd == "go":
            print("\nroster updated; the launchd reconciler ticks every 10 min; `pg reconcile` shows fleet state")
        return
    want = [x for x in a.groups.split(",") if x] or list(g)
    for gid in want:
        e = g[gid]; prefix, cmd = cmd_for(gid, e, session, attempt, a.smoke, r=r)
        print(f"\n[{gid}] lane={e['lane']} cells={len(e['cells'])} → {prefix}\n  {cmd}")
        if a.cmd == "go" and not e["lane"].startswith("vast") and e["kind"] != "other":
            out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            print(out.stdout.strip()[-400:], out.stderr.strip()[-400:])
            assert out.returncode == 0, f"launch failed for {gid}"
            j = json.loads([l for l in out.stdout.splitlines() if l.startswith("{")][-1])
            if a.smoke:
                print("SMOKE launched (roster untouched):", j.get("instance_id"), prefix); continue
            for c in r["cells"]:
                if c["id"] in e["cells"]:
                    c["status"] = "RUNNING"; c["artifact"] = prefix; c["handle"] = j.get("instance_id"); c["group"] = gid; c.update(_launch_stamp())
            save(r)
    if a.cmd == "go":
        print("\nroster updated; watch with: ./infra/aws_pg/pg reconcile   (launchd reconciler ticks every 10 min)")


if __name__ == "__main__":
    main()
