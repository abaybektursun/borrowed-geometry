"""MENDELEEV launcher (§11, §12.1): roster cells → one server-side job per (row, kind), lane-aware, with
the roster updated to RUNNING + a live handle at launch and to DONE/FAILED at collection. Local, weight-free.

  python scripts/matrix_launch.py plan --session S1                 # print the job table (default: dry)
  python scripts/matrix_launch.py go   --session S1 [--groups 2_beh,5c_beh] [--smoke]
  python scripts/matrix_launch.py collect --session S1              # read STATUS markers, mark DONE/FAILED, pull metrics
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
ROSTER = ROOT / "studies/lineage/cross-lineage/results/mendeleev_roster.json"
PG = ROOT / "infra/aws_pg/pg"
BUCKET = "pg-lineage-769063704696"
TYPES = "g6e.2xlarge,g6e.4xlarge"
BEH_COLS = ["S", "S-k", "F1", "F2", "F3", "F4", "F5", "H", "K", "K-shuffle-null", "RFP", "ppl", "U", "A", "TQ", "P", "O", "K-posctrl"]
COL_ARG = {"K-shuffle-null": "K-null", "K-posctrl": "K"}
S3_CACHED = {"2": "models--google--gemma-2-2b,models--google--paligemma2-3b-pt-224",
             "5": "models--google--gemma-3-4b-pt,models--google--gemma-3-4b-it",
             "5c": "models--google--gemma-3-4b-pt", "5b": "models--google--gemma-3-4b-pt"}
BUDGET_MIN = {"beh": 300, "graft": 420, "rec": 480}


def load():
    return json.loads(ROSTER.read_text())


def save(r):
    ROSTER.write_text(json.dumps(r, indent=1))
    subprocess.run([sys.executable, str(ROOT / "scripts/matrix_check.py")], check=True, capture_output=True)


def groups_for(r, session):
    """Return {group_id: {"kind", "row", "lane", "cells": [...], "module", "args"}} for NEW cells of a session."""
    g = {}
    for c in r["cells"]:
        if c["session"] != session or c["status"] != "NEW":
            continue
        row, col = c["row"], c["col"]
        if col in BEH_COLS:
            gid, kind = f"{row}_beh", "beh"
        elif col in ("G", "W"):
            gid, kind = f"{row}_graft", "graft"
        elif col.startswith("REC") or col in ("REH", "GB", "SUB", "IM", "recipe-invariance"):
            if col == "recipe-invariance":
                continue                      # offline (matrix_verdicts), no job
            gid, kind = f"{row}_{col.replace('REC-', 'rec_').replace('-', '_')}", "rec"
        else:
            gid, kind = f"{row}_{col}", "other"
        e = g.setdefault(gid, {"kind": kind, "row": row, "lane": c["lane"], "cells": [], "cols": []})
        e["cells"].append(c["id"]); e["cols"].append(col)
    for gid, e in g.items():
        row = e["row"]
        if e["kind"] == "beh":
            cols = sorted({COL_ARG.get(x, x) for x in e["cols"]} | {"S", "K"})   # S/K always: preflight + confirmation half + S-k rule
            e["module"] = "infra.aws_pg.jobs.matrix_behaviour"
            e["args"] = f"--row {row} --cols {','.join(cols)} --halves discovery,confirmation"
            if row == "2":
                e["args"] += " --preflight-c1 studies/lineage/cross-lineage/results/carrel_metrics.json"
            if row.startswith("1b"):
                e["args"] += " --secondary-head"      # π0 own head primary, PG1 head secondary (§1.2, confound 7)
        elif e["kind"] == "graft":
            e["module"] = "infra.aws_pg.jobs.matrix_graft"
            e["args"] = f"--row {row} --pass 1 --stride 2 --then-pass2 --then-transplant"
        elif e["kind"] == "rec":
            col = e["cols"][0]
            recipe = "r512" if "r512" in col else ("r64" if "r64" in col else ("full" if "full" in col else "r512"))
            arm = "scratch" if col.endswith("scratch") else ("healthy" if "healthy" in col else (
                "permuted" if "permuted" in col else ("reh" if col == "REH" else "rec")))
            sub = {"GB": " --gb", "SUB": " --sub", "IM": " --im all"}.get(col, "")
            e["module"] = "infra.aws_pg.jobs.matrix_recovery"
            e["args"] = f"--row {row} --recipe {recipe} --arm {arm}{sub} --behaviour-metrics s3://{BUCKET}/results/mdl/{{beh_prefix}}/out/metrics.json"
        else:
            e["module"], e["args"] = "(manual: " + ",".join(e["cols"]) + ")", ""
    return g


def cmd_for(gid, e, session, attempt, smoke):
    prefix = f"results/mdl/{session}/{gid}/{attempt}"
    args = e["args"] + (" --smoke" if smoke else "")
    if e["lane"].startswith("vast"):
        return prefix, f"# VAST lane: manifest infra/vast/manifests/mdl_{gid}.json → python3 infra/vast/controller.py plan/rent ; cell args: {e['module']} {args}"
    w = S3_CACHED.get(e["row"])
    weights = f" --weights {w}" if w else " --no-weights"
    return prefix, (f"{PG} run {e['module']} --args \" {args}\" --type {TYPES}{weights} --s3-prefix {prefix} "
                    f"--budget-min {BUDGET_MIN.get(e['kind'], 300)} --json --detach")


def pack_cmd(pack, g, r, session, attempt, smoke):
    """Several groups → ONE instance running infra.aws_pg.jobs.pipeline (server-side sequencing; the
    laptop never chains arms). steps.json is uploaded to the pack's prefix; each step writes out/<gid>/."""
    gids = pack.split("+")
    prefix = f"results/mdl/{session}/{pack.replace('+', '_')}/{attempt}"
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
                done = [c for c in r["cells"] if c["row"] == e["row"] and c["col"] == "S" and c.get("artifact")]
                assert done, f"{gid}: no behaviour artifact for row {e['row']} — run the behaviour job first"
                args = args.replace("{beh_prefix}", done[0]["artifact"].replace("results/mdl/", "", 1))
        steps.append({"name": gid, "module": e["module"], "args": args})
        if S3_CACHED.get(e["row"]):
            weights.update(S3_CACHED[e["row"]].split(","))
        budget += BUDGET_MIN.get(e["kind"], 300)
    steps_path = ROOT / "studies/lineage/cross-lineage/results/mdl_steps" / f"{session}_{pack.replace('+', '_')}_{attempt}.json"
    steps_path.parent.mkdir(parents=True, exist_ok=True); steps_path.write_text(json.dumps(steps, indent=1))
    w = f" --weights {','.join(sorted(weights))}" if weights else " --no-weights"
    up = f"aws s3 cp {steps_path} s3://{BUCKET}/{prefix}/steps.json --profile fuelos --region us-east-1"
    run = (f"{PG} run infra.aws_pg.jobs.pipeline --args \" --steps-s3 s3://{BUCKET}/{prefix}/steps.json\" --type {TYPES}{w} "
           f"--s3-prefix {prefix} --budget-min {min(budget, 1380)} --json --detach")
    return prefix, gids, up, run


# Wave order: each entry is (session, pack). A pack runs as ONE self-sequencing instance. Dependencies are
# respected by ordering: the K positive control (5c) precedes every recovery pack; a row's behaviour cell
# precedes its recovery pack (which needs the behaviour metrics for the dose-0 identity check).
QUEUE = [
    ("S1", "2_beh"),                                   # the MDE + the I1 re-measurement at full n
    ("S1b", "5c_beh+5c_graft"),                        # K positive control (gates every recovery cell)
    ("S3", "1a_beh+1a_graft"),                         # gemma-1 lineage: does the band replicate a generation earlier
    ("S3", "ctrl-g1_beh+ctrl-g2_beh"),                 # the two benign controls
    ("S2", "2_graft+2_W"),                             # row-2 graft + transplant, re-run with samples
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
    ("S2", "2_rec_r64+2_REC_permuted_label_ctrl"),
    ("S5", "3b_graft+3b_W"),
    ("S7", "noether_W1"),
]
MAX_SLOTS = 4        # 32-vCPU G quota / 8 vCPU per g6e.2xlarge


def free_slots():
    q = subprocess.run([str(PG), "ps"], capture_output=True, text=True)
    live = sum(1 for l in q.stdout.splitlines() if "g6e." in l)
    return max(0, MAX_SLOTS - live), live


def cmd_fill(r, smoke, attempt, dry):
    """Launch the next queued packs into every free quota slot. Skips a pack whose cells are all already
    RUNNING/DONE, and stops at the first pack that cannot launch (capacity), so a dry pool does not burn
    the queue. Idempotent: safe to run on a timer."""
    free, live = free_slots()
    print(f"slots: {live} live, {free} free")
    launched = []
    for sess, pack in QUEUE:
        if free <= 0:
            break
        g = groups_for(r, sess)
        gids = [x for x in pack.split("+") if x in g]
        if not gids:
            continue                      # already running or done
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
                    c["status"] = "RUNNING"; c["artifact"] = f"{prefix}/out/{gid}"
                    c["handle"] = j.get("instance_id"); c["group"] = gid
        save(r); launched.append((pack, j.get("instance_id"))); free -= 1
    print("launched:", launched or "nothing")
    return launched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "go", "collect", "mark", "fill"])
    ap.add_argument("--pack", default="", help="comma list of '+'-joined group ids, each pack = one instance")
    ap.add_argument("--session", default="S1")
    ap.add_argument("--groups", default="")
    ap.add_argument("--attempt", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--group"); ap.add_argument("--status"); ap.add_argument("--why", default="")
    a = ap.parse_args()
    r = load()
    if a.cmd == "fill":
        cmd_fill(r, a.smoke, a.attempt or time.strftime("%m%d%H%M"), dry=False)
        return
    if a.cmd == "mark":
        for c in r["cells"]:
            if c.get("group") == a.group:
                c["status"] = a.status; c["reason"] = a.why
        save(r); print("marked", a.group, a.status); return
    if a.cmd == "collect":
        seen = {}
        for c in r["cells"]:
            if c["status"] == "RUNNING" and c["session"] == a.session:
                p = c["artifact"].split("/out/")[0]
                if p not in seen:
                    st = subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{p}/STATUS", "-", "--profile", "fuelos",
                                         "--region", "us-east-1"], capture_output=True, text=True)
                    seen[p] = st.stdout.strip() if st.returncode == 0 else None
                s = seen[p]
                if s is None:
                    continue
                c["status"] = "DONE" if s.endswith("exit=0") else "FAILED"; c["reason"] = s
        save(r); print(json.dumps(seen, indent=1)); return
    g = groups_for(r, a.session)
    attempt = a.attempt or time.strftime("%m%d%H%M")
    if a.pack:
        for pack in a.pack.split(","):
            prefix, gids, up, run = pack_cmd(pack, g, r, a.session, attempt, a.smoke)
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
                            c["status"] = "RUNNING"; c["artifact"] = f"{prefix}/out/{gid}"; c["handle"] = j.get("instance_id"); c["group"] = gid
                save(r)
        if a.cmd == "go":
            print("\nroster updated; the launchd reconciler ticks every 10 min; `pg reconcile` shows fleet state")
        return
    want = [x for x in a.groups.split(",") if x] or list(g)
    for gid in want:
        e = g[gid]; prefix, cmd = cmd_for(gid, e, a.session, attempt, a.smoke)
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
                    c["status"] = "RUNNING"; c["artifact"] = prefix; c["handle"] = j.get("instance_id"); c["group"] = gid
            save(r)
    if a.cmd == "go":
        print("\nroster updated; watch with: ./infra/aws_pg/pg reconcile   (launchd reconciler ticks every 10 min)")


if __name__ == "__main__":
    main()
