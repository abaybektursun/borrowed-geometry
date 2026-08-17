#!/usr/bin/env python3
"""Local controller: plan / rent / watch / ledger / kill  (SHACKLETON §9).

plan   <manifest>              search offers matching the manifest's gpu spec
rent   <manifest> <offer_id>   create the instance (on-demand or --bid), record it
watch  [--once]                poll; destroy any instance whose completion marker exists
ledger                         pull realized $ from vast invoices into the spend ledger
kill   <instance_id>           destroy now

All vast calls go through the vastai CLI. AWS side uses --profile fuelos.
"""
import argparse
import json
import os
import subprocess
import time

LEDGER = os.path.join(os.path.dirname(__file__), "..", "..",
                      "studies/lineage/paligemma1-pi0/research/shackleton_spend.json")
S3_BASE = "s3://pg-lineage-769063704696/results"
AWS = ["aws", "--profile", "fuelos"]
# why each term exists: see README.md "Offer filter". No geolocation filter:
# image pull is unbilled, so geography costs wall clock, not dollars —
# and dropping it halves $/hr (measured 2026-08-16: A6000 $0.47 vs US $1.12)
BASE_QUERY = ("verified=true rentable=true reliability>0.98 "
              "inet_down>=200 inet_down_cost<=0.0001 inet_up_cost<=0.0001 "
              "storage_cost<=0.30")


def vast(*args, raw=True):
    cmd = ["vastai", *args] + (["--raw"] if raw else [])
    # destroy prompts [y/N] interactively and replies with prose, not JSON (D9)
    confirm = args[0] == "destroy"
    r = subprocess.run(cmd, capture_output=True, text=True,
                       input="y\n" if confirm else None)
    assert r.returncode == 0, f"vastai {' '.join(args)} failed: {r.stderr or r.stdout}"
    if confirm:
        return r.stdout
    return json.loads(r.stdout) if raw else r.stdout


def load_ledger():
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else []


def save_ledger(rows):
    json.dump(rows, open(LEDGER, "w"), indent=2)


def cmd_plan(man, bid):
    q = f"{BASE_QUERY} {man['gpu_query']} disk_space>={man['disk']}"
    offers = vast("search", "offers", q, "--storage", str(man["disk"]),
                  *(["--type", "bid"] if bid else []), "-o", "dph")
    # efficiency rule: overhead-bound rentals rank by $/hr; compute-bound by
    # $ per unit work ($/dlperf-hr) — the metric the ledger audits
    if man.get("bound", "overhead") == "compute":
        offers.sort(key=lambda o: o["dph_total"] / max(o.get("dlperf", 1), 1))
    for o in offers[:8]:
        print(f"offer {o['id']:>10}  {o['num_gpus']}x {o['gpu_name']:<18} "
              f"${o['dph_total']:.3f}/hr  work=${1000*o['dph_total']/max(o.get('dlperf',1),1):.2f}m  min_bid=${o.get('min_bid', 0):.3f}  "
              f"down={o['inet_down']:.0f}Mb/s  disk=${o['storage_cost']:.2f}/GB/mo  "
              f"rel={o.get('reliability2', o.get('reliability', 0)):.3f}  "
              f"{o['geolocation']}")
    print(f"\nquery: {q}")


def creds_env(man):
    get = lambda k: subprocess.run(["aws", "configure", "get", k, "--profile",
                                    "fuelos"], capture_output=True, text=True
                                   ).stdout.strip()
    vast_key = open(os.path.expanduser("~/.config/vastai/vast_api_key")).read().strip()
    pairs = {
        "RENTAL": man["rental"], "S3_BASE": S3_BASE, "VAST_API_KEY": vast_key,
        "AWS_ACCESS_KEY_ID": get("aws_access_key_id"),
        "AWS_SECRET_ACCESS_KEY": get("aws_secret_access_key"),
        "AWS_DEFAULT_REGION": "us-east-1",
        "EXPECTED_GPU": man.get("expected_gpu", ""),
    }
    token_note = open(os.path.expanduser(
        "~/.claude/projects/-Users-abaybektursun-projects-ntm-frozen-gemma/"
        "memory/reference_hf_token.md")).read()
    pairs["HF_TOKEN"] = "hf_" + token_note.split("hf_", 1)[1].split()[0]
    pairs.update(man.get("env", {}))
    return " ".join(f"-e {k}={v}" for k, v in pairs.items() if v)


def cmd_rent(man, offer_id, bid):
    # preflight gate (E18): refuse to ship an unstamped SHA
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    sha = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    stamp_path = os.path.join(os.path.dirname(__file__), ".preflight_pass")
    stamp = open(stamp_path).read().strip() if os.path.exists(stamp_path) else ""
    assert stamp == sha, (f"BLOCKED: preflight stamp '{stamp}' != HEAD '{sha}' — "
                          "run: bash run_on_ubuntu.sh preflight.sh")
    # the manifest AND the code that run are the ones banked at rent time
    # (D11 + the 14h lesson: never couple a 1 KB fix to a 145 GB image)
    subprocess.run([*AWS, "s3", "cp", man["_path"],
                    f"{S3_BASE}/shackleton_{man['rental']}/manifest.json"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", root, "archive", "--format=tar.gz",
                    "-o", f"/tmp/rentcode_{sha}.tar.gz", "HEAD", "infra"],
                   check=True)
    subprocess.run([*AWS, "s3", "cp", f"/tmp/rentcode_{sha}.tar.gz",
                    f"{S3_BASE}/shackleton_{man['rental']}/code.tar.gz"],
                   check=True, capture_output=True)
    args = ["create", "instance", str(offer_id),
            "--image", man["image"], "--disk", str(man["disk"]),
            "--label", f"shackleton_{man['rental']}",
            # onstart does three controller-side things no image bakes in:
            # fetch the CURRENT rental manifest from S3 (D11 — manifests are
            # rent-time state, not image state), start the 60s live log
            # streamer, then hand off to the baked lifecycle
            "--onstart-cmd",
            f"aws s3 cp {S3_BASE}/shackleton_{man['rental']}/code.tar.gz /tmp/c.tgz && "
            "tar xzf /tmp/c.tgz -C /app && "
            f"aws s3 cp {S3_BASE}/shackleton_{man['rental']}/manifest.json "
            f"/app/infra/vast/manifests/{man['rental']}.json && "
            "( while true; do aws s3 cp /workspace/job.log "
            f"{S3_BASE}/shackleton_{man['rental']}/job_live.log >/dev/null 2>&1; "
            "sleep 60; done & ); bash /app/infra/vast/lifecycle.sh",
            "--env", creds_env(man), "--ssh", "--cancel-unavail"]
    if ".ecr." in man["image"]:
        # ECR tokens live 12h; mint at create time — the host pulls immediately,
        # and interruptible restarts reuse the already-pulled image (no re-auth)
        registry = man["image"].split("/")[0]
        token = subprocess.run([*AWS, "ecr", "get-login-password",
                                "--region", "us-east-1"],
                               capture_output=True, text=True, check=True
                               ).stdout.strip()
        args += ["--login", f"-u AWS -p {token} {registry}"]
    if bid:
        args += ["--bid_price", str(bid)]
    res = vast(*args)
    print(json.dumps(res, indent=2))
    rows = load_ledger()
    rows.append({"rental": man["rental"], "instance_id": res.get("new_contract"),
                 "offer_id": offer_id, "image": man["image"],
                 "interruptible_bid": bid, "created_utc":
                 time.strftime("%FT%TZ", time.gmtime()), "status": "open",
                 "realized_usd": None})
    save_ledger(rows)
    print(f"[rent] recorded in ledger; instance {res.get('new_contract')}")


def joblog_marker(rental):
    r = subprocess.run([*AWS, "s3", "ls",
                        f"{S3_BASE}/shackleton_{rental}/job.log"],
                       capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def complete_marker(rental):
    r = subprocess.run([*AWS, "s3", "ls",
                        f"{S3_BASE}/shackleton_{rental}/_rental_complete.json"],
                       capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def cmd_watch(once):
    while True:
        instances = vast("show", "instances")
        mine = [i for i in instances
                if str(i.get("label", "")).startswith("shackleton_")]
        if not mine:
            print("[watch] no live shackleton instances")
        for i in mine:
            rental = i["label"].removeprefix("shackleton_")
            done = complete_marker(rental)
            dead = (not done) and joblog_marker(rental)
            # D14: a host wedged in loading bills storage forever and emits no
            # signal — enforce a hard loading deadline from the start timestamp
            age_h = (time.time() - float(i.get("start_date", time.time()))) / 3600
            if i.get("actual_status") in (None, "loading") and age_h > 1.0:
                print(f"[watch] D14 deadline: {i['id']} stuck loading {age_h:.1f}h — destroying")
                vast("destroy", "instance", str(i["id"]))
                continue
            print(f"[watch] {i['id']} {i['label']} status={i['actual_status']} "
                  f"${i.get('dph_total', 0):.3f}/hr complete={done} failed={dead}")
            if done or dead:
                why = "completion marker" if done else "job.log without marker (lifecycle died)"
                print(f"[watch] {why} — destroying {i['id']}")
                vast("destroy", "instance", str(i["id"]))
        if once:
            break
        time.sleep(60)


def cmd_ledger():
    inv = vast("show", "invoices")
    rows = load_ledger()
    items = inv if isinstance(inv, list) else inv.get("invoices", inv.get("charges", []))
    for row in rows:
        iid = row.get("instance_id")
        mine = [it for it in items if it.get("instance_id") == iid]
        if not mine:
            continue
        cats = {}
        for it in mine:
            kind = "gpu" if "GPU" in it.get("description", "") else \
                   "storage" if "storage" in it.get("description", "") else "other"
            cats.setdefault(kind, {"usd": 0.0, "hours": 0.0})
            cats[kind]["usd"] += float(it.get("amount", 0))
            cats[kind]["hours"] += float(it.get("quantity", 0))
        row["billing"] = {k: {kk: round(vv, 4) for kk, vv in v.items()}
                          for k, v in cats.items()}
        row["realized_usd"] = round(sum(v["usd"] for v in cats.values()), 4)
        gpu_h = cats.get("gpu", {}).get("hours", 0)
        sto_h = cats.get("storage", {}).get("hours", 0)
        # cross-check of the unbilled-loading claim: lifetime minus GPU-billed
        row["unbilled_loading_hours"] = round(sto_h - gpu_h, 4)
    save_ledger(rows)
    total = sum(r["realized_usd"] or 0 for r in rows)
    print(f"[ledger] {len(rows)} rentals, realized total ${total:.2f} "
          f"(budget $50). Raw invoices saved alongside ledger.")
    json.dump(items, open(LEDGER.replace(".json", "_invoices_raw.json"), "w"),
              indent=2)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("plan");  sp.add_argument("manifest"); sp.add_argument("--bid", action="store_true")
    sr = sub.add_parser("rent");  sr.add_argument("manifest"); sr.add_argument("offer_id"); sr.add_argument("--bid", type=float)
    sw = sub.add_parser("watch"); sw.add_argument("--once", action="store_true")
    sub.add_parser("ledger")
    sk = sub.add_parser("kill");  sk.add_argument("instance_id")
    a = p.parse_args()

    if a.cmd in ("plan", "rent"):
        man = json.load(open(a.manifest))
        man["_path"] = a.manifest
    if a.cmd == "plan":
        cmd_plan(man, a.bid)
    elif a.cmd == "rent":
        cmd_rent(man, a.offer_id, a.bid)
    elif a.cmd == "watch":
        cmd_watch(a.once)
    elif a.cmd == "ledger":
        cmd_ledger()
    elif a.cmd == "kill":
        print(vast("destroy", "instance", a.instance_id))


if __name__ == "__main__":
    main()
