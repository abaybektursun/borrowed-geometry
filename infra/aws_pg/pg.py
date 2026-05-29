#!/usr/bin/env python3
"""pg — stateless launcher for the PaliGemma lineage study on AWS.

One job = one ephemeral p5.4xlarge (1x H100-80GB) born from the env AMI + the weights
snapshot, which runs the job, streams results to S3, and self-terminates. Correctness of
the "no instance outlives its job" guarantee is an AWS-side one-shot EventBridge schedule
(armed per instance, self-deleting), NOT the in-OS shutdown — so a wedged box still dies.

State lives entirely in EC2 tags + S3; this launcher holds none and can be closed the
instant `run` returns. fuelos / us-east-1 are hardcoded (see config.py).

Subcommands: run | map | ps | kill | logs | collect
"""
import argparse
import base64
import datetime as dt
import hashlib
import json
import pathlib
import subprocess
import sys

import boto3
from botocore.exceptions import ClientError

from infra.aws_pg import config as C

_SESSION = boto3.Session(profile_name=C.PROFILE, region_name=C.REGION)
ec2 = _SESSION.client("ec2")
s3 = _SESSION.client("s3")
sched = _SESSION.client("scheduler")

REPO = pathlib.Path(__file__).resolve().parents[2]  # worktree root (.../infra/aws_pg/pg.py -> root)
RUN_JOB_SH = "infra/aws_pg/run_job.sh"


def _now():
    return dt.datetime.now(dt.timezone.utc)


# ---- code packaging (handles uncommitted working-tree code) -------------------------------
def package_code():
    """tar the working-tree infra/ dir, content-hash it, upload to s3://BUCKET/code/<hash>.tgz."""
    tgz = pathlib.Path("/tmp/pg_code.tgz")
    subprocess.run(["tar", "czf", str(tgz), "-C", str(REPO), "infra"], check=True)
    digest = hashlib.sha256(tgz.read_bytes()).hexdigest()[:12]
    key = f"code/{digest}.tgz"
    s3.upload_file(str(tgz), C.BUCKET, key)
    return key


# ---- user-data -----------------------------------------------------------------------------
def render_user_data(code_key, job_module, job_args, s3_prefix, budget_sec, weights_s3):
    return f"""#!/usr/bin/env bash
set -x
mkdir -p /opt/pg/repo
aws s3 cp s3://{C.BUCKET}/{code_key} /tmp/pg_code.tgz --region {C.REGION}
tar -xzf /tmp/pg_code.tgz -C /opt/pg/repo
bash /opt/pg/repo/{RUN_JOB_SH} "{job_module}" "{job_args}" "{s3_prefix}" "{budget_sec}" "{weights_s3}"
"""


# ---- launch --------------------------------------------------------------------------------
def _launch(job_module, job_args, s3_prefix, budget_sec, instance_type, attach_weights):
    code_key = package_code()
    weights_s3 = C.WEIGHTS_S3_URI if attach_weights else ""
    ud = render_user_data(code_key, job_module, job_args, s3_prefix, budget_sec, weights_s3)
    short = job_module.split(".")[-1]
    kwargs = dict(
        ImageId=C.AMI_ID,
        InstanceType=instance_type,
        MinCount=1, MaxCount=1,
        IamInstanceProfile={"Name": C.INSTANCE_PROFILE},
        SecurityGroupIds=[C.SECURITY_GROUP],
        InstanceInitiatedShutdownBehavior="terminate",
        UserData=base64.b64encode(ud.encode()).decode(),
        BlockDeviceMappings=[{
            "DeviceName": C.ROOT_DEVICE,
            "Ebs": {"VolumeSize": C.ROOT_GB, "VolumeType": "gp3", "DeleteOnTermination": True},
        }],
        TagSpecifications=[{"ResourceType": "instance", "Tags": [
            {"Key": "app", "Value": "pg-lineage"},
            {"Key": "job", "Value": short},
            {"Key": "s3prefix", "Value": s3_prefix},
            {"Key": "Name", "Value": f"pg-{short}"},
        ]}],
    )
    # try AZs in order. An AZ is skipped if it has no capacity (InsufficientInstanceCapacity)
    # OR doesn't offer the type at all (Unsupported — some AZs lack g6e/p5); both are
    # AZ-local conditions, not harness errors. Anything else fails loud.
    _SKIP = {"InsufficientInstanceCapacity", "Unsupported"}
    last = None
    for subnet in C.SUBNETS:
        try:
            r = ec2.run_instances(SubnetId=subnet, **kwargs)
            return r["Instances"][0]["InstanceId"]
        except ClientError as e:
            if e.response["Error"]["Code"] in _SKIP:
                last = e
                continue
            raise
    # Final fallback: let EC2 pick the AZ (no SubnetId). For scarce types (p5.4xlarge H100) AWS
    # can place an instance this way when every pinned-AZ request reports InsufficientInstanceCapacity
    # — it's AWS's own documented recommendation. Default-VPC SG ⇒ EC2 auto-selects a default subnet
    # (public IP on launch ⇒ internet egress preserved).
    try:
        r = ec2.run_instances(**kwargs)
        return r["Instances"][0]["InstanceId"]
    except ClientError as e:
        if e.response["Error"]["Code"] not in _SKIP:
            raise
        last = e
    raise RuntimeError(f"no capacity for {instance_type} in any AZ (incl. EC2-chosen): {last}")


def _arm_deadline(instance_id, budget_sec):
    """Arm the OS-independent kill: a one-shot, self-deleting EventBridge schedule that
    terminates this instance at the deadline. If arming fails we terminate the just-launched
    instance (so it can never orphan) and re-raise — cleanup, not error-hiding."""
    deadline = _now() + dt.timedelta(seconds=budget_sec + 600)  # +10 min margin
    expr = "at(" + deadline.strftime("%Y-%m-%dT%H:%M:%S") + ")"
    try:
        sched.create_schedule(
            Name=f"pg-reap-{instance_id}",
            ScheduleExpression=expr,
            ScheduleExpressionTimezone="UTC",
            FlexibleTimeWindow={"Mode": "OFF"},
            ActionAfterCompletion="DELETE",
            Target={
                "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                "RoleArn": C.SCHEDULER_ROLE_ARN,
                "Input": json.dumps({"InstanceIds": [instance_id]}),
            },
        )
    except Exception:
        ec2.terminate_instances(InstanceIds=[instance_id])
        raise
    return expr


def run(job_module, job_args="", budget_min=240, instance_type=None, attach_weights=True,
        s3_prefix=None):
    instance_type = instance_type or C.INSTANCE_TYPE
    short = job_module.split(".")[-1]
    s3_prefix = s3_prefix or f"results/{short}"
    budget_sec = int(budget_min * 60)
    iid = _launch(job_module, job_args, s3_prefix, budget_sec, instance_type, attach_weights)
    expr = _arm_deadline(iid, budget_sec)
    print(f"launched {iid}  type={instance_type}  s3={s3_prefix}  reap={expr}")
    return iid


# ---- observe / control ---------------------------------------------------------------------
def _running():
    r = ec2.describe_instances(Filters=[
        {"Name": "tag:app", "Values": ["pg-lineage"]},
        {"Name": "instance-state-name", "Values": ["pending", "running"]},
    ])
    return [i for res in r["Reservations"] for i in res["Instances"]]


def ps():
    insts = _running()
    if not insts:
        print("no pg-lineage instances running  ->  $0 GPU spend")
        return
    now = _now()
    print(f"{'INSTANCE':22} {'TYPE':14} {'JOB':16} {'STATE':10} {'UPTIME':>9}  COST")
    for i in insts:
        tags = {t["Key"]: t["Value"] for t in i.get("Tags", [])}
        up_h = (now - i["LaunchTime"]).total_seconds() / 3600
        cost = f"~${up_h * C.ONDEMAND_USD_PER_HR:,.2f}" if C.ONDEMAND_USD_PER_HR else "(set price)"
        print(f"{i['InstanceId']:22} {i['InstanceType']:14} {tags.get('job',''):16} "
              f"{i['State']['Name']:10} {up_h:8.2f}h  {cost}")


def kill(ids=None, job=None, all_=False):
    insts = _running()
    if all_:
        targets = [i["InstanceId"] for i in insts]
    elif job:
        targets = [i["InstanceId"] for i in insts
                   if {t["Key"]: t["Value"] for t in i.get("Tags", [])}.get("job") == job]
    else:
        targets = ids or []
    if not targets:
        print("nothing to kill")
        return
    ec2.terminate_instances(InstanceIds=targets)
    for iid in targets:
        sched.delete_schedule(Name=f"pg-reap-{iid}")  # tidy the now-moot reaper
    print("terminated:", " ".join(targets))


def logs(s3_prefix):
    obj = s3.get_object(Bucket=C.BUCKET, Key=f"{s3_prefix}/job.log")
    sys.stdout.write(obj["Body"].read().decode(errors="replace"))


def collect(prefix, expect=None):
    r = s3.list_objects_v2(Bucket=C.BUCKET, Prefix=prefix)
    done = [o["Key"] for o in r.get("Contents", []) if o["Key"].endswith("/STATUS")]
    print(f"{len(done)} finished under {prefix}" + (f" (expected {expect})" if expect else ""))
    for k in done:
        body = s3.get_object(Bucket=C.BUCKET, Key=k)["Body"].read().decode().strip()
        print(f"  {k}  {body}")


# ---- cli -----------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(prog="pg")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("job_module")
    r.add_argument("--args", default="")
    r.add_argument("--budget-min", type=int, default=240)
    r.add_argument("--type", default=None)
    r.add_argument("--no-weights", action="store_true")
    r.add_argument("--s3-prefix", default=None)

    m = sub.add_parser("map")
    m.add_argument("job_module")
    m.add_argument("--over", required=True, help="JSON list of arg-strings, one instance each")
    m.add_argument("--budget-min", type=int, default=240)
    m.add_argument("--type", default=None)
    m.add_argument("--no-weights", action="store_true")

    sub.add_parser("ps")

    k = sub.add_parser("kill")
    k.add_argument("ids", nargs="*")
    k.add_argument("--job")
    k.add_argument("--all", action="store_true")

    lg = sub.add_parser("logs")
    lg.add_argument("s3_prefix")

    co = sub.add_parser("collect")
    co.add_argument("prefix")
    co.add_argument("--expect", type=int)

    a = p.parse_args()
    if a.cmd == "run":
        run(a.job_module, a.args, a.budget_min, a.type, not a.no_weights, a.s3_prefix)
    elif a.cmd == "map":
        for i, args in enumerate(json.loads(a.over)):
            short = a.job_module.split(".")[-1]
            run(a.job_module, args, a.budget_min, a.type, not a.no_weights,
                s3_prefix=f"results/{short}/{i}")
    elif a.cmd == "ps":
        ps()
    elif a.cmd == "kill":
        kill(a.ids, a.job, a.all)
    elif a.cmd == "logs":
        logs(a.s3_prefix)
    elif a.cmd == "collect":
        collect(a.prefix, a.expect)


if __name__ == "__main__":
    main()
