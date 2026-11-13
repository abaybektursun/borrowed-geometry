"""Instance-hours of the BYTEGRAFT runs, one row per S3 prefix under results/bytegraft/ that holds a heartbeat.jsonl.

Start: the utc of the prefix's first heartbeat line. End: the S3 LastModified of its STATUS object; with no STATUS, the utc of the
last heartbeat line (a running job, or an instance that ended without writing STATUS). Boot before the first heartbeat and shutdown
after STATUS are not counted. One prefix is one instance (one launch per prefix). The instance type is in none of these inputs.

Inputs, two read-only S3 copies:
    TZ=UTC aws s3 ls --recursive s3://pg-lineage-769063704696/results/bytegraft/ --profile fuelos --region us-east-1 > listing_utc.txt
    aws s3 cp --recursive s3://pg-lineage-769063704696/results/bytegraft/ files/ --exclude '*' --include '*/heartbeat.jsonl' \\
        --include '*/STATUS' --profile fuelos --region us-east-1
Usage: python3 2026-11-10_bytegraft_tally.py listing_utc.txt files/
"""
import datetime as dt
import json
import pathlib
import sys

ROOT = "results/bytegraft/"
SINCE = dt.datetime(2026, 11, 9, tzinfo=dt.timezone.utc)
PHASE2 = dt.datetime(2026, 11, 10, 19, tzinfo=dt.timezone.utc)


def utc(text: str) -> dt.datetime:
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


listing, files = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
status_time = {}
for line in listing.read_text().splitlines():
    day, clock, _, key = line.split(None, 3)
    if key.endswith("/STATUS"):
        status_time[key[len(ROOT):-len("/STATUS")]] = dt.datetime.fromisoformat(f"{day}T{clock}+00:00")

rows = []
for hb in sorted(files.rglob("heartbeat.jsonl")):
    prefix = str(hb.parent.relative_to(files))
    beats = [json.loads(x) for x in hb.read_text().splitlines() if x.strip()]
    start = utc(beats[0]["utc"])
    if prefix in status_time:
        end, src, status = status_time[prefix], "STATUS", (hb.parent / "STATUS").read_text().strip()
    else:
        end, src, status = utc(beats[-1]["utc"]), "last heartbeat", "none"
    rows.append((start, end, prefix, src, status))
rows.sort()

print("| prefix under `results/bytegraft/` | start (first heartbeat, UTC) | end (UTC) | end from | STATUS | hours |")
print("|---|---|---|---|---|---|")
for start, end, prefix, src, status in rows:
    hours = (end - start).total_seconds() / 3600
    print(f"| `{prefix}` | {start:%m-%d %H:%M} | {end:%m-%d %H:%M} | {src} | `{status}` | {hours:.2f} |")

total = sum((e - s).total_seconds() for s, e, *_ in rows) / 3600
since = sum((e - s).total_seconds() for s, e, *_ in rows if s >= SINCE) / 3600
print()
print(f"prefixes {len(rows)}, without STATUS {sum(r[3] != 'STATUS' for r in rows)}")
print(f"total instance-hours {total:.2f}; of which runs starting on or after {SINCE:%Y-%m-%d} UTC {since:.2f} "
      f"({sum(r[0] >= SINCE for r in rows)} prefixes); before {total - since:.2f}")
phase2 = [(s, e) for s, e, *_ in rows if s >= PHASE2]
print(f"phase 2, runs starting on or after {PHASE2:%Y-%m-%d %H:%M}Z: "
      f"{sum((e - s).total_seconds() for s, e in phase2) / 3600:.2f} instance-hours ({len(phase2)} prefixes)")
groups = {}
for s, e, prefix, *_ in rows:
    g = prefix.split("/")[0]
    groups[g] = groups.get(g, 0.0) + (e - s).total_seconds() / 3600
print("by first path part: " + ", ".join(f"{g} {h:.2f}" for g, h in sorted(groups.items(), key=lambda x: -x[1])))
