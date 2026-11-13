"""A miniature item-set folder cut from a throwaway item-set build, so every job can rehearse on real models. Never used for a claim.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_minibank --type r7i.xlarge --budget-min 30 --profile pg-bytegraft-seal-profile \
        --weights models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/smoke/minibank/1 \
        --args " --out /work/out --bank s3://.../bank/smoke_7/season_1/ --sealed s3://pg-bytegraft-sealed-.../smoke_7/season_1/ \
                 --to-bank s3://.../bank/mini_7/season_1/ --to-sealed s3://pg-bytegraft-sealed-.../mini_7/season_1/"

`published.jsonl` stays whole: its reads pair with OLMES's documents, and they reproduce the published score. Fail loud.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import subprocess

from infra.pg.bytegraft_items import jsonl_lines

D_C_ROWS, D_O_ROWS, GUARD_DOCS = 40_000, 2_000, 30


def s3(*args) -> None:
    subprocess.run(["aws", "s3", *args, "--only-show-errors", "--region", "us-east-1"], check=True)


def cut(path: pathlib.Path, per_task: int) -> None:
    seen: collections.Counter = collections.Counter()
    keep = []
    for line in jsonl_lines(path.read_text(encoding="utf-8")):
        task = json.loads(line)["task"]
        if seen[task] < per_task:
            seen[task] += 1
            keep.append(line)
    path.write_text("\n".join(keep) + "\n", encoding="utf-8")


def head(path: pathlib.Path, n: int) -> None:
    path.write_text("\n".join(jsonl_lines(path.read_text(encoding="utf-8"))[:n]) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/job")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--sealed", required=True)
    ap.add_argument("--to-bank", required=True)
    ap.add_argument("--to-sealed", required=True)
    ap.add_argument("--per-task", type=int, default=8)
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    bank, sealed = pathlib.Path(a.work) / "bank", pathlib.Path(a.work) / "sealed"
    s3("sync", a.bank, str(bank))
    s3("sync", a.sealed, str(sealed))
    item_sets = [bank / "dev.jsonl", bank / "guard_proxy.jsonl", *sorted((bank / "scorer").glob("*.jsonl")), *sorted(sealed.glob("*.jsonl"))]
    for path in item_sets:
        cut(path, a.per_task)
    head(bank / "d_c.jsonl", D_C_ROWS)
    head(bank / "d_o.jsonl", D_O_ROWS)
    guards = json.loads((bank / "scorer" / "guards.json").read_text())
    (bank / "scorer" / "guards.json").write_text(json.dumps({name: {k: v[:GUARD_DOCS] for k, v in reads.items()} for name, reads in guards.items()}))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(bank.iterdir()) if p.is_file() and p.name != "manifest.json"}
    (bank / "manifest.json").write_text(json.dumps(hashes, indent=1, sort_keys=True))
    s3("sync", str(bank), a.to_bank)
    s3("sync", str(sealed), a.to_sealed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"files": sorted(hashes), "item_sets": [p.name for p in item_sets]}, indent=1))
    print("BYTEGRAFT_MINIBANK_OK", flush=True)


if __name__ == "__main__":
    main()
