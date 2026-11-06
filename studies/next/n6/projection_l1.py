"""N6 L2 projection at L1's measured fp32 rate (spec section 9.5 S3: center at the measured rate, high 1.25 times the center; the
hard kill 1.3 times the high projection; the job's stop rule --budget-min 0.9 times the hard kill).

The rate is the FLOP count of L1's edits (n6.flops_from, the spec's FLOP model) over their measured seconds (edits.jsonl). L2 has
L1's preamble (download, load, the bf16 phase, the cast, K3, two base passes, the progression's layer advance) and L2's edits, so
the center is L1's measured uptime minus L1's edit seconds plus L2's edit FLOPs at the measured rate.

    PYTHONPATH=. python3 studies/next/n6/projection_l1.py --launch <EC2 LaunchTime> --end <STATUS time> [--bank studies/next/n6/banks/<attempt>]
        [--pairs studies/next/n6/pairs_L2.json] [--out <json>]

L2's edits are planned on the stage-2 pairs (--pairs, default pairs_L2.json), the file the L2 job runs on.
"""
import argparse
import datetime as dt
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.cwd()))
from infra.pg import n6  # noqa: E402

HERE = pathlib.Path("studies/next/n6")


def t(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--bank", default=str(HERE / "banks/L1-02"))
    ap.add_argument("--pairs", default=str(HERE / "pairs_L2.json"))
    ap.add_argument("--out", default=str(HERE / "projection_L1.json"))
    a = ap.parse_args()
    BANK = pathlib.Path(a.bank)
    m = json.loads((BANK / "metrics.json").read_text())
    recs = [json.loads(x) for x in open(BANK / "edits.jsonl") if x.strip()]
    pairs = json.loads(pathlib.Path(a.pairs).read_text())
    tok = n6.W_EVAL * (n6.HW + 1)
    fl = sum(n6.flops_from(r["layer"], tok) for r in recs)
    sec = sum(r["seconds"] for r in recs)
    rate = fl / sec
    rate_pass = n6.flops_from(0, tok) / m["measured"]["pass_s"]
    up = (t(a.end) - t(a.launch)).total_seconds()
    pl = n6.plan(pairs)
    fl2 = sum(n6.flops_from(e["layer"], tok) for e in pl)
    center = up - sec + fl2 / rate
    high = 1.25 * center
    kill = math.ceil(1.3 * high / 60)
    out = {"what": "N6 L2 projection at L1's measured fp32 rate (spec section 9.5 S3)", "pairs": {"path": a.pairs,
           "sha256": n6.sha256_file(a.pairs), "n_pairs": len(pairs["pairs"])},
           "L1": {"launch_utc": a.launch, "end_utc": a.end, "uptime_s": up, "n_edits": len(recs), "edit_seconds": sec,
                  "edit_flop": fl, "non_edit_s": up - sec, "pass_s": m["measured"]["pass_s"],
                  "sec_per_edit_layer_unit_job": m["measured"]["sec_per_edit_layer_unit"]},
           "rate_fp32_flop_per_s": {"edits": rate, "base_pass_1_with_trackers": rate_pass,
                                    "spec_assumed": {k: v for k, v in n6.RATES.items()}},
           "L2": {"n_edits": len(pl), "edit_flop": fl2, "edit_s_center": fl2 / rate, "center_s": center, "high_s": high,
                  "center_gpu_h": round(center / 3600, 3), "high_gpu_h": round(high / 3600, 3),
                  "usd_center_at_2.24": round(2.24 * center / 3600, 2), "usd_high_at_2.24": round(2.24 * high / 3600, 2),
                  "usd_high_at_3.00424": round(3.00424 * high / 3600, 2),
                  "hard_kill_min": kill, "job_budget_min": math.floor(0.9 * kill),
                  "freeze1_projection_gpu_h": json.loads((HERE / "projection.json").read_text())["center"]["L2_gpu_h"],
                  "above_12_gpu_h_rule": high / 3600 > 12},
           "rule": "center = L1 uptime - L1 edit seconds + L2 edit FLOPs / L1 edit rate; high = 1.25 x center; "
                   "hard kill = ceil(1.3 x high); job --budget-min = floor(0.9 x hard kill)"}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"rate_TFLOPs": rate / 1e12, "pass_TFLOPs": rate_pass / 1e12, **{k: out["L2"][k] for k in
                      ("center_gpu_h", "high_gpu_h", "hard_kill_min", "job_budget_min", "above_12_gpu_h_rule")}}))


if __name__ == "__main__":
    main()
