"""DRY RUN ONLY. Fixtures for exercising verdict_mechanics.py, reader_verdict.py and figures_mechanics.py on the tiny dry-run bank without the GPU
bank or an API call. Never an input of the real verdict: every output path must contain a 'dryrun' directory, every file says DRY RUN, and the
fabricated answers carry model "dryrun-fabricated".

    python3 -I studies/mechanics/scripts/dryrun_fabricate_mechanics.py audit --bank <dryrun bank> --out <dryrun dir>/audit_dry.json
        # the real audit join (inputs/audit_poles.json: 600 poles, classes, understood flags) with its 300 neurons, in (layer, index) order, placed
        # on 300 distinct valid neurons of the tiny bank drawn by numpy default_rng(0); poles' signs and flags kept
    python3 -I studies/mechanics/scripts/dryrun_fabricate_mechanics.py labels --reader <dryrun bank>/reader [--delta -0.4]
        # controls labelled as constructed except the first same_doc id (declined); a real set labelled coherent with probability 0.6, induction
        # sets 0.6 + delta (default_rng(0), keys in id order): a planted R5 difference of delta in expectation
"""
import argparse
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/mechanics/scripts"))
import verdict_mechanics as VM  # noqa: E402

BATCH = "mech-coherence"


def audit(a):
    out = pathlib.Path(a.out)
    assert "dryrun" in out.parts, f"{out}: dry-run fixtures go under a dryrun directory only"
    bank = VM.load_bank(a.bank)
    assert bank["metrics"]["t"] == "dry", "the audit fixture is for a dry-run bank only"
    src = json.loads(VM.AUDIT.read_text())
    neurons = sorted({(p["layer"], p["index"]) for p in src["poles"]})
    valid = np.flatnonzero(bank["sig"]["valid"].ravel())
    W = bank["sig"]["valid"].shape[1]
    cells = [(int(i // W), int(i % W)) for i in np.sort(np.random.default_rng(0).choice(valid, len(neurons), replace=False))]
    to = dict(zip(neurons, cells))
    poles = [{**p, "layer": to[(p["layer"], p["index"])][0], "index": to[(p["layer"], p["index"])][1], "real_layer": p["layer"], "real_index": p["index"]}
             for p in src["poles"]]
    out.write_text(json.dumps({"what": "DRY RUN ONLY: the real audit join's labels placed on tiny-bank neurons; not an audit", "source": str(VM.AUDIT),
                               "source_sha256": VM.sha256(VM.AUDIT), "bank": str(a.bank), "rule": __doc__.split("audit --bank", 1)[1].split("python3", 1)[0],
                               "poles": poles}, indent=1) + "\n")
    print(f"DRYRUN_AUDIT {out}: {len(poles)} poles on {len(cells)} tiny-bank neurons")


def labels(a):
    rd = pathlib.Path(a.reader)
    assert "dryrun" in rd.parts, f"{rd}: fabricated answers go under a dryrun directory only"
    keys = sorted((json.loads(x) for x in (rd / "keys" / f"{BATCH}.jsonl").read_text().splitlines()), key=lambda k: k["id"])
    rng = np.random.default_rng(0)
    declined_id = next(k["id"] for k in keys if k["kind"] == "same_doc")
    rows = []
    for k in keys:
        if k["id"] == declined_id:
            continue
        q = 0.6 + (a.delta if k["family"] == "induction" else 0.0)
        lab = k["constructed"] if k["kind"] != "real" else ("coherent" if rng.random() < q else "mixed")
        rows.append({"id": k["id"], "model": "dryrun-fabricated", "text": json.dumps({"label": lab, "why": "dry run, fabricated"}), "utc": "2026-11-04T00:00:00Z"})
    dec = [{"id": declined_id, "role": "judge", "reason": "dry run, fabricated decline", "finish_reason": "refusal", "attempts": 1, "utc": "2026-11-04T00:00:00Z"}]
    (rd / "explain" / "responses").mkdir(parents=True, exist_ok=True)
    (rd / "explain" / "responses" / f"{BATCH}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rd / "explain" / "responses" / f"{BATCH}.declined.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dec))
    print(f"DRYRUN_FABRICATED {rd}: {len(rows)} answers, {len(dec)} declined, of {len(keys)} keys; induction coherent probability {0.6 + a.delta:.2f}, others 0.60")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    au = sub.add_parser("audit")
    au.add_argument("--bank", required=True)
    au.add_argument("--out", required=True)
    lb = sub.add_parser("labels")
    lb.add_argument("--reader", required=True)
    lb.add_argument("--delta", type=float, default=-0.4)
    a = ap.parse_args()
    audit(a) if a.cmd == "audit" else labels(a)


if __name__ == "__main__":
    main()
