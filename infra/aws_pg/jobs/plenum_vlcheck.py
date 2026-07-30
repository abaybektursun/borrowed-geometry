"""Validate `plenum_a3.vl_batch` against the REAL processor and REAL VQAv2 rows — on CPU.

Written after the VL co-training stream was found to be supervising a trailing newline instead of
the answer (PaliGemma's processor appends "\\n", so masking `[:n_prompt]` ate the first answer token;
for a single-token answer nothing but the newline survived, VL loss fell 17.04 -> 0.0045, and the
§2.3 causal intervention was applying almost no gradient).

The defect was invisible to `py_compile`, invisible to the feasibility dry-run — which only checks
that the loss is FINITE, and 0.0045 is finite — and only became visible as a suspiciously good
number 1024 training steps in. What would have caught it is a check on WHICH POSITIONS carry the
supervision, run against the real tokenizer before any GPU time. That is this job.

No policy, no GPU, no forward: the processor and the item loader are the whole dependency.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.plenum_vlcheck --type r7i.2xlarge --no-weights \\
      --args "--n 24" --s3-prefix results/plenum_vlcheck --budget-min 40
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib


def main():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24, help="VQAv2 rows to check")
    ap.add_argument("--batch-sizes", default="1,2,4")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    from transformers import AutoProcessor
    from infra.aws_pg.jobs.plenum_a3 import vl_batch
    from infra.pg import inherit_pg1 as IP
    from infra.pg import lacuna_shell as LS
    from infra.pg import plenum_core as PC

    rep = {"object": "plenum_vlcheck_v1", "n": a.n,
           "what": "which positions carry VL supervision, against the real processor"}
    proc = AutoProcessor.from_pretrained(LS.PG1_REPO)
    tok = proc.tokenizer
    tasks = LS.mm_tasks()
    rows, _h = IP.load_items(tasks["vqav2"], a.n)
    rep["n_rows_loaded"] = len(rows)

    checks = []
    rep["checks"] = checks
    for bs in [int(x) for x in a.batch_sizes.split(",")]:
        for off in range(0, min(len(rows), 3 * bs), bs):
            batch = rows[off:off + bs]
            if len(batch) < bs:
                continue
            enc, labels = vl_batch(proc, tasks, batch, "cpu")
            n_sup = int((labels != -100).sum())
            want = 0
            decoded = []
            for r in batch:
                g, _b = PC.gold_and_banned("vqav2", r)
                ids = tok(" " + g, add_special_tokens=False).input_ids
                want += len(ids)
                decoded.append({"answer": g, "n_answer_tokens": len(ids)})
            # The supervised text must BE the answers — decode it back and compare, so this is a
            # statement about content and not only about counts.
            sup_text = []
            for i in range(labels.shape[0]):
                keep = labels[i][labels[i] != -100]
                sup_text.append(tok.decode(keep).strip())
            golds = [d["answer"].strip() for d in decoded]
            assert n_sup == want, f"bs={bs} off={off}: {n_sup} supervised vs {want} answer tokens"
            assert sup_text == golds, (
                f"bs={bs} off={off}: supervised text {sup_text} != answers {golds} — the labels are "
                f"on the wrong positions")
            # And the thing that actually went wrong: a newline must never be the supervision.
            assert all(t not in ("", "\\n") for t in sup_text), (
                f"bs={bs} off={off}: supervision decoded to empty/newline {sup_text} — this is the "
                f"exact collapse that made the co-training stream inert")
            checks.append({"batch_size": bs, "offset": off, "n_supervised": n_sup,
                           "n_expected": want, "supervised_text": sup_text, "rows": decoded})
            (out / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
            print(f"[VLCHK] bs={bs} off={off} n_sup={n_sup}=={want} text={sup_text}", flush=True)

    assert checks, "no batch was checked — the check itself would be vacuous"
    rep["verdict"] = "PASS — VL supervision is exactly the answer tokens at every batch size checked"
    (out / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"PLENUM_VLCHECK_OK batches={len(checks)}", flush=True)


if __name__ == "__main__":
    main()
