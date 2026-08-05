"""GESTALT P1-at-scale standalone — the d=2048 planted-shape gate WITHOUT the harvest/battery.
Exists because d=2048 fitter behavior is invisible to the d=32 offline gate (D10/D11/D14/D15
were each found by burning a full pipeline cycle); this job answers the same question in one
cheap GPU run. Pure synthetic; no weights, no HF.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.gestalt_p1gpu --args "--rank 2" \
      --type g6e.2xlarge,p5.4xlarge --s3-prefix results/gestalt_p1gpu --budget-min 60

No try/except (CLAUDE.md).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--d", type=int, default=2048)
    a = ap.parse_args()
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch

    from infra.aws_pg.jobs.gestalt_mde import p1_at_scale
    from infra.pg import gestalt_splat as GS

    assert torch.cuda.is_available(), "gestalt_p1gpu needs CUDA"
    torch.backends.cuda.matmul.allow_tf32 = True
    rep = {"object": "GESTALT P1-at-scale standalone", "rank": a.rank, "d": a.d,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    p1_at_scale(GS, a.rank, a.d, "cuda", rep)     # asserts on failure (fail-loud)
    rep["elapsed_s"] = time.time() - t0
    (out / "metrics.json").write_text(json.dumps(rep, indent=1, default=str))
    print("GESTALT_P1GPU_OK", json.dumps(rep["P1_at_scale"], default=str), flush=True)


if __name__ == "__main__":
    main()
    import os as _os
    _os._exit(0)     # D7: extension-thread finalization abort
