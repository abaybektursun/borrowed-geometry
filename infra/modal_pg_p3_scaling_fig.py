"""P3 scaling figure — Modal CPU renderer.

Thin wrapper mirroring modal_pg_w8_figs_extra: mounts the `pg-results` volume,
runs infra.pg.p3_scaling_fig.build against the already-landed result JSONs,
writes fig11_scaling_3b_10b.{png,pdf} + figure_index_p3.json to
/vol/results/w8_figures_extra/, commits the volume. ~$0 GPU — CPU + matplotlib
only, no model loads, no recomputation.

Run:
    modal run -m infra.modal_pg_p3_scaling_fig::probe   # check inputs present
    modal run -m infra.modal_pg_p3_scaling_fig::render  # render + commit
"""
from __future__ import annotations

import json

import modal

from infra.modal_pg import vol_res

APP_NAME = "pg-p3-scaling-fig"
app = modal.App(APP_NAME)

figs_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("matplotlib==3.10.8", "numpy==2.4.3")
    .add_local_dir("infra", "/repo/infra")
)

RESULTS = "/vol/results"


@app.function(image=figs_image, volumes={RESULTS: vol_res}, timeout=600, cpu=2.0)
def probe_remote() -> dict:
    """Check that both required inputs are present on the volume."""
    import os
    from pathlib import Path
    os.chdir("/repo")
    vol_res.reload()
    from infra.pg.p3_scaling_fig import _INPUTS
    present = {rel: Path(RESULTS, rel).exists() for rel in _INPUTS}
    print(json.dumps(present, indent=2))
    return present


@app.function(image=figs_image, volumes={RESULTS: vol_res}, timeout=600, cpu=4.0)
def render_remote() -> dict:
    import os
    os.chdir("/repo")
    vol_res.reload()

    from infra.pg.p3_scaling_fig import build

    index = build(RESULTS)
    vol_res.commit()

    summary = {
        "n_figures": len(index["figures"]),
        "figures": [
            {
                "stem": f["stem"],
                "tag":  f["tag"],
                "files": [p.split("/")[-1] for p in f["files"]],
                "verdict_10b": f.get("verdict_10b"),
                "backing_number": f["backing_number"],
            }
            for f in index["figures"]
        ],
        "missing_inputs": [k for k, v in index["input_hashes"].items() if v == "MISSING"],
        "out_dir": f"{RESULTS}/w8_figures_extra",
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def probe():
    print(json.dumps(probe_remote.remote(), indent=2))


@app.local_entrypoint()
def render():
    print(json.dumps(render_remote.remote(), indent=2))
