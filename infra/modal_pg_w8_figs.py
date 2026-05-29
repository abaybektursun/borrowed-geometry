"""W8 — figure suite renderer on Modal CPU (spec §7 W8).

Thin wrapper: mounts the `pg-results` volume, runs the pure matplotlib module
`infra.pg.w8_figures.build_all` against the already-landed result JSONs, writes
the six PNG/PDF figures + figure index to /vol/results/w8_figures/, commits the
volume. ~$0 GPU — CPU + matplotlib only, no model loads, no recomputation.

The render is reproducible: every plotted number is read verbatim from its
canonical JSON; the figure index records each input's content hash + the
backing number + CI + null + DISCOVERY/CONFIRMATORY tag per figure.

A lean CPU image (matplotlib only) is used — the full research image's torch/
transformers stack is irrelevant to plotting and would just slow cold start.

Run:
    modal run -m infra.modal_pg_w8_figs::probe     # list inputs present on volume
    modal run -m infra.modal_pg_w8_figs::render    # render the suite, commit
"""
from __future__ import annotations

import json

import modal

from infra.modal_pg import vol_res

APP_NAME = "pg-w8-figs"
app = modal.App(APP_NAME)

# Lean CPU image: matplotlib + numpy only, on Debian slim. The source dir is
# added LAST (Modal restriction) so source edits don't bust the pip layer.
figs_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("matplotlib==3.10.8", "numpy==2.4.3")
    .add_local_dir("infra", "/repo/infra")
)

RESULTS = "/vol/results"


@app.function(image=figs_image, volumes={RESULTS: vol_res}, timeout=900, cpu=4.0)
def render_remote() -> dict:
    import os
    os.chdir("/repo")
    vol_res.reload()  # ensure we see the latest landed result JSONs

    from infra.pg.w8_figures import build_all

    index = build_all(RESULTS)
    vol_res.commit()

    # compact return: stems + tags + file basenames + any MISSING input
    summary = {
        "n_figures": len(index["figures"]),
        "figures": [{"stem": f["stem"], "tag": f["tag"],
                     "files": [p.split("/")[-1] for p in f["files"]]}
                    for f in index["figures"]],
        "missing_inputs": [k for k, v in index["input_hashes"].items() if v == "MISSING"],
        "out_dir": f"{RESULTS}/w8_figures",
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.function(image=figs_image, volumes={RESULTS: vol_res}, timeout=300, cpu=2.0)
def probe_remote() -> dict:
    """List which required inputs are present on the volume (fail-loud preflight)."""
    import os
    os.chdir("/repo")
    vol_res.reload()
    from pathlib import Path

    from infra.pg.w8_figures import _INPUTS

    present = {rel: Path(RESULTS, rel).exists() for rel in _INPUTS}
    print(json.dumps(present, indent=2))
    return present


@app.local_entrypoint()
def probe():
    print(json.dumps(probe_remote.remote(), indent=2))


@app.local_entrypoint()
def render():
    print(json.dumps(render_remote.remote(), indent=2))
