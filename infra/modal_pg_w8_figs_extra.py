"""W8 — figure suite EXTRA renderer on Modal CPU (4 figures: Q1, P2, C5, P1).

Thin wrapper mirroring `infra.modal_pg_w8_figs`: mounts the `pg-results` volume,
runs the pure matplotlib module `infra.pg.w8_figures_extra.build_all` against the
already-landed result JSONs, writes the 4 PNG/PDF figures + figure index to
/vol/results/w8_figures_extra/, commits the volume. ~$0 GPU — CPU + matplotlib
only, no model loads, no recomputation.

Run:
    modal run -m infra.modal_pg_w8_figs_extra::probe     # dump the input JSON schemas
    modal run -m infra.modal_pg_w8_figs_extra::render    # render the 4 figures, commit
"""
from __future__ import annotations

import json

import modal

from infra.modal_pg import vol_res

APP_NAME = "pg-w8-figs-extra"
app = modal.App(APP_NAME)

# Lean CPU image: matplotlib + numpy only (same as the original figs wrapper).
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
    vol_res.reload()

    from infra.pg.w8_figures_extra import build_all

    index = build_all(RESULTS)
    vol_res.commit()

    summary = {
        "n_figures": len(index["figures"]),
        "figures": [{"stem": f["stem"], "tag": f["tag"],
                     "files": [p.split("/")[-1] for p in f["files"]]}
                    for f in index["figures"]],
        "missing_inputs": [k for k, v in index["input_hashes"].items() if v == "MISSING"],
        "out_dir": f"{RESULTS}/w8_figures_extra",
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.function(image=figs_image, volumes={RESULTS: vol_res}, timeout=300, cpu=2.0)
def probe_remote() -> dict:
    """Dump the structure (keys + scalar leaf values) of the input JSONs — used once to
    confirm the renderer reads the exact stored field names (fail-loud preflight)."""
    import os
    from pathlib import Path
    os.chdir("/repo")
    vol_res.reload()

    from infra.pg.w8_figures_extra import _INPUTS

    def _summ(obj, depth=0, maxdepth=6):
        pad = "  " * depth
        out = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)) and depth < maxdepth:
                    out.append(f"{pad}{k}:")
                    out.append(_summ(v, depth + 1, maxdepth))
                else:
                    if isinstance(v, list):
                        vrepr = f"[list len={len(v)}] head={v[:4]}"
                    elif isinstance(v, float):
                        vrepr = f"{v:.5g}"
                    else:
                        vrepr = repr(v)[:90]
                    out.append(f"{pad}{k} = {vrepr}")
        elif isinstance(obj, list):
            out.append(f"{pad}[list len={len(obj)}]")
            if obj and isinstance(obj[0], dict) and depth < maxdepth:
                out.append(f"{pad}  [0]:")
                out.append(_summ(obj[0], depth + 2, maxdepth))
            elif obj:
                out.append(f"{pad}  head={obj[:5]}")
        return "\n".join(x for x in out if x)

    present = {}
    for rel in _INPUTS:
        p = Path(RESULTS, rel)
        present[rel] = p.exists()
        print("=" * 100)
        print(rel, "  EXISTS=", p.exists())
        print("=" * 100)
        if p.exists():
            d = json.loads(p.read_text())
            # For the steer JSONs, only dump the ablate cells we read (keeps it short).
            if "prereg_analysis" in d:
                A = d["prereg_analysis"]
                ablate = {k: A[k] for k in sorted(A) if k.endswith("|all|ablate")}
                slim = {"keys": sorted(d.keys()), "seed": d.get("seed"),
                        "grounding": d.get("grounding"), "task_order": d.get("task_order"),
                        "ablate_cells": ablate}
                print(_summ(slim))
            else:
                print(_summ(d))
        print()
    return present


@app.local_entrypoint()
def probe():
    print(json.dumps(probe_remote.remote(), indent=2))


@app.local_entrypoint()
def render():
    print(json.dumps(render_remote.remote(), indent=2))
