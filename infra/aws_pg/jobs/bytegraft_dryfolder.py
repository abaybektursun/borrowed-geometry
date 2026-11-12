"""The one folder a BYTEGRAFT dry run writes under. `start` refuses to begin with less than FREE_GIB GiB free on the volume that will
hold it, makes a new temporary folder (under `parent` when the run is given one, else the system's temporary folder) and names it;
`done` removes it, and each dry run calls `done` just before its pass marker, so a run that passes leaves nothing on the laptop and a
run that fails leaves its folder, named at start, to read (dry-run output once grew to 29 GB by hand-removal only, 2026-11-11).
Standard library only, so every dry run can import it.
"""
from __future__ import annotations

import pathlib
import shutil
import tempfile

FREE_GIB = 10


def start(name: str, parent=None) -> pathlib.Path:
    base = pathlib.Path(parent) if parent else pathlib.Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(base).free / 2**30
    if free < FREE_GIB:
        raise SystemExit(f"{name}: {free:.1f} GiB free on the volume that holds {base}; a dry run starts with at least {FREE_GIB} GiB free")
    path = pathlib.Path(tempfile.mkdtemp(prefix=f"{name}_", dir=base))
    print(f"[{name}] writes under {path}; removed when the run passes", flush=True)
    return path


def done(path: pathlib.Path) -> None:
    shutil.rmtree(path)
    print(f"[dry folder] removed {path}", flush=True)
