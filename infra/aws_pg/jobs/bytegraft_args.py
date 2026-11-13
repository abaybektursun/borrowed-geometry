"""Every bytegraft job writes its own command beside its output first thing (2026-11-09: how smoke build 7 was launched could not be
recovered). Standard library only, so a job can call it before its venv is entered.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time


def write_args(a, out=None) -> pathlib.Path:
    """<out>/args.json (`out` defaults to the job's `--out`): `sys.argv`, the parsed arguments, the module run (the `-m` name; None when
    run as a script), and `PG_GIT_SHA`, the packaged tree's short commit the launcher exports, with `-dirty` when tracked files were
    changed (None when the variable is not set). A job's arguments carry the names of secrets (an SSM parameter, an environment
    variable), never their values, so nothing secret is written."""
    folder = pathlib.Path(out if out is not None else a.out)
    folder.mkdir(parents=True, exist_ok=True)
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    path = folder / "args.json"
    path.write_text(json.dumps({"argv": sys.argv, "args": vars(a), "module": spec.name if spec is not None else None,
                                "PG_GIT_SHA": os.environ.get("PG_GIT_SHA"), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                               indent=1, sort_keys=True, default=str))
    return path
