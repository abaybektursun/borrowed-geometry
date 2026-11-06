"""The BYTEGRAFT environment. One baked venv on S3, unpacked at job start, then the job re-execs in it.

The AMI holds torch 2.12 and transformers 5.9. Bolmo was tested on transformers 4.57.3, xlstm and an
exact mlstm_kernels, and OLMES needs torch below 2.9, so the study runs in its own venv
(studies/bytegraft/SPEC.md §3.1). infra/aws_pg/jobs/bytegraft_bake.py builds the tarball.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

VENV = "/opt/pg/venv-bg"
TARBALL = "s3://pg-lineage-769063704696/bake/bytegraft-venv-v1.tgz"


def ensure() -> None:
    """Call first in a job's main. Returns only inside the study venv, or at once on a machine with no /opt/pg, which is a
    laptop dry run: nothing there may reach AWS."""
    if sys.prefix == VENV or not pathlib.Path("/opt/pg").is_dir():
        return
    if not pathlib.Path(VENV, "bin", "python").exists():
        subprocess.run(f"aws s3 cp {TARBALL} - --region us-east-1 | tar xzf - -C /opt/pg", shell=True, check=True)
    assert pathlib.Path(VENV, "bin", "python").exists(), f"{TARBALL} did not unpack to {VENV}"
    if not pathlib.Path("/usr/include/python3.12/Python.h").exists():  # Triton compiles cuda_utils.c against it
        subprocess.run("apt-get update -q -o DPkg::Lock::Timeout=180 && apt-get install -y -q -o DPkg::Lock::Timeout=180 python3.12-dev", shell=True, check=True)
    os.environ["CUDA_HOME"] = VENV  # xlstm's unused sLSTM extension reads it at import
    os.execv(f"{VENV}/bin/python", [f"{VENV}/bin/python", "-m", sys.modules["__main__"].__spec__.name, *sys.argv[1:]])
