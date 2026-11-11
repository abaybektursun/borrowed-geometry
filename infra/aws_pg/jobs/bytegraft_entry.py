"""Where every BYTEGRAFT job starts on the instance. `bg_launch.sh` hands `pg run` this module in place of the job's and puts the job's
module first in the job arguments; this enters the study's baked venv (`bytegraft_venv.ensure`, which re-execs this module there) and
then runs the job's module as `__main__` with the rest of the arguments. So no job module has to enter the venv itself. On a laptop
`ensure` returns at once, so `python -m infra.aws_pg.jobs.bytegraft_entry <module> <args>` runs the module there as is.
"""
from __future__ import annotations

import runpy
import sys

from infra.pg import bytegraft_venv


def main() -> None:
    bytegraft_venv.ensure()
    module = sys.argv[1]
    assert module.startswith("infra.aws_pg.jobs.bytegraft_") and module not in (__spec__.name, "infra.aws_pg.jobs.bytegraft_bake"), module
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
