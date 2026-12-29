"""Colab / remote GPU entrypoint wrapper for Stage 1 Pythia-160M Causal Audit (Exp 1).

Ensures the repository root is on `sys.path` regardless of the current working
directory (e.g. when executed via `cb session exec --file`) and delegates all CLI
arguments directly to `studies.clean_neuron_evolution.experiments.exp1_pythia160m.main`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _ensure_repo_root_on_path() -> Path:
    here = Path(__file__).resolve()
    # Expected layout: <repo_root>/studies/clean_neuron_evolution/run_exp1_colab.py
    candidates = [
        here.parents[2],
        Path.cwd().resolve(),
        Path("/content/interp_research"),
    ]
    for cand in candidates:
        if (cand / "studies" / "clean_neuron_evolution" / "experiments" / "exp1_pythia160m.py").is_file():
            root_str = str(cand)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            os.chdir(cand)
            return cand
    raise FileNotFoundError(
        "Could not locate repo root containing studies/clean_neuron_evolution/experiments/exp1_pythia160m.py "
        f"(checked: {[str(c) for c in candidates]})"
    )


def main() -> None:
    _ensure_repo_root_on_path()
    from studies.clean_neuron_evolution.experiments.exp1_pythia160m import main as exp1_main
    exp1_main(sys.argv[1:])


if __name__ == "__main__":
    main()
