"""What does OLMES need past the baked venv? Installs each missing import with the baked versions held fixed, writes the list for
`PKGS` in bytegraft_bake.py, then builds every task's documents, each in its own process so one failure does not hide the next.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_deps --type r7i.xlarge --budget-min 45 \
        --weights models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/smoke/deps/1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

IMPORTS = ("from infra.pg.bytegraft_fold import no_judges\nno_judges()\n"
           "from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY\n"
           "from oe_eval.tasks.eleuther_task import EleutherTask\n"
           "from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS\n"
           "from oe_eval.models.eleuther_huggingface_bolmo import HFLM_Bolmo_Verbose\n")
PIP = {"olmo_core": "ai2-olmo-core", "hf_olmo": "git+https://github.com/allenai/OLMo.git@main", "smart_open": "smart-open", "yaml": "pyyaml",
       "alpaca_eval": "git+https://github.com/tatsu-lab/alpaca_eval.git@cd543a149df89434d8a54582c0151c0b945c3d20", "tree_sitter": "tree-sitter==0.25.0",
       "tree_sitter_python": "tree-sitter-python", "gradio_client": "gradio-client", "nltk": "nltk==3.8.1", "omegaconf": "omegaconf==2.4.0.dev3",
       "antlr4": "antlr4-python3-runtime==4.11", "sklearn": "scikit-learn", "Levenshtein": "levenshtein", "dateutil": "python-dateutil"}
NO_DEPS = {"olmo_core", "hf_olmo"}    # imported for type names only, and their own pins conflict with Bolmo's
DOCS = ("from infra.pg.diff_harvest import hf_online_setup\nhf_online_setup()\nfrom infra.pg import bytegraft_fold as O\n"
        "docs = O.load_docs({name!r}, {{}})\nprint('DOCS', len(docs))\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    from infra.pg import bytegraft_fold as O
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = {"added": [], "docs": {}}

    def save():
        (out / "metrics.json").write_text(json.dumps(m, indent=1))

    frozen = out / "frozen.txt"
    frozen.write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True).stdout)
    for _ in range(60):
        r = subprocess.run([sys.executable, "-c", IMPORTS], capture_output=True, text=True)
        if r.returncode == 0:
            break
        hit = re.search(r"No module named '([^'.]+)", r.stderr)
        assert hit, r.stderr[-4000:]
        spec = PIP.get(hit[1], hit[1])
        m["added"].append([hit[1], spec, r.stderr[-700:]])
        save()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(frozen), *(["--no-deps"] if hit[1] in NO_DEPS else []), spec], check=True)
    m["imports_ok"] = r.returncode == 0
    save()
    assert m["imports_ok"], r.stderr[-4000:]
    (out / "pip_freeze_after.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True).stdout)
    for name in (O.CUTE, *O.RETAINED):
        r = subprocess.run([sys.executable, "-c", DOCS.format(name=name)], capture_output=True, text=True)
        m["docs"][name] = {"rc": r.returncode, "out": r.stdout[-200:], "err": r.stderr[-1500:]}
        save()


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
