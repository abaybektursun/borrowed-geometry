"""§14.2 — every `MODULE.attr` a COPERNICUS job references must EXIST.

CO-F5 reached a live r7i.2xlarge, downloaded its inputs and died on `C.hf_setup()`, which
copernicus_core does not define (the function lives in humboldt_core). No dry-run test caught it
because the call sits inside a `main()` that a weight-free test cannot execute, and py_compile only
checks syntax. A missing attribute is decidable statically, so it should never cost an instance.

This walks each job's AST for `<alias>.<name>` where <alias> is a module imported as an alias, and
asserts the attribute resolves on the real module.
"""
import ast
import importlib
import pathlib

import pytest

JOBS = sorted(pathlib.Path("infra/aws_pg/jobs").glob("copernicus_*.py"))
assert JOBS, "no COPERNICUS jobs found"


@pytest.mark.parametrize("path", JOBS, ids=lambda p: p.stem)
def test_module_attributes_referenced_by_a_job_exist(path):
    tree = ast.parse(path.read_text())
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("infra."):
            for n in node.names:
                if n.asname:                       # `from infra.pg import x as C`
                    aliases[n.asname] = f"{node.module}.{n.name}"
    missing = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in aliases):
            mod = importlib.import_module(aliases[node.value.id])
            if not hasattr(mod, node.attr):
                missing.append(f"{node.value.id}.{node.attr} -> {aliases[node.value.id]}")
    assert not missing, f"{path.name} references attributes that do not exist: {sorted(set(missing))}"
