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


@pytest.mark.parametrize("path", JOBS, ids=lambda p: p.stem)
def test_manifest_hash_is_required_never_defaulted(path):
    """`load_manifest` asserts the cloud's content hash against a value the CALLER states, so that
    a delta cloud that moved fails loud. A job that defaults `--manifest-sha256` to None turns that
    assertion into a crash at best and a silent skip at worst — CO-F5 shipped it as None and died
    on a live instance. If a job takes the flag, it must require it."""
    src = path.read_text()
    if '"--manifest-sha256"' not in src:
        pytest.skip("job does not consume the delta manifest")
    assert 'ap.add_argument("--manifest-sha256", required=True)' in src, (
        f"{path.name} must require --manifest-sha256, not default it")


@pytest.mark.parametrize("path", JOBS, ids=lambda p: p.stem)
def test_jobs_never_name_the_laptop_aws_profile(path):
    """`--profile fuelos` is a LAPTOP credential. On an EC2 job box the code authenticates with the
    instance role and no such profile exists, so every S3 read carrying it fails — CO-F4 died this
    way after taking a g6e, and CO-F5 was launched with the same defect already in it.

    The split is: control-plane scripts under scripts/ run on the laptop and MUST pass the profile;
    job modules run on EC2 and must pass only --region. Checked here because the two look identical
    in review and differ only in where they execute."""
    src = path.read_text()
    assert "fuelos" not in src, (
        f"{path.name} names the laptop AWS profile; an EC2 job authenticates by instance role")
