"""Preflight: every S3 URI a COPERNICUS job names as a constant must EXIST before we take an instance.

A job that dies on a missing input has already paid for the box, the boot and the weight sync. The
URIs are module-level constants, so their existence is decidable from the laptop in a second.

Runs on the LAPTOP, so it authenticates with --profile fuelos (the jobs themselves must not — see
tests/test_copernicus_job_attrs.py).

    python3 scripts/copernicus_inputs_exist.py infra.aws_pg.jobs.copernicus_f4
"""
import importlib
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

BUCKET_HOST = "s3://pg-lineage-769063704696"


def uris(mod):
    """Module-level strings naming an S3 object OR prefix.

    The module is imported rather than parsed because these constants are routinely f-strings built
    from a bucket constant, which an AST scan for string literals cannot see — the first cut of
    this script reported "all inputs exist" for a job whose every URI it had silently skipped.

    Prefixes count too: a job whose only declared input is a bank directory (CO-F10) would
    otherwise trip the "declares no S3 constants" guard, and an empty prefix is exactly as fatal as
    a missing object."""
    m = importlib.import_module(mod)
    out = set()
    for name in dir(m):
        v = getattr(m, name)
        if isinstance(v, str) and v.startswith(BUCKET_HOST) and len(v) > len(BUCKET_HOST) + 1:
            out.add(v.rstrip("/"))
    return sorted(out)


def main():
    mod = sys.argv[1]
    path = pathlib.Path(mod.replace(".", "/") + ".py")
    assert path.exists(), f"no such job module: {path}"
    found = uris(mod)
    if not found:
        # A job whose inputs are repo files (a committed manifest, a frozen threshold table) has no
        # S3 constants and that is not a defect. The guard exists to catch a SCAN that missed
        # them, so it fires only when the source mentions the bucket and the scan still found
        # nothing.
        assert BUCKET_HOST not in path.read_text(), (
            f"{path.name} names the bucket but the scan found no URIs — fix the scan, not the job")
        print(f"[inputs] {path.name}: no S3 inputs declared (repo-local inputs only)")
        return
    missing = []
    for u in found:
        # a prefix needs the trailing slash or `ls` matches it as a name fragment
        target = u if "." in u.rsplit("/", 1)[-1] else u + "/"
        r = subprocess.run(["aws", "s3", "ls", target, "--profile", "fuelos",
                            "--region", "us-east-1"], capture_output=True, text=True)
        ok = r.returncode == 0 and r.stdout.strip()
        print(f"  {'ok  ' if ok else 'MISS'} {u}")
        if not ok:
            missing.append(u)
    assert not missing, f"{path.name}: {len(missing)} declared input(s) do not exist: {missing}"
    print(f"[inputs] {path.name}: all declared S3 inputs exist")


if __name__ == "__main__":
    main()
