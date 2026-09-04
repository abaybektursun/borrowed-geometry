"""MENDELEEV artifact resolution: a roster `artifact` handle → the REAL S3 key of a named file.

The roster records only a PREFIX, and the two lanes bank a cell's files under different layouts, so a
hardcoded `{artifact}/out/{name}` resolves on neither reliably. Verified by listing the bucket
(2026-09-03):

  AWS pack lane     results/mdl/<session>/<pack>/<attempt>/out/<gid>/metrics.json
                    roster artifact = `.../out/<gid>`     → file sits DIRECTLY under the artifact
  AWS single lane   results/mdl/<session>/<gid>/<attempt>/out/metrics.json
                    roster artifact = the attempt prefix  → file sits under `out/`
  Vast lane         results/mdl/mendeleev_<rental>/cells/<cid>/metrics.json
                    roster artifact = `.../cells/<cid>`   → file sits DIRECTLY under the artifact

`infra/vast/watchdog.archive_attempt` moves a dead attempt's rental-level markers to `attempts/<n>/`
before a respawn, so a file can also turn up one or more levels below the artifact prefix.

Nothing here guesses a layout. `find()` LISTS the artifact prefix and takes the shallowest match,
breaking ties on the HIGHEST attempt number. It returns None when the prefix holds no such file — that
is a real state (the cell has not banked it yet), and every caller must say so out loud rather than
silently drop the cell.
"""
import subprocess

BUCKET = "pg-lineage-769063704696"
_CACHE = {}


def listing(prefix: str) -> dict:
    """{s3 key: size} under s3://BUCKET/<prefix>/, listed once per prefix per process.

    A prefix with no objects lists as exit 1 with empty stdout AND empty stderr; anything that writes to
    stderr (no credentials, denied, bad bucket) raises instead of quietly reading as 'no files'."""
    prefix = prefix.rstrip("/")
    if prefix not in _CACHE:
        r = subprocess.run(["aws", "s3", "ls", "--recursive", f"s3://{BUCKET}/{prefix}/",
                            "--profile", "fuelos", "--region", "us-east-1"],
                           capture_output=True, text=True)
        assert r.returncode == 0 or not r.stderr.strip(), \
            f"aws s3 ls s3://{BUCKET}/{prefix}/ failed: {r.stderr.strip()[:300]}"
        out = {}
        for line in r.stdout.splitlines():
            f = line.split()
            if len(f) >= 4:
                out[f[3]] = int(f[2])
        _CACHE[prefix] = out
    return _CACHE[prefix]


def _rank(key: str, prefix: str):
    """Sort key: fewer directory levels below the artifact first, then the highest `attempts/<n>/`."""
    mid = key[len(prefix) + 1:].split("/")[:-1]
    att = -1
    if len(mid) >= 2 and mid[-2] == "attempts" and mid[-1].isdigit():
        att = int(mid[-1])
    return (len(mid), -att)


def find(prefix: str, name: str):
    """The S3 key of `name` under the artifact prefix, or None. Key is bucket-relative."""
    prefix = prefix.rstrip("/")
    hits = [k for k in listing(prefix) if k.rsplit("/", 1)[-1] == name]
    return min(hits, key=lambda k: _rank(k, prefix)) if hits else None


def find_up(prefix: str, name: str, levels: int = 2):
    """`name` under the artifact prefix, else under its nearest ancestors. Job-level markers (STATUS) are
    written at the JOB prefix, which for the AWS pack lane is two levels ABOVE a cell's artifact
    (`<attempt>/out/<gid>` → `<attempt>/STATUS`); `find` alone can never see them. Bounded at 2 levels on
    purpose: a third would reach `<session>/<group>`, where a SIBLING attempt's marker would match and be
    read as this attempt's outcome. Returns None when no ancestor in range holds it — a real state (the
    Vast lane writes no STATUS at all), which every caller must report rather than silently resolve."""
    p = prefix.rstrip("/")
    for _ in range(levels + 1):
        hit = find(p, name)
        if hit is not None:
            return hit
        if "/" not in p:
            return None
        p = p.rsplit("/", 1)[0]
    return None


def cp(key: str, dst) -> None:
    """Download one resolved key to a local path (parent must exist)."""
    subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{key}", str(dst),
                    "--profile", "fuelos", "--region", "us-east-1"], check=True, capture_output=True)
