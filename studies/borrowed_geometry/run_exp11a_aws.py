"""AWS ``pg run`` entry point for Exp 11A (The Pure-Attention Crystal)."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_deps() -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    for mod, pkg in (("datasets", "datasets"), ("scipy", "scipy")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AWS pg wrapper for Exp 11A")
    parser.add_argument("--out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed any pre-completed local Exp 11A JSONs shipped with the repo tarball
    seed_dir = _REPO_ROOT / "studies" / "borrowed_geometry" / "results" / "exp11a"
    if seed_dir.is_dir():
        copied = 0
        for src in seed_dir.rglob("*.json"):
            rel = src.relative_to(seed_dir)
            dst = out_dir / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1
        print(f"[Exp11A AWS] Seeded {copied} pre-completed JSON(s) from {seed_dir} into {out_dir}", flush=True)

    from studies.borrowed_geometry.experiments.exp11a_attn_crystal import main as exp11a_main

    return int(
        exp11a_main(
            [
                "--out-dir",
                str(out_dir),
                "--device",
                "cuda",
                "--dtype",
                "bfloat16",
                "--max-minutes",
                str(args.max_minutes),
                "--resume",
                *extra,
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
