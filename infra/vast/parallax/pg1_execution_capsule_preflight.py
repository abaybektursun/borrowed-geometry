"""Execute every PG1 capsule consumer before any H100 authority exists.

The production CLI accepts only the canonical paths declared in the capsule.
The bounded rehearsal maps those absolute paths below a temporary layout root,
then invokes this same staged module with each consumer's declared argv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file
from .pg1_execution_capsule import (
    CONSUMERS,
    CapsuleError,
    canonical_bytes,
    render_staged_layout,
    run_consumer_preflight,
    validate_capsule,
)


REHEARSAL_SCHEMA = "pg1-equal-token-exact-staged-rehearsal/v1"
LAYOUT_ROOT_ENV = "PG1_CAPSULE_LAYOUT_ROOT"


def _load_capsule(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CapsuleError("capsule file is not an object")
    return validate_capsule(value)


def _layout_path(layout_root: Path, canonical: str) -> Path:
    path = Path(canonical)
    if not path.is_absolute() or ".." in path.parts:
        raise CapsuleError("canonical staged path is not absolute and safe")
    return (layout_root / str(path).lstrip("/")).resolve()


def _consumer_cli(
    capsule_argument: Path,
    staged_root_argument: Path,
    consumer: str,
) -> dict[str, Any]:
    layout_root = Path(os.environ.get(LAYOUT_ROOT_ENV, "/")).resolve()
    capsule_candidate = _load_capsule(
        _layout_path(layout_root, str(capsule_argument))
        if capsule_argument.is_absolute()
        else capsule_argument.resolve()
    )
    contract = capsule_candidate["contract"]
    expected_capsule = _layout_path(layout_root, contract["staged_layout"]["capsule_path"])
    expected_staged = _layout_path(layout_root, contract["staged_layout"]["source_root"])
    actual_capsule = (
        _layout_path(layout_root, str(capsule_argument))
        if capsule_argument.is_absolute()
        else capsule_argument.resolve()
    )
    actual_staged = (
        _layout_path(layout_root, str(staged_root_argument))
        if staged_root_argument.is_absolute()
        else staged_root_argument.resolve()
    )
    if actual_capsule != expected_capsule or actual_staged != expected_staged:
        raise CapsuleError("consumer CLI staged path drift")
    return run_consumer_preflight(capsule_candidate, actual_staged, consumer)


def run_staged_consumer(
    capsule: dict[str, Any],
    rendered: dict[str, Any],
    consumer: str,
) -> dict[str, Any]:
    """Invoke one actual staged consumer module with its declared argv."""

    validate_capsule(capsule)
    if consumer not in CONSUMERS:
        raise CapsuleError("unknown staged consumer")
    layout_root = Path(rendered["layout_root"]).resolve()
    staged_root = Path(rendered["staged_root"]).resolve()
    declared = capsule["contract"]["consumers"][consumer]["argv"]
    command = [sys.executable, *declared[1:]]
    environment = os.environ.copy()
    environment[LAYOUT_ROOT_ENV] = str(layout_root)
    environment["PYTHONPATH"] = str(staged_root)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        command,
        cwd=staged_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    output_lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if completed.returncode != 0:
        detail = completed.stderr.strip() or (output_lines[-1] if output_lines else "")
        raise CapsuleError(f"staged consumer {consumer} rejected capsule: {detail[:1200]}")
    if len(output_lines) != 1:
        raise CapsuleError(f"staged consumer {consumer} emitted non-canonical output")
    result = json.loads(output_lines[0])
    if (
        set(result)
        != {
            "status",
            "consumer",
            "consumer_schema",
            "capsule_sha256",
            "payload",
            "model_body_reads",
            "data_body_reads",
            "gpu_operations",
        }
        or result.get("status") != "GREEN_EXACT_CAPSULE_CONSUMER_PREFLIGHT"
        or result.get("consumer") != consumer
        or result.get("capsule_sha256") != capsule["content_address"]["digest"]
        or result.get("model_body_reads") != 0
        or result.get("data_body_reads") != 0
        or result.get("gpu_operations") != 0
    ):
        raise CapsuleError(f"staged consumer {consumer} receipt changed")
    return result


def run_staged_consumers(
    capsule: dict[str, Any],
    rendered: dict[str, Any],
) -> list[dict[str, Any]]:
    """Invoke every actual staged consumer module with its declared argv."""

    return [run_staged_consumer(capsule, rendered, consumer) for consumer in CONSUMERS]


def rehearse_exact_staged_layout(
    capsule: dict[str, Any],
    root: Path,
    layout_root: Path,
) -> dict[str, Any]:
    """Render an isolated layout and cross every consumer process boundary."""

    rendered = render_staged_layout(capsule, root, layout_root)
    results = run_staged_consumers(capsule, rendered)
    capsule_path = Path(rendered["capsule_path"])
    contract = capsule["contract"]
    receipt = {
        "capsule_content_sha256": capsule["content_address"]["digest"],
        "capsule_file_sha256": sha256_file(capsule_path),
        "bindings": {
            "source_identity": contract["source_identity"],
            "implementation": contract["implementation"],
            "critic": contract["critic"],
        },
        "render": {
            "source_root": contract["staged_layout"]["source_root"],
            "capsule_path": contract["staged_layout"]["capsule_path"],
            "sentinel_root": contract["staged_layout"]["sentinel_root"],
            "exact_files": rendered["exact_files"],
            "source_bundle_non_data_members_projected": rendered[
                "source_bundle_non_data_members_projected"
            ],
            "exact_overlays_applied": rendered["exact_overlays_applied"],
            "inventory_sentinels": rendered["inventory_sentinels"],
        },
        "consumer_order": list(CONSUMERS),
        "consumers": results,
        "consumer_count": len(results),
        "body_access": {
            "model_body_reads": 0,
            "data_body_reads": 0,
            "source_bundle_body_reads": 0,
            "confirmation_items_read": 0,
            "model_loads": 0,
        },
        "execution": {
            "gpu_operations": 0,
            "science_operations": 0,
            "cloud_calls": 0,
            "market_queries": 0,
            "instances_created": 0,
            "volumes_created": 0,
            "claims_written": 0,
            "paid_authority": False,
            "h100_authority": False,
        },
    }
    return {
        "schema": REHEARSAL_SCHEMA,
        "status": "GREEN_EXACT_STAGED_LAYOUT_ALL_CONSUMERS",
        "content_address": {
            "algorithm": "sha256",
            "digest": hashlib.sha256(canonical_bytes(receipt)).hexdigest(),
        },
        "receipt": receipt,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pre-science-only", action="store_true")
    mode.add_argument("--rehearse-all", action="store_true")
    parser.add_argument("--consumer", choices=CONSUMERS)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--layout-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.pre_science_only:
            if args.consumer is None or args.staged_root is None:
                raise CapsuleError("consumer mode requires consumer and staged root")
            result = _consumer_cli(args.capsule, args.staged_root, args.consumer)
        else:
            if args.root is None or args.layout_root is None or args.output is None:
                raise CapsuleError("rehearsal mode requires root, layout root, and output")
            if args.output.exists():
                raise CapsuleError("refusing to overwrite rehearsal receipt")
            capsule = _load_capsule(args.capsule.resolve())
            result = rehearse_exact_staged_layout(capsule, args.root, args.layout_root)
            atomic_json(args.output, result)
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
        return 0
    except (CapsuleError, OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(
            json.dumps(
                {"status": "RED_PRE_H100", "error": f"{type(error).__name__}: {error}"},
                sort_keys=True,
                separators=(",", ":"),
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
