"""Fresh corrected v2 identity for the non-producing pi0 P2 pixel audit."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from infra.aws_parallax import pi0_text_image_pixel_audit_launch as audit


RUN_ID = "parallax-pi0-p2-text-image-pixel-audit-v2"
STAGE_PREFIX = f"parallax/cloud-builder/{RUN_ID}"
SCHEDULE_NAME = f"parallax-reap-{RUN_ID}"
SPEC_PATH = Path(
    "infra/aws_parallax/operations/config/parallax_pi0_p2_text_image_pixel_audit_v2.json"
)
USER_DATA_PATH = Path("infra/aws_parallax/pi0_text_image_pixel_audit_user_data.sh")
LAUNCHER_PATH = Path("infra/aws_parallax/pi0_text_image_pixel_audit_v2_launch.py")

StageError = audit.StageError


@contextmanager
def _v2_profile() -> Iterator[None]:
    replacements: dict[str, Any] = {
        "RUN_ID": RUN_ID,
        "STAGE_PREFIX": STAGE_PREFIX,
        "SCHEDULE_NAME": SCHEDULE_NAME,
        "SPEC_PATH": SPEC_PATH,
        "USER_DATA_PATH": USER_DATA_PATH,
        "LAUNCHER_PATH": LAUNCHER_PATH,
    }
    previous = {name: getattr(audit, name) for name in replacements}
    for name, value in replacements.items():
        setattr(audit, name, value)
    try:
        yield
    finally:
        for name, value in previous.items():
            setattr(audit, name, value)


def validate_spec(root: Path, spec_path: Path) -> dict[str, Any]:
    with _v2_profile():
        return audit.validate_spec(root, spec_path)


def render_user_data(root: Path, spec_path: Path) -> str:
    with _v2_profile():
        spec = audit.validate_spec(root, spec_path)
        dependencies, images = audit._load_inputs(root, spec)
        return audit._render_user_data(root, dependencies, images)


def no_create(root: Path, spec_path: Path, output: Path) -> dict[str, Any]:
    with _v2_profile():
        return audit.no_create(root, spec_path, output)


def launch(root: Path, spec_path: Path, freeze_path: Path, output_dir: Path) -> dict[str, Any]:
    with _v2_profile():
        return audit.launch(root, spec_path, freeze_path, output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    no_create_parser = subparsers.add_parser("no-create")
    no_create_parser.add_argument("--root", type=Path, required=True)
    no_create_parser.add_argument("--spec", type=Path, required=True)
    no_create_parser.add_argument("--output", type=Path, required=True)
    launch_parser = subparsers.add_parser("launch")
    launch_parser.add_argument("--root", type=Path, required=True)
    launch_parser.add_argument("--spec", type=Path, required=True)
    launch_parser.add_argument("--freeze", type=Path, required=True)
    launch_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    spec_path = args.spec.resolve()
    if args.command == "no-create":
        packet = no_create(root, spec_path, args.output.resolve())
    else:
        packet = launch(root, spec_path, args.freeze.resolve(), args.output_dir.resolve())
    print(json.dumps({"status": packet["status"], "run_id": RUN_ID}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
