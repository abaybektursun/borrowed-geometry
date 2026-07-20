#!/usr/bin/env python3
"""Invoke exact copied PG1 components under one bounded mechanical rebase contract."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _contract(path: Path) -> tuple[dict, Path]:
    value = json.loads(path.read_text(encoding="utf-8")); body = value["contract"]
    return value, Path(body["root_rebase"])


def _source(root: Path, component: str) -> Path:
    return (
        root / ".pg1-fake-services/worker/opt/parallax/image/source"
        if component == "idle" else
        root / "opt/parallax/control-stage/source" if component == "installer" else
        root / "opt/parallax/control/source"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", required=True,
                        choices=("installer", "authority", "gateway", "deadman", "materializer", "idle"))
    parser.add_argument("--mechanical-contract", type=Path, required=True)
    parser.add_argument("--packet-sha256")
    parser.add_argument("--attempt-run-id")
    parser.add_argument("--maximum-seconds", type=int, default=120)
    args = parser.parse_args(argv)
    contract, root = _contract(args.mechanical_contract)
    source = _source(root, args.component)
    sys.path.insert(0, str(source)); os.chdir(source)
    capsule_path = root / "run/parallax/control-plane/pg1-execution-capsule.json"
    packet_path = root / "run/parallax/control-plane/pg1-future-launch-packet.json"
    capsule = json.loads(capsule_path.read_text(encoding="utf-8"))
    if args.component == "installer":
        from infra.vast.parallax import pg1_native_control_installer as module
        inputs = json.loads((root / "run/parallax/control-plane/pg1-future-launch-inputs.json").read_text())
        receipt = module.install_layout(
            capsule=capsule, inputs=inputs,
            source_root=root / "opt/parallax/control-stage/source",
            control_root=root / "opt/parallax/control/source",
            stage_bin_root=root / "opt/parallax/control-stage/bin",
            control_bin_root=root / "opt/parallax/control/bin",
            material_paths={
                "aws_config": root / "run/parallax/control-plane/aws/config",
                "aws_credentials": root / "run/parallax/control-plane/aws/credentials",
                "control_vast_key": root / "run/secrets/pg1-native-control-plane-vast-api-key",
                "ssh_private_key": root / "run/secrets/pg1-native-control-plane-ssh-private-key",
            }, receipt_path=root / "run/parallax/control-plane/pg1-control-layout-receipt.json",
            mechanical_contract=contract,
        )
        print(json.dumps(receipt, sort_keys=True)); return 0
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    if args.component == "authority":
        from infra.vast.parallax import pg1_native_launch_authority as module
        module.configure_mechanical(args.mechanical_contract)
        nonce = json.loads((root / ".pg1-fake-services/service.json").read_text())["one_shot_nonce"]
        print(json.dumps(module.issue(capsule, packet, one_shot_nonce=nonce), sort_keys=True)); return 0
    if args.component == "gateway":
        from infra.vast.parallax import pg1_native_launch_gateway as module
        module.configure_mechanical(args.mechanical_contract)
        print(json.dumps(module.launch(capsule, packet), sort_keys=True)); return 0
    if args.component == "deadman":
        from infra.vast.parallax import pg1_native_control_deadman as module
        module.configure_mechanical(args.mechanical_contract)
        transaction = root / "run/parallax/control-plane/pg1-worker-launch-transaction.json"
        print(json.dumps(module.run(capsule, transaction), sort_keys=True)); return 0
    if args.component == "materializer":
        from infra.vast.parallax import pg1_native_onstart_materializer as module
        module.configure_mechanical(args.mechanical_contract)
        return module.main([
            "--materialize", "--packet-sha256", str(args.packet_sha256),
            "--attempt-run-id", str(args.attempt_run_id),
            "--maximum-seconds", str(args.maximum_seconds),
        ])
    from infra.vast.parallax import pg1_native_idle_bootstrap as module
    module.configure_mechanical(args.mechanical_contract)
    return module.main([
        "--idle-prestart", "--packet-sha256", str(args.packet_sha256),
        "--attempt-run-id", str(args.attempt_run_id),
        "--maximum-seconds", str(args.maximum_seconds),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
