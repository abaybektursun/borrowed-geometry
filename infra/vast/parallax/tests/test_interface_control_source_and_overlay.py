from __future__ import annotations

from pathlib import Path

from infra.vast.parallax import interface_control_overlay_stage as stage
from infra.vast.parallax import interface_control_source_gate as source_gate


ROOT = Path(__file__).resolve().parents[4]


def test_source_gate_binds_pg2_first_s3_only_no_confirmation() -> None:
    result = source_gate.validate_local(ROOT)
    assert result == {
        "status": "GREEN_EXACT_PG2_INTERFACE_CONTROL_SOURCE",
        "run_id": "parallax-pg2-interface-control-s3-v2",
        "lineage": "pg2",
        "role": "supporting_boundary_first",
        "verified_artifacts": 21,
        "overlay_objects": 7,
        "confirmation_items_read": 0,
        "paid_authorization": False,
        "durable_provider": "amazon_s3",
        "vast_persistent_storage": "FORBIDDEN",
    }


def test_overlay_inventory_is_seven_tiny_text_objects() -> None:
    source_gate.validate_local(ROOT)
    rows = [stage._object(ROOT, Path(path)) for path in sorted(stage.OVERLAY_IDENTITIES)]
    assert len(rows) == len({row["key"] for row in rows}) == 7
    assert sum(int(row["bytes"]) for row in rows) < 256 * 1024
    assert {str(row["path"]): str(row["sha256"]) for row in rows} == stage.OVERLAY_IDENTITIES
