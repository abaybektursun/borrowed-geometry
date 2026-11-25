"""Tests for storage.py (presigned URLs, secret redaction) and liveness.py (JSONL, CU math, orphans)."""
from __future__ import annotations

import json

import pytest

from infra.colab.driver import LiveSession
from infra.colab.liveness import (
    classify_heartbeats,
    compute_cu_spend,
    find_orphans,
    parse_dmon,
    parse_jsonl,
    runway_table,
)
from infra.colab.storage import JOB_ARTIFACT_NAMES, S3Bridge, redact_secrets


class _FakeS3Client:
    def __init__(self):
        self.presigned_calls: list[tuple[str, dict, int]] = []
        self.objects: dict[str, bytes] = {}

    def generate_presigned_url(self, client_method, Params, ExpiresIn):
        self.presigned_calls.append((client_method, dict(Params), ExpiresIn))
        return (
            f"https://{Params['Bucket']}.s3.us-east-1.amazonaws.com/{Params['Key']}"
            f"?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAEXAMPLE&X-Amz-Signature=deadbeef1234"
        )

    def put_object(self, Bucket, Key, Body):
        self.objects[Key] = Body

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            err = RuntimeError("NoSuchKey")
            err.response = {"Error": {"Code": "NoSuchKey"}}
            raise err

        class _Body:
            def __init__(self, b):
                self._b = b

            def read(self):
                return self._b

        return {"Body": _Body(self.objects[Key])}


class _FakeSSMClient:
    def __init__(self, value: str):
        self.value = value
        self.requested: list[tuple[str, bool]] = []

    def get_parameter(self, Name, WithDecryption):
        self.requested.append((Name, WithDecryption))
        return {"Parameter": {"Value": self.value}}


class TestStorageAndSecretRedaction:
    def test_presign_job_uploads_covers_all_standard_artifacts(self):
        fake_s3 = _FakeS3Client()
        bridge = S3Bridge(s3_client=fake_s3)
        urls = bridge.presign_job_uploads("results/colab/cb-123", expires_s=7200)
        assert set(urls.keys()) == set(JOB_ARTIFACT_NAMES)
        assert all("X-Amz-Signature=deadbeef1234" in u for u in urls.values())
        assert fake_s3.presigned_calls[0][0] == "put_object"
        assert fake_s3.presigned_calls[0][1]["Bucket"] == "pg-lineage-769063704696"

    def test_redact_secrets_strips_hf_token_and_presigned_queries(self):
        tok = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz"
        url = (
            "https://pg-lineage-769063704696.s3.us-east-1.amazonaws.com/results/colab/j1/STATUS"
            "?AWSAccessKeyId=AKIAIOSFODNN7EXAMPLE&Signature=abc%2Bdef&Expires=1890000000"
        )
        url_v4 = (
            "https://pg-lineage-769063704696.s3.us-east-1.amazonaws.com/results/colab/j1/job.log"
            "?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=9988776655"
        )
        raw = f"Uploading with HF_TOKEN={tok} and token {tok} to {url} and {url_v4}"
        clean = redact_secrets(raw, secrets=[tok, url, url_v4])
        assert tok not in clean
        assert "AKIAIOSFODNN7EXAMPLE" not in clean
        assert "9988776655" not in clean
        assert "abc%2Bdef" not in clean

        # Also test pattern-based redaction even when secrets=() is empty!
        clean_pattern = redact_secrets(raw)
        assert tok not in clean_pattern
        assert "AKIAIOSFODNN7EXAMPLE" not in clean_pattern
        assert "9988776655" not in clean_pattern
        assert "results/colab/j1/STATUS?[REDACTED_QUERY]" in clean_pattern

    def test_fetch_hf_token_prefers_env_then_ssm_and_fails_loud_if_empty(self):
        ssm = _FakeSSMClient("hf_FromSSM1234567890")
        bridge = S3Bridge(s3_client=_FakeS3Client(), ssm_client=ssm)
        assert bridge.fetch_hf_token(env={"HF_TOKEN": "hf_FromEnv1234567890"}) == "hf_FromEnv1234567890"
        assert ssm.requested == []

        assert bridge.fetch_hf_token(env={}) == "hf_FromSSM1234567890"
        assert ssm.requested == [("/pg-lineage/hf-token", True)]

        empty_bridge = S3Bridge(s3_client=_FakeS3Client(), ssm_client=_FakeSSMClient("   "))
        with pytest.raises(RuntimeError, match="empty HF_TOKEN"):
            empty_bridge.fetch_hf_token(env={})


class TestJsonlAndLiveness:
    def test_parse_jsonl_preserves_unicode_u2028_and_u2029_separators(self):
        """Proves parse_jsonl NEVER uses .splitlines(), which would split on U+2028/U+2029."""
        rec1 = {"utc": "2026-11-24T00:00:00Z", "msg": "line\u2028break\u2029inside"}
        rec2 = {"utc": "2026-11-24T00:00:30Z", "msg": "second\u0085record"}
        raw = json.dumps(rec1, ensure_ascii=False) + "\n" + json.dumps(rec2, ensure_ascii=False) + "\n"

        # Confirm the naive .splitlines() bug would indeed corrupt this exact input.
        assert len(raw.splitlines()) > 2

        parsed = parse_jsonl(raw)
        assert parsed == [rec1, rec2]

    def test_classify_heartbeats_states_and_guards(self):
        def hb(utc, cpu=0, rx=0, rb=0, wb=0, gpu=0.0, pid="42", log=100):
            return {
                "utc": utc,
                "pid": pid,
                "cpu_seconds": cpu,
                "net_rx_bytes": rx,
                "read_bytes": rb,
                "write_bytes": wb,
                "gpu_util_pct": gpu,
                "rss_kb": 4096,
                "log_bytes": log,
            }

        assert classify_heartbeats([])["state"] == "UNKNOWN"
        assert classify_heartbeats([hb("T0")])["state"] == "UNKNOWN"
        assert classify_heartbeats([hb("T0", pid="none"), hb("T1", pid="none")])["state"] == "UNKNOWN"
        assert classify_heartbeats([hb("T0", cpu=10), hb("T1", cpu=15)])["state"] == "COMPUTING"
        assert classify_heartbeats([hb("T0", gpu=0), hb("T1", gpu=87.0)])["state"] == "COMPUTING"
        assert classify_heartbeats([hb("T0", rx=10), hb("T1", rx=5000)])["state"] == "DOWNLOADING"
        assert classify_heartbeats([hb("T0", wb=10), hb("T1", wb=99)])["state"] == "IO"
        assert classify_heartbeats([hb("T0", cpu=5, rx=5, rb=5, wb=5), hb("T1", cpu=5, rx=5, rb=5, wb=5)])["state"] == "NO-PROGRESS"

        dmon = parse_dmon("2026-11-24T00:00:30Z, 92.0, 41000.0, 81920.0\n")
        assert classify_heartbeats([hb("T0"), hb("T1")], dmon_rows=dmon)["state"] == "COMPUTING"

    def test_cu_spend_runway_and_orphans(self):
        spend = compute_cu_spend(3054.77, 3047.77, 3600.0)
        assert spend["cu_spent"] == 7.0
        assert spend["effective_cu_per_hr"] == 7.0
        assert spend["estimated_usd"] == 0.7

        table = runway_table(900.0, fifo_days=90)
        by_accel = {row["accelerator"]: row for row in table}
        assert by_accel["L4"]["hours_remaining"] == 450.0
        assert by_accel["L4"]["daily_hours_fifo"] == 5.0

        live = [
            LiveSession("cb-tracked", "A100", "HIGHMEM", "RUNNING", False, ""),
            LiveSession("cb-untracked", "L4", "STANDARD", "RUNNING", False, ""),
            LiveSession("m-s-orphan", "G4", "STANDARD", "ORPHAN", True, ""),
        ]
        orphans = find_orphans(live, tracked_names={"cb-tracked"})
        assert [o.name for o in orphans] == ["cb-untracked", "m-s-orphan"]
