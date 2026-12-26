"""Zero-long-lived-credential S3 presigned URL bridge and secret redaction."""
from __future__ import annotations

import os
import pathlib
import re
from typing import Iterable

from infra.colab.config import (
    AWS_PROFILE,
    AWS_REGION,
    S3_BUCKET,
    SSM_HF_TOKEN_PARAM,
)

# Artifacts streamed from the Colab VM via presigned S3 PUT URLs.
JOB_ARTIFACT_NAMES: tuple[str, ...] = (
    "STATUS",
    "heartbeat.jsonl",
    "dmon.log",
    "job.log",
    "run.json",
    "out.tar.gz",
)

# Presigned URL query strings containing AWS signatures or access keys.
_PRESIGNED_QUERY_RE = re.compile(
    r"(https?://[^\s'\"<>?]+)\?([^\s'\"<>]*(?:AWSAccessKeyId|X-Amz-Algorithm|X-Amz-Signature|X-Amz-Credential|Signature=)[^\s'\"<>]*)",
    re.IGNORECASE,
)
# Hugging Face access tokens (hf_...).
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
# Inline HF_TOKEN=<value> assignments.
_HF_ENV_RE = re.compile(r"(HF_TOKEN\s*=\s*)([^\s'\"`]+)")


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Strip secret tokens and presigned URL query strings from log or stdout text."""
    if not text:
        return text
    out = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[REDACTED]")
    out = _PRESIGNED_QUERY_RE.sub(r"\1?[REDACTED_QUERY]", out)
    out = _HF_ENV_RE.sub(r"\1[REDACTED]", out)
    out = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", out)
    return out


class S3Bridge:
    """Laptop-side S3 + SSM bridge using explicit AWS profile `fuelos` and region `us-east-1`.

    Colab VMs never receive AWS IAM credentials. Instead, the laptop generates short-lived
    presigned PUT URLs scoped to a single job prefix and optional presigned GET URLs.
    """

    def __init__(
        self,
        profile: str = AWS_PROFILE,
        region: str = AWS_REGION,
        bucket: str = S3_BUCKET,
        *,
        s3_client=None,
        ssm_client=None,
    ):
        self.profile = profile
        self.region = region
        self.bucket = bucket
        self._s3 = s3_client
        self._ssm = ssm_client

    def _session(self):
        import boto3  # Imported lazily so --no-s3 works without boto3.

        return boto3.Session(profile_name=self.profile, region_name=self.region)

    @property
    def s3(self):
        if self._s3 is None:
            from botocore.config import Config

            self._s3 = self._session().client("s3", config=Config(signature_version="s3v4"))
        return self._s3

    @property
    def ssm(self):
        if self._ssm is None:
            self._ssm = self._session().client("ssm")
        return self._ssm

    def presign_put(self, key: str, expires_s: int = 14400) -> str:
        """Generate a presigned S3 PUT URL for `key`."""
        if expires_s <= 0:
            raise ValueError(f"expires_s must be > 0, got {expires_s}")
        return self.s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key.lstrip("/")},
            ExpiresIn=int(expires_s),
        )

    def presign_get(self, key: str, expires_s: int = 14400) -> str:
        """Generate a presigned S3 GET URL for `key`."""
        if expires_s <= 0:
            raise ValueError(f"expires_s must be > 0, got {expires_s}")
        return self.s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key.lstrip("/")},
            ExpiresIn=int(expires_s),
        )

    def presign_job_uploads(self, s3_prefix: str, expires_s: int = 14400) -> dict[str, str]:
        """Generate presigned PUT URLs for all standard job artifacts under `s3_prefix`."""
        clean_prefix = s3_prefix.strip("/")
        if not clean_prefix:
            raise ValueError("s3_prefix must be non-empty.")
        return {
            name: self.presign_put(f"{clean_prefix}/{name}", expires_s=expires_s)
            for name in JOB_ARTIFACT_NAMES
        }

    def upload_bytes(self, key: str, data: bytes) -> str:
        clean_key = key.lstrip("/")
        self.s3.put_object(Bucket=self.bucket, Key=clean_key, Body=data)
        return f"s3://{self.bucket}/{clean_key}"

    def upload_file(self, local_path: str | pathlib.Path, key: str) -> str:
        p = pathlib.Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {p}")
        clean_key = key.lstrip("/")
        self.s3.upload_file(str(p), self.bucket, clean_key)
        return f"s3://{self.bucket}/{clean_key}"

    def download_text(self, key: str) -> str | None:
        """Return object body decoded as UTF-8, or None only if the key does not exist."""
        clean_key = key.lstrip("/")
        try:
            resp = self.s3.get_object(Bucket=self.bucket, Key=clean_key)
        except Exception as exc:
            response = getattr(exc, "response", None)
            code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        return resp["Body"].read().decode("utf-8", errors="replace")

    def download_file(self, key: str, local_path: str | pathlib.Path) -> pathlib.Path:
        clean_key = key.lstrip("/")
        p = pathlib.Path(local_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, clean_key, str(p))
        return p

    def fetch_hf_token(self, *, env: dict[str, str] | None = None) -> str:
        """Read HF_TOKEN from local environment or AWS SSM `/pg-lineage/hf-token`.

        Fails loudly if neither yields a non-empty token. Never prints the token.
        """
        source = os.environ if env is None else env
        local_val = source.get("HF_TOKEN", "").strip()
        if local_val:
            return local_val
        resp = self.ssm.get_parameter(Name=SSM_HF_TOKEN_PARAM, WithDecryption=True)
        val = str(resp["Parameter"]["Value"]).strip()
        if not val:
            raise RuntimeError(f"SSM parameter {SSM_HF_TOKEN_PARAM} returned an empty HF_TOKEN.")
        return val
