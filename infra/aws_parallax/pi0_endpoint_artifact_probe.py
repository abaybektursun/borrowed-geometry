"""Inspect the exact small pi0/LIBERO endpoint artifacts without installing them.

This probe is deliberately standard-library-only.  It reads one content-pinned
``hf-libero`` wheel and six tiny, revision-pinned control sidecars.  It never
extracts the wheel to disk, imports package code, installs a dependency, reads a
model weight, starts a simulator, or evaluates a research item.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import math
import re
import stat
import struct
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from email.parser import Parser
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Protocol


RUN_ID = "parallax-pi0-endpoint-artifact-p1b-v1"
CONTROL_REPO = "lerobot/pi0_libero_finetuned_v044"
CONTROL_REVISION = "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"
WHEEL_FILENAME = "hf_libero-0.1.4-py3-none-any.whl"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/2a/79/"
    "c286b894c051988d062241682834df915c945bcf51009ffdffbe5ecf69bf/"
    "hf_libero-0.1.4-py3-none-any.whl"
)
WHEEL_BYTES = 3_169_084
WHEEL_SHA256 = "207f76e2f28bff30f78132223d8592fe8f64b1f8fd90ce7024948ada0d7e2c27"
STATS_SHA256 = "a002c0df7f79c5b169c5a899ad151d4ea1bed246c7d82bd93ed1556558d517a9"
MAX_RESULT_BYTES = 8_000_000
REDIRECT_CODES = {301, 302, 303, 307, 308}
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


CONTROL_FILES: dict[str, dict[str, Any]] = {
    "control_config": {
        "path": "config.json",
        "bytes": 2_191,
        "digest_kind": "git_blob_sha1",
        "digest": "1e98aa6aed8ad06583d5c1cec3f31cf6d01c6845",
        "kind": "json",
        "body_class": "exact_small_control_JSON",
    },
    "postprocessor": {
        "path": "policy_postprocessor.json",
        "bytes": 660,
        "digest_kind": "git_blob_sha1",
        "digest": "0ec8146a07f9b92bc5a3c02e2d6b7d49ba6d26e8",
        "kind": "json",
        "body_class": "exact_small_control_JSON",
    },
    "postprocessor_stats": {
        "path": "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        "bytes": 7_668,
        "digest_kind": "sha256",
        "digest": STATS_SHA256,
        "kind": "safetensors",
        "body_class": "exact_small_control_safetensors",
    },
    "preprocessor": {
        "path": "policy_preprocessor.json",
        "bytes": 1_881,
        "digest_kind": "git_blob_sha1",
        "digest": "84bc897d7a2c6775b21fdd77ecfa951524e53eb7",
        "kind": "json",
        "body_class": "exact_small_control_JSON",
    },
    "preprocessor_stats": {
        "path": "policy_preprocessor_step_5_normalizer_processor.safetensors",
        "bytes": 7_668,
        "digest_kind": "sha256",
        "digest": STATS_SHA256,
        "kind": "safetensors",
        "body_class": "exact_small_control_safetensors",
    },
    "train_config": {
        "path": "train_config.json",
        "bytes": 5_629,
        "digest_kind": "git_blob_sha1",
        "digest": "51f369a6e2cac5c2a92c7694bd35d69b57441074",
        "kind": "json",
        "body_class": "exact_small_control_JSON",
    },
}


class ProbeError(RuntimeError):
    pass


class ResponseLike(Protocol):
    headers: Mapping[str, str]

    def getcode(self) -> int: ...

    def read(self, amount: int = -1) -> bytes: ...

    def close(self) -> None: ...


class OpenerLike(Protocol):
    def open(self, request: urllib.request.Request, timeout: int) -> ResponseLike: ...


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


def _git_blob_sha1(body: bytes) -> str:
    return hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()  # noqa: S324


def _artifact_digest(body: bytes, kind: str) -> str:
    if kind == "sha256":
        return hashlib.sha256(body).hexdigest()
    if kind == "git_blob_sha1":
        return _git_blob_sha1(body)
    raise ProbeError(f"unsupported artifact digest kind: {kind}")


def _safe_authority(url: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in {None, 443}
        or parsed.fragment
    ):
        raise ProbeError(f"unsafe URL authority: {url}")
    return parsed


def _control_url(path: str) -> str:
    quoted = "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))
    return f"https://huggingface.co/{CONTROL_REPO}/resolve/{CONTROL_REVISION}/{quoted}"


def expected_requests() -> list[dict[str, Any]]:
    rows = [
        {
            "id": "hf_libero_wheel",
            "url": WHEEL_URL,
            "bytes": WHEEL_BYTES,
            "digest_kind": "sha256",
            "digest": WHEEL_SHA256,
            "kind": "wheel",
            "body_class": "exact_python_distribution_wheel",
        }
    ]
    for artifact_id, row in CONTROL_FILES.items():
        rows.append({"id": artifact_id, "url": _control_url(row["path"]), **row})
    return rows


def validate_initial_url(url: str, row: Mapping[str, Any]) -> None:
    _safe_authority(url)
    if url != row.get("url"):
        raise ProbeError(f"request URL is not the exact frozen artifact URL: {url}")


def validate_redirect_url(url: str, row: Mapping[str, Any]) -> None:
    parsed = _safe_authority(url)
    host = parsed.hostname.lower()
    if row.get("id") == "hf_libero_wheel":
        if host != "files.pythonhosted.org" or not parsed.path.endswith(f"/{WHEEL_FILENAME}"):
            raise ProbeError(f"wheel redirect escaped the exact distribution host/path: {url}")
        return
    allowed_hf_host = host == "huggingface.co" and (
        parsed.path == urllib.parse.urlparse(str(row["url"])).path
        or parsed.path.startswith(f"/api/resolve-cache/models/{CONTROL_REPO}/")
    )
    allowed_cdn_host = (
        host.endswith(".hf.co")
        or host in {"cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co"}
    )
    if not (allowed_hf_host or allowed_cdn_host):
        raise ProbeError(f"control redirect escaped the Hugging Face content network: {url}")


@dataclass(frozen=True)
class FetchResult:
    request_url: str
    final_url: str
    status: int
    content_type: str
    body: bytes
    redirects: tuple[str, ...]
    artifact_id: str
    digest_kind: str
    digest: str
    body_class: str

    def manifest(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "request_url": self.request_url,
            "final_url": self.final_url,
            "http_status": self.status,
            "content_type": self.content_type,
            "bytes": len(self.body),
            "digest_kind": self.digest_kind,
            "digest": self.digest,
            "redirects": list(self.redirects),
            "body_class": self.body_class,
        }


class SafeFetcher:
    def __init__(
        self,
        *,
        total_byte_limit: int,
        max_redirects: int,
        max_requests: int,
        timeout_seconds: int,
        user_agent: str,
        opener: OpenerLike | None = None,
    ) -> None:
        if not WHEEL_BYTES < total_byte_limit <= 4_000_000:
            raise ProbeError("total byte limit is outside the P1b hard safety envelope")
        if not 0 <= max_redirects <= 3:
            raise ProbeError("redirect limit is outside the P1b hard safety envelope")
        if not 7 <= max_requests <= 24:
            raise ProbeError("request limit is outside the P1b hard safety envelope")
        if not 1 <= timeout_seconds <= 30:
            raise ProbeError("timeout is outside the P1b hard safety envelope")
        self.total_byte_limit = total_byte_limit
        self.max_redirects = max_redirects
        self.max_requests = max_requests
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self.opener = opener or urllib.request.build_opener(NoRedirect())
        self.total_bytes = 0
        self.request_count = 0
        self.manifest: list[dict[str, Any]] = []

    def _open(self, request: urllib.request.Request) -> ResponseLike:
        try:
            return self.opener.open(request, timeout=self.timeout_seconds)
        except urllib.error.HTTPError as exc:
            return exc

    def fetch(self, row: Mapping[str, Any]) -> FetchResult:
        url = str(row["url"])
        validate_initial_url(url, row)
        expected_bytes = int(row["bytes"])
        if not 1 <= expected_bytes <= WHEEL_BYTES:
            raise ProbeError("artifact byte bound is outside the P1b hard safety envelope")
        current = url
        redirects: list[str] = []
        while True:
            self.request_count += 1
            if self.request_count > self.max_requests:
                raise ProbeError("request-count budget exceeded")
            request = urllib.request.Request(
                current,
                method="GET",
                headers={
                    "Accept": "application/octet-stream,application/json;q=0.9,text/plain;q=0.8",
                    "User-Agent": self.user_agent,
                },
            )
            response = self._open(request)
            try:
                status_code = int(response.getcode())
                headers = {str(key).lower(): str(value) for key, value in response.headers.items()}
                if status_code in REDIRECT_CODES:
                    location = headers.get("location")
                    if not location:
                        raise ProbeError("redirect response has no Location")
                    if len(redirects) >= self.max_redirects:
                        raise ProbeError("redirect limit exceeded")
                    next_url = urllib.parse.urljoin(current, location)
                    validate_redirect_url(next_url, row)
                    redirects.append(next_url)
                    current = next_url
                    continue
                if status_code != 200:
                    raise ProbeError(f"artifact request failed with HTTP {status_code}: {current}")
                declared_text = headers.get("content-length")
                if declared_text is not None:
                    try:
                        declared = int(declared_text)
                    except ValueError as exc:
                        raise ProbeError("invalid Content-Length") from exc
                    if declared != expected_bytes:
                        raise ProbeError("declared artifact size differs from frozen identity")
                if self.total_bytes + expected_bytes > self.total_byte_limit:
                    raise ProbeError("declared artifact exceeds cumulative byte limit")
                body = response.read(expected_bytes + 1)
                if len(body) != expected_bytes:
                    raise ProbeError("artifact body size differs from frozen identity")
                digest = _artifact_digest(body, str(row["digest_kind"]))
                if digest != row.get("digest"):
                    raise ProbeError("artifact body digest differs from frozen identity")
                self.total_bytes += len(body)
                result = FetchResult(
                    request_url=url,
                    final_url=current,
                    status=status_code,
                    content_type=headers.get("content-type", "").split(";", 1)[0].lower(),
                    body=body,
                    redirects=tuple(redirects),
                    artifact_id=str(row["id"]),
                    digest_kind=str(row["digest_kind"]),
                    digest=digest,
                    body_class=str(row["body_class"]),
                )
                self.manifest.append(result.manifest())
                return result
            finally:
                response.close()


def _strict_json_bytes(body: bytes, label: str) -> Any:
    def pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
        packet: dict[str, Any] = {}
        for key, value in rows:
            if key in packet:
                raise ProbeError(f"duplicate JSON key in {label}: {key}")
            packet[key] = value
        return packet

    try:
        return json.loads(
            body.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ProbeError(f"non-finite JSON constant in {label}: {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProbeError(f"malformed {label} JSON") from exc


def _safe_member_name(name: str) -> None:
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or "\x00" in name
        or "//" in name
        or name.startswith("/")
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or re.match(r"^[A-Za-z]:", name)
    ):
        raise ProbeError(f"unsafe wheel member path: {name!r}")


def _record_digest(body: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(body).digest()).rstrip(b"=").decode("ascii")


def _target_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_target_name(node.value)}.{node.attr}"
    if isinstance(node, ast.Subscript):
        try:
            return f"{_target_name(node.value)}[{ast.unparse(node.slice)}]"
        except Exception:  # pragma: no cover - defensive AST rendering only
            return "subscript"
    return type(node).__name__


class _AssignmentVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scope: list[str] = []
        self.rows: list[dict[str, Any]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _record(self, targets: list[ast.expr], value: ast.expr, line: int) -> None:
        expression = ast.unparse(value)
        row: dict[str, Any] = {
            "scope": ".".join(self.scope) or "<module>",
            "targets": [_target_name(target) for target in targets],
            "line": line,
            "expression": expression[:20_000],
            "expression_truncated": len(expression) > 20_000,
        }
        try:
            literal = ast.literal_eval(value)
            encoded = json.dumps(literal, sort_keys=True, default=str)
            if len(encoded) <= 100_000:
                row["literal"] = literal
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            pass
        self.rows.append(row)

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        self._record(list(node.targets), node.value, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
        if node.value is not None:
            self._record([node.target], node.value, node.lineno)
        self.generic_visit(node)


def _python_evidence(text: str) -> dict[str, Any]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise ProbeError("wheel contains syntactically invalid benchmark Python") from exc
    visitor = _AssignmentVisitor()
    visitor.visit(tree)
    suite_lines = []
    for index, line in enumerate(text.splitlines(), 1):
        lowered = line.lower()
        if any(token in lowered for token in ("libero_object", "libero_spatial", "libero_goal", "libero_10", "bddl")):
            suite_lines.append({"line": index, "text": line.strip()[:500]})
    return {"assignments": visitor.rows, "suite_or_bddl_lines": suite_lines[:500]}


SUITE_FOLDERS = {
    "object": "libero_object",
    "spatial": "libero_spatial",
    "goal": "libero_goal",
    "long": "libero_10",
}


def _find_suite_literals(source_rows: list[dict[str, Any]]) -> dict[str, Any]:
    evidence: dict[str, list[dict[str, Any]]] = {suite: [] for suite in SUITE_FOLDERS}
    folder_to_suite = {folder: suite for suite, folder in SUITE_FOLDERS.items()}
    for source in source_rows:
        for assignment in source["analysis"]["assignments"]:
            literal = assignment.get("literal")
            if not isinstance(literal, dict):
                continue
            for key, value in literal.items():
                suite = folder_to_suite.get(str(key).lower())
                if suite is None or not isinstance(value, (list, tuple)) or not value:
                    continue
                evidence[suite].append(
                    {
                        "path": source["path"],
                        "scope": assignment["scope"],
                        "targets": assignment["targets"],
                        "line": assignment["line"],
                        "ordered_values": value,
                    }
                )
    return {
        "suite_order": list(SUITE_FOLDERS),
        "literal_order_evidence_by_suite": evidence,
        "all_four_runtime_suite_orders_proven": all(evidence.values()),
        "proof_rule": "exact_nonempty_literal_sequence_keyed_by_each_runtime_suite_name",
    }


def _bddl_summary(path: str, body: bytes, member_index: int) -> dict[str, Any]:
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProbeError(f"BDDL member is not UTF-8: {path}") from exc
    language = re.search(r"\(:language\s+(.+?)\)", text, flags=re.IGNORECASE | re.DOTALL)
    problem = re.search(r"\(define\s+\(problem\s+([^\s\)]+)", text, flags=re.IGNORECASE)
    return {
        "path": path,
        "wheel_member_index": member_index,
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "problem": problem.group(1) if problem else None,
        "language": " ".join(language.group(1).split()) if language else None,
    }


def inspect_wheel(body: bytes, limits: Mapping[str, Any]) -> dict[str, Any]:
    if len(body) != WHEEL_BYTES or hashlib.sha256(body).hexdigest() != WHEEL_SHA256:
        raise ProbeError("wheel identity changed before inspection")
    expected_limits = {
        "max_members": 10_000,
        "max_member_uncompressed_bytes": 16_000_000,
        "max_total_uncompressed_bytes": 96_000_000,
        "max_compression_ratio": 250.0,
        "max_benchmark_source_bytes": 2_000_000,
        "allowed_compression_methods": [0, 8],
    }
    if dict(limits) != expected_limits:
        raise ProbeError("wheel inspection limits changed")
    try:
        archive = zipfile.ZipFile(io.BytesIO(body))
    except zipfile.BadZipFile as exc:
        raise ProbeError("exact wheel is not a valid ZIP archive") from exc
    with archive:
        members = archive.infolist()
        if not 1 <= len(members) <= limits["max_members"]:
            raise ProbeError("wheel member count is outside the frozen bound")
        if len({row.filename for row in members}) != len(members):
            raise ProbeError("wheel contains duplicate member paths")
        total_uncompressed = 0
        inventory = []
        bodies: dict[str, bytes] = {}
        benchmark_source_total = 0
        benchmark_sources = []
        bddl_by_suite: dict[str, list[dict[str, Any]]] = {suite: [] for suite in SUITE_FOLDERS}
        for member_index, info in enumerate(members):
            _safe_member_name(info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ProbeError("wheel contains a symbolic link")
            if info.flag_bits & 0x1:
                raise ProbeError("wheel contains an encrypted member")
            if info.compress_type not in limits["allowed_compression_methods"]:
                raise ProbeError("wheel compression method is outside the frozen allowlist")
            if info.file_size < 0 or info.file_size > limits["max_member_uncompressed_bytes"]:
                raise ProbeError("wheel member exceeds the uncompressed byte bound")
            total_uncompressed += info.file_size
            if total_uncompressed > limits["max_total_uncompressed_bytes"]:
                raise ProbeError("wheel exceeds the cumulative uncompressed byte bound")
            if info.file_size and info.compress_size == 0:
                raise ProbeError("wheel member has an infinite compression ratio")
            ratio = info.file_size / max(info.compress_size, 1)
            if ratio > limits["max_compression_ratio"]:
                raise ProbeError("wheel member exceeds the compression-ratio bound")
            try:
                member_body = archive.read(info)
            except (zipfile.BadZipFile, RuntimeError) as exc:
                raise ProbeError("wheel member failed bounded in-memory read") from exc
            if len(member_body) != info.file_size:
                raise ProbeError("wheel member uncompressed size changed during read")
            bodies[info.filename] = member_body
            member_sha = hashlib.sha256(member_body).hexdigest()
            inventory.append(
                {
                    "path": info.filename,
                    "member_index": member_index,
                    "bytes": info.file_size,
                    "compressed_bytes": info.compress_size,
                    "compression_method": info.compress_type,
                    "sha256": member_sha,
                }
            )
            normalized = info.filename.lower()
            if "/libero/benchmark/" in normalized and normalized.endswith(".py"):
                benchmark_source_total += len(member_body)
                if benchmark_source_total > limits["max_benchmark_source_bytes"]:
                    raise ProbeError("benchmark source surface exceeds the frozen bound")
                try:
                    text = member_body.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ProbeError("benchmark source is not UTF-8") from exc
                benchmark_sources.append(
                    {
                        "path": info.filename,
                        "bytes": len(member_body),
                        "sha256": member_sha,
                        "text": text,
                        "analysis": _python_evidence(text),
                    }
                )
            for suite, folder in SUITE_FOLDERS.items():
                if f"/bddl_files/{folder}/" in normalized and normalized.endswith(".bddl"):
                    bddl_by_suite[suite].append(_bddl_summary(info.filename, member_body, member_index))

        metadata_paths = [name for name in bodies if name.endswith(".dist-info/METADATA")]
        wheel_paths = [name for name in bodies if name.endswith(".dist-info/WHEEL")]
        record_paths = [name for name in bodies if name.endswith(".dist-info/RECORD")]
        if len(metadata_paths) != 1 or len(wheel_paths) != 1 or len(record_paths) != 1:
            raise ProbeError("wheel dist-info control files are not unique")
        try:
            metadata = Parser().parsestr(bodies[metadata_paths[0]].decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ProbeError("wheel METADATA is not UTF-8") from exc
        if metadata.get("Name", "").lower().replace("_", "-") != "hf-libero":
            raise ProbeError("wheel project name differs from frozen identity")
        if metadata.get("Version") != "0.1.4":
            raise ProbeError("wheel version differs from frozen identity")

        try:
            record_rows = list(csv.reader(io.StringIO(bodies[record_paths[0]].decode("utf-8"))))
        except UnicodeDecodeError as exc:
            raise ProbeError("wheel RECORD is not UTF-8") from exc
        record_map: dict[str, tuple[str, str]] = {}
        for row in record_rows:
            if len(row) != 3 or row[0] in record_map:
                raise ProbeError("wheel RECORD is malformed or duplicated")
            _safe_member_name(row[0])
            record_map[row[0]] = (row[1], row[2])
        if set(record_map) != set(bodies):
            raise ProbeError("wheel RECORD does not exactly cover archive members")
        for name, member_body in bodies.items():
            digest_text, size_text = record_map[name]
            if name == record_paths[0]:
                if digest_text or size_text:
                    raise ProbeError("wheel RECORD self-entry must be unhashed")
                continue
            if digest_text != f"sha256={_record_digest(member_body)}" or size_text != str(len(member_body)):
                raise ProbeError(f"wheel RECORD identity mismatch: {name}")

        task_order = _find_suite_literals(benchmark_sources)
        for rows in bddl_by_suite.values():
            rows.sort(key=lambda row: row["wheel_member_index"])
        return {
            "filename": WHEEL_FILENAME,
            "bytes": len(body),
            "sha256": WHEEL_SHA256,
            "project_name": metadata.get("Name"),
            "version": metadata.get("Version"),
            "requires_dist": metadata.get_all("Requires-Dist") or [],
            "wheel_headers": dict(Parser().parsestr(bodies[wheel_paths[0]].decode("utf-8")).items()),
            "member_count": len(members),
            "total_uncompressed_bytes": total_uncompressed,
            "record_exact_coverage": True,
            "inventory": inventory,
            "benchmark_sources": benchmark_sources,
            "bddl_by_suite_in_wheel_member_order": bddl_by_suite,
            "bddl_counts_by_suite": {suite: len(rows) for suite, rows in bddl_by_suite.items()},
            "runtime_task_order_evidence": task_order,
            "execution": {
                "installed": False,
                "imported": False,
                "extracted_to_disk": False,
                "simulator_started": False,
            },
        }


DTYPE_WIDTH = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
}


def _decode_tensor_values(dtype: str, body: bytes) -> list[Any]:
    formats = {
        "I8": "b",
        "U8": "B",
        "I16": "h",
        "U16": "H",
        "I32": "i",
        "U32": "I",
        "I64": "q",
        "U64": "Q",
        "F16": "e",
        "F32": "f",
        "F64": "d",
    }
    if dtype == "BOOL":
        if any(value not in {0, 1} for value in body):
            raise ProbeError("safetensors BOOL payload contains a non-boolean byte")
        return [bool(value) for value in body]
    if dtype == "BF16":
        values = []
        for (bits,) in struct.iter_unpack("<H", body):
            values.append(struct.unpack("<f", struct.pack("<I", bits << 16))[0])
        return values
    code = formats[dtype]
    return [row[0] for row in struct.iter_unpack(f"<{code}", body)]


def inspect_safetensors(body: bytes) -> dict[str, Any]:
    if len(body) < 10:
        raise ProbeError("safetensors sidecar is too short")
    header_bytes = struct.unpack("<Q", body[:8])[0]
    if not 2 <= header_bytes <= min(1_000_000, len(body) - 8):
        raise ProbeError("safetensors header length is outside the bound")
    header = _strict_json_bytes(body[8 : 8 + header_bytes], "safetensors header")
    if not isinstance(header, dict):
        raise ProbeError("safetensors header is not an object")
    data = body[8 + header_bytes :]
    tensors = []
    intervals = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            if not isinstance(descriptor, dict) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in descriptor.items()
            ):
                raise ProbeError("safetensors metadata is malformed")
            continue
        if not isinstance(name, str) or not isinstance(descriptor, dict):
            raise ProbeError("safetensors tensor descriptor is malformed")
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        if dtype not in DTYPE_WIDTH:
            raise ProbeError(f"unsupported safetensors dtype: {dtype}")
        if (
            not isinstance(shape, list)
            or len(shape) > 16
            or not all(isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(offset, int) and not isinstance(offset, bool) for offset in offsets)
        ):
            raise ProbeError("safetensors tensor shape/offset descriptor is malformed")
        start, end = offsets
        count = math.prod(shape)
        expected_bytes = count * DTYPE_WIDTH[dtype]
        if not 0 <= start <= end <= len(data) or end - start != expected_bytes:
            raise ProbeError("safetensors tensor byte range disagrees with dtype/shape")
        if count > 1_000_000:
            raise ProbeError("safetensors tensor exceeds the element bound")
        values = _decode_tensor_values(dtype, data[start:end])
        if any(isinstance(value, float) and not math.isfinite(value) for value in values):
            raise ProbeError("safetensors sidecar contains a non-finite value")
        intervals.append((start, end, name))
        tensors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "data_offsets": offsets,
                "values_flat": values,
            }
        )
    intervals.sort()
    cursor = 0
    for start, end, _ in intervals:
        if start != cursor:
            raise ProbeError("safetensors data ranges overlap or leave unaccounted bytes")
        cursor = end
    if cursor != len(data):
        raise ProbeError("safetensors payload has unaccounted trailing bytes")
    return {
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "metadata": header.get("__metadata__", {}),
        "tensor_count": len(tensors),
        "tensors": tensors,
    }


def validate_spec(spec: Mapping[str, Any]) -> None:
    if (
        spec.get("schema_version") != 1
        or spec.get("status") != "FROZEN_P1B_ARTIFACT_INSPECTION_NO_PAID_AUTHORITY"
        or spec.get("run_id") != RUN_ID
        or spec.get("scope") != "pi0_LIBERO_exact_wheel_and_small_control_sidecars"
    ):
        raise ProbeError("P1b identity changed")
    network = spec.get("network")
    if not isinstance(network, dict):
        raise ProbeError("P1b network contract is absent")
    if network.get("requests") != expected_requests():
        raise ProbeError("P1b exact artifact request set changed")
    if network.get("forbidden_body_classes") != [
        "model_weights",
        "base_or_control_model_checkpoints",
        "datasets",
        "simulator_distributions_or_assets_outside_the_exact_wheel",
        "containers",
        "archives_other_than_the_exact_wheel",
    ]:
        raise ProbeError("P1b forbidden-body contract changed")
    if network.get("total_byte_limit") != 3_500_000:
        raise ProbeError("P1b cumulative byte ceiling changed")
    if spec.get("wheel_inspection_limits") != {
        "max_members": 10_000,
        "max_member_uncompressed_bytes": 16_000_000,
        "max_total_uncompressed_bytes": 96_000_000,
        "max_compression_ratio": 250.0,
        "max_benchmark_source_bytes": 2_000_000,
        "allowed_compression_methods": [0, 8],
    }:
        raise ProbeError("P1b wheel inspection limits changed")
    if spec.get("authorizations") != {
        "paid_action": False,
        "AWS_CPU_create": False,
        "Vast_create": False,
        "H100": False,
        "exact_wheel_body_read": False,
        "exact_small_control_sidecar_body_read": False,
        "model_or_checkpoint_body_read": False,
        "dataset_read": False,
        "package_install_or_import": False,
        "simulator_start": False,
        "model_load": False,
        "training": False,
        "rollout": False,
        "confirmation_items_read": False,
        "automatic_retry": False,
    }:
        raise ProbeError("P1b spec must not authorize execution or science")


def run_probe(spec: Mapping[str, Any], *, opener: OpenerLike | None = None) -> dict[str, Any]:
    validate_spec(spec)
    network = spec["network"]
    fetcher = SafeFetcher(
        total_byte_limit=network["total_byte_limit"],
        max_redirects=network["max_redirects"],
        max_requests=network["max_requests"],
        timeout_seconds=network["timeout_seconds"],
        user_agent=network["user_agent"],
        opener=opener,
    )
    fetched = {row["id"]: fetcher.fetch(row) for row in network["requests"]}
    wheel = inspect_wheel(fetched["hf_libero_wheel"].body, spec["wheel_inspection_limits"])
    control_json = {
        artifact_id: _strict_json_bytes(fetched[artifact_id].body, artifact_id)
        for artifact_id in ("control_config", "preprocessor", "postprocessor", "train_config")
    }
    pre_stats = inspect_safetensors(fetched["preprocessor_stats"].body)
    post_stats = inspect_safetensors(fetched["postprocessor_stats"].body)
    pre_text = json.dumps(control_json["preprocessor"], sort_keys=True)
    post_text = json.dumps(control_json["postprocessor"], sort_keys=True)
    pre_reference = CONTROL_FILES["preprocessor_stats"]["path"] in pre_text
    post_reference = CONTROL_FILES["postprocessor_stats"]["path"] in post_text
    unresolved = []
    if not wheel["runtime_task_order_evidence"]["all_four_runtime_suite_orders_proven"]:
        unresolved.append("exact_runtime_task_ID_order_not_proven_by_literal_suite_maps")
    if not pre_reference:
        unresolved.append("preprocessor_JSON_does_not_name_the_exact_normalizer_sidecar")
    if not post_reference:
        unresolved.append("postprocessor_JSON_does_not_name_the_exact_unnormalizer_sidecar")
    if pre_stats != post_stats:
        unresolved.append("preprocessor_and_postprocessor_stats_are_not_byte_semantically_identical")
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_P1B_ARTIFACT_INSPECTION_COMPLETE",
        "run_id": RUN_ID,
        "scope": spec["scope"],
        "hf_libero_wheel": wheel,
        "robot_control": {
            "repo": CONTROL_REPO,
            "revision": CONTROL_REVISION,
            "JSON": control_json,
            "preprocessor_stats": pre_stats,
            "postprocessor_stats": post_stats,
            "preprocessor_names_exact_stats_sidecar": pre_reference,
            "postprocessor_names_exact_stats_sidecar": post_reference,
            "paired_stats_exactly_equal": pre_stats == post_stats,
        },
        "network": {
            "request_count": fetcher.request_count,
            "total_bytes": fetcher.total_bytes,
            "total_byte_limit": fetcher.total_byte_limit,
            "manifest": fetcher.manifest,
            "authentication_used": False,
            "python_distribution_wheel_bodies_read": 1,
            "small_control_JSON_bodies_read": 4,
            "small_control_safetensors_bodies_read": 2,
            "model_weight_or_checkpoint_bodies_read": 0,
            "dataset_bodies_read": 0,
            "container_bodies_read": 0,
        },
        "execution": {
            "package_installs": 0,
            "package_imports": 0,
            "wheel_disk_extractions": 0,
            "simulator_starts": 0,
            "model_loads": 0,
            "GPU_operations": 0,
            "rollouts": 0,
            "confirmation_items_read": 0,
        },
        "unresolved_fields": sorted(unresolved),
        "P2_licensed": False,
        "science_claim": None,
        "automatic_retry": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ProbeError(f"refusing to overwrite output: {args.output}")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    packet = run_probe(spec)
    encoded = (json.dumps(packet, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if len(encoded) > MAX_RESULT_BYTES:
        raise ProbeError("P1b result exceeds the frozen small-result byte bound")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
