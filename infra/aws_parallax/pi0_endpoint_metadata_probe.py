"""Bounded, metadata-only discovery for the PARALLAX pi0 endpoint gate.

This program is intentionally standard-library-only.  It retrieves a small, explicit
set of public metadata and source files, never model blobs, packages, datasets, or a
simulator.  The production invocation runs on a disposable AWS CPU worker; tests use
an injected opener and make no network requests.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol


RUN_ID = "parallax-pi0-endpoint-metadata-p1-v1"
LEROBOT_COMMIT = "3f2179f3b69708b6ad009b2e7685dd9d05269ee1"
REDIRECT_CODES = {301, 302, 303, 307, 308}
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
VERSION = re.compile(r"^0\.1\.(\d+)$")
CANONICAL_CONTROL = re.compile(r"^lerobot/pi0_libero_finetuned(?:_v[0-9]+)?$")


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


@dataclass(frozen=True)
class FetchResult:
    request_url: str
    final_url: str
    status: int
    content_type: str
    body: bytes
    redirects: tuple[str, ...]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.body).hexdigest()

    def manifest(self) -> dict[str, Any]:
        return {
            "request_url": self.request_url,
            "final_url": self.final_url,
            "http_status": self.status,
            "content_type": self.content_type,
            "bytes": len(self.body),
            "sha256": self.sha256,
            "redirects": list(self.redirects),
            "body_class": "small_metadata_or_source_text",
        }


def _query_pairs(parsed: urllib.parse.ParseResult) -> list[tuple[str, str]]:
    return urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)


def validate_fetch_url(url: str) -> None:
    """Reject everything outside the frozen metadata/source surface."""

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
    host = parsed.hostname.lower()
    path = parsed.path
    query = _query_pairs(parsed)

    if host == "huggingface.co":
        if not re.fullmatch(r"/api/models/lerobot/pi0_libero_finetuned(?:_v[0-9]+)?", path):
            raise ProbeError(f"Hugging Face URL is not the frozen model API: {url}")
        if query != [("blobs", "true")]:
            raise ProbeError(f"Hugging Face API query changed: {url}")
        return

    if host == "pypi.org":
        if path != "/pypi/hf-libero/json" or query:
            raise ProbeError(f"PyPI URL is not the frozen JSON API: {url}")
        return

    if host == "api.github.com":
        if path == "/repos/huggingface/lerobot-libero/tags" and query == [("per_page", "100")]:
            return
        if re.fullmatch(
            r"/repos/huggingface/lerobot-libero/git/trees/[0-9a-f]{40}", path
        ) and query == [("recursive", "1")]:
            return
        raise ProbeError(f"GitHub API URL is outside the frozen metadata surface: {url}")

    if host == "raw.githubusercontent.com":
        pinned_prefix = f"/huggingface/lerobot/{LEROBOT_COMMIT}/"
        pinned_files = {
            "pyproject.toml",
            "src/lerobot/envs/configs.py",
            "src/lerobot/envs/libero.py",
            "src/lerobot/envs/factory.py",
            "src/lerobot/scripts/lerobot_eval.py",
        }
        if path.startswith(pinned_prefix) and path.removeprefix(pinned_prefix) in pinned_files and not query:
            return
        if re.fullmatch(
            r"/huggingface/lerobot-libero/[0-9a-f]{40}/"
            r"libero/libero/benchmark/[A-Za-z0-9_./-]+\.py",
            path,
        ) and ".." not in path and not query:
            return
        raise ProbeError(f"raw source URL is outside the frozen source surface: {url}")

    raise ProbeError(f"host is not allowlisted: {host}")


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
        if not 1 <= total_byte_limit <= 10_000_000:
            raise ProbeError("total byte limit is outside the hard safety envelope")
        if not 0 <= max_redirects <= 3:
            raise ProbeError("redirect limit is outside the hard safety envelope")
        if not 1 <= max_requests <= 40:
            raise ProbeError("request limit is outside the hard safety envelope")
        if not 1 <= timeout_seconds <= 30:
            raise ProbeError("timeout is outside the hard safety envelope")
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

    def fetch(self, url: str, *, max_bytes: int, expected_kind: str) -> FetchResult:
        if not 1 <= max_bytes <= 2_000_000:
            raise ProbeError("per-response byte limit is outside the hard safety envelope")
        if expected_kind not in {"json", "text"}:
            raise ProbeError("unknown response kind")
        request_url = url
        current = url
        redirects: list[str] = []
        while True:
            validate_fetch_url(current)
            self.request_count += 1
            if self.request_count > self.max_requests:
                raise ProbeError("request-count budget exceeded")
            request = urllib.request.Request(
                current,
                method="GET",
                headers={"Accept": "application/json,text/plain;q=0.9", "User-Agent": self.user_agent},
            )
            response = self._open(request)
            try:
                status = int(response.getcode())
                headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
                if status in REDIRECT_CODES:
                    location = headers.get("location")
                    if not location:
                        raise ProbeError("redirect response has no Location")
                    if len(redirects) >= self.max_redirects:
                        raise ProbeError("redirect limit exceeded")
                    next_url = urllib.parse.urljoin(current, location)
                    validate_fetch_url(next_url)
                    redirects.append(next_url)
                    current = next_url
                    continue
                if status != 200:
                    raise ProbeError(f"metadata request failed with HTTP {status}: {current}")
                content_length = headers.get("content-length")
                if content_length is not None:
                    try:
                        declared = int(content_length)
                    except ValueError as exc:
                        raise ProbeError("invalid Content-Length") from exc
                    if declared < 0 or declared > max_bytes:
                        raise ProbeError("declared response exceeds per-response byte limit")
                    if self.total_bytes + declared > self.total_byte_limit:
                        raise ProbeError("declared response exceeds cumulative byte limit")
                content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if expected_kind == "json" and content_type not in {
                    "application/json",
                    "application/vnd.github+json",
                    "text/plain",
                }:
                    raise ProbeError(f"unexpected JSON content type: {content_type}")
                if expected_kind == "text" and content_type not in {
                    "text/plain",
                    "text/x-python",
                    "application/octet-stream",
                }:
                    raise ProbeError(f"unexpected text content type: {content_type}")
                remaining_total = self.total_byte_limit - self.total_bytes
                body = response.read(min(max_bytes, remaining_total) + 1)
                if len(body) > max_bytes:
                    raise ProbeError("response body exceeds per-response byte limit")
                if len(body) > remaining_total:
                    raise ProbeError("response body exceeds cumulative byte limit")
                self.total_bytes += len(body)
                result = FetchResult(
                    request_url=request_url,
                    final_url=current,
                    status=status,
                    content_type=content_type,
                    body=body,
                    redirects=tuple(redirects),
                )
                self.manifest.append(result.manifest())
                return result
            finally:
                response.close()


def _json(result: FetchResult, label: str) -> Any:
    try:
        return json.loads(result.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProbeError(f"malformed {label} JSON") from exc


def parse_hf_control(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ProbeError("Hugging Face model payload is not an object")
    repo = payload.get("id") or payload.get("modelId")
    revision = payload.get("sha")
    if not isinstance(repo, str) or not CANONICAL_CONTROL.fullmatch(repo):
        raise ProbeError(f"unexpected canonical control repository: {repo!r}")
    if not isinstance(revision, str) or not HEX40.fullmatch(revision):
        raise ProbeError("control checkpoint lacks an immutable revision")
    siblings = payload.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise ProbeError("control checkpoint manifest is empty")
    manifest = []
    for row in siblings:
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise ProbeError("malformed control checkpoint manifest row")
        path = row["rfilename"]
        if path.startswith("/") or ".." in Path(path).parts:
            raise ProbeError("unsafe control manifest path")
        lfs = row.get("lfs") if isinstance(row.get("lfs"), dict) else {}
        size = row.get("size", lfs.get("size"))
        if size is not None and (not isinstance(size, int) or size < 0):
            raise ProbeError("invalid control manifest size")
        lfs_sha = lfs.get("sha256")
        if lfs_sha is not None and (not isinstance(lfs_sha, str) or not HEX64.fullmatch(lfs_sha)):
            raise ProbeError("invalid control manifest LFS SHA256")
        manifest.append(
            {
                "path": path,
                "bytes": size,
                "blob_id": row.get("blobId"),
                "lfs_sha256": lfs_sha,
            }
        )
    manifest.sort(key=lambda row: row["path"])
    return {
        "requested_alias": "lerobot/pi0_libero_finetuned",
        "canonical_repo": repo,
        "revision": revision,
        "manifest": manifest,
        "file_count": len(manifest),
        "known_total_bytes": sum(row["bytes"] for row in manifest if row["bytes"] is not None),
        "file_bodies_read": 0,
    }


def _release_tuple(version: str) -> tuple[int, int, int] | None:
    match = VERSION.fullmatch(version)
    if not match:
        return None
    patch = int(match.group(1))
    if patch < 4:
        return None
    return 0, 1, patch


def parse_pypi(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("releases"), dict):
        raise ProbeError("PyPI payload has no releases map")
    compatible = []
    for version, files in payload["releases"].items():
        parsed = _release_tuple(version)
        if parsed is None or not isinstance(files, list):
            continue
        usable = []
        for row in files:
            if not isinstance(row, dict) or row.get("yanked") is True:
                continue
            digest = row.get("digests", {}).get("sha256") if isinstance(row.get("digests"), dict) else None
            size = row.get("size")
            url = row.get("url")
            if (
                isinstance(digest, str)
                and HEX64.fullmatch(digest)
                and isinstance(size, int)
                and size > 0
                and isinstance(url, str)
                and urllib.parse.urlparse(url).scheme == "https"
            ):
                usable.append(
                    {
                        "filename": row.get("filename"),
                        "packagetype": row.get("packagetype"),
                        "python_version": row.get("python_version"),
                        "bytes": size,
                        "sha256": digest,
                        "url_metadata_only_not_fetched": url,
                    }
                )
        if usable:
            compatible.append({"version": version, "parsed": parsed, "artifacts": usable})
    if not compatible:
        raise ProbeError("no non-yanked hf-libero release satisfies >=0.1.4,<0.2.0")
    compatible.sort(key=lambda row: row["parsed"])
    selected = compatible[-1]
    artifacts = sorted(
        selected["artifacts"],
        key=lambda row: (
            0 if str(row["filename"]).endswith("-py3-none-any.whl") else 1,
            str(row["filename"]),
        ),
    )
    return {
        "constraint": ">=0.1.4,<0.2.0",
        "selection_rule": "highest_numeric_non_yanked_0.1.x_then_py3_none_any_wheel_else_lexical",
        "compatible_versions": [row["version"] for row in compatible],
        "selected_version": selected["version"],
        "selected_artifact": artifacts[0],
        "artifact_body_read": False,
    }


def parse_tag_commit(payload: Any, version: str) -> dict[str, Any] | None:
    if not isinstance(payload, list):
        raise ProbeError("GitHub tag payload is not a list")
    matches = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        commit = row.get("commit")
        sha = commit.get("sha") if isinstance(commit, dict) else None
        if isinstance(name, str) and name.lstrip("v") == version and isinstance(sha, str) and HEX40.fullmatch(sha):
            matches.append({"tag": name, "commit": sha})
    if len(matches) > 1:
        raise ProbeError("multiple source tags map to the selected hf-libero release")
    return matches[0] if matches else None


SUITE_PATHS = {
    "object": "libero_object",
    "spatial": "libero_spatial",
    "goal": "libero_goal",
    "long": "libero_10",
}


def parse_libero_tree(payload: Any, source_commit: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("tree"), list):
        raise ProbeError("GitHub tree payload is malformed")
    if payload.get("truncated") is True:
        raise ProbeError("GitHub recursive tree was truncated")
    bddl: dict[str, list[str]] = {suite: [] for suite in SUITE_PATHS}
    benchmark_sources = []
    for row in payload["tree"]:
        if not isinstance(row, dict) or row.get("type") != "blob" or not isinstance(row.get("path"), str):
            continue
        path = row["path"]
        if path.startswith("libero/libero/benchmark/") and path.endswith(".py"):
            size = row.get("size")
            if isinstance(size, int) and 0 < size <= 200_000 and ".." not in Path(path).parts:
                benchmark_sources.append({"path": path, "bytes": size, "blob_sha": row.get("sha")})
        for suite, folder in SUITE_PATHS.items():
            prefix = f"libero/libero/bddl_files/{folder}/"
            if path.startswith(prefix) and path.endswith(".bddl"):
                bddl[suite].append(path)
    for rows in bddl.values():
        rows.sort()
    benchmark_sources.sort(key=lambda row: row["path"])
    return {
        "source_repo": "huggingface/lerobot-libero",
        "source_commit": source_commit,
        "tree_sha": payload.get("sha"),
        "tree_truncated": False,
        "suite_order": list(SUITE_PATHS),
        "suite_source_names": SUITE_PATHS,
        "bddl_paths_by_suite": bddl,
        "bddl_counts_by_suite": {key: len(value) for key, value in bddl.items()},
        "benchmark_sources": benchmark_sources,
    }


def source_evidence(text: str, needles: list[str]) -> dict[str, Any]:
    lines = text.splitlines()
    matches = {}
    missing = []
    for needle in needles:
        found = [
            {"line": index + 1, "text": line.strip()[:300]}
            for index, line in enumerate(lines)
            if needle in line
        ]
        if found:
            matches[needle] = found[:8]
        else:
            missing.append(needle)
    return {"matches": matches, "missing": missing}


def literal_assignments(text: str) -> list[dict[str, Any]]:
    """Capture bounded literal maps/lists that can prove benchmark task ordering."""

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    rows = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if value is None:
            continue
        try:
            literal = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            continue
        encoded = json.dumps(literal, sort_keys=True, default=str)
        if len(encoded) > 80_000:
            continue
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        else:
            names = [node.target.id] if isinstance(node.target, ast.Name) else []
        for name in names:
            rows.append({"name": name, "line": node.lineno, "value": literal})
    return rows


def task_order_evidence(literal_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Require literal ordered sequences keyed by each exact runtime suite name."""

    source_to_short = {source: short for short, source in SUITE_PATHS.items()}
    covered: dict[str, list[dict[str, Any]]] = {short: [] for short in SUITE_PATHS}
    for file_row in literal_rows:
        for assignment in file_row["assignments"]:
            value = assignment["value"]
            if not isinstance(value, dict):
                continue
            for key, ordered in value.items():
                short = source_to_short.get(str(key))
                if short is None or not isinstance(ordered, (list, tuple)) or not ordered:
                    continue
                if not all(isinstance(item, (str, int)) for item in ordered):
                    continue
                covered[short].append(
                    {
                        "path": file_row["path"],
                        "assignment": assignment["name"],
                        "line": assignment["line"],
                        "ordered_values": list(ordered),
                    }
                )
    return {
        "suite_order": list(SUITE_PATHS),
        "covered_suites": [suite for suite in SUITE_PATHS if covered[suite]],
        "evidence_by_suite": covered,
        "all_four_runtime_suite_orders_proven": all(covered.values()),
    }


def validate_spec(spec: dict[str, Any]) -> None:
    if (
        spec.get("schema_version") != 1
        or spec.get("status") != "FROZEN_P1_METADATA_NO_PAID_AUTHORITY"
        or spec.get("run_id") != RUN_ID
        or spec.get("scope") != "pi0_LIBERO_identity_metadata_only"
        or spec.get("pinned_lerobot_commit") != LEROBOT_COMMIT
    ):
        raise ProbeError("P1 metadata identity changed")
    network = spec.get("network")
    if not isinstance(network, dict):
        raise ProbeError("P1 network contract is absent")
    if network.get("forbidden_body_classes") != [
        "model_weights",
        "checkpoint_files",
        "python_distributions",
        "datasets",
        "simulator_assets",
        "containers",
        "archives",
    ]:
        raise ProbeError("P1 forbidden-body contract changed")
    requests = network.get("requests")
    required_ids = {
        "hf_control_alias",
        "pypi_hf_libero",
        "libero_tags",
        "lerobot_pyproject",
        "lerobot_env_configs",
        "lerobot_env_libero",
        "lerobot_env_factory",
        "lerobot_eval",
    }
    if not isinstance(requests, list) or {row.get("id") for row in requests if isinstance(row, dict)} != required_ids:
        raise ProbeError("P1 request set changed")
    for row in requests:
        validate_fetch_url(row["url"])
        if row.get("kind") not in {"json", "text"} or not isinstance(row.get("max_bytes"), int):
            raise ProbeError("malformed P1 request")
    auth = spec.get("authorizations")
    if auth != {
        "paid_action": False,
        "AWS_CPU_create": False,
        "Vast_create": False,
        "H100": False,
        "model_or_checkpoint_body_read": False,
        "package_or_simulator_body_read": False,
        "dataset_read": False,
        "model_load": False,
        "training": False,
        "rollout": False,
        "confirmation_items_read": False,
        "automatic_retry": False,
    }:
        raise ProbeError("P1 spec must not authorize execution or science")


def run_probe(spec: dict[str, Any], *, opener: OpenerLike | None = None) -> dict[str, Any]:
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
    fetched: dict[str, FetchResult] = {}
    for row in network["requests"]:
        fetched[row["id"]] = fetcher.fetch(
            row["url"], max_bytes=row["max_bytes"], expected_kind=row["kind"]
        )

    control = parse_hf_control(_json(fetched["hf_control_alias"], "Hugging Face"))
    distribution = parse_pypi(_json(fetched["pypi_hf_libero"], "PyPI"))
    tag = parse_tag_commit(
        _json(fetched["libero_tags"], "GitHub tags"), distribution["selected_version"]
    )
    unresolved = []
    source_tree = None
    benchmark_literals = []
    if tag is None:
        unresolved.append("selected_hf_libero_release_has_no_matching_source_tag")
    else:
        tree_url = (
            "https://api.github.com/repos/huggingface/lerobot-libero/git/trees/"
            f"{tag['commit']}?recursive=1"
        )
        tree_result = fetcher.fetch(
            tree_url,
            max_bytes=network["dynamic_tree_max_bytes"],
            expected_kind="json",
        )
        source_tree = parse_libero_tree(_json(tree_result, "GitHub tree"), tag["commit"])
        for row in source_tree["benchmark_sources"]:
            raw_url = (
                f"https://raw.githubusercontent.com/huggingface/lerobot-libero/{tag['commit']}/"
                f"{row['path']}"
            )
            result = fetcher.fetch(
                raw_url,
                max_bytes=min(network["dynamic_source_max_bytes"], row["bytes"] + 4096),
                expected_kind="text",
            )
            text = result.body.decode("utf-8")
            literals = literal_assignments(text)
            if literals:
                benchmark_literals.append(
                    {
                        "path": row["path"],
                        "source_sha256": result.sha256,
                        "assignments": literals,
                    }
                )
        for suite, count in source_tree["bddl_counts_by_suite"].items():
            if count == 0:
                unresolved.append(f"no_BDDL_tasks_enumerated_for_{suite}")

    source_contract = {}
    request_by_id = {row["id"]: row for row in network["requests"]}
    for source_id, needles in spec["source_needles"].items():
        result = fetched[source_id]
        text = result.body.decode("utf-8")
        evidence = source_evidence(text, needles)
        source_contract[source_id] = {
            "url": request_by_id[source_id]["url"],
            "sha256": result.sha256,
            **evidence,
        }
        unresolved.extend(f"missing_source_evidence:{source_id}:{needle}" for needle in evidence["missing"])

    order_evidence = task_order_evidence(benchmark_literals)
    if not order_evidence["all_four_runtime_suite_orders_proven"]:
        unresolved.append("runtime_task_ID_order_not_yet_proven_from_literal_source_map")
    packet = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_P1_METADATA_PROBE_COMPLETE",
        "run_id": RUN_ID,
        "scope": spec["scope"],
        "pinned_lerobot_commit": LEROBOT_COMMIT,
        "robot_positive_control": control,
        "hf_libero_distribution": distribution,
        "hf_libero_source_tag": tag,
        "hf_libero_source_tree": source_tree,
        "benchmark_literal_assignments": benchmark_literals,
        "runtime_task_order_evidence": order_evidence,
        "lerobot_static_contract": source_contract,
        "network": {
            "request_count": fetcher.request_count,
            "total_bytes": fetcher.total_bytes,
            "total_byte_limit": fetcher.total_byte_limit,
            "manifest": fetcher.manifest,
            "authentication_used": False,
            "model_checkpoint_package_dataset_simulator_container_bodies_read": 0,
        },
        "unresolved_fields": sorted(set(unresolved)),
        "p2_licensed": False,
        "science_claim": None,
        "automatic_retry": False,
    }
    return packet


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ProbeError(f"refusing to overwrite output: {args.output}")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    packet = run_probe(spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
