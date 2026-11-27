#!/usr/bin/env python3
"""Smart Vast.ai Provisioner CLI (dry-run / query / launch / bootstrap modes).

Wraps the `vastai` CLI with battle-tested anti-waste defaults from the KEYGRAFT audit:
  - Hard default filters: verified=True rentable=True inet_down>=2000 disk_space>=180 reliability>=0.98
  - GPU family presets: a100_80g, h100_80g, h200
  - Standardized PyTorch >= 2.6 CUDA image default (avoiding PyTorch 2.5 API crashes)
  - `--disk 180` default (fitting dual 8B/30B+ HF weights + cache cleanly)
  - `--dry-run` prints exact query, create command, and bootstrap command with ZERO Vast API calls
  - Generates a one-shot on-VM bootstrap command running `infra/preflight_gpu.py` BEFORE `infra/remote_worker.py`
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shlex
import subprocess
import sys
from typing import Any, Sequence

DEFAULT_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
DEFAULT_DISK_GB = 180
DEFAULT_MIN_INET_DOWN_MBPS = 2000
DEFAULT_MIN_RELIABILITY = 0.98
DEFAULT_BLAS_THREADS = 8
DEFAULT_MIN_PREFLIGHT_MBPS = 500.0
DEFAULT_MIN_TORCH = "2.6.0"
DEFAULT_WORK_DIR = "/workspace/repo"
DEFAULT_STATE_DIR = "/workspace/run_state"


@dataclasses.dataclass(frozen=True)
class GpuPreset:
    name: str
    gpu_query_template: str
    min_vram_gb: int
    default_num_gpus: int
    description: str

    def render_query(self, num_gpus: int | None = None) -> str:
        n = int(num_gpus if num_gpus is not None else self.default_num_gpus)
        if n < 1:
            raise ValueError(f"num_gpus must be >= 1, got {n}")
        return self.gpu_query_template.format(num_gpus=n)


GPU_PRESETS: dict[str, GpuPreset] = {
    "a100_80g": GpuPreset(
        name="a100_80g",
        gpu_query_template="gpu_name in [A100_SXM4,A100_PCIE] gpu_ram>=79 num_gpus={num_gpus} cuda_vers>=12.4",
        min_vram_gb=75,
        default_num_gpus=1,
        description="NVIDIA A100 80GB (SXM4 or PCIe), CUDA >= 12.4",
    ),
    "h100_80g": GpuPreset(
        name="h100_80g",
        gpu_query_template="gpu_name in [H100_SXM,H100_PCIE,H100_NVL] gpu_ram>=79 num_gpus={num_gpus} cuda_vers>=12.4",
        min_vram_gb=75,
        default_num_gpus=1,
        description="NVIDIA H100 80GB (SXM, PCIe, or NVL), CUDA >= 12.4",
    ),
    "h200": GpuPreset(
        name="h200",
        gpu_query_template="gpu_name in [H200,H200_SXM,H200_NVL] gpu_ram>=135 num_gpus={num_gpus} cuda_vers>=12.4",
        min_vram_gb=130,
        default_num_gpus=1,
        description="NVIDIA H200 141GB, CUDA >= 12.4",
    ),
}

_PYTORCH_IMAGE_VER_RE = re.compile(r"pytorch/pytorch:(\d+)\.(\d+)(?:\.(\d+))?", re.IGNORECASE)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_image_tag(image: str, *, allow_old_image: bool = False) -> str:
    """Guard against deploying known PyTorch < 2.6 Docker tags unless explicitly overridden."""
    if not image or not image.strip():
        raise ValueError("Docker --image must be non-empty.")
    clean = image.strip()
    m = _PYTORCH_IMAGE_VER_RE.search(clean)
    if m and not allow_old_image:
        ver = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
        if ver < (2, 6, 0):
            raise ValueError(
                f"Refusing PyTorch < 2.6 image {clean!r} (parsed {ver[0]}.{ver[1]}.{ver[2]}). "
                "PyTorch 2.5 lacks APIs like randn_like(..., generator=) and caused 49-min GPU crashes. "
                f"Use {DEFAULT_IMAGE!r} or pass --allow-old-image."
            )
    return clean


def build_offer_query(
    *,
    preset: str = "a100_80g",
    num_gpus: int | None = None,
    disk_gb: int = DEFAULT_DISK_GB,
    min_inet_down: int = DEFAULT_MIN_INET_DOWN_MBPS,
    min_reliability: float = DEFAULT_MIN_RELIABILITY,
    max_dph: float | None = None,
    max_inet_cost: float | None = None,
    extra_filter: str | None = None,
) -> str:
    """Build a Vast.ai `search offers` query with hard verified/rentable/network/disk/reliability defaults."""
    if preset not in GPU_PRESETS:
        raise ValueError(f"Unknown GPU preset {preset!r}; choose from {sorted(GPU_PRESETS)}")
    if disk_gb < 10:
        raise ValueError(f"disk_gb must be >= 10, got {disk_gb}")
    if min_inet_down < 0:
        raise ValueError(f"min_inet_down must be >= 0, got {min_inet_down}")
    if not (0.0 <= min_reliability <= 1.0):
        raise ValueError(f"min_reliability must be in [0, 1], got {min_reliability}")

    gpu_spec = GPU_PRESETS[preset]
    terms = [
        "verified=True",
        "rentable=True",
        f"inet_down>={int(min_inet_down)}",
        f"disk_space>={int(disk_gb)}",
        f"reliability>={min_reliability:.2f}",
        gpu_spec.render_query(num_gpus=num_gpus),
    ]
    if max_dph is not None:
        if max_dph <= 0:
            raise ValueError(f"max_dph must be > 0, got {max_dph}")
        terms.append(f"dph_total<={max_dph:.4f}")
    if max_inet_cost is not None:
        if max_inet_cost < 0:
            raise ValueError(f"max_inet_cost must be >= 0, got {max_inet_cost}")
        terms.append(f"inet_down_cost<={max_inet_cost:.6f}")
    if extra_filter and extra_filter.strip():
        terms.append(extra_filter.strip())
    return " ".join(terms)


def format_vast_env(pairs: dict[str, str]) -> str:
    """Quote environment pairs safely for Vast's `--env` parser (rejects embedded quotes/newlines)."""
    parts: list[str] = []
    for key, val in pairs.items():
        if val is None or val == "":
            continue
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        sval = str(val)
        if any(ch in sval for ch in ("\"", "'", "\r", "\n", "\0")):
            raise ValueError(f"Unsupported quote/newline character in env value for {key!r}")
        parts.append(f'-e {key}="{sval}"')
    return " ".join(parts)


def build_bootstrap_cmd(
    *,
    preset: str = "a100_80g",
    worker_cmds: Sequence[str] = (),
    manifest_path: str | None = None,
    work_dir: str = DEFAULT_WORK_DIR,
    state_dir: str = DEFAULT_STATE_DIR,
    min_disk_gb: float | None = None,
    min_vram_gb: float | None = None,
    min_torch: str = DEFAULT_MIN_TORCH,
    blas_threads: int = DEFAULT_BLAS_THREADS,
    bench_hf_url: str | None = None,
    min_preflight_mbps: float = DEFAULT_MIN_PREFLIGHT_MBPS,
    dryrun_cmd: str | None = None,
    install_hf_transfer: bool = True,
) -> str:
    """Generate a one-shot on-VM command running `infra/preflight_gpu.py` BEFORE `infra/remote_worker.py`."""
    if preset not in GPU_PRESETS:
        raise ValueError(f"Unknown GPU preset {preset!r}; choose from {sorted(GPU_PRESETS)}")
    gpu_spec = GPU_PRESETS[preset]
    eff_vram = float(gpu_spec.min_vram_gb if min_vram_gb is None else min_vram_gb)
    eff_disk = float(100.0 if min_disk_gb is None else min_disk_gb)

    env_prefix = (
        f"export PYTHONUNBUFFERED=1 "
        f"OPENBLAS_NUM_THREADS={int(blas_threads)} "
        f"OMP_NUM_THREADS={int(blas_threads)} "
        f"MKL_NUM_THREADS={int(blas_threads)} "
        f"HF_HUB_ENABLE_HF_TRANSFER=1"
    )

    preflight_argv = [
        "python3",
        "infra/preflight_gpu.py",
        "--work-dir",
        work_dir,
        "--blas-threads",
        str(int(blas_threads)),
        "--min-vram-gb",
        str(int(eff_vram) if eff_vram.is_integer() else eff_vram),
        "--min-disk-gb",
        str(int(eff_disk) if eff_disk.is_integer() else eff_disk),
        "--min-torch",
        min_torch,
        "--fix-torchvision",
        "--report",
        f"{state_dir.rstrip('/')}/preflight_report.json",
    ]
    if bench_hf_url:
        preflight_argv.extend(["--bench-hf-url", bench_hf_url, "--min-mbps", str(min_preflight_mbps)])
    if dryrun_cmd:
        preflight_argv.extend(["--dryrun-cmd", dryrun_cmd])

    worker_argv = [
        "python3",
        "infra/remote_worker.py",
        "--state-dir",
        state_dir,
        "--cwd",
        work_dir,
        "--blas-threads",
        str(int(blas_threads)),
    ]
    if manifest_path:
        worker_argv.extend(["--manifest", manifest_path])
    for c in worker_cmds:
        worker_argv.extend(["--cmd", c])
    if not manifest_path and not worker_cmds:
        worker_argv.extend(["--cmd", "nvidia-smi && echo WORKER_READY"])

    segments = [
        "set -euo pipefail",
        env_prefix,
        f"mkdir -p {shlex.quote(state_dir)}",
        f"cd {shlex.quote(work_dir)}",
    ]
    if install_hf_transfer:
        segments.append(
            "{ python3 -c 'import hf_transfer' >/dev/null 2>&1 || python3 -m pip install -q hf_transfer; }"
        )
    segments.append(shlex.join(preflight_argv))
    segments.append(shlex.join(worker_argv))
    return " && ".join(segments)


def build_search_cmd(
    query: str,
    *,
    disk_gb: int = DEFAULT_DISK_GB,
    order: str = "dph",
    bid: bool = False,
    vast_bin: str = "vastai",
) -> list[str]:
    cmd = [vast_bin, "search", "offers", query, "--storage", str(int(disk_gb)), "-o", order]
    if bid:
        cmd.extend(["--type", "bid"])
    cmd.append("--raw")
    return cmd


def build_create_cmd(
    offer_id: str | int,
    *,
    image: str = DEFAULT_IMAGE,
    disk_gb: int = DEFAULT_DISK_GB,
    label: str | None = None,
    env_pairs: dict[str, str] | None = None,
    onstart_cmd: str | None = None,
    bid_price: float | None = None,
    vast_bin: str = "vastai",
) -> list[str]:
    cmd = [
        vast_bin,
        "create",
        "instance",
        str(offer_id),
        "--image",
        image,
        "--disk",
        str(int(disk_gb)),
    ]
    if label:
        cmd.extend(["--label", label])
    if env_pairs:
        cmd.extend(["--env", format_vast_env(env_pairs)])
    if onstart_cmd:
        cmd.extend(["--onstart-cmd", onstart_cmd])
    if bid_price is not None:
        cmd.extend(["--bid_price", str(bid_price)])
    cmd.extend(["--ssh", "--cancel-unavail", "--raw"])
    return cmd


def _run_vast_json(cmd: Sequence[str], *, timeout_s: float = 60.0) -> Any:
    proc = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        detail = re.sub(r"[A-Za-z0-9_+/=.\-]{24,}", "[REDACTED]", (proc.stderr or proc.stdout)[:800])
        raise RuntimeError(f"`{' '.join(cmd[:3])}` failed (rc={proc.returncode}): {detail.strip()}")
    out = proc.stdout.strip()
    if not out.startswith(("[", "{")):
        raise RuntimeError(f"Expected JSON from vastai CLI, got: {out[:400]!r}")
    return json.loads(out)


def _format_offer_row(offer: dict[str, Any]) -> str:
    return (
        f"offer={offer.get('id', '?'):>10}  "
        f"{offer.get('num_gpus', '?')}x {str(offer.get('gpu_name', '?')):<16}  "
        f"${float(offer.get('dph_total', 0.0)):.3f}/hr  "
        f"down={float(offer.get('inet_down', 0.0)):.0f}Mbps  "
        f"disk={float(offer.get('disk_space', 0.0)):.0f}GB  "
        f"rel={float(offer.get('reliability2', offer.get('reliability', 0.0))):.3f}  "
        f"m{offer.get('machine_id', '?')}  {offer.get('geolocation', '')}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vast_provision",
        description="Smart Vast.ai Provisioner CLI (query / launch / bootstrap with safe --dry-run).",
    )
    p.add_argument(
        "--mode",
        choices=("query", "launch", "bootstrap"),
        default=None,
        help="Operation mode (default: launch if --offer-id is set, else query)",
    )
    p.add_argument(
        "--preset",
        choices=tuple(sorted(GPU_PRESETS.keys())),
        default="a100_80g",
        help="GPU family preset (default: a100_80g)",
    )
    p.add_argument("--num-gpus", type=int, default=None, help="Override GPU count for preset (default: 1)")
    p.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image (default: {DEFAULT_IMAGE})")
    p.add_argument("--allow-old-image", action="store_true", help="Allow PyTorch < 2.6 image tags")
    p.add_argument("--disk", type=int, default=DEFAULT_DISK_GB, help=f"Disk allocation GB & filter (default: {DEFAULT_DISK_GB})")
    p.add_argument("--min-inet-down", type=int, default=DEFAULT_MIN_INET_DOWN_MBPS, help=f"Minimum ingress Mbps (default: {DEFAULT_MIN_INET_DOWN_MBPS})")
    p.add_argument("--min-reliability", type=float, default=DEFAULT_MIN_RELIABILITY, help=f"Minimum host reliability (default: {DEFAULT_MIN_RELIABILITY})")
    p.add_argument("--max-dph", type=float, default=None, help="Optional maximum $/hr cap")
    p.add_argument("--max-inet-cost", type=float, default=None, help="Optional maximum $/GB ingress cost")
    p.add_argument("--extra-filter", default=None, help="Optional extra Vast query terms")
    p.add_argument("--order", default="dph", help="Offer sort key for `vastai search offers -o` (default: dph)")
    p.add_argument("--limit", type=int, default=10, help="Max offers to print in query mode (default: 10)")
    p.add_argument("--offer-id", default=None, help="Offer ID to launch in launch mode")
    p.add_argument("--auto-select", action="store_true", help="In live launch mode, pick cheapest matching offer automatically")
    p.add_argument("--bid-price", type=float, default=None, help="Optional interruptible bid price ($/hr)")
    p.add_argument("--label", default=None, help="Optional Vast instance label")
    p.add_argument("--work-dir", default=DEFAULT_WORK_DIR, help=f"Remote repo work dir (default: {DEFAULT_WORK_DIR})")
    p.add_argument("--state-dir", default=DEFAULT_STATE_DIR, help=f"Remote state dir for preflight_report.json & progress.json (default: {DEFAULT_STATE_DIR})")
    p.add_argument("--blas-threads", type=int, default=DEFAULT_BLAS_THREADS, help=f"BLAS/OMP thread cap (default: {DEFAULT_BLAS_THREADS})")
    p.add_argument("--min-torch", default=DEFAULT_MIN_TORCH, help=f"Preflight --min-torch version (default: {DEFAULT_MIN_TORCH})")
    p.add_argument("--bench-hf-url", default=None, help="Optional HF URL for preflight ingress benchmark")
    p.add_argument("--min-preflight-mbps", type=float, default=DEFAULT_MIN_PREFLIGHT_MBPS, help="Preflight minimum measured Mbps when --bench-hf-url is set")
    p.add_argument("--dryrun-cmd", default=None, help="Synthetic CUDA/bf16 smoke command passed to preflight_gpu.py --dryrun-cmd")
    p.add_argument("--cmd", action="append", default=[], help="Worker step command passed to infra/remote_worker.py (repeatable)")
    p.add_argument("--manifest", default=None, help="Worker manifest JSON path on remote VM passed to infra/remote_worker.py")
    p.add_argument("--skip-hf-transfer-install", action="store_true", help="Skip auto `pip install -q hf_transfer` in bootstrap command")
    p.add_argument("--onstart-bootstrap", action="store_true", help="Attach the generated bootstrap command as --onstart-cmd on launch")
    p.add_argument("--vast-bin", default="vastai", help="Path to vastai CLI binary (default: vastai)")
    p.add_argument("--dry-run", action="store_true", help="Print exact query, create command, and bootstrap without calling Vast API")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    mode = args.mode or ("launch" if (args.offer_id or args.auto_select) else "query")
    image = validate_image_tag(args.image, allow_old_image=args.allow_old_image)
    query = build_offer_query(
        preset=args.preset,
        num_gpus=args.num_gpus,
        disk_gb=args.disk,
        min_inet_down=args.min_inet_down,
        min_reliability=args.min_reliability,
        max_dph=args.max_dph,
        max_inet_cost=args.max_inet_cost,
        extra_filter=args.extra_filter,
    )
    search_cmd = build_search_cmd(
        query,
        disk_gb=args.disk,
        order=args.order,
        bid=args.bid_price is not None,
        vast_bin=args.vast_bin,
    )
    bootstrap_cmd = build_bootstrap_cmd(
        preset=args.preset,
        worker_cmds=args.cmd,
        manifest_path=args.manifest,
        work_dir=args.work_dir,
        state_dir=args.state_dir,
        min_disk_gb=max(20.0, float(args.disk) * 0.6),
        min_torch=args.min_torch,
        blas_threads=args.blas_threads,
        bench_hf_url=args.bench_hf_url,
        min_preflight_mbps=args.min_preflight_mbps,
        dryrun_cmd=args.dryrun_cmd,
        install_hf_transfer=not args.skip_hf_transfer_install,
    )
    env_pairs = {
        "PYTHONUNBUFFERED": "1",
        "OPENBLAS_NUM_THREADS": str(int(args.blas_threads)),
        "OMP_NUM_THREADS": str(int(args.blas_threads)),
        "MKL_NUM_THREADS": str(int(args.blas_threads)),
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    }
    offer_placeholder = args.offer_id or "<OFFER_ID>"
    create_cmd = build_create_cmd(
        offer_placeholder,
        image=image,
        disk_gb=args.disk,
        label=args.label,
        env_pairs=env_pairs,
        onstart_cmd=bootstrap_cmd if args.onstart_bootstrap else None,
        bid_price=args.bid_price,
        vast_bin=args.vast_bin,
    )

    if mode == "bootstrap":
        if args.json:
            print(json.dumps({"mode": "bootstrap", "preset": args.preset, "bootstrap_cmd": bootstrap_cmd}, indent=2))
        else:
            print(bootstrap_cmd)
        return 0

    if args.dry_run:
        plan = {
            "dry_run": True,
            "mode": mode,
            "preset": args.preset,
            "image": image,
            "disk_gb": int(args.disk),
            "query": query,
            "search_cmd": search_cmd,
            "search_cmd_shell": shlex.join(search_cmd),
            "create_cmd": create_cmd,
            "create_cmd_shell": shlex.join(create_cmd),
            "env": env_pairs,
            "bootstrap_cmd": bootstrap_cmd,
        }
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"[vast provision --dry-run] mode={mode} preset={args.preset} image={image} disk={args.disk}GB")
            print(f"  query:      {query}")
            print(f"  search_cmd: {plan['search_cmd_shell']}")
            print(f"  create_cmd: {plan['create_cmd_shell']}")
            print(f"  bootstrap:  {bootstrap_cmd}")
        return 0

    if mode == "query":
        offers = _run_vast_json(search_cmd)
        if not isinstance(offers, list):
            raise RuntimeError(f"Expected list of offers from vastai, got {type(offers).__name__}")
        shown = offers[: max(1, int(args.limit))]
        if args.json:
            print(json.dumps({"mode": "query", "query": query, "count": len(offers), "offers": shown}, indent=2))
        else:
            print(f"[vast query] preset={args.preset} matches={len(offers)} query={query}")
            for o in shown:
                print("  " + _format_offer_row(o))
        return 0

    # Live launch mode
    selected_offer = args.offer_id
    if not selected_offer:
        if not args.auto_select:
            parser.error("Live launch mode requires --offer-id <ID> or --auto-select (or pass --dry-run).")
        offers = _run_vast_json(search_cmd)
        if not offers:
            raise RuntimeError(f"No Vast.ai offers matched query: {query}")
        selected_offer = str(offers[0]["id"])

    live_create_cmd = build_create_cmd(
        selected_offer,
        image=image,
        disk_gb=args.disk,
        label=args.label,
        env_pairs=env_pairs,
        onstart_cmd=bootstrap_cmd if args.onstart_bootstrap else None,
        bid_price=args.bid_price,
        vast_bin=args.vast_bin,
    )
    resp = _run_vast_json(live_create_cmd)
    out = {
        "mode": "launch",
        "preset": args.preset,
        "offer_id": selected_offer,
        "image": image,
        "disk_gb": int(args.disk),
        "response": resp,
        "bootstrap_cmd": bootstrap_cmd,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"[vast launch] created instance={resp.get('new_contract')} from offer={selected_offer}")
        print(f"  bootstrap: {bootstrap_cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
