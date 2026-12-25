#!/usr/bin/env python3
"""Experiment 17B CLI: The Working von Neumann Language Machine (CPU x ROM Compositional Hot-Swapping).

Spot-preemption-safe, granularly resumable runner across 5 phases:
  1. ``stage0b_qwen25``: ``Qwen/Qwen2.5-7B`` carving curve (``K in {0, 8, 12}``),
     100% task-agnostic WikiText-2 teacher distillation, RowShuffle kill-switch, Gate 0B-1 verdict.
  2. ``stage0b_qwen3``: ``Qwen/Qwen3-30B-A3B`` zero-copy streaming carving curve
     (``K in {0, 8, 16, 24, 32, 40}``), single Intact pass teacher cache + 48L induction probe,
     RowShuffle kill-switch, Gate 0B-2 verdict + auto-selection of ``K*``.
  3. ``full17b_qwen25``: Compositional dual-cartridge von Neumann machine on carved ``Qwen2.5-7B``
     (``N in {50, 200, 500}`` + ``early vs late vs staggered`` depth ablation + In-Context RAG).
  4. ``full17b_qwen3``: Compositional dual-cartridge von Neumann machine on carved ``Qwen3-30B-A3B (K*)``
     (``N in {50, 200, 500}`` strictly before ``L_ind_peak`` + In-Context RAG).
  5. ``baselines_lora``: Matched-VRAM Dense + LoRA (``Qwen3-4B-Base`` & ``Qwen2.5-7B Intact``)
     and Intact RAG ceiling.

Persists atomic JSON/checkpoint files AND optionally syncs via ``--s3-sync-prefix`` after EVERY
completed carving depth ``K``, EVERY trained cartridge ``(world, N, placement)``, and EVERY baseline.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn

from studies.borrowed_geometry.lib.backbones import (
    _ZeroMLP,
    _get_decoder_layers,
    _get_layer_mlp_attr,
    _layer_mlp_expects_tuple,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import (
    _param_sha256,
    _temporary_row_shuffle_attention,
)
from studies.borrowed_geometry.lib.exp16b_pythia_scaling import maybe_s3_sync
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    CarvingCurveRow,
    Exp17Summary,
    atomic_write_json,
    validate_exp17_payload,
)
from studies.borrowed_geometry.lib.exp17b_von_neumann import (
    DryCausalLM,
    SparseGatedRomCartridge,
    _atomic_torch_save,
    apply_calibration_state,
    build_carving_curve_row,
    build_dual_world_datasets,
    build_stage0b_benchmark_suite,
    cache_intact_teacher_targets,
    calibrate_carved_cpu_task_agnostic,
    check_stage0b_void_gate,
    evaluate_dual_cartridge_von_neumann,
    evaluate_gate_0b1_qwen25,
    evaluate_gate_0b2_qwen3,
    evaluate_stage0b_suite,
    extract_5way_bpe_clean_pools,
    install_cartridge_slots,
    load_carved_causal_lm_streaming,
    load_wikitext_passages,
    make_wikitext_token_chunks,
    probe_model_induction_depths,
    run_dense_lora_baseline,
    run_in_context_rag_baseline,
    train_isolated_rom_cartridge,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = (
    "stage0b_qwen25",
    "stage0b_qwen3",
    "full17b_qwen25",
    "full17b_qwen3",
    "baselines_lora",
)

QWEN25_7B_REPO = "Qwen/Qwen2.5-7B"
QWEN3_30B_REPO = "Qwen/Qwen3-30B-A3B"
QWEN3_4B_REPO = "Qwen/Qwen3-4B-Base"


class _WatchdogExceeded(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# IO, Watchdog, Memory, & Model Helpers
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_valid_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        return len(_read_json(path)) > 0
    except Exception:
        return False


def _save_and_sync_json(
    path: Path,
    payload: dict[str, Any],
    out_dir: Path,
    s3_sync_prefix: str | None,
) -> None:
    atomic_write_json(path, payload)
    if s3_sync_prefix:
        rel = str(path.relative_to(out_dir))
        maybe_s3_sync(path, s3_sync_prefix, rel)


def _save_and_sync_pt(
    path: Path,
    obj: Any,
    out_dir: Path,
    s3_sync_prefix: str | None,
) -> None:
    _atomic_torch_save(path, obj)
    if s3_sync_prefix:
        rel = str(path.relative_to(out_dir))
        maybe_s3_sync(path, s3_sync_prefix, rel)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _maybe_evict(repo_id: str, tag: str, dry: bool, no_evict: bool) -> None:
    if dry or no_evict:
        return
    free_gb = evict_hf_model_cache(repo_id)
    print(f"[Exp17B Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


def _check_watchdog(run_start_ts: float, max_minutes: float, label: str) -> None:
    if max_minutes <= 0.0:
        return
    elapsed_min = (time.time() - run_start_ts) / 60.0
    if elapsed_min >= max_minutes:
        raise _WatchdogExceeded(
            f"[Exp17B Watchdog] Elapsed {elapsed_min:.1f} min >= --max-minutes={max_minutes:.1f} "
            f"before {label}; stopping cleanly (re-run with --resume)."
        )


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _resolve_dtype(dtype_str: str, device: torch.device, dry: bool) -> torch.dtype:
    key = dtype_str.strip().lower()
    if key == "auto":
        return torch.float32 if (dry or device.type == "cpu") else torch.bfloat16
    if key in ("bfloat16", "bf16"):
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    if key in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_str!r}; expected auto, bfloat16, or float32")


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _parse_phases(raw: Sequence[str] | None, stage0_only: bool) -> list[str]:
    if stage0_only:
        return ["stage0b_qwen25", "stage0b_qwen3"]
    if not raw:
        return list(VALID_PHASES)
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            p = part.strip()
            if p:
                if p not in VALID_PHASES:
                    raise ValueError(f"Unknown phase {p!r}; valid: {list(VALID_PHASES)}")
                if p not in out:
                    out.append(p)
    return out or list(VALID_PHASES)


def _centered_strip_range(num_layers: int, k: int) -> tuple[int, int] | None:
    if k <= 0:
        return None
    if k > num_layers:
        raise ValueError(f"Cannot strip k={k} layers from num_layers={num_layers}")
    s = (num_layers - k) // 2
    return (s, s + k - 1)


def _load_model_and_tokenizer(
    repo_id: str,
    *,
    strip_layer_range: tuple[int, int] | None,
    device: torch.device,
    dtype: torch.dtype,
    dry: bool,
    seed: int,
) -> tuple[nn.Module, Any | None, dict[str, Any]]:
    if dry:
        torch.manual_seed(int(seed))
        model = DryCausalLM(vocab_size=256, hidden_size=48, n_layers=6, ffn_size=96, n_heads=4).to(
            device=device, dtype=dtype
        )
        deleted_params = 0
        if strip_layer_range is not None:
            s, e = int(strip_layer_range[0]), int(strip_layer_range[1])
            layers = _get_decoder_layers(model)
            for li in range(s, e + 1):
                mlp_attr = _get_layer_mlp_attr(layers[li])
                assert mlp_attr is not None
                old_mlp = getattr(layers[li], mlp_attr)
                deleted_params += sum(p.numel() for p in old_mlp.parameters())
                ret_tuple = _layer_mlp_expects_tuple(layers[li], mlp_attr)
                setattr(layers[li], mlp_attr, _ZeroMLP(return_tuple=ret_tuple))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        tot_p = sum(p.numel() for p in model.parameters())
        meta = {
            "model_id_or_dir": repo_id,
            "num_layers": 6,
            "k_stripped": 0 if strip_layer_range is None else (strip_layer_range[1] - strip_layer_range[0] + 1),
            "strip_layer_range": list(strip_layer_range) if strip_layer_range is not None else None,
            "total_loaded_params": int(tot_p),
            "deleted_params": int(deleted_params),
            "deleted_params_b": float(deleted_params / 1e9),
            "loaded_gb_bf16": float(tot_p * 2.0 / 1e9),
        }
        return model, None, meta

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model, meta = load_carved_causal_lm_streaming(
        repo_id,
        strip_layer_range=strip_layer_range,
        device=device,
        compute_dtype=dtype,
    )
    return model, tokenizer, meta


def _load_tokenizer_only(repo_id: str, dry: bool) -> Any | None:
    if dry:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo_id)


def _dff_for_n_facts(n_facts: int, dry: bool) -> int:
    if dry:
        return 16
    if n_facts <= 50:
        return 128
    if n_facts <= 200:
        return 256
    return 512


def _steps_lr_bs_for_n_facts(n_facts: int, dry: bool, args: argparse.Namespace) -> tuple[int, float, int]:
    if dry:
        return (4, 1e-2, 4)
    if args.cartridge_steps > 0:
        steps = int(args.cartridge_steps)
    elif n_facts <= 50:
        steps = 400
    elif n_facts <= 200:
        steps = 800
    else:
        steps = 1200
    lr = 2e-3 if n_facts >= 500 else 3e-3
    bs = 16 if n_facts <= 50 else 32
    return (steps, lr, bs)


def _save_cartridge_dict(
    path: Path,
    carts: dict[int, SparseGatedRomCartridge],
    out_dir: Path,
    s3_sync_prefix: str | None,
) -> None:
    sample = next(iter(carts.values()))
    pkg = {
        "hidden_size": int(sample.hidden_size),
        "d_ff": int(sample.d_ff),
        "gate_init_bias": float(sample.gate_init_bias),
        "sparse_act": str(sample.sparse_act),
        "layers": sorted(int(li) for li in carts.keys()),
        "state_dicts": {
            str(li): {k: v.detach().cpu().clone() for k, v in c.state_dict().items()}
            for li, c in carts.items()
        },
    }
    _save_and_sync_pt(path, pkg, out_dir, s3_sync_prefix)


def _load_cartridge_dict(path: Path, device: torch.device) -> dict[int, SparseGatedRomCartridge]:
    pkg = torch.load(path, map_location="cpu", weights_only=True)
    carts: dict[int, SparseGatedRomCartridge] = {}
    for li_s, sd in pkg["state_dicts"].items():
        cart = SparseGatedRomCartridge(
            int(pkg["hidden_size"]),
            d_ff=int(pkg["d_ff"]),
            gate_init_bias=float(pkg.get("gate_init_bias", -3.0)),
            sparse_act=str(pkg.get("sparse_act", "silu")),
        ).to(device=device, dtype=torch.float32)
        cart.load_state_dict(sd)
        for p in cart.parameters():
            p.requires_grad_(False)
        cart.eval()
        carts[int(li_s)] = cart
    return carts


# ---------------------------------------------------------------------------
# Stage 0B Shared Carving-Curve Runner (Granular Per-K Atomic Resumable!)
# ---------------------------------------------------------------------------

def _run_stage0b_model(
    *,
    phase_name: str,
    model_tag: str,
    repo_id: str,
    k_list: list[int],
    row_shuffle_k: int,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
    run_start_ts: float,
) -> dict[str, Any]:
    t0 = time.time()
    phase_dir = out_dir / phase_name
    phase_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = phase_dir / "teacher_cache"
    probe_path = phase_dir / f"{model_tag}_english_probe.json"

    passages = load_wikitext_passages()
    tokenizer = _load_tokenizer_only(repo_id, args.dry)
    vocab_size = 256 if args.dry else int(len(tokenizer))
    n_items = 4 if args.dry else int(args.n_items)
    haystack_toks = 40 if args.dry else 450
    n_cal_chunks = 6 if args.dry else 256
    cal_seq_len = 24 if args.dry else 256
    cal_steps = 4 if args.dry else int(args.cal_steps)
    cal_bs = 2 if args.dry else int(args.cal_batch_size)
    cal_mb = 2 if args.dry else int(args.cal_micro_batch)
    n_layers_expected = 6 if args.dry else (28 if repo_id == QWEN25_7B_REPO else 48)

    pools = extract_5way_bpe_clean_pools(
        tokenizer,
        vocab_size,
        n_cal=24 if args.dry else 96,
        n_eval=24 if args.dry else 96,
        n_world=24 if args.dry else 500,
        seed=args.seed,
    )
    suite = build_stage0b_benchmark_suite(
        tokenizer,
        vocab_size,
        pools=pools,
        wikitext_passages=passages,
        n_items=n_items,
        haystack_target_tokens=haystack_toks,
        include_hotpot_hf=(not args.dry and bool(args.include_hotpot_hf)),
        seed=args.seed,
    )

    exit_layers = sorted(
        {
            _centered_strip_range(n_layers_expected, k)[1]  # type: ignore[index]
            for k in k_list
            if k > 0
        }
    )

    rows_by_k: dict[int, CarvingCurveRow] = {}
    teacher_meta_path = cache_dir / "teacher_cache_meta.json"
    teacher_cache: dict[str, Any] | None = (
        _read_json(teacher_meta_path) if (args.resume and _is_valid_json(teacher_meta_path)) else None
    )

    # 1. Single K=0 Intact Pass (Ceiling + Teacher Cache + Induction Probe)
    k0_path = phase_dir / "carve_K0.json"
    need_k0 = (0 in k_list) and not (
        args.resume
        and _is_valid_json(k0_path)
        and teacher_cache is not None
        and _is_valid_json(probe_path)
    )
    if args.resume and _is_valid_json(k0_path):
        rows_by_k[0] = _read_json(k0_path)  # type: ignore[assignment]

    if need_k0:
        _check_watchdog(run_start_ts, args.max_minutes, f"{phase_name}:K0")
        print(f"[Exp17B:{phase_name}] Loading Intact K=0 ({repo_id})...", flush=True)
        model, _, meta = _load_model_and_tokenizer(
            repo_id, strip_layer_range=None, device=device, dtype=dtype, dry=args.dry, seed=args.seed
        )
        try:
            n_layers_actual = int(meta["num_layers"])
            exit_layers = sorted(
                {_centered_strip_range(n_layers_actual, k)[1] for k in k_list if k > 0}  # type: ignore[index]
            )
            if not (args.resume and _is_valid_json(k0_path)):
                eval_k0 = evaluate_stage0b_suite(model, suite, device, save_samples=True)
                row_k0 = build_carving_curve_row(
                    model_id=repo_id,
                    k_stripped=0,
                    strip_range=None,
                    deleted_params_b=0.0,
                    loaded_gb_bf16=float(meta["loaded_gb_bf16"]),
                    cal_mode="intact",
                    trainable_params=0,
                    trainable_pct=0.0,
                    frozen_core_sha256_ok=True,
                    eval_res=eval_k0,
                    gate_pass=True,
                )
                rows_by_k[0] = row_k0
                _save_and_sync_json(k0_path, dict(row_k0), out_dir, args.s3_sync_prefix)

            if teacher_cache is None:
                cal_chunks = make_wikitext_token_chunks(
                    suite["cal_passages"],
                    tokenizer,
                    vocab_size,
                    n_chunks=n_cal_chunks,
                    seq_len=cal_seq_len,
                    seed=args.seed,
                )
                teacher_cache = cache_intact_teacher_targets(
                    model,
                    cal_chunks,
                    exit_layers=exit_layers,
                    out_dir=cache_dir,
                    top_k=min(128, vocab_size),
                    batch_size=2 if args.dry else 8,
                    device=device,
                )
                if args.s3_sync_prefix:
                    for rel_f in ("teacher_cache_meta.json", "input_ids.pt", "sparse_logits_top128.pt"):
                        fp = cache_dir / rel_f
                        if fp.is_file():
                            maybe_s3_sync(fp, args.s3_sync_prefix, str(fp.relative_to(out_dir)))

            if not (args.resume and _is_valid_json(probe_path)):
                probe_res = probe_model_induction_depths(
                    model,
                    tokenizer,
                    suite["heldout_passages"],
                    device=device,
                    n_passages=4 if args.dry else 32,
                    repeat_len=10 if args.dry else 40,
                )
                _save_and_sync_json(probe_path, probe_res, out_dir, args.s3_sync_prefix)
        finally:
            del model
            _cleanup_cuda()

    if 0 in rows_by_k:
        void_chk = check_stage0b_void_gate(rows_by_k[0])
        if not args.dry and not void_chk["void_check_passed"]:
            print(f"[Exp17B:{phase_name}] VOID GATE FAILED on Intact K=0: {void_chk}", flush=True)
            payload = {
                "phase": phase_name,
                "model_id": repo_id,
                "dry": bool(args.dry),
                "void_check": void_chk,
                "rows": [rows_by_k[0]],
                "gate_verdict": {"passed": False, "status": "VOID", "void_check": void_chk},
                "elapsed_sec": float(time.time() - t0),
            }
            _save_and_sync_json(out_dir / f"{phase_name}.json", payload, out_dir, args.s3_sync_prefix)
            return payload

    if teacher_cache is None:
        raise RuntimeError(
            f"[Exp17B:{phase_name}] Missing teacher cache at {teacher_meta_path}; include K=0 or pre-populate teacher_cache."
        )

    # 2. Carving Curve Loop for K > 0 (Granular per-K atomic checkpoint + S3 sync!)
    planned_rs_k = row_shuffle_k if row_shuffle_k in k_list else max((k for k in k_list if k > 0), default=0)
    linear_bridge_rows: dict[int, CarvingCurveRow] = {}
    for k in k_list:
        if k <= 0:
            continue
        k_path = phase_dir / f"carve_K{k}.json"
        if args.resume and _is_valid_json(k_path):
            print(f"[Exp17B:{phase_name}] Resuming: skipping completed K={k}", flush=True)
            rows_by_k[k] = _read_json(k_path)  # type: ignore[assignment]
            continue

        _check_watchdog(run_start_ts, args.max_minutes, f"{phase_name}:K{k}")
        strip_range = _centered_strip_range(n_layers_expected, k)
        assert strip_range is not None
        print(f"[Exp17B:{phase_name}] Streaming carved K={k} (strip={strip_range})...", flush=True)

        model, _, meta = _load_model_and_tokenizer(
            repo_id,
            strip_layer_range=strip_range,
            device=device,
            dtype=dtype,
            dry=args.dry,
            seed=args.seed,
        )
        try:
            cal_state, cal_metrics = calibrate_carved_cpu_task_agnostic(
                model,
                teacher_cache,
                strip_layer_range=strip_range,
                cal_mode="bias_only",
                steps=cal_steps,
                batch_size=cal_bs,
                micro_batch=cal_mb,
                lr=float(args.cal_lr),
                device=device,
                seed=args.seed + k,
            )
            eval_k = evaluate_stage0b_suite(model, suite, device, save_samples=True)
            row_k = build_carving_curve_row(
                model_id=repo_id,
                k_stripped=k,
                strip_range=list(strip_range),
                deleted_params_b=float(meta["deleted_params_b"]),
                loaded_gb_bf16=float(meta["loaded_gb_bf16"]),
                cal_mode="bias_only",
                trainable_params=int(cal_metrics["trainable_params"]),
                trainable_pct=float(cal_metrics["trainable_pct"]),
                frozen_core_sha256_ok=bool(cal_metrics["frozen_core_sha256_ok"]),
                eval_res=eval_k,
                gate_pass=False,
            )
            rows_by_k[k] = row_k
            _save_and_sync_pt(
                phase_dir / f"cal_state_K{k}_bias_only.pt", cal_state, out_dir, args.s3_sync_prefix
            )
            _save_and_sync_json(k_path, dict(row_k), out_dir, args.s3_sync_prefix)

            # Secondary strictly-linear bridge ablation (when requested or at primary K=8)
            if args.run_linear_bridge or (repo_id == QWEN25_7B_REPO and k == (2 if args.dry else 8)):
                lb_path = phase_dir / f"carve_K{k}_linear_bridge_r16.json"
                if not (args.resume and _is_valid_json(lb_path)):
                    # Reload clean carved weights so norms start fresh
                    del model
                    _cleanup_cuda()
                    model, _, meta = _load_model_and_tokenizer(
                        repo_id,
                        strip_layer_range=strip_range,
                        device=device,
                        dtype=dtype,
                        dry=args.dry,
                        seed=args.seed,
                    )
                    lb_state, lb_metrics = calibrate_carved_cpu_task_agnostic(
                        model,
                        teacher_cache,
                        strip_layer_range=strip_range,
                        cal_mode="linear_bridge_r16",
                        rank=8 if args.dry else 16,
                        steps=cal_steps,
                        batch_size=cal_bs,
                        micro_batch=cal_mb,
                        lr=float(args.cal_lr),
                        device=device,
                        seed=args.seed + 100 + k,
                    )
                    lb_eval = evaluate_stage0b_suite(model, suite, device, save_samples=True)
                    lb_row = build_carving_curve_row(
                        model_id=repo_id,
                        k_stripped=k,
                        strip_range=list(strip_range),
                        deleted_params_b=float(meta["deleted_params_b"]),
                        loaded_gb_bf16=float(meta["loaded_gb_bf16"]),
                        cal_mode="linear_bridge_r16",
                        trainable_params=int(lb_metrics["trainable_params"]),
                        trainable_pct=float(lb_metrics["trainable_pct"]),
                        frozen_core_sha256_ok=bool(lb_metrics["frozen_core_sha256_ok"]),
                        eval_res=lb_eval,
                        gate_pass=False,
                    )
                    linear_bridge_rows[k] = lb_row
                    _save_and_sync_pt(
                        phase_dir / f"cal_state_K{k}_linear_bridge_r16.pt", lb_state, out_dir, args.s3_sync_prefix
                    )
                    _save_and_sync_json(lb_path, dict(lb_row), out_dir, args.s3_sync_prefix)
        finally:
            del model
            _cleanup_cuda()

        if args.cleanup_teacher_hidden and k != planned_rs_k:
            eh = teacher_cache.get("exit_hidden_paths", {}).get(str(strip_range[1]))
            if eh and Path(eh).is_file():
                try:
                    Path(eh).unlink()
                except OSError:
                    pass

    # 3. RowShuffle(Attn) Kill-Switch Control at selected K
    rs_k = row_shuffle_k if row_shuffle_k in rows_by_k else max(k for k in rows_by_k if k > 0)
    rs_path = phase_dir / f"carve_K{rs_k}_row_shuffle.json"
    rs_row: CarvingCurveRow | None = None
    if args.resume and _is_valid_json(rs_path):
        rs_row = _read_json(rs_path)  # type: ignore[assignment]
    else:
        _check_watchdog(run_start_ts, args.max_minutes, f"{phase_name}:row_shuffle_K{rs_k}")
        rs_range = _centered_strip_range(n_layers_expected, rs_k)
        assert rs_range is not None
        model, _, meta = _load_model_and_tokenizer(
            repo_id, strip_layer_range=rs_range, device=device, dtype=dtype, dry=args.dry, seed=args.seed
        )
        try:
            with _temporary_row_shuffle_attention(model, rs_range, seed=args.seed + 999):
                _, rs_metrics = calibrate_carved_cpu_task_agnostic(
                    model,
                    teacher_cache,
                    strip_layer_range=rs_range,
                    cal_mode="bias_only",
                    steps=cal_steps,
                    batch_size=cal_bs,
                    micro_batch=cal_mb,
                    lr=float(args.cal_lr),
                    device=device,
                    seed=args.seed + 555,
                )
                rs_eval = evaluate_stage0b_suite(model, suite, device, save_samples=False)
            rs_row = build_carving_curve_row(
                model_id=repo_id,
                k_stripped=rs_k,
                strip_range=list(rs_range),
                deleted_params_b=float(meta["deleted_params_b"]),
                loaded_gb_bf16=float(meta["loaded_gb_bf16"]),
                cal_mode="row_shuffle_cal",
                trainable_params=int(rs_metrics["trainable_params"]),
                trainable_pct=float(rs_metrics["trainable_pct"]),
                frozen_core_sha256_ok=bool(rs_metrics["frozen_core_sha256_ok"]),
                eval_res=rs_eval,
                gate_pass=False,
            )
            _save_and_sync_json(rs_path, dict(rs_row), out_dir, args.s3_sync_prefix)
        finally:
            del model
            _cleanup_cuda()
        if args.cleanup_teacher_hidden:
            eh = teacher_cache.get("exit_hidden_paths", {}).get(str(rs_range[1]))
            if eh and Path(eh).is_file():
                try:
                    Path(eh).unlink()
                except OSError:
                    pass

    # 4. Evaluate Frozen Stage-0B Gate Verdict
    ordered_rows = [rows_by_k[k] for k in sorted(rows_by_k.keys())]
    if repo_id == QWEN25_7B_REPO:
        target_k = 2 if args.dry else 8
        carved_target = rows_by_k.get(target_k, ordered_rows[-1])
        verdict = evaluate_gate_0b1_qwen25(rows_by_k[0], carved_target)
        best_cal_mode = "bias_only"
        if not verdict["passed"] and target_k in linear_bridge_rows:
            v_lb = evaluate_gate_0b1_qwen25(rows_by_k[0], linear_bridge_rows[target_k])
            if v_lb["passed"]:
                verdict = v_lb
                best_cal_mode = "linear_bridge_r16"
        verdict["best_cal_mode"] = best_cal_mode
        verdict["selected_k_star"] = int(target_k)
        verdict["row_shuffle_cpu_mean"] = None if rs_row is None else float(rs_row["cpu_mean"])
    else:
        verdict = evaluate_gate_0b2_qwen3(
            rows_by_k[0],
            [r for r in ordered_rows if int(r["k_stripped"]) > 0],
            row_shuffle_row=rs_row,
        )
        verdict["best_cal_mode"] = "bias_only"

    payload = {
        "phase": phase_name,
        "model_id": repo_id,
        "dry": bool(args.dry),
        "elapsed_sec": float(time.time() - t0),
        "probe_path": str(probe_path) if probe_path.is_file() else None,
        "teacher_cache_dir": str(cache_dir),
        "rows": ordered_rows,
        "linear_bridge_rows": [linear_bridge_rows[k] for k in sorted(linear_bridge_rows.keys())],
        "row_shuffle_control": rs_row,
        "gate_verdict": verdict,
    }
    _save_and_sync_json(out_dir / f"{phase_name}.json", payload, out_dir, args.s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Full 17B Dual-Cartridge Compositional Runner (Granular Checkpoint + S3 Sync!)
# ---------------------------------------------------------------------------

def _run_full17b_model(
    *,
    phase_name: str,
    stage0b_phase_name: str,
    model_tag: str,
    repo_id: str,
    default_k: int,
    run_depth_ablation: bool,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
    run_start_ts: float,
) -> dict[str, Any]:
    t0 = time.time()
    phase_dir = out_dir / phase_name
    phase_dir.mkdir(parents=True, exist_ok=True)
    stage0_dir = out_dir / stage0b_phase_name
    stage0_json_path = out_dir / f"{stage0b_phase_name}.json"

    # Check Stage-0B gate (strictly enforce in real mode unless --force-full or --dry)
    k_star = int(default_k)
    cal_mode = "bias_only"
    if _is_valid_json(stage0_json_path):
        s0 = _read_json(stage0_json_path)
        verdict = s0.get("gate_verdict", {})
        if not args.dry and not args.force_full and not verdict.get("passed", False):
            print(f"[Exp17B:{phase_name}] Stage-0B gate FAILED -> stopping per Rule 6.", flush=True)
            gated_payload = {
                "phase": phase_name,
                "model_id": repo_id,
                "dry": bool(args.dry),
                "skipped_due_to_stage0b_fail": True,
                "stage0b_verdict": verdict,
                "elapsed_sec": float(time.time() - t0),
            }
            _save_and_sync_json(out_dir / f"{phase_name}.json", gated_payload, out_dir, args.s3_sync_prefix)
            return gated_payload
        if verdict.get("selected_k_star") is not None:
            k_star = int(verdict["selected_k_star"])
        cal_mode = str(verdict.get("best_cal_mode", "bias_only"))

    if repo_id == QWEN3_30B_REPO and args.qwen3_k_star is not None:
        k_star = int(args.qwen3_k_star)

    passages = load_wikitext_passages()
    tokenizer = _load_tokenizer_only(repo_id, args.dry)
    vocab_size = 256 if args.dry else int(len(tokenizer))
    n_layers_expected = 6 if args.dry else (28 if repo_id == QWEN25_7B_REPO else 48)
    strip_range = _centered_strip_range(n_layers_expected, k_star)
    assert strip_range is not None
    l_start, l_end = strip_range

    # Determine induction-head peak for strictly-before-induction placement
    probe_path = stage0_dir / f"{model_tag}_english_probe.json"
    if _is_valid_json(probe_path):
        l_ind_peak = int(_read_json(probe_path).get("l_ind_peak", l_end))
    else:
        l_ind_peak = 3 if args.dry else (14 if repo_id == QWEN25_7B_REPO else 22)

    if args.dry:
        default_layers_a = [l_start, min(l_start + 1, l_end)]
        default_layers_b = list(default_layers_a)
        placements: list[tuple[str, list[int], list[int], list[int]]] = [
            ("early_before_ind", default_layers_a, default_layers_b, [4, 6]),
        ]
        if run_depth_ablation:
            late_l = [max(l_start, l_end - 1), l_end]
            placements.append(("late_after_ind", late_l, late_l, [4]))
            placements.append(("staggered", [l_start], [l_end], [4]))
    else:
        n_facts_list = _parse_int_csv(args.n_facts_list)
        if repo_id == QWEN25_7B_REPO:
            early_l = list(range(l_start, min(l_start + 4, l_ind_peak))) or [l_start]
            late_l = list(range(max(l_start, l_ind_peak), l_end + 1)) or [l_end]
            stag_a = list(range(l_start, min(l_start + 3, l_end)))
            stag_b = list(range(min(l_start + 3, l_end), min(l_start + 6, l_end + 1)))
        else:
            c_end = max(l_start, min(l_start + 7, l_ind_peak - 1, l_end))
            early_l = list(range(l_start, c_end + 1))
            late_l = list(range(max(l_start, l_end - 7), l_end + 1))
            mid = (l_start + c_end) // 2
            stag_a = list(range(l_start, mid + 1))
            stag_b = list(range(mid + 1, min(c_end + 4, l_end + 1))) or [c_end]

        placements = [("early_before_ind", early_l, early_l, n_facts_list)]
        if run_depth_ablation:
            placements.append(("late_after_ind", late_l, late_l, [n_facts_list[0]]))
            placements.append(("staggered", stag_a, stag_b, [n_facts_list[0]]))

    # Load carved model & install calibrated Stage-0B state
    model, _, _ = _load_model_and_tokenizer(
        repo_id, strip_layer_range=strip_range, device=device, dtype=dtype, dry=args.dry, seed=args.seed
    )
    try:
        cal_state_path = stage0_dir / f"cal_state_K{k_star}_{cal_mode}.pt"
        if cal_state_path.is_file():
            cal_state = torch.load(cal_state_path, map_location="cpu", weights_only=True)
            apply_calibration_state(model, cal_state, device=device)
        else:
            # Self-contained fallback calibration if Full 17B is invoked standalone
            cal_chunks = make_wikitext_token_chunks(
                passages[:256], tokenizer, vocab_size,
                n_chunks=6 if args.dry else 64, seq_len=24 if args.dry else 256, seed=args.seed
            )
            tmp_cache = cache_intact_teacher_targets(
                model, cal_chunks, exit_layers=[l_end], out_dir=phase_dir / "fallback_cache",
                top_k=min(128, vocab_size), batch_size=2 if args.dry else 8, device=device
            )
            cal_state, _ = calibrate_carved_cpu_task_agnostic(
                model, tmp_cache, strip_layer_range=strip_range, cal_mode=cal_mode,
                steps=4 if args.dry else 100, batch_size=2 if args.dry else 4, micro_batch=2,
                device=device, seed=args.seed
            )

        pools = extract_5way_bpe_clean_pools(
            tokenizer, vocab_size,
            n_cal=24 if args.dry else 96,
            n_eval=24 if args.dry else 96,
            n_world=24 if args.dry else 500,
            seed=args.seed,
        )
        cpu_suite = build_stage0b_benchmark_suite(
            tokenizer, vocab_size, pools=pools, wikitext_passages=passages,
            n_items=4 if args.dry else int(args.n_items),
            haystack_target_tokens=40 if args.dry else 450,
            seed=args.seed,
        )
        cal_wt_chunks = make_wikitext_token_chunks(
            passages[:256], tokenizer, vocab_size,
            n_chunks=8 if args.dry else 32, seq_len=24 if args.dry else 64, seed=args.seed
        )

        # Wrap all stripped layers with MultiCartridgeSlot once
        all_slots = install_cartridge_slots(model, range(l_start, l_end + 1))

        eval_results: list[dict[str, Any]] = []
        for placement_tag, layers_a, layers_b, ns in placements:
            slots_a = {li: all_slots[li] for li in layers_a}
            slots_b = {li: all_slots[li] for li in layers_b}

            for n_facts in ns:
                eval_path = phase_dir / f"eval_{placement_tag}_N{n_facts}.json"
                if args.resume and _is_valid_json(eval_path):
                    print(f"[Exp17B:{phase_name}] Resuming: skipping {placement_tag} N={n_facts}", flush=True)
                    eval_results.append(_read_json(eval_path))
                    continue

                _check_watchdog(run_start_ts, args.max_minutes, f"{phase_name}:{placement_tag}:N{n_facts}")
                dual_data = build_dual_world_datasets(
                    pools, tokenizer, n_facts=n_facts, cal_wikitext_chunks=cal_wt_chunks, seed=args.seed + n_facts
                )
                d_ff = _dff_for_n_facts(n_facts, args.dry)
                steps, lr, bs = _steps_lr_bs_for_n_facts(n_facts, args.dry, args)

                # --- Cartridge A (World A ONLY, granular checkpoint + S3 sync!) ---
                cart_a_path = phase_dir / f"cart_{placement_tag}_N{n_facts}_A.pt"
                if args.resume and cart_a_path.is_file():
                    carts_a = _load_cartridge_dict(cart_a_path, device)
                else:
                    carts_a, tr_a = train_isolated_rom_cartridge(
                        model, slots_a, "A",
                        dual_data["world_a_train"], dual_data["world_a_direct"], dual_data["bg_chunks"],
                        d_ff=d_ff, steps=steps, batch_size=bs, lr=lr, device=device, seed=args.seed + 1001 + n_facts
                    )
                    _save_cartridge_dict(cart_a_path, carts_a, out_dir, args.s3_sync_prefix)
                    _save_and_sync_json(
                        phase_dir / f"train_{placement_tag}_N{n_facts}_A.json", tr_a, out_dir, args.s3_sync_prefix
                    )

                # --- Cartridge B (World B ONLY, granular checkpoint + S3 sync!) ---
                cart_b_path = phase_dir / f"cart_{placement_tag}_N{n_facts}_B.pt"
                if args.resume and cart_b_path.is_file():
                    carts_b = _load_cartridge_dict(cart_b_path, device)
                else:
                    carts_b, tr_b = train_isolated_rom_cartridge(
                        model, slots_b, "B",
                        dual_data["world_b_train"], dual_data["world_b_direct"], dual_data["bg_chunks"],
                        d_ff=d_ff, steps=steps, batch_size=bs, lr=lr, device=device, seed=args.seed + 2002 + n_facts
                    )
                    _save_cartridge_dict(cart_b_path, carts_b, out_dir, args.s3_sync_prefix)
                    _save_and_sync_json(
                        phase_dir / f"train_{placement_tag}_N{n_facts}_B.json", tr_b, out_dir, args.s3_sync_prefix
                    )

                res = evaluate_dual_cartridge_von_neumann(
                    model,
                    all_slots,
                    carts_a,
                    carts_b,
                    dual_data,
                    cpu_suite,
                    device,
                    model_id=repo_id,
                    k_stripped=k_star,
                    placement_tag=placement_tag,
                    seed=args.seed + n_facts,
                )
                _save_and_sync_json(eval_path, dict(res), out_dir, args.s3_sync_prefix)
                eval_results.append(dict(res))

                del carts_a, carts_b
                _cleanup_cuda()

        # --- In-Context RAG Baseline on Calibrated Carved CPU (unplugged) ---
        rag_path = phase_dir / "rag_carved.json"
        if args.resume and _is_valid_json(rag_path):
            rag_res = _read_json(rag_path)
        else:
            for sl in all_slots.values():
                sl.unplug_all()
            rag_ns = (2, 4, 6) if args.dry else tuple(_parse_int_csv(args.n_facts_list))
            max_rag_n = max(rag_ns)
            dual_max = build_dual_world_datasets(
                pools, tokenizer, n_facts=max_rag_n, cal_wikitext_chunks=cal_wt_chunks, seed=args.seed + 900
            )
            rag_res = run_in_context_rag_baseline(
                model,
                tokenizer,
                dual_max,
                n_facts_list=rag_ns,
                n_eval_queries=3 if args.dry else 32,
                n_timing_runs=2 if args.dry else 30,
                device=device,
                seed=args.seed + 900,
            )
            _save_and_sync_json(rag_path, rag_res, out_dir, args.s3_sync_prefix)

        payload = {
            "phase": phase_name,
            "model_id": repo_id,
            "k_stripped": int(k_star),
            "strip_range": [int(l_start), int(l_end)],
            "l_ind_peak": int(l_ind_peak),
            "cal_mode": cal_mode,
            "dry": bool(args.dry),
            "elapsed_sec": float(time.time() - t0),
            "cartridge_evals": eval_results,
            "rag_baseline": rag_res,
        }
        _save_and_sync_json(out_dir / f"{phase_name}.json", payload, out_dir, args.s3_sync_prefix)
        return payload
    finally:
        del model
        _cleanup_cuda()
        _maybe_evict(repo_id, phase_name, args.dry, args.no_evict)


# ---------------------------------------------------------------------------
# Baselines Phase: Matched-VRAM Dense + LoRA & Intact Ceiling RAG
# ---------------------------------------------------------------------------

def _run_baselines_lora(
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
    run_start_ts: float,
) -> dict[str, Any]:
    t0 = time.time()
    phase_dir = out_dir / "baselines_lora"
    phase_dir.mkdir(parents=True, exist_ok=True)
    passages = load_wikitext_passages()

    specs = [
        ("qwen3_4b_lora", QWEN3_4B_REPO, [1, 2] if args.dry else list(range(14, 22)), False),
        ("qwen25_7b_intact_lora", QWEN25_7B_REPO, [1, 2] if args.dry else list(range(10, 18)), True),
    ]
    results: dict[str, Any] = {}

    for tag, repo_id, lora_layers, also_rag in specs:
        res_path = phase_dir / f"{tag}.json"
        if args.resume and _is_valid_json(res_path):
            print(f"[Exp17B:baselines_lora] Resuming: skipping {tag}", flush=True)
            results[tag] = _read_json(res_path)
            continue

        _check_watchdog(run_start_ts, args.max_minutes, f"baselines_lora:{tag}")
        model, tokenizer, meta = _load_model_and_tokenizer(
            repo_id, strip_layer_range=None, device=device, dtype=dtype, dry=args.dry, seed=args.seed + 77
        )
        try:
            vocab_size = 256 if args.dry else int(len(tokenizer))
            pools = extract_5way_bpe_clean_pools(
                tokenizer, vocab_size,
                n_cal=24 if args.dry else 96,
                n_eval=24 if args.dry else 96,
                n_world=24 if args.dry else 500,
                seed=args.seed,
            )
            cpu_suite = build_stage0b_benchmark_suite(
                tokenizer, vocab_size, pools=pools, wikitext_passages=passages,
                n_items=4 if args.dry else int(args.n_items),
                haystack_target_tokens=40 if args.dry else 450,
                seed=args.seed,
            )
            n_facts_lora = 4 if args.dry else 50
            dual_data = build_dual_world_datasets(
                pools, tokenizer, n_facts=n_facts_lora, seed=args.seed + 700
            )
            lora_res = run_dense_lora_baseline(
                model,
                tokenizer,
                dual_data,
                cpu_suite,
                lora_layers=lora_layers,
                rank=4 if args.dry else 16,
                steps=4 if args.dry else 400,
                batch_size=4 if args.dry else 16,
                lr=1e-2 if args.dry else 1e-3,
                device=device,
                seed=args.seed + 700,
            )
            entry: dict[str, Any] = {
                "model_id": repo_id,
                "loaded_gb_bf16": float(meta["loaded_gb_bf16"]),
                "lora": lora_res,
            }
            if also_rag:
                rag_ns = (2, 4, 6) if args.dry else tuple(_parse_int_csv(args.n_facts_list))
                dual_rag = build_dual_world_datasets(
                    pools, tokenizer, n_facts=max(rag_ns), seed=args.seed + 900
                )
                entry["intact_rag"] = run_in_context_rag_baseline(
                    model,
                    tokenizer,
                    dual_rag,
                    n_facts_list=rag_ns,
                    n_eval_queries=3 if args.dry else 32,
                    n_timing_runs=2 if args.dry else 30,
                    device=device,
                    seed=args.seed + 900,
                )
            _save_and_sync_json(res_path, entry, out_dir, args.s3_sync_prefix)
            results[tag] = entry
        finally:
            del model
            _cleanup_cuda()
            _maybe_evict(repo_id, tag, args.dry, args.no_evict)

    payload = {
        "phase": "baselines_lora",
        "dry": bool(args.dry),
        "elapsed_sec": float(time.time() - t0),
        "models": results,
    }
    _save_and_sync_json(out_dir / "baselines_lora.json", payload, out_dir, args.s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 17B: Working von Neumann Language Machine (CPU x ROM Compositional Hot-Swapping)"
    )
    p.add_argument("--out-dir", required=True, help="Output directory for atomic JSONs and checkpoints")
    p.add_argument("--device", default="auto", help="Device: auto, cuda, cpu")
    p.add_argument("--dtype", default="auto", help="Compute dtype: auto, bfloat16, float32")
    p.add_argument(
        "--phases",
        nargs="+",
        default=None,
        help=f"Phases to run (subset of {','.join(VALID_PHASES)}; default: all)",
    )
    p.add_argument("--stage0-only", action="store_true", help="Run only Stage 0B gates (stage0b_qwen25 + stage0b_qwen3)")
    p.add_argument("--resume", action="store_true", help="Skip completed phases, carving depths K, cartridges, and baselines")
    p.add_argument("--dry", action="store_true", help="Fast zero-network synthetic CPU end-to-end run")
    p.add_argument("--force-full", action="store_true", help="Run Full 17B phases even if Stage-0B gate did not pass")
    p.add_argument("--max-minutes", type=float, default=360.0, help="Graceful watchdog wall-clock limit (min)")
    p.add_argument("--no-evict", action="store_true", help="Do not evict HF Hub caches after model finishes")
    p.add_argument("--s3-sync-prefix", type=str, default=None, help="Optional s3://bucket/prefix for immediate per-unit sync")
    p.add_argument("--qwen25-k-list", type=str, default="0,8,12", help="Comma-separated K depths for Qwen2.5-7B")
    p.add_argument("--qwen3-k-list", type=str, default="0,8,16,24,32,40", help="Comma-separated K depths for Qwen3-30B-A3B")
    p.add_argument("--qwen3-k-star", type=int, default=None, help="Manual override for Qwen3-30B K* in full17b_qwen3")
    p.add_argument("--n-facts-list", type=str, default="50,200,500", help="Comma-separated fact counts N for Full 17B")
    p.add_argument("--n-items", type=int, default=64, help="Items per Stage-0B CPU task")
    p.add_argument("--cal-steps", type=int, default=250, help="Stage-0B distillation calibration steps")
    p.add_argument("--cal-batch-size", type=int, default=4, help="Stage-0B effective batch size")
    p.add_argument("--cal-micro-batch", type=int, default=2, help="Stage-0B micro-batch size")
    p.add_argument("--cal-lr", type=float, default=3e-3, help="Stage-0B calibration learning rate")
    p.add_argument("--cartridge-steps", type=int, default=0, help="Override cartridge steps (0 = auto 400/800/1200)")
    p.add_argument("--run-linear-bridge", action="store_true", help="Also run linear_bridge_r16 ablation at every K")
    p.add_argument("--cleanup-teacher-hidden", action="store_true", help="Delete exit_hidden_L*.pt after each K finishes")
    p.add_argument("--include-hotpot-hf", action="store_true", help="Include real HF hotpot_qa bridge eval on GPU")
    p.add_argument("--seed", type=int, default=17042, help="Master random seed")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    run_start_ts = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device, args.dry)
    phases = _parse_phases(args.phases, args.stage0_only)

    summary: Exp17Summary = Exp17Summary(
        schema_version=SCHEMA_VERSION,
        experiment="exp17b_von_neumann",
        dry=bool(args.dry),
        stage0=all(p.startswith("stage0b_") for p in phases),
        device=str(device),
        dtype=str(dtype),
        elapsed_sec=0.0,
        verdicts={},
        phases={},
    )

    def _flush_summary() -> None:
        summary["elapsed_sec"] = float(time.time() - run_start_ts)
        validate_exp17_payload(dict(summary), "exp17b_von_neumann")
        _save_and_sync_json(out_dir / "summary.json", dict(summary), out_dir, args.s3_sync_prefix)

    try:
        for phase in phases:
            phase_json = out_dir / f"{phase}.json"
            if args.resume and _is_valid_json(phase_json):
                print(f"[Exp17B] Resuming: skipping completed phase {phase!r}", flush=True)
                loaded = _read_json(phase_json)
                summary["phases"][phase] = loaded
                if "gate_verdict" in loaded:
                    summary["verdicts"][phase] = loaded["gate_verdict"]
                _flush_summary()
                continue

            _check_watchdog(run_start_ts, args.max_minutes, phase)
            print(f"[Exp17B] Starting phase {phase!r} (dry={args.dry}, device={device}, dtype={dtype})...", flush=True)

            if phase == "stage0b_qwen25":
                ks = [0, 2, 4] if args.dry else _parse_int_csv(args.qwen25_k_list)
                payload = _run_stage0b_model(
                    phase_name=phase,
                    model_tag="qwen25_7b",
                    repo_id=QWEN25_7B_REPO,
                    k_list=ks,
                    row_shuffle_k=2 if args.dry else 8,
                    out_dir=out_dir,
                    device=device,
                    dtype=dtype,
                    args=args,
                    run_start_ts=run_start_ts,
                )
                summary["verdicts"][phase] = payload.get("gate_verdict", {})
            elif phase == "stage0b_qwen3":
                ks = [0, 2, 4] if args.dry else _parse_int_csv(args.qwen3_k_list)
                payload = _run_stage0b_model(
                    phase_name=phase,
                    model_tag="qwen3_30b",
                    repo_id=QWEN3_30B_REPO,
                    k_list=ks,
                    row_shuffle_k=2 if args.dry else 24,
                    out_dir=out_dir,
                    device=device,
                    dtype=dtype,
                    args=args,
                    run_start_ts=run_start_ts,
                )
                summary["verdicts"][phase] = payload.get("gate_verdict", {})
            elif phase == "full17b_qwen25":
                payload = _run_full17b_model(
                    phase_name=phase,
                    stage0b_phase_name="stage0b_qwen25",
                    model_tag="qwen25_7b",
                    repo_id=QWEN25_7B_REPO,
                    default_k=2 if args.dry else 8,
                    run_depth_ablation=True,
                    out_dir=out_dir,
                    device=device,
                    dtype=dtype,
                    args=args,
                    run_start_ts=run_start_ts,
                )
            elif phase == "full17b_qwen3":
                payload = _run_full17b_model(
                    phase_name=phase,
                    stage0b_phase_name="stage0b_qwen3",
                    model_tag="qwen3_30b",
                    repo_id=QWEN3_30B_REPO,
                    default_k=2 if args.dry else 24,
                    run_depth_ablation=False,
                    out_dir=out_dir,
                    device=device,
                    dtype=dtype,
                    args=args,
                    run_start_ts=run_start_ts,
                )
            elif phase == "baselines_lora":
                payload = _run_baselines_lora(out_dir, device, dtype, args, run_start_ts)
            else:
                raise ValueError(f"Unknown phase: {phase!r}")

            summary["phases"][phase] = payload
            _flush_summary()
            print(f"[Exp17B] Completed phase {phase!r} in {payload.get('elapsed_sec', 0.0):.1f}s", flush=True)
    except _WatchdogExceeded as exc:
        print(str(exc), flush=True)
        summary["verdicts"]["watchdog_triggered"] = True
        summary["verdicts"]["watchdog_message"] = str(exc)

    _flush_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
