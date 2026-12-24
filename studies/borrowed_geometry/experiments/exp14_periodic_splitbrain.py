#!/usr/bin/env python3
"""Exp 14 ("The Periodic Table of Platonic Operators, MoE Purification, Seeded Epitaxy & Split-Brain CPU/ROM").

Interrupt-safe, resumable runner:

  - Phase 14A (``14a`` — MoE Purification, Frozen Random-Router Control, Seeded Epitaxy, Crystal Symbiosis):
      1. Train 3 matched compilers on ``unified_4primitive_stream`` (``60M`` tok, ``d=512``):
           - ``dense_4prim`` (``TinyCompilerLM``)
           - ``moe_learned_4prim`` (``TinyMoECompilerLM(..., freeze_router=False)``)
           - ``moe_frozen_router_4prim`` (``TinyMoECompilerLM(..., freeze_router=True)``)
         Strip FFNs/MoEs (``attn_only``) and compare crystallization curves (``min_P_max_ind``)
         + frozen transfer on ``c1a, c2, l4b, p2``.
      2. **Seeded Epitaxy:** Train ``ar_assoc_d512``, extract top-2 induction heads, then train
         ``ar_assoc_d1024_unseeded`` vs ``ar_assoc_d1024_seeded`` (implanting top-2 heads
         via ``implant_stage2_heads``) for ``60M`` tok and compare ``min_P_max_ind`` +
         frozen transfer on ``c1a, c2, l4b``.
      3. **Crystal Symbiosis:** Linearly couple frozen ``dense_4prim`` and ``moe_learned_4prim``
         attn-only crystals on ``c1a, c2, p2``.

  - Phase 14B (``14b`` — CPU/ROM 2x2 Language Dissociation + Split-Brain Domain MLP Graft):
      1. ``evaluate_language_cpu_rom_2x2`` on:
           - ``allenai/OLMoE-1B-7B-0924`` (``intact`` vs ``L4..11 attn_only`` vs ``L0..15 attn_only``)
           - ``Qwen/Qwen2.5-7B`` (``intact`` vs ``L10..17 attn_only``)
      2. ``SplitBrainDomainGraftModel`` on frozen ``Qwen/Qwen3-30B-A3B Attn-Only`` (``L16..23``)
         vs ``RowShuffle(Attn-Only) + Graft`` vs ``Pure Attn-Only (no MLP)`` on ``p2`` (Lorenz-63),
         ``t1_billiards``, and ``t2_friction``.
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

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    ScalarRMSMatcher,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
)
from studies.borrowed_geometry.lib.exp10_compiler import (
    STREAM_GENERATORS_V2,
    default_exp10_config,
)
from studies.borrowed_geometry.lib.exp11_compiler import (
    d1024_exp11_config,
    probe_per_head_circuit_scores,
)
from studies.borrowed_geometry.lib.exp13_depth_tropical import (
    ElasticBilliardsTask,
    StickSlipFrictionTask,
)
from studies.borrowed_geometry.lib.exp14_periodic_splitbrain import (
    SplitBrainDomainGraftModel,
    TinyMoECompilerLM,
    evaluate_crystal_symbiosis,
    evaluate_language_cpu_rom_2x2,
    implant_stage2_heads,
    strip_compiler_ffns_inplace,
    train_compiler_exp14,
    unified_4primitive_stream,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextBilinearRegressionTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = ("14a", "14b")

OLMOE_REPO = "allenai/OLMoE-1B-7B-0924"
QWEN7B_REPO = "Qwen/Qwen2.5-7B"
QWEN3_30B_REPO = "Qwen/Qwen3-30B-A3B"

PHASE14A_4PRIM_TASKS: tuple[str, ...] = ("c1a", "c2", "l4b", "p2")
PHASE14A_EPITAXY_TASKS: tuple[str, ...] = ("c1a", "c2", "l4b")
PHASE14A_SYMBIOSIS_TASKS: tuple[str, ...] = ("c1a", "c2", "p2")
PHASE14B_GRAFT_TASKS: tuple[str, ...] = ("p2", "t1_billiards", "t2_friction")

_PHYSICS_POOL_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# IO, Watchdog, Memory & Cache Helpers
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
    os.replace(tmp_path, path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        return len(_read_json(path)) > 0
    except Exception:
        return False


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    key = dtype_str.strip().lower()
    if key == "bfloat16":
        if device.type == "cpu":
            return torch.float32
        return torch.bfloat16
    if key == "float32":
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_str!r}; expected 'bfloat16' or 'float32'")


def _watchdog_expired(run_start_ts: float, max_minutes: float, context: str) -> bool:
    if max_minutes <= 0.0:
        return False
    elapsed_min = (time.time() - run_start_ts) / 60.0
    if elapsed_min >= max_minutes:
        print(
            f"[Exp14 Watchdog] Elapsed {elapsed_min:.1f} min >= --max-minutes={max_minutes:.1f} "
            f"before {context}; stopping gracefully (re-run with --resume).",
            flush=True,
        )
        return True
    return False


def _maybe_evict(repo_id: str, tag: str, dry: bool, no_evict: bool) -> None:
    if dry or no_evict:
        return
    free_gb = evict_hf_model_cache(repo_id)
    print(f"[Exp14 Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


# ---------------------------------------------------------------------------
# Task & Training Helpers
# ---------------------------------------------------------------------------

def _make_task(task_key: str, dry: bool, for_train: bool = False) -> Any:
    if task_key == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_key == "c2":
        return InContextLDSTask(d=6, rho=0.98)
    if task_key == "l4b":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if "p2" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["p2"] = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _PHYSICS_POOL_CACHE["p2"]
        return HaarLorenz63Task(pool_size=0)
    if task_key == "t1_billiards":
        if dry:
            return ElasticBilliardsTask(aux_points=32, pool_size=0)
        if for_train:
            if "t1_billiards" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["t1_billiards"] = ElasticBilliardsTask(
                    pool_size=4096, pool_length=32
                )
            return _PHYSICS_POOL_CACHE["t1_billiards"]
        return ElasticBilliardsTask(pool_size=0)
    if task_key == "t2_friction":
        if dry:
            return StickSlipFrictionTask(aux_points=32, pool_size=0)
        if for_train:
            if "t2_friction" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["t2_friction"] = StickSlipFrictionTask(
                    pool_size=4096, pool_length=32
                )
            return _PHYSICS_POOL_CACHE["t2_friction"]
        return StickSlipFrictionTask(pool_size=0)
    raise ValueError(f"Unknown task_key: {task_key!r}")


def _make_transfer_cfg(
    *,
    loss_kind: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
) -> TrainConfig:
    total_steps = 2 if dry else int(steps)
    bs = min(4, int(batch_size)) if dry else int(batch_size)
    eval_lengths = (4, 8) if dry else (16, 32, 64)
    eval_n = 4 if dry else 256
    eval_bs = 4 if dry else min(int(batch_size), 32)
    tmin, tmax = (4, 8) if dry else (4, 16)
    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        train_min_len=tmin,
        train_max_len=tmax,
        eval_lengths=eval_lengths,
        eval_every=total_steps,
        eval_samples_per_length=eval_n,
        eval_batch_size=eval_bs,
        log_every=total_steps,
        warmup_steps=1 if dry else min(200, max(1, total_steps // 10)),
        loss_kind=str(loss_kind),
    )


def _eval_slice_on_tasks(
    backbone: torch.nn.Module,
    task_keys: Sequence[str],
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tk in task_keys:
        train_task = _make_task(tk, dry=dry, for_train=True)
        eval_task = _make_task(tk, dry=dry, for_train=False)
        loss_kind = str(getattr(train_task, "loss_kind", "mse"))
        wrapper = LinearTransferModel(
            backbone,
            train_task.input_dim,
            train_task.output_dim,
            loss_kind=loss_kind,
            stats_matcher=ScalarRMSMatcher(1.0),
            init_seed=seed,
        )
        tcfg = _make_transfer_cfg(
            loss_kind=loss_kind, steps=steps, batch_size=batch_size, lr=lr, seed=seed, dry=dry
        )
        summary = train_transfer(wrapper, train_task, tcfg, device=device, verbose=not dry, eval_task=eval_task)
        out[tk] = summary["final_eval"]
    return out


# ---------------------------------------------------------------------------
# Phase 14A: MoE Purification, Frozen Random-Router, Seeded Epitaxy, Symbiosis
# ---------------------------------------------------------------------------

def _run_phase14a(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    resume: bool,
    dry: bool,
    run_start_ts: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_dir = out_dir / "phase14a"
    phase_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"four_primitive": {}, "seeded_epitaxy": {}, "crystal_symbiosis": {}}

    # Config sizes: full (d=512, 8L, 8H, 60M tok) vs --dry (d=32, 2L, 4H, 2 steps)
    if dry:
        cfg_small = CompilerConfig(
            n_layers=2, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
            vocab_size=64, max_seq_len=64,
        )
        cfg_wide = CompilerConfig(
            n_layers=2, hidden_size=64, n_heads=8, head_dim=8, ffn_size=128,
            vocab_size=64, max_seq_len=64,
        )
        seq_len = 32
        batch_size = 4
        total_tokens_4prim = 2 * batch_size * seq_len
        total_tokens_epi = 2 * batch_size * seq_len
        ckpt_every = 2
        n_experts, top_k = 4, 2
        probe_kwargs = {"batch_size": 2, "repeat_lens": (5, 7)}
        transfer_steps = 2
    else:
        cfg_small = default_exp10_config()
        cfg_wide = d1024_exp11_config()
        seq_len = 256
        batch_size = 64
        total_tokens_4prim = 60_000_000
        total_tokens_epi = 60_000_000
        ckpt_every = 300
        n_experts, top_k = 16, 2
        probe_kwargs = {"batch_size": 16, "repeat_lens": (17, 31, 47)}
        transfer_steps = 1500

    # 1. Three matched compilers on unified_4primitive_stream
    arms_4prim: list[tuple[str, Any]] = [
        ("dense_4prim", lambda: TinyCompilerLM(cfg_small, init_seed=1401)),
        (
            "moe_learned_4prim",
            lambda: TinyMoECompilerLM(
                d_model=cfg_small.hidden_size,
                n_layers=cfg_small.n_layers,
                n_heads=cfg_small.n_heads,
                vocab_size=cfg_small.vocab_size,
                n_experts=n_experts,
                top_k=top_k,
                freeze_router=False,
                ffn_size=cfg_small.ffn_size,
                max_seq_len=cfg_small.max_seq_len,
                init_seed=1401,
            ),
        ),
        (
            "moe_frozen_router_4prim",
            lambda: TinyMoECompilerLM(
                d_model=cfg_small.hidden_size,
                n_layers=cfg_small.n_layers,
                n_heads=cfg_small.n_heads,
                vocab_size=cfg_small.vocab_size,
                n_experts=n_experts,
                top_k=top_k,
                freeze_router=True,
                ffn_size=cfg_small.ffn_size,
                max_seq_len=cfg_small.max_seq_len,
                init_seed=1401,
            ),
        ),
    ]

    trained_attn_slices: dict[str, FrozenCompilerSlice] = {}

    for arm_name, build_fn in arms_4prim:
        res_path = phase_dir / f"{arm_name}.json"
        if resume and _is_valid_json(res_path):
            results["four_primitive"][arm_name] = _read_json(res_path)
            continue
        if _watchdog_expired(run_start_ts, max_minutes, f"14a/{arm_name}"):
            return results

        model = build_fn()
        model, train_metrics = train_compiler_exp14(
            model,
            unified_4primitive_stream,
            total_tokens=total_tokens_4prim,
            batch_size=batch_size,
            device=device,
            dtype=compute_dtype,
            seed=1401,
            seq_len=seq_len,
            ckpt_dir=phase_dir / "ckpts",
            ckpt_every=ckpt_every,
            run_name=arm_name,
            probe_kwargs=probe_kwargs,
            verbose=not dry,
        )

        # Strip FFNs/MoEs -> Pure-Attention Crystal
        attn_slice = FrozenCompilerSlice(
            model, start=0, end=cfg_small.n_layers, compute_dtype=compute_dtype
        ).to(device)
        strip_stats = strip_compiler_ffns_inplace(attn_slice)

        transfer_res = _eval_slice_on_tasks(
            attn_slice,
            PHASE14A_4PRIM_TASKS,
            device=device,
            steps=transfer_steps,
            batch_size=32,
            lr=3e-3,
            seed=1411,
            dry=dry,
        )

        payload = {
            "arm": arm_name,
            "train": train_metrics,
            "strip_stats": strip_stats,
            "attn_only_transfer": transfer_res,
        }
        _write_json_atomic(res_path, payload)
        results["four_primitive"][arm_name] = payload

        if arm_name in ("dense_4prim", "moe_learned_4prim"):
            trained_attn_slices[arm_name] = attn_slice.cpu()

        del model
        _cleanup_cuda()

    # 2. Seeded Epitaxy (d512 -> d1024)
    epitaxy_path = phase_dir / "seeded_epitaxy.json"
    if resume and _is_valid_json(epitaxy_path):
        results["seeded_epitaxy"] = _read_json(epitaxy_path)
    elif not _watchdog_expired(run_start_ts, max_minutes, "14a/seeded_epitaxy"):
        assoc_fn = STREAM_GENERATORS_V2["assoc_recall"]

        def _assoc_stream(bs: int, sl: int, seed: int, vocab_size: int) -> torch.Tensor:
            return assoc_fn(bs, sl, vocab_size=vocab_size, rng=seed)

        # Step 2a: Train source ar_assoc_d512 and extract top-2 induction heads
        src_model = TinyCompilerLM(cfg_small, init_seed=1421)
        src_model, src_metrics = train_compiler_exp14(
            src_model,
            _assoc_stream,
            total_tokens=total_tokens_epi,
            batch_size=batch_size,
            device=device,
            dtype=compute_dtype,
            seed=1421,
            seq_len=seq_len,
            ckpt_dir=phase_dir / "ckpts",
            ckpt_every=ckpt_every,
            run_name="ar_assoc_d512_donor",
            probe_kwargs=probe_kwargs,
            verbose=not dry,
        )
        head_scores = probe_per_head_circuit_scores(
            src_model, device=device, seed=1421, **probe_kwargs
        )["induction"]
        ranked = sorted(
            [
                (li, hi, float(head_scores[li][hi]))
                for li in range(cfg_small.n_layers)
                for hi in range(cfg_small.n_heads)
            ],
            key=lambda x: (-x[2], x[0], x[1]),
        )
        top2_heads = [(li, hi) for li, hi, _ in ranked[:2]]

        # Step 2b: Train ar_assoc_d1024_unseeded vs ar_assoc_d1024_seeded
        epi_res: dict[str, Any] = {
            "donor_d512": src_metrics,
            "implanted_heads": [[li, hi] for li, hi in top2_heads],
        }
        wide_bs = max(2, batch_size // 2) if not dry else batch_size
        for tag, do_seed in (("ar_assoc_d1024_unseeded", False), ("ar_assoc_d1024_seeded", True)):
            wide_model = TinyCompilerLM(cfg_wide, init_seed=1422)
            if do_seed:
                implant_stage2_heads(wide_model, src_model, top2_heads, freeze_implanted=True)
            wide_model, wide_metrics = train_compiler_exp14(
                wide_model,
                _assoc_stream,
                total_tokens=total_tokens_epi,
                batch_size=wide_bs,
                device=device,
                dtype=compute_dtype,
                seed=1422,
                seq_len=seq_len,
                ckpt_dir=phase_dir / "ckpts",
                ckpt_every=ckpt_every,
                run_name=tag,
                probe_kwargs=probe_kwargs,
                verbose=not dry,
            )
            wide_slice = FrozenCompilerSlice(
                wide_model, start=0, end=cfg_wide.n_layers, compute_dtype=compute_dtype
            ).to(device)
            strip_compiler_ffns_inplace(wide_slice)
            wide_transfer = _eval_slice_on_tasks(
                wide_slice,
                PHASE14A_EPITAXY_TASKS,
                device=device,
                steps=transfer_steps,
                batch_size=32,
                lr=3e-3,
                seed=1425,
                dry=dry,
            )
            epi_res[tag] = {"train": wide_metrics, "attn_only_transfer": wide_transfer}
            del wide_model, wide_slice
            _cleanup_cuda()

        del src_model
        _cleanup_cuda()
        _write_json_atomic(epitaxy_path, epi_res)
        results["seeded_epitaxy"] = epi_res

    # 3. Crystal Symbiosis (reload ckpts on --resume if needed)
    symb_path = phase_dir / "crystal_symbiosis.json"
    if resume and _is_valid_json(symb_path):
        results["crystal_symbiosis"] = _read_json(symb_path)
    elif not _watchdog_expired(run_start_ts, max_minutes, "14a/crystal_symbiosis"):
        arm_builders = dict(arms_4prim)
        for req_arm in ("dense_4prim", "moe_learned_4prim"):
            if req_arm not in trained_attn_slices:
                ckpt_file = phase_dir / "ckpts" / f"ckpt_{req_arm}.pt"
                if ckpt_file.is_file():
                    ckpt_data = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                    reloaded = arm_builders[req_arm]()
                    reloaded.load_state_dict(ckpt_data["model_state_dict"], strict=True)
                    sl = FrozenCompilerSlice(
                        reloaded, start=0, end=cfg_small.n_layers, compute_dtype=compute_dtype
                    )
                    strip_compiler_ffns_inplace(sl)
                    trained_attn_slices[req_arm] = sl
                    del reloaded

        if "dense_4prim" in trained_attn_slices and "moe_learned_4prim" in trained_attn_slices:
            symb_train_tasks = {
                tk: _make_task(tk, dry=dry, for_train=True) for tk in PHASE14A_SYMBIOSIS_TASKS
            }
            symb_eval_tasks = {
                tk: _make_task(tk, dry=dry, for_train=False) for tk in PHASE14A_SYMBIOSIS_TASKS
            }
            symb_res = evaluate_crystal_symbiosis(
                trained_attn_slices["dense_4prim"],
                trained_attn_slices["moe_learned_4prim"],
                symb_train_tasks,
                eval_tasks=symb_eval_tasks,
                device=device,
                steps=transfer_steps,
                batch_size=32,
                lr=3e-3,
                seed=1431,
                dry=dry,
            )
            _write_json_atomic(symb_path, symb_res)
            results["crystal_symbiosis"] = symb_res

    return results


# ---------------------------------------------------------------------------
# Phase 14B: 2x2 Language CPU/ROM Dissociation + Split-Brain Domain MLP Graft
# ---------------------------------------------------------------------------

def _ensure_dry_hf_models(out_dir: Path) -> dict[str, Path]:
    """Create tiny 4-layer HF safetensors checkpoints on disk for --dry mode."""
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    dry_root = out_dir / "_dry_models"
    dry_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {
        "olmoe": dry_root / "olmoe_tiny",
        "qwen25_7b": dry_root / "qwen25_7b_tiny",
        "qwen3_30b": dry_root / "qwen3_30b_tiny",
    }

    for key, seed_val in (("olmoe", 1451), ("qwen3_30b", 1453)):
        if not (paths[key] / "config.json").is_file():
            torch.manual_seed(seed_val)
            cfg = Qwen3MoeConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                moe_intermediate_size=16,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_experts=4,
                num_experts_per_tok=2,
                decoder_sparse_step=1,
                max_position_embeddings=256,
            )
            Qwen3MoeForCausalLM(cfg).eval().save_pretrained(paths[key], safe_serialization=True)

    if not (paths["qwen25_7b"] / "config.json").is_file():
        torch.manual_seed(1452)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        LlamaForCausalLM(cfg).eval().save_pretrained(paths["qwen25_7b"], safe_serialization=True)

    return paths


def _run_phase14b(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    resume: bool,
    dry: bool,
    no_evict: bool,
    run_start_ts: float,
    max_minutes: float,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    phase_dir = out_dir / "phase14b"
    phase_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"language_cpu_rom_2x2": {}, "split_brain_graft": {}}
    dry_models = _ensure_dry_hf_models(out_dir) if dry else None

    # 1. 2x2 Language Dissociation (OLMoE-1B-7B + Qwen2.5-7B)
    lang_specs: list[dict[str, Any]] = [
        {
            "key": "olmoe_1b_7b",
            "repo_id": OLMOE_REPO,
            "dry_key": "olmoe",
            "ranges": (
                [("L1_2", (1, 2)), ("L0_3", (0, 3))]
                if dry
                else [("L4_11", (4, 11)), ("L0_15", (0, 15))]
            ),
        },
        {
            "key": "qwen25_7b",
            "repo_id": QWEN7B_REPO,
            "dry_key": "qwen25_7b",
            "ranges": [("L1_2", (1, 2))] if dry else [("L10_17", (10, 17))],
        },
    ]

    for spec in lang_specs:
        res_path = phase_dir / f"cpu_rom_2x2_{spec['key']}.json"
        if resume and _is_valid_json(res_path):
            results["language_cpu_rom_2x2"][spec["key"]] = _read_json(res_path)
            continue
        if _watchdog_expired(run_start_ts, max_minutes, f"14b/{spec['key']}"):
            return results

        src = dry_models[spec["dry_key"]] if (dry and dry_models is not None) else spec["repo_id"]
        hf_model = AutoModelForCausalLM.from_pretrained(str(src), dtype=compute_dtype).to(device)
        hf_model.eval()
        tokenizer = None if dry else AutoTokenizer.from_pretrained(str(src))

        model_res: dict[str, Any] = {"model": str(spec["repo_id"]), "runs": {}}
        for r_tag, (l_start, l_end) in spec["ranges"]:
            model_res["runs"][r_tag] = evaluate_language_cpu_rom_2x2(
                hf_model,
                tokenizer,
                device=device,
                attn_only_layer_range=(l_start, l_end),
                n_cpu_items=4 if dry else 32,
                seed=14042,
            )

        _write_json_atomic(res_path, model_res)
        results["language_cpu_rom_2x2"][spec["key"]] = model_res

        del hf_model, tokenizer
        _cleanup_cuda()
        _maybe_evict(spec["repo_id"], f"14b_{spec['key']}", dry=dry, no_evict=no_evict)

    # 2. Split-Brain Domain MLP Graft on frozen Qwen3-30B-A3B Attn-Only (L16..23)
    graft_src = dry_models["qwen3_30b"] if (dry and dry_models is not None) else QWEN3_30B_REPO
    g_start, g_end = (1, 2) if dry else (16, 23)
    d_ff = 16 if dry else 256
    graft_steps = 2 if dry else 1500

    # Check if all graft tasks are already cached
    need_graft = any(
        not (resume and _is_valid_json(phase_dir / f"split_brain_graft_{tk}.json"))
        for tk in PHASE14B_GRAFT_TASKS
    )
    if need_graft and not _watchdog_expired(run_start_ts, max_minutes, "14b/split_brain_graft"):
        attn_slice = FrozenHFSlice.from_pretrained_selective(
            graft_src,
            start=g_start,
            end=g_end,
            compute_dtype=compute_dtype,
            mode="pretrained",
            device=device,
            zero_mlp=True,
        )
        rs_slice = FrozenHFSlice.from_pretrained_selective(
            graft_src,
            start=g_start,
            end=g_end,
            compute_dtype=compute_dtype,
            mode="row_shuffle",
            shuffle_seed=7,
            device=device,
            zero_mlp=True,
        )

        for tk in PHASE14B_GRAFT_TASKS:
            res_path = phase_dir / f"split_brain_graft_{tk}.json"
            if resume and _is_valid_json(res_path):
                results["split_brain_graft"][tk] = _read_json(res_path)
                continue
            if _watchdog_expired(run_start_ts, max_minutes, f"14b/graft_{tk}"):
                break

            train_task = _make_task(tk, dry=dry, for_train=True)
            eval_task = _make_task(tk, dry=dry, for_train=False)
            loss_kind = str(getattr(train_task, "loss_kind", "mse"))
            tcfg = _make_transfer_cfg(
                loss_kind=loss_kind, steps=graft_steps, batch_size=32, lr=3e-3, seed=1461, dry=dry
            )

            arms = {
                "attn_only_no_mlp": LinearTransferModel(
                    attn_slice, train_task.input_dim, train_task.output_dim,
                    loss_kind=loss_kind, stats_matcher=ScalarRMSMatcher(1.0), init_seed=1461,
                ),
                "attn_only_plus_domain_graft": SplitBrainDomainGraftModel(
                    attn_slice, train_task.input_dim, train_task.output_dim,
                    loss_kind=loss_kind, d_ff=d_ff, init_seed=1461,
                ),
                "row_shuffle_plus_domain_graft": SplitBrainDomainGraftModel(
                    rs_slice, train_task.input_dim, train_task.output_dim,
                    loss_kind=loss_kind, d_ff=d_ff, init_seed=1461,
                ),
            }

            tk_res: dict[str, Any] = {"task": tk, "d_ff": d_ff, "arms": {}}
            for arm_name, model_arm in arms.items():
                summary = train_transfer(model_arm, train_task, tcfg, device=device, verbose=not dry, eval_task=eval_task)
                tk_res["arms"][arm_name] = {
                    "eval": summary["final_eval"],
                    "trainable_params": model_arm.trainable_param_count(),
                    "frozen_params": model_arm.frozen_param_count(),
                }

            _write_json_atomic(res_path, tk_res)
            results["split_brain_graft"][tk] = tk_res

        del attn_slice, rs_slice
        _cleanup_cuda()
        _maybe_evict(QWEN3_30B_REPO, "14b_qwen3_30b", dry=dry, no_evict=no_evict)
    else:
        for tk in PHASE14B_GRAFT_TASKS:
            res_path = phase_dir / f"split_brain_graft_{tk}.json"
            if _is_valid_json(res_path):
                results["split_brain_graft"][tk] = _read_json(res_path)

    return results


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exp 14: Periodic Table of Platonic Operators, MoE Purification, Seeded Epitaxy & Split-Brain CPU/ROM"
    )
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--phases", nargs="+", default=list(VALID_PHASES), choices=VALID_PHASES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--no-evict", action="store_true")
    args = parser.parse_args(argv)

    run_start_ts = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device)

    summary: dict[str, Any] = {
        "experiment": "exp14_periodic_splitbrain",
        "device": str(device),
        "dtype": str(compute_dtype),
        "dry": bool(args.dry),
        "phases": list(args.phases),
        "results": {},
    }

    if "14a" in args.phases:
        summary["results"]["14a"] = _run_phase14a(
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            resume=bool(args.resume),
            dry=bool(args.dry),
            run_start_ts=run_start_ts,
            max_minutes=float(args.max_minutes),
        )

    if "14b" in args.phases:
        summary["results"]["14b"] = _run_phase14b(
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            resume=bool(args.resume),
            dry=bool(args.dry),
            no_evict=bool(args.no_evict),
            run_start_ts=run_start_ts,
            max_minutes=float(args.max_minutes),
        )

    summary["elapsed_sec"] = float(time.time() - run_start_ts)
    _write_json_atomic(out_dir / "summary.json", summary)
    print(f"[Exp14] Complete in {summary['elapsed_sec']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
