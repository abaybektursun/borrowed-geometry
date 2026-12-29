"""Phase XVII — Exp 17U: Scaling-Horizon (GPT-2-Small 126M-Param, V=16,384, 300M Tokens)
& Cross-Universe Falsification (UniRef50 V=32 Single-AA Proteins & V=4096 Pure Symbolic
Integers) of the Compact Position-Wise Layer-2 ROM & Free-Effective-Depth Law.

Tests two decisive scientific hypotheses directly opened by Phases XV–XVI (Exps 17S/17T):
  1. Scaling-Horizon & Late-Training Entanglement Law (``gpt125m_english``):
     16L d=768 (12 heads, ffn=2048, ~126M backbone, V=16,384 FineWeb-Edu BPE) trained
     for 300M tokens (checkpoints at 25M -> 50M -> 100M -> 200M -> 300M), comparing
     ``rope_baseline`` vs ``rope_compact_L2`` (+13.8M exact V x D gated L2 ROM) vs
     ``alibi_compact_L2`` (+13.8M scaled Platonic-Transformer), with 4-slice depth profile
     (L0..3, L0..7, L8..15, L0..15), Exp 17O operator ID, and live 64-ep closed-loop
     shock robotics on BOTH full 16L and half-depth 8L (L0..L7)!
  2. Cross-Universe Outer-Identity-Shell Falsification:
     - ``proteins_aa32``: Real UniRef50 amino-acid sequences (exact V=32, ZERO BPE
       subwords; CompactPositionWiseROM table = 32 x 512 = 16K params [+0.54M total =
       +1.4% of backbone!], 100M tokens). Tests whether the Outer Identity Shell is a
       universal property of residual Transformers even on 20-letter biological alphabets!
     - ``integers_v4096``: Pure synthetic symbolic syntax (Universe A, V=4096, per-episode
       random token relabeling -> ZERO static token-ID lexical ROM!, 100M tokens). Tests
       the sharp falsification prediction that removing static lexical meaning should
       eliminate L2 ROM's PPL & early-MLP advantage!
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ANALYTICAL_ALGOS,
    eval_analytical_c1a,
    sample_anisotropic_c1a,
    sample_shock_c1a,
    sample_shock_c2_lds,
    tune_analytical_hparams,
)
from studies.borrowed_geometry.experiments.exp17s_engram_purification import (
    _eval_full_17o_battery,
    _eval_slice_quick_tasks,
)
from studies.borrowed_geometry.experiments.exp17t_platonic_architecture import (
    ARM_SPECS,
    PlatonicArchitectureLM,
    _eval_slice_robotics,
    eval_platonic_lm_ppls,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig
from studies.borrowed_geometry.lib.exp9_robotics import CLArm2LinkEnv, CLQuad2DEnv
from studies.borrowed_geometry.lib.exp16a_genesis import (
    MemmapBatchSampler,
    _iter_synthetic_protein_sequences,
    _iter_uniref50_fasta_sequences,
    prepare_english_memmap,
    sample_universe_a_integers,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    ShuffledHaarLorenz63Task,
    is_valid_json,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)


REGIMES: tuple[str, ...] = ("gpt125m_english", "proteins_aa32", "integers_v4096")


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. Exact V=32 Single-AA UniRef50 Protein & V=4096 Symbolic Integer Memmaps
# ---------------------------------------------------------------------------


def _encode_aa32(seq: str, eos_id: int = 31) -> list[int]:
    """Encode a protein sequence into single-character IDs in [0..31]:
    'A'..'Z' -> 0..25, other -> 26, trailing EOS -> 31 (ZERO BPE subwords!).
    """
    out = [ord(c) - 65 if ("A" <= c <= "Z") else 26 for c in seq.upper()]
    out.append(eos_id)
    return out


def prepare_proteins_aa32_memmap(
    data_dir: Path | str,
    *,
    target_train_tokens: int = 105_000_000,
    target_val_tokens: int = 2_000_000,
    dry: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream real UniRef50 FASTA (or synthetic protein stream when dry=True) into
    exact V=32 single-amino-acid uint16 train.bin / val.bin memmaps.
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    meta_path = out_dir / "meta.json"
    vocab_size = 32
    eos_id = 31

    if is_valid_json(meta_path) and train_path.is_file() and val_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(meta.get("train_tokens", 0)) >= target_train_tokens
            and int(meta.get("val_tokens", 0)) >= target_val_tokens
            and int(meta.get("vocab_size", 0)) == vocab_size
        ):
            return meta

    stream = _iter_synthetic_protein_sequences(seed=seed) if dry else _iter_uniref50_fasta_sequences(max_attempts=4)
    val_buf: list[int] = []
    tr_chunks: list[np.ndarray] = []
    n_val = 0
    n_tr = 0
    seqs = 0
    t0 = time.time()
    try:
        with open(train_path, "wb") as tf:
            for seq in stream:
                toks = _encode_aa32(seq, eos_id=eos_id)
                seqs += 1
                if n_val < target_val_tokens:
                    val_buf.extend(toks)
                    n_val = len(val_buf)
                else:
                    arr = np.asarray(toks, dtype=np.uint16)
                    tr_chunks.append(arr)
                    n_tr += len(arr)
                    if len(tr_chunks) >= 4096:
                        np.concatenate(tr_chunks).tofile(tf)
                        tr_chunks.clear()
                        if n_tr % 25_000_000 < 2_000_000:
                            dt = max(time.time() - t0, 1e-3)
                            print(f"[Exp17U proteins_aa32] packed {n_tr/1e6:.1f}M/{target_train_tokens/1e6:.1f}M AA tokens ({seqs:,} seqs, {n_tr/dt/1e6:.2f}M tok/s)", flush=True)
                    if n_tr >= target_train_tokens:
                        break
            if tr_chunks:
                np.concatenate(tr_chunks).tofile(tf)
                tr_chunks.clear()
    finally:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            close_fn()

    np.asarray(val_buf[: max(target_val_tokens, len(val_buf))], dtype=np.uint16).tofile(val_path)
    meta = {
        "universe": "proteins_aa32",
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_tokens": int(n_tr),
        "val_tokens": int(len(val_buf)),
        "seqs_encoded": int(seqs),
    }
    atomic_write_json(meta_path, meta)
    print(f"[Exp17U proteins_aa32] READY: {n_tr/1e6:.1f}M train + {len(val_buf)/1e6:.2f}M val AA tokens (V=32)", flush=True)
    return meta


def prepare_integers_memmap(
    data_dir: Path | str,
    *,
    vocab_size: int = 4096,
    seq_len: int = 512,
    target_train_tokens: int = 105_000_000,
    target_val_tokens: int = 2_000_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Pack pure symbolic syntax episodes (Universe A, per-episode random token relabeling,
    ZERO static lexical meaning!) into uint16 train.bin / val.bin memmaps.
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    meta_path = out_dir / "meta.json"

    if is_valid_json(meta_path) and train_path.is_file() and val_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(meta.get("train_tokens", 0)) >= target_train_tokens
            and int(meta.get("val_tokens", 0)) >= target_val_tokens
            and int(meta.get("vocab_size", 0)) == vocab_size
        ):
            return meta

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bs_pack = 128

    def _write_split(path: Path, target_toks: int) -> int:
        written = 0
        with open(path, "wb") as fh:
            while written < target_toks:
                n_seqs = min(bs_pack, max(1, (target_toks - written + seq_len - 1) // seq_len))
                ep = sample_universe_a_integers(n_seqs, seq_len=seq_len, vocab_size=vocab_size, rng=gen)
                arr = ep.numpy().astype(np.uint16).reshape(-1)
                arr.tofile(fh)
                written += int(arr.size)
        return written

    n_val = _write_split(val_path, target_val_tokens)
    n_tr = _write_split(train_path, target_train_tokens)
    meta = {
        "universe": "integers_v4096",
        "vocab_size": int(vocab_size),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_tokens": int(n_tr),
        "val_tokens": int(n_val),
    }
    atomic_write_json(meta_path, meta)
    print(f"[Exp17U integers_v{vocab_size}] READY: {n_tr/1e6:.1f}M train + {n_val/1e6:.2f}M val tokens", flush=True)
    return meta


# ---------------------------------------------------------------------------
# 2. Main Training + Evaluation Loop
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase XVII — Exp 17U: Scaling-Horizon & Cross-Universe Falsification")
    p.add_argument("--regime", type=str, required=True, choices=REGIMES)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--arms", type=str, default="rope_baseline,rope_compact_L2,alibi_compact_L2")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--probe-train-steps", type=int, default=800)
    p.add_argument("--probe-p2-steps", type=int, default=500)
    p.add_argument("--probe-batch-size", type=int, default=16)
    p.add_argument("--skip-robotics", action="store_true")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
    regime = str(args.regime)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = out_dir / "probe_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)
    data_dir = args.data_dir or Path(f"/tmp/exp17u_{regime}_data")

    # 1. Configure Model Scale, Tokenizer/Universe, and Training Horizon
    seq_len = 64 if args.dry else 512
    if regime == "gpt125m_english":
        vocab_size = 512 if args.dry else 16384
        data_meta = prepare_english_memmap(
            data_dir,
            vocab_size=vocab_size,
            target_train_tokens=200_000 if args.dry else 310_000_000,
            target_val_tokens=20_000 if args.dry else 2_000_000,
            dry=args.dry,
            synthetic_fallback=args.dry,
            seed=42,
        )
        vocab_size = max(vocab_size, int(data_meta.get("vocab_size", vocab_size)))
        if args.dry:
            cfg = CompilerConfig(
                n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
                vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
            )
            total_steps = 6
            ckpt_steps = {3: 50, 6: 300}
            bs, grad_accum = 4, 1
        else:
            # GPT-2-Small scale: 16L, d=768, 12 heads, ffn=2048 -> ~126M backbone (+13.8M exact V x D L2 ROM)
            cfg = CompilerConfig(
                n_layers=16, hidden_size=768, n_heads=12, head_dim=64, ffn_size=2048,
                vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
            )
            total_steps = int(args.total_steps or 4578)  # 4578 * 65536 = 300.02M tokens
            ckpt_steps = {381: 25, 763: 50, 1526: 100, 3052: 200, total_steps: 300}
            bs = int(args.batch_size or 8)
            grad_accum = int(args.grad_accum or 16)
        peak_lr = 4e-4
    elif regime == "proteins_aa32":
        vocab_size = 32
        data_meta = prepare_proteins_aa32_memmap(
            data_dir,
            target_train_tokens=200_000 if args.dry else 105_000_000,
            target_val_tokens=20_000 if args.dry else 2_000_000,
            dry=args.dry,
            seed=42,
        )
        if args.dry:
            cfg = CompilerConfig(
                n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
                vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
            )
            total_steps = 6
            ckpt_steps = {3: 50, 6: 100}
            bs, grad_accum = 4, 1
        else:
            cfg = CompilerConfig(
                n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1365,
                vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
            )
            total_steps = int(args.total_steps or 1526)
            ckpt_steps = {153: 10, 381: 25, 763: 50, total_steps: 100}
            bs = int(args.batch_size or 32)
            grad_accum = int(args.grad_accum or 4)
        peak_lr = 6e-4
    else:  # integers_v4096
        vocab_size = 128 if args.dry else 4096
        data_meta = prepare_integers_memmap(
            data_dir,
            vocab_size=vocab_size,
            seq_len=seq_len,
            target_train_tokens=200_000 if args.dry else 105_000_000,
            target_val_tokens=20_000 if args.dry else 2_000_000,
            seed=42,
        )
        if args.dry:
            cfg = CompilerConfig(
                n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
                vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
            )
            total_steps = 6
            ckpt_steps = {3: 50, 6: 100}
            bs, grad_accum = 4, 1
        else:
            cfg = CompilerConfig(
                n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1365,
                vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
            )
            total_steps = int(args.total_steps or 1526)
            ckpt_steps = {153: 10, 381: 25, 763: 50, total_steps: 100}
            bs = int(args.batch_size or 32)
            grad_accum = int(args.grad_accum or 4)
        peak_lr = 6e-4

    train_sampler = MemmapBatchSampler(Path(data_meta["train_path"]), seq_len=seq_len)
    val_sampler = MemmapBatchSampler(Path(data_meta["val_path"]), seq_len=seq_len)
    probe_steps = 4 if args.dry else int(args.probe_train_steps)
    p2_steps = 4 if args.dry else int(args.probe_p2_steps)
    probe_bs = 4 if args.dry else int(args.probe_batch_size)

    # 2. Shared Exp 17O Probes + Robotics Environments
    d_c1a = 4 if args.dry else 8
    d_c2 = 2 if args.dry else 4
    kappas = (1.0, 20.0) if args.dry else (1.0, 5.0, 20.0, 100.0)
    n_jac_len = 16 if args.dry else 48
    n_stress_len = 16 if args.dry else 64
    shock_t = 8 if args.dry else 32
    n_eval = 8 if args.dry else 128
    n_jac = 4 if args.dry else 24
    min_t_jac = 4 if args.dry else 8

    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(16 if args.dry else 128, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17201)
    algo_hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t_jac)
    b_jac, xs_jac, ys_jac, _ = sample_anisotropic_c1a(n_eval, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17211)
    kappa_batches = {
        f"k{int(kap)}": sample_anisotropic_c1a(n_eval, n_stress_len, d=d_c1a, kappa=kap, noise_std=0.1, seed=17221 + ki * 13)
        for ki, kap in enumerate(kappas)
    }
    b_shock_c1a, xs_sh, ys_sh, _ = sample_shock_c1a(n_eval, n_stress_len, shock_step=shock_t, d=d_c1a, noise_std=0.1, seed=17251)
    b_shock_c2, xs_c2_sh, xtgt_c2_sh = sample_shock_c2_lds(n_eval, n_stress_len, shock_step=shock_t, d=d_c2, rho=0.98, seed=17261)
    algo_jacs = {}
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        _, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_jacs[algo] = j_all[:n_jac]

    valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
    valid_tril[:min_t_jac, :] = False
    c1a_task = InContextLinearRegressionTask(d=d_c1a, noise_std=0.1)
    c2_task = InContextLDSTask(d=d_c2)
    p2_train = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 1024, pool_length=16 if args.dry else 64,
        pool_seed=17941, pool_device=str(device),
    )
    p2_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 256, pool_length=16 if args.dry else 64,
        pool_seed=17949, pool_device=str(device),
    )
    probes = {
        "d_c1a": d_c1a, "min_t_jac": min_t_jac, "shock_t": shock_t, "n_eval": n_eval, "n_jac": n_jac,
        "valid_tril": valid_tril, "b_jac": b_jac, "y_true_j": ys_jac.squeeze(-1)[:, min_t_jac:],
        "kappa_batches": kappa_batches, "b_shock_c1a": b_shock_c1a, "ys_sh": ys_sh,
        "b_shock_c2": b_shock_c2, "xtgt_c2_sh": xtgt_c2_sh, "algo_jacs": algo_jacs,
        "rls_jac_ref": algo_jacs["rls_exact"], "c1a_task": c1a_task, "c2_task": c2_task,
    }
    rob_envs = None if args.skip_robotics else {"quad2d": CLQuad2DEnv(), "arm2link": CLArm2LinkEnv()}

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    all_runs: dict[str, Any] = {}

    for seed in args.seeds:
        for arm in arm_list:
            run_id = f"{regime}_{arm}_s{seed}"
            rpath = runs_dir / f"{run_id}.json"
            if args.resume and is_valid_json(rpath):
                print(f"[Exp17U] Skipping completed {run_id} (--resume)", flush=True)
                all_runs[run_id] = json.loads(rpath.read_text(encoding="utf-8"))
                continue

            t_r = time.time()
            model = PlatonicArchitectureLM(cfg, arm=arm, init_seed=seed).to(device)
            n_total = sum(p.numel() for p in model.parameters())
            n_rom = sum(p.numel() for p in model.roms.parameters())
            n_backbone = n_total - n_rom
            print(
                f"\n[Exp17U] === Training {run_id} (L={cfg.n_layers}, D={cfg.hidden_size}, V={cfg.vocab_size}, "
                f"backbone={n_backbone/1e6:.2f}M, rom={n_rom/1e6:.2f}M, steps={total_steps}, bs={bs}x{grad_accum}, "
                f"dtype={compute_dtype}) ===",
                flush=True,
            )

            decay_p, nodecay_p = [], []
            for pname, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim < 2 or "norm" in pname or "embed_tokens" in pname or "table" in pname:
                    nodecay_p.append(param)
                else:
                    decay_p.append(param)
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=peak_lr, betas=(0.9, 0.95),
            )
            warmup = max(1, min(200, total_steps // 10))
            min_lr = peak_lr * 0.1
            use_amp = device.type == "cuda" and compute_dtype in (torch.float16, torch.bfloat16)
            scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and compute_dtype == torch.float16))
            amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=compute_dtype)) if use_amp else contextlib.nullcontext

            ckpts: list[dict[str, Any]] = []
            t_train = time.time()
            for step in range(1, total_steps + 1):
                if step <= warmup:
                    lr = peak_lr * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
                for g in opt.param_groups:
                    g["lr"] = lr

                model.train()
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for acc in range(grad_accum):
                    x, y = train_sampler.sample_batch(bs, int(seed) * 100000 + step * 17 + acc)
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    with amp_ctx():
                        logits = model(x, use_rom=True)
                        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / float(grad_accum)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    step_loss += float(loss.item())

                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                if step == 1 or step % 250 == 0 or step == total_steps:
                    tok_m = (step * bs * grad_accum * seq_len) / 1e6
                    tps = (step * bs * grad_accum * seq_len) / max(time.time() - t_train, 1e-3)
                    print(f"  [{run_id}] step {step}/{total_steps} tok={tok_m:.2f}M ce={step_loss:.4f} ({tps/1e3:.1f}k tok/s)", flush=True)

                if step in ckpt_steps:
                    tok_lbl = ckpt_steps[step]
                    ppls = eval_platonic_lm_ppls(
                        model, val_sampler, device=device, dtype=compute_dtype,
                        n_batches=4 if args.dry else 16, batch_size=min(8, bs),
                    )
                    full_sl = model.extract_bare_0mlp_slice(range(cfg.n_layers), compute_dtype).to(device)
                    q_res = _eval_slice_quick_tasks(
                        full_sl, c1a_task=c1a_task, c2_task=c2_task, p2_train=p2_train, p2_eval=p2_eval,
                        device=device, train_steps=probe_steps, p2_steps=p2_steps, batch_size=probe_bs, dry=args.dry,
                    )
                    ckpts.append({"step": step, "tokens_m": tok_lbl, "lm_ppl": ppls, "bare_0mlp_full": q_res})
                    print(
                        f"  [{run_id} @ {tok_lbl}M] ppl={ppls['intact_ppl']:.2f} noEmlp={ppls['no_early_mlp_ppl']:.1f} "
                        f"(dL=+{ppls['early_mlp_loss_delta']:.3f}) alpha={ppls['rom_mean_gate_alpha']:.3f} | "
                        f"bare 0%-MLP C1a={q_res['c1a_l64']:.4f} C2={q_res['c2_l64']:.4f} P2={q_res['p2_shuf_l64']:.4f}",
                        flush=True,
                    )
                    del full_sl
                    _cleanup_mem()

            # ---- FINAL 4-SLICE BARE 0%-MLP DEPTH PROFILE ----
            n_l = cfg.n_layers
            half_l = max(2, n_l // 2)
            depth_slices = {
                "early_L0_L3": list(range(0, min(4, n_l))),
                "first_half": list(range(0, half_l)),
                "second_half": list(range(half_l, n_l)),
                "full": list(range(0, n_l)),
            }
            depth_profile: dict[str, Any] = {}
            for sname, idxs in depth_slices.items():
                sl = model.extract_bare_0mlp_slice(idxs, compute_dtype).to(device)
                depth_profile[sname] = _eval_slice_quick_tasks(
                    sl, c1a_task=c1a_task, c2_task=c2_task, p2_train=p2_train, p2_eval=p2_eval,
                    device=device, train_steps=probe_steps, p2_steps=p2_steps, batch_size=probe_bs, dry=args.dry,
                )
                print(
                    f"  [{run_id} Depth {sname:12s} ({idxs[0]}..{idxs[-1]})] C1a={depth_profile[sname]['c1a_l64']:.4f} "
                    f"C2={depth_profile[sname]['c2_l64']:.4f} P2={depth_profile[sname]['p2_shuf_l64']:.4f}",
                    flush=True,
                )
                del sl
                _cleanup_mem()

            # ---- FINAL FULL EXP 17O OPERATOR BATTERY ----
            full_sl = model.extract_bare_0mlp_slice(range(n_l), compute_dtype).to(device)
            op_17o, jac_m = _eval_full_17o_battery(
                full_sl, probes=probes, device=device, train_steps=probe_steps, batch_size=probe_bs, dry=args.dry,
            )
            np.savez_compressed(arrays_dir / f"{run_id}.npz", jac=jac_m.numpy())

            # ---- LIVE 64-EPISODE CLOSED-LOOP SHOCK ROBOTICS: FULL & HALF-DEPTH! ----
            robotics_final: dict[str, Any] = {}
            if rob_envs is not None:
                robotics_final["full"] = _eval_slice_robotics(
                    full_sl, rob_envs, device=device, dry=args.dry, seed_offset=0,
                )
                half_sl = model.extract_bare_0mlp_slice(depth_slices["first_half"], compute_dtype).to(device)
                robotics_final["first_half"] = _eval_slice_robotics(
                    half_sl, rob_envs, device=device, dry=args.dry, seed_offset=100,
                )
                del half_sl
                _cleanup_mem()
                print(
                    f"  [{run_id} Robotics] Full({n_l}L) quad2d={robotics_final['full']['quad2d']['post_shock_rmse']:.4f} "
                    f"arm2link={robotics_final['full']['arm2link']['post_shock_rmse']:.4f} | "
                    f"Half({half_l}L) quad2d={robotics_final['first_half']['quad2d']['post_shock_rmse']:.4f} "
                    f"arm2link={robotics_final['first_half']['arm2link']['post_shock_rmse']:.4f}",
                    flush=True,
                )

            del full_sl, model, opt
            _cleanup_mem()

            rec = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "regime": regime,
                "arm": arm,
                "pe_variant": ARM_SPECS[arm][0],
                "rom_site": ARM_SPECS[arm][1],
                "seed": int(seed),
                "n_layers": int(cfg.n_layers),
                "hidden_size": int(cfg.hidden_size),
                "vocab_size": int(cfg.vocab_size),
                "n_backbone_params": int(n_backbone),
                "n_rom_params": int(n_rom),
                "checkpoints": ckpts,
                "depth_profile_final": depth_profile,
                "operator_17o_final": op_17o,
                "robotics_final": robotics_final,
                "elapsed_sec": float(time.time() - t_r),
            }
            all_runs[run_id] = rec
            atomic_write_json(rpath, strip_non_json(rec))
            sync_dir_to_s3(out_dir, args.s3_sync_prefix)
            print(
                f"  [DONE {run_id}] k1={op_17o['kappa_mse']['k1']:.3f}->kMax={op_17o['kappa_mse'][f'k{int(kappas[-1])}']:.3f} "
                f"flush={op_17o['shock_c1a']['shock_flush_ratio_stale_over_fresh']:.3f} d16={op_17o['d16_l64']:.3f} "
                f"cos(RLS/FF90)={op_17o['jac_cos_vs_algos']['rls_exact']:.3f}/{op_17o['jac_cos_vs_algos']['ff_rls_090']:.3f} "
                f"({rec['elapsed_sec']/60:.1f}m)",
                flush=True,
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17u_scaling_and_universes",
        "regime": regime,
        "arms": arm_list,
        "seeds": list(args.seeds),
        "runs": all_runs,
        "elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17U {regime}] ALL DONE in {(time.time() - t0_all)/60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
