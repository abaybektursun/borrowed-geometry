"""Phase XVI — Exp 17T: Iso-Parameter Position-Wise ROM Depth-Placement Law &
Unified Platonic-Transformer Synthesis (ALiBi + Compact L2 ROM) with Live
Full-Depth & Half-Depth Closed-Loop Shock Robotics.

Closes the final two foundational questions opened by Phases XIII–XV (Exps 17Q/17R/17S):
  1. Compact Iso-Parameter Equivalence: Does a TINY, zero-hash, exact V x D
     (+2.62M params = +6.6% of backbone, 6.6x smaller than DeepSeek's 17.3M hashed
     tables and matching untied_baseline's parameter count within 1.2%) strictly
     position-wise gated ROM table reproduce Exp 17S's full 34x early-MLP evacuation,
     6-layer depth inversion, and -0.9 LM PPL gain?
  2. Exact Depth-Placement Phase Curve (L0 untied -> L1 -> L2 -> L6): Maps how
     moving the identical +2.62M strictly position-wise ROM across layer depth
     governs the Outer BPE Shell horizon and early-layer Platonic compilation.
  3. Unified Platonic-Transformer Synthesis (alibi_compact_L2): Combines Phase XIII's
     ALiBi (active forgetting + flat kappa=100) with Phase XV's strictly position-wise
     gated Layer-2 ROM, evaluated end-to-end on 100M English LM PPL, 4-slice bare
     0%-MLP depth profile, full Exp 17O operator battery, AND live 64-episode closed-
     loop shock robotics (quad2d & arm2link) on BOTH full L0..L11 (12L) AND half-depth
     first_half L0..L5 (6L, 0%-MLP)!

6 strictly data-identical 100M-token FineWeb-Edu 12L d=512 arms (bit-identical base
Attention+MLP init across all 6 arms!):
  - rope_baseline      (39.85M, standard RoPE)
  - rope_compact_L1    (42.47M, +2.62M compact position-wise gated ROM at Layer 1)
  - rope_compact_L2    (42.47M, +2.62M compact position-wise gated ROM at Layer 2)
  - rope_compact_L6    (42.47M, +2.62M compact position-wise gated ROM at Layer 6)
  - alibi_baseline     (39.85M, standard ALiBi)
  - alibi_compact_L2   (42.47M, +2.62M ALiBi + compact position-wise gated ROM at L2)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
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
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _fit_and_eval_adapter,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17h_positional_symmetry_genesis import (
    FrozenPESlice,
    _PEBlock,
    _build_alibi_causal_bias,
)
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ANALYTICAL_ALGOS,
    _predict_transfer_model,
    analyze_jacobian_physics,
    compute_shock_metrics,
    eval_analytical_c1a,
    extract_neural_c1a_preds_and_jacobian,
    sample_anisotropic_c1a,
    sample_shock_c1a,
    sample_shock_c2_lds,
    tune_analytical_hparams,
)
from studies.borrowed_geometry.experiments.exp17r_forgetting_gauge import (
    _eval_cl_env,
    _train_robotics_adapters,
)
from studies.borrowed_geometry.experiments.exp17s_engram_purification import (
    _eval_full_17o_battery,
    _eval_slice_quick_tasks,
)
from studies.borrowed_geometry.lib.backbones import _build_rope_from_positions
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, RMSNorm
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
)
from studies.borrowed_geometry.lib.exp16a_genesis import (
    MemmapBatchSampler,
    prepare_english_memmap,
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


PLATONIC_ARMS: tuple[str, ...] = (
    "rope_baseline",
    "rope_compact_L1",
    "rope_compact_L2",
    "rope_compact_L6",
    "alibi_baseline",
    "alibi_compact_L2",
)

ARM_SPECS: dict[str, tuple[str, int | None]] = {
    "rope_baseline": ("rope", None),
    "rope_compact_L1": ("rope", 1),
    "rope_compact_L2": ("rope", 2),
    "rope_compact_L6": ("rope", 6),
    "alibi_baseline": ("alibi", None),
    "alibi_compact_L2": ("alibi", 2),
}


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. Compact Strictly Position-Wise Gated Lexical ROM (Exact V x D, Zero Hash, Zero Conv1d)
# ---------------------------------------------------------------------------


class CompactPositionWiseROM(nn.Module):
    """Minimal, zero-hash, strictly position-wise context-gated lexical ROM table:
      e_t      = E_rom[x_t]                             (exact V x D embedding, 2.10M params)
      alpha_t  = sigmoid(<RMSNorm(h_t), RMSNorm(W_k e_t)> / sqrt(D))
      v_tilde  = alpha_t * (W_v e_t)
      delta_t  = SiLU(RMSNorm(v_tilde)) + v_tilde

    Total params for V=4096, D=512: 2.62M (+6.6% of 39.85M backbone; 6.6x smaller than
    DeepSeek's 17.3M hashed tables, matching untied_baseline within 1.2%).
    Strictly position-wise: changing ANY x_{t'} or h_{t'} for t' != t produces 0.0 exact diff!
    """

    def __init__(self, vocab_size: int, hidden_size: int, *, seed: int = 17901) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.table = nn.Embedding(self.vocab_size, self.hidden_size)
        self.w_k = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.w_v = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.norm_h = RMSNorm(self.hidden_size)
        self.norm_k = RMSNorm(self.hidden_size)
        self.norm_v = RMSNorm(self.hidden_size)
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        with torch.no_grad():
            self.table.weight.copy_(torch.empty_like(self.table.weight).normal_(0.0, 0.02, generator=gen))
            self.w_k.weight.copy_(torch.empty_like(self.w_k.weight).normal_(0.0, 0.02, generator=gen))
            self.w_v.weight.copy_(torch.empty_like(self.w_v.weight).normal_(0.0, 0.01, generator=gen))

    def forward(self, h: Tensor, input_ids: Tensor) -> tuple[Tensor, Tensor]:
        e = self.table(input_ids).to(dtype=h.dtype)  # [B, T, D]
        k = self.w_k(e)
        v = self.w_v(e)
        nh = self.norm_h(h).float()
        nk = self.norm_k(k).float()
        gate_logit = (nh * nk).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden_size))
        alpha = torch.sigmoid(gate_logit).to(dtype=h.dtype)
        v_tilde = alpha * v
        delta = F.silu(self.norm_v(v_tilde)) + v_tilde
        return delta, alpha.detach().float().mean()


# ---------------------------------------------------------------------------
# 2. Controlled 12L RoPE / ALiBi Transformer With Compact Position-Wise ROM
# ---------------------------------------------------------------------------


class PlatonicArchitectureLM(nn.Module):
    """Controlled 12L d=512 Transformer supporting RoPE or ALiBi with optional
    CompactPositionWiseROM placed cleanly at any target layer index.

    All 6 arms share 100% bit-identical Attention + MLP block parameter initialization!
    """

    def __init__(
        self,
        cfg: CompilerConfig,
        *,
        arm: str,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        if arm not in ARM_SPECS:
            raise ValueError(f"Unknown arm {arm!r}; valid={PLATONIC_ARMS}")
        self.cfg = cfg
        self.arm = str(arm)
        pe_variant, raw_site = ARM_SPECS[arm]
        self.pe_variant = pe_variant
        self.rom_site: int | None = None if raw_site is None else min(int(raw_site), cfg.n_layers - 1)

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([_PEBlock(cfg, pe_variant=pe_variant) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        # Identical base-transformer initialization across ALL 6 arms!
        self._init_base_weights(init_seed=init_seed)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Attach CompactPositionWiseROM AFTER base weights so Transformer init is bit-identical!
        self.roms = nn.ModuleDict()
        if self.rom_site is not None:
            self.roms[str(self.rom_site)] = CompactPositionWiseROM(
                cfg.vocab_size, cfg.hidden_size, seed=init_seed + 701
            )

    def _init_base_weights(self, init_seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        resid_scale = (2 * self.cfg.n_layers) ** -0.5
        with torch.no_grad():
            self.embed_tokens.weight.copy_(
                torch.empty_like(self.embed_tokens.weight, device="cpu").normal_(0.0, self.cfg.init_std, generator=gen)
            )
            for blk in self.layers:
                for name, mod in blk.named_modules():
                    if isinstance(mod, nn.Linear):
                        w = torch.empty_like(mod.weight, device="cpu").normal_(0.0, self.cfg.init_std, generator=gen)
                        if name in ("o_proj", "down_proj"):
                            w.mul_(resid_scale)
                        mod.weight.copy_(w)
                    elif isinstance(mod, RMSNorm):
                        mod.weight.fill_(1.0)
            self.norm.weight.fill_(1.0)
            if not self.cfg.tie_word_embeddings:
                self.lm_head.weight.copy_(
                    torch.empty_like(self.lm_head.weight, device="cpu").normal_(0.0, self.cfg.init_std, generator=gen)
                )

    def forward(
        self,
        input_ids: Tensor,
        *,
        use_rom: bool = True,
        drop_mlp_layers: set[int] | None = None,
    ) -> Tensor:
        B, T = input_ids.shape
        device = input_ids.device
        h = self.embed_tokens(input_ids)

        cos = sin = alibi_bias = None
        if self.pe_variant == "rope":
            pos = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            cos, sin = _build_rope_from_positions(pos, self.cfg.head_dim, self.cfg.rope_theta)
            cos, sin = cos.to(dtype=h.dtype), sin.to(dtype=h.dtype)
        elif self.pe_variant == "alibi":
            alibi_bias = _build_alibi_causal_bias(self.cfg.n_heads, T, device)

        last_alphas: list[float] = []
        for li, blk in enumerate(self.layers):
            if use_rom and str(li) in self.roms:
                delta, alpha_m = self.roms[str(li)](h, input_ids)
                h = h + delta
                last_alphas.append(float(alpha_m.item()))
            use_mlp = drop_mlp_layers is None or (li not in drop_mlp_layers)
            h = blk(h, cos=cos, sin=sin, alibi_bias=alibi_bias, use_mlp=use_mlp)
        self._last_rom_alphas = last_alphas
        return self.lm_head(self.norm(h))

    def extract_bare_0mlp_slice(self, layer_indices: Sequence[int], compute_dtype: torch.dtype) -> FrozenPESlice:
        """Delete 100% of MLPs AND 100% of CompactPositionWiseROM, returning a bare frozen
        0%-MLP Self-Attention slice (RoPE or ALiBi matching this arm's native PE!).
        """
        idxs = [int(i) for i in layer_indices]
        sub_layers = nn.ModuleList([copy.deepcopy(self.layers[i]) for i in idxs])
        return FrozenPESlice(
            sub_layers,
            self.cfg,
            idxs,
            eval_pe_mode=self.pe_variant,
            keep_mlp_layers=set(),
            compute_dtype=compute_dtype,
            mode="pretrained",
        )


@torch.no_grad()
def eval_platonic_lm_ppls(
    model: PlatonicArchitectureLM,
    val_sampler: MemmapBatchSampler,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_batches: int = 16,
    batch_size: int = 16,
) -> dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=dtype)) if use_amp else contextlib.nullcontext
    n_l = len(model.layers)
    early_set = {i for i in range(min(3, n_l))}
    all_set = set(range(n_l))

    modes = {
        "intact": (True, None),
        "no_rom": (False, None),
        "no_early_mlp": (True, early_set),
        "attn_only": (False, all_set),
    }
    losses = {k: 0.0 for k in modes}
    alphas: list[float] = []
    for bi in range(n_batches):
        x, y = val_sampler.sample_batch(batch_size, 99000 + bi)
        x, y = x.to(device), y.to(device)
        for mk, (u_rom, drop_set) in modes.items():
            with amp_ctx():
                logits = model(x, use_rom=u_rom, drop_mlp_layers=drop_set)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            losses[mk] += float(loss.item())
            if mk == "intact" and getattr(model, "_last_rom_alphas", None):
                alphas.extend(model._last_rom_alphas)

    out: dict[str, float] = {}
    for mk, s in losses.items():
        avg_l = s / max(1, n_batches)
        out[f"{mk}_loss"] = round(avg_l, 5)
        out[f"{mk}_ppl"] = round(float(math.exp(min(avg_l, 20.0))), 3)
    out["rom_mean_gate_alpha"] = round(float(np.mean(alphas)), 5) if alphas else 0.0
    out["rom_quarantine_ratio"] = round(out["attn_only_ppl"] / max(out["intact_ppl"], 1e-6), 2)
    out["early_mlp_loss_delta"] = round(out["no_early_mlp_loss"] - out["intact_loss"], 5)
    return out


def _eval_slice_robotics(
    sl: nn.Module,
    rob_envs: dict[str, Any],
    *,
    device: torch.device,
    dry: bool,
    seed_offset: int,
) -> dict[str, Any]:
    """Train closed-loop DAgger linear adapters on frozen bare 0%-MLP slice and evaluate
    64 shock episodes on quad2d and arm2link (bit-identical to Exp 17R protocol!).
    """
    rob_models = _train_robotics_adapters(
        sl, rob_envs, device=device, pre_rmsnorm=False, dry=dry, seed_offset=seed_offset,
    )
    n_eval_eps = 4 if dry else 64
    res: dict[str, Any] = {}
    for ename, env in rob_envs.items():
        res[ename] = _eval_cl_env(env, rob_models[ename], device=device, n_eval_eps=n_eval_eps, seed=18430)
    del rob_models
    _cleanup_mem()
    return res


# ---------------------------------------------------------------------------
# 3. Main Training + Evaluation Loop
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase XVI — Exp 17T: Compact Position-Wise ROM & Unified Platonic-Transformer")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("/tmp/exp17t_shared_data"))
    p.add_argument("--arms", type=str, default=",".join(PLATONIC_ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--total-steps", type=int, default=1526)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--probe-train-steps", type=int, default=800)
    p.add_argument("--probe-p2-steps", type=int, default=500)
    p.add_argument("--probe-batch-size", type=int, default=16)
    p.add_argument("--skip-robotics", action="store_true")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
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

    # 1. Identical FineWeb-Edu 100M Token Corpus (V=4096 BPE)
    seq_len = 64 if args.dry else 512
    vocab_size = 512 if args.dry else 4096
    data_meta = prepare_english_memmap(
        args.data_dir,
        vocab_size=vocab_size,
        target_train_tokens=200_000 if args.dry else 110_000_000,
        target_val_tokens=20_000 if args.dry else 2_000_000,
        dry=args.dry,
        synthetic_fallback=args.dry,
        seed=42,
    )
    if int(data_meta.get("vocab_size", 0)) > vocab_size:
        vocab_size = int(data_meta["vocab_size"])
    train_sampler = MemmapBatchSampler(Path(data_meta["train_path"]), seq_len=seq_len)
    val_sampler = MemmapBatchSampler(Path(data_meta["val_path"]), seq_len=seq_len)

    if args.dry:
        cfg = CompilerConfig(
            n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
            vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
        )
        total_steps = 6
        ckpt_steps = {3: 50, 6: 100}
        bs, grad_accum = 4, 1
        probe_steps, p2_steps, probe_bs = 4, 4, 4
    else:
        cfg = CompilerConfig(
            n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1365,
            vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
        )
        total_steps = int(args.total_steps)
        ckpt_steps = {153: 10, 381: 25, 763: 50, total_steps: 100}
        bs, grad_accum = int(args.batch_size), int(args.grad_accum)
        probe_steps = int(args.probe_train_steps)
        p2_steps = int(args.probe_p2_steps)
        probe_bs = int(args.probe_batch_size)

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
            run_id = f"{arm}_s{seed}"
            rpath = runs_dir / f"{run_id}.json"
            if args.resume and is_valid_json(rpath):
                print(f"[Exp17T] Skipping completed {run_id} (--resume)", flush=True)
                all_runs[run_id] = json.loads(rpath.read_text(encoding="utf-8"))
                continue

            t_r = time.time()
            model = PlatonicArchitectureLM(cfg, arm=arm, init_seed=seed).to(device)
            n_total = sum(p.numel() for p in model.parameters())
            n_rom = sum(p.numel() for p in model.roms.parameters())
            n_backbone = n_total - n_rom
            print(
                f"\n[Exp17T] === Training {run_id} (pe={model.pe_variant}, rom_site={model.rom_site}, "
                f"backbone={n_backbone/1e6:.2f}M, rom={n_rom/1e6:.2f}M, steps={total_steps}, dtype={compute_dtype}) ===",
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
                lr=6e-4, betas=(0.9, 0.95),
            )
            warmup = max(1, min(150, total_steps // 10))
            use_amp = device.type == "cuda" and compute_dtype in (torch.float16, torch.bfloat16)
            scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and compute_dtype == torch.float16))
            amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=compute_dtype)) if use_amp else contextlib.nullcontext

            ckpts: list[dict[str, Any]] = []
            t_train = time.time()
            for step in range(1, total_steps + 1):
                if step <= warmup:
                    lr = 6e-4 * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr = 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + math.cos(math.pi * prog))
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
                        n_batches=4 if args.dry else 16, batch_size=min(16, bs),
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

            # ---- FINAL 100M 4-SLICE BARE 0%-MLP DEPTH PROFILE ----
            n_l = cfg.n_layers
            depth_slices = {
                "early_L0_L3": list(range(0, min(4, n_l))),
                "first_half_L0_L5": list(range(0, max(2, n_l // 2))),
                "second_half_L6_L11": list(range(max(1, n_l // 2), n_l)),
                "full_L0_L11": list(range(0, n_l)),
            }
            depth_profile: dict[str, Any] = {}
            for sname, idxs in depth_slices.items():
                sl = model.extract_bare_0mlp_slice(idxs, compute_dtype).to(device)
                depth_profile[sname] = _eval_slice_quick_tasks(
                    sl, c1a_task=c1a_task, c2_task=c2_task, p2_train=p2_train, p2_eval=p2_eval,
                    device=device, train_steps=probe_steps, p2_steps=p2_steps, batch_size=probe_bs, dry=args.dry,
                )
                print(
                    f"  [{run_id} Depth {sname:18s}] C1a={depth_profile[sname]['c1a_l64']:.4f} "
                    f"C2={depth_profile[sname]['c2_l64']:.4f} P2={depth_profile[sname]['p2_shuf_l64']:.4f}",
                    flush=True,
                )
                del sl
                _cleanup_mem()

            # ---- FINAL 100M FULL EXP 17O OPERATOR BATTERY ----
            full_sl = model.extract_bare_0mlp_slice(range(n_l), compute_dtype).to(device)
            op_17o, jac_m = _eval_full_17o_battery(
                full_sl, probes=probes, device=device, train_steps=probe_steps, batch_size=probe_bs, dry=args.dry,
            )
            np.savez_compressed(arrays_dir / f"{run_id}.npz", jac=jac_m.numpy())

            # ---- LIVE 64-EPISODE CLOSED-LOOP SHOCK ROBOTICS: FULL 12L & HALF-DEPTH 6L (L0..L5)! ----
            robotics_100m: dict[str, Any] = {}
            if rob_envs is not None:
                robotics_100m["full_L0_L11"] = _eval_slice_robotics(
                    full_sl, rob_envs, device=device, dry=args.dry, seed_offset=0,
                )
                half_sl = model.extract_bare_0mlp_slice(depth_slices["first_half_L0_L5"], compute_dtype).to(device)
                robotics_100m["first_half_L0_L5"] = _eval_slice_robotics(
                    half_sl, rob_envs, device=device, dry=args.dry, seed_offset=100,
                )
                del half_sl
                _cleanup_mem()
                print(
                    f"  [{run_id} Robotics] Full(12L) quad2d={robotics_100m['full_L0_L11']['quad2d']['post_shock_rmse']:.4f} "
                    f"(crash={robotics_100m['full_L0_L11']['quad2d']['crash_rate']:.2f}) "
                    f"arm2link={robotics_100m['full_L0_L11']['arm2link']['post_shock_rmse']:.4f} | "
                    f"Half(L0..5) quad2d={robotics_100m['first_half_L0_L5']['quad2d']['post_shock_rmse']:.4f} "
                    f"(crash={robotics_100m['first_half_L0_L5']['quad2d']['crash_rate']:.2f}) "
                    f"arm2link={robotics_100m['first_half_L0_L5']['arm2link']['post_shock_rmse']:.4f}",
                    flush=True,
                )

            del full_sl, model, opt
            _cleanup_mem()

            rec = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "arm": arm,
                "pe_variant": ARM_SPECS[arm][0],
                "rom_site": ARM_SPECS[arm][1],
                "seed": int(seed),
                "n_backbone_params": int(n_backbone),
                "n_rom_params": int(n_rom),
                "checkpoints": ckpts,
                "depth_profile_100m": depth_profile,
                "operator_17o_100m": op_17o,
                "robotics_100m": robotics_100m,
                "elapsed_sec": float(time.time() - t_r),
            }
            all_runs[run_id] = rec
            atomic_write_json(rpath, strip_non_json(rec))
            sync_dir_to_s3(out_dir, args.s3_sync_prefix)
            print(
                f"  [DONE {run_id}] k1={op_17o['kappa_mse']['k1']:.3f}->kMax={op_17o['kappa_mse'][f'k{int(kappas[-1])}']:.3f} "
                f"flush={op_17o['shock_c1a']['shock_flush_ratio_stale_over_fresh']:.3f} shC1a={op_17o['shock_c1a']['late_post_mse']:.3f} "
                f"d16={op_17o['d16_l64']:.3f} cos(RLS/FF90)={op_17o['jac_cos_vs_algos']['rls_exact']:.3f}/{op_17o['jac_cos_vs_algos']['ff_rls_090']:.3f} "
                f"({rec['elapsed_sec']:.1f}s)",
                flush=True,
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17t_platonic_architecture",
        "arms": arm_list,
        "seeds": list(args.seeds),
        "runs": all_runs,
        "elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17T] ALL DONE in {(time.time() - t0_all)/60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
