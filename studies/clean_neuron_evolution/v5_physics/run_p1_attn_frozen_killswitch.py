"""Phase 1: Attention-Frozen Inception Kill-Switch on Pythia-160M from step0.

Directly discriminates Law 1 (Manifold-First vs Lexical-First symmetry breaking):
  - arm1_full        : Full Pythia-160M trainable from step0 for --steps (default 512).
  - arm2_attn_frozen : Freeze all attention (query_key_value, dense) parameters at step0;
                       train embeddings + MLPs + LayerNorms + LM head.

Evaluates at step0, 64, 128, 256, 512:
  - val_loss
  - prefix-matching induction-head score
  - F1_trained / F1_init (top_1pct, bot_92.2pct)
  - q = 92.2% rot/nat KL (both zero-ablation and mean-ablation) + rho_mean

Saves: <out_dir>/p1_attn_frozen_killswitch.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.experiments.run_v4_quantile_bpr import (
    compute_f1_trained_vs_init_fp32,
)
from studies.clean_neuron_evolution.v5_physics.run_p1_inception_microscope import (
    P1_F1_BINS,
    compute_induction_head_score,
    eval_clock3_zero_and_mean_ablation,
    load_hf_model,
)

MODEL_ID = "EleutherAI/pythia-160m"
EVAL_LAYERS = [2, 5, 8, 10]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def freeze_attention_params(model: nn.Module) -> Dict[str, Any]:
    """Freeze all attention parameters (query_key_value, dense) while keeping MLPs/embeds/LNs/LM head trainable."""
    frozen_names: List[str] = []
    trainable_params = 0
    frozen_params = 0

    for name, param in model.named_parameters():
        is_attn = (".attention." in name) or name.startswith("attention.")
        if is_attn:
            param.requires_grad = False
            frozen_names.append(name)
            frozen_params += int(param.numel())
        else:
            param.requires_grad = True
            trainable_params += int(param.numel())

    if not frozen_names:
        raise RuntimeError("freeze_attention_params matched zero attention parameters!")

    return {
        "n_frozen_tensors": len(frozen_names),
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "frozen_names_sample": frozen_names[:8],
    }


def _stream_wikitext_train_and_eval(
    tokenizer,
    n_train_seqs: int,
    n_heldout: int,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically stream non-overlapping WikiText-103 sequences for training + held-out eval."""
    from datasets import load_dataset

    total = int(n_train_seqs) + int(n_heldout)
    _log(f"Streaming {total} WikiText-103 sequences ({n_train_seqs} train + {n_heldout} held-out) x {seq_len}...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    seen: set[bytes] = set()
    seqs: List[np.ndarray] = []

    for row in ds:
        txt = row.get("text", "")
        if not isinstance(txt, str):
            continue
        s = txt.strip()
        if len(s) < 200 or s.startswith("="):
            continue
        h = hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=16).digest()
        if h in seen:
            continue
        toks = tokenizer.encode(s, add_special_tokens=False)
        if len(toks) < seq_len:
            continue
        seen.add(h)
        # Slice into non-overlapping chunks of seq_len so we reach n_train_seqs quickly
        for off in range(0, len(toks) - seq_len + 1, seq_len):
            seqs.append(np.asarray(toks[off : off + seq_len], dtype=np.int64))
            if len(seqs) >= total:
                break
        if len(seqs) >= total:
            break

    if len(seqs) < total:
        raise RuntimeError(f"Only collected {len(seqs)}/{total} sequences from wikitext-103-raw-v1")

    all_arr = np.stack(seqs[:total], axis=0)
    return all_arr[:n_train_seqs], all_arr[n_train_seqs : n_train_seqs + n_heldout]


@torch.inference_mode()
def evaluate_arm_step(
    model: nn.Module,
    heldout_ids: np.ndarray,
    step: int,
    layers: Sequence[int],
    eval_batch_size: int,
    n_dirs_f1: int,
    n_init_seeds: int,
    n_ind_seqs: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate val_loss, induction score, F1_trained/F1_init, and q=92.2% rot/nat KL (zero & mean)."""
    was_training = model.training
    model.eval()
    try:
        adapter = MLPAdapter.from_model(model)
        vocab_size = int(model.get_input_embeddings().weight.shape[0])

        induction = compute_induction_head_score(
            model, vocab_size=vocab_size, device=device, n_seqs=n_ind_seqs, half_len=40, seed=seed + 111
        )

        # F1_trained / F1_init on heldout h_in
        h_by_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        for start in range(0, heldout_ids.shape[0], eval_batch_size):
            b_ids = torch.as_tensor(heldout_ids[start : start + eval_batch_size], dtype=torch.long, device=device)
            io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
            for l in layers:
                h_by_layer[l].append(io[l]["h_in"][:, 1:, :].reshape(-1, adapter.d_model))

        f1_by_layer: Dict[str, Any] = {}
        for l_idx, l in enumerate(layers):
            h_cat = torch.cat(h_by_layer[l], dim=0)
            w_layer = adapter._extract_layer_weights_fp32_torch(l, fold_pre_ln=True)
            f1_by_layer[str(l)] = compute_f1_trained_vs_init_fp32(
                h_in=h_cat,
                arch=adapter.arch,
                weights_trained=w_layer,
                gelu_approx=adapter.gelu_approx,
                bin_specs=P1_F1_BINS,
                n_dirs=n_dirs_f1,
                n_init_seeds=n_init_seeds,
                seed=seed + 300 + l_idx * 17,
            )
            del h_cat, w_layer
        del h_by_layer

        f1_agg: Dict[str, Dict[str, float]] = {}
        for b_name, _, _ in P1_F1_BINS:
            f1_agg[b_name] = {
                "F1_trained": float(np.mean([f1_by_layer[str(l)]["bins"][b_name]["F1_trained"] for l in layers])),
                "F1_init": float(np.mean([f1_by_layer[str(l)]["bins"][b_name]["F1_init"] for l in layers])),
                "F1_learned_ratio": float(np.mean([f1_by_layer[str(l)]["bins"][b_name]["F1_learned_ratio"] for l in layers])),
            }

        clock3 = eval_clock3_zero_and_mean_ablation(
            adapter=adapter,
            heldout_ids=heldout_ids,
            layers=layers,
            q=0.922,
            batch_size=eval_batch_size,
            seed=seed,
            device=device,
        )

        return {
            "step": int(step),
            "val_loss": float(clock3["val_loss"]),
            "induction": induction,
            "f1": f1_agg,
            "ablation_922": clock3,
        }
    finally:
        if was_training:
            model.train()


def run_arm(
    arm_name: str,
    freeze_attn: bool,
    train_ids: np.ndarray,
    heldout_ids: np.ndarray,
    steps: int,
    eval_steps: Sequence[int],
    batch_size: int,
    lr: float,
    seed: int,
    smoke: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Train one arm from Pythia-160M step0 and evaluate at eval_steps."""
    _log(f"=== Running {arm_name} (freeze_attn={freeze_attn}, steps={steps}) ===")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    model = load_hf_model(MODEL_ID, "step0", device)
    # Train in fp32 for exact numerical stability (Pythia-160M fits easily in fp32 on any GPU/CPU)
    model.to(torch.float32)

    freeze_info: Dict[str, Any]
    attn_snapshot: Dict[str, torch.Tensor] = {}
    if freeze_attn:
        freeze_info = freeze_attention_params(model)
        for name, p in model.named_parameters():
            if not p.requires_grad:
                attn_snapshot[name] = p.detach().clone().cpu()
    else:
        for p in model.parameters():
            p.requires_grad = True
        freeze_info = {
            "n_frozen_tensors": 0,
            "frozen_params": 0,
            "trainable_params": sum(int(p.numel()) for p in model.parameters()),
        }

    eval_batch_size = min(32, max(4, heldout_ids.shape[0]))
    n_dirs_f1 = 32 if smoke else 64
    n_init_seeds = 1 if smoke else 3
    n_ind_seqs = 8 if smoke else 16

    eval_set = set(int(s) for s in eval_steps)
    trajectory: List[Dict[str, Any]] = []

    if 0 in eval_set:
        ev0 = evaluate_arm_step(
            model, heldout_ids, 0, EVAL_LAYERS, eval_batch_size, n_dirs_f1, n_init_seeds, n_ind_seqs, seed, device
        )
        trajectory.append(ev0)
        _log(
            f"[{arm_name} step=0] val_loss={ev0['val_loss']:.3f} | ind={ev0['induction']['max_head_score']:.3f} | "
            f"F1_rat={ev0['f1']['top_1pct']['F1_learned_ratio']:.2f} | "
            f"rot/nat(zero)={ev0['ablation_922']['zero_ablation']['rot_over_nat_kl']:.2f}x | "
            f"rot/nat(mean)={ev0['ablation_922']['mean_ablation']['rot_over_nat_kl']:.2f}x"
        )

    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=float(lr), betas=(0.9, 0.95), weight_decay=0.01)
    warmup_steps = min(32, max(1, steps // 10))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(max(warmup_steps, 1))
        prog = float(step_i - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)
    model.train()
    n_train = train_ids.shape[0]
    train_losses: List[float] = []

    for step in range(1, steps + 1):
        start = ((step - 1) * batch_size) % max(1, n_train - batch_size + 1)
        b_ids = torch.as_tensor(train_ids[start : start + batch_size], dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=b_ids, use_cache=False)
        logits = out.logits.to(torch.float32)
        loss = F.cross_entropy(
            logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]),
            b_ids[:, 1:].contiguous().view(-1),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        train_losses.append(float(loss.item()))

        if step in eval_set:
            ev = evaluate_arm_step(
                model, heldout_ids, step, EVAL_LAYERS, eval_batch_size, n_dirs_f1, n_init_seeds, n_ind_seqs, seed, device
            )
            trajectory.append(ev)
            _log(
                f"[{arm_name} step={step}] train_loss={loss.item():.3f} | val_loss={ev['val_loss']:.3f} | "
                f"ind={ev['induction']['max_head_score']:.3f} | "
                f"F1_rat={ev['f1']['top_1pct']['F1_learned_ratio']:.2f} | "
                f"rot/nat(zero)={ev['ablation_922']['zero_ablation']['rot_over_nat_kl']:.2f}x | "
                f"rot/nat(mean)={ev['ablation_922']['mean_ablation']['rot_over_nat_kl']:.2f}x"
            )

    max_frozen_drift = 0.0
    if freeze_attn:
        for name, p in model.named_parameters():
            if name in attn_snapshot:
                diff = float((p.detach().cpu() - attn_snapshot[name]).abs().max().item())
                if diff > max_frozen_drift:
                    max_frozen_drift = diff
        if max_frozen_drift > 0.0:
            raise AssertionError(f"Frozen attention parameters drifted by {max_frozen_drift:.3e}!")

    del model, optimizer, scheduler, attn_snapshot
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm_name": arm_name,
        "freeze_attn": bool(freeze_attn),
        "freeze_info": freeze_info,
        "max_frozen_drift": max_frozen_drift,
        "final_train_loss": float(train_losses[-1]) if train_losses else 0.0,
        "trajectory": trajectory,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Attention-Frozen Inception Kill-Switch")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="studies/clean_neuron_evolution/results/v5/p1",
        help="Output directory",
    )
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke:
        steps = min(args.steps, 8)
        eval_steps = sorted(set([0, max(1, steps // 2), steps]))
        batch_size = min(args.batch_size, 4)
        n_heldout = 8
    else:
        steps = int(args.steps)
        base_evals = [0, 64, 128, 256, 512]
        eval_steps = sorted(set([s for s in base_evals if s <= steps] + [steps]))
        batch_size = int(args.batch_size)
        n_heldout = 64

    n_train_seqs = max(steps * batch_size, 64)
    _log(
        f"Phase 1 Attention-Frozen Kill-Switch | device={device} | steps={steps} | "
        f"eval_steps={eval_steps} | smoke={args.smoke}"
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    train_ids, heldout_ids = _stream_wikitext_train_and_eval(
        tokenizer, n_train_seqs=n_train_seqs, n_heldout=n_heldout, seq_len=args.seq_len
    )

    arm1 = run_arm(
        arm_name="arm1_full",
        freeze_attn=False,
        train_ids=train_ids,
        heldout_ids=heldout_ids,
        steps=steps,
        eval_steps=eval_steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=args.seed,
        smoke=args.smoke,
        device=device,
    )
    arm2 = run_arm(
        arm_name="arm2_attn_frozen",
        freeze_attn=True,
        train_ids=train_ids,
        heldout_ids=heldout_ids,
        steps=steps,
        eval_steps=eval_steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=args.seed,
        smoke=args.smoke,
        device=device,
    )

    result = {
        "model_id": MODEL_ID,
        "init_revision": "step0",
        "steps": steps,
        "eval_steps": eval_steps,
        "batch_size": batch_size,
        "seq_len": int(args.seq_len),
        "lr": float(args.lr),
        "seed": int(args.seed),
        "eval_layers": EVAL_LAYERS,
        "arms": {
            "arm1_full": arm1,
            "arm2_attn_frozen": arm2,
        },
    }
    out_path = out_dir / "p1_attn_frozen_killswitch.json"
    atomic_write_json(out_path, result)
    _log(f"Wrote kill-switch results to {out_path}")


if __name__ == "__main__":
    main()
