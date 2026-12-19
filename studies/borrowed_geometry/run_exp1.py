"""Experiment 1 runner: Borrowed Geometry (Suites 1A, 1B, 1C).

Model-agnostic runner supporting Llama-3.1-8B, Qwen2.5-7B, Gemma-2/3, etc.:
  - Suite 1A: 1-hop Associative Recall (L=2..8 -> OOD up to L=60, unique keys)
  - Suite 1B: 2-hop Pointer Chasing (L=2..6 -> OOD up to L=30)
  - Suite 1C: Zero-OOD Fixed-Length (L=16) Low-Data Sample Efficiency (N in {500, 2000})

Loads the HF model ONCE on CPU, runs a Gate-3 slice parity check, extracts needed
FrozenHFSlice objects (+ mid-slice stats calibration), deletes the full HF model
before training, writes atomic per-arm JSONs, and rebuilds summary.json after every arm.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    InputStatsMatcher,
    RoPETransformer,
    _get_base_backbone,
    calibrate_layer_stats,
)
from studies.borrowed_geometry.lib.tasks import AssociativeRecallTask, MultiHopRecallTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer

DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# 32 diverse English snippets for opt-in InputStatsMatcher calibration (skip_bos=True).
CALIBRATION_TEXTS: tuple[str, ...] = (
    "The rapid expansion of orbital launch capacity has reshaped satellite communications globally.",
    "In linear algebra, every real symmetric matrix can be orthogonally diagonalized.",
    "After the heavy autumn rain, the river rose two meters above its limestone banks.",
    "def binary_search(arr, target): lo, hi = 0, len(arr) - 1; return lo",
    "During the fourteenth century, maritime trade linked Venice, Alexandria, and Bruges.",
    "Photosynthesis converts solar energy into chemical bonds stored inside glucose molecules.",
    "Please remember to verify the calibration offsets before starting the overnight batch.",
    "Although the symphony opened softly in D minor, the brass finale shook the hall.",
    "A hash table provides expected constant-time lookup when collisions remain bounded.",
    "Ocean currents redistribute equatorial heat toward higher latitudes across both hemispheres.",
    "The committee reviewed three proposals before voting unanimously to fund the bridge repair.",
    "Quantum tunneling allows alpha particles to escape nuclei despite the Coulomb barrier.",
    "Baking sourdough requires balancing hydration, ambient temperature, and wild yeast activity.",
    "By the time the train reached Zurich, snow had covered every platform roof.",
    "Gradient clipping prevents exploding updates when training deep recurrent or residual networks.",
    "Archaeologists uncovered bronze tools, ceramic amphorae, and carved ivory seals near the harbor.",
    "When comparing two estimators, variance and bias must be evaluated jointly on held-out data.",
    "The kestrel hovered effortlessly against the coastal wind before diving into the grass.",
    "Modern compilers apply loop unrolling, dead-code elimination, and register allocation passes.",
    "She folded the faded map carefully and tucked it inside her leather notebook.",
    "Plate tectonics explains both mid-ocean ridges and deep subduction trenches around the Pacific.",
    "Central banks adjust short-term policy rates to anchor inflation expectations over time.",
    "A balanced binary search tree maintains logarithmic height across arbitrary insertions and deletions.",
    "Freshly roasted coffee beans release carbon dioxide rapidly during the first forty-eight hours.",
    "In 1919, solar eclipse observations confirmed gravitational light bending predicted by relativity.",
    "The lighthouse beam swept steadily across the fog-shrouded channel every twelve seconds.",
    "Distributed consensus protocols must tolerate message delays, packet loss, and node restarts.",
    "Botanists cataloged forty distinct orchid species thriving along the cloud-forest canopy.",
    "Careful ablation studies separate genuine algorithmic transfer from accidental capacity advantages.",
    "The carpenter planed the oak tabletop until its grain shone smoothly under afternoon light.",
    "Antibiotic resistance emerges through natural selection whenever bacterial populations face pressure.",
    "Statistical mechanics bridges microscopic particle dynamics with macroscopic thermodynamic laws.",
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _extract_rope_base(cfg: Any) -> float:
    text_cfg = getattr(cfg, "text_config", cfg)
    val = getattr(text_cfg, "rope_theta", None)
    if val is not None:
        return float(val)
    rp = getattr(text_cfg, "rope_parameters", None)
    if isinstance(rp, dict):
        if rp.get("rope_theta") is not None:
            return float(rp["rope_theta"])
        full = rp.get("full_attention")
        if isinstance(full, dict) and full.get("rope_theta") is not None:
            return float(full["rope_theta"])
        for sub in rp.values():
            if isinstance(sub, dict) and sub.get("rope_theta") is not None:
                return float(sub["rope_theta"])
    return 500_000.0


def _resolve_slices(
    num_layers: int, mid_start: int | None, early_start: int | None, slice_len: int | None, dryrun: bool
) -> tuple[tuple[int, int], tuple[int, int]]:
    slen = slice_len if slice_len is not None else (4 if dryrun else 6)
    ms = mid_start if mid_start is not None else (8 if dryrun else round(0.375 * num_layers))
    es = early_start if early_start is not None else (4 if dryrun else round(0.1875 * num_layers))
    mid, early = (ms, ms + slen - 1), (es, es + slen - 1)
    for label, (s, e) in (("mid", mid), ("early", early)):
        if not (0 <= s <= e < num_layers):
            raise ValueError(f"Invalid {label} slice [{s}, {e}] for {num_layers}-layer model")
    return mid, early


@torch.no_grad()
def _gate3_parity_check(hf_model: torch.nn.Module, compute_dtype: torch.dtype, hidden_dim: int) -> float:
    """Verify FrozenHFSlice(0, 1) matches full hf_model hidden states before training."""
    x = torch.randn(1, 8, hidden_dim, generator=torch.Generator(device="cpu").manual_seed(0))
    base = _get_base_backbone(hf_model)
    dev = next(base.parameters()).device
    ref = base(
        inputs_embeds=x.to(device=dev, dtype=compute_dtype), output_hidden_states=True, use_cache=False
    ).hidden_states[2].float().cpu()
    sl = FrozenHFSlice.from_hf_model(hf_model, 0, 1, compute_dtype=compute_dtype).to(dev)
    max_diff = float((sl(x.to(dev)).cpu() - ref).abs().max().item())
    del sl
    tol = 1e-4 if compute_dtype == torch.float32 else 5e-2
    if not (max_diff < tol):
        raise RuntimeError(f"Gate-3 parity check FAILED: max_abs_diff={max_diff:.6g} >= {tol}")
    return max_diff


def build_arm_specs(args: argparse.Namespace, suites: list[str]) -> list[dict[str, Any]]:
    dry = args.dryrun_synthetic
    bs = min(args.batch_size, 8) if dry else args.batch_size
    eval_n, eval_bs = (8, 8) if dry else (512, 64)

    def _cfg(
        steps: int, lr: float, min_l: int, max_l: int, eval_ls: tuple[int, ...],
        rand_pos_max: int = 0, finite_n: int | None = None, eval_every: int = 1000, log_every: int = 500,
    ) -> TrainConfig:
        s = 6 if dry else steps
        return TrainConfig(
            seed=args.seed, total_steps=s, batch_size=bs, lr=lr,
            warmup_steps=2 if dry else min(500, max(1, s // 10)),
            train_min_len=min_l, train_max_len=max_l, eval_lengths=eval_ls,
            eval_every=6 if dry else min(eval_every, s),
            eval_samples_per_length=eval_n, eval_batch_size=eval_bs,
            log_every=3 if dry else min(log_every, s),
            rand_pos_max=rand_pos_max, finite_train_size=finite_n,
        )

    arms: list[dict[str, Any]] = []
    if "1a" in suites:
        ev = (4, 8, 12, 20, 30, 60)
        for name, bb, lr, rp in (
            ("1a_frozen_mid", "mid", 1e-3, 0),
            ("1a_frozen_early", "early", 1e-3, 0),
            ("1a_frozen_mid_stats", "mid_stats", 1e-3, 0),
            ("1a_row_shuffle", "row_shuffle", 1e-3, 0),
            ("1a_layer_shuffle", "layer_shuffle", 1e-3, 0),
            ("1a_frt_rope", "frt_rope", 1e-3, 0),
            ("1a_mt_rope", "mt_rope", 3e-4, 0),
            ("1a_mt_rope_randpos", "mt_rope", 3e-4, 140),
        ):
            arms.append({"name": name, "suite": "1a", "task_kind": "assoc_recall",
                         "backbone_kind": bb, "train_cfg": _cfg(args.steps_1a, lr, 2, 8, ev, rand_pos_max=rp)})
    if "1b" in suites:
        ev = (4, 6, 12, 20, 30)
        for name, bb, lr, rp in (
            ("1b_frozen_mid", "mid", 1e-3, 0),
            ("1b_frozen_early", "early", 1e-3, 0),
            ("1b_row_shuffle", "row_shuffle", 1e-3, 0),
            ("1b_frt_rope", "frt_rope", 1e-3, 0),
            ("1b_mt_rope", "mt_rope", 3e-4, 0),
            ("1b_mt_rope_randpos", "mt_rope", 3e-4, 140),
        ):
            arms.append({"name": name, "suite": "1b", "task_kind": "multihop",
                         "backbone_kind": bb, "train_cfg": _cfg(args.steps_1b, lr, 2, 6, ev, rand_pos_max=rp)})
    if "1c" in suites:
        for n_train in (500, 2000):
            for suffix, bb, lr in (
                ("frozen_mid", "mid", 1e-3), ("frozen_early", "early", 1e-3),
                ("row_shuffle", "row_shuffle", 1e-3), ("frt_rope", "frt_rope", 1e-3),
                ("mt_rope", "mt_rope", 3e-4),
            ):
                arms.append({"name": f"1c_n{n_train}_{suffix}", "suite": "1c", "task_kind": "assoc_recall",
                             "backbone_kind": bb, "train_cfg": _cfg(
                                 args.steps_1c, lr, 16, 16, (16,), finite_n=n_train, eval_every=500, log_every=250)})
    return arms


def _rebuild_summary(out_dir: Path, meta: dict[str, Any], arm_specs: list[dict[str, Any]]) -> dict[str, Any]:
    arms_dir = out_dir / "arms"
    ordered = [a["name"] for a in arm_specs]
    disk_names = [p.stem for p in sorted(arms_dir.glob("*.json"))] if arms_dir.exists() else []
    arms_summary: dict[str, Any] = {}
    for name in dict.fromkeys(ordered + disk_names):
        p = arms_dir / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        arms_summary[name] = {
            k: d.get(k) for k in (
                "suite", "backbone_kind", "slice_indices", "trainable_params",
                "frozen_params", "final_eval", "best_eval", "total_wall_s",
            )
        }
    pending = [n for n in ordered if n not in arms_summary]
    summary = {
        "meta": meta,
        "completed_count": len(arms_summary),
        "total_planned": len(arms_summary) + len(pending),
        "completed_arms": list(arms_summary.keys()),
        "pending_arms": pending,
        "arms": arms_summary,
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


def _load_model_and_extract(
    args: argparse.Namespace,
    compute_dtype: torch.dtype,
    device: torch.device,
    needed_kinds: set[str],
    existing_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, FrozenHFSlice], tuple[torch.Tensor, torch.Tensor] | None]:
    needs_hf_weights = bool(needed_kinds & {"mid", "mid_stats", "early", "row_shuffle", "layer_shuffle"})
    if not needs_hf_weights:
        if args.dryrun_synthetic:
            cfg = LlamaConfig(
                vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rope_theta=500_000.0,
            )
            model_label = "synthetic_llama_16L_h64"
        else:
            cfg = AutoConfig.from_pretrained(args.model_id)
            model_label = args.model_id
        text_cfg = getattr(cfg, "text_config", cfg)
        hidden_dim, inter_dim = int(text_cfg.hidden_size), int(text_cfg.intermediate_size)
        num_layers, num_heads = int(text_cfg.num_hidden_layers), int(text_cfg.num_attention_heads)
        rope_base = _extract_rope_base(cfg)
        mid_slice, early_slice = _resolve_slices(
            num_layers, args.mid_start, args.early_start, args.slice_len, args.dryrun_synthetic
        )
        gate3_diff = existing_meta.get("gate3_max_abs_diff") if existing_meta else None
        print(
            f"[Exp1 Startup] config-only load (no frozen HF slices pending): model={model_label} "
            f"layers={num_layers} H={hidden_dim} I={inter_dim} heads={num_heads} rope_base={rope_base:g}",
            flush=True,
        )
        meta = {
            "model_id": model_label, "dryrun_synthetic": args.dryrun_synthetic, "seed": args.seed,
            "device": args.device, "dtype": args.dtype, "hidden_dim": hidden_dim,
            "intermediate_dim": inter_dim, "num_layers": num_layers, "num_heads": num_heads,
            "rope_base": rope_base, "mid_slice": list(mid_slice), "early_slice": list(early_slice),
            "slice_len": mid_slice[1] - mid_slice[0] + 1, "gate3_max_abs_diff": gate3_diff,
        }
        return meta, {}, None

    if args.dryrun_synthetic:
        torch.manual_seed(args.seed)
        cfg = LlamaConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rope_theta=500_000.0,
        )
        hf_model: torch.nn.Module = LlamaForCausalLM(cfg)
        rotary_fp32 = copy.deepcopy(hf_model.model.rotary_emb)
        hf_model = hf_model.to(dtype=compute_dtype)
        hf_model.model.rotary_emb = rotary_fp32
        hf_model = hf_model.to(device).eval()
        model_label = "synthetic_llama_16L_h64"
    else:
        dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model_id, low_cpu_mem_usage=True, **{dtype_kw: compute_dtype}
        ).to(device).eval()
        model_label = args.model_id

    text_cfg = getattr(hf_model.config, "text_config", hf_model.config)
    hidden_dim, inter_dim = int(text_cfg.hidden_size), int(text_cfg.intermediate_size)
    num_layers, num_heads = int(text_cfg.num_hidden_layers), int(text_cfg.num_attention_heads)
    rope_base = _extract_rope_base(hf_model.config)
    mid_slice, early_slice = _resolve_slices(
        num_layers, args.mid_start, args.early_start, args.slice_len, args.dryrun_synthetic
    )
    gate3_diff = _gate3_parity_check(hf_model, compute_dtype, hidden_dim)
    print(
        f"[Exp1 Startup] model={model_label} layers={num_layers} H={hidden_dim} I={inter_dim} "
        f"heads={num_heads} rope_base={rope_base:g} mid=L{mid_slice[0]}-{mid_slice[1]} "
        f"early=L{early_slice[0]}-{early_slice[1]} gate3_max_abs_diff={gate3_diff:.3e}",
        flush=True,
    )

    slices: dict[str, FrozenHFSlice] = {}
    slice_plan = [
        ("mid", needed_kinds & {"mid", "mid_stats"}, mid_slice, "pretrained"),
        ("early", "early" in needed_kinds, early_slice, "pretrained"),
        ("row_shuffle", "row_shuffle" in needed_kinds, mid_slice, "row_shuffle"),
        ("layer_shuffle", "layer_shuffle" in needed_kinds, mid_slice, "layer_shuffle"),
    ]
    for key, active, (s, e), mode in slice_plan:
        if active:
            slices[key] = FrozenHFSlice.from_hf_model(
                hf_model, s, e, compute_dtype=compute_dtype, mode=mode, shuffle_seed=args.seed
            ).to("cpu")

    mid_stats: tuple[torch.Tensor, torch.Tensor] | None = None
    if "mid_stats" in needed_kinds:
        if args.dryrun_synthetic:
            gen = torch.Generator(device="cpu").manual_seed(args.seed)
            ids_list = [torch.randint(1, 256, (1, 24), generator=gen) for _ in CALIBRATION_TEXTS]
        else:
            tok = AutoTokenizer.from_pretrained(args.model_id)
            ids_list = [tok(t, return_tensors="pt", add_special_tokens=True)["input_ids"] for t in CALIBRATION_TEXTS]
        mid_stats = calibrate_layer_stats(hf_model, ids_list, layer_idx=mid_slice[0], device=None, skip_bos=True)
        print(
            f"[Exp1 Startup] calibrated mid stats at L{mid_slice[0]}: "
            f"mean_abs={mid_stats[0].abs().mean().item():.4f} std_mean={mid_stats[1].mean().item():.4f}",
            flush=True,
        )

    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "model_id": model_label, "dryrun_synthetic": args.dryrun_synthetic, "seed": args.seed,
        "device": args.device, "dtype": args.dtype, "hidden_dim": hidden_dim,
        "intermediate_dim": inter_dim, "num_layers": num_layers, "num_heads": num_heads,
        "rope_base": rope_base, "mid_slice": list(mid_slice), "early_slice": list(early_slice),
        "slice_len": mid_slice[1] - mid_slice[0] + 1, "gate3_max_abs_diff": gate3_diff,
    }
    return meta, slices, mid_stats


def run_exp1(args: argparse.Namespace) -> dict[str, Any]:
    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    if not suites or set(suites) - {"1a", "1b", "1c"}:
        raise ValueError(f"Invalid --suites {args.suites!r}; expected subset of 1a,1b,1c")
    compute_dtype = DTYPE_MAP[args.dtype]
    device, out_dir = torch.device(args.device), Path(args.out_dir)
    arms_dir = out_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    s_path = out_dir / "summary.json"
    existing_meta = json.loads(s_path.read_text(encoding="utf-8")).get("meta", {}) if s_path.exists() else {}

    arm_specs = build_arm_specs(args, suites)
    pending = [a for a in arm_specs if not (args.resume and (arms_dir / f"{a['name']}.json").exists())]
    if not pending:
        print(f"[Exp1] All {len(arm_specs)} arms already completed (--resume); rebuilding summary.", flush=True)
        return _rebuild_summary(out_dir, existing_meta, arm_specs)

    meta, slices, mid_stats = _load_model_and_extract(
        args, compute_dtype, device, {a["backbone_kind"] for a in pending}, existing_meta=existing_meta
    )
    _rebuild_summary(out_dir, meta, arm_specs)
    t_all = time.time()

    for spec in arm_specs:
        name, bb_kind = spec["name"], spec["backbone_kind"]
        arm_path = arms_dir / f"{name}.json"
        if args.resume and arm_path.exists():
            print(f"[Exp1] Skipping {name} (exists)", flush=True)
            continue

        task = (AssociativeRecallTask(num_bits=8, unique_keys=True)
                if spec["task_kind"] == "assoc_recall" else MultiHopRecallTask(num_bits=8))
        stats_matcher: InputStatsMatcher | None = None
        shared_slice: FrozenHFSlice | None = None
        slice_indices, layer_perm = None, None

        if bb_kind in ("mid", "mid_stats", "early", "row_shuffle", "layer_shuffle"):
            shared_slice = slices["mid" if bb_kind == "mid_stats" else bb_kind]
            backbone: torch.nn.Module = shared_slice
            slice_indices, layer_perm = list(shared_slice.layer_indices), shared_slice.layer_perm
            if bb_kind == "mid_stats":
                assert mid_stats is not None
                stats_matcher = InputStatsMatcher(mid_stats[0], mid_stats[1], learnable_affine=True)
        elif bb_kind == "frt_rope":
            backbone = RoPETransformer(
                hidden_dim=meta["hidden_dim"], num_layers=meta["slice_len"], n_heads=meta["num_heads"],
                intermediate_dim=meta["intermediate_dim"], rope_base=meta["rope_base"],
                init_seed=args.seed, freeze=True, compute_dtype=compute_dtype,
            )
        elif bb_kind == "mt_rope":
            mt_h, mt_heads, mt_i = (64, 4, 128) if args.dryrun_synthetic else (256, 8, 1024)
            backbone = RoPETransformer(
                hidden_dim=mt_h, num_layers=meta["slice_len"], n_heads=mt_heads,
                intermediate_dim=mt_i, rope_base=meta["rope_base"], init_seed=args.seed, freeze=False,
            )
        else:
            raise ValueError(f"Unknown backbone_kind: {bb_kind!r}")

        model = LinearTransferModel(backbone, task.input_dim, task.output_dim, stats_matcher, init_seed=args.seed)
        print(
            f"\n=== [{name}] suite={spec['suite']} bb={bb_kind} trainable={model.trainable_param_count():,} "
            f"frozen={model.frozen_param_count():,} steps={spec['train_cfg'].total_steps} lr={spec['train_cfg'].lr:g} ===",
            flush=True,
        )
        try:
            res = train_transfer(model, task, spec["train_cfg"], device=device, verbose=True)
        finally:
            if shared_slice is not None:
                shared_slice.to("cpu")
            del model
            if shared_slice is None:
                del backbone
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        payload = {
            "arm": name, "suite": spec["suite"], "task_kind": spec["task_kind"],
            "backbone_kind": bb_kind, "model_id": meta["model_id"], "rope_base": meta["rope_base"],
            "slice_indices": slice_indices, "layer_perm": layer_perm, **res,
        }
        _atomic_write_json(arm_path, payload)
        _rebuild_summary(out_dir, meta, arm_specs)

    print(f"\n[Exp1] Done in {time.time() - t_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return _rebuild_summary(out_dir, meta, arm_specs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Borrowed Geometry Experiment 1 runner (Suites 1A/1B/1C)")
    p.add_argument("--model-id", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp1_llama31_8b")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--steps-1a", type=int, default=10000)
    p.add_argument("--steps-1b", type=int, default=15000)
    p.add_argument("--steps-1c", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--suites", type=str, default="1a,1b,1c")
    p.add_argument("--mid-start", type=int, default=None)
    p.add_argument("--early-start", type=int, default=None)
    p.add_argument("--slice-len", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dryrun-synthetic", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp1(parse_args())
