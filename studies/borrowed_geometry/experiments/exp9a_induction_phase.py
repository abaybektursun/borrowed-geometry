"""Experiment 9A-v2: Crossing the Synthetic Induction-Head Phase Transition (V=256).

Tests the exact Stage-2 prediction from Exp 9A:
  - At V=4096 / 60M tokens, `ar_bursty` compiled Stage 1 (`prev_token=0.996`)
    but not Stage 2 (`induction=0.056`), unlocking forward `Synth -> Qwen/ProtGPT2`
    stitching (0.343/0.301 and 0.563/0.501) while intact `ar_bursty` and reverse
    `Qwen/ProtGPT2 -> Synth` stayed at chance (0.95-0.98).
  - Dropping vocab to V=256 with stronger bursty copying (`burst_prob=0.60`,
    `min_span=4, max_span=12`, 80M tokens) pushes `ar_bursty_v256` cleanly past the
    Stage-2 induction-head phase transition (`induction > 0.80`), testing whether:
      (1) intact `ar_bursty_v256` snaps on across 1A, C1a, C2, L4-B, P2,
      (2) exact matched-token `mlm_bursty_v256` and `ar_iid_v256` stay at chance, and
      (3) BOTH directions (`Synth -> Qwen/ProtGPT2` AND `Qwen/ProtGPT2 -> Synth`)
          now succeed under zero-shot Ridge stitching with full 4-control double-necessity.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from studies.borrowed_geometry.experiments.exp9_compiler_robotics import (
    DTYPE_MAP,
    TARGET_BRAIN_SPECS,
    _atomic_save_pt,
    _atomic_write_json,
    _cleanup_cuda,
    _compiler_slice_bounds,
    _ensure_target_stitch_adapters,
    _load_compiler_lm,
    _load_saved_transfer_model,
    _load_target_backbone,
    _make_task,
    _make_transfer_train_cfg,
    _maybe_evict,
    _strip_tensors_for_json,
    _task_lengths,
    _task_loss_kind,
)
import studies.borrowed_geometry.lib.exp9_compiler as cmod
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    probe_compiler_heads,
    sample_bursty_copy,
    train_compiler_model,
)
from studies.borrowed_geometry.lib.geometry import evaluate_zero_shot_stitch
from studies.borrowed_geometry.lib.tasks import derive_seed
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, ScalarRMSMatcher, train_transfer


def _v256_cfg(dry: bool) -> CompilerConfig:
    if dry:
        return CompilerConfig(
            n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
            vocab_size=64, max_seq_len=32,
        )
    return CompilerConfig(
        n_layers=8, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1376,
        vocab_size=256, max_seq_len=256,
    )


def _train_v256_model(
    name: str,
    stream: str,
    objective: str,
    *,
    cfg: CompilerConfig,
    total_tokens: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    compute_dtype: torch.dtype,
    seed: int,
    ckpt_path: Path,
    json_path: Path,
    resume: bool,
) -> dict[str, Any]:
    if resume and ckpt_path.is_file() and json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))

    print(f"[Exp9A-v2 Pretrain:{name}] V={cfg.vocab_size} stream={stream} obj={objective} tok={total_tokens}", flush=True)
    t0 = time.time()

    orig_fn = cmod.STREAM_GENERATORS["bursty_copy"]
    if stream == "bursty_copy":
        def _strong_bursty(bs: int, sl: int, vs: int, sd: int) -> torch.Tensor:
            return sample_bursty_copy(
                bs, sl, vs, sd, alpha=1.0, burst_prob=0.60, min_span=4, max_span=12
            )
        cmod.STREAM_GENERATORS["bursty_copy"] = _strong_bursty

    try:
        model, metrics = train_compiler_model(
            cfg,
            stream_name=stream,
            objective=objective,
            total_tokens=total_tokens,
            batch_size=batch_size,
            lr=lr,
            device=device,
            dtype=compute_dtype,
            seed=seed,
            compile_model=False,
            verbose=True,
        )
    finally:
        cmod.STREAM_GENERATORS["bursty_copy"] = orig_fn

    probe = probe_compiler_heads(model, device=device, seed=derive_seed(f"exp9a_v2_probe::{name}"))
    max_prev = max(max(r) for r in probe["prev_token_scores"])
    max_ind = max(max(r) for r in probe["induction_scores"])
    print(f"[Exp9A-v2 Probe:{name}] max_prev={max_prev:.3f} max_ind={max_ind:.3f} cut={probe['suggested_cut_layer']}", flush=True)

    _atomic_save_pt(ckpt_path, {"cfg": cfg.__dict__, "state_dict": model.state_dict()})

    payload = {
        "name": name,
        "stream": stream,
        "objective": objective,
        "config": cfg.__dict__,
        "metrics": metrics,
        "head_probe": probe,
        "max_prev_token_score": max_prev,
        "max_induction_score": max_ind,
        "suggested_cut_layer": int(probe["suggested_cut_layer"]),
        "wall_s": round(time.time() - t0, 2),
    }
    _atomic_write_json(json_path, _strip_tensors_for_json(payload))
    del model
    _cleanup_cuda()
    return payload


def _eval_slice_tasks(
    mname: str,
    sl: FrozenCompilerSlice,
    *,
    is_mlm: bool,
    ckpt_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    task_keys = ["1a", "c1a", "c2", "l4b", "p2"]
    if is_mlm:
        task_keys += ["bidir_c1a", "bidir_l4b"]

    out_tasks: dict[str, Any] = {}
    for tk in task_keys:
        is_bidir = tk.startswith("bidir_")
        sl.bidirectional = is_bidir
        task_tr = _make_task(tk, dry=dry, for_train=True)
        task_ev = _make_task(tk, dry=dry, for_train=False)
        min_l, max_l, eval_ls = _task_lengths(tk, dry=dry)
        loss_kind = _task_loss_kind(tk)
        ck = ckpt_dir / f"adapter_{mname}_{tk}.pt"
        steps = 20 if dry else 1500
        cfg = _make_transfer_train_cfg(
            tk,
            steps=steps, dry=dry, save_ckpt_path=ck, batch_size=64, lr=1e-3,
            seed=derive_seed(f"exp9a_v2_tr::{mname}::{tk}"),
        )
        model = LinearTransferModel(
            backbone=sl,
            input_dim=task_tr.input_dim,
            output_dim=task_tr.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=1.0),
            loss_kind=loss_kind,
            pre_readout_rmsnorm=True,
        ).to(device)
        res = train_transfer(model, task_tr, cfg, device=device, verbose=False, eval_task=task_ev)
        out_tasks[tk] = {"final_eval": res["final_eval"], "ckpt_path": str(ck)}
        del model
        _cleanup_cuda()
    sl.bidirectional = False
    return {"model": mname, "tasks": out_tasks}


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    compute_dtype = DTYPE_MAP[args.dtype]
    dry = bool(args.dry)
    cfg = _v256_cfg(dry)
    total_tokens = 2048 if dry else int(args.total_tokens)
    bs = 8 if dry else 128
    lo, hi = _compiler_slice_bounds(dry)
    t_start = time.time()

    specs = [
        ("ar_bursty_v256", "bursty_copy", "causal", 9201),
        ("mlm_bursty_v256", "bursty_copy", "mlm", 9202),
        ("ar_iid_v256", "iid_zipf", "causal", 9203),
    ]

    pre_res: dict[str, Any] = {}
    for name, stream, obj, sd in specs:
        pre_res[name] = _train_v256_model(
            name, stream, obj, cfg=cfg, total_tokens=total_tokens, batch_size=bs, lr=1e-3,
            device=device, compute_dtype=compute_dtype, seed=sd,
            ckpt_path=ckpt_dir / f"compiler_{name}.pt",
            json_path=out_dir / "compiler" / f"pretrain_{name}.json",
            resume=args.resume,
        )

    eval_models = [
        ("ar_bursty_v256", "pretrained", False),
        ("ar_bursty_v256_rs", "row_shuffle", False),
        ("mlm_bursty_v256", "pretrained", True),
        ("ar_iid_v256", "pretrained", False),
    ]
    for mname, mode, is_mlm in eval_models:
        out_j = out_dir / "compiler" / f"transfer_{mname}.json"
        if args.resume and out_j.is_file():
            continue
        base_name = mname[:-3] if mname.endswith("_rs") else mname
        full_m = _load_compiler_lm(ckpt_dir / f"compiler_{base_name}.pt", device)
        sl = FrozenCompilerSlice(full_m, start=lo, end=hi, mode=mode, compute_dtype=compute_dtype).to(device)
        del full_m
        _cleanup_cuda()
        print(f"[Exp9A-v2 Transfer:{mname}] evaluating frozen slice", flush=True)
        res = _eval_slice_tasks(
            mname, sl, is_mlm=is_mlm, ckpt_dir=ckpt_dir, device=device, dry=dry, resume=args.resume
        )
        _atomic_write_json(out_j, _strip_tensors_for_json(res))
        del sl
        _cleanup_cuda()

    cal_l, te_l = (8, 16) if dry else (16, 64)
    n_c, n_t, s_bs = (8, 8, 4) if dry else (256, 256, 32)
    sp_s = max(2, min(4, int(pre_res["ar_bursty_v256"]["suggested_cut_layer"]) - lo)) if not dry else 1

    for target_tag in ("qwen_7b", "protgpt2"):
        out_st = out_dir / "stitch" / f"v256_to_{target_tag}.json"
        if args.resume and out_st.is_file():
            continue

        calib = _ensure_target_stitch_adapters(
            target_tag, ckpt_dir=ckpt_dir, cache_dir=cache_dir, device=device,
            compute_dtype=compute_dtype, dry=dry, resume=args.resume,
            t_start=t_start, max_minutes=float(args.max_minutes),
        )
        spec = TARGET_BRAIN_SPECS[target_tag]
        split_t = 1 if dry else 4
        bb_t = _load_target_backbone(target_tag, mode="pretrained", device=device, compute_dtype=compute_dtype, dry=dry)
        pairs: dict[str, Any] = {}
        try:
            for sname in ("ar_bursty_v256", "mlm_bursty_v256", "ar_iid_v256"):
                pairs[sname] = {}
                full_s = _load_compiler_lm(ckpt_dir / f"compiler_{sname}.pt", device)
                bb_s = FrozenCompilerSlice(full_s, start=lo, end=hi, mode="pretrained", compute_dtype=compute_dtype).to(device)
                del full_s
                try:
                    for tk in ("c1a", "c2"):
                        task_ev = _make_task(tk, dry=dry, for_train=False)
                        m_s = _load_saved_transfer_model(
                            bb_s, task_ev.input_dim, task_ev.output_dim,
                            ckpt_dir / f"adapter_{sname}_{tk}.pt",
                            loss_kind="mse",
                            calib_rms=1.0,
                            pre_readout_rmsnorm=True,
                        ).to(device).eval()
                        m_t = _load_saved_transfer_model(
                            bb_t, task_ev.input_dim, task_ev.output_dim,
                            ckpt_dir / f"target_{target_tag}_{tk}_pretrained.pt",
                            loss_kind="mse",
                            calib_rms=float(spec.get("calib_rms", 1.0)),
                            pre_readout_rmsnorm=bool(spec.get("pre_readout_rmsnorm", False)),
                            stats_calib=calib,
                        ).to(device).eval()
                        print(f"[Exp9A-v2 Stitch] {sname}(s={sp_s}) <-> {target_tag}(s={split_t}) [{tk}]", flush=True)
                        st = evaluate_zero_shot_stitch(
                            model_a=m_s, model_b=m_t, split_a=sp_s, split_b=split_t,
                            task=task_ev, cal_length=cal_l, test_length=te_l,
                            device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                        )
                        pairs[sname][tk] = {"split_synth": sp_s, "split_target": split_t, "stitch": st}
                        del m_s, m_t
                        _cleanup_cuda()
                finally:
                    del bb_s
                    _cleanup_cuda()
        finally:
            del bb_t
            _cleanup_cuda()
            if not dry and not args.no_evict:
                _maybe_evict(spec["repo_id"], target_tag, dry=dry, no_evict=args.no_evict)

        _atomic_write_json(out_st, _strip_tensors_for_json({"target": target_tag, "split_target": split_t, "pairs": pairs}))

    _atomic_write_json(out_dir / "summary.json", _strip_tensors_for_json({
        "pretrain": {k: {"max_prev": v["max_prev_token_score"], "max_ind": v["max_induction_score"], "cut": v["suggested_cut_layer"]} for k, v in pre_res.items()},
        "done": True,
    }))
    print("[Exp9A-v2] ALL DONE", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP.keys()))
    p.add_argument("--total-tokens", type=int, default=80_000_000)
    p.add_argument("--max-minutes", type=float, default=180.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--no-evict", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
