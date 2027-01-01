"""V7 Kill-Test C: Full-Dose Localization, Canonical & Write-Matched DARE,
Non-MLP Complement, Over-Scale Damage Control, and True BF16-Delivered On-Policy Replay
on OLMo-2-1124-7B (SFT -> Instruct, GSM8K n = 1,287).

Gate 0 Compliant Implementation (resolving Codex P0 #10-#13 & Claude P0 C1-C5, P1 #14-#18):
  1. Exact V6 Stage 2A Parity & Split Hygiene:
       - Pinned checkpoints: OLMo-2-1124-7B-SFT -> OLMo-2-1124-7B-Instruct
       - Exact V6 GSM8K test split (`seed=42`, `N=1,319`):
           `pass = [0:1287]`, disjoint `dev = [1287:1319]` (`dev_cal = [1287:1303]`, `dev_val = [1303:1319]`).
       - Exact V6 dataset order & `bs=64` left-padded `bf16` greedy decoding (`do_sample=False`,
         `max_new_tokens=1536`, `eos=[100257, 100265]`, `pad=100277`). NO length-sorted batching.
       - Stage C0 Parity Gate: replays full first batch (`n=64`, indices `0..63`) under
         `full_mlp_weight_swap` and asserts `0/64` token diffs (bit-exact `generated_token_ids`)
         against saved V6 Stage 2A shard `stage2a_arm_full_mlp_weight_swap_193c5660c198ca6b.json`.
       - Prospective screening STRICTLY on disjoint `dev=[1287:1319]` — NEVER using `kl=[0:128]`.
  2. All 8 Pre-Committed Arms & Controls:
       0. `full_mlp_weight_swap` (existing n=1,287 shard + C0 n=64 parity gate + C3 replay)
       1. `non_mlp_only` (exhaustive tied-alias-safe complement of MLP weights, n=1,287)
       2. `dare_weight_7.8` (canonical Yu et al. 2311.03099, p=0.078, seeds 101/102/103)
       3. `dare_weight_7.8_wmatch` (same 3 seeds, per-layer scalar gamma_l calibrated live on dev)
       4. `static_rand_neuron_7.8` (static 859/11,008 neuron mask in additive post-SwiGLU space,
          seeds 201/202/203, live coupled per-layer write-matched)
       5. `zone1` dose curve (`s in {1.0, 1.5, 2.0, full_dose}`, unfiltered Policy-2, live masks)
          + `zone1_sym_excl_sensitivity` V6 bridge check
       6. `zone2_full_dose` (dynamic bottom-92.2% complement, unfiltered Policy-2, live masks)
       7. `full_mlp_overscale` damage control (`s in {1.5, 2.0, 2.7}`, exact same post-SwiGLU hook)
  3. Live-Mask Coupled Calibration & RMSNorm Sphere-Ceiling Infeasibility:
       - Calibrates per-layer scales directly under LIVE masks on `dev_cal=[1287:1303]` via
         `solve_scale_nonmonotone`, validates held-out write ratio `[0.97, 1.03]` (undershoot &
         overshoot!) on `dev_val=[1303:1319]`.
       - Any `no_bracket_in_search` layer stamps `dose_infeasible_unresolved=True` on layer & arm.
  4. True BF16-Delivered On-Policy Replay Audit + Replay Fidelity Gate:
       - Single prefill pass strictly on completion-predicting positions `[p-1 : p+g-1]` across
         ALL new arms AND all 7 existing V6 Stage 2A shards.
       - Fixes V6:2407 pre-cast logging bug: logs BOTH `delivered_bf16_write_norm` and
         `ideal_fp32_write_norm`, per-layer & per-problem distributions, and local same-input
         counterfactual direction cosine (`descriptive_only=True`, `None` on `sft_parent`).
       - Replay Fidelity Gate on `n=16` representative long/near-threshold prompts checking
         autoregressive decode vs prefill replay on per-layer vector norms, live mask Jaccard,
         position alignment, and logit/top-1 agreement.
  5. Pre-Registered 4-Tier Parser, Holm-Bonferroni Decision Matrix & 4-Cell Additivity:
       - Exact 4-tier parser parity with `v6_common` & `audit_exp2_stage2a_parser`.
       - Pure-Python exact McNemar + paired bootstrap (B=5000, seed=7001) + Holm correction
         (zero `scipy` dependency) + 3-way verdict classifier (`±3.0 pp` margin) + 4-cell interaction.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter, _is_rms_norm, _norm_eps
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    atomic_write_json,
    classify_write_match_gate,
    compute_dependency_fingerprint,
    enforce_pure_fp32_no_tf32,
    exact_mcnemar_pvalue,
    generate_haar_orthogonal_fp64_to_fp32,
    get_core_scientific_helper_paths,
    get_git_provenance,
    is_numeric_equal,
    kl_div_from_logits_fp64,
    load_verified_cache,
    parse_answer_candidate_numeric,
    parse_gsm8k_completion,
    post_rmsnorm_write_sq_from_6scalars,
    sha256_json_obj,
    solve_scale_nonmonotone,
    wilson_ci,
)
from studies.clean_neuron_evolution.v6_physics.v6_exp2_olmo2_replication_and_capability import (
    CHAT_USER_PROMPT_TEMPLATE,
    DEFAULT_MAX_NEW_TOKENS,
    OLMO2_CHECKPOINTS,
    OLMO2_EOS_TOKEN_IDS,
    OLMO2_MAX_POSITION_EMBEDDINGS,
    OLMO2_PAD_TOKEN_ID,
    Q_ZONE2,
    STAGE2A_ARMS,
    UseCacheOverrideContext,
    _collate_right_padded_batch,
    _load_hf_model,
    apply_post_norm_fp32,
    build_disjoint_gsm8k_test_splits,
    build_layer_rotations_fp32,
    build_rollout_seq,
    calibrate_tau_on_dev_fp32,
    capture_donor_hidden_states_fp32,
    chunked_lm_head_kl_fp64,
    cleanup_gpu_memory,
    evaluate_gsm8k_greedy_checkpointed,
    extract_6scalars_np,
    extract_final_hidden_states_batched_fp32,
    load_gsm8k_test_splits_from_hf,
    pack_right_padded_batches,
    precompute_mlp_dw_for_decode,
    render_tulu3_chat_prompt,
    resolve_and_verify_olmo2_special_tokens,
    rotation_layer_seed,
    summarize_behavioral_records,
    truncate_at_first_eos,
)


# ---------------------------------------------------------------------------
# 1. Constants & Pre-Committed Parameters
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "v7_exp_c_rev2"

V6_STAGE2A_FINGERPRINT = "193c5660c198ca6b"
V6_CALIB_STAGE1B_FINGERPRINT = "b9274780557b217d"
V6_STAGE0_ROLLOUTS_FINGERPRINT = "521c46ee05463a99"
V6_STAGE2A_SHARD_NAMES: Tuple[str, ...] = STAGE2A_ARMS
V6_RECORDED_GPU_NAME_SUBSTR = "RTX PRO 6000"
OLMO2_7B_DEFAULT_ARCH: Tuple[int, int, int] = (32, 4096, 11008)

PRIMARY_FOCAL_HOLM_ARMS: Tuple[str, ...] = (
    "zone1_full_dose",
    "zone2_full_dose",
    "dare_weight_7.8_wmatch_s101",
    "static_rand_neuron_7.8_s201",
    "non_mlp_only",
)

VALID_V7_C_STAGES: Tuple[str, ...] = (
    "c0_parity",
    "c1_calib_dev",
    "c2_generate",
    "c3_replay_audit",
    "c4_score_decide",
)

DARE_P = 0.078
DARE_SEEDS: Tuple[int, ...] = (101, 102, 103)

STATIC_RAND_P = 0.078
STATIC_RAND_SEEDS: Tuple[int, ...] = (201, 202, 203)

ZONE1_INTERMEDIATE_SCALES: Tuple[float, ...] = (1.0, 1.5, 2.0)
OVERSCALE_FACTORS: Tuple[float, ...] = (1.5, 2.0, 2.7)

FIXED_SUBSET_SEED = 202607
FIXED_SUBSET_N = 256

DEFAULT_DECODE_BS = 64
PARITY_GATE_N = 64

WRITE_MATCH_LO = 0.97
WRITE_MATCH_HI = 1.03
WRITE_MATCH_LAYER_LO = 0.95
WRITE_MATCH_LAYER_HI = 1.05
WRITE_MATCH_MIN_LAYER_COVERAGE = 0.90
WRITE_MATCH_MAX_INFEASIBLE_FRAC = 0.10
REPLAY_WRITE_GATE_LO = 0.95
REPLAY_WRITE_GATE_HI = 1.05

CAP_HIT_VALIDITY_THRESHOLD_V6 = 0.03
CAP_HIT_COLLAPSE_SCREEN_DEV = 0.15
REPETITION_LOOP_COLLAPSE_SCREEN_DEV = 0.25

EQUIV_MARGIN_PP = 3.0
HOLM_ALPHA = 0.05
BOOTSTRAP_B = 5000
BOOTSTRAP_SEED = 7001

DEFAULT_V6_SHARDS_DIR = (
    Path(__file__).resolve().parents[1] / "results" / "v6" / "shards_v6_exp2"
)
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "v7" / "exp_c"

V7HookArmKind = Literal[
    "full_mlp_overscale",
    "zone1",
    "zone2",
    "static_rand_neuron",
    "v6_full_mlp_wtinterp",
    "v6_rotated_zone1_global",
]

PolicyKind = Literal["unfiltered_partition", "symmetric_exclusion"]


def resolve_effective_out_dir(out_dir: Union[str, Path], smoke: bool) -> Path:
    """Isolate `--smoke` runs into `out_dir / 'smoke'` unless `out_dir` already ends with 'smoke'."""
    p = Path(out_dir)
    if smoke and p.name != "smoke":
        return p / "smoke"
    return p


def move_model_device(model: Optional[nn.Module], target: Union[str, torch.device]) -> None:
    """Move `model` to `target` device and reclaim GPU VRAM when offloading to CPU."""
    if model is None:
        return
    tgt = torch.device(target)
    try:
        cur = next(model.parameters()).device
    except StopIteration:
        return
    if cur == tgt:
        return
    model.to(tgt)
    if tgt.type == "cpu":
        gc.collect()
        cleanup_gpu_memory()


@torch.no_grad()
def extract_donor_mlp_weights_native(
    donor_adapter: MLPAdapter,
    device: Union[str, torch.device],
    *,
    dtype: Optional[torch.dtype] = None,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Extract donor MLP projection weights/biases in native dtype (e.g. BF16, 8.06 GiB on OLMo-2 7B).

    Computing `wd.float() - wp.float()` on-the-fly inside each layer hook is 100% bit-exact with
    precomputing FP32 deltas while cutting GPU VRAM in half (`8.06 GiB` vs `16.12 GiB`).
    """
    dev = torch.device(device)
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in range(donor_adapter.n_layers):
        md = donor_adapter.layers[l].mlp
        out[l] = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(md, proj)
            w = mod.weight.detach()
            tgt_dt = dtype if dtype is not None else w.dtype
            out[l][proj] = w.to(device=dev, dtype=tgt_dt, copy=True)
            b = getattr(mod, "bias", None)
            if b is not None:
                out[l][f"{proj}.bias"] = b.detach().to(device=dev, dtype=tgt_dt, copy=True)
    return out


def _tensor_map_sha256(tmap: Mapping[int, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(tmap.keys()):
        t = tmap[k].detach().to("cpu", dtype=torch.float32).contiguous()
        h.update(str(int(k)).encode("utf-8"))
        h.update(str(tuple(int(s) for s in t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _atomic_torch_save(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [V7-ExpC] {msg}", flush=True)


def _exp_c_dependency_files() -> List[Path]:
    return get_core_scientific_helper_paths([Path(__file__)])


def _det_seed_u32(*parts: Any) -> int:
    key = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


# ---------------------------------------------------------------------------
# 2. Split Construction & Pre-Committed Fixed Random n=256 Subset
# ---------------------------------------------------------------------------

def select_fixed_random_subset_indices(
    n_pass: int,
    n_subset: int = FIXED_SUBSET_N,
    seed: int = FIXED_SUBSET_SEED,
    batch_size: int = DEFAULT_DECODE_BS,
) -> List[int]:
    """Deterministically draw `n_subset` pass indices preserving exact V6 `bs=64` batch composition.

    When `n_pass >= batch_size` and `n_subset >= batch_size` (e.g. production `n_pass=1287`,
    `n_subset=256`, `batch_size=64`), selects `k_batches = min(n_pass // batch_size, n_subset // batch_size)`
    COMPLETE V6 `bs=64` batches (`0..19`, sorted ascending) and expands them in exact original order.
    This guarantees 100% bit-exact batch-member and left-padding parity with full `n=1,287` V6
    decoding at 5x lower compute (fixing Codex Gate 1 P0 #2).

    For tiny synthetic unit tests where `n_pass < batch_size` or `n_subset < batch_size`, falls
    back cleanly to a deterministic sorted subset of size `min(n_subset, n_pass)`.
    """
    if n_pass <= 0:
        raise ValueError(f"n_pass must be positive, got {n_pass}")
    bs = max(1, int(batch_size))
    n_full_batches = int(n_pass) // bs
    rng = np.random.default_rng(int(seed))

    if n_full_batches >= 1 and int(n_subset) >= bs:
        k_batches = min(n_full_batches, int(n_subset) // bs)
        chosen_batches = sorted(
            int(b) for b in rng.choice(n_full_batches, size=k_batches, replace=False).tolist()
        )
        indices = [b * bs + j for b in chosen_batches for j in range(bs)]
        assert len(indices) == k_batches * bs and len(set(indices)) == len(indices)
        assert all(0 <= i < n_pass for i in indices)
        return indices

    k = min(int(n_subset), int(n_pass))
    chosen = rng.choice(int(n_pass), size=k, replace=False)
    indices = sorted(int(i) for i in chosen.tolist())
    assert len(indices) == k and len(set(indices)) == k
    assert all(0 <= i < n_pass for i in indices)
    return indices


def build_v7_exp_c_splits(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    n_dev: int = 32,
    n_kl: int = 128,
    n_pass: int = 1287,
    n_subset: int = FIXED_SUBSET_N,
    subset_seed: int = FIXED_SUBSET_SEED,
    decode_bs: int = DEFAULT_DECODE_BS,
    v5_2_rollouts_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Build exact V6 GSM8K test splits plus `dev_cal`/`dev_val` and pre-committed `n=256` subset.

    Hard invariants:
      - `dev` (`[1287:1319]`) is strictly disjoint from `pass` (`[0:1287]`).
      - `dev_cal` (`dev[0:n_dev//2]`) and `dev_val` (`dev[n_dev//2:]`) are strictly disjoint.
      - `subset_256` selects 4 COMPLETE V6 `bs=64` batches (`4 x 64 = 256` problems) deterministically
        from complete batch indices `0..19` with `subset_seed=202607`, preserving exact V6 batch
        composition and left-padding widths, and is strictly disjoint from `dev`.
      - `kl` (`[0:128]`) is explicitly marked `descriptive_overlaps_test=True` and MUST NEVER
        be used to select, prune, or gate arms.
    """
    base = build_disjoint_gsm8k_test_splits(
        rows,
        seed=seed,
        n_dev=n_dev,
        n_kl=n_kl,
        n_pass=n_pass,
        v5_2_rollouts_path=v5_2_rollouts_path,
    )
    dev_probs = list(base["dev_problems"])
    pass_probs = list(base["pass_problems"])
    kl_probs = list(base["kl_problems"])

    n_cal = max(1, len(dev_probs) // 2)
    dev_cal_probs = dev_probs[:n_cal]
    dev_val_probs = dev_probs[n_cal:]
    assert len(dev_cal_probs) >= 1 and len(dev_val_probs) >= 1, (
        f"Need at least 2 dev problems for dev_cal/dev_val split, got {len(dev_probs)}"
    )

    cal_pids = {p["problem_id"] for p in dev_cal_probs}
    val_pids = {p["problem_id"] for p in dev_val_probs}
    pass_pids = {p["problem_id"] for p in pass_probs}
    assert cal_pids.isdisjoint(val_pids), "dev_cal and dev_val overlap!"
    assert cal_pids.isdisjoint(pass_pids) and val_pids.isdisjoint(pass_pids), (
        "dev_cal/dev_val overlap pass!"
    )

    sub_idx = select_fixed_random_subset_indices(
        len(pass_probs), n_subset=n_subset, seed=subset_seed, batch_size=decode_bs
    )
    subset_probs = [pass_probs[i] for i in sub_idx]
    sub_pids = {p["problem_id"] for p in subset_probs}
    assert sub_pids.isdisjoint(cal_pids | val_pids), "fixed subset overlaps dev!"
    assert sub_pids.issubset(pass_pids), "fixed subset not a subset of pass!"

    bs = max(1, int(decode_bs))
    is_complete_batches = (
        len(pass_probs) >= bs
        and len(sub_idx) >= bs
        and (len(sub_idx) % bs == 0)
        and all(
            sub_idx[k * bs : (k + 1) * bs]
            == list(range(sub_idx[k * bs], sub_idx[k * bs] + bs))
            and (sub_idx[k * bs] % bs == 0)
            for k in range(len(sub_idx) // bs)
        )
    )
    chosen_batch_indices = (
        [sub_idx[k * bs] // bs for k in range(len(sub_idx) // bs)]
        if is_complete_batches
        else []
    )

    meta = dict(base["metadata"])
    meta.update({
        "n_dev_cal": len(dev_cal_probs),
        "n_dev_val": len(dev_val_probs),
        "dev_cal_problem_ids": [p["problem_id"] for p in dev_cal_probs],
        "dev_val_problem_ids": [p["problem_id"] for p in dev_val_probs],
        "dev_cal_problem_ids_sha256": sha256_json_obj([p["problem_id"] for p in dev_cal_probs]),
        "dev_val_problem_ids_sha256": sha256_json_obj([p["problem_id"] for p in dev_val_probs]),
        "pass_problem_ids_sha256": sha256_json_obj([p["problem_id"] for p in pass_probs]),
        "fixed_subset_seed": int(subset_seed),
        "fixed_subset_n": len(subset_probs),
        "fixed_subset_decode_bs": int(bs),
        "fixed_subset_complete_v6_batches": bool(is_complete_batches),
        "fixed_subset_batch_indices": chosen_batch_indices,
        "fixed_subset_pass_positions": sub_idx,
        "fixed_subset_problem_ids_sha256": sha256_json_obj([p["problem_id"] for p in subset_probs]),
        "kl_split_descriptive_overlaps_test": True,
        "prospective_screening_split": "dev_disjoint_1287_1319",
    })
    return {
        "dev_problems": dev_probs,
        "dev_cal_problems": dev_cal_probs,
        "dev_val_problems": dev_val_probs,
        "pass_problems": pass_probs,
        "subset_256_problems": subset_probs,
        "subset_256_pass_positions": sub_idx,
        "subset_256_batch_indices": chosen_batch_indices,
        "kl_problems_descriptive_only": kl_probs,
        "metadata": meta,
    }


# ---------------------------------------------------------------------------
# 3. Tied-Alias-Safe Exhaustive Parameter Partition (`non_mlp_only`)
# ---------------------------------------------------------------------------

def _tensor_storage_identity(t: torch.Tensor) -> Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]:
    try:
        ptr = int(t.untyped_storage().data_ptr())
    except Exception:
        ptr = int(t.data_ptr())
    return (ptr, int(t.storage_offset()), tuple(int(s) for s in t.shape), tuple(int(s) for s in t.stride()))


def partition_model_state_dict_with_ties(
    model: nn.Module,
    adapter: MLPAdapter,
) -> Dict[str, Any]:
    """Exhaustively partition `model.state_dict()` into `mlp_keys` & `non_mlp_keys` respecting tied aliases.

    Hard invariants asserted:
      1. `mlp_keys ∩ non_mlp_keys == ∅`
      2. `mlp_keys ∪ non_mlp_keys == all_state_dict_keys`
      3. No tied tensor alias group crosses between `mlp_keys` and `non_mlp_keys`
      4. `post_feedforward_layernorm` and `lm_head` / `embed_tokens` / `norm` are in `non_mlp_keys`
    """
    sd = model.state_dict()
    sd_keys: Set[str] = set(sd.keys())
    mod_to_prefix: Dict[int, str] = {id(mod): name for name, mod in model.named_modules()}
    mlp_prefixes: List[str] = []
    for l, layer in enumerate(adapter.layers):
        if id(layer.mlp) not in mod_to_prefix:
            raise RuntimeError(f"Layer {l}.mlp missing from model.named_modules()")
        mlp_prefixes.append(mod_to_prefix[id(layer.mlp)])

    mlp_keys: Set[str] = {
        k for k in sd_keys if any(k == p or k.startswith(p + ".") for p in mlp_prefixes)
    }
    non_mlp_keys: Set[str] = sd_keys - mlp_keys

    assert len(mlp_keys) > 0, "Zero MLP state_dict keys found"
    assert mlp_keys.isdisjoint(non_mlp_keys), "mlp_keys and non_mlp_keys overlap!"
    assert (mlp_keys | non_mlp_keys) == sd_keys, "mlp_keys U non_mlp_keys != all state_dict keys!"

    for k in sd_keys:
        if "post_feedforward_layernorm" in k:
            assert k in non_mlp_keys and k not in mlp_keys, (
                f"post_feedforward_layernorm key {k!r} must be in non_mlp_keys!"
            )

    # Detect tied aliases by storage identity
    storage_groups: Dict[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]], List[str]] = {}
    for k in sorted(sd_keys):
        ident = _tensor_storage_identity(sd[k])
        storage_groups.setdefault(ident, []).append(k)

    tied_groups: List[List[str]] = [sorted(g) for g in storage_groups.values() if len(g) > 1]
    for grp in tied_groups:
        in_mlp = [k for k in grp if k in mlp_keys]
        in_non = [k for k in grp if k in non_mlp_keys]
        assert not (in_mlp and in_non), (
            f"Tied parameter group crosses MLP / non-MLP boundary: mlp={in_mlp}, non_mlp={in_non}"
        )

    # Unique canonical key per storage tensor (prevents double-copying tied aliases)
    unique_mlp_keys: List[str] = []
    unique_non_mlp_keys: List[str] = []
    for grp in storage_groups.values():
        rep = sorted(grp)[0]
        if rep in mlp_keys:
            unique_mlp_keys.append(rep)
        else:
            unique_non_mlp_keys.append(rep)

    return {
        "mlp_keys": sorted(mlp_keys),
        "non_mlp_keys": sorted(non_mlp_keys),
        "all_keys": sorted(sd_keys),
        "unique_mlp_keys": sorted(unique_mlp_keys),
        "unique_non_mlp_keys": sorted(unique_non_mlp_keys),
        "tied_groups": tied_groups,
        "n_mlp_keys": len(mlp_keys),
        "n_non_mlp_keys": len(non_mlp_keys),
        "n_tied_groups": len(tied_groups),
    }


class TiedAwareStateDictSwapContext:
    """Copy `swap_keys` from `src_model` into `dst_model`, respecting tied aliases with exact rollback.

    Deduplicates underlying storage pointers before copying and backing up, so tied weights
    (e.g. `model.embed_tokens.weight` and `lm_head.weight`) are swapped atomically once and
    restored bit-for-bit on exit.
    """

    def __init__(
        self,
        dst_model: nn.Module,
        src_model: nn.Module,
        swap_keys: Sequence[str],
        *,
        verify_partition_untouched: Optional[Sequence[str]] = None,
        verify_restore: bool = True,
    ) -> None:
        self.dst_model = dst_model
        self.src_model = src_model
        self.swap_keys = sorted(set(str(k) for k in swap_keys))
        self.verify_partition_untouched = (
            sorted(set(str(k) for k in verify_partition_untouched))
            if verify_partition_untouched is not None
            else None
        )
        self.verify_restore = bool(verify_restore)
        self._backup_cpu: Dict[str, torch.Tensor] = {}
        self._unique_swap_keys: List[str] = []

    def __enter__(self) -> "TiedAwareStateDictSwapContext":
        dst_sd = self.dst_model.state_dict()
        src_sd = self.src_model.state_dict()

        # Group dst keys by storage identity to respect tied aliases
        seen_idents: Set[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]] = set()
        unique_keys: List[str] = []
        swap_set = set(self.swap_keys)
        for k in self.swap_keys:
            if k not in dst_sd or k not in src_sd:
                raise KeyError(f"Key {k!r} missing from dst or src state_dict")
            ident = _tensor_storage_identity(dst_sd[k])
            if ident not in seen_idents:
                seen_idents.add(ident)
                unique_keys.append(k)

        if self.verify_partition_untouched is not None:
            for k in self.verify_partition_untouched:
                if k in swap_set:
                    raise ValueError(f"Untouched key {k!r} also in swap_keys!")
                ident = _tensor_storage_identity(dst_sd[k])
                assert ident not in seen_idents, (
                    f"Untouched key {k!r} shares storage with a swapped key!"
                )

        self._unique_swap_keys = unique_keys
        self._backup_cpu = {}
        try:
            with torch.no_grad():
                for k in self._unique_swap_keys:
                    self._backup_cpu[k] = dst_sd[k].detach().to("cpu", copy=True)
                    src_t = src_sd[k].to(device=dst_sd[k].device, dtype=dst_sd[k].dtype)
                    dst_sd[k].copy_(src_t)
                # Verify ALL swap_keys (including tied aliases) match src
                for k in self.swap_keys:
                    src_t = src_sd[k].to(device=dst_sd[k].device, dtype=dst_sd[k].dtype)
                    assert torch.equal(dst_sd[k], src_t), (
                        f"Post-swap verification failed for key {k!r} (tied alias mismatch?)"
                    )
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        dst_sd = self.dst_model.state_dict()
        with torch.no_grad():
            for k, orig in self._backup_cpu.items():
                target = dst_sd[k]
                orig_dev = orig.to(device=target.device, dtype=target.dtype)
                target.copy_(orig_dev)
                if self.verify_restore:
                    assert torch.equal(target, orig_dev), (
                        f"TiedAwareStateDictSwapContext rollback failed for {k!r}"
                    )
        self._backup_cpu.clear()
        self._unique_swap_keys.clear()


# ---------------------------------------------------------------------------
# 4. Canonical DARE (Yu et al. 2311.03099) & Write-Matched DARE
# ---------------------------------------------------------------------------

def _mlp_param_names(mlp: nn.Module) -> List[Tuple[str, str]]:
    """Return `(proj_name, param_attr)` pairs for all MLP linear projections (incl. biases if any)."""
    out: List[Tuple[str, str]] = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(mlp, proj)
        out.append((proj, "weight"))
        if getattr(mod, "bias", None) is not None:
            out.append((proj, "bias"))
    return out


@torch.no_grad()
def build_dare_mlp_deltas_fp32(
    parent_adapter: MLPAdapter,
    donor_adapter: MLPAdapter,
    *,
    p: float = DARE_P,
    seed: int = 101,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[str, Any]]:
    """Build canonical Yu et al. (2311.03099) entrywise Bern(p) / p MLP weight deltas in FP32.

    For each layer l and each MLP matrix (gate_proj, up_proj, down_proj [+ bias if present]):
      dW = W_donor.float() - W_sft.float()
      M ~ i.i.d. Bern(p)  [deterministic CPU Generator seeded per (seed, layer, proj)]
      dW' = (M.float() / p) * dW
    Satisfies E[dW'] = dW and E[||dW'||_F^2] = ||dW||_F^2 / p (Frobenius inflation ~ 1/sqrt(p) ≈ 3.58x).
    """
    p_f = float(p)
    if not (0.0 < p_f <= 1.0):
        raise ValueError(f"DARE retention p must be in (0, 1], got {p_f}")

    n_layers = parent_adapter.n_layers
    deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    tot_orig_sq = 0.0
    tot_dare_sq = 0.0
    tot_kept = 0
    tot_elems = 0
    per_layer_stats: Dict[str, Dict[str, float]] = {}

    for l in range(n_layers):
        mp = parent_adapter.layers[l].mlp
        md = donor_adapter.layers[l].mlp
        deltas[l] = {}
        l_orig_sq = 0.0
        l_dare_sq = 0.0
        l_kept = 0
        l_elems = 0
        for proj, attr in _mlp_param_names(mp):
            key = f"{proj}.{attr}"
            wp = getattr(getattr(mp, proj), attr).detach().to("cpu", dtype=torch.float32)
            wd = getattr(getattr(md, proj), attr).detach().to("cpu", dtype=torch.float32)
            dw = wd - wp
            gen = torch.Generator(device="cpu")
            gen.manual_seed(_det_seed_u32("v7_exp_c_dare", int(seed), l, key))
            u = torch.rand(dw.shape, generator=gen, dtype=torch.float32)
            mask = u < p_f
            dw_prime = torch.where(mask, dw / p_f, torch.zeros_like(dw))
            deltas[l][key] = dw_prime

            o_sq = float(dw.to(torch.float64).pow(2).sum().item())
            d_sq = float(dw_prime.to(torch.float64).pow(2).sum().item())
            n_k = int(mask.sum().item())
            n_e = int(mask.numel())
            l_orig_sq += o_sq
            l_dare_sq += d_sq
            l_kept += n_k
            l_elems += n_e
            tot_orig_sq += o_sq
            tot_dare_sq += d_sq
            tot_kept += n_k
            tot_elems += n_e

        per_layer_stats[str(l)] = {
            "empirical_keep_frac": float(l_kept / max(1, l_elems)),
            "frobenius_norm_orig_fp32": math.sqrt(max(0.0, l_orig_sq)),
            "frobenius_norm_dare_fp32": math.sqrt(max(0.0, l_dare_sq)),
            "frobenius_norm_ratio_fp32": (
                math.sqrt(l_dare_sq / l_orig_sq) if l_orig_sq > 1e-30 else 0.0
            ),
        }

    stats = {
        "p": p_f,
        "seed": int(seed),
        "theoretical_frobenius_ratio": float(1.0 / math.sqrt(p_f)),
        "empirical_keep_frac": float(tot_kept / max(1, tot_elems)),
        "total_frobenius_norm_orig_fp32": math.sqrt(max(0.0, tot_orig_sq)),
        "total_frobenius_norm_dare_fp32": math.sqrt(max(0.0, tot_dare_sq)),
        "realized_frobenius_ratio_fp32": (
            math.sqrt(tot_dare_sq / tot_orig_sq) if tot_orig_sq > 1e-30 else 0.0
        ),
        "per_layer": per_layer_stats,
    }
    return deltas, stats


class DAREMLPWeightContext:
    """Apply `W_arm[l] = (W_sft[l].float() + gamma_l * dW'_l).to(W_sft.dtype)` with exact rollback."""

    def __init__(
        self,
        parent_adapter: MLPAdapter,
        dare_deltas_fp32: Mapping[int, Mapping[str, torch.Tensor]],
        *,
        gamma_map: Optional[Mapping[int, float]] = None,
        verify_restore: bool = True,
    ) -> None:
        self.parent_adapter = parent_adapter
        self.dare_deltas_fp32 = dare_deltas_fp32
        self.gamma_map = (
            {int(k): float(v) for k, v in gamma_map.items()} if gamma_map is not None else None
        )
        self.verify_restore = bool(verify_restore)
        self._backup_cpu: Dict[Tuple[int, str], torch.Tensor] = {}
        self.realized_post_cast_delta_frob: float = 0.0

    def __enter__(self) -> "DAREMLPWeightContext":
        self._backup_cpu = {}
        post_sq = 0.0
        try:
            with torch.no_grad():
                for l in range(self.parent_adapter.n_layers):
                    gamma_l = 1.0 if self.gamma_map is None else float(self.gamma_map[l])
                    mlp = self.parent_adapter.layers[l].mlp
                    for key, dw_prime in self.dare_deltas_fp32[l].items():
                        proj, attr = key.split(".")
                        param = getattr(getattr(mlp, proj), attr)
                        self._backup_cpu[(l, key)] = param.detach().to("cpu", copy=True)
                        w_orig_f32 = param.detach().to(torch.float32)
                        w_new_f32 = w_orig_f32 + gamma_l * dw_prime.to(
                            device=param.device, dtype=torch.float32
                        )
                        w_new_cast = w_new_f32.to(dtype=param.dtype)
                        diff = w_new_cast.to(torch.float64) - w_orig_f32.to(torch.float64)
                        post_sq += float(diff.pow(2).sum().item())
                        param.copy_(w_new_cast)
            self.realized_post_cast_delta_frob = math.sqrt(max(0.0, post_sq))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        with torch.no_grad():
            for (l, key), orig in self._backup_cpu.items():
                proj, attr = key.split(".")
                param = getattr(getattr(self.parent_adapter.layers[l].mlp, proj), attr)
                orig_dev = orig.to(device=param.device, dtype=param.dtype)
                param.copy_(orig_dev)
                if self.verify_restore:
                    assert torch.equal(param, orig_dev), (
                        f"DAREMLPWeightContext rollback failed at layer {l} {key}"
                    )
        self._backup_cpu.clear()


# ---------------------------------------------------------------------------
# 5. Static Random Neuron Masks & Unified V7 Post-SwiGLU Hook Context
# ---------------------------------------------------------------------------

def build_static_rand_neuron_masks(
    n_layers: int,
    d_mlp: int,
    *,
    p: float = STATIC_RAND_P,
    seed: int = 201,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Build deterministic static random neuron subset masks (`k = round(p * d_mlp)` per layer).

    On OLMo-2 (`d_mlp = 11,008`, `p = 0.078`), `k = round(0.078 * 11008) = 859` neurons/layer.
    """
    k = max(1, min(int(d_mlp), int(round(float(p) * int(d_mlp)))))
    masks: Dict[int, torch.Tensor] = {}
    selected_indices: Dict[str, List[int]] = {}
    for l in range(n_layers):
        rng = np.random.default_rng(_det_seed_u32("v7_exp_c_static_rand_neuron", int(seed), l))
        chosen = sorted(int(i) for i in rng.choice(int(d_mlp), size=k, replace=False).tolist())
        m = torch.zeros(int(d_mlp), dtype=torch.bool)
        m[chosen] = True
        masks[l] = m
        selected_indices[str(l)] = chosen
    meta = {
        "p_requested": float(p),
        "k_per_layer": int(k),
        "d_mlp": int(d_mlp),
        "realized_frac": float(k / int(d_mlp)),
        "seed": int(seed),
        "mask_sha256": sha256_json_obj(selected_indices),
    }
    return masks, meta


def _summarize_distribution(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if vals is None or len(vals) == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "iqr": None,
            "p05": None,
            "p95": None,
            "max": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
    p05, p95 = np.quantile(arr, [0.05, 0.95])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(q50),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "p05": float(p05),
        "p95": float(p95),
        "max": float(np.max(arr)),
    }


def _apply_post_norm_delivered(
    norm_mod: Optional[nn.Module],
    y: torch.Tensor,
    orig_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute the ACTUAL tensor delivered to the residual stream after `post_feedforward_layernorm`."""
    y_deliv = y.to(dtype=orig_dtype)
    if norm_mod is None:
        return y_deliv
    return norm_mod(y_deliv).to(dtype=orig_dtype)


class UnifiedV7HookContext:
    """Unified live-mask additive post-SwiGLU hook for Kill-Test C (and V6 legacy C3 replay).

    Covers:
      - `full_mlp_overscale`: `M = all_ones` (unfiltered), scaled by `scale_map[l]`
      - `zone1`: dynamic `|a_p| > tau_l` (unfiltered Policy-2 by default, or `symmetric_exclusion`), scaled by `scale_map[l]`
      - `zone2`: dynamic `~(|a_p| > tau_l)` complement, scaled by `scale_map[l]`
      - `static_rand_neuron`: static neuron mask `static_mask_map[l]` (unfiltered), scaled by `scale_map[l]`
      - `v6_full_mlp_wtinterp`: exact V6 nonlinear weight-interpolation operator (for Stage C3 V6 shard audit)
      - `v6_rotated_zone1_global`: exact V6 Haar-rotated Zone-1 operator (for Stage C3 V6 shard audit)

    Memory efficiency (Gate 1 P0-1):
      Accepts EITHER `donor_mlp_weights` (native BF16 weights, `8.06 GiB` on OLMo-2 7B, computing
      bit-exact `wd.float() - wp.float()` on-the-fly inside each layer hook) OR legacy `precomputed_dw`
      (FP32 deltas, `16.12 GiB`). Both paths produce 0.0-diff bit-exact outputs.

    Fixes V6 line 2407 pre-cast logging bug:
      Logs BOTH `delivered_bf16_write_norm` (post-norm output of the actual cast tensor returned
      to the residual stream) AND `ideal_fp32_write_norm` (pre-cast FP32 post-norm write),
      per-layer & per-problem distributions, and local same-input counterfactual direction cosine
      `cos(dy_arm_post(x_arm), dy_full_post(x_arm))` (`descriptive_only=True`).
    """

    def __init__(
        self,
        parent_adapter: MLPAdapter,
        precomputed_dw: Optional[Mapping[int, Mapping[str, torch.Tensor]]],
        arm_kind: V7HookArmKind,
        *,
        donor_mlp_weights: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
        policy: PolicyKind = "unfiltered_partition",
        tau_map: Optional[Mapping[int, torch.Tensor]] = None,
        tau_tilde_map: Optional[Mapping[int, torch.Tensor]] = None,
        q_map: Optional[Mapping[int, torch.Tensor]] = None,
        static_mask_map: Optional[Mapping[int, torch.Tensor]] = None,
        scale_map: Optional[Mapping[int, float]] = None,
        apply_perturbation: bool = True,
        decode_mode: bool = False,
        log_writes: bool = False,
        collect_6scalars: bool = False,
        collect_distributions: bool = False,
        collect_cosine: bool = False,
        capture_trace: bool = False,
    ) -> None:
        if precomputed_dw is None and donor_mlp_weights is None:
            raise ValueError("Provide either precomputed_dw or donor_mlp_weights")
        self.parent_adapter = parent_adapter
        self.n_layers = parent_adapter.n_layers
        self.d_mlp = parent_adapter.d_mlp
        self.d_model = parent_adapter.d_model
        self.precomputed_dw = precomputed_dw
        self.donor_mlp_weights = donor_mlp_weights
        self.arm_kind: V7HookArmKind = arm_kind
        self.policy: PolicyKind = policy
        self.tau_map = {int(k): v for k, v in tau_map.items()} if tau_map is not None else {}
        self.tau_tilde_map = (
            {int(k): v for k, v in tau_tilde_map.items()} if tau_tilde_map is not None else {}
        )
        self.q_map = {int(k): v for k, v in q_map.items()} if q_map is not None else {}
        self.static_mask_map = (
            {int(k): v.to(torch.bool) for k, v in static_mask_map.items()}
            if static_mask_map is not None
            else {}
        )
        self.scale_map = (
            {int(l): float(scale_map[l]) for l in range(self.n_layers)}
            if scale_map is not None
            else {l: 1.0 for l in range(self.n_layers)}
        )
        self.apply_perturbation = bool(apply_perturbation)
        self.decode_mode = bool(decode_mode)
        self.log_writes = bool(log_writes) and (not self.decode_mode)
        self.collect_6scalars = bool(collect_6scalars) and (not self.decode_mode)
        self.collect_distributions = bool(collect_distributions) and (not self.decode_mode)
        self.collect_cosine = bool(collect_cosine) and (not self.decode_mode)
        self.capture_trace = bool(capture_trace)

        if self.arm_kind in ("zone1", "zone2", "v6_full_mlp_wtinterp", "v6_rotated_zone1_global") and not self.tau_map:
            raise ValueError(f"tau_map is required for arm_kind={self.arm_kind!r}")
        if self.arm_kind == "v6_rotated_zone1_global" and (not self.tau_tilde_map or not self.q_map):
            raise ValueError("tau_tilde_map and q_map are required for arm_kind='v6_rotated_zone1_global'")
        if self.arm_kind == "static_rand_neuron" and not self.static_mask_map:
            raise ValueError("static_mask_map is required for arm_kind='static_rand_neuron'")

        self._handles: List[Any] = []
        self._tau_dev: Dict[int, torch.Tensor] = {}
        self._tau_tilde_dev: Dict[int, torch.Tensor] = {}
        self._static_dev: Dict[int, torch.Tensor] = {}
        self._norm_meta: Dict[int, Dict[str, Any]] = {}

        # Per-batch context
        self._cot_mask: Optional[torch.Tensor] = None
        self._valid_mask: Optional[torch.Tensor] = None
        self._problem_ids: List[str] = []

        self._init_accumulators()

    def _init_accumulators(self) -> None:
        self._cot_toks = {l: 0 for l in range(self.n_layers)}
        self._deliv_sq = {l: 0.0 for l in range(self.n_layers)}
        self._ideal_sq = {l: 0.0 for l in range(self.n_layers)}
        self._pre_sq = {l: 0.0 for l in range(self.n_layers)}
        self._mask_ones = {l: 0 for l in range(self.n_layers)}
        self._mask_total = {l: 0 for l in range(self.n_layers)}
        self._scalars_tot: Dict[int, List[Dict[str, np.ndarray]]] = {
            l: [] for l in range(self.n_layers)
        }
        # Per-layer token-level norms (sampled/all) & per-problem accumulators
        self._layer_deliv_norms: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._layer_ideal_norms: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._problem_deliv_sq: Dict[str, Dict[int, Tuple[float, int]]] = {}
        self._problem_ideal_sq: Dict[str, Dict[int, Tuple[float, int]]] = {}
        self._problem_cos_means: Dict[str, Dict[int, Optional[float]]] = {}
        # Trace capture for Replay Fidelity Gate
        self._trace_norms: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}
        self._trace_masks: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}

    def set_batch_context(
        self,
        problem_ids: Sequence[str],
        *,
        valid_mask: Optional[torch.Tensor] = None,
        cot_mask: Optional[torch.Tensor] = None,
    ) -> None:
        self._problem_ids = [str(p) for p in problem_ids]
        self._valid_mask = valid_mask
        self._cot_mask = cot_mask

    def clear_trace(self) -> None:
        self._trace_norms = {l: [] for l in range(self.n_layers)}
        self._trace_masks = {l: [] for l in range(self.n_layers)}

    def get_trace(self) -> Dict[str, Dict[int, List[torch.Tensor]]]:
        return {
            "norms": {l: list(v) for l, v in self._trace_norms.items()},
            "masks": {l: list(v) for l, v in self._trace_masks.items()},
        }

    def _build_mask(
        self, lyr: int, a_p: torch.Tensor, a_p_tilde: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        bsz, seq_len, d_mlp = a_p.shape
        dev = a_p.device
        if self.arm_kind == "full_mlp_overscale":
            return torch.ones((bsz, seq_len, d_mlp), dtype=torch.bool, device=dev)
        if self.arm_kind == "static_rand_neuron":
            return self._static_dev[lyr].view(1, 1, d_mlp).expand(bsz, seq_len, d_mlp)

        tau_l = self._tau_dev[lyr]
        m_orig = a_p.abs() > tau_l.view(1, 1, -1)
        if self.policy == "symmetric_exclusion":
            elig = (m_orig.sum(dim=-1) <= (d_mlp // 2)).unsqueeze(-1)
        else:
            elig = torch.ones((bsz, seq_len, 1), dtype=torch.bool, device=dev)

        if self.arm_kind == "v6_full_mlp_wtinterp":
            return elig.expand(bsz, seq_len, d_mlp)
        if self.arm_kind == "v6_rotated_zone1_global":
            assert a_p_tilde is not None and lyr in self._tau_tilde_dev
            m_rot = a_p_tilde.abs() > self._tau_tilde_dev[lyr].view(1, 1, -1)
            return m_rot & elig
        if self.arm_kind == "zone1":
            return m_orig & elig
        if self.arm_kind == "zone2":
            return (~m_orig) & elig
        raise ValueError(f"Unsupported arm_kind={self.arm_kind!r}")

    def _get_dw_fp32(
        self,
        lyr: int,
        proj: str,
        w_parent_f32: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        if self.donor_mlp_weights is not None:
            wd = self.donor_mlp_weights[lyr][proj].to(device=device, dtype=torch.float32)
            return wd - w_parent_f32
        assert self.precomputed_dw is not None
        return self.precomputed_dw[lyr][proj].to(device=device, dtype=torch.float32)

    def _get_db_fp32(
        self,
        lyr: int,
        proj: str,
        b_parent_f32: Optional[torch.Tensor],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if b_parent_f32 is None:
            return None
        bkey = f"{proj}.bias"
        if self.donor_mlp_weights is not None and bkey in self.donor_mlp_weights[lyr]:
            return self.donor_mlp_weights[lyr][bkey].to(device=device, dtype=torch.float32) - b_parent_f32
        if self.precomputed_dw is not None and bkey in self.precomputed_dw[lyr]:
            return self.precomputed_dw[lyr][bkey].to(device=device, dtype=torch.float32)
        return None

    def __enter__(self) -> "UnifiedV7HookContext":
        self._init_accumulators()
        self._tau_dev.clear()
        self._tau_tilde_dev.clear()
        self._static_dev.clear()
        self._norm_meta.clear()
        try:
            for l in range(self.n_layers):
                layer_mod = self.parent_adapter.layers[l]
                mlp = layer_mod.mlp
                dev = mlp.down_proj.weight.device
                if l in self.tau_map:
                    self._tau_dev[l] = self.tau_map[l].to(device=dev, dtype=torch.float32)
                if l in self.tau_tilde_map:
                    self._tau_tilde_dev[l] = self.tau_tilde_map[l].to(device=dev, dtype=torch.float32)
                if l in self.static_mask_map:
                    self._static_dev[l] = self.static_mask_map[l].to(device=dev, dtype=torch.bool)
                pn = getattr(layer_mod, "post_feedforward_layernorm", None)
                self._norm_meta[l] = {
                    "module": pn,
                    "is_identity": (pn is None),
                    "eps": float(_norm_eps(pn)) if pn is not None else 0.0,
                    "gamma": getattr(pn, "weight", None) if pn is not None else None,
                }

                def _make_hook(lyr: int, mlp_mod: nn.Module):
                    def _hook(_mod, inp, y_nat):
                        with torch.no_grad():
                            x = inp[0]
                            orig_dtype = y_nat.dtype
                            x32 = x.to(torch.float32)
                            wg_p = mlp_mod.gate_proj.weight.detach().to(torch.float32)
                            wu_p = mlp_mod.up_proj.weight.detach().to(torch.float32)
                            wd_p = mlp_mod.down_proj.weight.detach().to(torch.float32)
                            bg_p = getattr(mlp_mod.gate_proj, "bias", None)
                            bu_p = getattr(mlp_mod.up_proj, "bias", None)
                            bd_p = getattr(mlp_mod.down_proj, "bias", None)
                            bg_p32 = bg_p.detach().to(torch.float32) if bg_p is not None else None
                            bu_p32 = bu_p.detach().to(torch.float32) if bu_p is not None else None
                            bd_p32 = bd_p.detach().to(torch.float32) if bd_p is not None else None

                            dw_g = self._get_dw_fp32(lyr, "gate_proj", wg_p, x32.device)
                            dw_u = self._get_dw_fp32(lyr, "up_proj", wu_p, x32.device)
                            dw_d = self._get_dw_fp32(lyr, "down_proj", wd_p, x32.device)
                            db_g = self._get_db_fp32(lyr, "gate_proj", bg_p32, x32.device)
                            db_u = self._get_db_fp32(lyr, "up_proj", bu_p32, x32.device)
                            db_d = self._get_db_fp32(lyr, "down_proj", bd_p32, x32.device)

                            g_p = F.linear(x32, wg_p, bg_p32)
                            u_p = F.linear(x32, wu_p, bu_p32)
                            a_p = F.silu(g_p) * u_p
                            s_l = self.scale_map[lyr]

                            if self.arm_kind == "v6_full_mlp_wtinterp":
                                g_a = g_p + s_l * F.linear(x32, dw_g, db_g)
                                u_a = u_p + s_l * F.linear(x32, dw_u, db_u)
                                a_a = F.silu(g_a) * u_a
                                m_bool = self._build_mask(lyr, a_p)
                                if self.policy == "symmetric_exclusion":
                                    elig_3d = m_bool[..., :1]
                                    da_eff = torch.where(elig_3d, a_a - a_p, torch.zeros_like(a_p))
                                    a_a_eff = torch.where(elig_3d, a_a, torch.zeros_like(a_a))
                                else:
                                    da_eff = a_a - a_p
                                    a_a_eff = a_a
                                dy_act = F.linear(da_eff, wd_p)
                                dy_down = F.linear(a_a_eff, dw_d) * s_l
                                if db_d is not None:
                                    dy_down = dy_down + (s_l * db_d)
                                dy_raw = dy_act + dy_down
                                dy = dy_raw
                                a_d = None
                                da = None
                            elif self.arm_kind == "v6_rotated_zone1_global":
                                g_d = g_p + F.linear(x32, dw_g, db_g)
                                u_d = u_p + F.linear(x32, dw_u, db_u)
                                a_d = F.silu(g_d) * u_d
                                da = a_d - a_p
                                q_l = self.q_map[lyr].to(device=x32.device, dtype=torch.float32)
                                a_p_tilde = torch.matmul(a_p, q_l.T)
                                a_d_tilde = torch.matmul(a_d, q_l.T)
                                m_bool = self._build_mask(lyr, a_p, a_p_tilde=a_p_tilde)
                                m_f = m_bool.to(torch.float32)
                                da_tilde = a_d_tilde - a_p_tilde
                                wd_p_tilde = torch.matmul(wd_p, q_l.T)
                                dw_d_tilde = torch.matmul(dw_d, q_l.T)
                                dy_raw = F.linear(m_f * da_tilde, wd_p_tilde) + F.linear(
                                    m_f * a_d_tilde, dw_d_tilde
                                )
                                dy = dy_raw * s_l
                                del q_l, wd_p_tilde, dw_d_tilde
                            else:
                                g_d = g_p + F.linear(x32, dw_g, db_g)
                                u_d = u_p + F.linear(x32, dw_u, db_u)
                                a_d = F.silu(g_d) * u_d

                                m_bool = self._build_mask(lyr, a_p)
                                m_f = m_bool.to(torch.float32)
                                da = a_d - a_p
                                dy_raw = F.linear(m_f * da, wd_p) + F.linear(m_f * a_d, dw_d)
                                if db_d is not None and self.arm_kind == "full_mlp_overscale":
                                    dy_raw = dy_raw + db_d
                                dy = dy_raw * s_l

                            if self._valid_mask is not None and not self.decode_mode:
                                vm = self._valid_mask.to(device=dy.device, dtype=torch.bool).unsqueeze(-1)
                                dy = torch.where(vm, dy, torch.zeros_like(dy))
                                dy_raw = torch.where(vm, dy_raw, torch.zeros_like(dy_raw))

                            # Match V6: add fp32 dy to y_nat.float() so dy==0 is bit-exact identity in bf16
                            y_sft_fp32 = y_nat.to(torch.float32)
                            y_arm_fp32 = y_sft_fp32 + dy if self.apply_perturbation else y_sft_fp32
                            y_arm_delivered = (
                                y_arm_fp32.to(orig_dtype)
                                if self.apply_perturbation
                                else y_nat
                            )

                            if self.capture_trace:
                                pn = self._norm_meta[lyr]["module"]
                                z_deliv = _apply_post_norm_delivered(pn, y_arm_delivered, orig_dtype)
                                if self.decode_mode:
                                    # Record last-position vector norm [B] & mask [B, d_mlp] for cached/stepwise generate()
                                    self._trace_norms[lyr].append(
                                        z_deliv[:, -1, :].to(torch.float32).norm(dim=-1).detach().cpu()
                                    )
                                    self._trace_masks[lyr].append(m_bool[:, -1, :].detach().cpu())
                                else:
                                    self._trace_norms[lyr].append(
                                        z_deliv.to(torch.float32).norm(dim=-1).detach().cpu()
                                    )
                                    self._trace_masks[lyr].append(m_bool.detach().cpu())

                            if (
                                self.log_writes
                                or self.collect_6scalars
                                or self.collect_distributions
                                or self.collect_cosine
                            ):
                                dy_full_raw = None
                                if self.collect_cosine:
                                    if a_d is None or da is None:
                                        g_d_c = g_p + F.linear(x32, dw_g, db_g)
                                        u_d_c = u_p + F.linear(x32, dw_u, db_u)
                                        a_d_c = F.silu(g_d_c) * u_d_c
                                        da_c = a_d_c - a_p
                                        dy_full_raw = F.linear(da_c, wd_p) + F.linear(a_d_c, dw_d)
                                    else:
                                        dy_full_raw = F.linear(da, wd_p) + F.linear(a_d, dw_d)
                                    if db_d is not None:
                                        dy_full_raw = dy_full_raw + db_d
                                self._log_step(
                                    lyr=lyr,
                                    y_sft_orig=y_nat,
                                    y_sft_fp32=y_sft_fp32,
                                    y_arm_delivered=y_arm_delivered,
                                    y_arm_fp32=y_arm_fp32,
                                    dy=dy,
                                    dy_raw=dy_raw,
                                    dy_full_raw=dy_full_raw,
                                    m_bool=m_bool,
                                    orig_dtype=orig_dtype,
                                )

                            if not self.apply_perturbation:
                                return y_nat
                            return y_arm_delivered

                    return _hook

                self._handles.append(mlp.register_forward_hook(_make_hook(l, mlp)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._tau_dev.clear()
        self._tau_tilde_dev.clear()
        self._static_dev.clear()

    def _log_step(
        self,
        *,
        lyr: int,
        y_sft_orig: torch.Tensor,
        y_sft_fp32: torch.Tensor,
        y_arm_delivered: torch.Tensor,
        y_arm_fp32: torch.Tensor,
        dy: torch.Tensor,
        dy_raw: torch.Tensor,
        dy_full_raw: Optional[torch.Tensor],
        m_bool: torch.Tensor,
        orig_dtype: torch.dtype,
    ) -> None:
        bsz, seq_len = y_sft_fp32.shape[:2]
        if self._cot_mask is not None:
            cm = self._cot_mask.to(device=y_sft_fp32.device, dtype=torch.bool)
        else:
            cm = torch.ones((bsz, seq_len), dtype=torch.bool, device=y_sft_fp32.device)
        n_cot = int(cm.sum().item())
        if n_cot == 0:
            return

        pn = self._norm_meta[lyr]["module"]
        y_sft_c_fp32 = y_sft_fp32[cm]
        y_arm_c_fp32 = y_arm_fp32[cm]
        y_sft_c_orig = y_sft_orig[cm]
        y_arm_c_deliv = y_arm_delivered[cm]
        dy_c = dy[cm]

        # 1. Ideal FP32 post-norm write
        z_sft_fp32 = apply_post_norm_fp32(pn, y_sft_c_fp32)
        z_arm_fp32 = apply_post_norm_fp32(pn, y_arm_c_fp32)
        delta_ideal = (z_arm_fp32 - z_sft_fp32).to(torch.float64)
        ideal_sq_vec = delta_ideal.pow(2).sum(dim=-1)

        # 2. ACTUAL delivered (bf16/model-dtype) post-norm write (fixes V6:2407!)
        z_sft_deliv = _apply_post_norm_delivered(pn, y_sft_c_orig, orig_dtype)
        z_arm_deliv = _apply_post_norm_delivered(pn, y_arm_c_deliv, orig_dtype)
        delta_deliv = z_arm_deliv.to(torch.float64) - z_sft_deliv.to(torch.float64)
        deliv_sq_vec = delta_deliv.pow(2).sum(dim=-1)

        if self.log_writes:
            self._cot_toks[lyr] += n_cot
            self._ideal_sq[lyr] += float(ideal_sq_vec.sum().item())
            self._deliv_sq[lyr] += float(deliv_sq_vec.sum().item())
            self._pre_sq[lyr] += float(dy_c.to(torch.float64).pow(2).sum().item())
            m_c = m_bool[cm]
            self._mask_ones[lyr] += int(m_c.sum().item())
            self._mask_total[lyr] += int(m_c.numel())

        if self.collect_distributions:
            self._layer_deliv_norms[lyr].append(
                torch.sqrt(deliv_sq_vec.clamp_min(0.0)).cpu().numpy()
            )
            self._layer_ideal_norms[lyr].append(
                torch.sqrt(ideal_sq_vec.clamp_min(0.0)).cpu().numpy()
            )

        if self.collect_distributions or self.collect_cosine:
            # Slice per problem in batch
            offset = 0
            z_full_fp32 = None
            if self.collect_cosine and dy_full_raw is not None:
                z_full_fp32 = apply_post_norm_fp32(pn, y_sft_c_fp32 + dy_full_raw[cm])
                delta_full = (z_full_fp32 - z_sft_fp32).to(torch.float64)
            else:
                delta_full = None

            for b in range(bsz):
                nb = int(cm[b].sum().item())
                if nb == 0:
                    continue
                pid = self._problem_ids[b] if b < len(self._problem_ids) else f"seq_{b}"
                d_sq_b = float(deliv_sq_vec[offset : offset + nb].sum().item())
                i_sq_b = float(ideal_sq_vec[offset : offset + nb].sum().item())
                if self.collect_distributions:
                    self._problem_deliv_sq.setdefault(pid, {})[lyr] = (d_sq_b, nb)
                    self._problem_ideal_sq.setdefault(pid, {})[lyr] = (i_sq_b, nb)
                if self.collect_cosine and delta_full is not None:
                    da_b = delta_ideal[offset : offset + nb]
                    df_b = delta_full[offset : offset + nb]
                    na = torch.linalg.norm(da_b, dim=-1)
                    nf = torch.linalg.norm(df_b, dim=-1)
                    valid_c = (na > 1e-12) & (nf > 1e-12)
                    if bool(valid_c.any().item()):
                        cos_v = (da_b[valid_c] * df_b[valid_c]).sum(dim=-1) / (
                            na[valid_c] * nf[valid_c]
                        )
                        cos_mean = float(cos_v.mean().item())
                    else:
                        cos_mean = None
                    self._problem_cos_means.setdefault(pid, {})[lyr] = cos_mean
                offset += nb

        if self.collect_6scalars:
            gamma = self._norm_meta[lyr]["gamma"]
            self._scalars_tot[lyr].append(extract_6scalars_np(y_sft_c_fp32, dy_raw[cm], gamma))

    def get_merged_6scalars(self) -> Dict[int, Dict[str, np.ndarray]]:
        out: Dict[int, Dict[str, np.ndarray]] = {}
        for l in range(self.n_layers):
            chunks = self._scalars_tot[l]
            out[l] = {
                fld: np.concatenate([c[fld] for c in chunks]) if chunks else np.zeros(0, dtype=np.float64)
                for fld in ("yy", "yd", "dd", "uu", "uv", "vv")
            }
        return out

    def get_norm_meta(self) -> Dict[int, Dict[str, Any]]:
        return {
            l: {
                "is_identity": bool(self._norm_meta[l]["is_identity"]),
                "eps": float(self._norm_meta[l]["eps"]),
            }
            for l in range(self.n_layers)
        }

    def get_summary(self) -> Dict[str, Any]:
        per_layer: Dict[str, Dict[str, Any]] = {}
        deliv_rms_list: List[float] = []
        ideal_rms_list: List[float] = []
        pre_rms_list: List[float] = []
        layer_cos_means: List[float] = []

        for l in range(self.n_layers):
            nt = max(1, self._cot_toks[l])
            d_rms = math.sqrt(max(0.0, self._deliv_sq[l] / nt))
            i_rms = math.sqrt(max(0.0, self._ideal_sq[l] / nt))
            p_rms = math.sqrt(max(0.0, self._pre_sq[l] / nt))
            deliv_rms_list.append(d_rms)
            ideal_rms_list.append(i_rms)
            pre_rms_list.append(p_rms)

            entry: Dict[str, Any] = {
                "n_cot_tokens": int(self._cot_toks[l]),
                "delivered_bf16_write_rms": d_rms,
                "ideal_fp32_write_rms": i_rms,
                "pre_norm_dy_rms": p_rms,
                "mask_density": (
                    float(self._mask_ones[l] / self._mask_total[l])
                    if self._mask_total[l] > 0
                    else 0.0
                ),
            }
            if self.collect_distributions and self._layer_deliv_norms[l]:
                d_cat = np.concatenate(self._layer_deliv_norms[l])
                i_cat = np.concatenate(self._layer_ideal_norms[l])
                entry["delivered_bf16_token_dist"] = _summarize_distribution(d_cat)
                entry["ideal_fp32_token_dist"] = _summarize_distribution(i_cat)
            if self.collect_cosine:
                seq_cos = [
                    v[l]
                    for v in self._problem_cos_means.values()
                    if l in v and v[l] is not None
                ]
                l_cos = float(np.mean(seq_cos)) if seq_cos else None
                entry["local_same_input_cosine_mean"] = l_cos
                if l_cos is not None:
                    layer_cos_means.append(l_cos)
            per_layer[str(l)] = entry

        # Per-problem macro write RMS distributions
        per_problem_deliv: List[float] = []
        per_problem_ideal: List[float] = []
        if self.collect_distributions:
            for pid, lmap in self._problem_deliv_sq.items():
                l_rms_d = [math.sqrt(max(0.0, sq / max(1, n))) for sq, n in lmap.values()]
                if l_rms_d:
                    per_problem_deliv.append(float(np.mean(l_rms_d)))
            for pid, lmap in self._problem_ideal_sq.items():
                l_rms_i = [math.sqrt(max(0.0, sq / max(1, n))) for sq, n in lmap.values()]
                if l_rms_i:
                    per_problem_ideal.append(float(np.mean(l_rms_i)))

        return {
            "arm_kind": self.arm_kind,
            "policy": self.policy,
            "macro_delivered_bf16_write_rms": float(np.mean(deliv_rms_list)),
            "macro_ideal_fp32_write_rms": float(np.mean(ideal_rms_list)),
            "macro_pre_norm_dy_rms": float(np.mean(pre_rms_list)),
            "per_layer": per_layer,
            "per_problem_delivered_bf16_write_dist": _summarize_distribution(per_problem_deliv),
            "per_problem_ideal_fp32_write_dist": _summarize_distribution(per_problem_ideal),
            "local_same_input_cosine": {
                "descriptive_only": True,
                "macro_mean_across_layers": float(np.mean(layer_cos_means)) if layer_cos_means else None,
                "n_problems": len(self._problem_cos_means),
            },
        }


def extract_mlp_weights_cpu_fp32(adapter: MLPAdapter) -> Dict[int, Dict[str, torch.Tensor]]:
    """Snapshot ONLY MLP weights/biases to CPU FP32 (avoids copying full 7B model in VRAM)."""
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in range(adapter.n_layers):
        mlp = adapter.layers[l].mlp
        out[l] = {}
        for proj, attr in _mlp_param_names(mlp):
            out[l][f"{proj}.{attr}"] = (
                getattr(getattr(mlp, proj), attr).detach().to("cpu", dtype=torch.float32).clone()
            )
    return out


def extract_mlp_weights_cpu_native(adapter: MLPAdapter) -> Dict[int, Dict[str, torch.Tensor]]:
    """Snapshot ONLY MLP weights/biases to CPU in native dtype (BF16 on CUDA -> 2x faster H2D)."""
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in range(adapter.n_layers):
        mlp = adapter.layers[l].mlp
        out[l] = {}
        for proj, attr in _mlp_param_names(mlp):
            out[l][f"{proj}.{attr}"] = (
                getattr(getattr(mlp, proj), attr).detach().to("cpu", copy=True)
            )
    return out


def extract_post_norms_cpu(adapter: MLPAdapter) -> Dict[int, Optional[nn.Module]]:
    """Snapshot CPU copies of each layer's `post_feedforward_layernorm` for `non_mlp_only` shift logging."""
    out: Dict[int, Optional[nn.Module]] = {}
    for l in range(adapter.n_layers):
        pn = getattr(adapter.layers[l], "post_feedforward_layernorm", None)
        out[l] = copy.deepcopy(pn).to("cpu").eval() if pn is not None else None
    return out


class WeightSpaceReplayAuditContext:
    """On-policy replay audit hook for weight-space arms (`sft_parent`, `instruct_donor`,
    `full_mlp_weight_swap`, `non_mlp_only`, `dare_weight_7.8`, `dare_weight_7.8_wmatch`).

    At every layer l, evaluates BOTH clean SFT MLP output `y_sft(x_arm)` and Donor MLP output
    `y_donor(x_arm)` at the arm's OWN live input `x_arm`, logging:
      - `delivered_bf16_write_norm`: `||pn_arm(y_arm_delivered) - pn_sft(y_sft_delivered)||_2`
      - `ideal_fp32_write_norm`: FP32 post-norm write before BF16 cast
      - per-layer & per-problem write distributions
      - local same-input counterfactual direction cosine `cos(dy_arm_post, dy_full_post)`
        (`descriptive_only=True`, strictly `None` when `is_zero_mlp_delta=True` and `sft_post_norms_cpu`
        is None, e.g. `sft_parent`).
    When `sft_post_norms_cpu` is provided (for `non_mlp_only`, where MLP weights are unchanged
    but `post_feedforward_layernorm` was swapped to donor), logs the ACTUAL post-norm write delta
    `||pn_donor(y_sft) - pn_sft(y_sft)||_2` rather than falsely stamping zero!
    """

    def __init__(
        self,
        active_adapter: MLPAdapter,
        sft_adapter: Optional[MLPAdapter],
        donor_adapter: MLPAdapter,
        *,
        arm_name: str,
        sft_mlp_weights_cpu: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
        sft_post_norms_cpu: Optional[Mapping[int, Optional[nn.Module]]] = None,
        is_zero_mlp_delta: bool = False,
        capture_trace: bool = False,
    ) -> None:
        if sft_adapter is None and sft_mlp_weights_cpu is None:
            raise ValueError("Provide either sft_adapter or sft_mlp_weights_cpu")
        self.active_adapter = active_adapter
        self.sft_adapter = sft_adapter
        self.sft_mlp_weights_cpu = sft_mlp_weights_cpu
        self.sft_post_norms_cpu = sft_post_norms_cpu
        self.donor_adapter = donor_adapter
        self.n_layers = active_adapter.n_layers
        self.arm_name = str(arm_name)
        self.is_zero_mlp_delta = bool(is_zero_mlp_delta)
        self.capture_trace = bool(capture_trace)

        self._handles: List[Any] = []
        self._cot_mask: Optional[torch.Tensor] = None
        self._problem_ids: List[str] = []
        self._init_accumulators()

    def _init_accumulators(self) -> None:
        self._cot_toks = {l: 0 for l in range(self.n_layers)}
        self._deliv_sq = {l: 0.0 for l in range(self.n_layers)}
        self._ideal_sq = {l: 0.0 for l in range(self.n_layers)}
        self._layer_deliv_norms: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._layer_ideal_norms: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._problem_deliv_sq: Dict[str, Dict[int, Tuple[float, int]]] = {}
        self._problem_ideal_sq: Dict[str, Dict[int, Tuple[float, int]]] = {}
        self._problem_cos_means: Dict[str, Dict[int, Optional[float]]] = {}
        self._trace_norms: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}

    def set_batch_context(
        self,
        problem_ids: Sequence[str],
        *,
        cot_mask: Optional[torch.Tensor] = None,
    ) -> None:
        self._problem_ids = [str(p) for p in problem_ids]
        self._cot_mask = cot_mask

    def clear_trace(self) -> None:
        self._trace_norms = {l: [] for l in range(self.n_layers)}

    def get_trace(self) -> Dict[str, Dict[int, List[torch.Tensor]]]:
        return {"norms": {l: list(v) for l, v in self._trace_norms.items()}}

    @staticmethod
    def _eval_mlp_fp32_and_dtype(
        mlp_mod: nn.Module,
        x_orig: torch.Tensor,
        orig_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = x_orig.device
        wg = mlp_mod.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
        wu = mlp_mod.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
        wd = mlp_mod.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
        bg = getattr(mlp_mod.gate_proj, "bias", None)
        bu = getattr(mlp_mod.up_proj, "bias", None)
        bd = getattr(mlp_mod.down_proj, "bias", None)
        bg32 = bg.detach().to(device=dev, dtype=torch.float32) if bg is not None else None
        bu32 = bu.detach().to(device=dev, dtype=torch.float32) if bu is not None else None
        bd32 = bd.detach().to(device=dev, dtype=torch.float32) if bd is not None else None

        x32 = x_orig.to(torch.float32)
        y_fp32 = F.linear(F.silu(F.linear(x32, wg, bg32)) * F.linear(x32, wu, bu32), wd, bd32)
        # Native-dtype forward matching actual execution
        x_dt = x_orig.to(dtype=orig_dtype)
        bg_dt = bg.detach().to(device=dev, dtype=orig_dtype) if bg is not None else None
        bu_dt = bu.detach().to(device=dev, dtype=orig_dtype) if bu is not None else None
        bd_dt = bd.detach().to(device=dev, dtype=orig_dtype) if bd is not None else None
        y_dt = F.linear(
            F.silu(F.linear(x_dt, wg.to(orig_dtype), bg_dt))
            * F.linear(x_dt, wu.to(orig_dtype), bu_dt),
            wd.to(orig_dtype),
            bd_dt,
        )
        return y_fp32, y_dt

    @staticmethod
    def _eval_weights_fp32_and_dtype(
        w_dict: Mapping[str, torch.Tensor],
        x_orig: torch.Tensor,
        orig_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = x_orig.device
        wg = w_dict["gate_proj.weight"].to(device=dev, dtype=torch.float32)
        wu = w_dict["up_proj.weight"].to(device=dev, dtype=torch.float32)
        wd = w_dict["down_proj.weight"].to(device=dev, dtype=torch.float32)
        bg = w_dict.get("gate_proj.bias")
        bu = w_dict.get("up_proj.bias")
        bd = w_dict.get("down_proj.bias")
        bg32 = bg.to(device=dev, dtype=torch.float32) if bg is not None else None
        bu32 = bu.to(device=dev, dtype=torch.float32) if bu is not None else None
        bd32 = bd.to(device=dev, dtype=torch.float32) if bd is not None else None

        x32 = x_orig.to(torch.float32)
        y_fp32 = F.linear(F.silu(F.linear(x32, wg, bg32)) * F.linear(x32, wu, bu32), wd, bd32)
        x_dt = x_orig.to(dtype=orig_dtype)
        bg_dt = bg.to(device=dev, dtype=orig_dtype) if bg is not None else None
        bu_dt = bu.to(device=dev, dtype=orig_dtype) if bu is not None else None
        bd_dt = bd.to(device=dev, dtype=orig_dtype) if bd is not None else None
        y_dt = F.linear(
            F.silu(F.linear(x_dt, wg.to(orig_dtype), bg_dt))
            * F.linear(x_dt, wu.to(orig_dtype), bu_dt),
            wd.to(orig_dtype),
            bd_dt,
        )
        return y_fp32, y_dt

    def __enter__(self) -> "WeightSpaceReplayAuditContext":
        self._init_accumulators()
        try:
            for l in range(self.n_layers):
                active_layer = self.active_adapter.layers[l]
                active_mlp = active_layer.mlp
                sft_mlp = self.sft_adapter.layers[l].mlp if self.sft_adapter is not None else None
                sft_w_l = self.sft_mlp_weights_cpu[l] if self.sft_mlp_weights_cpu is not None else None
                donor_mlp = self.donor_adapter.layers[l].mlp
                pn = getattr(active_layer, "post_feedforward_layernorm", None)
                sft_pn_l = (
                    self.sft_post_norms_cpu[l]
                    if self.sft_post_norms_cpu is not None and l in self.sft_post_norms_cpu
                    else None
                )
                sft_pn_dev = (
                    copy.deepcopy(sft_pn_l).to(
                        device=active_mlp.down_proj.weight.device,
                        dtype=active_mlp.down_proj.weight.dtype,
                    ).eval()
                    if sft_pn_l is not None
                    else None
                )

                def _make_hook(
                    lyr: int,
                    a_mlp: nn.Module,
                    s_mlp: Optional[nn.Module],
                    sw_l: Optional[Mapping[str, torch.Tensor]],
                    d_mlp: nn.Module,
                    pnorm: Optional[nn.Module],
                    sft_pnorm_ref: Optional[nn.Module],
                ):
                    def _hook(_mod, inp, y_arm_out):
                        with torch.no_grad():
                            x = inp[0]
                            orig_dtype = y_arm_out.dtype
                            if self.capture_trace:
                                z_deliv_all = _apply_post_norm_delivered(pnorm, y_arm_out, orig_dtype)
                                self._trace_norms[lyr].append(
                                    z_deliv_all.to(torch.float32).norm(dim=-1).detach().cpu()
                                )

                            bsz, seq_len = x.shape[:2]
                            if self._cot_mask is not None:
                                cm = self._cot_mask.to(device=x.device, dtype=torch.bool)
                            else:
                                cm = torch.ones((bsz, seq_len), dtype=torch.bool, device=x.device)
                            n_cot = int(cm.sum().item())
                            if n_cot == 0:
                                return

                            x_c = x[cm]
                            y_arm_c_deliv = y_arm_out[cm]
                            y_arm_c_fp32, _ = self._eval_mlp_fp32_and_dtype(a_mlp, x_c, orig_dtype)
                            if sw_l is not None:
                                y_sft_c_fp32, y_sft_c_deliv = self._eval_weights_fp32_and_dtype(sw_l, x_c, orig_dtype)
                            else:
                                assert s_mlp is not None
                                y_sft_c_fp32, y_sft_c_deliv = self._eval_mlp_fp32_and_dtype(s_mlp, x_c, orig_dtype)

                            sft_pn_ref = sft_pnorm_ref if sft_pnorm_ref is not None else pnorm

                            if self.is_zero_mlp_delta and sft_pnorm_ref is None:
                                # Exact zero MLP & post-norm delta (sft_parent)
                                ideal_sq_vec = torch.zeros(n_cot, dtype=torch.float64, device=x.device)
                                deliv_sq_vec = torch.zeros(n_cot, dtype=torch.float64, device=x.device)
                                delta_ideal = None
                                delta_full = None
                            else:
                                z_sft_fp32 = apply_post_norm_fp32(sft_pn_ref, y_sft_c_fp32)
                                z_arm_fp32 = apply_post_norm_fp32(pnorm, y_arm_c_fp32)
                                delta_ideal = (z_arm_fp32 - z_sft_fp32).to(torch.float64)
                                ideal_sq_vec = delta_ideal.pow(2).sum(dim=-1)

                                z_sft_deliv = _apply_post_norm_delivered(sft_pn_ref, y_sft_c_deliv, orig_dtype)
                                z_arm_deliv = _apply_post_norm_delivered(pnorm, y_arm_c_deliv, orig_dtype)
                                delta_deliv = z_arm_deliv.to(torch.float64) - z_sft_deliv.to(torch.float64)
                                deliv_sq_vec = delta_deliv.pow(2).sum(dim=-1)

                                y_donor_c_fp32, _ = self._eval_mlp_fp32_and_dtype(d_mlp, x_c, orig_dtype)
                                z_full_fp32 = apply_post_norm_fp32(sft_pn_ref, y_donor_c_fp32)
                                delta_full = (z_full_fp32 - z_sft_fp32).to(torch.float64)

                            self._cot_toks[lyr] += n_cot
                            self._deliv_sq[lyr] += float(deliv_sq_vec.sum().item())
                            self._ideal_sq[lyr] += float(ideal_sq_vec.sum().item())
                            self._layer_deliv_norms[lyr].append(
                                torch.sqrt(deliv_sq_vec.clamp_min(0.0)).cpu().numpy()
                            )
                            self._layer_ideal_norms[lyr].append(
                                torch.sqrt(ideal_sq_vec.clamp_min(0.0)).cpu().numpy()
                            )

                            offset = 0
                            for b in range(bsz):
                                nb = int(cm[b].sum().item())
                                if nb == 0:
                                    continue
                                pid = self._problem_ids[b] if b < len(self._problem_ids) else f"seq_{b}"
                                d_sq_b = float(deliv_sq_vec[offset : offset + nb].sum().item())
                                i_sq_b = float(ideal_sq_vec[offset : offset + nb].sum().item())
                                self._problem_deliv_sq.setdefault(pid, {})[lyr] = (d_sq_b, nb)
                                self._problem_ideal_sq.setdefault(pid, {})[lyr] = (i_sq_b, nb)

                                if (self.is_zero_mlp_delta and sft_pnorm_ref is None) or delta_ideal is None or delta_full is None:
                                    self._problem_cos_means.setdefault(pid, {})[lyr] = None
                                else:
                                    da_b = delta_ideal[offset : offset + nb]
                                    df_b = delta_full[offset : offset + nb]
                                    na = torch.linalg.norm(da_b, dim=-1)
                                    nf = torch.linalg.norm(df_b, dim=-1)
                                    valid_c = (na > 1e-12) & (nf > 1e-12)
                                    if bool(valid_c.any().item()):
                                        cos_v = (da_b[valid_c] * df_b[valid_c]).sum(dim=-1) / (
                                            na[valid_c] * nf[valid_c]
                                        )
                                        self._problem_cos_means.setdefault(pid, {})[lyr] = float(
                                            cos_v.mean().item()
                                        )
                                    else:
                                        self._problem_cos_means.setdefault(pid, {})[lyr] = None
                                offset += nb

                    return _hook

                self._handles.append(
                    active_mlp.register_forward_hook(
                        _make_hook(l, active_mlp, sft_mlp, sft_w_l, donor_mlp, pn, sft_pn_dev)
                    )
                )
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def get_summary(self) -> Dict[str, Any]:
        per_layer: Dict[str, Dict[str, Any]] = {}
        deliv_rms_list: List[float] = []
        ideal_rms_list: List[float] = []
        layer_cos_means: List[float] = []

        for l in range(self.n_layers):
            nt = max(1, self._cot_toks[l])
            d_rms = math.sqrt(max(0.0, self._deliv_sq[l] / nt))
            i_rms = math.sqrt(max(0.0, self._ideal_sq[l] / nt))
            deliv_rms_list.append(d_rms)
            ideal_rms_list.append(i_rms)

            d_cat = np.concatenate(self._layer_deliv_norms[l]) if self._layer_deliv_norms[l] else np.zeros(0)
            i_cat = np.concatenate(self._layer_ideal_norms[l]) if self._layer_ideal_norms[l] else np.zeros(0)

            if self.is_zero_mlp_delta and self.sft_post_norms_cpu is None:
                l_cos = None
            else:
                seq_cos = [
                    v[l]
                    for v in self._problem_cos_means.values()
                    if l in v and v[l] is not None
                ]
                l_cos = float(np.mean(seq_cos)) if seq_cos else None
                if l_cos is not None:
                    layer_cos_means.append(l_cos)

            per_layer[str(l)] = {
                "n_cot_tokens": int(self._cot_toks[l]),
                "delivered_bf16_write_rms": d_rms,
                "ideal_fp32_write_rms": i_rms,
                "delivered_bf16_token_dist": _summarize_distribution(d_cat),
                "ideal_fp32_token_dist": _summarize_distribution(i_cat),
                "local_same_input_cosine_mean": l_cos,
            }

        per_problem_deliv = [
            float(np.mean([math.sqrt(max(0.0, sq / max(1, n))) for sq, n in lmap.values()]))
            for lmap in self._problem_deliv_sq.values()
            if lmap
        ]
        per_problem_ideal = [
            float(np.mean([math.sqrt(max(0.0, sq / max(1, n))) for sq, n in lmap.values()]))
            for lmap in self._problem_ideal_sq.values()
            if lmap
        ]

        return {
            "arm_name": self.arm_name,
            "is_zero_mlp_delta": self.is_zero_mlp_delta,
            "includes_post_feedforward_layernorm_shift": bool(self.sft_post_norms_cpu is not None),
            "mlp_param_only_write_rms_holding_pn_fixed": (
                0.0 if self.is_zero_mlp_delta else None
            ),
            "macro_delivered_bf16_write_rms": float(np.mean(deliv_rms_list)),
            "macro_ideal_fp32_write_rms": float(np.mean(ideal_rms_list)),
            "per_layer": per_layer,
            "per_problem_delivered_bf16_write_dist": _summarize_distribution(per_problem_deliv),
            "per_problem_ideal_fp32_write_dist": _summarize_distribution(per_problem_ideal),
            "local_same_input_cosine": {
                "descriptive_only": True,
                "macro_mean_across_layers": (
                    None
                    if (self.is_zero_mlp_delta and self.sft_post_norms_cpu is None) or not layer_cos_means
                    else float(np.mean(layer_cos_means))
                ),
                "n_problems": len(self._problem_cos_means),
            },
        }


# ---------------------------------------------------------------------------
# 6. Live-Mask Coupled Calibration & Held-Out Write Validation (Codex #10, Claude C2)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _run_hook_write_pass(
    parent_model: nn.Module,
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    hook_ctx: UnifiedV7HookContext,
    max_batch_tokens: int,
    max_bs: int,
    max_position_embeddings: int,
) -> Dict[str, Any]:
    batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    for idxs in batches:
        bb = _collate_right_padded_batch(rollouts, idxs, pad_token_id, device, max_position_embeddings)
        hook_ctx.set_batch_context(
            bb["problem_ids"], valid_mask=bb["valid_mask"], cot_mask=bb["cot_mask"]
        )
        _ = extract_final_hidden_states_batched_fp32(
            parent_model, bb["input_ids"], bb["attention_mask"]
        )
    return hook_ctx.get_summary()


@torch.inference_mode()
def measure_full_mlp_target_writes(
    parent_model: nn.Module,
    parent_adapter: MLPAdapter,
    precomputed_dw: Optional[Mapping[int, Mapping[str, torch.Tensor]]],
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    donor_model: Optional[nn.Module] = None,
    donor_mlp_weights: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Measure exact per-layer `full_mlp_weight_swap` reference post-RMSNorm write RMS on `rollouts`.

    Fixes Codex Gate 1 P0 #3: measures the ACTUAL deployed native-dtype (BF16 on CUDA)
    `full_mlp_weight_swap` forward pass against native-dtype SFT MLP at the swapped model's live
    inputs — NOT an unrounded FP32 additive hook substitute!
    """
    n_layers = parent_adapter.n_layers
    sft_mlp_cpu = extract_mlp_weights_cpu_native(parent_adapter)

    # Install actual donor MLP weights (in model native dtype) with exact rollback
    backup_cpu: Dict[Tuple[int, str], torch.Tensor] = {}
    donor_ad_opt = MLPAdapter.from_model(donor_model) if donor_model is not None else None
    try:
        with torch.no_grad():
            for l in range(n_layers):
                mlp_p = parent_adapter.layers[l].mlp
                for proj, attr in _mlp_param_names(mlp_p):
                    param = getattr(getattr(mlp_p, proj), attr)
                    key = f"{proj}.{attr}"
                    backup_cpu[(l, key)] = param.detach().to("cpu", copy=True)
                    if donor_ad_opt is not None:
                        w_src = getattr(getattr(donor_ad_opt.layers[l].mlp, proj), attr).detach()
                        w_new = w_src.to(device=param.device, dtype=param.dtype)
                    elif donor_mlp_weights is not None:
                        dkey = proj if attr == "weight" else key
                        if dkey in donor_mlp_weights[l]:
                            w_new = donor_mlp_weights[l][dkey].to(device=param.device, dtype=param.dtype)
                        else:
                            w_new = param.detach()
                    elif precomputed_dw is not None:
                        dkey = proj if attr == "weight" else key
                        if dkey in precomputed_dw[l]:
                            w_new = (
                                param.detach().to(torch.float32)
                                + precomputed_dw[l][dkey].to(device=param.device, dtype=torch.float32)
                            ).to(dtype=param.dtype)
                        else:
                            w_new = param.detach()
                    else:
                        raise ValueError("Provide donor_model, donor_mlp_weights, or precomputed_dw")
                    param.copy_(w_new)

        wctx = WeightSpaceReplayAuditContext(
            parent_adapter,
            None,
            parent_adapter,
            arm_name="full_mlp_weight_swap_target",
            sft_mlp_weights_cpu=sft_mlp_cpu,
            is_zero_mlp_delta=False,
        )
        summary = audit_arm_on_policy_replay(
            parent_model,
            rollouts,
            pad_token_id=pad_token_id,
            device=device,
            weight_audit_ctx=wctx,
            max_batch_tokens=max_batch_tokens,
            max_bs=max_bs,
            max_position_embeddings=max_position_embeddings,
        )
    finally:
        with torch.no_grad():
            for (l, key), orig in backup_cpu.items():
                proj, attr = key.split(".")
                param = getattr(getattr(parent_adapter.layers[l].mlp, proj), attr)
                orig_dev = orig.to(device=param.device, dtype=param.dtype)
                param.copy_(orig_dev)
                assert torch.equal(param, orig_dev), f"Target rollback failed at layer {l} {key}"

    return {
        "reference_operator": "actual_deployed_full_mlp_weight_swap",
        "macro_ideal_fp32_write_rms": float(summary["macro_ideal_fp32_write_rms"]),
        "macro_delivered_bf16_write_rms": float(summary["macro_delivered_bf16_write_rms"]),
        "per_layer_ideal_fp32": {
            l: float(summary["per_layer"][str(l)]["ideal_fp32_write_rms"])
            for l in range(n_layers)
        },
        "per_layer_delivered_bf16": {
            l: float(summary["per_layer"][str(l)]["delivered_bf16_write_rms"])
            for l in range(n_layers)
        },
    }


def _evaluate_heldout_write_validation(
    achieved_per_layer: Mapping[int, float],
    target_per_layer: Mapping[int, float],
    infeasible_layers: Sequence[int],
    *,
    lo: float = WRITE_MATCH_LO,
    hi: float = WRITE_MATCH_HI,
    layer_lo: float = WRITE_MATCH_LAYER_LO,
    layer_hi: float = WRITE_MATCH_LAYER_HI,
    min_layer_coverage: float = WRITE_MATCH_MIN_LAYER_COVERAGE,
    max_infeasible_frac: float = WRITE_MATCH_MAX_INFEASIBLE_FRAC,
) -> Dict[str, Any]:
    """Check held-out `dev_val` write ratios with robust tiered validity (macro + median + >=90% layers).

    Avoids the brittle all-32/32-layers-on-n=16 noise veto while strictly blocking real
    macro/median misses, widespread per-layer drift, or RMSNorm ceiling infeasibility:
      - `macro_valid`: macro ratio in `[lo, hi]` (`[0.97, 1.03]`)
      - `median_valid`: median per-layer ratio in `[lo, hi]` (`[0.97, 1.03]`)
      - `layer_coverage_valid`: `>= 90%` of layers (`>= 29/32` for `L=32`; all layers when `L < 10`)
        in `[layer_lo, layer_hi]` (`[0.95, 1.05]`)
      - `dose_infeasible_unresolved`: `< 3` layers (`< 10%` for `L >= 10`; `0` for `L < 10`)
        hitting `no_bracket_in_search`, and not (`n_infeasible > 0 and macro_ratio < 0.95`).
    """
    layers = sorted(target_per_layer.keys())
    n_layers = len(layers)
    ratios: Dict[str, Optional[float]] = {}
    undershoot: List[int] = []
    overshoot: List[int] = []
    wide_undershoot: List[int] = []
    wide_overshoot: List[int] = []
    valid_ratios: List[float] = []

    for l in layers:
        tgt = float(target_per_layer[l])
        ach = float(achieved_per_layer[l])
        if tgt <= 1e-30:
            ratios[str(l)] = None
            continue
        r = ach / tgt
        ratios[str(l)] = float(r)
        valid_ratios.append(r)
        if r < lo:
            undershoot.append(int(l))
        elif r > hi:
            overshoot.append(int(l))
        if r < layer_lo:
            wide_undershoot.append(int(l))
        elif r > layer_hi:
            wide_overshoot.append(int(l))

    tgt_macro = float(np.mean([float(target_per_layer[l]) for l in layers])) if n_layers else 0.0
    ach_macro = float(np.mean([float(achieved_per_layer[l]) for l in layers])) if n_layers else 0.0
    macro_ratio = float(ach_macro / max(tgt_macro, 1e-30)) if tgt_macro > 1e-30 else None
    median_ratio = float(np.median(valid_ratios)) if valid_ratios else None

    infeas_list = [int(l) for l in infeasible_layers]
    n_infeas = len(infeas_list)
    if n_layers >= 10:
        # < 10% ceiling layers allowed (e.g., < 3 of 32), provided macro >= 0.95
        max_allowed_infeas = max(0, int(math.floor(n_layers * max_infeasible_frac)) - 1)
        dose_infeasible = (n_infeas > max_allowed_infeas) or (
            n_infeas > 0 and (macro_ratio is None or macro_ratio < layer_lo)
        )
        min_cov_layers = int(math.ceil(min_layer_coverage * n_layers))
    else:
        max_allowed_infeas = 0
        dose_infeasible = n_infeas > 0
        min_cov_layers = n_layers

    n_in_wide = sum(1 for r in valid_ratios if layer_lo <= r <= layer_hi)
    layer_coverage_frac = float(n_in_wide / max(1, n_layers)) if len(valid_ratios) == n_layers else 0.0

    macro_valid = (macro_ratio is not None) and (lo <= macro_ratio <= hi)
    median_valid = (median_ratio is not None) and (lo <= median_ratio <= hi)
    layer_coverage_valid = (len(valid_ratios) == n_layers) and (n_in_wide >= min_cov_layers)
    all_layers_strict_valid = (
        (len(undershoot) == 0) and (len(overshoot) == 0) and (len(valid_ratios) == n_layers)
    )
    write_match_valid = (
        (not dose_infeasible) and macro_valid and median_valid and layer_coverage_valid
    )

    return {
        "bounds": [float(lo), float(hi)],
        "layer_wide_bounds": [float(layer_lo), float(layer_hi)],
        "min_layer_coverage": float(min_layer_coverage),
        "macro_achieved": ach_macro,
        "macro_target": tgt_macro,
        "macro_ratio": macro_ratio,
        "macro_valid": bool(macro_valid),
        "median_ratio": median_ratio,
        "median_valid": bool(median_valid),
        "per_layer_ratios": ratios,
        "per_layer_ratio_minmax": (
            [float(min(valid_ratios)), float(max(valid_ratios))] if valid_ratios else [None, None]
        ),
        "undershoot_layers": undershoot,
        "overshoot_layers": overshoot,
        "wide_undershoot_layers": wide_undershoot,
        "wide_overshoot_layers": wide_overshoot,
        "n_layers_in_wide_bounds": int(n_in_wide),
        "n_layers_total": int(n_layers),
        "layer_coverage_frac": layer_coverage_frac,
        "layer_coverage_valid": bool(layer_coverage_valid),
        "all_layers_valid": bool(all_layers_strict_valid),
        "n_infeasible_layers": int(n_infeas),
        "max_allowed_infeasible_layers": int(max_allowed_infeas),
        "dose_infeasible_unresolved": bool(dose_infeasible),
        "infeasible_layers": infeas_list,
        "write_match_valid": bool(write_match_valid),
    }


@torch.inference_mode()
def calibrate_live_coupled_perlayer_scales(
    parent_model: nn.Module,
    parent_adapter: MLPAdapter,
    precomputed_dw: Optional[Mapping[int, Mapping[str, torch.Tensor]]],
    arm_kind: V7HookArmKind,
    dev_cal_rollouts: Sequence[Mapping[str, Any]],
    dev_val_rollouts: Sequence[Mapping[str, Any]],
    target_cal_per_layer: Mapping[int, float],
    target_val_per_layer: Mapping[int, float],
    pad_token_id: int,
    device: torch.device,
    *,
    donor_mlp_weights: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
    target_cal_per_layer_delivered: Optional[Mapping[int, float]] = None,
    target_val_per_layer_delivered: Optional[Mapping[int, float]] = None,
    policy: PolicyKind = "unfiltered_partition",
    tau_map: Optional[Mapping[int, torch.Tensor]] = None,
    static_mask_map: Optional[Mapping[int, torch.Tensor]] = None,
    alpha_max: float = 16.0,
    max_coupled_iters: int = 5,
    tol_ratio: float = 0.005,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Calibrate per-layer scales `s_l` directly under LIVE masks on `dev_cal`, validate on `dev_val`.

    Matches deployed BF16-delivered writes against the actual BF16 `full_mlp_weight_swap` target,
    while logging BOTH `dev_val_delivered_bf16` (authoritative) and `dev_val_ideal_fp32`.
    """
    n_layers = parent_adapter.n_layers
    d_model = parent_adapter.d_model
    tgt_cal_deliv = target_cal_per_layer_delivered if target_cal_per_layer_delivered is not None else target_cal_per_layer
    tgt_val_deliv = target_val_per_layer_delivered if target_val_per_layer_delivered is not None else target_val_per_layer

    def _solve_from_scalars(
        sc_map: Mapping[int, Dict[str, np.ndarray]],
        nmeta: Mapping[int, Dict[str, Any]],
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        scales: Dict[int, float] = {}
        sols: Dict[int, Dict[str, Any]] = {}
        for l in range(n_layers):
            sc = sc_map[l]
            tgt = float(tgt_cal_deliv[l])
            if sc["yy"].size == 0 or tgt <= 0.0:
                scales[l] = 0.0
                sols[l] = {
                    "scale": 0.0,
                    "achieved": 0.0,
                    "target": tgt,
                    "rel_err": 0.0 if tgt <= 0.0 else float("inf"),
                    "status": "exact_zero" if tgt <= 0.0 else "no_bracket_in_search",
                    "grid_max_val": 0.0,
                    "dose_infeasible_unresolved": tgt > 0.0,
                }
                continue

            def _eval_l(a: float, _sc=sc, _l=l) -> float:
                sq = post_rmsnorm_write_sq_from_6scalars(
                    _sc["yy"], _sc["yd"], _sc["dd"], _sc["uu"], _sc["uv"], _sc["vv"],
                    scale=a,
                    d_model=d_model,
                    eps=float(nmeta[_l]["eps"]),
                    is_identity_norm=bool(nmeta[_l]["is_identity"]),
                )
                return math.sqrt(max(0.0, float(np.mean(sq))))

            sol = solve_scale_nonmonotone(_eval_l, target=tgt, alpha_max=alpha_max)
            infeas = sol["status"] == "no_bracket_in_search"
            sol["dose_infeasible_unresolved"] = bool(infeas)
            sol["max_achievable_ratio_on_grid"] = float(sol["grid_max_val"] / max(tgt, 1e-30))
            scales[l] = float(sol["scale"])
            sols[l] = sol
        return scales, sols

    # Iter 0: open-loop unperturbed pass collecting initial live 6-scalars on dev_cal
    with UnifiedV7HookContext(
        parent_adapter, precomputed_dw, arm_kind,
        donor_mlp_weights=donor_mlp_weights,
        policy=policy, tau_map=tau_map, static_mask_map=static_mask_map,
        scale_map={l: 1.0 for l in range(n_layers)},
        apply_perturbation=False, log_writes=False, collect_6scalars=True,
    ) as ctx0:
        _run_hook_write_pass(
            parent_model, dev_cal_rollouts, pad_token_id, device, ctx0,
            max_batch_tokens, max_bs, max_position_embeddings,
        )
        sc0 = ctx0.get_merged_6scalars()
        nmeta0 = ctx0.get_norm_meta()

    cur_scales, cur_sols = _solve_from_scalars(sc0, nmeta0)

    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_scales = dict(cur_scales)
    best_sols = copy.deepcopy(cur_sols)
    best_iter = 1

    for it in range(1, max(1, int(max_coupled_iters)) + 1):
        with UnifiedV7HookContext(
            parent_adapter, precomputed_dw, arm_kind,
            donor_mlp_weights=donor_mlp_weights,
            policy=policy, tau_map=tau_map, static_mask_map=static_mask_map,
            scale_map=cur_scales,
            apply_perturbation=True, log_writes=True, collect_6scalars=True,
        ) as ctx_it:
            wsum = _run_hook_write_pass(
                parent_model, dev_cal_rollouts, pad_token_id, device, ctx_it,
                max_batch_tokens, max_bs, max_position_embeddings,
            )
            sc_it = ctx_it.get_merged_6scalars()
            nmeta_it = ctx_it.get_norm_meta()

        pl_ratios = [
            float(wsum["per_layer"][str(l)]["delivered_bf16_write_rms"])
            / max(float(tgt_cal_deliv[l]), 1e-30)
            for l in range(n_layers)
        ]
        tgt_macro_cal = float(np.mean([float(tgt_cal_deliv[l]) for l in range(n_layers)]))
        macro_ratio = float(wsum["macro_delivered_bf16_write_rms"] / max(tgt_macro_cal, 1e-30))
        macro_err = abs(macro_ratio - 1.0)
        pl_max_err = max(abs(r - 1.0) for r in pl_ratios)
        score = macro_err + 0.5 * pl_max_err

        infeas_it = [l for l in range(n_layers) if cur_sols[l]["dose_infeasible_unresolved"]]
        history.append({
            "iter": int(it),
            "dev_cal_macro_ratio": macro_ratio,
            "dev_cal_per_layer_ratio_minmax": [float(min(pl_ratios)), float(max(pl_ratios))],
            "mean_scale": float(np.mean(list(cur_scales.values()))),
            "n_infeasible_layers": len(infeas_it),
            "score": float(score),
        })

        if score < best_score:
            best_score = score
            best_scales = dict(cur_scales)
            best_sols = copy.deepcopy(cur_sols)
            best_iter = int(it)

        if macro_err <= tol_ratio and pl_max_err <= 0.01:
            break
        if it == max_coupled_iters:
            break

        next_scales, next_sols = _solve_from_scalars(sc_it, nmeta_it)
        cur_scales = next_scales
        cur_sols = next_sols

    # Held-out validation on dev_val under LIVE masks
    with UnifiedV7HookContext(
        parent_adapter, precomputed_dw, arm_kind,
        donor_mlp_weights=donor_mlp_weights,
        policy=policy, tau_map=tau_map, static_mask_map=static_mask_map,
        scale_map=best_scales,
        apply_perturbation=True, log_writes=True, collect_6scalars=False,
    ) as ctx_val:
        val_sum = _run_hook_write_pass(
            parent_model, dev_val_rollouts, pad_token_id, device, ctx_val,
            max_batch_tokens, max_bs, max_position_embeddings,
        )

    ach_val_ideal = {
        l: float(val_sum["per_layer"][str(l)]["ideal_fp32_write_rms"])
        for l in range(n_layers)
    }
    ach_val_deliv = {
        l: float(val_sum["per_layer"][str(l)]["delivered_bf16_write_rms"])
        for l in range(n_layers)
    }
    infeasible_layers = [l for l in range(n_layers) if best_sols[l]["dose_infeasible_unresolved"]]
    val_report = _evaluate_heldout_write_validation(
        ach_val_ideal, target_val_per_layer, infeasible_layers
    )
    val_report_deliv = _evaluate_heldout_write_validation(
        ach_val_deliv, tgt_val_deliv, infeasible_layers
    )

    per_layer_records = {
        str(l): {
            "scale": float(best_scales[l]),
            "solver_status": str(best_sols[l]["status"]),
            "dose_infeasible_unresolved": bool(best_sols[l]["dose_infeasible_unresolved"]),
            "max_achievable_ratio_on_grid": float(best_sols[l].get("max_achievable_ratio_on_grid", 0.0)),
            "dev_val_ideal_ratio": val_report["per_layer_ratios"][str(l)],
            "dev_val_delivered_ratio": val_report_deliv["per_layer_ratios"][str(l)],
        }
        for l in range(n_layers)
    }

    return {
        "arm_kind": arm_kind,
        "policy": policy,
        "mask_mode": "live",
        "per_layer_scales": {str(l): float(best_scales[l]) for l in range(n_layers)},
        "per_layer_records": per_layer_records,
        "dose_infeasible_unresolved": bool(val_report_deliv["dose_infeasible_unresolved"]),
        "n_infeasible_layers": len(infeasible_layers),
        "infeasible_layers": infeasible_layers,
        "best_iter": int(best_iter),
        "coupled_history": history,
        "dev_val_ideal_fp32": val_report,
        "dev_val_delivered_bf16": val_report_deliv,
        "write_match_valid": bool(val_report_deliv["write_match_valid"]),
        "write_match_authoritative_basis": "delivered_bf16_vs_actual_full_mlp_weight_swap",
    }


@torch.inference_mode()
def calibrate_dare_wmatch_live_coupled(
    parent_model: nn.Module,
    parent_adapter: MLPAdapter,
    dare_deltas_fp32: Mapping[int, Mapping[str, torch.Tensor]],
    dev_cal_rollouts: Sequence[Mapping[str, Any]],
    dev_val_rollouts: Sequence[Mapping[str, Any]],
    target_cal_per_layer: Mapping[int, float],
    target_val_per_layer: Mapping[int, float],
    pad_token_id: int,
    device: torch.device,
    *,
    target_cal_per_layer_delivered: Optional[Mapping[int, float]] = None,
    target_val_per_layer_delivered: Optional[Mapping[int, float]] = None,
    gamma_max: float = 4.0,
    max_coupled_iters: int = 4,
    tol_ratio: float = 0.005,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Calibrate per-layer weight-delta scalar `gamma_l` for `dare_weight_7.8_wmatch` on `dev_cal`.

    Fixes Codex Gate 1 P0 #3:
      - Calibrates using the ACTUAL DEPLOYED quantized weights `Q_dtype(W_sft + gamma_l * dW'_l)`
        evaluated through the exact native-dtype MLP forward + Post-RMSNorm (NOT unrounded FP32!).
      - Computes the clean SFT delivered reference through the exact native-dtype SFT MLP forward
        (NOT `y_sft_fp32.to(orig_dt)`!).
      - Matches against the actual BF16 `full_mlp_weight_swap` reference write, validating BOTH
        `dev_val_delivered_bf16` (authoritative) AND `dev_val_ideal_fp32`.
      - Includes optional bias deltas for non-OLMo bias-bearing generality.
    """
    n_layers = parent_adapter.n_layers
    tgt_cal_deliv = target_cal_per_layer_delivered if target_cal_per_layer_delivered is not None else target_cal_per_layer
    tgt_val_deliv = target_val_per_layer_delivered if target_val_per_layer_delivered is not None else target_val_per_layer

    # Snapshot SFT MLP weights in native dtype (exact deployed bits!) and FP32
    sft_mlp_native_cpu = extract_mlp_weights_cpu_native(parent_adapter)
    param_dtypes: Dict[int, torch.dtype] = {
        l: parent_adapter.layers[l].mlp.down_proj.weight.dtype for l in range(n_layers)
    }

    def _capture_live_x_and_writes(
        rollouts: Sequence[Mapping[str, Any]],
        gamma_map: Optional[Mapping[int, float]],
        capture_x: bool,
    ) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, float], Dict[int, float]]:
        x_bufs: Dict[int, List[torch.Tensor]] = {l: [] for l in range(n_layers)}
        ideal_sq = {l: 0.0 for l in range(n_layers)}
        deliv_sq = {l: 0.0 for l in range(n_layers)}
        tok_cnt = {l: 0 for l in range(n_layers)}
        cur_cm: List[Optional[torch.Tensor]] = [None]
        handles: List[Any] = []

        for l in range(n_layers):
            layer_mod = parent_adapter.layers[l]
            pn = getattr(layer_mod, "post_feedforward_layernorm", None)

            def _make_cap(lyr: int, pnorm: Optional[nn.Module]):
                def _h(_m, inp, y_arm_out):
                    cm = cur_cm[0]
                    assert cm is not None
                    cm_d = cm.to(device=inp[0].device, dtype=torch.bool)
                    if not bool(cm_d.any().item()):
                        return
                    x_c = inp[0][cm_d].detach()
                    orig_dt = y_arm_out.dtype
                    if capture_x:
                        x_bufs[lyr].append(x_c.to("cpu", dtype=orig_dt))

                    # Clean SFT output (both FP32 ideal and exact native-dtype deployed forward!)
                    y_sft_fp32, y_sft_deliv = WeightSpaceReplayAuditContext._eval_weights_fp32_and_dtype(
                        sft_mlp_native_cpu[lyr], x_c, orig_dt
                    )

                    # Ideal unrounded FP32 DARE output at same live x_c
                    x32 = x_c.to(torch.float32)
                    wg_s = sft_mlp_native_cpu[lyr]["gate_proj.weight"].to(device=x32.device, dtype=torch.float32)
                    wu_s = sft_mlp_native_cpu[lyr]["up_proj.weight"].to(device=x32.device, dtype=torch.float32)
                    wd_s = sft_mlp_native_cpu[lyr]["down_proj.weight"].to(device=x32.device, dtype=torch.float32)
                    bg_s = sft_mlp_native_cpu[lyr].get("gate_proj.bias")
                    bu_s = sft_mlp_native_cpu[lyr].get("up_proj.bias")
                    bd_s = sft_mlp_native_cpu[lyr].get("down_proj.bias")
                    bg_s = bg_s.to(device=x32.device, dtype=torch.float32) if bg_s is not None else None
                    bu_s = bu_s.to(device=x32.device, dtype=torch.float32) if bu_s is not None else None
                    bd_s = bd_s.to(device=x32.device, dtype=torch.float32) if bd_s is not None else None

                    g_l = 0.0 if gamma_map is None else float(gamma_map[lyr])
                    dw_l = dare_deltas_fp32[lyr]
                    dw_g = dw_l["gate_proj.weight"].to(device=x32.device, dtype=torch.float32)
                    dw_u = dw_l["up_proj.weight"].to(device=x32.device, dtype=torch.float32)
                    dw_d = dw_l["down_proj.weight"].to(device=x32.device, dtype=torch.float32)
                    dw_bg = dw_l.get("gate_proj.bias")
                    dw_bu = dw_l.get("up_proj.bias")
                    dw_bd = dw_l.get("down_proj.bias")
                    bg_a = (bg_s + g_l * dw_bg.to(device=x32.device, dtype=torch.float32)) if (bg_s is not None and dw_bg is not None) else bg_s
                    bu_a = (bu_s + g_l * dw_bu.to(device=x32.device, dtype=torch.float32)) if (bu_s is not None and dw_bu is not None) else bu_s
                    bd_a = (bd_s + g_l * dw_bd.to(device=x32.device, dtype=torch.float32)) if (bd_s is not None and dw_bd is not None) else bd_s

                    a_a = F.silu(F.linear(x32, wg_s + g_l * dw_g, bg_a)) * F.linear(
                        x32, wu_s + g_l * dw_u, bu_a
                    )
                    y_arm_fp32 = F.linear(a_a, wd_s + g_l * dw_d, bd_a)

                    z_s_fp32 = apply_post_norm_fp32(pnorm, y_sft_fp32)
                    z_a_fp32 = apply_post_norm_fp32(pnorm, y_arm_fp32)
                    ideal_sq[lyr] += float((z_a_fp32 - z_s_fp32).to(torch.float64).pow(2).sum().item())

                    z_s_del = _apply_post_norm_delivered(pnorm, y_sft_deliv, orig_dt)
                    z_a_del = _apply_post_norm_delivered(pnorm, y_arm_out[cm_d], orig_dt)
                    deliv_sq[lyr] += float(
                        (z_a_del.to(torch.float64) - z_s_del.to(torch.float64)).pow(2).sum().item()
                    )
                    tok_cnt[lyr] += int(x_c.shape[0])

                return _h

            handles.append(layer_mod.mlp.register_forward_hook(_make_cap(l, pn)))

        batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
        try:
            ctx_mgr = (
                DAREMLPWeightContext(parent_adapter, dare_deltas_fp32, gamma_map=gamma_map)
                if gamma_map is not None
                else None
            )
            if ctx_mgr is not None:
                ctx_mgr.__enter__()
            try:
                for idxs in batches:
                    bb = _collate_right_padded_batch(
                        rollouts, idxs, pad_token_id, device, max_position_embeddings
                    )
                    cur_cm[0] = bb["cot_mask"]
                    _ = extract_final_hidden_states_batched_fp32(
                        parent_model, bb["input_ids"], bb["attention_mask"]
                    )
            finally:
                if ctx_mgr is not None:
                    ctx_mgr.__exit__(None, None, None)
        finally:
            for h in handles:
                h.remove()

        ideal_rms = {l: math.sqrt(max(0.0, ideal_sq[l] / max(1, tok_cnt[l]))) for l in range(n_layers)}
        deliv_rms = {l: math.sqrt(max(0.0, deliv_sq[l] / max(1, tok_cnt[l]))) for l in range(n_layers)}
        return x_bufs, ideal_rms, deliv_rms

    def _solve_gammas_from_x(
        x_bufs: Mapping[int, List[torch.Tensor]],
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        gammas: Dict[int, float] = {}
        sols: Dict[int, Dict[str, Any]] = {}
        grid = np.unique(
            np.concatenate([
                np.array([0.0]),
                np.geomspace(1e-4, 0.05, 8),
                np.linspace(0.05, min(1.5, gamma_max), 25),
                np.geomspace(min(1.5, gamma_max), float(gamma_max), 12) if gamma_max > 1.5 else np.array([]),
            ])
        )
        for l in range(n_layers):
            tgt = float(tgt_cal_deliv[l])
            if not x_bufs[l] or tgt <= 0.0:
                gammas[l] = 0.0
                sols[l] = {
                    "scale": 0.0,
                    "achieved": 0.0,
                    "target": tgt,
                    "status": "exact_zero" if tgt <= 0.0 else "no_bracket_in_search",
                    "grid_max_val": 0.0,
                    "dose_infeasible_unresolved": tgt > 0.0,
                }
                continue
            orig_dt = param_dtypes[l]
            x_dt = torch.cat(x_bufs[l], dim=0).to(device=device, dtype=orig_dt)
            pn = getattr(parent_adapter.layers[l], "post_feedforward_layernorm", None)

            wg_s32 = sft_mlp_native_cpu[l]["gate_proj.weight"].to(device=device, dtype=torch.float32)
            wu_s32 = sft_mlp_native_cpu[l]["up_proj.weight"].to(device=device, dtype=torch.float32)
            wd_s32 = sft_mlp_native_cpu[l]["down_proj.weight"].to(device=device, dtype=torch.float32)
            bg_s = sft_mlp_native_cpu[l].get("gate_proj.bias")
            bu_s = sft_mlp_native_cpu[l].get("up_proj.bias")
            bd_s = sft_mlp_native_cpu[l].get("down_proj.bias")
            bg_s32 = bg_s.to(device=device, dtype=torch.float32) if bg_s is not None else None
            bu_s32 = bu_s.to(device=device, dtype=torch.float32) if bu_s is not None else None
            bd_s32 = bd_s.to(device=device, dtype=torch.float32) if bd_s is not None else None

            dw_g = dare_deltas_fp32[l]["gate_proj.weight"].to(device=device, dtype=torch.float32)
            dw_u = dare_deltas_fp32[l]["up_proj.weight"].to(device=device, dtype=torch.float32)
            dw_d = dare_deltas_fp32[l]["down_proj.weight"].to(device=device, dtype=torch.float32)
            dw_bg = dare_deltas_fp32[l].get("gate_proj.bias")
            dw_bu = dare_deltas_fp32[l].get("up_proj.bias")
            dw_bd = dare_deltas_fp32[l].get("down_proj.bias")
            dw_bg32 = dw_bg.to(device=device, dtype=torch.float32) if dw_bg is not None else None
            dw_bu32 = dw_bu.to(device=device, dtype=torch.float32) if dw_bu is not None else None
            dw_bd32 = dw_bd.to(device=device, dtype=torch.float32) if dw_bd is not None else None

            # Reference clean SFT delivered output in exact native dtype
            _, y_sft_deliv = WeightSpaceReplayAuditContext._eval_weights_fp32_and_dtype(
                sft_mlp_native_cpu[l], x_dt, orig_dt
            )
            z_sft_deliv64 = _apply_post_norm_delivered(pn, y_sft_deliv, orig_dt).to(torch.float64)

            if orig_dt == torch.float32:
                # Fast exact FP32 precomputation (identical to deployed when orig_dt == fp32)
                g_s = F.linear(x_dt, wg_s32, bg_s32)
                u_s = F.linear(x_dt, wu_s32, bu_s32)
                dg = F.linear(x_dt, dw_g, dw_bg32)
                du = F.linear(x_dt, dw_u, dw_bu32)

                def _eval_gamma(g_val: float) -> float:
                    a_g = F.silu(g_s + g_val * dg) * (u_s + g_val * du)
                    bd_g = (bd_s32 + g_val * dw_bd32) if (bd_s32 is not None and dw_bd32 is not None) else bd_s32
                    y_g = F.linear(a_g, wd_s32 + g_val * dw_d, bd_g)
                    z_g = _apply_post_norm_delivered(pn, y_g, orig_dt).to(torch.float64)
                    sq = (z_g - z_sft_deliv64).pow(2).sum(dim=-1)
                    return math.sqrt(max(0.0, float(sq.mean().item())))
            else:
                # Exact deployed quantized weight path: Q_orig_dt(W_sft + gamma * dW') -> native MLP -> Post-RMSNorm!
                def _eval_gamma(g_val: float) -> float:
                    wg_q = (wg_s32 + g_val * dw_g).to(dtype=orig_dt)
                    wu_q = (wu_s32 + g_val * dw_u).to(dtype=orig_dt)
                    wd_q = (wd_s32 + g_val * dw_d).to(dtype=orig_dt)
                    bg_q = ((bg_s32 + g_val * dw_bg32).to(dtype=orig_dt) if (bg_s32 is not None and dw_bg32 is not None) else (bg_s32.to(dtype=orig_dt) if bg_s32 is not None else None))
                    bu_q = ((bu_s32 + g_val * dw_bu32).to(dtype=orig_dt) if (bu_s32 is not None and dw_bu32 is not None) else (bu_s32.to(dtype=orig_dt) if bu_s32 is not None else None))
                    bd_q = ((bd_s32 + g_val * dw_bd32).to(dtype=orig_dt) if (bd_s32 is not None and dw_bd32 is not None) else (bd_s32.to(dtype=orig_dt) if bd_s32 is not None else None))
                    a_q = F.silu(F.linear(x_dt, wg_q, bg_q)) * F.linear(x_dt, wu_q, bu_q)
                    y_q = F.linear(a_q, wd_q, bd_q)
                    z_q = _apply_post_norm_delivered(pn, y_q, orig_dt).to(torch.float64)
                    sq = (z_q - z_sft_deliv64).pow(2).sum(dim=-1)
                    return math.sqrt(max(0.0, float(sq.mean().item())))

            sol = solve_scale_nonmonotone(
                _eval_gamma, target=tgt, alpha_max=gamma_max, n_bisect=24, rel_tol=1e-4, dense_grid=grid
            )
            infeas = sol["status"] == "no_bracket_in_search"
            sol["dose_infeasible_unresolved"] = bool(infeas)
            sol["max_achievable_ratio_on_grid"] = float(sol["grid_max_val"] / max(tgt, 1e-30))
            gammas[l] = float(sol["scale"])
            sols[l] = sol
            del x_dt, y_sft_deliv, z_sft_deliv64
        return gammas, sols

    # Iter 0: open-loop x on clean parent
    x0, _, _ = _capture_live_x_and_writes(dev_cal_rollouts, gamma_map=None, capture_x=True)
    cur_gammas, cur_sols = _solve_gammas_from_x(x0)

    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_gammas = dict(cur_gammas)
    best_sols = copy.deepcopy(cur_sols)
    best_iter = 1

    for it in range(1, max(1, int(max_coupled_iters)) + 1):
        x_it, _, ach_deliv = _capture_live_x_and_writes(
            dev_cal_rollouts, gamma_map=cur_gammas, capture_x=(it < max_coupled_iters)
        )
        pl_ratios = [
            float(ach_deliv[l]) / max(float(tgt_cal_deliv[l]), 1e-30)
            for l in range(n_layers)
        ]
        tgt_macro = float(np.mean([float(tgt_cal_deliv[l]) for l in range(n_layers)]))
        ach_macro = float(np.mean([float(ach_deliv[l]) for l in range(n_layers)]))
        macro_ratio = ach_macro / max(tgt_macro, 1e-30)
        macro_err = abs(macro_ratio - 1.0)
        pl_max_err = max(abs(r - 1.0) for r in pl_ratios)
        score = macro_err + 0.5 * pl_max_err
        infeas_it = [l for l in range(n_layers) if cur_sols[l]["dose_infeasible_unresolved"]]

        history.append({
            "iter": int(it),
            "dev_cal_macro_ratio": float(macro_ratio),
            "dev_cal_per_layer_ratio_minmax": [float(min(pl_ratios)), float(max(pl_ratios))],
            "mean_gamma": float(np.mean(list(cur_gammas.values()))),
            "n_infeasible_layers": len(infeas_it),
            "score": float(score),
        })

        if score < best_score:
            best_score = score
            best_gammas = dict(cur_gammas)
            best_sols = copy.deepcopy(cur_sols)
            best_iter = int(it)

        if macro_err <= tol_ratio and pl_max_err <= 0.01:
            break
        if it == max_coupled_iters:
            break

        cur_gammas, cur_sols = _solve_gammas_from_x(x_it)

    # Held-out validation on dev_val
    _, val_ideal, val_deliv = _capture_live_x_and_writes(
        dev_val_rollouts, gamma_map=best_gammas, capture_x=False
    )
    infeasible_layers = [l for l in range(n_layers) if best_sols[l]["dose_infeasible_unresolved"]]
    val_report = _evaluate_heldout_write_validation(val_ideal, target_val_per_layer, infeasible_layers)
    val_report_deliv = _evaluate_heldout_write_validation(
        val_deliv, tgt_val_deliv, infeasible_layers
    )

    per_layer_records = {
        str(l): {
            "gamma": float(best_gammas[l]),
            "solver_status": str(best_sols[l]["status"]),
            "dose_infeasible_unresolved": bool(best_sols[l]["dose_infeasible_unresolved"]),
            "max_achievable_ratio_on_grid": float(best_sols[l].get("max_achievable_ratio_on_grid", 0.0)),
            "dev_val_ideal_ratio": val_report["per_layer_ratios"][str(l)],
            "dev_val_delivered_ratio": val_report_deliv["per_layer_ratios"][str(l)],
        }
        for l in range(n_layers)
    }

    return {
        "arm_kind": "dare_weight_7.8_wmatch",
        "per_layer_gammas": {str(l): float(best_gammas[l]) for l in range(n_layers)},
        "per_layer_records": per_layer_records,
        "dose_infeasible_unresolved": bool(val_report_deliv["dose_infeasible_unresolved"]),
        "n_infeasible_layers": len(infeasible_layers),
        "infeasible_layers": infeasible_layers,
        "best_iter": int(best_iter),
        "coupled_history": history,
        "dev_val_ideal_fp32": val_report,
        "dev_val_delivered_bf16": val_report_deliv,
        "write_match_valid": bool(val_report_deliv["write_match_valid"]),
        "write_match_authoritative_basis": "deployed_quantized_bf16_vs_actual_full_mlp_weight_swap",
    }


# ---------------------------------------------------------------------------
# 7. Prospective `dev` Screening & Repetition-Loop Detector
# ---------------------------------------------------------------------------

def detect_repetition_loop(
    token_ids: Sequence[int],
    *,
    ngram_size: int = 16,
    min_ngram_repeats: int = 4,
    max_tail_period: int = 32,
    min_tail_cycles: int = 3,
) -> bool:
    """Deterministic repetition-loop detector on generated token IDs.

    Returns True if EITHER:
      (a) any `ngram_size`-gram occurs `>= min_ngram_repeats` times, OR
      (b) the trailing tokens end in a periodic cycle of period `p in [1..max_tail_period]`
          repeated `>= min_tail_cycles` consecutive times (with total cycle length >= 12).
    """
    seq = [int(t) for t in token_ids]
    n = len(seq)
    if n >= ngram_size * min_ngram_repeats:
        counts: Dict[Tuple[int, ...], int] = {}
        for i in range(n - ngram_size + 1):
            ng = tuple(seq[i : i + ngram_size])
            c = counts.get(ng, 0) + 1
            if c >= min_ngram_repeats:
                return True
            counts[ng] = c

    for p in range(1, min(max_tail_period, n // max(1, min_tail_cycles)) + 1):
        span = p * min_tail_cycles
        if span < 12 or span > n:
            continue
        pat = seq[n - p :]
        ok = True
        for k in range(2, min_tail_cycles + 1):
            if seq[n - k * p : n - (k - 1) * p] != pat:
                ok = False
                break
        if ok:
            return True
    return False


@torch.inference_mode()
def evaluate_dual_kl_on_rollouts_fp64(
    arm_model: nn.Module,
    donor_lm_head: nn.Module,
    sft_lm_head: nn.Module,
    donor_h_pred_cpu: Sequence[torch.Tensor],
    sft_h_pred_cpu: Sequence[torch.Tensor],
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    hook_ctx: Optional[UnifiedV7HookContext] = None,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
    lm_head_chunk_size: int = 128,
) -> Dict[str, Any]:
    """Compute exact FP64 `KL(p_donor || p_arm)` AND `KL(p_sft || p_arm)` on identical frozen tokens."""
    n_seq = len(rollouts)
    kl_d_per_seq: List[float] = [0.0] * n_seq
    kl_s_per_seq: List[float] = [0.0] * n_seq
    ntok_per_seq: List[int] = [0] * n_seq

    batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    for idxs in batches:
        bb = _collate_right_padded_batch(rollouts, idxs, pad_token_id, device, max_position_embeddings)
        if hook_ctx is not None:
            hook_ctx.set_batch_context(
                bb["problem_ids"], valid_mask=bb["valid_mask"], cot_mask=bb["cot_mask"]
            )
        h_all = extract_final_hidden_states_batched_fp32(
            arm_model, bb["input_ids"], bb["attention_mask"]
        )
        for b_pos, seq_idx in enumerate(idxs):
            pl, gl = bb["p_lens"][b_pos], bb["g_lens"][b_pos]
            h_arm = h_all[b_pos, pl - 1 : pl + gl - 1, :]
            kd_sum, _, ntok_d = chunked_lm_head_kl_fp64(
                donor_h_pred_cpu[seq_idx], h_arm, donor_lm_head, arm_model.lm_head,
                chunk_size=lm_head_chunk_size,
            )
            ks_sum, _, ntok_s = chunked_lm_head_kl_fp64(
                sft_h_pred_cpu[seq_idx], h_arm, sft_lm_head, arm_model.lm_head,
                chunk_size=lm_head_chunk_size,
            )
            assert ntok_d == gl and ntok_s == gl
            kl_d_per_seq[seq_idx] = float(kd_sum / max(1, gl))
            kl_s_per_seq[seq_idx] = float(ks_sum / max(1, gl))
            ntok_per_seq[seq_idx] = int(gl)
        del h_all

    return {
        "n_sequences": int(n_seq),
        "total_tokens": int(sum(ntok_per_seq)),
        "kl_donor_to_arm_macro": float(np.mean(kl_d_per_seq)),
        "kl_sft_to_arm_macro": float(np.mean(kl_s_per_seq)),
        "kl_donor_to_arm_per_seq": kl_d_per_seq,
        "kl_sft_to_arm_per_seq": kl_s_per_seq,
        "support_definition": "frozen_dev_donor_rollout_completion_predicting_tokens_[p-1:p+g-1]",
    }


def evaluate_dev_collapse_screen(
    dev_records: Sequence[Mapping[str, Any]],
    kl_donor_to_arm_dev: float,
    kl_donor_to_sft_dev: float,
    *,
    cap_hit_screen_threshold: float = CAP_HIT_COLLAPSE_SCREEN_DEV,
    rep_loop_screen_threshold: float = REPETITION_LOOP_COLLAPSE_SCREEN_DEV,
    kl_ratio_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Prospective collapse screen strictly on disjoint `dev` (`n=32`, `[1287:1319]`).

    Explicitly reconciles V6's 3% behavioral validity cap-hit gate vs 15% dev catastrophic-collapse
    screen (Claude P1 #16) and never uses `dev` accuracy as a selection cutoff (SE ~ 9 pp on n=32).
    """
    n = max(1, len(dev_records))
    n_cap = sum(int(bool(r.get("hit_cap", False))) for r in dev_records)
    n_rep = sum(int(detect_repetition_loop(r.get("generated_token_ids", []))) for r in dev_records)
    cap_rate = float(n_cap / n)
    rep_rate = float(n_rep / n)
    kl_ratio = float(kl_donor_to_arm_dev / max(kl_donor_to_sft_dev, 1e-30))

    reasons: List[str] = []
    if cap_rate > cap_hit_screen_threshold:
        reasons.append(f"cap_hit_rate={cap_rate:.3f} > {cap_hit_screen_threshold:.2f}")
    if rep_rate > rep_loop_screen_threshold:
        reasons.append(f"repetition_loop_rate={rep_rate:.3f} > {rep_loop_screen_threshold:.2f}")
    if kl_donor_to_sft_dev > 1e-12 and kl_ratio > kl_ratio_threshold:
        reasons.append(
            f"KL_dev(donor||arm)={kl_donor_to_arm_dev:.4f} > {kl_ratio_threshold:.1f}x KL_dev(donor||sft)={kl_donor_to_sft_dev:.4f}"
        )

    return {
        "n_dev": int(len(dev_records)),
        "cap_hit_rate": cap_rate,
        "n_hit_cap": int(n_cap),
        "repetition_loop_rate": rep_rate,
        "n_repetition_loop": int(n_rep),
        "kl_donor_to_arm_dev": float(kl_donor_to_arm_dev),
        "kl_donor_to_sft_dev": float(kl_donor_to_sft_dev),
        "kl_ratio_vs_sft": kl_ratio,
        "catastrophic_collapse_flagged": bool(len(reasons) > 0),
        "collapse_reasons": reasons,
        "threshold_reconciliation": {
            "v6_n1287_behavioral_validity_cap_hit_max": float(CAP_HIT_VALIDITY_THRESHOLD_V6),
            "v7_dev32_catastrophic_collapse_cap_hit_max": float(cap_hit_screen_threshold),
            "v7_dev32_repetition_loop_max": float(rep_loop_screen_threshold),
            "v7_dev32_kl_ratio_max": float(kl_ratio_threshold),
            "note": (
                "V6's 3% cap_hit limit is the n=1,287 behavioral validity gate for normalized recovery; "
                "V7's 15% cap_hit limit on n_dev=32 (5/32 items) is solely a catastrophic-collapse "
                "routing screen to avoid wasting full n=1,287 compute on degenerate blowups."
            ),
        },
        "dev_pass_at_1_descriptive_only_note": (
            "n=32 accuracy has ~9 pp standard error and is NEVER used as a gating/selection cutoff."
        ),
    }


# ---------------------------------------------------------------------------
# 8. Stage C0 Parity Gate (Bit-Exact n=64 First-Batch Match vs Saved V6 Shard)
# ---------------------------------------------------------------------------

def _evaluate_c0_parity_status(
    *,
    n_check: int,
    n_prompt_diffs: int,
    n_gen_diffs: int,
    parsed_acc_diff: int,
    device_type: str,
    smoke_prefix_mode: bool,
    allow_cross_gpu_bf16_parity: bool = False,
    device_name: Optional[str] = None,
    v6_recorded_gpu_substr: str = V6_RECORDED_GPU_NAME_SUBSTR,
) -> Tuple[bool, str]:
    """Evaluate Stage C0 parity gate status.

    Enforces locked `0/64` bit-exact parity by default (`allow_cross_gpu_bf16_parity=False`).
    Relaxes to `>= 95%` exact sequence match AND `<= 1` parsed-accuracy diff ONLY when:
      1. `allow_cross_gpu_bf16_parity=True` (explicit `--allow-cross-gpu-parity` opt-in), AND
      2. `device_type == "cuda"` and not `smoke_prefix_mode`, AND
      3. `device_name` is non-empty and genuinely differs from V6's recorded `RTX PRO 6000`.
    """
    if n_prompt_diffs != 0:
        return False, "prompt_tokenization_mismatch"
    if n_gen_diffs == 0:
        return True, "smoke_prefix_bit_exact" if smoke_prefix_mode else "bit_exact_0_of_n"
    if not allow_cross_gpu_bf16_parity:
        return False, "token_parity_failed"
    if device_type != "cuda" or smoke_prefix_mode:
        return False, "token_parity_failed"
    dev_str = str(device_name or "").strip()
    if not dev_str:
        return False, "unknown_gpu_requires_bit_exact_0_of_n"
    if v6_recorded_gpu_substr.lower() in dev_str.lower():
        return False, "same_gpu_requires_bit_exact_0_of_n"
    exact_seq_match_rate = float((n_check - n_gen_diffs) / max(1, n_check))
    if exact_seq_match_rate >= 0.95 and abs(int(parsed_acc_diff)) <= 1:
        return True, "cross_gpu_bf16_parity_pass"
    return False, "token_parity_failed"


@torch.inference_mode()
def run_stage_c0_parity_gate(
    sft_model: nn.Module,
    donor_model: nn.Module,
    tokenizer: Any,
    pass_problems: Sequence[Dict[str, Any]],
    v6_full_mlp_shard_path: Union[str, Path],
    device: torch.device,
    *,
    n_parity: int = PARITY_GATE_N,
    decode_bs: int = DEFAULT_DECODE_BS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    eos_token_ids: Sequence[int] = OLMO2_EOS_TOKEN_IDS,
    pad_token_id: int = OLMO2_PAD_TOKEN_ID,
    smoke_prefix_mode: bool = False,
    allow_cross_gpu_bf16_parity: bool = False,
) -> Dict[str, Any]:
    """Replay full first batch (`n=64`, indices `0..63`) under `full_mlp_weight_swap` vs V6 shard.

    Enforces locked exact `0/64` token parity by default (`allow_cross_gpu_bf16_parity=False`).
    Only when explicitly opted in via `--allow-cross-gpu-parity` AND running on a CUDA GPU whose
    detected device name differs from V6's recorded `RTX PRO 6000` does it accept
    `cross_gpu_bf16_parity_pass` (`>= 95%` exact sequence match AND `<= 1` parsed-accuracy diff).
    In `--smoke` mode (`smoke_prefix_mode=True`), compares exact `max_new_tokens` prefix parity.
    """
    shard_p = Path(v6_full_mlp_shard_path)
    if not shard_p.exists():
        raise FileNotFoundError(f"V6 full_mlp_weight_swap shard not found: {shard_p}")
    v6_payload = json.loads(shard_p.read_text(encoding="utf-8"))
    v6_recs = v6_payload["result"]["records"]

    n_check = min(int(n_parity), len(pass_problems), len(v6_recs))
    assert n_check > 0, "Empty parity check set"
    probs_c0 = list(pass_problems[:n_check])
    ref_recs = list(v6_recs[:n_check])
    prompts_c0 = [render_tulu3_chat_prompt(tokenizer, p["question"]) for p in probs_c0]

    sft_ad = MLPAdapter.from_model(sft_model)
    part = partition_model_state_dict_with_ties(sft_model, sft_ad)

    with TiedAwareStateDictSwapContext(
        sft_model, donor_model, part["mlp_keys"],
        verify_partition_untouched=part["non_mlp_keys"],
        verify_restore=True,
    ):
        replayed = evaluate_gsm8k_greedy_checkpointed(
            sft_model, tokenizer, probs_c0, prompts_c0, device,
            arm_name="c0_parity_full_mlp_weight_swap",
            max_new_tokens=max_new_tokens,
            decode_bs=decode_bs,
            eos_token_ids=eos_token_ids,
            pad_token_id=pad_token_id,
        )

    got_recs = replayed["records"]
    n_prompt_diffs = 0
    n_gen_diffs = 0
    n_correct_got = 0
    n_correct_ref = 0
    diff_examples: List[Dict[str, Any]] = []

    for i, (got, ref) in enumerate(zip(got_recs, ref_recs)):
        assert str(got["problem_id"]) == str(ref["problem_id"]), (
            f"C0 problem_id order mismatch at idx {i}: {got['problem_id']} vs {ref['problem_id']}"
        )
        p_ok = list(got["prompt_token_ids"]) == list(ref["prompt_token_ids"])
        g_got = list(got["generated_token_ids"])
        g_ref = list(ref["generated_token_ids"])
        if smoke_prefix_mode:
            g_ref_cmp = g_ref[: min(len(g_ref), int(max_new_tokens))]
            g_ok = g_got == g_ref_cmp
        else:
            g_ref_cmp = g_ref
            g_ok = g_got == g_ref_cmp

        gold = ref["gold"]
        p_got = parse_gsm8k_4tier(got.get("raw_text", ""))["tier2_inline_primary"]["pred"]
        p_ref = parse_gsm8k_4tier(ref.get("raw_text", ""))["tier2_inline_primary"]["pred"]
        if p_got is not None and is_numeric_equal(p_got, gold):
            n_correct_got += 1
        if p_ref is not None and is_numeric_equal(p_ref, gold):
            n_correct_ref += 1

        if not p_ok:
            n_prompt_diffs += 1
        if not g_ok:
            n_gen_diffs += 1
            first_diff = next(
                (k for k in range(min(len(g_got), len(g_ref_cmp))) if g_got[k] != g_ref_cmp[k]),
                min(len(g_got), len(g_ref_cmp)),
            )
            diff_examples.append({
                "idx": i,
                "problem_id": str(got["problem_id"]),
                "len_got": len(g_got),
                "len_ref": len(g_ref_cmp),
                "first_diff_pos": int(first_diff),
                "got_tok": g_got[first_diff] if first_diff < len(g_got) else None,
                "ref_tok": g_ref_cmp[first_diff] if first_diff < len(g_ref_cmp) else None,
            })

    parsed_acc_diff = abs(n_correct_got - n_correct_ref)
    exact_seq_match_rate = float((n_check - n_gen_diffs) / max(1, n_check))
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda" and torch.cuda.is_available()
        else str(device)
    )
    passed, parity_mode = _evaluate_c0_parity_status(
        n_check=n_check,
        n_prompt_diffs=n_prompt_diffs,
        n_gen_diffs=n_gen_diffs,
        parsed_acc_diff=parsed_acc_diff,
        device_type=device.type,
        smoke_prefix_mode=smoke_prefix_mode,
        allow_cross_gpu_bf16_parity=allow_cross_gpu_bf16_parity,
        device_name=gpu_name,
    )
    report = {
        "stage": "c0_parity",
        "v6_reference_shard": str(shard_p),
        "v6_recorded_gpu": V6_RECORDED_GPU_NAME_SUBSTR,
        "device_name": gpu_name,
        "allow_cross_gpu_bf16_parity": bool(allow_cross_gpu_bf16_parity),
        "smoke_prefix_mode": bool(smoke_prefix_mode),
        "max_new_tokens": int(max_new_tokens),
        "n_checked": int(n_check),
        "decode_bs": int(decode_bs),
        "n_prompt_diffs": int(n_prompt_diffs),
        "n_gen_diffs": int(n_gen_diffs),
        "exact_seq_match_rate": exact_seq_match_rate,
        "n_correct_got_tier2": int(n_correct_got),
        "n_correct_ref_tier2": int(n_correct_ref),
        "parsed_acc_diff_tier2": int(parsed_acc_diff),
        "parity_mode": parity_mode,
        "passed": bool(passed),
        "diff_examples": diff_examples[:10],
    }
    if not report["passed"]:
        raise AssertionError(
            f"Stage C0 Parity Gate FAILED ({n_gen_diffs}/{n_check} gen diffs, "
            f"{n_prompt_diffs}/{n_check} prompt diffs, acc_diff={parsed_acc_diff}, "
            f"mode={parity_mode}): {json.dumps(diff_examples[:5])}"
        )
    return report


# ---------------------------------------------------------------------------
# 9. Replay Fidelity Gate (Pre-C2, Production use_cache=True) & On-Policy Audit
# ---------------------------------------------------------------------------

def _default_replay_fidelity_tolerances(model: nn.Module) -> Dict[str, float]:
    """Return dtype-aware Replay Fidelity Gate tolerances (calibrated for BF16 vs strict FP32)."""
    try:
        dt = next(model.parameters()).dtype
    except StopIteration:
        dt = torch.float32
    if dt in (torch.bfloat16, torch.float16):
        return {
            "norm_rel_tol": 2e-2,
            "mask_jaccard_min": 0.99,
            "logit_max_abs_tol": 0.50,
            "top1_agreement_min": 0.995,
            "dtype": str(dt),
        }
    return {
        "norm_rel_tol": 1e-2,
        "mask_jaccard_min": 0.999,
        "logit_max_abs_tol": 5e-2,
        "top1_agreement_min": 1.0,
        "dtype": str(dt),
    }


@torch.inference_mode()
def run_replay_fidelity_gate(
    model: nn.Module,
    prompt_id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
    eos_token_ids: Sequence[int],
    device: torch.device,
    *,
    hook_ctx_factory: Optional[Callable[[], UnifiedV7HookContext]] = None,
    weight_audit_factory: Optional[Callable[[], WeightSpaceReplayAuditContext]] = None,
    max_new_tokens: int = 64,
    norm_rel_tol: Optional[float] = None,
    mask_jaccard_min: Optional[float] = None,
    logit_max_abs_tol: Optional[float] = None,
    top1_agreement_min: Optional[float] = None,
    label: str = "replay_fidelity_gate",
    measure_identity_baseline: bool = True,
    inject_position_shift_for_test: int = 0,
    inject_mask_flip_for_test: bool = False,
) -> Dict[str, Any]:
    """Gate REAL production left-padded `model.generate(..., use_cache=True)` + `decode_mode=True`
    against single-pass right-padded teacher-forced prefill replay.

    Fixes Codex Gate 1 P0 #5 & Neon P0-2:
      - Tests the ACTUAL production batched left-padded KV-cached `model.generate(use_cache=True)`
        path with `decode_mode=True` (NOT `bs=1` `use_cache=False` recomputation!).
      - Uses realistic dtype-aware tolerances (BF16: `norm_rel_tol=2e-2`, `mask_jaccard_min=0.99`,
        `logit_max_abs_tol=0.50`, `top1_agreement_min=0.995`; FP32: strict `1e-2 / 0.999 / 0.05 / 1.0`).
      - Measures and logs a clean no-hook identity baseline pair alongside the hooked gate.
      - Fails loudly (`AssertionError`) on ANY violation!
    """
    n_prompts = len(prompt_id_lists)
    assert n_prompts > 0, "Need at least 1 prompt for replay fidelity gate"
    defaults = _default_replay_fidelity_tolerances(model)
    norm_tol = float(defaults["norm_rel_tol"] if norm_rel_tol is None else norm_rel_tol)
    jacc_min = float(defaults["mask_jaccard_min"] if mask_jaccard_min is None else mask_jaccard_min)
    logit_tol = float(defaults["logit_max_abs_tol"] if logit_max_abs_tol is None else logit_max_abs_tol)
    top1_min = float(defaults["top1_agreement_min"] if top1_agreement_min is None else top1_agreement_min)

    eos_list = [int(t) for t in eos_token_ids]
    n_layers = MLPAdapter.from_model(model).n_layers
    max_pos = int(
        getattr(getattr(model, "config", None), "max_position_embeddings", OLMO2_MAX_POSITION_EMBEDDINGS)
    )

    p_id_clean = [[int(t) for t in p] for p in prompt_id_lists]
    assert all(len(p) >= 1 for p in p_id_clean), "All prompts must be non-empty"
    max_p = max(len(p) for p in p_id_clean)

    # Build production left-padded batch identical to evaluate_gsm8k_greedy_checkpointed
    input_ids_lp = torch.full((n_prompts, max_p), int(pad_token_id), dtype=torch.long, device=device)
    attn_mask_lp = torch.zeros((n_prompts, max_p), dtype=torch.long, device=device)
    for b, p_ids in enumerate(p_id_clean):
        L = len(p_ids)
        input_ids_lp[b, max_p - L :] = torch.tensor(p_ids, dtype=torch.long, device=device)
        attn_mask_lp[b, max_p - L :] = 1

    def _run_pair(
        use_hook: bool,
        pos_shift: int,
        flip_mask: bool,
    ) -> Dict[str, Any]:
        # 1. Production left-padded batched model.generate(..., use_cache=True)
        ar_step_logits: List[torch.Tensor] = []
        lm_hook = model.lm_head.register_forward_hook(
            lambda _m, _i, out: ar_step_logits.append(out[:, -1, :].to(torch.float32).detach().cpu())
        )
        ctx_ar = None
        if use_hook:
            if hook_ctx_factory is not None:
                ctx_ar = hook_ctx_factory()
                ctx_ar.decode_mode = True
                ctx_ar.log_writes = False
                ctx_ar.collect_6scalars = False
                ctx_ar.collect_distributions = False
                ctx_ar.collect_cosine = False
                ctx_ar.capture_trace = True
            elif weight_audit_factory is not None:
                ctx_ar = weight_audit_factory()
                ctx_ar.capture_trace = True

        try:
            with UseCacheOverrideContext(model, use_cache=True):
                if ctx_ar is not None:
                    ctx_ar.__enter__()
                try:
                    gen_out = model.generate(
                        input_ids=input_ids_lp,
                        attention_mask=attn_mask_lp,
                        max_new_tokens=int(max_new_tokens),
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=eos_list,
                        pad_token_id=int(pad_token_id),
                    )
                    ar_trace = ctx_ar.get_trace() if ctx_ar is not None else None
                finally:
                    if ctx_ar is not None:
                        ctx_ar.__exit__(None, None, None)
        finally:
            lm_hook.remove()

        # Truncate each sequence at first EOS (matching production evaluate_gsm8k_greedy_checkpointed)
        records_pf: List[Dict[str, Any]] = []
        for b, p_ids in enumerate(p_id_clean):
            raw_gen = [int(t) for t in gen_out[b, max_p:].tolist()]
            gen_ids, _, _, _ = truncate_at_first_eos(
                raw_gen, eos_token_ids=eos_list, max_new_tokens=int(max_new_tokens)
            )
            assert len(gen_ids) >= 1, f"Empty generation at prompt {b}"
            records_pf.append({
                "problem_id": f"gate_{b}",
                "prompt_token_ids": p_ids,
                "generated_token_ids": gen_ids,
            })

        # 2. Single-pass right-padded teacher-forced prefill replay over (prompt + gen_ids)
        bb = _collate_right_padded_batch(
            records_pf, list(range(n_prompts)), int(pad_token_id), device, max_pos
        )
        ctx_pf = None
        if use_hook:
            if hook_ctx_factory is not None:
                ctx_pf = hook_ctx_factory()
                ctx_pf.decode_mode = False
                ctx_pf.capture_trace = True
            elif weight_audit_factory is not None:
                ctx_pf = weight_audit_factory()
                ctx_pf.capture_trace = True

        if ctx_pf is not None:
            ctx_pf.__enter__()
            if isinstance(ctx_pf, UnifiedV7HookContext):
                ctx_pf.set_batch_context(
                    bb["problem_ids"], valid_mask=bb["valid_mask"], cot_mask=bb["cot_mask"]
                )
            else:
                ctx_pf.set_batch_context(bb["problem_ids"], cot_mask=bb["cot_mask"])
        try:
            h_pf = extract_final_hidden_states_batched_fp32(
                model, bb["input_ids"], bb["attention_mask"]
            )
            pf_trace = ctx_pf.get_trace() if ctx_pf is not None else None
        finally:
            if ctx_pf is not None:
                ctx_pf.__exit__(None, None, None)

        # 3. Compare step-by-step across all sequences and layers
        max_norm_rel_err = 0.0
        min_mask_jaccard = 1.0
        jaccard_vals: List[float] = []
        max_logit_abs_diff = 0.0
        n_top1_matches = 0
        n_total_steps = 0

        for b in range(n_prompts):
            p_len = bb["p_lens"][b]
            g_len = bb["g_lens"][b]
            seq_len = p_len + g_len
            s0 = p_len - 1 + int(pos_shift)
            s1 = p_len + g_len - 1 + int(pos_shift)
            if s0 < 0 or s1 > seq_len or (s1 - s0) != g_len:
                raise AssertionError(
                    f"Replay fidelity gate [{label}] position alignment invalid: "
                    f"[{s0}:{s1}] for seq_len={seq_len}, g={g_len}"
                )

            assert len(ar_step_logits) >= g_len, (
                f"Captured {len(ar_step_logits)} decode steps < g_len={g_len}"
            )
            ar_logits_b = torch.stack([ar_step_logits[t][b] for t in range(g_len)], dim=0)
            pf_logits_b = model.lm_head(
                h_pf[b, s0:s1, :].to(model.lm_head.weight.dtype)
            ).to(torch.float32).cpu()

            l_diff = float((ar_logits_b - pf_logits_b).abs().max().item())
            max_logit_abs_diff = max(max_logit_abs_diff, l_diff)

            ar_top1 = torch.argmax(ar_logits_b, dim=-1)
            pf_top1 = torch.argmax(pf_logits_b, dim=-1)
            n_top1_matches += int((ar_top1 == pf_top1).sum().item())
            n_total_steps += g_len

            if ar_trace is not None and pf_trace is not None:
                for l in range(n_layers):
                    pf_norms_l = pf_trace["norms"][l][0][b, s0:s1].numpy()
                    # ar_trace["norms"][l][t] is shape [B] when decode_mode=True or [B, T] otherwise
                    ar_norms_steps = []
                    for t in range(g_len):
                        tn = ar_trace["norms"][l][t]
                        ar_norms_steps.append(float(tn[b].item() if tn.ndim == 1 else tn[b, -1].item()))
                    ar_norms_l = np.asarray(ar_norms_steps, dtype=np.float64)
                    denom = np.maximum(np.abs(ar_norms_l), 1e-8)
                    rel = float(np.max(np.abs(pf_norms_l - ar_norms_l) / denom))
                    max_norm_rel_err = max(max_norm_rel_err, rel)

                    if "masks" in pf_trace and pf_trace["masks"][l] and "masks" in ar_trace and ar_trace["masks"][l]:
                        pf_m_l = pf_trace["masks"][l][0][b, s0:s1].clone()
                        if flip_mask:
                            pf_m_l = ~pf_m_l
                        ar_m_steps = []
                        for t in range(g_len):
                            tm = ar_trace["masks"][l][t]
                            ar_m_steps.append(tm[b] if tm.ndim == 2 else tm[b, -1])
                        ar_m_l = torch.stack(ar_m_steps, dim=0)
                        inter = int((pf_m_l & ar_m_l).sum().item())
                        union = int((pf_m_l | ar_m_l).sum().item())
                        jacc = float(inter / union) if union > 0 else 1.0
                        min_mask_jaccard = min(min_mask_jaccard, jacc)
                        jaccard_vals.append(jacc)

        return {
            "n_prompts": int(n_prompts),
            "n_total_steps": int(n_total_steps),
            "max_layer_norm_rel_err": float(max_norm_rel_err),
            "min_live_mask_jaccard": float(min_mask_jaccard),
            "mean_live_mask_jaccard": float(np.mean(jaccard_vals)) if jaccard_vals else 1.0,
            "max_logit_abs_diff": float(max_logit_abs_diff),
            "top1_agreement": float(n_top1_matches / max(1, n_total_steps)),
        }

    identity_baseline = None
    if (
        measure_identity_baseline
        and (hook_ctx_factory is not None or weight_audit_factory is not None)
        and inject_position_shift_for_test == 0
        and not inject_mask_flip_for_test
    ):
        identity_baseline = _run_pair(use_hook=False, pos_shift=0, flip_mask=False)

    stats = _run_pair(
        use_hook=(hook_ctx_factory is not None or weight_audit_factory is not None),
        pos_shift=inject_position_shift_for_test,
        flip_mask=inject_mask_flip_for_test,
    )

    passed = (
        math.isfinite(stats["max_layer_norm_rel_err"])
        and (stats["max_layer_norm_rel_err"] < norm_tol)
        and (stats["min_live_mask_jaccard"] >= jacc_min)
        and math.isfinite(stats["max_logit_abs_diff"])
        and (stats["max_logit_abs_diff"] < logit_tol)
        and (stats["top1_agreement"] >= top1_min)
    )
    report = {
        "label": label,
        "dtype": defaults["dtype"],
        "production_cached_generate_verified": True,
        "decode_mode_tested": True,
        "max_new_tokens": int(max_new_tokens),
        "n_prompts": stats["n_prompts"],
        "n_total_steps": stats["n_total_steps"],
        "max_layer_norm_rel_err": stats["max_layer_norm_rel_err"],
        "norm_rel_tol": norm_tol,
        "min_live_mask_jaccard": stats["min_live_mask_jaccard"],
        "mean_live_mask_jaccard": stats["mean_live_mask_jaccard"],
        "mask_jaccard_min": jacc_min,
        "max_logit_abs_diff": stats["max_logit_abs_diff"],
        "logit_max_abs_tol": logit_tol,
        "top1_agreement": stats["top1_agreement"],
        "top1_agreement_min": top1_min,
        "identity_baseline": identity_baseline,
        "passed": bool(passed),
    }
    if not passed:
        raise AssertionError(f"Replay Fidelity Gate FAILED [{label}]: {json.dumps(report)}")
    return report


@torch.inference_mode()
def audit_arm_on_policy_replay(
    model: nn.Module,
    records: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    hook_ctx: Optional[UnifiedV7HookContext] = None,
    weight_audit_ctx: Optional[WeightSpaceReplayAuditContext] = None,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Single-pass prefill replay over `(prompt + arm_gen)` strictly on `[p-1 : p+g-1]`.

    Excludes prompt prefix `[0 : p-1]` AND post-EOS padding `[p+g :]`.
    """
    if (hook_ctx is None) == (weight_audit_ctx is None):
        raise ValueError("Provide exactly one of hook_ctx or weight_audit_ctx")

    batches = pack_right_padded_batches(records, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    active_ctx = hook_ctx if hook_ctx is not None else weight_audit_ctx
    assert active_ctx is not None

    t0 = time.time()
    with active_ctx:
        for idxs in batches:
            bb = _collate_right_padded_batch(
                records, idxs, pad_token_id, device, max_position_embeddings
            )
            # Hard assertion: cot_mask covers strictly [pl-1 : pl+gl-1] (exact length gl)
            for b_pos in range(len(idxs)):
                pl, gl = bb["p_lens"][b_pos], bb["g_lens"][b_pos]
                assert int(bb["cot_mask"][b_pos].sum().item()) == gl
                assert not bool(bb["cot_mask"][b_pos, : max(0, pl - 1)].any().item())
                assert not bool(bb["cot_mask"][b_pos, pl + gl - 1 :].any().item())

            if isinstance(active_ctx, UnifiedV7HookContext):
                active_ctx.set_batch_context(
                    bb["problem_ids"], valid_mask=bb["valid_mask"], cot_mask=bb["cot_mask"]
                )
            else:
                active_ctx.set_batch_context(bb["problem_ids"], cot_mask=bb["cot_mask"])
            _ = extract_final_hidden_states_batched_fp32(
                model, bb["input_ids"], bb["attention_mask"]
            )
        summary = active_ctx.get_summary()

    summary["n_problems_audited"] = int(len(records))
    summary["elapsed_sec"] = float(time.time() - t0)
    summary["position_slice_verified"] = "[p-1 : p+g-1] (excludes prompt prefix and post-EOS pads)"
    return summary


# ---------------------------------------------------------------------------
# 10. Pre-Registered 4-Tier Parser, Holm-Bonferroni & Decision Matrix (Stage C4)
# ---------------------------------------------------------------------------

# Exact regex from `audit_exp2_stage2a_parser.py` for 100% Tier-2 parity
_INLINE_ANSWER_RE = re.compile(r"(?i)Answer:\s*\$?(-?[\d,]+(?:\.\d+)?)")
_TIER3_PHRASE_RE = re.compile(
    r"(?i)(?:final\s+answer\s*(?:is|:)\s*|the\s+answer\s+is\s*|\*{1,2}answer:?\*{1,2}\s*:?\s*)\$?(-?[\d,]+(?:\.\d+)?)"
)
_LAST_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![A-Za-z0-9_.])")


def _extract_inline_answer_v6(text: str) -> Optional[float]:
    matches = _INLINE_ANSWER_RE.findall(text or "")
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except Exception:
        return None


def parse_gsm8k_4tier(raw_text: str) -> Dict[str, Any]:
    """Pre-registered 4-tier GSM8K parser matching `v6_common` & `audit_exp2_stage2a_parser`.

    Tiers:
      - `tier1_strict_anchored`: exact `v6_common.parse_gsm8k_completion` strict result
        (line-start `^Answer:`, `\boxed{}`, `####`). Bit-exact with V6 Stage 2A `strict`.
      - `tier2_inline_primary`: `tier1_strict_anchored`, falling back when unparsed to inline
        `Answer: <num>` (exact `audit_exp2_stage2a_parser._extract_inline_answer` parity).
      - `tier3_boxed_hash_inline`: `tier2_inline_primary`, falling back when unparsed to
        markdown `**Answer:**` / `Final Answer is` / `The answer is <num>` anchored phrases.
      - `tier4_last_number_sensitivity`: `tier3_boxed_hash_inline`, falling back when unparsed
        to the last standalone number in text (explicitly sensitivity-only, NOT an oracle).
    """
    text = str(raw_text or "")
    clean = re.sub(r"<\|[^|\n]+\|>", "", text)

    # Tier 1: exact V6 strict anchored
    t1_res = parse_gsm8k_completion(clean)
    t1_pred = t1_res["pred"]
    t1_src = str(t1_res["parse_source"])

    # Tier 2: inline Answer: fallback on strict-unparsed only (exact parity with audit_exp2_stage2a_parser)
    if t1_pred is not None:
        t2_pred = float(t1_pred)
        t2_src = t1_src
    else:
        inl = _extract_inline_answer_v6(text)
        if inl is not None:
            t2_pred = float(inl)
            t2_src = "inline_answer_fallback"
        else:
            t2_pred = None
            t2_src = "none"

    # Tier 3: markdown / explicit answer phrase fallback
    if t2_pred is not None:
        t3_pred = float(t2_pred)
        t3_src = t2_src
    else:
        md_pred = t1_res.get("pred_markdown_diag")
        if md_pred is not None:
            t3_pred = float(md_pred)
            t3_src = str(t1_res.get("markdown_parse_source", "markdown_answer_line"))
        else:
            m3 = _TIER3_PHRASE_RE.findall(clean)
            if m3:
                try:
                    t3_pred = float(m3[-1].replace(",", ""))
                    t3_src = "explicit_answer_phrase_fallback"
                except Exception:
                    t3_pred = None
                    t3_src = "none"
            else:
                t3_pred = None
                t3_src = "none"

    # Tier 4: last standalone number (sensitivity only)
    if t3_pred is not None:
        t4_pred = float(t3_pred)
        t4_src = t3_src
    else:
        m4 = _LAST_NUMBER_RE.findall(clean)
        if m4:
            try:
                t4_pred = float(m4[-1].replace(",", ""))
                t4_src = "last_number_sensitivity_fallback"
            except Exception:
                t4_pred = None
                t4_src = "none"
        else:
            t4_pred = None
            t4_src = "none"

    return {
        "tier1_strict_anchored": {"pred": t1_pred, "source": t1_src},
        "tier2_inline_primary": {"pred": t2_pred, "source": t2_src},
        "tier3_boxed_hash_inline": {"pred": t3_pred, "source": t3_src},
        "tier4_last_number_sensitivity": {
            "pred": t4_pred,
            "source": t4_src,
            "sensitivity_only_not_oracle": True,
        },
    }


TIER_NAMES: Tuple[str, ...] = (
    "tier1_strict_anchored",
    "tier2_inline_primary",
    "tier3_boxed_hash_inline",
    "tier4_last_number_sensitivity",
)


def score_records_4tier(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score a sequence of behavioral records identically across all 4 pre-registered tiers."""
    n = len(records)
    correct_by_tier: Dict[str, np.ndarray] = {t: np.zeros(n, dtype=np.int8) for t in TIER_NAMES}
    parsed_by_tier: Dict[str, np.ndarray] = {t: np.zeros(n, dtype=np.int8) for t in TIER_NAMES}
    pids: List[str] = []

    for i, r in enumerate(records):
        pids.append(str(r["problem_id"]))
        gold = r["gold"]
        p4 = parse_gsm8k_4tier(r.get("raw_text", ""))
        for t in TIER_NAMES:
            pred = p4[t]["pred"]
            if pred is not None:
                parsed_by_tier[t][i] = 1
                if is_numeric_equal(pred, gold):
                    correct_by_tier[t][i] = 1

    tier_summaries: Dict[str, Dict[str, Any]] = {}
    for t in TIER_NAMES:
        k_c = int(correct_by_tier[t].sum())
        k_p = int(parsed_by_tier[t].sum())
        lo, hi = wilson_ci(k_c, n)
        tier_summaries[t] = {
            "n": int(n),
            "n_correct": k_c,
            "pass_at_1": float(k_c / max(1, n)),
            "pass_at_1_pp": float(100.0 * k_c / max(1, n)),
            "wilson_95ci_pp": [float(100.0 * lo), float(100.0 * hi)],
            "n_parsed": k_p,
            "parse_rate": float(k_p / max(1, n)),
        }
    return {
        "problem_ids": pids,
        "correct_by_tier": correct_by_tier,
        "parsed_by_tier": parsed_by_tier,
        "summaries": tier_summaries,
    }


def holm_bonferroni_adjust(p_values_by_key: Mapping[str, float]) -> Dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values (zero scipy dependency)."""
    items = [(str(k), float(v)) for k, v in p_values_by_key.items()]
    m = len(items)
    if m == 0:
        return {}
    # Sort ascending by raw p-value (deterministic tie-break by key)
    order = sorted(range(m), key=lambda i: (items[i][1], items[i][0]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        mult = m - rank
        val = min(1.0, max(0.0, items[idx][1] * mult))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return {items[i][0]: float(adjusted[i]) for i in range(m)}


def paired_contrast_stats(
    arm_a: np.ndarray,
    arm_b: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    margin_pp: float = EQUIV_MARGIN_PP,
) -> Dict[str, Any]:
    """Paired exact McNemar + bootstrap 90% & 95% CIs + margin-aware paired deficit test for `arm_a - arm_b`.

    Margin-aware one-sided test (fixing Codex Gate 1 P0 #6):
      Tests `H0: E[arm_b - arm_a] <= margin_pp/100` against `H1: E[arm_b - arm_a] > margin_pp/100`
      using exact paired variance of `d_i = arm_b[i] - arm_a[i]` (one-sided shifted Wald p-value,
      plus shifted bootstrap-null diagnostic).
    """
    a = np.asarray(arm_a, dtype=np.float64)
    b = np.asarray(arm_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Mismatched arrays: {a.shape} vs {b.shape}")
    diff = a - b
    n = diff.size
    a_only = int(np.sum((a > 0.5) & (b <= 0.5)))
    b_only = int(np.sum((a <= 0.5) & (b > 0.5)))
    n11 = int(np.sum((a > 0.5) & (b > 0.5)))
    n00 = int(np.sum((a <= 0.5) & (b <= 0.5)))

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = diff[idx].mean(axis=1) * 100.0
    lo95, hi95 = np.quantile(boots, [0.025, 0.975])
    lo90, hi90 = np.quantile(boots, [0.05, 0.95])
    p_mc = exact_mcnemar_pvalue(a_only, b_only)

    # Margin-aware one-sided test for H0: (arm_b - arm_a) <= margin (deficit <= margin)
    d_def = b - a
    d_bar = float(d_def.mean())
    m_frac = abs(float(margin_pp)) / 100.0
    if n > 1:
        s2 = float(np.var(d_def, ddof=1))
        se_d = math.sqrt(max(0.0, s2 / n))
    else:
        se_d = 0.0
    if se_d > 1e-15:
        z_margin = (d_bar - m_frac) / se_d
        p_margin_wald = float(0.5 * math.erfc(z_margin / math.sqrt(2.0)))
    else:
        z_margin = float("inf") if d_bar > m_frac else float("-inf")
        p_margin_wald = 0.0 if d_bar > m_frac else 1.0

    # Shifted bootstrap-null diagnostic under H0: E[d_null] = m_frac
    d_null = d_def - d_bar + m_frac
    boots_null = d_null[idx].mean(axis=1)
    p_margin_boot = float((1 + np.sum(boots_null >= d_bar - 1e-15)) / (int(n_boot) + 1))

    return {
        "n": int(n),
        "point_diff_pp": float(diff.mean() * 100.0),
        "boot_se_pp": float(np.std(boots, ddof=1)),
        "ci95_pp": [float(lo95), float(hi95)],
        "ci90_pp": [float(lo90), float(hi90)],
        "n11": n11,
        "a_only": a_only,
        "b_only": b_only,
        "n00": n00,
        "exact_mcnemar_p": float(p_mc),
        "margin_pp": float(abs(margin_pp)),
        "margin_deficit_z": float(z_margin),
        "margin_deficit_p": p_margin_wald,
        "margin_deficit_boot_p": p_margin_boot,
    }


def compute_4cell_additivity_interaction(
    sft: np.ndarray,
    full_mlp: np.ndarray,
    non_mlp: np.ndarray,
    instruct: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Evaluate 4-cell behavioral additivity interaction `(Instruct - NonMLP) - (FullMLP - SFT)`.

    For each problem i:
      interaction_i = (instruct_i - non_mlp_i) - (full_mlp_i - sft_i)
    - `interaction > 0` (95% CI > 0): super-additive synergy between MLP and non-MLP updates
    - `interaction < 0` (95% CI < 0): sub-additive / redundant overlap between MLP and non-MLP updates
    - `95% CI includes 0`: additive within statistical precision
    """
    s = np.asarray(sft, dtype=np.float64)
    m = np.asarray(full_mlp, dtype=np.float64)
    nm = np.asarray(non_mlp, dtype=np.float64)
    ins = np.asarray(instruct, dtype=np.float64)
    assert s.shape == m.shape == nm.shape == ins.shape and s.ndim == 1 and s.size > 0

    n = s.size
    inter = (ins - nm) - (m - s)
    mlp_eff = (m - s).mean() * 100.0
    non_mlp_eff = (nm - s).mean() * 100.0
    total_margin = (ins - s).mean() * 100.0
    sum_parts = mlp_eff + non_mlp_eff

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = inter[idx].mean(axis=1) * 100.0
    lo95, hi95 = np.quantile(boots, [0.025, 0.975])
    lo90, hi90 = np.quantile(boots, [0.05, 0.95])
    pt = float(inter.mean() * 100.0)

    # Exact paired sign-flip (two-sided) p-value via normal/bootstrap tail & permutation
    # For discrete per-problem values in {-2, -1, 0, +1, +2}, paired sign-flip Monte Carlo p-value:
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_boot), n))
    perm_means = (signs * inter[None, :]).mean(axis=1) * 100.0
    p_signflip = float((1 + np.sum(np.abs(perm_means) >= abs(pt) - 1e-12)) / (int(n_boot) + 1))

    if lo95 > 0.0:
        regime = "super_additive_synergy"
    elif hi95 < 0.0:
        regime = "sub_additive_redundancy"
    else:
        regime = "additive_within_ci95"

    return {
        "n": int(n),
        "sft_pp": float(s.mean() * 100.0),
        "full_mlp_pp": float(m.mean() * 100.0),
        "non_mlp_pp": float(nm.mean() * 100.0),
        "instruct_pp": float(ins.mean() * 100.0),
        "mlp_effect_from_sft_pp": float(mlp_eff),
        "non_mlp_effect_from_sft_pp": float(non_mlp_eff),
        "sum_of_parts_pp": float(sum_parts),
        "total_donor_margin_pp": float(total_margin),
        "interaction_pp": pt,
        "interaction_boot_se_pp": float(np.std(boots, ddof=1)),
        "interaction_ci95_pp": [float(lo95), float(hi95)],
        "interaction_ci90_pp": [float(lo90), float(hi90)],
        "interaction_signflip_p": p_signflip,
        "regime": regime,
    }


VerdictLabel = Literal[
    "FULL_DOSE_LOCALIZED_SUFFICIENCY",
    "FULL_DOSE_LOCALIZED_FAILURE",
    "DOSE_INFEASIBLE_OR_INCONCLUSIVE",
]


def is_eligible_full_dose_focal_arm(arm_name: str) -> bool:
    """Explicit whitelist of pre-registered full-dose write-matched focal arms eligible for
    `FULL_DOSE_LOCALIZED_SUFFICIENCY` / `FULL_DOSE_LOCALIZED_FAILURE` adjudication."""
    return (
        arm_name == "zone1_full_dose"
        or arm_name == "zone2_full_dose"
        or arm_name.startswith("dare_weight_7.8_wmatch_s")
        or arm_name.startswith("static_rand_neuron_7.8_s")
    )


def select_dose_matched_overscale_control(
    arm_name: str,
    calib_meta: Optional[Mapping[str, Any]],
) -> Tuple[Optional[str], Optional[float]]:
    """Map a localized full-dose arm to its nearest `full_mlp_overscale_s*` control by median scale.

    Thresholds:
      - `median_scale <= 1.65` -> `full_mlp_overscale_s1.5`
      - `median_scale <= 2.35` -> `full_mlp_overscale_s2.0`
      - `median_scale > 2.35`  -> `full_mlp_overscale_s2.7`
    """
    if not calib_meta:
        return None, None
    scales_dict = calib_meta.get("per_layer_scales") or calib_meta.get("per_layer_gammas")
    if not scales_dict:
        return None, None
    vals = [float(v) for v in scales_dict.values()]
    if not vals:
        return None, None
    med = float(np.median(vals))
    if med <= 1.65:
        return "full_mlp_overscale_s1.5", med
    if med <= 2.35:
        return "full_mlp_overscale_s2.0", med
    return "full_mlp_overscale_s2.7", med


def classify_arm_verdict(
    *,
    arm_vs_sft: Mapping[str, Any],
    arm_vs_full_mlp: Mapping[str, Any],
    write_match_valid: bool,
    dose_infeasible_unresolved: bool,
    full_mlp_overscale_intact: Optional[bool],
    replay_write_valid: Optional[bool] = None,
    equiv_margin_pp: float = EQUIV_MARGIN_PP,
    alpha: float = HOLM_ALPHA,
) -> Dict[str, Any]:
    """Pre-registered 3-way verdict classifier for eligible full-dose localized focal arms.

    Rules (fixing Codex P0 #6 & #7 and Claude Sabotage Traps 4–6):
      1. If `dose_infeasible_unresolved` OR `not write_match_valid` OR `replay_write_valid is not True`:
           -> `DOSE_INFEASIBLE_OR_INCONCLUSIVE`
           (Requires AFFIRMATIVE `replay_write_valid is True`; `None` / missing replay audit is rejected.)
      2. `FULL_DOSE_LOCALIZED_SUFFICIENCY`:
           - `Arm - SFT > 0` with `holm_p < alpha`
           - AND `90% CI(Arm - Full-MLP) ⊆ [-equiv_margin_pp, +equiv_margin_pp]`
           - AND `write_match_valid` AND `replay_write_valid is True`
      3. `FULL_DOSE_LOCALIZED_FAILURE` (strictly scope-limited to the tested subset):
           - Margin-aware test rejects `H0: Full-MLP - Arm <= equiv_margin_pp` with
             `holm_margin_p < alpha` AND `Arm - Full-MLP < -equiv_margin_pp`
             AND `ci90_hi < -equiv_margin_pp`
           - AND `full_mlp_overscale_intact is True` (affirmative dose-matched control intact;
             `None` = missing control -> `INCONCLUSIVE`, `False` = collapsed -> `INCONCLUSIVE`)
           - AND `write_match_valid` AND `replay_write_valid is True`
      4. Otherwise:
           -> `DOSE_INFEASIBLE_OR_INCONCLUSIVE`.
    """
    p_sft = float(arm_vs_sft.get("holm_p", arm_vs_sft["exact_mcnemar_p"]))
    p_full_margin = float(
        arm_vs_full_mlp.get(
            "holm_margin_p",
            arm_vs_full_mlp.get(
                "margin_deficit_p",
                arm_vs_full_mlp.get("holm_p", arm_vs_full_mlp["exact_mcnemar_p"]),
            ),
        )
    )
    diff_sft = float(arm_vs_sft["point_diff_pp"])
    diff_full = float(arm_vs_full_mlp["point_diff_pp"])
    ci90_full = [float(arm_vs_full_mlp["ci90_pp"][0]), float(arm_vs_full_mlp["ci90_pp"][1])]

    if dose_infeasible_unresolved or (not write_match_valid) or (replay_write_valid is not True):
        if dose_infeasible_unresolved:
            reason = "rmsnorm_dose_infeasible_unresolved"
        elif not write_match_valid:
            reason = "write_match_invalid_or_missing_calibration"
        elif replay_write_valid is False:
            reason = "on_policy_replay_write_ratio_outside_0.95_1.05"
        else:
            reason = "missing_on_policy_replay_write_audit"
        return {
            "verdict": "DOSE_INFEASIBLE_OR_INCONCLUSIVE",
            "reason": reason,
            "scope_note": (
                "Cannot adjudicate localized sufficiency or failure without affirmative "
                "calibration and on-policy replay write match."
            ),
        }

    if (
        diff_sft > 0.0
        and p_sft < alpha
        and ci90_full[0] >= -abs(equiv_margin_pp)
        and ci90_full[1] <= abs(equiv_margin_pp)
    ):
        return {
            "verdict": "FULL_DOSE_LOCALIZED_SUFFICIENCY",
            "reason": (
                f"superior_to_sft (+{diff_sft:.2f}pp, p_holm={p_sft:.3e}) and "
                f"90%CI_vs_full_mlp=[{ci90_full[0]:.2f}, {ci90_full[1]:.2f}] within ±{equiv_margin_pp:.1f}pp"
            ),
            "scope_note": "Tested sparse/localized subset matches Full-MLP at full residual-write dose.",
        }

    if (
        diff_full < -abs(equiv_margin_pp)
        and ci90_full[1] < -abs(equiv_margin_pp)
        and p_full_margin < alpha
    ):
        if full_mlp_overscale_intact is True:
            return {
                "verdict": "FULL_DOSE_LOCALIZED_FAILURE",
                "reason": (
                    f"below_full_mlp ({diff_full:.2f}pp, 90%CI=[{ci90_full[0]:.2f}, {ci90_full[1]:.2f}], "
                    f"p_margin_holm={p_full_margin:.3e}) while dose-matched full_mlp_overscale control stayed intact"
                ),
                "scope_note": (
                    "Scope-limited to the tested subset/mask definition; does NOT claim "
                    "transfer is irreducibly distributed across all possible masks."
                ),
            }
        if full_mlp_overscale_intact is None:
            return {
                "verdict": "DOSE_INFEASIBLE_OR_INCONCLUSIVE",
                "reason": (
                    f"below_full_mlp ({diff_full:.2f}pp, p_margin_holm={p_full_margin:.3e}) "
                    "BUT required dose-matched full_mlp_overscale damage control is missing"
                ),
                "scope_note": "Cannot adjudicate failure without affirmative dose-matched over-scale control.",
            }
        return {
            "verdict": "DOSE_INFEASIBLE_OR_INCONCLUSIVE",
            "reason": (
                f"below_full_mlp ({diff_full:.2f}pp) BUT dose-matched full_mlp_overscale damage control collapsed; "
                "cannot separate missing donor signal from generic over-scaling/RMSNorm damage"
            ),
            "scope_note": "Confounded by generic scaling/RMSNorm blowup at the arm's matched dose.",
        }

    return {
        "verdict": "DOSE_INFEASIBLE_OR_INCONCLUSIVE",
        "reason": (
            f"statistically_inconclusive (diff_vs_sft={diff_sft:+.2f}pp p_holm={p_sft:.3e}; "
            f"diff_vs_full={diff_full:+.2f}pp 90%CI={ci90_full} p_margin_holm={p_full_margin:.3e})"
        ),
        "scope_note": "CI straddles equivalence margin or margin-aware failure threshold.",
    }


def evaluate_overscale_damage_control_integrity(
    overscale_vs_full_mlp: Mapping[str, Any],
    overscale_records: Sequence[Mapping[str, Any]],
    *,
    max_drop_pp: float = EQUIV_MARGIN_PP,
    max_cap_hit_rate: float = CAP_HIT_COLLAPSE_SCREEN_DEV,
    max_rep_loop_rate: float = REPETITION_LOOP_COLLAPSE_SCREEN_DEV,
) -> Dict[str, Any]:
    """Determine whether a `full_mlp_overscale_s*` damage control stayed intact.

    Defines collapse strictly via genuine degradation (NOT a noisy `-3.0 pp` point estimate on n=256):
      collapsed iff `cap_hit_rate > 0.15` OR `repetition_loop_rate > 0.25` OR `ci90_hi < -3.0 pp`.
    """
    n = max(1, len(overscale_records))
    cap_rate = sum(int(bool(r.get("hit_cap", False))) for r in overscale_records) / n
    rep_rate = sum(int(detect_repetition_loop(r.get("generated_token_ids", []))) for r in overscale_records) / n
    diff_pp = float(overscale_vs_full_mlp["point_diff_pp"])
    ci90_pp = overscale_vs_full_mlp.get("ci90_pp")
    ci90_hi = float(ci90_pp[1]) if ci90_pp is not None else diff_pp

    collapse_reasons: List[str] = []
    if cap_rate > max_cap_hit_rate:
        collapse_reasons.append(f"cap_hit_rate={cap_rate:.3f} > {max_cap_hit_rate:.2f}")
    if rep_rate > max_rep_loop_rate:
        collapse_reasons.append(f"repetition_loop_rate={rep_rate:.3f} > {max_rep_loop_rate:.2f}")
    if ci90_hi < -abs(max_drop_pp):
        collapse_reasons.append(f"ci90_hi={ci90_hi:.2f}pp < -{abs(max_drop_pp):.1f}pp")

    return {
        "intact": bool(len(collapse_reasons) == 0),
        "diff_vs_full_mlp_pp": diff_pp,
        "ci90_vs_full_mlp_pp": [float(ci90_pp[0]), float(ci90_pp[1])] if ci90_pp is not None else None,
        "cap_hit_rate": float(cap_rate),
        "repetition_loop_rate": float(rep_rate),
        "collapse_reasons": collapse_reasons,
    }


# ---------------------------------------------------------------------------
# 11. End-to-End Stage Orchestrators (C1, C2, C3, C4)
# ---------------------------------------------------------------------------

def _align_arm_records_to_subset(
    arm_records: Sequence[Mapping[str, Any]],
    target_problem_ids: Sequence[str],
) -> List[Mapping[str, Any]]:
    by_pid = {str(r["problem_id"]): r for r in arm_records}
    out: List[Mapping[str, Any]] = []
    for pid in target_problem_ids:
        if pid not in by_pid:
            raise KeyError(f"Problem ID {pid!r} missing from arm records")
        out.append(by_pid[pid])
    return out


def _shard_path_for_arm(out_dir: Path, arm_name: str, n_items: int) -> Path:
    return out_dir / f"v7_exp_c_arm_{arm_name}_n{n_items}.json"


def _ckpt_path_for_arm(out_dir: Path, arm_name: str, n_items: int) -> Path:
    return out_dir / f"v7_exp_c_arm_{arm_name}_n{n_items}.ckpt.json"


def load_v6_stage1b_calibration(
    v6_shards_dir: Union[str, Path],
    *,
    rot_seed: int = 101,
) -> Dict[str, Any]:
    """Load exact V6 Stage 1B calibration JSON & tensors for faithful Stage C3 V6 shard replay.

    Fails loudly (`FileNotFoundError`) if either calibration artifact is missing.
    """
    sdir = Path(v6_shards_dir)
    js_path = sdir / f"calib_stage1b_{V6_CALIB_STAGE1B_FINGERPRINT}.json"
    pt_path = sdir / f"calib_tensors_stage1b_{V6_CALIB_STAGE1B_FINGERPRINT}.pt"
    if not js_path.exists():
        raise FileNotFoundError(f"Required V6 Stage 1B calibration JSON missing: {js_path}")
    if not pt_path.exists():
        raise FileNotFoundError(f"Required V6 Stage 1B calibration tensors missing: {pt_path}")

    js = json.loads(js_path.read_text(encoding="utf-8"))
    pt = torch.load(pt_path, map_location="cpu", weights_only=True)

    tau_map = {int(k): v.to(torch.float32) for k, v in pt["tau_map"].items()}
    tt_root = pt["tau_tilde_by_seed"]
    if int(rot_seed) in tt_root:
        tt_raw = tt_root[int(rot_seed)]
    elif str(rot_seed) in tt_root:
        tt_raw = tt_root[str(rot_seed)]
    else:
        raise KeyError(f"rot_seed={rot_seed} missing from tau_tilde_by_seed in {pt_path}")
    tau_tilde = {int(k): v.to(torch.float32) for k, v in tt_raw.items()}

    beta_z2 = {
        int(k): float(v)
        for k, v in js["scales"]["sym_excl__zone2_postnorm_matched"]["per_layer_scales"].items()
    }
    alpha_wt = float(js["scales"]["full_mlp_wtinterp_global_z1match"]["alpha_wt_star"])
    rot_entry = js["rotated_calibration"][str(rot_seed)]["rotated_zone1_global_z1match"]
    alpha_rot = {int(k): float(v) for k, v in rot_entry["per_layer_scales"].items()}

    return {
        "json_path": str(js_path),
        "pt_path": str(pt_path),
        "rot_seed": int(rot_seed),
        "tau_map": tau_map,
        "tau_tilde": tau_tilde,
        "beta_z2": beta_z2,
        "alpha_wt": alpha_wt,
        "alpha_rot": alpha_rot,
        "calib_sha256": sha256_json_obj({
            "json_fp": js.get("run_fingerprint_full", js.get("run_fingerprint")),
            "alpha_wt": alpha_wt,
            "beta_z2": {str(k): v for k, v in sorted(beta_z2.items())},
            "alpha_rot": {str(k): v for k, v in sorted(alpha_rot.items())},
            "tau_sha256": _tensor_map_sha256(tau_map),
            "tau_tilde_sha256": _tensor_map_sha256(tau_tilde),
        }),
    }


def _resolve_tau_pt_path(out_dir: Path, c1_data: Mapping[str, Any]) -> Path:
    rel = c1_data.get("tau_pt_filename")
    if rel:
        p = out_dir / str(rel)
        if p.exists():
            return p
    raw = c1_data.get("tau_pt_path")
    if raw:
        p = Path(str(raw))
        if p.exists():
            return p
    return out_dir / "stage_c1_tau_map.pt"


def compute_c1_calib_hash(
    calibrations: Mapping[str, Any],
    tau_sha256: str,
) -> str:
    """Canonical SHA-256 over full C1 calibration scales/gammas AND tau_map tensor hash."""
    return sha256_json_obj({
        "calibrations": calibrations,
        "tau_sha256": str(tau_sha256),
    })


def compute_c1_fingerprint(
    *,
    n_layers: int,
    d_model: int,
    d_mlp: int,
    max_new_tokens: int,
    dare_seeds: Sequence[int],
    static_rand_seeds: Sequence[int],
    include_descriptive_kl128: bool,
    splits: Mapping[str, Any],
    smoke: bool,
) -> Dict[str, Any]:
    return compute_dependency_fingerprint(
        config={
            "script_version": SCRIPT_VERSION,
            "stage": "c1_calib_dev",
            "smoke": bool(smoke),
            "n_layers": int(n_layers),
            "d_model": int(d_model),
            "d_mlp": int(d_mlp),
            "max_new_tokens": int(max_new_tokens),
            "dare_seeds": [int(s) for s in dare_seeds],
            "static_rand_seeds": [int(s) for s in static_rand_seeds],
            "include_descriptive_kl128": bool(include_descriptive_kl128),
            "dev_cal_pids_sha256": sha256_json_obj([p["problem_id"] for p in splits["dev_cal_problems"]]),
            "dev_val_pids_sha256": sha256_json_obj([p["problem_id"] for p in splits["dev_val_problems"]]),
            "pass_pids_sha256": sha256_json_obj([p["problem_id"] for p in splits["pass_problems"]]),
            "sft_rev": OLMO2_CHECKPOINTS["sft"]["revision"],
            "donor_rev": OLMO2_CHECKPOINTS["instruct"]["revision"],
        },
        dependency_files=_exp_c_dependency_files(),
    )


def compute_c2_fingerprint(
    *,
    splits: Mapping[str, Any],
    c1_data: Mapping[str, Any],
    tau_sha256: str,
    decode_bs: int,
    max_new_tokens: int,
    smoke: bool,
) -> Dict[str, Any]:
    pass_probs = splits["pass_problems"]
    sub_probs = splits["subset_256_problems"]
    calibs = c1_data.get("calibrations", {})
    c1_calib_hash = compute_c1_calib_hash(calibs, tau_sha256)
    return compute_dependency_fingerprint(
        config={
            "script_version": SCRIPT_VERSION,
            "stage": "c2_generate",
            "smoke": bool(smoke),
            "decode_bs": int(decode_bs),
            "max_new_tokens": int(max_new_tokens),
            "n_pass": len(pass_probs),
            "n_sub": len(sub_probs),
            "pass_pids_sha256": sha256_json_obj([p["problem_id"] for p in pass_probs]),
            "sub_pids_sha256": sha256_json_obj([p["problem_id"] for p in sub_probs]),
            "c1_run_fingerprint": str(c1_data.get("run_fingerprint", "inline")),
            "c1_calibrations_sha256": sha256_json_obj(calibs),
            "c1_calib_hash": c1_calib_hash,
            "tau_sha256": str(tau_sha256),
        },
        dependency_files=_exp_c_dependency_files(),
    )


def compute_c3_fingerprint(
    *,
    c1_data: Mapping[str, Any],
    c2_manifest: Mapping[str, Any],
    tau_sha256: str,
    v6_calib_sha256: Optional[str],
    present_v6_arms: Sequence[str],
    smoke: bool,
) -> Dict[str, Any]:
    calibs = c1_data.get("calibrations", {})
    c1_calibrations_sha256 = sha256_json_obj(calibs)
    c1_calib_hash = compute_c1_calib_hash(calibs, tau_sha256)
    return compute_dependency_fingerprint(
        config={
            "script_version": SCRIPT_VERSION,
            "stage": "c3_replay_audit",
            "smoke": bool(smoke),
            "c1_run_fingerprint": str(c1_data.get("run_fingerprint", "inline")),
            "c1_calibrations_sha256": c1_calibrations_sha256,
            "c1_calib_hash": c1_calib_hash,
            "c2_run_fingerprint": str(c2_manifest.get("run_fingerprint", "inline")),
            "c2_arms_sha256": sha256_json_obj({
                k: {"n": v.get("n"), "fp": v.get("run_fingerprint"), "scope": v.get("scope")}
                for k, v in sorted(c2_manifest.get("arms", {}).items())
            }),
            "tau_sha256": str(tau_sha256),
            "v6_calib_sha256": v6_calib_sha256,
            "present_v6_arms": sorted(str(a) for a in present_v6_arms),
        },
        dependency_files=_exp_c_dependency_files(),
    )


def load_verified_c1_artifact(
    out_dir: Union[str, Path],
    *,
    splits: Mapping[str, Any],
    max_new_tokens: int,
    dare_seeds: Sequence[int] = DARE_SEEDS,
    static_rand_seeds: Sequence[int] = STATIC_RAND_SEEDS,
    include_descriptive_kl128: bool = False,
    smoke: bool = False,
    sft_model: Optional[nn.Module] = None,
    model_arch: Optional[Tuple[int, int, int]] = None,
) -> Dict[str, Any]:
    """Load and cryptographically verify upstream Stage C1 artifact and tau_map on resume."""
    out_dir = Path(out_dir)
    c1_path = out_dir / "stage_c1_calib_and_dev_screen.json"
    if not c1_path.exists():
        raise FileNotFoundError(f"Required upstream Stage C1 artifact missing: {c1_path}")

    if model_arch is not None:
        n_layers, d_model, d_mlp = (int(model_arch[0]), int(model_arch[1]), int(model_arch[2]))
    elif sft_model is not None:
        ad = MLPAdapter.from_model(sft_model)
        n_layers, d_model, d_mlp = int(ad.n_layers), int(ad.d_model), int(ad.d_mlp)
    else:
        n_layers, d_model, d_mlp = OLMO2_7B_DEFAULT_ARCH

    fp_meta = compute_c1_fingerprint(
        n_layers=n_layers,
        d_model=d_model,
        d_mlp=d_mlp,
        max_new_tokens=max_new_tokens,
        dare_seeds=dare_seeds,
        static_rand_seeds=static_rand_seeds,
        include_descriptive_kl128=include_descriptive_kl128,
        splits=splits,
        smoke=smoke,
    )
    rfp = fp_meta["run_fingerprint"]
    rfp_full = fp_meta["run_fingerprint_full"]

    c1_data = load_verified_cache(c1_path, rfp, rfp_full, force=False)
    assert c1_data is not None

    tau_pt_path = _resolve_tau_pt_path(out_dir, c1_data)
    if not tau_pt_path.exists():
        raise FileNotFoundError(f"Upstream Stage C1 tau tensor file missing: {tau_pt_path}")
    tau_ck = torch.load(tau_pt_path, map_location="cpu", weights_only=True)
    if tau_ck.get("run_fingerprint") != rfp:
        raise ValueError(
            f"Stale/mismatched tau cache at {tau_pt_path}: expected {rfp!r}, got {tau_ck.get('run_fingerprint')!r}"
        )
    tau_map = {int(k): v.to(torch.float32) for k, v in tau_ck["tau_map"].items()}
    live_tau_sha256 = _tensor_map_sha256(tau_map)
    if c1_data.get("tau_sha256") != live_tau_sha256:
        raise ValueError(
            f"Stage C1 tau_sha256 mismatch between {c1_path} ({c1_data.get('tau_sha256')!r}) "
            f"and {tau_pt_path} ({live_tau_sha256!r})"
        )
    live_calib_hash = compute_c1_calib_hash(c1_data.get("calibrations", {}), live_tau_sha256)
    recorded_calib_hash = c1_data.get("c1_calib_hash")
    if recorded_calib_hash != live_calib_hash:
        raise ValueError(
            f"Stage C1 c1_calib_hash integrity mismatch at {c1_path}: "
            f"recorded={recorded_calib_hash!r}, computed={live_calib_hash!r}"
        )
    return c1_data


def load_verified_c2_manifest(
    out_dir: Union[str, Path],
    *,
    splits: Mapping[str, Any],
    c1_data: Mapping[str, Any],
    decode_bs: int,
    max_new_tokens: int,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Load and cryptographically verify upstream Stage C2 manifest AND every arm shard on resume."""
    out_dir = Path(out_dir)
    c2_path = out_dir / "stage_c2_manifest.json"
    if not c2_path.exists():
        raise FileNotFoundError(f"Required upstream Stage C2 manifest missing: {c2_path}")

    tau_pt_path = _resolve_tau_pt_path(out_dir, c1_data)
    if not tau_pt_path.exists():
        raise FileNotFoundError(f"Stage C1 tau tensor file missing while verifying C2: {tau_pt_path}")
    tau_loaded = torch.load(tau_pt_path, map_location="cpu", weights_only=True)
    tau_map = {int(k): v.to(torch.float32) for k, v in tau_loaded["tau_map"].items()}
    tau_sha256 = _tensor_map_sha256(tau_map)

    fp_meta = compute_c2_fingerprint(
        splits=splits,
        c1_data=c1_data,
        tau_sha256=tau_sha256,
        decode_bs=decode_bs,
        max_new_tokens=max_new_tokens,
        smoke=smoke,
    )
    rfp = fp_meta["run_fingerprint"]
    rfp_full = fp_meta["run_fingerprint_full"]

    c2_manifest = load_verified_cache(c2_path, rfp, rfp_full, force=False)
    assert c2_manifest is not None

    for arm_name, info in c2_manifest.get("arms", {}).items():
        sp = Path(info["shard_path"])
        if not sp.exists():
            raise FileNotFoundError(f"Upstream Stage C2 shard missing for {arm_name!r}: {sp}")
        load_verified_cache(sp, rfp, rfp_full, force=False)
    return c2_manifest


def load_verified_c3_artifact(
    out_dir: Union[str, Path],
    *,
    c1_data: Mapping[str, Any],
    c2_manifest: Mapping[str, Any],
    v6_shards_dir: Union[str, Path],
    smoke: bool = False,
    require_all_v6_shards: bool = True,
) -> Dict[str, Any]:
    """Load and cryptographically verify upstream Stage C3 replay audit artifact on resume."""
    out_dir = Path(out_dir)
    c3_path = out_dir / "stage_c3_replay_audit.json"
    if not c3_path.exists():
        raise FileNotFoundError(f"Required upstream Stage C3 artifact missing: {c3_path}")

    v6_shards_dir = Path(v6_shards_dir)
    present_v6_shards: Dict[str, Path] = {}
    missing_v6_shards: List[str] = []
    for v6_arm in V6_STAGE2A_SHARD_NAMES:
        sp = v6_shards_dir / f"stage2a_arm_{v6_arm}_{V6_STAGE2A_FINGERPRINT}.json"
        if sp.exists():
            present_v6_shards[v6_arm] = sp
        else:
            missing_v6_shards.append(str(sp))
    if require_all_v6_shards and missing_v6_shards:
        raise FileNotFoundError(
            f"Required V6 Stage 2A shards missing in {v6_shards_dir}: {missing_v6_shards}"
        )
    need_v6_calib = any(
        a in present_v6_shards
        for a in (
            "zone1_top7.8",
            "zone2_postnorm_matched",
            "full_mlp_wtinterp_global_z1match",
            "rotated_zone1_global_z1match",
        )
    )
    v6_calib = (
        load_v6_stage1b_calibration(v6_shards_dir, rot_seed=101)
        if (require_all_v6_shards or need_v6_calib)
        else None
    )

    tau_pt_path = _resolve_tau_pt_path(out_dir, c1_data)
    if not tau_pt_path.exists():
        raise FileNotFoundError(f"Stage C1 tau tensor file missing while verifying C3: {tau_pt_path}")
    tau_loaded = torch.load(tau_pt_path, map_location="cpu", weights_only=True)
    tau_map = {int(k): v.to(torch.float32) for k, v in tau_loaded["tau_map"].items()}
    tau_sha256 = _tensor_map_sha256(tau_map)

    c3_fp = compute_c3_fingerprint(
        c1_data=c1_data,
        c2_manifest=c2_manifest,
        tau_sha256=tau_sha256,
        v6_calib_sha256=v6_calib["calib_sha256"] if v6_calib is not None else None,
        present_v6_arms=sorted(present_v6_shards.keys()),
        smoke=smoke,
    )
    c3_data = load_verified_cache(
        c3_path, c3_fp["run_fingerprint"], c3_fp["run_fingerprint_full"], force=False
    )
    assert c3_data is not None
    return c3_data


def build_v6_layer_rotations_on_device_offload_cpu(
    n_layers: int,
    d_mlp: int,
    rot_seed: int,
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Generate V6 Haar orthogonal `Q_l in O(d_mlp)` ON `device` (matching `v6_exp2:5527`
    device-specific RNG), then offload each FP32 matrix to CPU for low-VRAM streaming.

    Bit-exact with `build_layer_rotations_fp32(n_layers, d_mlp, rot_seed, device)` because
    `generate_haar_orthogonal_fp64_to_fp32` seeds an independent `torch.Generator(device=device)`
    per layer via `rotation_layer_seed(rot_seed, l)`.
    """
    dev = torch.device(device)
    q_map_cpu: Dict[int, torch.Tensor] = {}
    max_err64 = 0.0
    max_err32 = 0.0
    for l in range(int(n_layers)):
        q_l, diag = generate_haar_orthogonal_fp64_to_fp32(
            dim=int(d_mlp),
            seed=rotation_layer_seed(int(rot_seed), l),
            device=dev,
        )
        q_map_cpu[l] = q_l.detach().to(device="cpu", dtype=torch.float32, copy=True)
        del q_l
        max_err64 = max(max_err64, float(diag["ortho_err_fp64"]))
        max_err32 = max(max_err32, float(diag["ortho_err_fp32"]))
    if dev.type == "cuda":
        cleanup_gpu_memory()
    return q_map_cpu, {
        "rot_seed": int(rot_seed),
        "rng_device": str(dev),
        "storage_device": "cpu",
        "n_layers": int(n_layers),
        "d_mlp": int(d_mlp),
        "max_ortho_err_fp64": max_err64,
        "max_ortho_err_fp32": max_err32,
    }


def run_stage_c1_calib_and_dev_screen(
    sft_model: nn.Module,
    donor_model: nn.Module,
    tokenizer: Any,
    splits: Mapping[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    decode_bs: int = 32,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    eos_token_ids: Sequence[int] = OLMO2_EOS_TOKEN_IDS,
    pad_token_id: int = OLMO2_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_kl_bs: int = 8,
    dare_seeds: Sequence[int] = DARE_SEEDS,
    static_rand_seeds: Sequence[int] = STATIC_RAND_SEEDS,
    include_descriptive_kl128: bool = False,
    v6_shards_dir: Optional[Path] = None,
    n_fidelity_prompts: int = 16,
    fidelity_max_new_tokens: int = 64,
    smoke: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage C1: Calibrate all arms strictly on disjoint `dev_cal`/`dev_val`, screen on `dev` (`n=32`),
    and execute the Pre-C2 Production Replay Fidelity Gate before any Stage C2 generation.

    VRAM Hygiene (Gate 1 P0-1):
      - Never holds `sft_model` AND `donor_model` AND `precomp_dw` on GPU simultaneously!
      - Moves `donor_model` to CPU immediately after donor rollouts/hidden capture, keeping only
        `donor_lm_head_ref` (`0.78 GiB`) and `donor_mlp_native` (`8.06 GiB` in BF16) on GPU when needed.
    Split Hygiene (Gate 1 P0-4 & P0-5):
      - `tau_map` is fit strictly on `dev_cal_rollouts` (`[1287:1303]`), NEVER on `dev_val`!
      - Snapshots an immutable `sft_lm_head_ref` so `non_mlp_only` `KL(p_sft || p_arm)` is exact!
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c1_path = out_dir / "stage_c1_calib_and_dev_screen.json"
    tau_pt_filename = "stage_c1_tau_map.pt"
    tau_pt_path = out_dir / tau_pt_filename

    sft_ad_init = MLPAdapter.from_model(sft_model)
    fp_meta = compute_c1_fingerprint(
        n_layers=int(sft_ad_init.n_layers),
        d_model=int(sft_ad_init.d_model),
        d_mlp=int(sft_ad_init.d_mlp),
        max_new_tokens=int(max_new_tokens),
        dare_seeds=dare_seeds,
        static_rand_seeds=static_rand_seeds,
        include_descriptive_kl128=bool(include_descriptive_kl128),
        splits=splits,
        smoke=bool(smoke),
    )
    rfp = fp_meta["run_fingerprint"]
    rfp_full = fp_meta["run_fingerprint_full"]

    cached = load_verified_cache(c1_path, rfp, rfp_full, force=force)
    if cached is not None:
        if not tau_pt_path.exists():
            raise FileNotFoundError(f"Cached C1 JSON exists at {c1_path} but tau tensor file missing: {tau_pt_path}")
        tau_ck = torch.load(tau_pt_path, map_location="cpu", weights_only=True)
        if tau_ck.get("run_fingerprint") != rfp:
            raise ValueError(
                f"Stale/mismatched tau cache at {tau_pt_path}: expected {rfp!r}, got {tau_ck.get('run_fingerprint')!r}"
            )
        tau_map_ck = {int(k): v.to(torch.float32) for k, v in tau_ck["tau_map"].items()}
        live_tau_sha = _tensor_map_sha256(tau_map_ck)
        if cached.get("tau_sha256") != live_tau_sha:
            raise ValueError(
                f"Cached C1 tau_sha256 mismatch at {c1_path}: expected {cached.get('tau_sha256')!r}, got {live_tau_sha!r}"
            )
        live_chash = compute_c1_calib_hash(cached.get("calibrations", {}), live_tau_sha)
        if cached.get("c1_calib_hash") != live_chash:
            raise ValueError(
                f"Cached C1 c1_calib_hash integrity mismatch at {c1_path}: "
                f"recorded={cached.get('c1_calib_hash')!r}, computed={live_chash!r}"
            )
        _log(f"Stage C1 loaded from verified cache: {c1_path.name} (fp={rfp})")
        return cached

    t0 = time.time()
    dev_probs = splits["dev_problems"]
    dev_cal_probs = splits["dev_cal_problems"]
    dev_val_probs = splits["dev_val_problems"]
    dev_prompts = [render_tulu3_chat_prompt(tokenizer, p["question"]) for p in dev_probs]

    max_pos = int(getattr(getattr(sft_model, "config", None), "max_position_embeddings", OLMO2_MAX_POSITION_EMBEDDINGS))

    # 1. Generate frozen donor rollouts + donor hidden states on disjoint dev with sft_model offloaded to CPU!
    _log(f"Stage C1: Generating frozen donor rollouts on disjoint dev (n={len(dev_probs)})...")
    move_model_device(sft_model, "cpu")
    move_model_device(donor_model, device)
    donor_dev_res = evaluate_gsm8k_greedy_checkpointed(
        donor_model, tokenizer, dev_probs, dev_prompts, device,
        arm_name="dev_instruct_donor", max_new_tokens=max_new_tokens,
        decode_bs=min(decode_bs, len(dev_probs)), eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
    )
    dev_rollouts = donor_dev_res["records"]
    n_cal = len(dev_cal_probs)
    dev_cal_rollouts = dev_rollouts[:n_cal]
    dev_val_rollouts = dev_rollouts[n_cal:]

    donor_h_dev = capture_donor_hidden_states_fp32(
        donor_model, dev_rollouts, pad_token_id, device,
        max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )
    # Snapshot lightweight donor_lm_head reference (0.78 GiB) so donor_model can move to CPU!
    donor_lm_head_ref = copy.deepcopy(donor_model.lm_head).to(device=device).eval()

    # Optional descriptive kl=[0:128] donor rollouts & hidden capture while donor_model is on GPU
    kl128_rollouts: Optional[List[Dict[str, Any]]] = None
    donor_h_kl128: Optional[List[torch.Tensor]] = None
    if include_descriptive_kl128:
        kl_probs = splits["kl_problems_descriptive_only"]
        kl_pids_expected = [str(p["problem_id"]) for p in kl_probs]
        stage0_p = (
            Path(v6_shards_dir) / f"stage0_dev_and_rollouts_{V6_STAGE0_ROLLOUTS_FINGERPRINT}.json"
            if v6_shards_dir is not None
            else None
        )
        if stage0_p is not None and stage0_p.exists():
            s0 = json.loads(stage0_p.read_text(encoding="utf-8"))
            s0_recs = s0.get("instruct_kl_rollouts", {}).get("records", [])
            if [str(r["problem_id"]) for r in s0_recs] == kl_pids_expected:
                kl128_rollouts = list(s0_recs)
                _log(f"Stage C1: Reusing frozen V6 kl128 donor rollouts (n={len(kl128_rollouts)})")
        if kl128_rollouts is None:
            kl_prompts = [render_tulu3_chat_prompt(tokenizer, p["question"]) for p in kl_probs]
            _log(f"Stage C1: Generating descriptive kl128 frozen donor rollouts (n={len(kl_probs)})...")
            kl_gen = evaluate_gsm8k_greedy_checkpointed(
                donor_model, tokenizer, kl_probs, kl_prompts, device,
                arm_name="descriptive_kl128_donor", max_new_tokens=max_new_tokens,
                decode_bs=min(decode_bs, len(kl_probs)), eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
            )
            kl128_rollouts = kl_gen["records"]
        donor_h_kl128 = capture_donor_hidden_states_fp32(
            donor_model, kl128_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
        )

    # Offload donor_model to CPU, bring sft_model to device
    move_model_device(donor_model, "cpu")
    move_model_device(sft_model, device)

    sft_ad = MLPAdapter.from_model(sft_model)
    donor_ad = MLPAdapter.from_model(donor_model)
    part = partition_model_state_dict_with_ties(sft_model, sft_ad)

    # Snapshot clean immutable sft_lm_head_ref (fixes non_mlp_only KL(p_sft || p_arm) bug!)
    sft_lm_head_ref = copy.deepcopy(sft_model.lm_head).to(device=device).eval()

    # 2. Capture clean SFT hidden states on dev (and descriptive kl128 if requested)
    sft_h_dev = capture_donor_hidden_states_fp32(
        sft_model, dev_rollouts, pad_token_id, device,
        max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )
    sft_h_kl128 = (
        capture_donor_hidden_states_fp32(
            sft_model, kl128_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
        )
        if kl128_rollouts is not None
        else None
    )

    # 3. Calibrate per-neuron thresholds tau_map STRICTLY on dev_cal_rollouts (fixes dev_val leakage!)
    tau_map = calibrate_tau_on_dev_fp32(
        sft_model, sft_ad, dev_cal_rollouts, pad_token_id, device,
        q_zone2=Q_ZONE2, max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )
    tau_sha256 = _tensor_map_sha256(tau_map)
    _atomic_torch_save(
        tau_pt_path,
        {
            "run_fingerprint": rfp,
            "run_fingerprint_full": rfp_full,
            "tau_fit_split": "dev_cal_only",
            "tau_sha256": tau_sha256,
            "tau_map": {int(k): v.cpu() for k, v in tau_map.items()},
        },
    )

    # 4. Measure ACTUAL BF16 full_mlp_weight_swap target writes on dev_cal and dev_val (Codex P0 #3!)
    tgt_cal = measure_full_mlp_target_writes(
        sft_model, sft_ad, None, dev_cal_rollouts, pad_token_id, device,
        donor_model=donor_model,
        max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )
    tgt_val = measure_full_mlp_target_writes(
        sft_model, sft_ad, None, dev_val_rollouts, pad_token_id, device,
        donor_model=donor_model,
        max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )

    # 5. Live-mask coupled calibrations on dev_cal + held-out validation on dev_val
    calibrations: Dict[str, Any] = {}
    donor_mlp_native = extract_donor_mlp_weights_native(donor_ad, device=device)

    _log("Stage C1: Calibrating zone1_full_dose (unfiltered, live masks)...")
    calibrations["zone1_full_dose"] = calibrate_live_coupled_perlayer_scales(
        sft_model, sft_ad, None, "zone1",
        dev_cal_rollouts, dev_val_rollouts,
        tgt_cal["per_layer_ideal_fp32"], tgt_val["per_layer_ideal_fp32"],
        pad_token_id, device,
        donor_mlp_weights=donor_mlp_native,
        target_cal_per_layer_delivered=tgt_cal["per_layer_delivered_bf16"],
        target_val_per_layer_delivered=tgt_val["per_layer_delivered_bf16"],
        policy="unfiltered_partition", tau_map=tau_map,
        max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )

    _log("Stage C1: Calibrating zone2_full_dose (unfiltered, live masks)...")
    calibrations["zone2_full_dose"] = calibrate_live_coupled_perlayer_scales(
        sft_model, sft_ad, None, "zone2",
        dev_cal_rollouts, dev_val_rollouts,
        tgt_cal["per_layer_ideal_fp32"], tgt_val["per_layer_ideal_fp32"],
        pad_token_id, device,
        donor_mlp_weights=donor_mlp_native,
        target_cal_per_layer_delivered=tgt_cal["per_layer_delivered_bf16"],
        target_val_per_layer_delivered=tgt_val["per_layer_delivered_bf16"],
        policy="unfiltered_partition", tau_map=tau_map,
        max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )

    static_masks_by_seed: Dict[int, Dict[int, torch.Tensor]] = {}
    static_meta_by_seed: Dict[str, Any] = {}
    for s in static_rand_seeds:
        _log(f"Stage C1: Calibrating static_rand_neuron_7.8_s{s} (unfiltered, live coupled)...")
        sm, sm_meta = build_static_rand_neuron_masks(sft_ad.n_layers, sft_ad.d_mlp, p=STATIC_RAND_P, seed=int(s))
        static_masks_by_seed[int(s)] = sm
        static_meta_by_seed[str(s)] = sm_meta
        calibrations[f"static_rand_neuron_7.8_s{s}"] = calibrate_live_coupled_perlayer_scales(
            sft_model, sft_ad, None, "static_rand_neuron",
            dev_cal_rollouts, dev_val_rollouts,
            tgt_cal["per_layer_ideal_fp32"], tgt_val["per_layer_ideal_fp32"],
            pad_token_id, device,
            donor_mlp_weights=donor_mlp_native,
            target_cal_per_layer_delivered=tgt_cal["per_layer_delivered_bf16"],
            target_val_per_layer_delivered=tgt_val["per_layer_delivered_bf16"],
            policy="unfiltered_partition", static_mask_map=sm,
            max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
        )

    # Free donor_mlp_native before weight-space DARE calibrations (peak VRAM hygiene!)
    del donor_mlp_native
    cleanup_gpu_memory()

    dare_stats_by_seed: Dict[str, Any] = {}
    for s in dare_seeds:
        _log(f"Stage C1: Building DARE & calibrating dare_weight_7.8_wmatch_s{s} (deployed BF16)...")
        d_deltas, d_stats = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=int(s))
        dare_stats_by_seed[str(s)] = d_stats
        calibrations[f"dare_weight_7.8_wmatch_s{s}"] = calibrate_dare_wmatch_live_coupled(
            sft_model, sft_ad, d_deltas,
            dev_cal_rollouts, dev_val_rollouts,
            tgt_cal["per_layer_ideal_fp32"], tgt_val["per_layer_ideal_fp32"],
            pad_token_id, device,
            target_cal_per_layer_delivered=tgt_cal["per_layer_delivered_bf16"],
            target_val_per_layer_delivered=tgt_val["per_layer_delivered_bf16"],
            max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
        )
        del d_deltas

    # 6. Prospective dev screening (KL_dev(donor||arm), KL_dev(sft||arm), cap_hit, repetition_loop)
    dev_screens: Dict[str, Any] = {}
    kl128_by_arm: Dict[str, Any] = {}

    # Baseline SFT parent KL_dev(donor || sft) + actual dev generation
    sft_kl = evaluate_dual_kl_on_rollouts_fp64(
        sft_model, donor_lm_head_ref, sft_lm_head_ref,
        donor_h_dev, sft_h_dev, dev_rollouts, pad_token_id, device,
        max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
    )
    kl_donor_to_sft_dev = float(sft_kl["kl_donor_to_arm_macro"])
    sft_dev_gen = evaluate_gsm8k_greedy_checkpointed(
        sft_model, tokenizer, dev_probs, dev_prompts, device,
        arm_name="dev_sft_parent", max_new_tokens=max_new_tokens,
        decode_bs=min(decode_bs, len(dev_probs)), eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
    )
    dev_screens["sft_parent"] = {
        "arm_name": "sft_parent",
        "kl_dev": sft_kl,
        "collapse_screen": evaluate_dev_collapse_screen(
            sft_dev_gen["records"], kl_donor_to_sft_dev, kl_donor_to_sft_dev
        ),
        "dev_pass_at_1_descriptive_only": float(sft_dev_gen["summary"]["raw_pass_at_1"]),
    }
    if kl128_rollouts is not None and donor_h_kl128 is not None and sft_h_kl128 is not None:
        kl128_by_arm["sft_parent"] = evaluate_dual_kl_on_rollouts_fp64(
            sft_model, donor_lm_head_ref, sft_lm_head_ref,
            donor_h_kl128, sft_h_kl128, kl128_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
        )

    def _screen_weight_arm(name: str, ctx_mgr: Any, compute_kl128: bool = False) -> Dict[str, Any]:
        with ctx_mgr:
            # Uses clean sft_lm_head_ref & donor_lm_head_ref (exact KL(p_sft||p_arm) even for non_mlp_only!)
            kl_res = evaluate_dual_kl_on_rollouts_fp64(
                sft_model, donor_lm_head_ref, sft_lm_head_ref,
                donor_h_dev, sft_h_dev, dev_rollouts, pad_token_id, device,
                max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
            )
            if compute_kl128 and kl128_rollouts is not None and donor_h_kl128 is not None and sft_h_kl128 is not None:
                kl128_by_arm[name] = evaluate_dual_kl_on_rollouts_fp64(
                    sft_model, donor_lm_head_ref, sft_lm_head_ref,
                    donor_h_kl128, sft_h_kl128, kl128_rollouts, pad_token_id, device,
                    max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
                )
            gen_res = evaluate_gsm8k_greedy_checkpointed(
                sft_model, tokenizer, dev_probs, dev_prompts, device,
                arm_name=f"dev_{name}", max_new_tokens=max_new_tokens,
                decode_bs=min(decode_bs, len(dev_probs)), eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
            )
        collapse = evaluate_dev_collapse_screen(
            gen_res["records"], kl_res["kl_donor_to_arm_macro"], kl_donor_to_sft_dev
        )
        return {
            "arm_name": name,
            "kl_dev": kl_res,
            "collapse_screen": collapse,
            "dev_pass_at_1_descriptive_only": float(gen_res["summary"]["raw_pass_at_1"]),
        }

    # Screen ALL weight-space arms FIRST while donor_mlp_native is NOT on GPU
    dev_screens["full_mlp_weight_swap"] = _screen_weight_arm(
        "full_mlp_weight_swap",
        TiedAwareStateDictSwapContext(sft_model, donor_model, part["mlp_keys"], verify_partition_untouched=part["non_mlp_keys"]),
        compute_kl128=True,
    )
    dev_screens["non_mlp_only"] = _screen_weight_arm(
        "non_mlp_only",
        TiedAwareStateDictSwapContext(sft_model, donor_model, part["non_mlp_keys"], verify_partition_untouched=part["mlp_keys"]),
        compute_kl128=True,
    )
    for s in dare_seeds:
        d_deltas, _ = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=int(s))
        dev_screens[f"dare_weight_7.8_s{s}"] = _screen_weight_arm(
            f"dare_weight_7.8_s{s}", DAREMLPWeightContext(sft_ad, d_deltas, gamma_map=None)
        )
        gm = {
            int(k): float(v)
            for k, v in calibrations[f"dare_weight_7.8_wmatch_s{s}"]["per_layer_gammas"].items()
        }
        dev_screens[f"dare_weight_7.8_wmatch_s{s}"] = _screen_weight_arm(
            f"dare_weight_7.8_wmatch_s{s}",
            DAREMLPWeightContext(sft_ad, d_deltas, gamma_map=gm),
            compute_kl128=(int(s) == int(dare_seeds[0])),
        )
        del d_deltas

    # Now allocate donor_mlp_native (8.06 GiB) ONLY for hooked screens & pre-C2 replay fidelity gate!
    donor_mlp_native = extract_donor_mlp_weights_native(donor_ad, device=device)

    def _screen_hook_arm(
        name: str,
        arm_kind: V7HookArmKind,
        scale_map: Mapping[int, float],
        policy: PolicyKind = "unfiltered_partition",
        static_mask_map: Optional[Mapping[int, torch.Tensor]] = None,
        compute_kl128: bool = False,
    ) -> Dict[str, Any]:
        with UnifiedV7HookContext(
            sft_ad, None, arm_kind,
            donor_mlp_weights=donor_mlp_native,
            policy=policy, tau_map=tau_map, static_mask_map=static_mask_map,
            scale_map=scale_map, apply_perturbation=True, decode_mode=False,
        ) as ctx_kl:
            kl_res = evaluate_dual_kl_on_rollouts_fp64(
                sft_model, donor_lm_head_ref, sft_lm_head_ref,
                donor_h_dev, sft_h_dev, dev_rollouts, pad_token_id, device,
                hook_ctx=ctx_kl, max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
            )
            if compute_kl128 and kl128_rollouts is not None and donor_h_kl128 is not None and sft_h_kl128 is not None:
                kl128_by_arm[name] = evaluate_dual_kl_on_rollouts_fp64(
                    sft_model, donor_lm_head_ref, sft_lm_head_ref,
                    donor_h_kl128, sft_h_kl128, kl128_rollouts, pad_token_id, device,
                    hook_ctx=ctx_kl, max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
                )
        with UnifiedV7HookContext(
            sft_ad, None, arm_kind,
            donor_mlp_weights=donor_mlp_native,
            policy=policy, tau_map=tau_map, static_mask_map=static_mask_map,
            scale_map=scale_map, apply_perturbation=True, decode_mode=True,
        ):
            gen_res = evaluate_gsm8k_greedy_checkpointed(
                sft_model, tokenizer, dev_probs, dev_prompts, device,
                arm_name=f"dev_{name}", max_new_tokens=max_new_tokens,
                decode_bs=min(decode_bs, len(dev_probs)), eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
            )
        collapse = evaluate_dev_collapse_screen(
            gen_res["records"], kl_res["kl_donor_to_arm_macro"], kl_donor_to_sft_dev
        )
        return {
            "arm_name": name,
            "kl_dev": kl_res,
            "collapse_screen": collapse,
            "dev_pass_at_1_descriptive_only": float(gen_res["summary"]["raw_pass_at_1"]),
        }

    for s_val in ZONE1_INTERMEDIATE_SCALES:
        tag = f"zone1_s{s_val:.1f}"
        dev_screens[tag] = _screen_hook_arm(
            tag, "zone1", {l: float(s_val) for l in range(sft_ad.n_layers)}, policy="unfiltered_partition"
        )

    dev_screens["zone1_sym_excl_sensitivity"] = _screen_hook_arm(
        "zone1_sym_excl_sensitivity",
        "zone1",
        {l: 1.0 for l in range(sft_ad.n_layers)},
        policy="symmetric_exclusion",
    )

    z1_full_scales = {int(k): float(v) for k, v in calibrations["zone1_full_dose"]["per_layer_scales"].items()}
    dev_screens["zone1_full_dose"] = _screen_hook_arm(
        "zone1_full_dose", "zone1", z1_full_scales, compute_kl128=True
    )

    z2_full_scales = {int(k): float(v) for k, v in calibrations["zone2_full_dose"]["per_layer_scales"].items()}
    dev_screens["zone2_full_dose"] = _screen_hook_arm(
        "zone2_full_dose", "zone2", z2_full_scales, compute_kl128=True
    )

    for s_ov in OVERSCALE_FACTORS:
        tag = f"full_mlp_overscale_s{s_ov:.1f}"
        dev_screens[tag] = _screen_hook_arm(
            tag, "full_mlp_overscale", {l: float(s_ov) for l in range(sft_ad.n_layers)}
        )

    for s in static_rand_seeds:
        tag = f"static_rand_neuron_7.8_s{s}"
        sc_map = {int(k): float(v) for k, v in calibrations[tag]["per_layer_scales"].items()}
        dev_screens[tag] = _screen_hook_arm(
            tag, "static_rand_neuron", sc_map, static_mask_map=static_masks_by_seed[int(s)],
            compute_kl128=(int(s) == int(static_rand_seeds[0])),
        )

    # 7. Run Pre-C2 Replay Fidelity Gate BEFORE spending GPU-hours in Stage C2! (Codex P0 #5, Neon P0-2)
    # Use held-out dev_val prompts (n=16 in production) to avoid artificial exact kthvalue |a_p|==tau ties from dev_cal!
    ranked_dev = sorted(dev_val_rollouts, key=lambda r: len(r["prompt_token_ids"]), reverse=True)
    fid_prompts = [list(r["prompt_token_ids"]) for r in ranked_dev[: min(int(n_fidelity_prompts), len(ranked_dev))]]
    fid_max_toks = min(int(max_new_tokens), int(fidelity_max_new_tokens))
    _log(
        f"Stage C1: Running Pre-C2 Replay Fidelity Gate (use_cache=True, decode_mode=True) "
        f"on n={len(fid_prompts)} dev prompts (max_new_tokens={fid_max_toks})..."
    )
    pre_c2_fidelity = run_replay_fidelity_gate(
        sft_model,
        fid_prompts,
        pad_token_id,
        eos_token_ids,
        device,
        hook_ctx_factory=lambda: UnifiedV7HookContext(
            sft_ad, None, "zone1",
            donor_mlp_weights=donor_mlp_native,
            policy="unfiltered_partition", tau_map=tau_map, scale_map=z1_full_scales,
            apply_perturbation=True, decode_mode=True, capture_trace=True,
        ),
        max_new_tokens=fid_max_toks,
        label="c1_pre_c2_replay_fidelity_zone1_live",
    )

    # Cleanup C1 temporary GPU refs
    del donor_mlp_native, donor_lm_head_ref, sft_lm_head_ref
    cleanup_gpu_memory()

    # Select best non-collapsed intermediate zone1 strictly on dev (lowest KL_dev(donor || arm))
    non_collapsed_inter = [
        f"zone1_s{s_val:.1f}"
        for s_val in ZONE1_INTERMEDIATE_SCALES
        if not dev_screens[f"zone1_s{s_val:.1f}"]["collapse_screen"]["catastrophic_collapse_flagged"]
    ]
    best_inter_zone1 = (
        min(non_collapsed_inter, key=lambda k: dev_screens[k]["kl_dev"]["kl_donor_to_arm_macro"])
        if non_collapsed_inter
        else "zone1_s1.0"
    )

    c1_calib_hash = compute_c1_calib_hash(calibrations, tau_sha256)
    payload: Dict[str, Any] = {
        "stage": "c1_calib_dev",
        "script_version": SCRIPT_VERSION,
        "run_fingerprint": rfp,
        "run_fingerprint_full": rfp_full,
        "model_arch": {
            "n_layers": int(sft_ad.n_layers),
            "d_model": int(sft_ad.d_model),
            "d_mlp": int(sft_ad.d_mlp),
        },
        "smoke": bool(smoke),
        "prospective_screening_split": "dev_disjoint_1287_1319",
        "tau_fit_split": "dev_cal_only_1287_1303",
        "kl128_used_for_selection": False,
        "tau_pt_filename": tau_pt_filename,
        "tau_pt_path": str(tau_pt_path),
        "tau_sha256": tau_sha256,
        "c1_calib_hash": c1_calib_hash,
        "partition_audit": {
            "n_mlp_keys": part["n_mlp_keys"],
            "n_non_mlp_keys": part["n_non_mlp_keys"],
            "n_tied_groups": part["n_tied_groups"],
            "tied_groups": part["tied_groups"],
        },
        "target_full_mlp_writes": {"dev_cal": tgt_cal, "dev_val": tgt_val},
        "dare_stats_by_seed": dare_stats_by_seed,
        "static_rand_meta_by_seed": static_meta_by_seed,
        "calibrations": calibrations,
        "dev_screens": dev_screens,
        "pre_c2_replay_fidelity_gate": pre_c2_fidelity,
        "selected_best_noncollapsed_zone1_intermediate": best_inter_zone1,
        "elapsed_sec": float(time.time() - t0),
    }

    if include_descriptive_kl128:
        payload["descriptive_kl128_diagnostic"] = {
            "descriptive_overlaps_test": True,
            "used_for_selection": False,
            "warning": "kl=[0:128] overlaps pass=[0:1287]; strictly descriptive FP64 KL diagnostic, NEVER used for selection.",
            "n_kl": len(splits["kl_problems_descriptive_only"]),
            "kl_by_arm": {
                an: {
                    "kl_donor_to_arm_macro": float(kr["kl_donor_to_arm_macro"]),
                    "kl_sft_to_arm_macro": float(kr["kl_sft_to_arm_macro"]),
                    "n_sequences": int(kr["n_sequences"]),
                    "total_tokens": int(kr["total_tokens"]),
                }
                for an, kr in kl128_by_arm.items()
            },
        }

    atomic_write_json(c1_path, payload)
    _log(f"Stage C1 complete -> {c1_path.name} ({payload['elapsed_sec']:.1f}s)")
    return payload


def run_stage_c2_generate(
    sft_model: nn.Module,
    donor_model: nn.Module,
    tokenizer: Any,
    splits: Mapping[str, Any],
    c1_data: Mapping[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    decode_bs: int = DEFAULT_DECODE_BS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    eos_token_ids: Sequence[int] = OLMO2_EOS_TOKEN_IDS,
    pad_token_id: int = OLMO2_PAD_TOKEN_ID,
    checkpoint_every: int = 256,
    dare_full_all_seeds: bool = False,
    static_rand_full_all_seeds: bool = False,
    dare_seeds: Sequence[int] = DARE_SEEDS,
    static_rand_seeds: Sequence[int] = STATIC_RAND_SEEDS,
    arms_filter: Optional[Set[str]] = None,
    smoke: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage C2: Generate all V7 Kill-Test C arms preserving exact V6 dataset order & bs=64 left-pad.

    VRAM Hygiene (Gate 1 P0-1):
      - Keeps `donor_model` on CPU for the entire stage!
      - Weight-space arms (`non_mlp_only`, `dare_weight_7.8*`) run with ZERO extra MLP buffers on GPU
        (`~13.6 GiB` model + `~54.3 GiB` worst-case KV = `~68 GiB` < 80 GB).
      - Hooked arms lazily allocate `donor_mlp_native` (`8.06 GiB` in BF16, half of FP32 `precomp_dw`),
        computing bit-exact `wd.float() - wp.float()` on-the-fly inside each layer hook (`~76 GiB` peak).
    Cache Hygiene (Gate 1 P0-3 / Codex P0 #8):
      - Verifies full dependency+C1+tau+split fingerprint via `load_verified_cache` on every shard.
      - Merges new arms into existing `stage_c2_manifest.json` when `--arms` is used.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pass_probs = splits["pass_problems"]
    sub_probs = splits["subset_256_problems"]
    pass_prompts = [render_tulu3_chat_prompt(tokenizer, p["question"]) for p in pass_probs]
    sub_prompts = [render_tulu3_chat_prompt(tokenizer, p["question"]) for p in sub_probs]

    # Enforce VRAM lifecycle: donor_model strictly on CPU, sft_model on device
    move_model_device(donor_model, "cpu")
    move_model_device(sft_model, device)

    sft_ad = MLPAdapter.from_model(sft_model)
    donor_ad = MLPAdapter.from_model(donor_model)
    part = partition_model_state_dict_with_ties(sft_model, sft_ad)

    tau_pt_path = _resolve_tau_pt_path(out_dir, c1_data)
    tau_loaded = torch.load(tau_pt_path, map_location="cpu", weights_only=True)
    tau_map = {int(k): v.to(torch.float32) for k, v in tau_loaded["tau_map"].items()}
    tau_sha256 = _tensor_map_sha256(tau_map)
    c1_calib_hash = compute_c1_calib_hash(c1_data.get("calibrations", {}), tau_sha256)

    fp_meta = compute_c2_fingerprint(
        splits=splits,
        c1_data=c1_data,
        tau_sha256=tau_sha256,
        decode_bs=int(decode_bs),
        max_new_tokens=int(max_new_tokens),
        smoke=bool(smoke),
    )
    rfp = fp_meta["run_fingerprint"]
    rfp_full = fp_meta["run_fingerprint_full"]

    # Build ordered generation plan: ALL weight-space arms first, THEN hooked arms!
    # Tuple: (arm_name, scope_tag, probs, prompts, routing_note, needs_hook_weights)
    plan: List[Tuple[str, str, Sequence[Dict[str, Any]], Sequence[str], str, bool]] = []
    plan.append(("non_mlp_only", "full_pass", pass_probs, pass_prompts, "primary_full", False))

    for idx, s in enumerate(dare_seeds):
        is_full = (idx == 0) or dare_full_all_seeds
        probs_u = pass_probs if is_full else sub_probs
        prompts_u = pass_prompts if is_full else sub_prompts
        tag_u = "full_pass" if is_full else "subset_256"
        plan.append((f"dare_weight_7.8_s{s}", tag_u, probs_u, prompts_u, "precommitted_seed", False))
        plan.append((f"dare_weight_7.8_wmatch_s{s}", tag_u, probs_u, prompts_u, "precommitted_seed", False))

    for idx, s in enumerate(static_rand_seeds):
        is_full = (idx == 0) or static_rand_full_all_seeds
        probs_u = pass_probs if is_full else sub_probs
        prompts_u = pass_prompts if is_full else sub_prompts
        tag_u = "full_pass" if is_full else "subset_256"
        plan.append((f"static_rand_neuron_7.8_s{s}", tag_u, probs_u, prompts_u, "precommitted_seed", True))

    # Zone-1 full dose (routed to n=256 if catastrophic collapse on dev!) + best intermediate + s=2.0
    z1_collapsed = bool(
        c1_data["dev_screens"]["zone1_full_dose"]["collapse_screen"]["catastrophic_collapse_flagged"]
    )
    plan.append((
        "zone1_full_dose",
        "subset_256" if z1_collapsed else "full_pass",
        sub_probs if z1_collapsed else pass_probs,
        sub_prompts if z1_collapsed else pass_prompts,
        "dev_collapse_routed_to_n256" if z1_collapsed else "primary_full",
        True,
    ))

    best_inter = str(c1_data.get("selected_best_noncollapsed_zone1_intermediate", "zone1_s2.0"))
    inter_arms = [best_inter]
    if "zone1_s2.0" not in inter_arms:
        inter_arms.append("zone1_s2.0")
    for ia in inter_arms:
        ia_collapsed = bool(
            c1_data["dev_screens"].get(ia, {}).get("collapse_screen", {}).get("catastrophic_collapse_flagged", False)
        )
        plan.append((
            ia,
            "subset_256" if ia_collapsed else "full_pass",
            sub_probs if ia_collapsed else pass_probs,
            sub_prompts if ia_collapsed else pass_prompts,
            "dev_collapse_routed_to_n256" if ia_collapsed else "zone1_dose_curve_intermediate",
            True,
        ))

    z2_collapsed = bool(
        c1_data["dev_screens"]["zone2_full_dose"]["collapse_screen"]["catastrophic_collapse_flagged"]
    )
    plan.append((
        "zone2_full_dose",
        "subset_256" if z2_collapsed else "full_pass",
        sub_probs if z2_collapsed else pass_probs,
        sub_prompts if z2_collapsed else pass_prompts,
        "dev_collapse_routed_to_n256" if z2_collapsed else "primary_full",
        True,
    ))

    for s_ov in OVERSCALE_FACTORS:
        plan.append((
            f"full_mlp_overscale_s{s_ov:.1f}",
            "subset_256",
            sub_probs,
            sub_prompts,
            "overscale_damage_control",
            True,
        ))

    c2_manifest_path = out_dir / "stage_c2_manifest.json"
    manifest: Dict[str, Any] = {}
    if arms_filter is not None and not force and c2_manifest_path.exists():
        prev_m = load_verified_cache(c2_manifest_path, rfp, rfp_full, force=False)
        if prev_m is not None:
            manifest.update(prev_m.get("arms", {}))

    donor_mlp_native: Optional[Dict[int, Dict[str, torch.Tensor]]] = None
    try:
        for arm_name, scope_tag, probs_u, prompts_u, note, needs_hook in plan:
            if arms_filter is not None and arm_name not in arms_filter:
                continue
            shard_p = _shard_path_for_arm(out_dir, arm_name, len(probs_u))
            ckpt_p = _ckpt_path_for_arm(out_dir, arm_name, len(probs_u))
            cached_shard = load_verified_cache(shard_p, rfp, rfp_full, force=force)
            if cached_shard is not None:
                _log(f"Stage C2: [{arm_name}] loaded from verified cache -> {shard_p.name}")
                manifest[arm_name] = {
                    "shard_path": str(shard_p),
                    "scope": scope_tag,
                    "n": len(probs_u),
                    "routing_note": note,
                    "run_fingerprint": rfp,
                }
                continue

            # Lazy GPU VRAM lifecycle for donor_mlp_native (8.06 GiB BF16)
            if needs_hook and donor_mlp_native is None:
                donor_mlp_native = extract_donor_mlp_weights_native(donor_ad, device=device)
            elif (not needs_hook) and donor_mlp_native is not None:
                del donor_mlp_native
                donor_mlp_native = None
                cleanup_gpu_memory()

            _log(f"Stage C2: Generating [{arm_name}] ({scope_tag}, n={len(probs_u)}, note={note})...")

            def _run_gen() -> Dict[str, Any]:
                return evaluate_gsm8k_greedy_checkpointed(
                    sft_model, tokenizer, probs_u, prompts_u, device,
                    arm_name=arm_name, max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                    eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                    checkpoint_path=ckpt_p, checkpoint_every=checkpoint_every,
                    run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
                )

            if arm_name == "non_mlp_only":
                with TiedAwareStateDictSwapContext(
                    sft_model, donor_model, part["non_mlp_keys"], verify_partition_untouched=part["mlp_keys"]
                ):
                    res = _run_gen()
            elif arm_name.startswith("dare_weight_7.8_wmatch_s"):
                seed_s = int(arm_name.split("_s")[-1])
                d_deltas, _ = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=seed_s)
                gm = {
                    int(k): float(v)
                    for k, v in c1_data["calibrations"][arm_name]["per_layer_gammas"].items()
                }
                try:
                    with DAREMLPWeightContext(sft_ad, d_deltas, gamma_map=gm):
                        res = _run_gen()
                finally:
                    del d_deltas
            elif arm_name.startswith("dare_weight_7.8_s"):
                seed_s = int(arm_name.split("_s")[-1])
                d_deltas, _ = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=seed_s)
                try:
                    with DAREMLPWeightContext(sft_ad, d_deltas, gamma_map=None):
                        res = _run_gen()
                finally:
                    del d_deltas
            elif arm_name.startswith("static_rand_neuron_7.8_s"):
                seed_s = int(arm_name.split("_s")[-1])
                sm, _ = build_static_rand_neuron_masks(sft_ad.n_layers, sft_ad.d_mlp, p=STATIC_RAND_P, seed=seed_s)
                sc_map = {int(k): float(v) for k, v in c1_data["calibrations"][arm_name]["per_layer_scales"].items()}
                with UnifiedV7HookContext(
                    sft_ad, None, "static_rand_neuron",
                    donor_mlp_weights=donor_mlp_native,
                    policy="unfiltered_partition", static_mask_map=sm, scale_map=sc_map,
                    apply_perturbation=True, decode_mode=True,
                ):
                    res = _run_gen()
            elif arm_name == "zone1_full_dose":
                sc_map = {int(k): float(v) for k, v in c1_data["calibrations"]["zone1_full_dose"]["per_layer_scales"].items()}
                with UnifiedV7HookContext(
                    sft_ad, None, "zone1",
                    donor_mlp_weights=donor_mlp_native,
                    policy="unfiltered_partition", tau_map=tau_map, scale_map=sc_map,
                    apply_perturbation=True, decode_mode=True,
                ):
                    res = _run_gen()
            elif arm_name.startswith("zone1_s"):
                s_val = float(arm_name.split("_s")[-1])
                with UnifiedV7HookContext(
                    sft_ad, None, "zone1",
                    donor_mlp_weights=donor_mlp_native,
                    policy="unfiltered_partition", tau_map=tau_map,
                    scale_map={l: s_val for l in range(sft_ad.n_layers)},
                    apply_perturbation=True, decode_mode=True,
                ):
                    res = _run_gen()
            elif arm_name == "zone2_full_dose":
                sc_map = {int(k): float(v) for k, v in c1_data["calibrations"]["zone2_full_dose"]["per_layer_scales"].items()}
                with UnifiedV7HookContext(
                    sft_ad, None, "zone2",
                    donor_mlp_weights=donor_mlp_native,
                    policy="unfiltered_partition", tau_map=tau_map, scale_map=sc_map,
                    apply_perturbation=True, decode_mode=True,
                ):
                    res = _run_gen()
            elif arm_name.startswith("full_mlp_overscale_s"):
                s_val = float(arm_name.split("_s")[-1])
                with UnifiedV7HookContext(
                    sft_ad, None, "full_mlp_overscale",
                    donor_mlp_weights=donor_mlp_native,
                    policy="unfiltered_partition",
                    scale_map={l: s_val for l in range(sft_ad.n_layers)},
                    apply_perturbation=True, decode_mode=True,
                ):
                    res = _run_gen()
            else:
                raise ValueError(f"Unknown arm_name={arm_name!r}")

            payload = {
                "script_version": SCRIPT_VERSION,
                "run_fingerprint": rfp,
                "run_fingerprint_full": rfp_full,
                "arm_name": arm_name,
                "scope": scope_tag,
                "routing_note": note,
                "result": res,
            }
            atomic_write_json(shard_p, payload)
            manifest[arm_name] = {
                "shard_path": str(shard_p),
                "scope": scope_tag,
                "n": len(probs_u),
                "routing_note": note,
                "run_fingerprint": rfp,
            }
            cleanup_gpu_memory()
    finally:
        if donor_mlp_native is not None:
            del donor_mlp_native
        cleanup_gpu_memory()

    manifest_payload = {
        "stage": "c2_generate",
        "script_version": SCRIPT_VERSION,
        "run_fingerprint": rfp,
        "run_fingerprint_full": rfp_full,
        "c1_run_fingerprint": str(c1_data.get("run_fingerprint", "inline")),
        "c1_calib_hash": c1_calib_hash,
        "arms": manifest,
    }
    atomic_write_json(c2_manifest_path, manifest_payload)
    return manifest_payload


def run_stage_c3_replay_audit(
    sft_model: nn.Module,
    donor_model: nn.Module,
    c1_data: Mapping[str, Any],
    c2_manifest: Mapping[str, Any],
    v6_shards_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    pad_token_id: int = OLMO2_PAD_TOKEN_ID,
    eos_token_ids: Sequence[int] = OLMO2_EOS_TOKEN_IDS,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    n_fidelity_prompts: int = 16,
    fidelity_max_new_tokens: int = 64,
    require_all_v6_shards: bool = True,
    smoke: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage C3: True BF16-Delivered On-Policy Replay Audit across ALL new V7 arms AND all 7
    existing V6 Stage 2A shards under their TRUE V6 operators.

    Fixes Codex P0 #4, P0 #8 & Neon P0-6:
      - Loads exact V6 Stage 1B calibration (`calib_stage1b_b9274780557b217d.json` & `.pt`)
        and replays EVERY V6 shard under its true operator (`full_mlp_weight_swap` via actual BF16
        weight swap, `zone1_top7.8` with V6 tau + sym_excl, `zone2_postnorm_matched` with V6 beta_z2,
        `full_mlp_wtinterp_global_z1match` with V6 alpha_wt, `rotated_zone1_global_z1match` with V6
        Haar Q_101 + tau_tilde_101 + alpha_rot). Fails loudly if missing!
      - Logs actual `post_feedforward_layernorm` write delta on `non_mlp_only`.
      - Uses verified dependency fingerprints on C3 summary and every per-arm audit cache.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v6_shards_dir = Path(v6_shards_dir)

    # Verify all required V6 shards & V6 calibration artifacts upfront (fail loudly!)
    present_v6_shards: Dict[str, Path] = {}
    missing_v6_shards: List[str] = []
    for v6_arm in V6_STAGE2A_SHARD_NAMES:
        sp = v6_shards_dir / f"stage2a_arm_{v6_arm}_{V6_STAGE2A_FINGERPRINT}.json"
        if sp.exists():
            present_v6_shards[v6_arm] = sp
        else:
            missing_v6_shards.append(str(sp))
    if require_all_v6_shards and missing_v6_shards:
        raise FileNotFoundError(
            f"Required V6 Stage 2A shards missing in {v6_shards_dir}: {missing_v6_shards}"
        )

    need_v6_calib = any(
        a in present_v6_shards
        for a in (
            "zone1_top7.8",
            "zone2_postnorm_matched",
            "full_mlp_wtinterp_global_z1match",
            "rotated_zone1_global_z1match",
        )
    )
    v6_calib = load_v6_stage1b_calibration(v6_shards_dir, rot_seed=101) if (require_all_v6_shards or need_v6_calib) else None

    tau_pt_path = _resolve_tau_pt_path(out_dir, c1_data)
    tau_loaded = torch.load(tau_pt_path, map_location="cpu", weights_only=True)
    tau_map = {int(k): v.to(torch.float32) for k, v in tau_loaded["tau_map"].items()}
    tau_sha256 = _tensor_map_sha256(tau_map)
    c1_calib_hash = compute_c1_calib_hash(c1_data.get("calibrations", {}), tau_sha256)

    c3_fp = compute_c3_fingerprint(
        c1_data=c1_data,
        c2_manifest=c2_manifest,
        tau_sha256=tau_sha256,
        v6_calib_sha256=v6_calib["calib_sha256"] if v6_calib is not None else None,
        present_v6_arms=sorted(present_v6_shards.keys()),
        smoke=bool(smoke),
    )
    rfp = c3_fp["run_fingerprint"]
    rfp_full = c3_fp["run_fingerprint_full"]

    c3_path = out_dir / "stage_c3_replay_audit.json"
    cached_c3 = load_verified_cache(c3_path, rfp, rfp_full, force=force)
    if cached_c3 is not None:
        _log(f"Stage C3 loaded from verified cache: {c3_path.name} (fp={rfp})")
        return cached_c3

    # VRAM lifecycle: donor_model on CPU, sft_model on device
    move_model_device(donor_model, "cpu")
    move_model_device(sft_model, device)

    sft_ad = MLPAdapter.from_model(sft_model)
    donor_ad = MLPAdapter.from_model(donor_model)
    part = partition_model_state_dict_with_ties(sft_model, sft_ad)
    max_pos = int(getattr(getattr(sft_model, "config", None), "max_position_embeddings", OLMO2_MAX_POSITION_EMBEDDINGS))

    # Native-dtype CPU snapshots (2x faster H2D on BF16) + SFT post-norm snapshot for non_mlp_only!
    sft_mlp_cpu = extract_mlp_weights_cpu_native(sft_ad)
    sft_pn_cpu = extract_post_norms_cpu(sft_ad)
    donor_mlp_native = extract_donor_mlp_weights_native(donor_ad, device=device)

    try:
        # 1. Reuse verified pre-C2 Replay Fidelity Gate from C1 if present; else run now!
        if isinstance(c1_data.get("pre_c2_replay_fidelity_gate"), dict) and c1_data["pre_c2_replay_fidelity_gate"].get("passed"):
            fidelity_report = dict(c1_data["pre_c2_replay_fidelity_gate"])
            _log("Stage C3: Reusing verified Pre-C2 Replay Fidelity Gate report from Stage C1.")
        else:
            ref_v6_full = present_v6_shards.get("full_mlp_weight_swap")
            if ref_v6_full is not None:
                recs_ref = json.loads(ref_v6_full.read_text(encoding="utf-8"))["result"]["records"]
                ranked = sorted(recs_ref, key=lambda r: len(r["prompt_token_ids"]), reverse=True)
                fidelity_prompts = [list(r["prompt_token_ids"]) for r in ranked[: int(n_fidelity_prompts)]]
            else:
                first_info = next(iter(c2_manifest["arms"].values()))
                recs_ref = json.loads(Path(first_info["shard_path"]).read_text(encoding="utf-8"))["result"]["records"]
                fidelity_prompts = [list(r["prompt_token_ids"]) for r in recs_ref[: int(n_fidelity_prompts)]]
            z1_scales = {int(k): float(v) for k, v in c1_data["calibrations"]["zone1_full_dose"]["per_layer_scales"].items()}
            _log(f"Stage C3: Running Replay Fidelity Gate on n={len(fidelity_prompts)} prompts (zone1 live hook)...")
            fidelity_report = run_replay_fidelity_gate(
                sft_model,
                fidelity_prompts,
                pad_token_id,
                eos_token_ids,
                device,
                hook_ctx_factory=lambda: UnifiedV7HookContext(
                    sft_ad, None, "zone1",
                    donor_mlp_weights=donor_mlp_native,
                    policy="unfiltered_partition", tau_map=tau_map, scale_map=z1_scales,
                    apply_perturbation=True, decode_mode=True, capture_trace=True,
                ),
                max_new_tokens=int(fidelity_max_new_tokens),
                label="c3_replay_fidelity_zone1_live",
            )

        audits: Dict[str, Any] = {}

        def _audit_cached(key: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
            p = out_dir / f"stage_c3_audit_{key}.json"
            c = load_verified_cache(p, rfp, rfp_full, force=force)
            if c is not None:
                return c["audit"]
            _log(f"Stage C3: Auditing on-policy replay for [{key}]...")
            res = fn()
            atomic_write_json(
                p,
                {"run_fingerprint": rfp, "run_fingerprint_full": rfp_full, "key": key, "audit": res},
            )
            return res

        # 2. Audit ALL new V7 arms from C2 manifest (verifying each C2 shard fingerprint!)
        for arm_name, info in c2_manifest["arms"].items():
            shard_p = Path(info["shard_path"])
            exp_arm_fp = info.get("run_fingerprint") or c2_manifest.get("run_fingerprint")
            if exp_arm_fp is not None:
                shard_obj = load_verified_cache(shard_p, str(exp_arm_fp), force=False)
                if shard_obj is None:
                    raise FileNotFoundError(f"C2 arm shard missing for {arm_name!r}: {shard_p}")
            else:
                shard_obj = json.loads(shard_p.read_text(encoding="utf-8"))
            recs = shard_obj["result"]["records"]

            def _run_one(an=arm_name, rc=recs) -> Dict[str, Any]:
                if an == "non_mlp_only":
                    # Log ACTUAL post_feedforward_layernorm write delta (don't falsely stamp zero!)
                    with TiedAwareStateDictSwapContext(sft_model, donor_model, part["non_mlp_keys"]):
                        wctx = WeightSpaceReplayAuditContext(
                            sft_ad, None, donor_ad, arm_name=an,
                            sft_mlp_weights_cpu=sft_mlp_cpu,
                            sft_post_norms_cpu=sft_pn_cpu,
                            is_zero_mlp_delta=True,
                        )
                        return audit_arm_on_policy_replay(
                            sft_model, rc, pad_token_id, device, weight_audit_ctx=wctx,
                            max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                        )
                if an.startswith("dare_weight_7.8_wmatch_s"):
                    seed_s = int(an.split("_s")[-1])
                    d_deltas, _ = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=seed_s)
                    gm = {int(k): float(v) for k, v in c1_data["calibrations"][an]["per_layer_gammas"].items()}
                    try:
                        with DAREMLPWeightContext(sft_ad, d_deltas, gamma_map=gm):
                            wctx = WeightSpaceReplayAuditContext(
                                sft_ad, None, donor_ad, arm_name=an,
                                sft_mlp_weights_cpu=sft_mlp_cpu, is_zero_mlp_delta=False,
                            )
                            return audit_arm_on_policy_replay(
                                sft_model, rc, pad_token_id, device, weight_audit_ctx=wctx,
                                max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                            )
                    finally:
                        del d_deltas
                if an.startswith("dare_weight_7.8_s"):
                    seed_s = int(an.split("_s")[-1])
                    d_deltas, _ = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=seed_s)
                    try:
                        with DAREMLPWeightContext(sft_ad, d_deltas, gamma_map=None):
                            wctx = WeightSpaceReplayAuditContext(
                                sft_ad, None, donor_ad, arm_name=an,
                                sft_mlp_weights_cpu=sft_mlp_cpu, is_zero_mlp_delta=False,
                            )
                            return audit_arm_on_policy_replay(
                                sft_model, rc, pad_token_id, device, weight_audit_ctx=wctx,
                                max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                            )
                    finally:
                        del d_deltas
                if an.startswith("static_rand_neuron_7.8_s"):
                    seed_s = int(an.split("_s")[-1])
                    sm, _ = build_static_rand_neuron_masks(sft_ad.n_layers, sft_ad.d_mlp, p=STATIC_RAND_P, seed=seed_s)
                    sc_map = {int(k): float(v) for k, v in c1_data["calibrations"][an]["per_layer_scales"].items()}
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "static_rand_neuron",
                        donor_mlp_weights=donor_mlp_native,
                        policy="unfiltered_partition", static_mask_map=sm, scale_map=sc_map,
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    return audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                if an == "zone1_full_dose":
                    sc_map = {int(k): float(v) for k, v in c1_data["calibrations"]["zone1_full_dose"]["per_layer_scales"].items()}
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "zone1",
                        donor_mlp_weights=donor_mlp_native,
                        policy="unfiltered_partition", tau_map=tau_map, scale_map=sc_map,
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    return audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                if an.startswith("zone1_s"):
                    s_val = float(an.split("_s")[-1])
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "zone1",
                        donor_mlp_weights=donor_mlp_native,
                        policy="unfiltered_partition", tau_map=tau_map,
                        scale_map={l: s_val for l in range(sft_ad.n_layers)},
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    return audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                if an == "zone2_full_dose":
                    sc_map = {int(k): float(v) for k, v in c1_data["calibrations"]["zone2_full_dose"]["per_layer_scales"].items()}
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "zone2",
                        donor_mlp_weights=donor_mlp_native,
                        policy="unfiltered_partition", tau_map=tau_map, scale_map=sc_map,
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    return audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                if an.startswith("full_mlp_overscale_s"):
                    s_val = float(an.split("_s")[-1])
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "full_mlp_overscale",
                        donor_mlp_weights=donor_mlp_native,
                        policy="unfiltered_partition",
                        scale_map={l: s_val for l in range(sft_ad.n_layers)},
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    return audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                raise ValueError(f"Unhandled audit arm {an!r}")

            audits[arm_name] = _audit_cached(arm_name, _run_one)

        # 3. Audit ALL 7 existing V6 Stage 2A shards under their TRUE V6 operators!
        v6_audits: Dict[str, Any] = {}
        for v6_arm in V6_STAGE2A_SHARD_NAMES:
            if v6_arm not in present_v6_shards:
                continue
            sp = present_v6_shards[v6_arm]
            recs = json.loads(sp.read_text(encoding="utf-8"))["result"]["records"]

            def _run_v6(va=v6_arm, rc=recs) -> Dict[str, Any]:
                if va == "sft_parent":
                    wctx = WeightSpaceReplayAuditContext(
                        sft_ad, None, donor_ad, arm_name=va,
                        sft_mlp_weights_cpu=sft_mlp_cpu, is_zero_mlp_delta=True,
                    )
                    res = audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, weight_audit_ctx=wctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                    res["v6_replay_operator"] = "sft_parent_clean_baseline"
                    return res
                if va == "instruct_donor":
                    # Offload sft_model to CPU while auditing donor_model on GPU!
                    move_model_device(sft_model, "cpu")
                    move_model_device(donor_model, device)
                    try:
                        d_ad_gpu = MLPAdapter.from_model(donor_model)
                        wctx = WeightSpaceReplayAuditContext(
                            d_ad_gpu, None, d_ad_gpu, arm_name=va,
                            sft_mlp_weights_cpu=sft_mlp_cpu,
                            sft_post_norms_cpu=sft_pn_cpu,
                            is_zero_mlp_delta=False,
                        )
                        res = audit_arm_on_policy_replay(
                            donor_model, rc, pad_token_id, device, weight_audit_ctx=wctx,
                            max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                        )
                    finally:
                        move_model_device(donor_model, "cpu")
                        move_model_device(sft_model, device)
                    res["v6_replay_operator"] = "instruct_donor_full_weights"
                    return res
                if va == "full_mlp_weight_swap":
                    # Actual BF16 MLP weight swap (NOT FP32 additive hook!)
                    with TiedAwareStateDictSwapContext(
                        sft_model, donor_model, part["mlp_keys"], verify_partition_untouched=part["non_mlp_keys"]
                    ):
                        wctx = WeightSpaceReplayAuditContext(
                            sft_ad, None, donor_ad, arm_name=va,
                            sft_mlp_weights_cpu=sft_mlp_cpu, is_zero_mlp_delta=False,
                        )
                        res = audit_arm_on_policy_replay(
                            sft_model, rc, pad_token_id, device, weight_audit_ctx=wctx,
                            max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                        )
                    res["v6_replay_operator"] = "actual_bf16_full_mlp_weight_swap"
                    return res
                assert v6_calib is not None, f"V6 calibration required to replay {va!r}"
                if va == "zone1_top7.8":
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "zone1",
                        donor_mlp_weights=donor_mlp_native,
                        policy="symmetric_exclusion", tau_map=v6_calib["tau_map"],
                        scale_map={l: 1.0 for l in range(sft_ad.n_layers)},
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    res = audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                    res["v6_replay_operator"] = "v6_zone1_sym_excl_exact_tau"
                    return res
                if va == "zone2_postnorm_matched":
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "zone2",
                        donor_mlp_weights=donor_mlp_native,
                        policy="symmetric_exclusion", tau_map=v6_calib["tau_map"],
                        scale_map=v6_calib["beta_z2"],
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    res = audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                    res["v6_replay_operator"] = "v6_zone2_sym_excl_exact_tau_beta_z2"
                    return res
                if va == "full_mlp_wtinterp_global_z1match":
                    hctx = UnifiedV7HookContext(
                        sft_ad, None, "v6_full_mlp_wtinterp",
                        donor_mlp_weights=donor_mlp_native,
                        policy="symmetric_exclusion", tau_map=v6_calib["tau_map"],
                        scale_map={l: float(v6_calib["alpha_wt"]) for l in range(sft_ad.n_layers)},
                        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                    )
                    res = audit_arm_on_policy_replay(
                        sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                        max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                    )
                    res["v6_replay_operator"] = f"v6_full_mlp_wtinterp_alpha_{v6_calib['alpha_wt']}"
                    return res
                if va == "rotated_zone1_global_z1match":
                    # Generate exact V6 Haar Q_101 ON `device` (matching v6_exp2:5527 CUDA/device RNG!),
                    # offloading each layer to CPU so hook streaming uses <1 GiB peak extra VRAM.
                    q_map_cpu, rot_meta = build_v6_layer_rotations_on_device_offload_cpu(
                        sft_ad.n_layers, sft_ad.d_mlp, int(v6_calib["rot_seed"]), device
                    )
                    try:
                        hctx = UnifiedV7HookContext(
                            sft_ad, None, "v6_rotated_zone1_global",
                            donor_mlp_weights=donor_mlp_native,
                            policy="symmetric_exclusion",
                            tau_map=v6_calib["tau_map"],
                            tau_tilde_map=v6_calib["tau_tilde"],
                            q_map=q_map_cpu,
                            scale_map=v6_calib["alpha_rot"],
                            apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
                        )
                        res = audit_arm_on_policy_replay(
                            sft_model, rc, pad_token_id, device, hook_ctx=hctx,
                            max_batch_tokens=max_batch_tokens, max_bs=max_bs, max_position_embeddings=max_pos,
                        )
                    finally:
                        del q_map_cpu
                        gc.collect()
                        cleanup_gpu_memory()
                    res["v6_replay_operator"] = "v6_rotated_zone1_global_haar_s101_exact_alpha_rot"
                    res["v6_rotation_meta"] = rot_meta
                    return res
                raise ValueError(f"Unhandled V6 shard arm {va!r}")

            v6_audits[v6_arm] = _audit_cached(f"v6_{v6_arm}", _run_v6)
    finally:
        del donor_mlp_native
        cleanup_gpu_memory()

    payload = {
        "stage": "c3_replay_audit",
        "script_version": SCRIPT_VERSION,
        "run_fingerprint": rfp,
        "run_fingerprint_full": rfp_full,
        "c1_run_fingerprint": str(c1_data.get("run_fingerprint", "inline")),
        "c1_calib_hash": c1_calib_hash,
        "c2_run_fingerprint": str(c2_manifest.get("run_fingerprint", "inline")),
        "replay_fidelity_gate": fidelity_report,
        "v6_calib_used": {
            "json_path": v6_calib["json_path"],
            "pt_path": v6_calib["pt_path"],
            "calib_sha256": v6_calib["calib_sha256"],
        } if v6_calib is not None else None,
        "v7_arm_audits": audits,
        "v6_existing_shard_audits": v6_audits,
    }
    atomic_write_json(c3_path, payload)
    return payload


def run_stage_c4_score_and_decide(
    arm_records_by_name: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    existing_v6_arm_names: Set[str],
    calibration_meta_by_arm: Mapping[str, Mapping[str, Any]],
    replay_audit_by_arm: Optional[Mapping[str, Mapping[str, Any]]] = None,
    primary_tier: str = "tier2_inline_primary",
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    equiv_margin_pp: float = EQUIV_MARGIN_PP,
    alpha: float = HOLM_ALPHA,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stage C4: Score ALL new & existing arms across all 4 tiers, apply narrow primary Holm-Bonferroni
    correction (with margin-aware failure testing), compute 4-cell additivity interaction, and run
    the pre-registered 3-way verdict classifier strictly on eligible full-dose focal arms.

    Fixes Codex P0 #6 & #7 and strips Claude Sabotage Traps 3–6:
      - `is_expl = (tier == "tier2_inline_primary") and (arm in existing_v6_arm_names)` ONLY!
        Brand-new prospective V7 arms are 100% confirmatory.
      - Missing calibration defaults to `write_match_valid = False`.
      - Missing dose-matched over-scale control defaults to `overscale_intact = None` (INCONCLUSIVE).
      - Dose-matched over-scale control per focal arm (e.g. 2.7x collapse does NOT veto 1.3x zone2!).
      - Replay write ratio `[0.95, 1.05]` gates validity (flagging drift outside `[0.97, 1.03]`).
      - Narrow primary Holm family over pre-registered focal contrasts (`PRIMARY_FOCAL_HOLM_ARMS`),
        using margin-aware `margin_deficit_p` for `vs_full_mlp` failure tests!
    """
    assert "sft_parent" in arm_records_by_name and "full_mlp_weight_swap" in arm_records_by_name, (
        "sft_parent and full_mlp_weight_swap are required reference arms for Stage C4"
    )

    scored: Dict[str, Dict[str, Any]] = {
        name: score_records_4tier(recs) for name, recs in arm_records_by_name.items()
    }

    # Evaluate overscale damage control integrity (against full_mlp_weight_swap on matched subset)
    overscale_integrity: Dict[str, Any] = {}
    for name in sorted(arm_records_by_name.keys()):
        if not name.startswith("full_mlp_overscale_s"):
            continue
        pids = scored[name]["problem_ids"]
        ref_full = _align_arm_records_to_subset(arm_records_by_name["full_mlp_weight_swap"], pids)
        ref_full_sc = score_records_4tier(ref_full)
        c_ov = paired_contrast_stats(
            scored[name]["correct_by_tier"][primary_tier],
            ref_full_sc["correct_by_tier"][primary_tier],
            n_boot=n_boot,
            seed=seed,
            margin_pp=equiv_margin_pp,
        )
        overscale_integrity[name] = evaluate_overscale_damage_control_integrity(
            c_ov, arm_records_by_name[name], max_drop_pp=equiv_margin_pp
        )

    # All non-reference arms
    non_ref_arms = [
        name
        for name in sorted(arm_records_by_name.keys())
        if name not in ("sft_parent", "instruct_donor", "full_mlp_weight_swap")
    ]
    primary_holm_set = set(PRIMARY_FOCAL_HOLM_ARMS)
    primary_arms_present = [a for a in non_ref_arms if a in primary_holm_set]
    descriptive_arms_present = [a for a in non_ref_arms if a not in primary_holm_set]

    contrasts_by_tier: Dict[str, Dict[str, Any]] = {}
    descriptive_contrasts_by_tier: Dict[str, Dict[str, Any]] = {}
    primary_holm_families_by_tier: Dict[str, List[str]] = {}

    for tier in TIER_NAMES:
        raw_vs_sft: Dict[str, Dict[str, Any]] = {}
        raw_vs_full: Dict[str, Dict[str, Any]] = {}
        primary_p_family: Dict[str, float] = {}
        descriptive_p_family: Dict[str, float] = {}

        for idx, arm in enumerate(non_ref_arms):
            pids = scored[arm]["problem_ids"]
            sft_sub = score_records_4tier(_align_arm_records_to_subset(arm_records_by_name["sft_parent"], pids))
            full_sub = score_records_4tier(
                _align_arm_records_to_subset(arm_records_by_name["full_mlp_weight_swap"], pids)
            )
            cs = paired_contrast_stats(
                scored[arm]["correct_by_tier"][tier],
                sft_sub["correct_by_tier"][tier],
                n_boot=n_boot,
                seed=seed + 2 * idx,
                margin_pp=equiv_margin_pp,
            )
            cf = paired_contrast_stats(
                scored[arm]["correct_by_tier"][tier],
                full_sub["correct_by_tier"][tier],
                n_boot=n_boot,
                seed=seed + 2 * idx + 1,
                margin_pp=equiv_margin_pp,
            )
            # ONLY legacy V6 arms are post-hoc exploratory under tier2_inline_primary!
            # Brand-new prospective V7 arms compared against locked reference baselines are 100% confirmatory!
            is_expl = (tier == "tier2_inline_primary") and (arm in existing_v6_arm_names)
            cs["existing_shard_comparison_exploratory"] = bool(is_expl)
            cf["existing_shard_comparison_exploratory"] = bool(is_expl)

            in_primary = arm in primary_holm_set
            cs["holm_family"] = "primary_focal" if in_primary else "descriptive_non_primary"
            cf["holm_family"] = "primary_focal" if in_primary else "descriptive_non_primary"

            raw_vs_sft[arm] = cs
            raw_vs_full[arm] = cf

            if in_primary:
                primary_p_family[f"{arm}__vs__sft"] = cs["exact_mcnemar_p"]
                if is_eligible_full_dose_focal_arm(arm):
                    primary_p_family[f"{arm}__vs__full_mlp_margin"] = cf["margin_deficit_p"]
            else:
                descriptive_p_family[f"{arm}__vs__sft"] = cs["exact_mcnemar_p"]
                descriptive_p_family[f"{arm}__vs__full_mlp_margin"] = cf["margin_deficit_p"]

        primary_holm = holm_bonferroni_adjust(primary_p_family)
        descriptive_holm = holm_bonferroni_adjust(descriptive_p_family)
        primary_holm_families_by_tier[tier] = sorted(primary_p_family.keys())

        for arm in non_ref_arms:
            if arm in primary_holm_set:
                raw_vs_sft[arm]["holm_p"] = primary_holm[f"{arm}__vs__sft"]
                if f"{arm}__vs__full_mlp_margin" in primary_holm:
                    raw_vs_full[arm]["holm_margin_p"] = primary_holm[f"{arm}__vs__full_mlp_margin"]
                    raw_vs_full[arm]["holm_p"] = primary_holm[f"{arm}__vs__full_mlp_margin"]
                else:
                    # non_mlp_only vs full_mlp is descriptive (not a localized full-dose failure test)
                    raw_vs_full[arm]["holm_margin_p"] = raw_vs_full[arm]["margin_deficit_p"]
                    raw_vs_full[arm]["holm_p"] = raw_vs_full[arm]["exact_mcnemar_p"]
            else:
                raw_vs_sft[arm]["holm_p"] = descriptive_holm[f"{arm}__vs__sft"]
                raw_vs_full[arm]["holm_margin_p"] = descriptive_holm[f"{arm}__vs__full_mlp_margin"]
                raw_vs_full[arm]["holm_p"] = descriptive_holm[f"{arm}__vs__full_mlp_margin"]

        contrasts_by_tier[tier] = {
            "vs_sft_parent": raw_vs_sft,
            "vs_full_mlp_weight_swap": raw_vs_full,
        }
        descriptive_contrasts_by_tier[tier] = {
            "vs_sft_parent": {a: raw_vs_sft[a] for a in descriptive_arms_present},
            "vs_full_mlp_weight_swap": {a: raw_vs_full[a] for a in descriptive_arms_present},
        }

    # Pre-registered 3-way verdict strictly for eligible full-dose focal arms
    verdicts: Dict[str, Any] = {}
    for arm in non_ref_arms:
        eligible = is_eligible_full_dose_focal_arm(arm)
        cmeta = calibration_meta_by_arm.get(arm)
        has_calib = cmeta is not None and isinstance(cmeta, Mapping) and len(cmeta) > 0
        dose_infeas = bool(cmeta.get("dose_infeasible_unresolved", False)) if has_calib else False
        # Missing calibration ALWAYS defaults to False (affirmative evidence required!)
        wm_valid = bool(cmeta.get("write_match_valid", False)) if has_calib else False

        is_canonical_dare = arm.startswith("dare_weight_7.8_s") and ("wmatch" not in arm)
        if is_canonical_dare or not eligible:
            wm_valid = False

        # On-policy replay write ratio check (gates validity on eligible focal arms when replay audit exists!)
        replay_ratio: Optional[float] = None
        replay_write_valid: Optional[bool] = None
        replay_write_drift_flagged: Optional[bool] = None
        if replay_audit_by_arm is not None and arm in replay_audit_by_arm and "full_mlp_weight_swap" in replay_audit_by_arm:
            ref_w = float(replay_audit_by_arm["full_mlp_weight_swap"].get("macro_delivered_bf16_write_rms", 0.0))
            arm_w = float(replay_audit_by_arm[arm].get("macro_delivered_bf16_write_rms", 0.0))
            if ref_w > 1e-12:
                replay_ratio = arm_w / ref_w
                replay_write_valid = bool(REPLAY_WRITE_GATE_LO <= replay_ratio <= REPLAY_WRITE_GATE_HI)
                replay_write_drift_flagged = bool(not (WRITE_MATCH_LO <= replay_ratio <= WRITE_MATCH_HI))

        # Dose-matched over-scale damage control (None if missing -> INCONCLUSIVE, never True!)
        matched_ctrl_name, arm_median_scale = select_dose_matched_overscale_control(arm, cmeta)
        if matched_ctrl_name is not None and matched_ctrl_name in overscale_integrity:
            arm_overscale_intact: Optional[bool] = bool(overscale_integrity[matched_ctrl_name]["intact"])
        else:
            arm_overscale_intact = None

        if is_canonical_dare:
            arm_cat = "canonical_parameter_retention_baseline_unmatched_write"
        elif arm == "non_mlp_only":
            arm_cat = "non_mlp_complement_baseline"
        elif arm.startswith("full_mlp_overscale"):
            arm_cat = "overscale_damage_control"
        elif arm.startswith("zone1_s"):
            arm_cat = "zone1_dose_curve_intermediate"
        elif arm in existing_v6_arm_names:
            arm_cat = "legacy_v6_underdose_or_bridge_arm"
        elif eligible:
            arm_cat = "full_dose_write_matched_focal_arm"
        else:
            arm_cat = "descriptive_other_arm"

        if eligible:
            v_primary = classify_arm_verdict(
                arm_vs_sft=contrasts_by_tier[primary_tier]["vs_sft_parent"][arm],
                arm_vs_full_mlp=contrasts_by_tier[primary_tier]["vs_full_mlp_weight_swap"][arm],
                write_match_valid=wm_valid,
                dose_infeasible_unresolved=dose_infeas,
                full_mlp_overscale_intact=arm_overscale_intact,
                replay_write_valid=replay_write_valid,
                equiv_margin_pp=equiv_margin_pp,
                alpha=alpha,
            )
            v_t1 = classify_arm_verdict(
                arm_vs_sft=contrasts_by_tier["tier1_strict_anchored"]["vs_sft_parent"][arm],
                arm_vs_full_mlp=contrasts_by_tier["tier1_strict_anchored"]["vs_full_mlp_weight_swap"][arm],
                write_match_valid=wm_valid,
                dose_infeasible_unresolved=dose_infeas,
                full_mlp_overscale_intact=arm_overscale_intact,
                replay_write_valid=replay_write_valid,
                equiv_margin_pp=equiv_margin_pp,
                alpha=alpha,
            )
        else:
            na_v = {
                "verdict": "NOT_APPLICABLE_NON_FOCAL_OR_BASELINE",
                "reason": f"arm_category={arm_cat} is outside the eligible full-dose localized focal arm whitelist",
                "scope_note": "Descriptive baseline, intermediate dose-curve point, damage control, or V6 bridge shard.",
            }
            v_primary = dict(na_v)
            v_t1 = dict(na_v)

        verdicts[arm] = {
            "arm_category": arm_cat,
            "eligible_full_dose_focal_arm": bool(eligible),
            "in_primary_holm_family": bool(arm in primary_holm_set),
            "has_calibration_record": bool(has_calib),
            "write_match_valid": bool(wm_valid),
            "dose_infeasible_unresolved": bool(dose_infeas),
            "arm_median_scale": arm_median_scale,
            "matched_overscale_control": matched_ctrl_name,
            "matched_overscale_control_intact": arm_overscale_intact,
            "realized_replay_write_ratio_vs_full_mlp": replay_ratio,
            "replay_write_valid": replay_write_valid,
            "replay_write_drift_flagged": replay_write_drift_flagged,
            "primary_tier": primary_tier,
            "verdict_primary_tier": v_primary,
            "verdict_tier1_strict": v_t1,
        }

    # Optional pooled multi-seed summary for DARE-wmatch & static_rand_neuron when >= 2 seeds present
    pooled_multiseed_summaries: Dict[str, Any] = {}
    for family_prefix in ("dare_weight_7.8_wmatch_s", "static_rand_neuron_7.8_s"):
        fam_arms = sorted(a for a in non_ref_arms if a.startswith(family_prefix))
        if len(fam_arms) >= 2:
            # Find common problem_id intersection across seeds
            common_pids = [
                pid
                for pid in scored[fam_arms[0]]["problem_ids"]
                if all(pid in set(scored[a]["problem_ids"]) for a in fam_arms[1:])
            ]
            if common_pids:
                per_seed_acc = []
                per_seed_vs_full = []
                for a in fam_arms:
                    sub_sc = score_records_4tier(_align_arm_records_to_subset(arm_records_by_name[a], common_pids))
                    per_seed_acc.append(sub_sc["summaries"][primary_tier]["pass_at_1_pp"])
                    per_seed_vs_full.append(contrasts_by_tier[primary_tier]["vs_full_mlp_weight_swap"][a]["point_diff_pp"])
                pooled_multiseed_summaries[family_prefix.rstrip("_s")] = {
                    "seeds": fam_arms,
                    "n_common_problems": len(common_pids),
                    "primary_tier": primary_tier,
                    "mean_pass_at_1_pp": float(np.mean(per_seed_acc)),
                    "sd_pass_at_1_pp": float(np.std(per_seed_acc, ddof=1)),
                    "mean_diff_vs_full_mlp_pp": float(np.mean(per_seed_vs_full)),
                    "sd_diff_vs_full_mlp_pp": float(np.std(per_seed_vs_full, ddof=1)),
                }

    # 4-cell additivity interaction across all 4 tiers (if all 4 cells present)
    four_cell_by_tier: Dict[str, Any] = {}
    if all(k in arm_records_by_name for k in ("sft_parent", "full_mlp_weight_swap", "non_mlp_only", "instruct_donor")):
        ref_pids = scored["non_mlp_only"]["problem_ids"]
        sft_4 = score_records_4tier(_align_arm_records_to_subset(arm_records_by_name["sft_parent"], ref_pids))
        mlp_4 = score_records_4tier(_align_arm_records_to_subset(arm_records_by_name["full_mlp_weight_swap"], ref_pids))
        nm_4 = scored["non_mlp_only"]
        ins_4 = score_records_4tier(_align_arm_records_to_subset(arm_records_by_name["instruct_donor"], ref_pids))
        for tier in TIER_NAMES:
            four_cell_by_tier[tier] = compute_4cell_additivity_interaction(
                sft_4["correct_by_tier"][tier],
                mlp_4["correct_by_tier"][tier],
                nm_4["correct_by_tier"][tier],
                ins_4["correct_by_tier"][tier],
                n_boot=n_boot,
                seed=seed + 999,
            )

    all_overscale_intact: Optional[bool] = (
        all(v["intact"] for v in overscale_integrity.values()) if overscale_integrity else None
    )

    report = {
        "stage": "c4_score_decide",
        "script_version": SCRIPT_VERSION,
        "primary_tier": primary_tier,
        "equiv_margin_pp": float(equiv_margin_pp),
        "holm_alpha": float(alpha),
        "bootstrap_B": int(n_boot),
        "bootstrap_seed": int(seed),
        "existing_v6_arms": sorted(existing_v6_arm_names),
        "primary_holm_arms": primary_arms_present,
        "primary_holm_families_by_tier": primary_holm_families_by_tier,
        "existing_shard_comparison_exploratory_note": (
            "ONLY legacy V6 arms (arm in existing_v6_arms) under tier2_inline_primary are flagged "
            "existing_shard_comparison_exploratory=True; brand-new prospective V7 arms compared "
            "against locked bit-exact reference baselines are 100% confirmatory."
        ),
        "arm_4tier_summaries": {name: sc["summaries"] for name, sc in scored.items()},
        "overscale_damage_control_integrity": overscale_integrity,
        "all_overscale_controls_intact": all_overscale_intact,
        "contrasts_by_tier": contrasts_by_tier,
        "descriptive_contrasts_by_tier": descriptive_contrasts_by_tier,
        "pooled_multiseed_summaries": pooled_multiseed_summaries,
        "verdicts": verdicts,
        "four_cell_additivity_by_tier": four_cell_by_tier,
    }
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report


# ---------------------------------------------------------------------------
# 12. CLI & Main Driver
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V7 Kill-Test C: Full-Dose Localization, DARE, Non-MLP & Replay Audit (OLMo-2 GSM8K)"
    )
    p.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages from {c0_parity,c1_calib_dev,c2_generate,c3_replay_audit,c4_score_decide} or 'all'",
    )
    p.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Optional comma-separated arm names subset for c2_generate",
    )
    p.add_argument("--v6-shards-dir", type=Path, default=DEFAULT_V6_SHARDS_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--dare-full-all-seeds", action="store_true", help="Run all 3 DARE & DARE-wmatch seeds at n=1,287")
    p.add_argument("--static-rand-full-all-seeds", action="store_true", help="Run all 3 static_rand seeds at n=1,287")
    p.add_argument("--include-descriptive-kl128", action="store_true", help="Compute optional descriptive FP64 KL on kl=[0:128]")
    p.add_argument("--decode-bs", type=int, default=DEFAULT_DECODE_BS)
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--checkpoint-every", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--allow-cross-gpu-parity",
        action="store_true",
        help=(
            "Explicit opt-in to allow cross-GPU BF16 parity (>=95%% seq match & <=1 acc diff) "
            "in Stage C0 ONLY when detected CUDA GPU differs from V6's recorded RTX PRO 6000"
        ),
    )
    p.add_argument("--smoke", action="store_true", help="Small isolated smoke run under out_dir/smoke")
    p.add_argument("--force", action="store_true", help="Ignore existing cached outputs and recompute")
    return p.parse_args(argv)


def parse_stages_arg(stages_str: str) -> List[str]:
    raw = stages_str.strip().lower()
    if raw == "all":
        return list(VALID_V7_C_STAGES)
    stages = [s.strip() for s in raw.split(",") if s.strip()]
    for s in stages:
        if s not in VALID_V7_C_STAGES:
            raise ValueError(f"Unknown stage {s!r}; valid: {VALID_V7_C_STAGES}")
    return stages


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    stages = parse_stages_arg(args.stages)
    arms_filter = (
        {a.strip() for a in args.arms.split(",") if a.strip()}
        if args.arms
        else None
    )
    out_dir = resolve_effective_out_dir(args.out_dir, smoke=bool(args.smoke))
    out_dir.mkdir(parents=True, exist_ok=True)
    v6_shards_dir = Path(args.v6_shards_dir)
    device = torch.device(args.device)

    hw_meta = enforce_pure_fp32_no_tf32()
    _log(f"Starting V7 Kill-Test C ({SCRIPT_VERSION}) | stages={stages} | out_dir={out_dir} | device={device}")
    _log(f"Precision hygiene: {json.dumps(hw_meta)} | git={get_git_provenance()}")

    n_dev = 8 if args.smoke else 32
    n_pass = 64 if args.smoke else 1287
    n_kl = 16 if args.smoke else 128
    decode_bs = int(args.decode_bs)
    n_sub = min(n_pass, decode_bs) if args.smoke else FIXED_SUBSET_N
    max_new_tokens = 64 if args.smoke else int(args.max_new_tokens)

    from datasets import load_dataset
    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    rows = [{"question": str(ds_test[i]["question"]), "answer": str(ds_test[i]["answer"])} for i in range(len(ds_test))]
    splits = build_v7_exp_c_splits(
        rows, seed=42, n_dev=n_dev, n_kl=n_kl, n_pass=n_pass,
        n_subset=n_sub, subset_seed=FIXED_SUBSET_SEED, decode_bs=decode_bs,
    )

    need_models = any(s in stages for s in ("c0_parity", "c1_calib_dev", "c2_generate", "c3_replay_audit"))
    sft_model: Optional[nn.Module] = None
    donor_model: Optional[nn.Module] = None
    tokenizer: Any = None
    eos_ids = OLMO2_EOS_TOKEN_IDS
    pad_id = OLMO2_PAD_TOKEN_ID

    if need_models:
        from transformers import AutoTokenizer

        d_info = OLMO2_CHECKPOINTS["instruct"]
        p_info = OLMO2_CHECKPOINTS["sft"]
        tokenizer = AutoTokenizer.from_pretrained(d_info["repo_id"], revision=d_info["revision"])
        tok_meta = resolve_and_verify_olmo2_special_tokens(tokenizer)
        eos_ids = tuple(tok_meta["eos_token_ids"])
        pad_id = int(tok_meta["pad_token_id"])

        load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        # Load sft_model on GPU and donor_model on CPU so both 7B models are NEVER resident on GPU together!
        sft_model = _load_hf_model(p_info["repo_id"], p_info["revision"], device=device, dtype=load_dtype)
        donor_model = _load_hf_model(d_info["repo_id"], d_info["revision"], device=torch.device("cpu"), dtype=load_dtype)

    try:
        if "c0_parity" in stages:
            assert sft_model is not None and donor_model is not None
            v6_full = v6_shards_dir / f"stage2a_arm_full_mlp_weight_swap_{V6_STAGE2A_FINGERPRINT}.json"
            c0_rep = run_stage_c0_parity_gate(
                sft_model, donor_model, tokenizer, splits["pass_problems"], v6_full, device,
                n_parity=min(PARITY_GATE_N, len(splits["pass_problems"])),
                decode_bs=decode_bs, max_new_tokens=max_new_tokens,
                eos_token_ids=eos_ids, pad_token_id=pad_id,
                smoke_prefix_mode=bool(args.smoke),
                allow_cross_gpu_bf16_parity=bool(args.allow_cross_gpu_parity),
            )
            atomic_write_json(out_dir / "stage_c0_parity.json", c0_rep)
            _log(
                f"Stage C0 Parity Gate PASSED ({c0_rep['parity_mode']}): "
                f"{c0_rep['n_gen_diffs']}/{c0_rep['n_checked']} gen diffs, "
                f"acc_diff={c0_rep['parsed_acc_diff_tier2']}!"
            )
            cleanup_gpu_memory()

        need_c1_upstream = any(s in stages for s in ("c2_generate", "c3_replay_audit", "c4_score_decide"))
        need_c2_upstream = any(s in stages for s in ("c3_replay_audit", "c4_score_decide"))
        need_c3_upstream = "c4_score_decide" in stages

        c1_data: Optional[Dict[str, Any]] = None
        c1_path = out_dir / "stage_c1_calib_and_dev_screen.json"
        if "c1_calib_dev" in stages:
            assert sft_model is not None and donor_model is not None
            c1_data = run_stage_c1_calib_and_dev_screen(
                sft_model, donor_model, tokenizer, splits, out_dir, device,
                decode_bs=min(decode_bs, n_dev), max_new_tokens=max_new_tokens,
                eos_token_ids=eos_ids, pad_token_id=pad_id,
                include_descriptive_kl128=bool(args.include_descriptive_kl128),
                v6_shards_dir=v6_shards_dir,
                n_fidelity_prompts=4 if args.smoke else 16,
                fidelity_max_new_tokens=min(max_new_tokens, 64),
                smoke=bool(args.smoke),
                force=bool(args.force),
            )
            cleanup_gpu_memory()
        elif need_c1_upstream and (c1_path.exists() or any(s in stages for s in ("c2_generate", "c3_replay_audit"))):
            c1_data = load_verified_c1_artifact(
                out_dir,
                splits=splits,
                max_new_tokens=max_new_tokens,
                include_descriptive_kl128=bool(args.include_descriptive_kl128),
                smoke=bool(args.smoke),
                sft_model=sft_model,
            )
            _log(f"Resumed Stage C1 from verified artifact: {c1_path.name} (fp={c1_data['run_fingerprint']})")

        c2_manifest: Optional[Dict[str, Any]] = None
        c2_path = out_dir / "stage_c2_manifest.json"
        if "c2_generate" in stages:
            assert sft_model is not None and donor_model is not None and c1_data is not None
            c2_manifest = run_stage_c2_generate(
                sft_model, donor_model, tokenizer, splits, c1_data, out_dir, device,
                decode_bs=decode_bs, max_new_tokens=max_new_tokens,
                eos_token_ids=eos_ids, pad_token_id=pad_id,
                checkpoint_every=int(args.checkpoint_every),
                dare_full_all_seeds=bool(args.dare_full_all_seeds),
                static_rand_full_all_seeds=bool(args.static_rand_full_all_seeds),
                arms_filter=arms_filter,
                smoke=bool(args.smoke),
                force=bool(args.force),
            )
            cleanup_gpu_memory()
        elif need_c2_upstream and (c2_path.exists() or "c3_replay_audit" in stages):
            if c1_data is None:
                raise FileNotFoundError(
                    f"Cannot resume verified Stage C2 ({c2_path}) without verified upstream Stage C1 ({c1_path})"
                )
            c2_manifest = load_verified_c2_manifest(
                out_dir,
                splits=splits,
                c1_data=c1_data,
                decode_bs=decode_bs,
                max_new_tokens=max_new_tokens,
                smoke=bool(args.smoke),
            )
            _log(f"Resumed Stage C2 from verified manifest: {c2_path.name} (fp={c2_manifest['run_fingerprint']})")

        c3_data: Optional[Dict[str, Any]] = None
        c3_path = out_dir / "stage_c3_replay_audit.json"
        if "c3_replay_audit" in stages:
            assert sft_model is not None and donor_model is not None and c1_data is not None and c2_manifest is not None
            c3_data = run_stage_c3_replay_audit(
                sft_model, donor_model, c1_data, c2_manifest, v6_shards_dir, out_dir, device,
                pad_token_id=pad_id, eos_token_ids=eos_ids,
                n_fidelity_prompts=4 if args.smoke else 16,
                fidelity_max_new_tokens=min(max_new_tokens, 64),
                require_all_v6_shards=True,
                smoke=bool(args.smoke),
                force=bool(args.force),
            )
            cleanup_gpu_memory()
        elif need_c3_upstream and c3_path.exists():
            if c1_data is None or c2_manifest is None:
                raise FileNotFoundError(
                    f"Cannot resume verified Stage C3 ({c3_path}) without verified upstream Stage C1 & C2 artifacts"
                )
            c3_data = load_verified_c3_artifact(
                out_dir,
                c1_data=c1_data,
                c2_manifest=c2_manifest,
                v6_shards_dir=v6_shards_dir,
                smoke=bool(args.smoke),
                require_all_v6_shards=True,
            )
            _log(f"Resumed Stage C3 from verified artifact: {c3_path.name} (fp={c3_data['run_fingerprint']})")

        if "c4_score_decide" in stages:
            arm_recs: Dict[str, Sequence[Mapping[str, Any]]] = {}
            existing_v6: Set[str] = set()
            for v6_arm in V6_STAGE2A_SHARD_NAMES:
                sp = v6_shards_dir / f"stage2a_arm_{v6_arm}_{V6_STAGE2A_FINGERPRINT}.json"
                if sp.exists():
                    arm_recs[v6_arm] = json.loads(sp.read_text(encoding="utf-8"))["result"]["records"]
                    existing_v6.add(v6_arm)
            if c2_manifest is not None:
                c2_rfp = c2_manifest.get("run_fingerprint")
                c2_rfp_full = c2_manifest.get("run_fingerprint_full")
                for arm_name, info in c2_manifest["arms"].items():
                    sp = Path(info["shard_path"])
                    if sp.exists():
                        if c2_rfp is not None:
                            s_obj = load_verified_cache(sp, str(c2_rfp), c2_rfp_full, force=False)
                            assert s_obj is not None
                        else:
                            s_obj = json.loads(sp.read_text(encoding="utf-8"))
                        arm_recs[arm_name] = s_obj["result"]["records"]

            calib_meta = c1_data.get("calibrations", {}) if c1_data is not None else {}
            replay_map: Dict[str, Mapping[str, Any]] = {}
            if c3_data is not None:
                replay_map.update(c3_data.get("v6_existing_shard_audits", {}))
                replay_map.update(c3_data.get("v7_arm_audits", {}))

            c4_rep = run_stage_c4_score_and_decide(
                arm_recs,
                existing_v6_arm_names=existing_v6,
                calibration_meta_by_arm=calib_meta,
                replay_audit_by_arm=replay_map if replay_map else None,
                out_path=out_dir / "stage_c4_decision_report.json",
            )
            _log(f"Stage C4 complete -> {out_dir / 'stage_c4_decision_report.json'}")
            for arm, v in c4_rep["verdicts"].items():
                _log(f"  Verdict [{arm:30s}]: {v['verdict_primary_tier']['verdict']}")
    finally:
        if sft_model is not None:
            del sft_model
        if donor_model is not None:
            del donor_model
        cleanup_gpu_memory()


if __name__ == "__main__":
    main()
