"""Gate-2 CPU unit & end-to-end tests for Experiment 17B (Working von Neumann Language Machine)."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

import studies.borrowed_geometry.experiments.exp17b_von_neumann as exp17b_cli_mod
from studies.borrowed_geometry.experiments.exp17b_von_neumann import main as exp17b_cli_main
from studies.borrowed_geometry.lib.backbones import (
    _SafetensorsCheckpoint,
    _ZeroMLP,
    _replace_layer_mlp_with_zero,
)
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import _param_sha256
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    CarvingCurveRow,
    validate_exp17_payload,
)
from studies.borrowed_geometry.lib.exp17b_von_neumann import (
    CURATED_ROM_TRIVIA_100,
    STEM_MCQ_60,
    DryCausalLM,
    MultiCartridgeSlot,
    MultiTokenBenchmarkItem,
    SparseGatedRomCartridge,
    _score_multitoken_items_with_samples,
    apply_calibration_state,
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
    run_dense_lora_baseline,
    run_in_context_rag_baseline,
    sparse_topk_kl_loss,
    train_isolated_rom_cartridge,
)


# ---------------------------------------------------------------------------
# Helpers: Sharded Safetensors Saver & Trap-Rich Mock BPE Tokenizer
# ---------------------------------------------------------------------------

def _save_sharded_hf_ckpt(
    model: nn.Module,
    out_dir: Path,
    *,
    separate_lm_head_shard: bool = False,
    omit_lm_head: bool = False,
) -> tuple[Path, dict[str, str]]:
    """Save HF config + sharded safetensors, optionally placing ``lm_head.weight`` in its own shard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    if omit_lm_head:
        sd.pop("lm_head.weight", None)

    weight_map: dict[str, str] = {}
    if separate_lm_head_shard and "lm_head.weight" in sd:
        lm_w = sd.pop("lm_head.weight")
        lm_shard = "model-00003-of-00003.safetensors"
        save_file({"lm_head.weight": lm_w}, str(out_dir / lm_shard))
        weight_map["lm_head.weight"] = lm_shard
        other_keys = sorted(sd.keys())
        mid = len(other_keys) // 2
        for si, part in enumerate((other_keys[:mid], other_keys[mid:])):
            fname = f"model-{si + 1:05d}-of-00003.safetensors"
            save_file({k: sd[k] for k in part}, str(out_dir / fname))
            for k in part:
                weight_map[k] = fname
    else:
        keys = sorted(sd.keys())
        mid = len(keys) // 2
        for si, part in enumerate((keys[:mid], keys[mid:])):
            fname = f"model-{si + 1:05d}-of-00002.safetensors"
            save_file({k: sd[k] for k in part}, str(out_dir / fname))
            for k in part:
                weight_map[k] = fname

    with (out_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as fh:
        json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, fh)
    return out_dir, weight_map


class _MockBPETokenizer17B:
    """Deterministic BPE mock with left-, right-, newline-, trivia-, and multi-token traps."""

    def __init__(self, n_clean_words: int = 160, bos_token_id: int | None = 0):
        self.bos_token_id = bos_token_id
        self.eos_token_id = 1
        self.pad_token_id = 2
        self.unk_token_id = 3
        self.all_special_ids = [i for i in (bos_token_id, 1, 2, 3) if i is not None]

        base_tokens = [
            (0, "<bos>"),
            (1, "<eos>"),
            (2, "<pad>"),
            (3, "<unk>"),
            (4, " ->"),
            (5, " =>"),
            (6, " ==>"),
            (7, "\n"),
            (8, "maps to"),
            (9, " corresponds to"),
            (10, "corresponds to"),
            (11, "links to"),
            (12, "resolves to"),
            (13, "is"),
            (14, " is"),
            (15, "into"),
            (16, "to"),
            (17, "Rule:"),
            (18, "Fact:"),
            (19, "Entry:"),
            (20, "Lookup:"),
            (21, "Record:"),
            (22, "Chain:"),
            (23, "Answer:"),
            (24, "Entity:"),
            (25, "Given"),
            (26, "Note:"),
            (27, " maps"),
            (28, "."),
            (29, " :"),
            (30, "?"),
            (31, ","),
            (32, " Yes"),
            (33, " No"),
            (34, " A"),
            (35, " B"),
            (36, " C"),
            (37, " D"),
            (38, "A"),
            (39, "B"),
            (40, "C"),
            (41, "D"),
            (42, "The value of"),
            (43, "In this world,"),
            (44, " the target is"),
            (45, " transforms into"),
            (46, "What does"),
            (47, " point to?"),
            (48, " Answer:"),
            (49, "Passage:"),
            (50, "Question:"),
            (51, " Where is"),
            (52, "Where is"),
            (53, " moved to"),
            (54, " is held by"),
            (55, " implies"),
            (56, " true."),
            (57, " false."),
            (58, " Contradiction?"),
            (59, " "),
            (60, " maps to"),
            (61, " links to"),
            (62, " resolves to"),
            (63, "of"),
            (64, "was"),
            (65, "by"),
            (66, "does"),
            (67, "implies"),
            (68, " was"),
            (69, " moved"),
            (70, " corresponds"),
            (71, " links"),
            (72, " transforms"),
            (73, " resolves"),
            (74, " point"),
            # Multi-token collision trap: " Hg" tokenizes into [" H", "g"] while " H" is [" H"]!
            (75, " H"),
            (76, "g"),
            # Intentional BPE boundary traps (ALL MUST BE REJECTED):
            (77, " Paris"),             # trivia answer trap
            (78, " Helsinki"),          # extra trivia-100 answer trap
            (79, "nospace"),            # no leading space trap
            (80, " leftmerge"),         # left boundary merge trap
            (81, " -> leftmerge"),      # merged left token
            (82, " rightdot"),          # right boundary "." trap
            (83, " rightdot."),         # merged right "." token
            (84, " rightarrow"),        # right boundary " ->" trap
            (85, " rightarrow ->"),     # merged right " ->" token
            (86, " rightmaps"),         # right boundary " maps" trap
            (87, " rightmaps maps"),    # merged right " maps" token
            (88, " rightis"),           # right boundary " is" trap
            (89, " rightis is"),        # merged right " is" token
            (90, " nltrap"),            # newline-Rule left trap
            (91, "\nRule: nltrap"),     # merged \nRule: token
            (92, "\n "),                # byte-level ĊĠ trap
            (93, " rightwas"),          # right boundary " was" trap
            (94, " rightwas was"),      # merged right " was" token
            (95, " notetrap"),          # \nNote: trap
            (96, "\nNote: notetrap"),   # merged \nNote: token
        ]
        self.id_to_str: dict[int, str] = {i: s for i, s in base_tokens}
        self.trap_ids = set(range(77, 97))
        self.newline_space_merge_id = 92
        self.tok_space_H = 75
        self.tok_g = 76
        self.tok_dot = 28

        nxt = 97
        for i in range(n_clean_words):
            w = []
            v = i
            for _ in range(5):
                w.append(chr(ord("a") + (v % 26)))
                v //= 26
            self.id_to_str[nxt] = " " + "".join(reversed(w))
            nxt += 1

        self.str_to_id: dict[str, int] = {s: i for i, s in self.id_to_str.items()}
        self._sorted_strs = sorted(self.str_to_id.keys(), key=len, reverse=True)

    def __len__(self) -> int:
        return len(self.id_to_str)

    def decode(self, ids: list[int], clean_up_tokenization_spaces: bool = False) -> str:
        del clean_up_tokenization_spaces
        return "".join(self.id_to_str.get(int(i), "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = [self.bos_token_id] if (add_special_tokens and self.bos_token_id is not None) else []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for s in self._sorted_strs:
                if s and text.startswith(s, i):
                    out.append(self.str_to_id[s])
                    i += len(s)
                    matched = True
                    break
            if not matched:
                out.append(self.unk_token_id)
                i += 1
        return out

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True) -> dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


# ---------------------------------------------------------------------------
# Test 1: Zero-Copy Streaming Carved Loader & Trap-Auditor Invariants
# ---------------------------------------------------------------------------

def test_streaming_carved_loader_zero_copy_and_exact_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1A. Synthetic Qwen3MoeForCausalLM (6L, H=32, 4 experts, top_k=2, untied lm_head, output_router_logits=True!)
    torch.manual_seed(1701)
    q3_cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        tie_word_embeddings=False,
        output_router_logits=True,  # Intentionally True on disk -> loader MUST force False!
    )
    q3_ref = Qwen3MoeForCausalLM(q3_cfg)
    q3_ref.eval()
    q3_dir, q3_wmap = _save_sharded_hf_ckpt(q3_ref, tmp_path / "qwen3_moe", separate_lm_head_shard=True)

    # Verify select_needed_shards WITHOUT needed_prefixes omits lm_head shard, and WITH needed_prefixes=["lm_head."] includes it!
    lm_shard = q3_wmap["lm_head.weight"]
    shards_without = _SafetensorsCheckpoint.select_needed_shards(
        q3_wmap, needed_layer_indices=list(range(6)), include_embeddings=True, needed_prefixes=None
    )
    shards_with = _SafetensorsCheckpoint.select_needed_shards(
        q3_wmap, needed_layer_indices=list(range(6)), include_embeddings=True, needed_prefixes=["lm_head."]
    )
    assert lm_shard not in shards_without
    assert lm_shard in shards_with

    inp = torch.randint(0, 128, (2, 10))

    # Full intact load (fp32): exact 0.0 parity vs AutoModelForCausalLM.from_pretrained
    q3_stream_fp32, meta_intact = load_carved_causal_lm_streaming(
        q3_dir, strip_layer_range=None, device="cpu", compute_dtype=torch.float32
    )
    q3_hf = AutoModelForCausalLM.from_pretrained(q3_dir, dtype=torch.float32)
    q3_hf.eval()
    with torch.no_grad():
        logits_stream = q3_stream_fp32(input_ids=inp, use_cache=False).logits
        logits_hf = q3_hf(input_ids=inp, use_cache=False).logits
    assert float((logits_stream - logits_hf).abs().max().item()) == 0.0
    assert q3_stream_fp32.config.output_router_logits is False
    assert meta_intact["output_router_logits"] is False
    assert q3_stream_fp32.model.rotary_emb.inv_freq.dtype == torch.float32

    # Verify bf16 load STILL keeps rotary_emb.inv_freq strictly in fp32 and zero meta tensors
    q3_stream_bf16, _ = load_carved_causal_lm_streaming(
        q3_dir, strip_layer_range=None, device="cpu", compute_dtype=torch.bfloat16
    )
    assert q3_stream_bf16.model.rotary_emb.inv_freq.dtype == torch.float32
    assert all(t.device.type != "meta" for _, t in list(q3_stream_bf16.named_parameters()) + list(q3_stream_bf16.named_buffers()))

    # Spy on _SafetensorsCheckpoint.get_tensor while streaming carved strip_layer_range=(2, 3)
    accessed_keys: list[str] = []
    orig_get_tensor = _SafetensorsCheckpoint.get_tensor

    def _spy_get_tensor(self_ckpt: _SafetensorsCheckpoint, key: str) -> torch.Tensor:
        accessed_keys.append(str(key))
        return orig_get_tensor(self_ckpt, key)

    monkeypatch.setattr(_SafetensorsCheckpoint, "get_tensor", _spy_get_tensor)
    q3_carved, meta_carved = load_carved_causal_lm_streaming(
        q3_dir, strip_layer_range=(2, 3), device="cpu", compute_dtype=torch.float32
    )
    monkeypatch.undo()

    # CRITICAL SPY ASSERTION: ZERO get_tensor calls on stripped layers.{2,3}.mlp.*!
    stripped_mlp_reads = [
        k for k in accessed_keys if ("layers.2.mlp." in k or "layers.3.mlp." in k)
    ]
    assert stripped_mlp_reads == [], f"Zero-copy violated! Read stripped MLP keys: {stripped_mlp_reads}"
    assert "lm_head.weight" in accessed_keys
    assert isinstance(q3_carved.model.layers[2].mlp, _ZeroMLP)
    assert isinstance(q3_carved.model.layers[3].mlp, _ZeroMLP)
    assert not isinstance(q3_carved.model.layers[1].mlp, _ZeroMLP)
    assert meta_carved["k_stripped"] == 2
    assert meta_carved["deleted_params"] > 0

    # Compare carved streaming logits vs full-load + _replace_layer_mlp_with_zero -> exact 0.0!
    q3_hf_carved = copy.deepcopy(q3_hf)
    q3_hf_carved.config.output_router_logits = False
    _replace_layer_mlp_with_zero(q3_hf_carved.model.layers[2])
    _replace_layer_mlp_with_zero(q3_hf_carved.model.layers[3])
    with torch.no_grad():
        l_carved_stream = q3_carved(input_ids=inp, use_cache=False).logits
        l_carved_ref = q3_hf_carved(input_ids=inp, use_cache=False).logits
    assert float((l_carved_stream - l_carved_ref).abs().max().item()) == 0.0

    # 1B. Synthetic Qwen2ForCausalLM (4L, H=32, tied embeddings with lm_head omitted on disk!)
    torch.manual_seed(1702)
    q2_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    q2_ref = Qwen2ForCausalLM(q2_cfg)
    q2_ref.eval()
    q2_dir, _ = _save_sharded_hf_ckpt(q2_ref, tmp_path / "qwen2_tied", omit_lm_head=True)
    q2_stream, _ = load_carved_causal_lm_streaming(
        q2_dir, strip_layer_range=None, device="cpu", compute_dtype=torch.float32
    )
    assert q2_stream.lm_head.weight.data_ptr() == q2_stream.get_input_embeddings().weight.data_ptr()
    assert q2_stream.model.rotary_emb.inv_freq.dtype == torch.float32
    with torch.no_grad():
        diff_q2 = float(
            (q2_stream(input_ids=inp, use_cache=False).logits - q2_ref(input_ids=inp, use_cache=False).logits)
            .abs()
            .max()
            .item()
        )
    assert diff_q2 == 0.0

    # 1C. Tied Qwen2ForCausalLM WITH redundant lm_head.weight saved on disk: MUST STILL tie and NOT read lm_head!
    q2_redundant_dir, _ = _save_sharded_hf_ckpt(q2_ref, tmp_path / "qwen2_tied_redundant", omit_lm_head=False)
    q2_keys_read: list[str] = []

    def _spy_q2(self_ckpt: _SafetensorsCheckpoint, key: str) -> torch.Tensor:
        q2_keys_read.append(str(key))
        return orig_get_tensor(self_ckpt, key)

    monkeypatch.setattr(_SafetensorsCheckpoint, "get_tensor", _spy_q2)
    q2_tied_stream, _ = load_carved_causal_lm_streaming(
        q2_redundant_dir, strip_layer_range=None, device="cpu", compute_dtype=torch.float32
    )
    monkeypatch.undo()
    assert q2_tied_stream.lm_head.weight.data_ptr() == q2_tied_stream.get_input_embeddings().weight.data_ptr()
    assert "lm_head.weight" not in q2_keys_read


# ---------------------------------------------------------------------------
# Test 2: Tail-Preserving Top-128 Sparse KL Exactness & int32 > 65535 Safety
# ---------------------------------------------------------------------------

def test_sparse_topk_kl_exactness_and_nonnegativity() -> None:
    torch.manual_seed(1703)
    B, T, V = 2, 5, 64
    teacher_logits = torch.randn(B, T, V, dtype=torch.float32) * 2.0
    teacher_lp = F.log_softmax(teacher_logits, dim=-1)

    # Case 1: Partial top_k=16 (with non-zero tail mass!) -> exact 0 at equality, > 0 under perturbation
    k = 16
    top_lp, top_ids = torch.topk(teacher_lp, k=k, dim=-1)
    tail_p = torch.clamp(1.0 - torch.exp(top_lp).sum(dim=-1), min=0.0, max=1.0)
    assert float(tail_p.mean().item()) > 0.01

    kl_eq_fp32 = sparse_topk_kl_loss(teacher_logits, top_ids.to(torch.int32), top_lp, tail_p)
    assert float(kl_eq_fp32.item()) < 1e-6

    # Also verify fp16-quantized teacher cache stays strictly non-negative and ~0 at equality
    kl_eq_fp16 = sparse_topk_kl_loss(
        teacher_logits, top_ids.to(torch.int32), top_lp.to(torch.float16), tail_p.to(torch.float16)
    )
    assert 0.0 <= float(kl_eq_fp16.item()) < 1e-4

    perturbed = teacher_logits + 0.5 * torch.randn_like(teacher_logits)
    kl_pert = sparse_topk_kl_loss(perturbed, top_ids.to(torch.int32), top_lp, tail_p)
    assert float(kl_pert.item()) > 0.01

    # Case 2: top_k == V matches full-vocab exact KL to < 1e-5
    full_lp, full_ids = torch.topk(teacher_lp, k=V, dim=-1)
    zero_tail = torch.zeros(B, T, dtype=torch.float32)
    kl_sparse_full = sparse_topk_kl_loss(perturbed, full_ids.to(torch.int32), full_lp, zero_tail)
    kl_dense = F.kl_div(
        F.log_softmax(perturbed, dim=-1),
        F.softmax(teacher_logits, dim=-1),
        reduction="none",
    ).sum(dim=-1).mean()
    assert abs(float(kl_sparse_full.item()) - float(kl_dense.item())) < 1e-5

    # Case 3: Huge vocab V = 70,000 (> 65,535 uint16 overflow!) with int32 indices including 69,999
    V_big = 70_000
    big_logits = torch.full((1, 2, V_big), -10.0, dtype=torch.float32)
    big_logits[0, 0, 69_999] = 4.0
    big_logits[0, 1, 66_000] = 3.5
    big_lp = F.log_softmax(big_logits, dim=-1)
    big_top_lp, big_top_ids = torch.topk(big_lp, k=8, dim=-1)
    assert int(big_top_ids.max().item()) == 69_999
    big_tail = torch.clamp(1.0 - torch.exp(big_top_lp).sum(dim=-1), min=0.0, max=1.0)
    kl_big = sparse_topk_kl_loss(big_logits, big_top_ids.to(torch.int32), big_top_lp, big_tail)
    assert math.isfinite(float(kl_big.item())) and float(kl_big.item()) < 1e-5


# ---------------------------------------------------------------------------
# Test 3: Task-Agnostic Distillation Calibration (SHA-256 Lock + bf16 Master Norm Updates)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cal_mode", ["bias_only", "linear_bridge_r16"])
def test_task_agnostic_calibration_freezes_core_and_reduces_kl(tmp_path: Path, cal_mode: str) -> None:
    torch.manual_seed(1704)
    # Use bfloat16 model to simultaneously verify fp32 master weight updates on bf16 RMSNorms!
    intact_model = DryCausalLM(vocab_size=96, hidden_size=32, n_layers=4, ffn_size=64, n_heads=4).to(
        dtype=torch.bfloat16
    )
    intact_model.eval()
    chunks = torch.randint(0, 96, (6, 16), dtype=torch.int32)

    cache_dir = tmp_path / f"cache_{cal_mode}"
    teacher_cache = cache_intact_teacher_targets(
        intact_model, chunks, exit_layers=[2], out_dir=cache_dir, top_k=32, batch_size=3, chunk_t=4, device="cpu"
    )
    # Portable relative filenames stored in teacher_cache_meta.json
    assert not Path(teacher_cache["input_ids_path"]).is_absolute()
    assert not Path(teacher_cache["sparse_logits_path"]).is_absolute()
    assert not Path(teacher_cache["exit_hidden_paths"]["2"]).is_absolute()
    sparse_pkg = torch.load(cache_dir / teacher_cache["sparse_logits_path"], map_location="cpu", weights_only=True)
    assert sparse_pkg["topk_ids"].dtype == torch.int32
    assert sparse_pkg["topk_logprobs"].dtype == torch.float16
    assert sparse_pkg["tail_prob"].dtype == torch.float16

    # Verify chunk_t=4 matches unchunked chunk_t=64 bit-identically!
    cache_dir_unch = tmp_path / f"cache_{cal_mode}_unch"
    tc_unch = cache_intact_teacher_targets(
        intact_model, chunks, exit_layers=[2], out_dir=cache_dir_unch, top_k=32, batch_size=3, chunk_t=64, device="cpu"
    )
    sp_unch = torch.load(cache_dir_unch / tc_unch["sparse_logits_path"], map_location="cpu", weights_only=True)
    assert torch.equal(sparse_pkg["topk_ids"], sp_unch["topk_ids"])
    assert torch.equal(sparse_pkg["topk_logprobs"], sp_unch["topk_logprobs"])
    assert torch.equal(sparse_pkg["tail_prob"], sp_unch["tail_prob"])

    # Carve layers 1..2 on a fresh copy
    carved = copy.deepcopy(intact_model)
    _replace_layer_mlp_with_zero(carved.model.layers[1])
    _replace_layer_mlp_with_zero(carved.model.layers[2])

    # Snapshot frozen core: W_E, W_U, ALL attention L0..3, outer MLPs L0 & L3
    # (+ dead post_attention_layernorm in L1..2 for bias_only!)
    frozen_core = (
        list(carved.model.embed_tokens.parameters())
        + list(carved.lm_head.parameters())
        + list(carved.model.layers[0].mlp.parameters())
        + list(carved.model.layers[3].mlp.parameters())
        + [p for lyr in carved.model.layers for p in lyr.self_attn.parameters()]
    )
    if cal_mode == "bias_only":
        frozen_core += list(carved.model.layers[1].post_attention_layernorm.parameters())
        frozen_core += list(carved.model.layers[2].post_attention_layernorm.parameters())
    digest_before = _param_sha256(frozen_core)

    cal_state, metrics = calibrate_carved_cpu_task_agnostic(
        carved,
        teacher_cache,
        strip_layer_range=(1, 2),
        cal_mode=cal_mode,
        rank=4,
        steps=18,
        batch_size=4,
        micro_batch=2,
        lr=3e-2,
        min_lr=1e-2,
        chunk_t=8,
        device="cpu",
        seed=1704,
    )

    assert metrics["frozen_core_sha256_ok"] is True
    assert _param_sha256(frozen_core) == digest_before
    assert metrics["norm_max_delta"] > 0.0, "bf16 RMSNorm weights failed to update via fp32 master weights!"
    assert metrics["loss_last"] < metrics["loss_first"]

    # Verify apply_calibration_state reproduces bit-identical logits on a clean carved copy
    carved2 = copy.deepcopy(intact_model)
    _replace_layer_mlp_with_zero(carved2.model.layers[1])
    _replace_layer_mlp_with_zero(carved2.model.layers[2])
    apply_calibration_state(carved2, cal_state, device="cpu")
    test_inp = chunks[:1].long()
    with torch.no_grad():
        assert torch.equal(carved(test_inp).logits, carved2(test_inp).logits)


# ---------------------------------------------------------------------------
# Test 4: 5-Way BPE-Clean Entity Pools (Left + Right/Newline Traps) & Templates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bos_id", [0, None])
def test_5way_bpe_clean_pool_disjointness_and_templates(bos_id: int | None) -> None:
    tok = _MockBPETokenizer17B(n_clean_words=160, bos_token_id=bos_id)
    pools = extract_5way_bpe_clean_pools(
        tok, vocab_size=len(tok), n_cal=24, n_eval=24, n_world=30, seed=17042
    )
    assert pools["bpe_verified"] is True

    sets = [
        set(pools["cal_ids"]),
        set(pools["eval_ids"]),
        set(pools["world_E1_ids"]),
        set(pools["world_E2_ids"]),
        set(pools["world_E3_ids"]),
    ]
    assert [len(s) for s in sets] == [24, 24, 30, 30, 30]
    for i in range(5):
        for j in range(i + 1, 5):
            assert sets[i].isdisjoint(sets[j])

    all_selected = set().union(*sets)
    # Every single left-, right-, newline-, trivia-, and no-space trap MUST be rejected!
    assert all_selected.isdisjoint(tok.trap_ids), f"Accepted trap IDs: {all_selected & tok.trap_ids}"

    # Verify Stage-0B benchmark suite + dual-world templates have zero <unk>, zero '\n ' merges,
    # >= 1 prefix token before subject even when bos_token_id=None, and targets inside prose context!
    suite = build_stage0b_benchmark_suite(
        tok, len(tok), pools=pools, n_items=6, haystack_target_tokens=40, seed=17042
    )
    eval_set = set(pools["eval_ids"])
    for tname in ("assoc_copy", "sub_cipher", "two_hop_syllogism", "mquake_context_2hop", "babilong_2hop"):
        for it in suite["cpu_tasks"][tname]:
            ids = it.prefix_ids.tolist()
            assert tok.newline_space_merge_id not in ids
            if bos_id is not None:
                assert ids[0] == bos_id
            assert it.target_id in ids, f"Target missing in {tname}"
            assert it.target_id in eval_set

    dual = build_dual_world_datasets(pools, tok, n_facts=8, seed=17300)
    e1_set = set(pools["world_E1_ids"])
    for key in ("world_a_train", "world_a_direct", "world_a_eval_seen", "world_a_eval_unseen"):
        for it in dual[key]:
            ids = it.prefix_ids.tolist()
            assert tok.unk_token_id not in ids, f"<unk> found in {key}"
            assert tok.newline_space_merge_id not in ids, f"\\n merge found in {key}"
            # Ensure >= 1 prefix token precedes the subject entity (crucial on Qwen bos=None!)
            assert ids[0] not in e1_set, f"Subject placed at position 0 without prefix in {key} (bos={bos_id})"


# ---------------------------------------------------------------------------
# Test 5: Demo-Disjoint Context Pools & Multi-Token Trivia Collision Rejection
# ---------------------------------------------------------------------------

def test_demo_disjoint_context_pools_and_multitoken_trivia_no_collision() -> None:
    tok = _MockBPETokenizer17B(n_clean_words=160, bos_token_id=0)
    pools = extract_5way_bpe_clean_pools(tok, len(tok), n_cal=24, n_eval=24, n_world=30, seed=17042)
    cal_set = set(pools["cal_ids"])
    eval_set = set(pools["eval_ids"])

    # 5A. Demo-disjoint context pools in two_hop_syllogism, hybrid_*, and cross_cartridge_2hop!
    suite = build_stage0b_benchmark_suite(tok, len(tok), pools=pools, n_items=8, haystack_target_tokens=40, seed=17042)
    for it in suite["cpu_tasks"]["two_hop_syllogism"]:
        # Target & all candidate_ids are strictly in eval_pool (never in cal_pool)
        assert set(it.candidate_ids).issubset(eval_set)
        assert set(it.candidate_ids).isdisjoint(cal_set)
        # Prompt contains cal_pool demo symbols disjoint from candidate_ids
        prompt_ids = set(it.prefix_ids.tolist())
        assert len(prompt_ids & cal_set) >= 3

    dual = build_dual_world_datasets(pools, tok, n_facts=8, seed=17300)
    for key in ("hybrid_rom_to_cpu", "hybrid_cpu_to_rom"):
        for rec in dual[key]:
            demo_set = set(rec["demo_ids"])
            ctx_set = set(rec["ctx_ids"])
            assert demo_set.issubset(cal_set)
            assert demo_set.isdisjoint(ctx_set), f"Demo/context leak in {key}!"
    for rec in dual["cross_cartridge_2hop"]:
        assert set(rec["demo_ids"]).issubset(cal_set)

    # 5B. Multi-token trivia grading rejects " Hg" == " H" collision!
    # Verify our mock tokenizer genuinely splits " Hg" into [tok_space_H, tok_g]
    hg_prompt = "The chemical symbol for mercury is"
    full_hg = tok.encode(hg_prompt + " Hg", add_special_tokens=True)
    pref_hg = tok.encode(hg_prompt, add_special_tokens=True)
    ans_hg = tuple(full_hg[len(pref_hg) :])
    assert ans_hg == (tok.tok_space_H, tok.tok_g)

    item_hg = MultiTokenBenchmarkItem(
        prefix_ids=torch.tensor(pref_hg, dtype=torch.long),
        target_ids=ans_hg,
        candidate_sequences=(ans_hg, (tok.tok_space_H,)),
        prompt_text=hg_prompt,
        target_text=" Hg",
    )

    class _CollidingPredictor(nn.Module):
        """Predicts ' H' on first token, then '.' (WRONG!) on second token."""

        def __init__(self, vocab_size: int, first_tok: int, second_tok: int):
            super().__init__()
            self.vocab_size = vocab_size
            self.first_tok = first_tok
            self.second_tok = second_tok

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0):
            del use_cache
            B, T = input_ids.shape
            logits = torch.full((B, T, self.vocab_size), -5.0)
            # Position T-2 predicts first token; position T-1 predicts second token
            if T >= 2:
                logits[:, -2, self.first_tok] = 5.0
                logits[:, -1, self.second_tok] = 5.0
            else:
                logits[:, -1, self.first_tok] = 5.0
            if logits_to_keep > 0:
                logits = logits[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=logits)

    wrong_model = _CollidingPredictor(len(tok), tok.tok_space_H, tok.tok_dot)
    right_model = _CollidingPredictor(len(tok), tok.tok_space_H, tok.tok_g)

    res_wrong = _score_multitoken_items_with_samples(wrong_model, [item_hg], torch.device("cpu"), tokenizer=tok)
    res_right = _score_multitoken_items_with_samples(right_model, [item_hg], torch.device("cpu"), tokenizer=tok)
    assert res_wrong["top1_acc"] == 0.0, "Multi-token grader falsely accepted ' H.' as ' Hg'!"
    assert res_right["top1_acc"] == 1.0
    assert res_wrong["samples"]["wrong"] is not None
    assert " A" in res_wrong["samples"]["wrong"]["letter_probs"]
    assert "A" in res_wrong["samples"]["wrong"]["letter_probs"]

    # Also check CURATED_ROM_TRIVIA_100 and STEM_MCQ_60 sizes & balance
    assert len(CURATED_ROM_TRIVIA_100) == 100
    assert len({p for p, _ in CURATED_ROM_TRIVIA_100}) == 100
    assert len(STEM_MCQ_60) == 60
    for L in ("A", "B", "C", "D"):
        assert sum(1 for q in STEM_MCQ_60 if q["answer"] == L) == 15


# ---------------------------------------------------------------------------
# Test 6: SparseGatedRomCartridge Zero-Init & Bit-Exact MultiCartridgeSlot Unplug
# ---------------------------------------------------------------------------

def test_sparse_gated_cartridge_zero_init_and_bit_exact_multi_slot_unplug() -> None:
    torch.manual_seed(1706)
    H = 32
    cart_a = SparseGatedRomCartridge(H, d_ff=16, gate_init_bias=-3.0, sparse_act="silu")
    cart_b = SparseGatedRomCartridge(H, d_ff=16, gate_init_bias=-3.0, sparse_act="relu_thresh")

    x = torch.randn(2, 6, H)
    cart_a.set_capture_stats(True)
    d0 = cart_a(x)
    assert torch.equal(d0, torch.zeros_like(x))
    expected_gate = float(torch.sigmoid(torch.tensor(-3.0)).item())
    assert cart_a.last_gate is not None
    assert abs(float(cart_a.last_gate.mean().item()) - expected_gate) < 1e-6

    # Give non-zero down_proj weights so A and B produce non-trivial additive deltas
    with torch.no_grad():
        cart_a.down_proj.weight.normal_(std=0.2)
        cart_b.down_proj.weight.normal_(std=0.2)

    model = DryCausalLM(vocab_size=64, hidden_size=H, n_layers=4, ffn_size=64, n_heads=4)
    model.eval()
    inp = torch.randint(0, 64, (2, 7))
    with torch.no_grad():
        logits_before = model(inp).logits.clone()

    slots = install_cartridge_slots(model, [1, 2])
    with torch.no_grad():
        # Empty slot must be bit-identical
        assert torch.equal(model(inp).logits, logits_before)

    # Verify additive output base + A + B on a single MultiCartridgeSlot
    slot1 = slots[1]
    base_y = slot1.base_mlp(x)
    slot1.plug_in("A", cart_a)
    slot1.plug_in("B", cart_b)
    assert slot1.active_names() == ["A", "B"]
    y_ab = slot1(x)
    y_expected = base_y + cart_a(x) + cart_b(x)
    assert torch.allclose(y_ab, y_expected, atol=1e-6, rtol=1e-6)

    with torch.no_grad():
        logits_plugged = model(inp).logits.clone()
    assert float((logits_plugged - logits_before).abs().max().item()) > 1e-4

    # Bit-exact unplug_all()!
    for sl in slots.values():
        sl.unplug_all()
        assert sl.active_names() == []
    with torch.no_grad():
        logits_after = model(inp).logits.clone()
    assert torch.equal(logits_before, logits_after)
    assert float((logits_before - logits_after).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 7: Isolated Dual-Cartridge Training, Frozen CPU Lock & 2x2 Plug Controls
# ---------------------------------------------------------------------------

def test_dual_cartridge_isolated_training_freezes_cpu_and_learns_facts() -> None:
    torch.manual_seed(1707)
    model = DryCausalLM(vocab_size=128, hidden_size=32, n_layers=6, ffn_size=64, n_heads=4)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    pools = extract_5way_bpe_clean_pools(None, vocab_size=128, n_cal=18, n_eval=18, n_world=18, seed=1707)
    cpu_suite = build_stage0b_benchmark_suite(None, vocab_size=128, pools=pools, n_items=4, haystack_target_tokens=32, seed=1707)
    bg_chunks = torch.randint(0, 128, (6, 16), dtype=torch.long)
    dual_data = build_dual_world_datasets(pools, None, n_facts=6, cal_wikitext_chunks=bg_chunks, seed=1707)

    all_slots = install_cartridge_slots(model, [1, 2, 3])
    frozen_cpu_params = list(model.parameters())
    digest_before = _param_sha256(frozen_cpu_params)

    # Test staggered slots (A on [1, 2], B on [2, 3]) to verify full-model isolation!
    carts_a, tr_a = train_isolated_rom_cartridge(
        model,
        {1: all_slots[1], 2: all_slots[2]},
        "A",
        dual_data["world_a_train"],
        dual_data["world_a_direct"],
        dual_data["bg_chunks"],
        d_ff=16,
        steps=20,
        batch_size=6,
        lr=2e-2,
        device="cpu",
        seed=17071,
    )
    carts_b, tr_b = train_isolated_rom_cartridge(
        model,
        {2: all_slots[2], 3: all_slots[3]},
        "B",
        dual_data["world_b_train"],
        dual_data["world_b_direct"],
        dual_data["bg_chunks"],
        d_ff=16,
        steps=20,
        batch_size=6,
        lr=2e-2,
        device="cpu",
        seed=17072,
    )

    assert tr_a["frozen_cpu_sha256_ok"] is True
    assert tr_b["frozen_cpu_sha256_ok"] is True
    assert _param_sha256(frozen_cpu_params) == digest_before
    assert tr_a["fact_loss_last"] < tr_a["fact_loss_first"]
    assert tr_b["fact_loss_last"] < tr_b["fact_loss_first"]

    eval_res = evaluate_dual_cartridge_von_neumann(
        model,
        all_slots,
        carts_a,
        carts_b,
        dual_data,
        cpu_suite,
        device="cpu",
        model_id="dry_6L",
        k_stripped=3,
        placement_tag="staggered_test",
        seed=1707,
    )
    assert eval_res["frozen_core_sha256_ok"] is True
    assert eval_res["unplug_max_abs_logit_diff"] == 0.0
    assert eval_res["cpu_forgetting_after_unplug"] == 0.0
    assert math.isfinite(eval_res["gate_selectivity_a_vs_b"])
    assert math.isfinite(eval_res["gate_selectivity_a_vs_wt2"])
    assert eval_res["logit_lens_e2_mean_rank"] is not None and eval_res["logit_lens_e2_mean_rank"] >= 1.0
    expected_states = {"none", "a_only", "b_only", "ab", "ab_shuf"}
    assert set(eval_res["cross_cart_2hop_1step"].keys()) == expected_states
    assert set(eval_res["cross_cart_2hop_latent"].keys()) == expected_states


# ---------------------------------------------------------------------------
# Test 8: Dense + LoRA & In-Context RAG Baselines Smoke
# ---------------------------------------------------------------------------

def test_dense_lora_and_rag_baselines_smoke() -> None:
    torch.manual_seed(1708)
    model = DryCausalLM(vocab_size=128, hidden_size=32, n_layers=4, ffn_size=64, n_heads=4)
    before_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    pools = extract_5way_bpe_clean_pools(None, vocab_size=128, n_cal=18, n_eval=18, n_world=18, seed=1708)
    cpu_suite = build_stage0b_benchmark_suite(None, vocab_size=128, pools=pools, n_items=4, haystack_target_tokens=32, seed=1708)
    dual_data = build_dual_world_datasets(pools, None, n_facts=8, seed=1708)

    lora_res = run_dense_lora_baseline(
        model,
        None,
        dual_data,
        cpu_suite,
        lora_layers=[1, 2],
        rank=4,
        steps=6,
        batch_size=4,
        lr=1e-2,
        device="cpu",
        seed=1708,
    )
    assert lora_res["lora_params_per_world"] > 0
    assert lora_res["n_wrapped_linears"] == 2 * 5  # 2 layers x (q, v, gate, up, down)
    assert math.isfinite(lora_res["cross_talk_a_delta"])
    assert math.isfinite(lora_res["cpu_drift_plugged_ab"])
    assert math.isfinite(lora_res["parametric_trivia_top1_unplugged"])

    # Verify original model weights restored bit-identically!
    after_sd = model.state_dict()
    assert set(before_sd.keys()) == set(after_sd.keys())
    for k in before_sd:
        assert torch.equal(before_sd[k], after_sd[k])

    rag_res = run_in_context_rag_baseline(
        model,
        None,
        dual_data,
        n_facts_list=(2, 4, 8),
        n_eval_queries=3,
        n_timing_runs=2,
        device="cpu",
        seed=1708,
    )
    toks = [rag_res["per_n"][str(n)]["prompt_tokens"] for n in (2, 4, 8)]
    kvs = [rag_res["per_n"][str(n)]["kv_cache_mb_bf16"] for n in (2, 4, 8)]
    assert toks[0] < toks[1] < toks[2]
    assert kvs[0] < kvs[1] < kvs[2]
    for n in (2, 4, 8):
        assert math.isfinite(rag_res["per_n"][str(n)]["prefill_ms_median"])


# ---------------------------------------------------------------------------
# Test 9: Stage-0B VOID Gate, Gate 0B-1, & Gate 0B-2 Auto-Selection Logic
# ---------------------------------------------------------------------------

def test_stage0b_gate_verdicts_and_void_check() -> None:
    def _row(k: int, trivia: float, ppl: float, cpu_mean: float, two_hop: float, assoc: float = 0.95) -> CarvingCurveRow:
        return CarvingCurveRow(
            model_id="test_model",
            k_stripped=k,
            strip_range=None if k == 0 else [0, k - 1],
            deleted_params_b=float(k) * 0.6,
            loaded_gb_bf16=60.0 - float(k),
            cal_mode="intact" if k == 0 else "bias_only",
            trainable_params=0 if k == 0 else 1000,
            trainable_pct=0.0 if k == 0 else 0.001,
            frozen_core_sha256_ok=True,
            rom_wikitext_ppl=ppl,
            rom_trivia_top1=trivia,
            rom_stem_mcq_acc=0.7,
            cpu_assoc_copy=assoc,
            cpu_sub_cipher=assoc,
            cpu_two_hop=two_hop,
            cpu_contradiction=0.90,
            cpu_mquake_2hop=0.80,
            cpu_babilong_2hop=0.80,
            cpu_hotpot_2hop=None,
            cpu_mean=cpu_mean,
            samples={},
            gate_pass=False,
        )

    # VOID check catches broken intact trivia
    bad_intact = _row(0, trivia=0.20, ppl=10.0, cpu_mean=0.90, two_hop=0.80)
    assert check_stage0b_void_gate(bad_intact)["void_check_passed"] is False

    good_intact = _row(0, trivia=0.80, ppl=10.0, cpu_mean=0.90, two_hop=0.80)
    assert check_stage0b_void_gate(good_intact)["void_check_passed"] is True

    # Gate 0B-1 fails if two_hop collapses (Exp 15C regression), passes when preserved
    collapsed_8 = _row(8, trivia=0.30, ppl=30.0, cpu_mean=0.75, two_hop=0.00)
    passing_8 = _row(8, trivia=0.30, ppl=30.0, cpu_mean=0.88, two_hop=0.78)
    assert evaluate_gate_0b1_qwen25(good_intact, collapsed_8)["passed"] is False
    assert evaluate_gate_0b1_qwen25(good_intact, passing_8)["passed"] is True

    # Gate 0B-2 selects LARGEST passing K* >= 16 (32 over 16, 24; 40 fails CPU floor)
    cands = [
        _row(8, trivia=0.50, ppl=15.0, cpu_mean=0.89, two_hop=0.80),   # K < 16 -> ineligible
        _row(16, trivia=0.35, ppl=25.0, cpu_mean=0.86, two_hop=0.78),  # passes
        _row(24, trivia=0.25, ppl=35.0, cpu_mean=0.82, two_hop=0.76),  # passes
        _row(32, trivia=0.15, ppl=55.0, cpu_mean=0.74, two_hop=0.76),  # passes (largest!)
        _row(40, trivia=0.05, ppl=120.0, cpu_mean=0.40, two_hop=0.30), # fails CPU
    ]
    rs_good = _row(24, trivia=0.01, ppl=900.0, cpu_mean=0.10, two_hop=0.05)
    rs_leak = _row(24, trivia=0.01, ppl=900.0, cpu_mean=0.50, two_hop=0.40)

    v_ok = evaluate_gate_0b2_qwen3(good_intact, cands, row_shuffle_row=rs_good)
    assert v_ok["passed"] is True
    assert v_ok["selected_k_star"] == 32

    v_rs_fail = evaluate_gate_0b2_qwen3(good_intact, cands, row_shuffle_row=rs_leak)
    assert v_rs_fail["passed"] is False


# ---------------------------------------------------------------------------
# Test 10: Exp 17B CLI --dry End-to-End Across All Phases + Granular --resume
# ---------------------------------------------------------------------------

def test_exp17b_cli_dry_end_to_end_and_resume(tmp_path: Path) -> None:
    rc1 = exp17b_cli_main(
        [
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
            "--seed",
            "17042",
        ]
    )
    assert rc1 == 0

    summary_path = tmp_path / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validate_exp17_payload(summary, "exp17b_von_neumann")
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["dry"] is True
    assert set(summary["phases"].keys()) == {
        "stage0b_qwen25",
        "stage0b_qwen3",
        "full17b_qwen25",
        "full17b_qwen3",
        "baselines_lora",
    }

    # Verify granular atomic checkpoint artifacts exist
    assert (tmp_path / "stage0b_qwen25" / "carve_K0.json").is_file()
    assert (tmp_path / "stage0b_qwen25" / "carve_K2.json").is_file()
    assert (tmp_path / "stage0b_qwen25" / "carve_K4.json").is_file()
    assert (tmp_path / "stage0b_qwen25" / "carve_K2_row_shuffle.json").is_file()
    assert (tmp_path / "stage0b_qwen3" / "qwen3_30b_english_probe.json").is_file()
    assert (tmp_path / "full17b_qwen25" / "eval_early_before_ind_N4.json").is_file()
    assert (tmp_path / "full17b_qwen25" / "cart_early_before_ind_N4_A.pt").is_file()
    assert (tmp_path / "full17b_qwen25" / "cart_early_before_ind_N4_B.pt").is_file()
    assert (tmp_path / "full17b_qwen25" / "rag_carved.json").is_file()
    assert (tmp_path / "baselines_lora" / "qwen3_4b_lora.json").is_file()

    # Verify Stage-0B gate verdicts and saved sample logs exist
    assert "stage0b_qwen25" in summary["verdicts"]
    assert "stage0b_qwen3" in summary["verdicts"]
    k0_row = json.loads((tmp_path / "stage0b_qwen25" / "carve_K0.json").read_text(encoding="utf-8"))
    assert "samples" in k0_row and "rom_trivia_100" in k0_row["samples"]

    # Record mtime before --resume and verify --resume skips completed phases cleanly!
    phase_file = tmp_path / "stage0b_qwen25.json"
    mtime_before = phase_file.stat().st_mtime_ns
    rc2 = exp17b_cli_main(
        [
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
            "--resume",
            "--seed",
            "17042",
        ]
    )
    assert rc2 == 0
    assert phase_file.stat().st_mtime_ns == mtime_before

    # Simulate mid-phase spot preemption: remove stage0b_qwen25.json + carve_K4.json,
    # keep carve_K0.json + carve_K2.json + teacher_cache, then --resume and verify K0/K2 are NOT rerun!
    k0_file = tmp_path / "stage0b_qwen25" / "carve_K0.json"
    k2_file = tmp_path / "stage0b_qwen25" / "carve_K2.json"
    k4_file = tmp_path / "stage0b_qwen25" / "carve_K4.json"
    k0_mtime = k0_file.stat().st_mtime_ns
    k2_mtime = k2_file.stat().st_mtime_ns
    phase_file.unlink()
    k4_file.unlink()

    rc3 = exp17b_cli_main(
        [
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "stage0b_qwen25",
            "--dry",
            "--resume",
            "--seed",
            "17042",
        ]
    )
    assert rc3 == 0
    assert k4_file.is_file() and phase_file.is_file()
    assert k0_file.stat().st_mtime_ns == k0_mtime
    assert k2_file.stat().st_mtime_ns == k2_mtime

    # Verify partial --phases --resume NEVER wipes previously completed phases from summary.json!
    summary_after_partial = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(summary_after_partial["phases"].keys()) == {
        "stage0b_qwen25",
        "stage0b_qwen3",
        "full17b_qwen25",
        "full17b_qwen3",
        "baselines_lora",
    }

    # Verify independent linear_bridge_r16 resume: deleting ONLY carve_K2_linear_bridge_r16.json
    # keeps carve_K2.json untouched while regenerating linear_bridge_r16!
    lb_k2 = tmp_path / "stage0b_qwen25" / "carve_K2_linear_bridge_r16.json"
    assert lb_k2.is_file()
    k2_mtime_before_lb = k2_file.stat().st_mtime_ns
    lb_k2.unlink()
    phase_file.unlink()
    rc4 = exp17b_cli_main(
        [
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "stage0b_qwen25",
            "--dry",
            "--resume",
            "--seed",
            "17042",
        ]
    )
    assert rc4 == 0
    assert lb_k2.is_file()
    assert k2_file.stat().st_mtime_ns == k2_mtime_before_lb
    s0_after = json.loads(phase_file.read_text(encoding="utf-8"))
    assert len(s0_after["linear_bridge_rows"]) >= 1


# ---------------------------------------------------------------------------
# Test 11: Real HF Qwen3MoeForCausalLM (bf16) Full Pipeline: Stream -> Calibrate -> Dual Cartridge
# ---------------------------------------------------------------------------

def test_qwen3_moe_end_to_end_stream_calibrate_and_cartridge_bf16(tmp_path: Path) -> None:
    """Exercise the EXACT production HF Qwen3MoeForCausalLM path in bfloat16:
    zero-copy stream carve -> bottom no_grad + upper use_reentrant=False ckpt calibration ->
    isolated dual-cartridge training -> bit-exact unplug_all()!
    """
    torch.manual_seed(1711)
    q3_cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        tie_word_embeddings=False,
        output_router_logits=True,
    )
    q3_ref = Qwen3MoeForCausalLM(q3_cfg).eval()
    # Scale MoE experts above default 0.02 init so carving L2..3 induces a genuine residual shift
    with torch.no_grad():
        for lyr in q3_ref.model.layers:
            lyr.mlp.experts.gate_up_proj.mul_(10.0)
            lyr.mlp.experts.down_proj.mul_(10.0)
    q3_dir, _ = _save_sharded_hf_ckpt(q3_ref, tmp_path / "q3_prod_path", separate_lm_head_shard=True)

    # 1. Intact pass -> teacher cache
    intact, _ = load_carved_causal_lm_streaming(
        q3_dir, strip_layer_range=None, device="cpu", compute_dtype=torch.bfloat16
    )
    chunks = torch.randint(0, 128, (4, 12), dtype=torch.int32)
    cache = cache_intact_teacher_targets(
        intact, chunks, exit_layers=[3], out_dir=tmp_path / "q3_cache", top_k=32, batch_size=2, device="cpu"
    )
    del intact

    # 2. Zero-copy carved load (strip L2..3) in bfloat16 -> task-agnostic calibration
    carved, meta = load_carved_causal_lm_streaming(
        q3_dir, strip_layer_range=(2, 3), device="cpu", compute_dtype=torch.bfloat16
    )
    assert meta["k_stripped"] == 2
    assert carved.model.rotary_emb.inv_freq.dtype == torch.float32
    assert carved.config.output_router_logits is False

    cal_state, cal_metrics = calibrate_carved_cpu_task_agnostic(
        carved,
        cache,
        strip_layer_range=(2, 3),
        cal_mode="bias_only",
        steps=16,
        batch_size=4,
        micro_batch=2,
        lr=2e-2,
        chunk_t=6,
        use_upper_grad_ckpt=True,
        device="cpu",
        seed=1711,
    )
    assert cal_metrics["frozen_core_sha256_ok"] is True
    assert cal_metrics["norm_max_delta"] > 0.0
    assert cal_metrics["loss_last"] < cal_metrics["loss_first"]
    assert cal_metrics["hid_last"] < cal_metrics["hid_first"]

    # 3. Install MultiCartridgeSlot on L2..3 -> train isolated Cartridge A -> bit-exact unplug!
    pools = extract_5way_bpe_clean_pools(None, vocab_size=128, n_cal=18, n_eval=18, n_world=18, seed=1711)
    dual = build_dual_world_datasets(pools, None, n_facts=4, cal_wikitext_chunks=chunks.long(), seed=1711)
    slots = install_cartridge_slots(carved, [2, 3])
    probe_inp = chunks[:1].long()
    with torch.no_grad():
        logits_before = carved(input_ids=probe_inp, use_cache=False).logits.clone()

    carts_a, tr_a = train_isolated_rom_cartridge(
        carved,
        slots,
        "A",
        dual["world_a_train"],
        dual["world_a_direct"],
        dual["bg_chunks"],
        d_ff=16,
        steps=6,
        batch_size=4,
        lr=2e-2,
        use_upper_grad_ckpt=True,
        device="cpu",
        seed=1711,
    )
    assert tr_a["frozen_cpu_sha256_ok"] is True
    assert len(carts_a) == 2

    for sl in slots.values():
        sl.unplug_all()
    with torch.no_grad():
        logits_after = carved(input_ids=probe_inp, use_cache=False).logits.clone()
    assert torch.equal(logits_before, logits_after)


# ---------------------------------------------------------------------------
# Test 12: Audit Regression Suite (No Self-Distill, 1-Pass Trivia, S3 Region,
#          Fail-Loud Missing Hidden, Sub-Cipher / BABILong / RAG Fairness, Eviction)
# ---------------------------------------------------------------------------

def test_audit_regressions_efficiency_fairness_and_spot_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 12A. Multi-token trivia scoring runs EXACTLY 1 forward pass per item (zero O(|items|*|cands|) blowup!)
    tok = _MockBPETokenizer17B(n_clean_words=160, bos_token_id=0)
    hg_prompt = "The chemical symbol for mercury is"
    pref_hg = torch.tensor(tok.encode(hg_prompt, add_special_tokens=True), dtype=torch.long)
    ans_hg = (tok.tok_space_H, tok.tok_g)
    many_multi_cands = tuple([(70 + i, 71 + i) for i in range(25)] + [ans_hg, (tok.tok_space_H,)])
    items_10 = [
        MultiTokenBenchmarkItem(
            prefix_ids=pref_hg,
            target_ids=ans_hg,
            candidate_sequences=many_multi_cands,
            prompt_text=hg_prompt,
            target_text=" Hg",
        )
        for _ in range(10)
    ]

    fwd_calls = [0]

    class _CountingModel(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.vocab_size = vocab_size

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0):
            del use_cache
            fwd_calls[0] += 1
            B, T = input_ids.shape
            logits = torch.full((B, T, self.vocab_size), -5.0)
            if T >= 2:
                logits[:, -2, tok.tok_space_H] = 5.0
                logits[:, -1, tok.tok_g] = 5.0
            else:
                logits[:, -1, tok.tok_space_H] = 5.0
            if logits_to_keep > 0:
                logits = logits[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=logits)

    res_cnt = _score_multitoken_items_with_samples(_CountingModel(len(tok)), items_10, torch.device("cpu"), tokenizer=tok)
    assert fwd_calls[0] == 10, f"Expected exactly 10 forward passes (1/item), got {fwd_calls[0]}!"
    assert res_cnt["top1_acc"] == 1.0
    assert res_cnt["cand_acc"] == 1.0

    # 12B. sub_cipher excludes target qb from demos, babilong_2hop permutes needle order, RAG includes Chain demos!
    pools = extract_5way_bpe_clean_pools(tok, len(tok), n_cal=24, n_eval=24, n_world=30, seed=17042)
    suite = build_stage0b_benchmark_suite(tok, len(tok), pools=pools, n_items=24, haystack_target_tokens=40, seed=17042)

    # Check sub_cipher: target symbol NEVER appears inside any demo line (only in codebook + query line)
    for it in suite["cpu_tasks"]["sub_cipher"]:
        decoded = tok.decode(it.prefix_ids.tolist())
        lines = decoded.split("\n")
        demo_lines = [ln for ln in lines[:-1] if "=>" in ln]
        tgt_word = tok.decode([it.target_id])
        assert len(demo_lines) == 2
        for dln in demo_lines:
            assert tgt_word not in dln, f"Target {tgt_word!r} leaked into sub_cipher demo line: {dln!r}"

    # Check babilong_2hop: target needle slot position varies across items (no fixed positional shortcut!)
    target_slot_indices: set[int] = set()
    for it in suite["cpu_tasks"]["babilong_2hop"]:
        decoded = tok.decode(it.prefix_ids.tolist())
        note_lines = [ln for ln in decoded.split("\n") if ln.startswith("Note:") and "Question:" not in ln]
        # Skip demo line (which has two Notes on one line); the 4 haystack needles are separate lines
        hay_notes = [ln for ln in note_lines if ln.count("Note:") == 1]
        assert len(hay_notes) == 4
        tgt_word = tok.decode([it.target_id])
        for slot_i, ln in enumerate(hay_notes):
            if f"moved to{tgt_word}." in ln:
                target_slot_indices.add(slot_i)
                break
    assert len(target_slot_indices) >= 3, f"babilong_2hop needle order was not permuted: slots={target_slot_indices}"

    # Check RAG baseline includes 2 cal_pool Chain demos on Chain: queries!
    dual = build_dual_world_datasets(pools, tok, n_facts=4, seed=17300)
    rag_prompts_seen: list[str] = []

    class _SpyRAGModel(DryCausalLM):
        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0, output_attentions: bool = False):
            rag_prompts_seen.append(tok.decode(input_ids[0].tolist()))
            return super().forward(input_ids, use_cache=use_cache, logits_to_keep=logits_to_keep, output_attentions=output_attentions)

    spy_rag = _SpyRAGModel(vocab_size=len(tok), hidden_size=32, n_layers=4, ffn_size=64, n_heads=4)
    run_in_context_rag_baseline(spy_rag, tok, dual, n_facts_list=(2,), n_eval_queries=2, n_timing_runs=1, device="cpu", seed=17600)
    chain_prompts = [p for p in rag_prompts_seen if "Chain:" in p]
    assert len(chain_prompts) == 2
    for cp in chain_prompts:
        assert cp.count("==>") == 3, f"RAG Chain prompt missing 2 cal_pool format demos: {cp!r}"

    # 12C. Fail-loud when lambda_hid > 0 and expected exit_hidden file is missing!
    dry_m = DryCausalLM(vocab_size=64, hidden_size=32, n_layers=4, ffn_size=64, n_heads=4)
    chunks = torch.randint(0, 64, (4, 12), dtype=torch.int32)
    cdir = tmp_path / "fail_loud_cache"
    tc = cache_intact_teacher_targets(dry_m, chunks, exit_layers=[2], out_dir=cdir, top_k=16, batch_size=2, device="cpu")
    (cdir / "exit_hidden_L2.pt").unlink()
    with pytest.raises(FileNotFoundError):
        calibrate_carved_cpu_task_agnostic(
            dry_m, tc, strip_layer_range=(1, 2), cal_mode="bias_only", steps=2, lambda_hid=1.0, device="cpu"
        )

    # 12D. _run_full17b_model NEVER self-distills: fails loud in non-dry mode if cal_state is missing,
    # and in standalone dry mode calls cache_intact_teacher_targets on an UNCARVED model!
    with pytest.raises(FileNotFoundError):
        exp17b_cli_main(
            [
                "--out-dir",
                str(tmp_path / "non_dry_missing"),
                "--phases",
                "full17b_qwen25",
                "--device",
                "cpu",
                "--dtype",
                "float32",
            ]
        )

    load_ranges_seen: list[tuple[int, int] | None] = []
    orig_loader = exp17b_cli_mod._load_model_and_tokenizer

    def _spy_load(repo_id, *, strip_layer_range, device, dtype, dry, seed):
        load_ranges_seen.append(strip_layer_range)
        return orig_loader(repo_id, strip_layer_range=strip_layer_range, device=device, dtype=dtype, dry=dry, seed=seed)

    monkeypatch.setattr(exp17b_cli_mod, "_load_model_and_tokenizer", _spy_load)
    rc_standalone = exp17b_cli_main(
        [
            "--out-dir",
            str(tmp_path / "dry_standalone_full"),
            "--phases",
            "full17b_qwen25",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
        ]
    )
    monkeypatch.undo()
    assert rc_standalone == 0
    assert load_ranges_seen[0] is None, f"Standalone full17b did NOT load intact K=0 teacher first: {load_ranges_seen}"
    assert load_ranges_seen[1] == (2, 3)

    # 12E. S3 upload/pull helpers ALWAYS pass --region us-east-1!
    aws_cmds: list[list[str]] = []
    monkeypatch.setattr(exp17b_cli_mod.shutil, "which", lambda name: "/usr/bin/aws" if name == "aws" else None)

    def _fake_run(cmd, **kwargs):
        del kwargs
        aws_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(exp17b_cli_mod.subprocess, "run", _fake_run)
    dummy_file = tmp_path / "dummy.json"
    dummy_file.write_text("{}\n", encoding="utf-8")
    assert exp17b_cli_mod._s3_pull_prefix("s3://test-bucket/exp17b", tmp_path / "s3_pull") is True
    assert exp17b_cli_mod._s3_upload_file(dummy_file, "s3://test-bucket/exp17b", "dummy.json") is True
    monkeypatch.undo()
    assert len(aws_cmds) == 2
    for cmd in aws_cmds:
        assert "--region" in cmd and cmd[cmd.index("--region") + 1] == "us-east-1"

    # 12F. Eviction safety: full17b_qwen25 followed by baselines_lora MUST NOT evict Qwen2.5-7B!
    evicted_repos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        exp17b_cli_mod,
        "_maybe_evict",
        lambda repo_id, tag, dry, no_evict: evicted_repos.append((repo_id, tag)),
    )
    rc_ev = exp17b_cli_main(
        [
            "--out-dir",
            str(tmp_path / "dry_standalone_full"),
            "--phases",
            "full17b_qwen25",
            "baselines_lora",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
        ]
    )
    monkeypatch.undo()
    assert rc_ev == 0
    assert (exp17b_cli_mod.QWEN25_7B_REPO, "full17b_qwen25") not in evicted_repos
    assert (exp17b_cli_mod.QWEN25_7B_REPO, "qwen25_7b_intact_lora") in evicted_repos


