"""CPU unit tests for Experiment 8: English Rosetta Stone Alignment & Teleportation."""
from __future__ import annotations

import copy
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

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
from studies.borrowed_geometry.lib.exp8_rosetta import (
    MeanAnchoredEnglishPCAModel,
    align_passages_across_tokenizers,
    build_word_end_map,
    compute_english_pca_basis,
    compute_english_subspace_overlap,
    evaluate_rosetta_modes_and_controls,
    extract_prefix_english_states,
    fit_rosetta_ridge_cv,
    fit_word_permuted_rosetta_ridge,
    gather_aligned_states,
    load_rosetta_passages,
    make_repeated_passages,
    make_spectrum_matched_random_orthogonal_map,
    normalize_ascii_prose,
)
from studies.borrowed_geometry.lib.tasks import AssociativeRecallTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "rosetta_wikitext_320.jsonl"


# ---------------------------------------------------------------------------
# Mock fast tokenizers with deliberately different subword splits & BOS/EOS
# ---------------------------------------------------------------------------

class _MockFastTokenizer:
    """Fast tokenizer mock supporting arbitrary subword chunking and special tokens."""

    def __init__(
        self,
        chunk_size: int,
        n_bos: int = 1,
        add_eos: bool = True,
        attach_leading_space: bool = False,
        vocab_size: int = 257,
        is_fast: bool = True,
    ):
        self.chunk_size = int(chunk_size)
        self.n_bos = int(n_bos)
        self.add_eos = bool(add_eos)
        self.attach_leading_space = bool(attach_leading_space)
        self.vocab_size = int(vocab_size)
        self.is_fast = bool(is_fast)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        return_special_tokens_mask: bool = False,
        truncation: bool = True,
        max_length: int = 256,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        spec_mask: list[int] = []

        if add_special_tokens:
            for b in range(self.n_bos):
                input_ids.append(1 + b)
                offsets.append((0, 0))
                spec_mask.append(1)

        n = len(text)
        pos = 0
        while pos < n:
            if text[pos] == " ":
                if self.attach_leading_space:
                    start = pos
                    pos += 1
                    w_start = pos
                    while pos < n and text[pos] != " ":
                        pos += 1
                    w_end = pos
                    # Split [w_start, w_end) into subwords; first piece includes leading space
                    cur = w_start
                    first = True
                    while cur < w_end:
                        nxt = min(cur + self.chunk_size, w_end)
                        seg_s = start if first else cur
                        seg_e = nxt
                        tok_id = (sum(ord(c) for c in text[seg_s:seg_e]) % (self.vocab_size - 10)) + 10
                        input_ids.append(tok_id)
                        offsets.append((seg_s, seg_e))
                        spec_mask.append(0)
                        cur = nxt
                        first = False
                else:
                    pos += 1
                continue

            w_start = pos
            while pos < n and text[pos] != " ":
                pos += 1
            w_end = pos
            cur = w_start
            while cur < w_end:
                nxt = min(cur + self.chunk_size, w_end)
                tok_id = (sum(ord(c) for c in text[cur:nxt]) % (self.vocab_size - 10)) + 10
                input_ids.append(tok_id)
                offsets.append((cur, nxt))
                spec_mask.append(0)
                cur = nxt

        if add_special_tokens and self.add_eos:
            input_ids.append(2)
            offsets.append((0, 0))
            spec_mask.append(1)

        if truncation and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            offsets = offsets[:max_length]
            spec_mask = spec_mask[:max_length]

        out: dict[str, Any] = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long) if return_tensors == "pt" else input_ids
        }
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        if return_special_tokens_mask:
            out["special_tokens_mask"] = spec_mask
        return out


# ---------------------------------------------------------------------------
# Tiny mock HF causal transformer (GQA-safe, bias-free o_proj)
# ---------------------------------------------------------------------------

class _TinySelfAttn(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.is_causal = True
        self.config = SimpleNamespace(
            num_attention_heads=num_heads,
            head_dim=self.head_dim,
            hidden_size=hidden_size,
            _attn_implementation="eager",
        )
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: Tensor, attention_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        B, T, H = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + attention_mask
        else:
            causal = torch.triu(torch.ones(T, T, device=hidden_states.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), torch.finfo(scores.dtype).min)
        attn_w = F.softmax(scores.float(), dim=-1).to(hidden_states.dtype)
        ctx = (attn_w @ v).transpose(1, 2).reshape(B, T, H)
        return self.o_proj(ctx), attn_w


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.self_attn = _TinySelfAttn(hidden_size, num_heads)
        self.mlp_up = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.mlp_down = nn.Linear(hidden_size * 2, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor]:
        attn_out, _ = self.self_attn(hidden_states, attention_mask=attention_mask)
        h = hidden_states + 0.25 * attn_out
        h = h + 0.25 * self.mlp_down(F.silu(self.mlp_up(h)))
        return (h,)


class _TinyHFModel(nn.Module):
    def __init__(self, vocab_size: int = 257, hidden_size: int = 32, num_layers: int = 6, num_heads: int = 4, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            _attn_implementation="eager",
        )
        self.model = nn.Module()
        self.model.config = self.config
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList([_TinyDecoderLayer(hidden_size, num_heads) for _ in range(num_layers)])

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens


def _make_orthogonal_conjugated_layer(src_layer: _TinyDecoderLayer, Q: Tensor) -> _TinyDecoderLayer:
    """Construct a layer B = Q A Q^T so B(x @ Q.T) == A(x) @ Q.T identically (for exact teleportation test)."""
    dst = copy.deepcopy(src_layer)
    with torch.no_grad():
        # For linear y = x @ W.T: if x_B = x_A @ Q.T, then x_B @ (W @ Q.T).T = x_A @ W.T
        # For output y_B = y_A @ Q.T = (h @ W_out.T) @ Q.T = h @ (Q @ W_out).T
        dst.self_attn.q_proj.weight.copy_(src_layer.self_attn.q_proj.weight @ Q.T)
        dst.self_attn.k_proj.weight.copy_(src_layer.self_attn.k_proj.weight @ Q.T)
        dst.self_attn.v_proj.weight.copy_(src_layer.self_attn.v_proj.weight @ Q.T)
        dst.self_attn.o_proj.weight.copy_(Q @ src_layer.self_attn.o_proj.weight)
        dst.mlp_up.weight.copy_(src_layer.mlp_up.weight @ Q.T)
        dst.mlp_down.weight.copy_(Q @ src_layer.mlp_down.weight)
    return dst


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_bundled_wikitext_corpus_and_repeated_passages():
    assert DATA_PATH.is_file(), f"Missing bundled corpus at {DATA_PATH}"
    passages = load_rosetta_passages(DATA_PATH, n_passages=320)
    assert len(passages) == 320

    for i, p in enumerate(passages):
        assert p["id"] == i
        text = p["text"]
        assert text.isascii()
        assert not (text.startswith("=") and text.endswith("="))
        assert normalize_ascii_prose(text) == text
        n_words = len(text.split())
        assert 90 <= n_words <= 150, f"Passage {i} has {n_words} words"

    # Normalize helper rejects headings and non-ASCII
    assert normalize_ascii_prose(" = History = \n") is None
    assert normalize_ascii_prose("Café résumé with non-ASCII") is None
    assert normalize_ascii_prose("He said \u201chello\u201d \u2014 cleanly.") == 'He said "hello" - cleanly.'

    # Repeated passages have exact split_char_idx
    rep = make_repeated_passages(passages[:5], words=60)
    assert len(rep) == 5
    for r in rep:
        idx = r["split_char_idx"]
        span = r["text"][: idx - 1]
        assert r["text"][idx - 1] == " "
        assert r["text"][idx:] == span
        assert len(span.split()) == 60


def test_word_boundary_alignment_across_different_tokenizers():
    passages = load_rosetta_passages(DATA_PATH, n_passages=8)
    tok_a = _MockFastTokenizer(chunk_size=3, n_bos=1, add_eos=True, attach_leading_space=False)
    tok_b = _MockFastTokenizer(chunk_size=5, n_bos=2, add_eos=False, attach_leading_space=True)

    # Non-fast tokenizer must fail loud
    slow_tok = _MockFastTokenizer(chunk_size=3, is_fast=False)
    with pytest.raises(ValueError, match="fast tokenizer"):
        build_word_end_map(slow_tok, passages[0]["text"])

    idx_a, idx_b, passage_ids = align_passages_across_tokenizers(
        tok_a, tok_b, passages, warmup_tokens=16, max_len=256
    )
    assert len(idx_a) == len(passages)
    assert len(idx_b) == len(passages)
    assert int(passage_ids.shape[0]) == sum(len(x) for x in idx_a)

    for p_i, p in enumerate(passages):
        text = p["text"]
        assert len(idx_a[p_i]) == len(idx_b[p_i]) >= 20
        off_a = tok_a(text, return_offsets_mapping=True, max_length=256)["offset_mapping"]
        off_b = tok_b(text, return_offsets_mapping=True, max_length=256)["offset_mapping"]
        for ia, ib in zip(idx_a[p_i], idx_b[p_i]):
            assert ia >= 16 and ib >= 16
            ea = off_a[ia][1]
            eb = off_b[ib][1]
            assert ea == eb
            assert text[ea - 1] != " "
            assert ea == len(text) or text[ea] == " "

    # Repeated passages with min_char_end="split_char_idx" keep ONLY second-half word ends
    rep = make_repeated_passages(passages[:4], words=45)
    r_idx_a, r_idx_b, _ = align_passages_across_tokenizers(
        tok_a, tok_b, rep, warmup_tokens=16, max_len=256, min_char_end="split_char_idx"
    )
    for p_i, r in enumerate(rep):
        off_a = tok_a(r["text"], return_offsets_mapping=True, max_length=256)["offset_mapping"]
        assert len(r_idx_a[p_i]) >= 20
        for ia in r_idx_a[p_i]:
            assert off_a[ia][1] >= r["split_char_idx"]


def test_extract_prefix_english_states_and_row_shuffle_parity():
    passages = load_rosetta_passages(DATA_PATH, n_passages=4)
    tok = _MockFastTokenizer(chunk_size=4, n_bos=1, add_eos=True)
    hf = _TinyHFModel(hidden_size=24, num_layers=6, num_heads=4, seed=11)

    res = extract_prefix_english_states(
        hf,
        layer_in=2,
        layer_mid=3,
        layer_out=5,
        passages=passages,
        tok=tok,
        device="cpu",
        compute_dtype=torch.float32,
        batch_size=2,
    )
    assert len(res["in"]) == 4
    assert res["in"][0].dtype == torch.float32
    assert res["in"][0].shape == (res["token_lengths"][0], 24)

    # Verify exact parity with FrozenHFSlice on [layer_in, layer_out]
    slice_clean = FrozenHFSlice.from_hf_model(hf, start=2, end=5, compute_dtype=torch.float32, mode="pretrained")
    out_from_slice = slice_clean(res["in"][0].unsqueeze(0))[0]
    assert torch.allclose(out_from_slice, res["out"][0], atol=1e-5)

    # Row-shuffle keeps L0..layer_in-1 ("in") identical and matches FrozenHFSlice(mode="row_shuffle")!
    res_rs = extract_prefix_english_states(
        hf,
        layer_in=2,
        layer_mid=3,
        layer_out=5,
        passages=passages,
        tok=tok,
        device="cpu",
        compute_dtype=torch.float32,
        batch_size=2,
        row_shuffle_slice_seed=77,
    )
    assert torch.allclose(res["in"][0], res_rs["in"][0], atol=1e-6)
    assert not torch.allclose(res["out"][0], res_rs["out"][0], atol=1e-3)

    slice_rs = FrozenHFSlice.from_hf_model(
        hf, start=2, end=5, compute_dtype=torch.float32, mode="row_shuffle", shuffle_seed=77
    )
    out_from_slice_rs = slice_rs(res_rs["in"][0].unsqueeze(0))[0]
    assert torch.allclose(out_from_slice_rs, res_rs["out"][0], atol=1e-5)


def test_rosetta_ridge_cv_spectrum_matched_and_word_permuted():
    torch.manual_seed(0)
    n_passages = 20
    toks_per_p = 25
    N = n_passages * toks_per_p
    H_src, H_dst = 32, 24

    X = torch.randn(N, H_src) * 1.5 + torch.linspace(-2.0, 2.0, H_src)
    W_true = torch.randn(H_dst, H_src) * 0.4
    b_true = torch.randn(H_dst) * 0.8
    Y = F.linear(X, W_true, b_true) + 0.02 * torch.randn(N, H_dst)
    pids = torch.arange(n_passages).repeat_interleave(toks_per_p)

    # PCA basis check
    U_r, mx_pca, rms_eng = compute_english_pca_basis(X, rank=16)
    assert U_r.shape == (H_src, 16)
    assert torch.allclose(U_r.T @ U_r, torch.eye(16), atol=1e-5)
    assert torch.allclose(mx_pca, X.mean(dim=0), atol=1e-5)
    assert rms_eng > 0.0

    # Ridge CV recovers true map with cv_r2 > 0.99
    fit = fit_rosetta_ridge_cv(X, Y, pids)
    assert fit["S"].shape == (H_dst, H_src)
    assert fit["b"].shape == (H_dst,)
    assert fit["cv_r2"] > 0.99

    # Spectrum-matched random orthogonal map preserves exact singular values and mx -> my
    rand_map = make_spectrum_matched_random_orthogonal_map(fit["S"], fit["mx"], fit["my"], seed=123)
    s_orig = torch.linalg.svdvals(fit["S"].double())
    s_rand = torch.linalg.svdvals(rand_map["S"].double())
    assert torch.allclose(s_orig, s_rand, atol=1e-5)
    assert not torch.allclose(fit["S"], rand_map["S"], atol=1e-2)
    mapped_mx = F.linear(fit["mx"], rand_map["S"], rand_map["b"])
    assert torch.allclose(mapped_mx, fit["my"], atol=1e-5)

    # Word-permuted Ridge collapses cv_r2 <= 0
    perm_fit = fit_word_permuted_rosetta_ridge(X, Y, pids, alpha=fit["best_alpha"], seed=456)
    assert perm_fit["cv_r2"] <= 0.02


def test_mean_anchored_english_pca_model_and_subspace_overlap():
    hf = _TinyHFModel(hidden_size=32, num_layers=4, num_heads=4, seed=5)
    backbone = FrozenHFSlice.from_hf_model(hf, start=0, end=3, compute_dtype=torch.float32)

    torch.manual_seed(1)
    H_eng_in = torch.randn(200, 32) + torch.linspace(1.0, 3.0, 32)
    H_eng_out = torch.randn(200, 32) - torch.linspace(0.5, 2.5, 32)
    U_in, mx_in, _ = compute_english_pca_basis(H_eng_in, rank=16)
    U_out, mx_out, _ = compute_english_pca_basis(H_eng_out, rank=16)

    task = AssociativeRecallTask(num_bits=4)
    model = MeanAnchoredEnglishPCAModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        U_in=U_in,
        mx_in=mx_in,
        U_out=U_out,
        mx_out=mx_out,
        init_seed=7,
        loss_kind="bce",
    )

    batch = task.sample(batch_size=8, length=4, seed=99)
    h_in = model.encode_to_backbone_in(batch.inputs)
    # Verify h_in - mx_in lies strictly in span(U_in) (zero orthogonal leakage!)
    delta = h_in - mx_in
    proj = (delta @ U_in) @ U_in.T
    assert torch.allclose(delta, proj, atol=1e-5)

    loss, metrics = model(batch)
    assert torch.isfinite(loss)
    assert 0.0 <= metrics["bit_err"] <= 1.0

    # Effective W_in lies 100% in span(U_in)
    ov = compute_english_subspace_overlap(model.effective_W_in(), U_in, ranks=(8, 16))
    assert ov["16"]["energy_frac"] == pytest.approx(1.0, abs=1e-5)
    assert ov["16"]["enrichment"] == pytest.approx(32.0 / 16.0, abs=1e-4)

    # Trainable state dict roundtrip
    sd = model.trainable_state_dict()
    assert set(sd.keys()) == {"input_enc.weight", "input_enc.bias", "decoder.weight", "decoder.bias"}
    model.load_trainable_state_dict(sd)


def test_evaluate_rosetta_modes_controls_and_causal_head_knockout():
    H = 32
    hf_a = _TinyHFModel(hidden_size=H, num_layers=6, num_heads=4, seed=21)
    slice_a = FrozenHFSlice.from_hf_model(hf_a, start=2, end=5, compute_dtype=torch.float32)

    # Construct slice_b as an EXACT orthogonal conjugation Q slice_a Q^T
    gen = torch.Generator(device="cpu").manual_seed(999)
    Q, _ = torch.linalg.qr(torch.randn(H, H, generator=gen, dtype=torch.float64))
    Q = Q.float()
    b_layers = nn.ModuleList([_make_orthogonal_conjugated_layer(lyr, Q) for lyr in slice_a.layers])
    slice_b = FrozenHFSlice(
        layers=b_layers,
        rotary_emb=None,
        hidden_dim=H,
        layer_indices=[2, 3, 4, 5],
        layer_types=[None] * 4,
        attn_impl="eager",
        compute_dtype=torch.float32,
        mode="pretrained",
    )
    slice_b_rs = FrozenHFSlice(
        layers=copy.deepcopy(b_layers),
        rotary_emb=None,
        hidden_dim=H,
        layer_indices=[2, 3, 4, 5],
        layer_types=[None] * 4,
        attn_impl="eager",
        compute_dtype=torch.float32,
        mode="row_shuffle",
        shuffle_seed=7,
    )

    task = AssociativeRecallTask(num_bits=4)
    model_a = LinearTransferModel(slice_a, task.input_dim, task.output_dim, init_seed=3, loss_kind="bce")
    model_b = LinearTransferModel(slice_b, task.input_dim, task.output_dim, init_seed=4, loss_kind="bce")

    # Exact Rosetta maps for orthogonal conjugation B = Q A Q^T:
    # S_in: A -> B is Q (bias 0), S_mid: A -> B is Q (bias 0), S_out: B -> A is Q.T (bias 0)
    zero_v = torch.zeros(H)
    exact_a_to_b = {"S": Q, "b": zero_v, "mx": zero_v, "my": zero_v}
    exact_b_to_a = {"S": Q.T, "b": zero_v, "mx": zero_v, "my": zero_v}

    # Dummy word-permuted maps
    torch.manual_seed(55)
    perm_map = {"S": torch.randn(H, H) * 0.05, "b": zero_v, "mx": zero_v, "my": zero_v}

    rosetta_maps = {
        "S_in": exact_a_to_b,
        "S_mid": exact_a_to_b,
        "S_out": exact_b_to_a,
        "S_in_perm": perm_map,
        "S_mid_perm": perm_map,
        "S_out_perm": perm_map,
        "S_out_rs": exact_b_to_a,
        "S_mid_rs": exact_a_to_b,
    }

    # Synthetic english_probe_b covering layers [2, 3, 4, 5] x 4 heads = 16 heads
    probe_heads = []
    for li, gL in enumerate([2, 3, 4, 5]):
        for h in range(4):
            probe_heads.append({
                "layer": gL,
                "head": h,
                "induction": 0.05 * (li + 1) + 0.1 * h,
                "prev_token": 0.1 * (4 - li) + 0.05 * h,
                "dup_token": 0.02 * (li + h),
                "entropy": 1.0 + 0.1 * h,
            })
    english_probe_b = {"n_heads": 4, "layer_indices": [2, 3, 4, 5], "heads": probe_heads}

    out = evaluate_rosetta_modes_and_controls(
        model_a=model_a,
        slice_b=slice_b,
        split_a=2,
        split_b=2,
        rosetta_maps=rosetta_maps,
        task=task,
        eval_lengths=[4, 6],
        device="cpu",
        model_b=model_b,
        rms_eng_b_in=1.0,
        slice_b_row_shuffle=slice_b_rs,
        english_probe_b=english_probe_b,
        n_eval=16,
        batch_size=8,
        knockout_ks=(1, 4),
        knockout_rand_draws=3,
        seed=42,
    )

    modes = out["modes"]
    expected_modes = {
        "intact_A",
        "intact_B",
        "mode1a",
        "mode1b",
        "mode2_affine_none",
        "mode2_affine_rms",
        "mode2_linear_none",
        "mode2_linear_rms",
        "bypass_B",
        "bypass_A_pre",
        "bypass_B_post",
        "mode1a_S_rand",
        "mode2_S_rand",
        "mode1a_word_perm",
        "mode2_word_perm",
        "mode2_row_shuffle_B",
        "mode1a_row_shuffle_B",
    }
    assert expected_modes.issubset(set(modes.keys()))

    # Exact orthogonal conjugation must match intact_A identically in Mode 1a & Mode 2!
    for lk in ("4", "6"):
        assert modes["mode1a"][lk] == pytest.approx(modes["intact_A"][lk], abs=1e-6)
        assert modes["mode2_affine_none"][lk] == pytest.approx(modes["intact_A"][lk], abs=1e-6)
        assert modes["mode2_linear_none"][lk] == pytest.approx(modes["intact_A"][lk], abs=1e-6)

    # Causal head knockout inside untrained target Model B
    ko = out["head_knockout_in_B"]
    assert ko is not None
    assert set(ko["ablations"].keys()) == {"zero", "mean"}
    for mode in ("zero", "mean"):
        assert set(ko["ablations"][mode].keys()) == {"1", "4"}
        for k_str in ("1", "4"):
            entry = ko["ablations"][mode][k_str]
            assert "top_ind_plus_prev" in entry
            assert "top_induction" in entry
            assert "top_prev_token" in entry
            assert len(entry["random_draws"]["draws"]) == 3
            assert set(entry["random_draws"]["mean"].keys()) == {"4", "6"}
