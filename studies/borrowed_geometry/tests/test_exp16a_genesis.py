"""Tests for Experiment 16A: Multi-Universe Genesis (0 -> 1B Tokens)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch

from studies.borrowed_geometry.experiments.exp16a_genesis_eval import main as eval_cli_main
from studies.borrowed_geometry.experiments.exp16a_train_universe import main as train_cli_main
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, FrozenCompilerSlice, TinyCompilerLM
from studies.borrowed_geometry.lib.exp11_compiler import _forward_slice_with_head_knockout
from studies.borrowed_geometry.lib.exp16a_genesis import (
    GENESIS_88M_CONFIG,
    GENESIS_CKPT_STEPS,
    GENESIS_CKPT_TOKENS_M,
    MemmapBatchSampler,
    build_genesis_model,
    count_unique_params,
    prepare_english_memmap,
    prepare_proteins_memmap,
    sample_universe_a_integers,
)


def test_genesis_88m_exact_param_count() -> None:
    model = build_genesis_model(GENESIS_88M_CONFIG, init_seed=42)
    assert count_unique_params(model) == 88_099_584
    assert model.non_embedding_param_count() == 84_953_856
    assert GENESIS_88M_CONFIG.vocab_size == 4096
    assert GENESIS_88M_CONFIG.max_seq_len == 512
    assert GENESIS_88M_CONFIG.tie_word_embeddings is True
    assert list(GENESIS_CKPT_TOKENS_M) == [0, 1, 3, 10, 30, 100, 300, 600, 1000]
    assert [GENESIS_CKPT_STEPS[m] for m in GENESIS_CKPT_TOKENS_M] == [
        0, 15, 46, 153, 458, 1526, 4578, 9155, 15259
    ]


def test_zero_mlp_slice_and_head_knockout_parity() -> None:
    cfg = CompilerConfig(
        n_layers=4,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=64,
        max_seq_len=32,
    )
    lm = TinyCompilerLM(cfg, init_seed=77)
    sl_full = FrozenCompilerSlice(lm, start=0, end=4, zero_mlp=False, compute_dtype=torch.float32)
    sl_attn = FrozenCompilerSlice(lm, start=0, end=4, zero_mlp=True, compute_dtype=torch.float32)

    assert sl_attn.zero_mlp is True
    for i, blk in enumerate(sl_attn.layers):
        assert getattr(blk, "zero_mlp", False) is True
        assert blk.norm2 is None
        assert blk.gate_proj is None
        assert blk.up_proj is None
        assert blk.down_proj is None
        # Attention weights & norm1 must be bit-identical to source TinyCompilerLM
        assert torch.equal(blk.norm1.weight, lm.layers[i].norm1.weight)
        assert torch.equal(blk.q_proj.weight, lm.layers[i].q_proj.weight)
        assert torch.equal(blk.k_proj.weight, lm.layers[i].k_proj.weight)
        assert torch.equal(blk.v_proj.weight, lm.layers[i].v_proj.weight)
        assert torch.equal(blk.o_proj.weight, lm.layers[i].o_proj.weight)

    # sub_slice preserves zero_mlp=True
    sub = sl_attn.sub_slice(1, 2)
    assert sub.zero_mlp is True
    assert len(sub.layers) == 2
    assert sub.layers[0].gate_proj is None

    # Forward pass parity with _forward_slice_with_head_knockout (empty & non-empty ablate)
    x = torch.randn(2, 12, 32)
    y_attn = sl_attn(x)
    y_full = sl_full(x)
    assert torch.isfinite(y_attn).all()
    assert not torch.allclose(y_attn, y_full, atol=1e-5)

    y_ko_empty = _forward_slice_with_head_knockout(sl_attn, x, {})
    assert torch.allclose(y_attn, y_ko_empty, atol=1e-6)

    y_ko_head = _forward_slice_with_head_knockout(sl_attn, x, {0: {0}, 2: {1, 3}})
    assert torch.isfinite(y_ko_head).all()
    assert not torch.allclose(y_attn, y_ko_head, atol=1e-5)

    # RowShuffle(Attn-Only) works cleanly on zero_mlp=True
    sl_shuf = FrozenCompilerSlice(
        lm, start=0, end=4, mode="row_shuffle", shuffle_seed=42, zero_mlp=True, compute_dtype=torch.float32
    )
    y_shuf = sl_shuf(x)
    assert torch.isfinite(y_shuf).all()
    assert not torch.allclose(y_attn, y_shuf, atol=1e-5)


def test_universe_a_integers_generator() -> None:
    toks1 = sample_universe_a_integers(batch_size=32, seq_len=128, vocab_size=4096, rng=1234)
    toks2 = sample_universe_a_integers(batch_size=32, seq_len=128, vocab_size=4096, rng=1234)
    assert toks1.shape == (32, 128)
    assert toks1.dtype == torch.long
    assert torch.equal(toks1, toks2)
    assert int(toks1.min().item()) >= 0
    assert int(toks1.max().item()) <= 4095
    assert bool((toks1[:, -1] == 4095).all().item())
    # Non-trivial diversity across the vocabulary
    assert int(torch.unique(toks1[:, :-1]).numel()) > 200


def test_bpe_4096_memmap_packing_dry(tmp_path: Path) -> None:
    # Real runs must refuse synthetic_fallback=True
    with pytest.raises(ValueError, match="ONLY permitted when dry=True"):
        prepare_proteins_memmap(tmp_path / "p_bad", dry=False, synthetic_fallback=True)
    with pytest.raises(ValueError, match="ONLY permitted when dry=True"):
        prepare_english_memmap(tmp_path / "e_bad", dry=False, synthetic_fallback=True)

    p_meta = prepare_proteins_memmap(
        tmp_path / "proteins",
        target_train_tokens=8192,
        target_val_tokens=2048,
        vocab_size=4096,
        dry=True,
        synthetic_fallback=True,
        seed=42,
    )
    assert p_meta["train_tokens"] == 8192
    assert p_meta["val_tokens"] == 2048
    p_arr = np.memmap(p_meta["train_path"], dtype=np.uint16, mode="r")
    assert p_arr.shape == (8192,)
    assert int(p_arr.max()) <= 4095

    e_meta = prepare_english_memmap(
        tmp_path / "english",
        target_train_tokens=8192,
        target_val_tokens=2048,
        vocab_size=4096,
        dry=True,
        synthetic_fallback=True,
        seed=42,
    )
    assert e_meta["train_tokens"] == 8192
    assert e_meta["val_tokens"] == 2048
    sampler = MemmapBatchSampler(e_meta["train_path"], seq_len=32, seed=7)
    x, y = sampler.sample_batch(batch_size=4, step_idx=0)
    assert x.shape == (4, 32) and y.shape == (4, 32)
    assert int(x.max().item()) <= 4095


def test_uniref50_midstream_range_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip
    import http.client
    from studies.borrowed_geometry.lib import exp16a_genesis as mod

    fasta_text = ">seq1\nMKTLLLTLVVVTIVCLDLGYT\n>seq2\nACDEFGHIKLMNPQRSTVWY\n>seq3\nGXGXXGVAVKDFGHRDKDEL\n"
    gz_bytes = gzip.compress(fasta_text.encode("ascii"))
    drop_at = len(gz_bytes) // 2
    calls: list[dict[str, str] | None] = []

    class _FakeResp:
        def __init__(self, start: int, fail_once: bool):
            self._pos = start
            self._fail_once = fail_once
            self.status = 206 if start > 0 else 200

        def read(self, n: int) -> bytes:
            if self._fail_once and self._pos >= drop_at:
                self._fail_once = False
                raise http.client.IncompleteRead(b"")
            if self._pos >= len(gz_bytes):
                return b""
            end = min(len(gz_bytes), self._pos + n)
            if self._fail_once and end > drop_at:
                end = drop_at
            chunk = gz_bytes[self._pos : end]
            self._pos = end
            return chunk

        def close(self) -> None:
            pass

    def _fake_open(url: str, *, max_attempts: int = 4, timeout: int = 120, extra_headers=None):
        calls.append(extra_headers)
        if extra_headers and "Range" in extra_headers:
            start = int(extra_headers["Range"].split("=")[1].rstrip("-"))
            return _FakeResp(start=start, fail_once=False)
        return _FakeResp(start=0, fail_once=True)

    monkeypatch.setattr(mod, "_open_url_with_retry", _fake_open)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

    seqs = list(mod._iter_uniref50_fasta_sequences(chunk_bytes=16))
    assert seqs == [
        "MKTLLLTLVVVTIVCLDLGYT",
        "ACDEFGHIKLMNPQRSTVWY",
        "GXGXXGVAVKDFGHRDKDEL",
    ]
    assert len(calls) == 2
    assert calls[0] is None
    assert calls[1] == {"Range": f"bytes={drop_at}-"}


def test_cli_train_and_eval_end_to_end_dry(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "train_out"

    # Train all 3 universes in --dry mode (tiny model, 2 ckpts: 0M & 1M)
    for u in ("integers", "proteins", "english"):
        rc = train_cli_main(
            [
                "--universe",
                u,
                "--out-dir",
                str(ckpt_root),
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--dry",
            ]
        )
        assert rc == 0
        assert (ckpt_root / "checkpoints" / u / f"{u}_0M.pt").is_file()
        assert (ckpt_root / "checkpoints" / u / f"{u}_1M.pt").is_file()
        assert (ckpt_root / f"{u}_latest_resume.pt").is_file()

    # Verify resume works cleanly on integers (step 2 -> step 4)
    rc_res = train_cli_main(
        [
            "--universe",
            "integers",
            "--out-dir",
            str(ckpt_root),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--total-steps",
            "4",
            "--resume",
            "--dry",
        ]
    )
    assert rc_res == 0
    with open(ckpt_root / "integers_train_summary.json", "r", encoding="utf-8") as fh:
        summ = json.load(fh)
    assert summ["total_steps"] == 4

    # Run full 4-phase Genesis Evaluation Suite in --dry mode
    eval_out = tmp_path / "eval_out"
    rc_eval = eval_cli_main(
        [
            "--ckpt-dir",
            str(ckpt_root / "checkpoints"),
            "--out-dir",
            str(eval_out),
            "--ckpt-tokens-m",
            "0,1",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
        ]
    )
    assert rc_eval == 0

    for fname in (
        "phase_transfer.json",
        "phase_order_params.json",
        "phase_procrustes_traj.json",
        "phase_pentagram.json",
        "exp16a_genesis_summary.json",
    ):
        p = eval_out / fname
        assert p.is_file(), f"Missing {fname}"
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        assert isinstance(data, dict)

    with open(eval_out / "phase_transfer.json", "r", encoding="utf-8") as fh:
        p1 = json.load(fh)
    assert set(p1["full_attn_only"].keys()) == {"integers", "proteins", "english"}
    assert set(p1["full_attn_only"]["integers"]["1M"].keys()) == {"c1a", "c2", "p2", "ks_pde"}
    assert "0M" in p1["row_shuffle_nulls"]["integers"]
    assert "1M" in p1["row_shuffle_nulls"]["integers"]

    with open(eval_out / "phase_order_params.json", "r", encoding="utf-8") as fh:
        p2 = json.load(fh)
    assert "schur_isotropy" in p2["integers"]["1M"]
    assert set(p2["integers"]["1M"]["path_sig"].keys()) == {"c1a", "p2"}
    assert set(p2["integers"]["1M"]["head_knockout"].keys()) == {"c1a", "p2"}
    assert "2" in p2["integers"]["1M"]["head_knockout"]["c1a"]["results_by_k"]

    with open(eval_out / "phase_procrustes_traj.json", "r", encoding="utf-8") as fh:
        p3 = json.load(fh)
    assert len(p3["1M"]) == 6

    with open(eval_out / "phase_pentagram.json", "r", encoding="utf-8") as fh:
        p4 = json.load(fh)
    assert len(p4) == 10
    for pair_res in p4.values():
        assert set(pair_res.keys()) == {"c1a", "c2", "p2"}
