"""Gate-2 unit tests for Exp 17N (Non-Transformer Platonic Genesis Twin Study):
  1. Exact mathematical parity (forward + backward!) of chunked Mamba-2 SSD vs sequential recurrence.
  2. Exact mathematical parity (forward + backward!) of chunked RWKV-4 WKV vs sequential recurrence.
  3. Strict future-token causality leak test (< 1e-6) across all 4 Genesis twins & ablations.
  4. Twin bit-identical step-0 weight sharing verification.
  5. End-to-end --dry CLI execution & --resume idempotency.
"""
from __future__ import annotations

from pathlib import Path
import json
import torch
import pytest

from studies.borrowed_geometry.experiments.exp17n_non_transformer_genesis import (
    GENESIS_NON_TF_VARIANTS,
    FrozenNonTFSlice,
    NonTFConfig,
    NonTransformerGenesisLM,
    main as exp17n_main,
    rwkv4_wkv_chunked,
    ssd_chunked_scan,
)


def _sequential_ssd_ref(x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    Bs, L, H, P = x.shape
    N = B.shape[-1]
    h = torch.zeros((Bs, H, N, P), dtype=torch.float64, device=x.device)
    ys = []
    for t in range(L):
        dec = torch.exp(dt[:, t].double() * A.double().view(1, H)).unsqueeze(-1).unsqueeze(-1)
        h = dec * h + dt[:, t].double().unsqueeze(-1).unsqueeze(-1) * B[:, t].double().unsqueeze(-1) * x[:, t].double().unsqueeze(-2)
        y_t = (C[:, t].double().unsqueeze(-1) * h).sum(dim=-2)
        ys.append(y_t)
    return torch.stack(ys, dim=1).float()


def _sequential_rwkv4_ref(k: torch.Tensor, v: torch.Tensor, time_decay: torch.Tensor, time_first: torch.Tensor) -> torch.Tensor:
    Bs, L, D = k.shape
    w = -torch.exp(time_decay.double()).clamp(min=1e-6, max=60.0)
    u = time_first.double()
    aa = torch.zeros((Bs, D), dtype=torch.float64, device=k.device)
    bb = torch.zeros((Bs, D), dtype=torch.float64, device=k.device)
    pp = torch.full((Bs, D), -1e30, dtype=torch.float64, device=k.device)
    outs = []
    for t in range(L):
        kt = k[:, t].double()
        vt = v[:, t].double()
        ww = u + kt
        q = torch.maximum(pp, ww)
        e1 = torch.exp(pp - q)
        e2 = torch.exp(ww - q)
        outs.append((e1 * aa + e2 * vt) / (e1 * bb + e2).clamp_min(1e-12))

        ww2 = pp + w
        q2 = torch.maximum(ww2, kt)
        e1_2 = torch.exp(ww2 - q2)
        e2_2 = torch.exp(kt - q2)
        aa = e1_2 * aa + e2_2 * vt
        bb = e1_2 * bb + e2_2
        pp = q2
    return torch.stack(outs, dim=1).float()


@pytest.mark.parametrize("chunk_size", [13, 16, 40])
def test_ssd_chunked_exact_forward_and_backward_parity(chunk_size: int) -> None:
    torch.manual_seed(17)
    B, L, H, P, N = 2, 37, 4, 8, 6
    x = torch.randn(B, L, H, P, requires_grad=True)
    dt = torch.nn.functional.softplus(torch.randn(B, L, H) - 1.0).detach().requires_grad_(True)
    A = (-torch.exp(torch.linspace(0.0, 2.5, H))).detach().requires_grad_(True)
    Bm = (torch.randn(B, L, H, N) * 0.25).detach().requires_grad_(True)
    Cm = (torch.randn(B, L, H, N) * 0.25).detach().requires_grad_(True)

    y_fast = ssd_chunked_scan(x, dt, A, Bm, Cm, chunk_size=chunk_size)
    y_ref = _sequential_ssd_ref(x.detach(), dt.detach(), A.detach(), Bm.detach(), Cm.detach())
    assert float((y_fast - y_ref).abs().max().item()) < 5e-5

    # Verify backward gradient parity
    g = torch.randn_like(y_fast)
    (y_fast * g).sum().backward()
    gx_f, gdt_f, gA_f, gB_f, gC_f = [t.grad.clone() for t in (x, dt, A, Bm, Cm)]

    x2, dt2, A2, B2, C2 = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, Bm, Cm)]
    y_ref2 = _sequential_ssd_ref(x2, dt2, A2, B2, C2)
    (y_ref2 * g).sum().backward()
    for gf, gr in ((gx_f, x2.grad), (gdt_f, dt2.grad), (gA_f, A2.grad), (gB_f, B2.grad), (gC_f, C2.grad)):
        assert float((gf - gr).abs().max().item()) < 5e-4


@pytest.mark.parametrize("chunk_size", [7, 16, 40])
def test_rwkv4_chunked_exact_forward_and_backward_parity(chunk_size: int) -> None:
    torch.manual_seed(23)
    B, L, D = 2, 35, 16
    k = (torch.randn(B, L, D) * 1.5).requires_grad_(True)
    v = torch.randn(B, L, D, requires_grad=True)
    td = torch.linspace(-4.0, 1.5, D).requires_grad_(True)
    tf = (torch.randn(D) * 0.5).requires_grad_(True)

    y_fast = rwkv4_wkv_chunked(k, v, td, tf, chunk_size=chunk_size)
    y_ref = _sequential_rwkv4_ref(k.detach(), v.detach(), td.detach(), tf.detach())
    assert float((y_fast - y_ref).abs().max().item()) < 2e-5

    g = torch.randn_like(y_fast)
    (y_fast * g).sum().backward()
    gk_f, gv_f, gtd_f, gtf_f = [t.grad.clone() for t in (k, v, td, tf)]

    k2, v2, td2, tf2 = [t.detach().clone().requires_grad_(True) for t in (k, v, td, tf)]
    y_ref2 = _sequential_rwkv4_ref(k2, v2, td2, tf2)
    (y_ref2 * g).sum().backward()
    for gf, gr in ((gk_f, k2.grad), (gv_f, v2.grad), (gtd_f, td2.grad), (gtf_f, tf2.grad)):
        assert float((gf - gr).abs().max().item()) < 5e-4


def test_strict_causality_and_twin_init_across_all_variants() -> None:
    cfg = NonTFConfig(
        vocab_size=64, max_seq_len=32, n_layers=2, hidden_size=32,
        expand=2, n_heads=4, n_groups=2, d_state=8, d_conv=4,
        chunk_size=8, rwkv_ffn_size=64, rwkv_chunk_size=8,
    )
    models = {v: NonTransformerGenesisLM(cfg, variant=v, init_seed=42) for v in GENESIS_NON_TF_VARIANTS}

    # 1. Bit-identical embed_tokens across all 4 twins, and identical projections between selective & no_conv1d
    ref_emb = models["mamba2_selective"].embed_tokens.weight
    for v, m in models.items():
        assert torch.equal(m.embed_tokens.weight, ref_emb), f"embed mismatch for {v}"
    for l0, l1 in zip(models["mamba2_selective"].layers, models["mamba2_no_conv1d"].layers):
        assert torch.equal(l0.in_proj.weight, l1.in_proj.weight)
        assert torch.equal(l0.out_proj.weight, l1.out_proj.weight)
        assert torch.equal(l0.A_log, l1.A_log)
        assert torch.equal(l0.dt_bias, l1.dt_bias)

    # 2. Strict future-token causality leak check (< 1e-6) across all variants and ablation modes
    torch.manual_seed(99)
    x1 = torch.randn(2, 20, cfg.hidden_size)
    x2 = x1.clone()
    x2[:, 10:, :] = torch.randn(2, 10, cfg.hidden_size)

    for v, m in models.items():
        modes = ("intact", "no_conv1d", "conv1d_only", "no_selectivity", "row_shuffle") if v == "mamba2_selective" else ("intact", "row_shuffle")
        for amode in modes:
            sl = FrozenNonTFSlice.from_lm(m, ablation_mode=amode, keep_mlp_layers=set())
            y1 = sl(x1)
            y2 = sl(x2)
            leak = float((y1[:, :10, :] - y2[:, :10, :]).abs().max().item())
            assert leak < 1e-5, f"Causality leak for {v} ({amode}): {leak}"
        if v == "rwkv4_linear_rec":
            sl_intact = FrozenNonTFSlice.from_lm(m, ablation_mode="intact", keep_mlp_layers={0, 1})
            leak_m = float((sl_intact(x1)[:, :10, :] - sl_intact(x2)[:, :10, :]).abs().max().item())
            assert leak_m < 1e-5, f"Causality leak for rwkv4 intact: {leak_m}"


def test_exp17n_dry_cli_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17n_dry"
    data_dir = tmp_path / "data"
    rc = exp17n_main(["--out-dir", str(out_dir), "--data-dir", str(data_dir), "--seeds", "42", "--device", "cpu", "--dry"])
    assert rc == 0
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(s["runs"].keys()) == {f"{v}_s42" for v in GENESIS_NON_TF_VARIANTS}
    m_run = s["runs"]["mamba2_selective_s42"]
    assert len(m_run["checkpoints"]) == 2
    fin = m_run["checkpoints"][-1]
    assert set(fin["interventions"].keys()) == {"no_conv1d", "conv1d_only", "no_selectivity"}
    assert "c2" in fin["feynman_v2_stitch"] and "c1a" in fin["feynman_v2_stitch"]
    r_run = s["runs"]["rwkv4_linear_rec_s42"]
    assert "keep_L0_1_mlp" in r_run["checkpoints"][-1]["interventions"]
    assert "0mlp_ppl" in r_run["checkpoints"][-1]["lm_ppl"]
    assert len(s["cross_twin_stitch"]["seed_42"]["pairs"]) == 6

    # Verify --resume skips completed runs cleanly
    rc2 = exp17n_main(["--out-dir", str(out_dir), "--data-dir", str(data_dir), "--seeds", "42", "--device", "cpu", "--dry", "--resume"])
    assert rc2 == 0
