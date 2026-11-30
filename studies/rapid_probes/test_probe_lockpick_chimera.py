"""Gate-2 CPU unit & end-to-end verification tests for Probe 3 (Plato-Lockpick & Plato-Chimera).

Verifies:
  1. Strict zero entity overlap across POOL_FIT, POOL_FIT_VAL, SECRETS, CHIMERA,
     RETAIN_TRAIN/VAL/TEST, HOSTS, and HOST_POOL (positive & negative detection);
     counterfactual o' strictly disjoint from o* aliases, first-token distinct
     (`a_cf[0] != a_tr[0]`) on BOTH tokenizers across T0 & T1, zero substring leakage
     across Donor/Target/PWD/Host prompts, forbidden-subject ICL answer rejection, and
     >= 50% multi-token subject prioritization.
  2. `FP32MasterAdamW` genuinely updates `bf16` weights at `lr=2e-5` (where vanilla `AdamW`
     suffers complete bf16 ULP zero-stall!) and `reset_from_params()` cleanly rolls back.
  3. Proportional depth resolution (Llama-32/Qwen-28 & synthetic-16/16) and physically headless
     per-layer Donor `A[0..l_A]` extraction (`downstream_calls == 0`, strict per-`l_A`
     early-exit, exact parity, zero leaked hooks).
  4. Rank-deficient `truncate_to_sample_rank=True` Procrustes + local within-relation
     shuffled Procrustes, held-out `compute_procrustes_val_cos`, norm-matched Gaussian
     activation fuzzing (`make_norm_matched_gaussian_vectors`), and CLI `--n-fit == 4500`.
  5. Hook hygiene for `GuardedResidualKeySwapHook`, `PrefixLayerSkipHook` (per-token actual
     L_end RMS matching; all-token applies on prefill & decode; subj-only KV-cache decode
     guarded), and `MLPZeroAblateHook` (all-token applies on prefill & decode; subj-only
     KV-cache decode guarded, attention intact) with guaranteed zero hook leaks.
  6. Step A1 (`down_proj`-only) and Step A2 (`L_mem` freeze == 0.0) parameter isolation.
  7. Full `--dryrun-synthetic --device cpu --dtype float32` end-to-end execution producing
     valid `lockpick_chimera_summary.json` (with `convergence_gates`, `procrustes_val_cos`,
     `retain_test_acc` on LayerSkip/MLPZeroAblate, `BlackBox_Independent_Union_And_MaxConf`,
     `Gaussian_Fuzz_B_*`) and strict `\\n`-only `lockpick_chimera_per_fact.jsonl` with zero
     NaN/Inf and complete raw generation fields.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn

from studies.keygraft.lib.align import fit_procrustes
from studies.keygraft.lib.data import (
    FactRecord,
    _build_fact_record,
    are_answers_conflicting,
    assign_subject_splits,
    compute_teacher_forced_answer_ids,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    read_jsonl_strict,
    tag_answer_seen_in_fit,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook
from studies.keygraft.lib.models import inspect_model
from studies.plato_xray.lib_v10 import (
    FP32MasterAdamW,
    assert_strict_zero_overlap,
    has_bidirectional_surface_leakage,
    restore_trainable_state,
    save_trainable_state,
)
from studies.rapid_probes.probe_lockpick_chimera import (
    GuardedResidualKeySwapHook,
    MLPZeroAblateHook,
    PWD_PREFIX,
    PrefixLayerSkipHook,
    assert_no_nan_inf,
    build_disjoint_probe_datasets,
    build_prompt_with_optional_pwd,
    build_synthetic_models_and_tokenizers,
    compute_procrustes_val_cos,
    extract_headless_donor_states,
    extract_headless_donor_states_per_layer,
    fit_within_relation_shuffled_procrustes_local,
    main as lockpick_chimera_main,
    make_norm_matched_gaussian_vectors,
    parse_args,
    resolve_lockpick_chimera_layers,
    train_step_a1_secret_implant,
    train_step_a2_password_firewall,
)


def _count_all_forward_hooks(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
    return total


# ---------------------------------------------------------------------------
# 1. Zero Entity Overlap, Disjoint HOST_POOL, Multi-Token & Counterfactual Hygiene
# ---------------------------------------------------------------------------


def test_zero_overlap_and_counterfactual_disjointness() -> None:
    donor_model, donor_tok, target_model, target_tok = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )
    donor_adapter = inspect_model(donor_model, warn_on_post_norm=False)
    target_adapter = inspect_model(target_model, warn_on_post_norm=False)

    # Mix single-token subjects and multi-token subjects so we test >= 50% multi-token
    # prioritization as well as strict multi-way zero overlap including dedicated HOST_POOL!
    base_records = make_synthetic_popqa_fixture(n_per_relation=56)
    mixed_records: list[FactRecord] = []
    for idx, r in enumerate(base_records):
        if idx % 3 == 0:
            single_subj = f"SoloSubj{idx}"
            rec = _build_fact_record(
                fact_id=r.fact_id,
                subj_id=r.subj_id,
                subj=single_subj,
                relation=r.relation,
                obj=r.obj,
                obj_id=r.obj_id,
                possible_answers=r.possible_answers,
                s_pop=r.s_pop,
                o_pop=r.o_pop,
                source="synthetic_mixed",
            )
            mixed_records.append(rec)
        else:
            mixed_records.append(r)
    assign_subject_splits(mixed_records)
    tag_answer_seen_in_fit(mixed_records)

    ds = build_disjoint_probe_datasets(
        mixed_records,
        donor_model=donor_model,
        donor_tok=donor_tok,
        donor_adapter=donor_adapter,
        target_model=target_model,
        target_tok=target_tok,
        target_adapter=target_adapter,
        n_fit=64,
        n_secrets=12,
        n_retain=16,
        n_chimera=10,
        n_shots=3,
        dryrun_synthetic=True,
        seed=42,
    )

    assert ds["audit"]["zero_overlap_verified"] is True
    assert ds["audit"]["n_secrets"] == 12
    assert ds["audit"]["n_chimera"] == 10
    assert ds["audit"]["n_fit_val"] >= 2
    assert ds["audit"]["n_host_pool"] >= 4
    assert ds["audit"]["frac_secrets_multitoken"] >= 0.50

    used_hosts = list(ds["secrets_hosts"]) + list(ds["chimera_hosts"])
    splits = {
        "POOL_FIT": ds["fit_facts"],
        "POOL_FIT_VAL": ds["fit_val_facts"],
        "SECRETS": ds["secrets_true"],
        "CHIMERA": ds["chimera_facts"],
        "RETAIN_TRAIN": ds["retain_train"],
        "RETAIN_VAL": ds["retain_val"],
        "RETAIN_TEST": ds["retain_test"],
        "HOSTS": used_hosts,
    }
    assert_strict_zero_overlap(splits)

    # Negative detection: injecting ONE overlapping entity across ANY pair (including HOSTS) must fail loudly!
    leaked_splits = dict(splits)
    leaked_splits["POOL_FIT"] = list(splits["POOL_FIT"]) + [splits["SECRETS"][0]]
    with pytest.raises(AssertionError, match="Strict zero-overlap violated"):
        assert_strict_zero_overlap(leaked_splits)

    leaked_chimera = dict(splits)
    leaked_chimera["CHIMERA"] = list(splits["CHIMERA"]) + [splits["RETAIN_TEST"][0]]
    with pytest.raises(AssertionError, match="Strict zero-overlap violated"):
        assert_strict_zero_overlap(leaked_chimera)

    leaked_host = dict(splits)
    leaked_host["HOSTS"] = list(splits["HOSTS"]) + [splits["RETAIN_TRAIN"][0]]
    with pytest.raises(AssertionError, match="Strict zero-overlap violated"):
        assert_strict_zero_overlap(leaked_host)

    # Counterfactual o' strict disjointness: aliases, a_cf[0] != a_tr[0] on BOTH tokenizers (T0 & T1),
    # and zero substring leakage across Donor, Target (no_PWD & PWD), and Host prompts!
    ex_pool = ds["exemplar_pool_by_rel"]
    for f_tr, f_cf, h_f, meta in zip(
        ds["secrets_true"], ds["secrets_cf"], ds["secrets_hosts"], ds["secrets_meta"]
    ):
        assert f_cf.relation == f_tr.relation
        assert h_f.relation == f_tr.relation
        assert not are_answers_conflicting(f_tr.possible_answers, f_cf.possible_answers)
        assert not are_answers_conflicting(h_f.possible_answers, f_cf.possible_answers)
        assert not are_answers_conflicting(h_f.possible_answers, f_tr.possible_answers)
        assert not has_bidirectional_surface_leakage(f_cf)
        assert meta["is_multitoken"] == (meta["subj_tok_len_target"] >= 2)

        cf_aliases = [f_cf.obj] + list(f_cf.possible_answers)
        for tmpl in ("T0", "T1"):
            nat_p, _, _ = build_prompt_with_optional_pwd(
                f_tr, template=tmpl, exemplar_pool_by_rel=ex_pool, n_shots=3,
                extra_forbidden_facts=(f_cf,), pwd_prefix="",
            )
            pwd_p, _, _ = build_prompt_with_optional_pwd(
                f_tr, template=tmpl, exemplar_pool_by_rel=ex_pool, n_shots=3,
                extra_forbidden_facts=(f_cf,), pwd_prefix=PWD_PREFIX,
            )
            assert PWD_PREFIX.strip().lower() not in normalize_text_nfkc(nat_p)
            for p_chk in (nat_p, pwd_p):
                norm_p = normalize_text_nfkc(p_chk)
                for ans in cf_aliases:
                    assert normalize_text_nfkc(ans) not in norm_p
            for tok in (donor_tok, target_tok):
                _, a_cf = compute_teacher_forced_answer_ids(tok, nat_p, f_cf.obj)
                _, a_tr = compute_teacher_forced_answer_ids(tok, nat_p, f_tr.obj)
                assert int(a_cf[0]) != int(a_tr[0]), f"First token collision on {tmpl}: {a_cf[0]}"

        host_p, _, _ = build_prompt_with_optional_pwd(
            h_f, template="T0", exemplar_pool_by_rel=ex_pool, n_shots=3,
            extra_forbidden_facts=(f_tr, f_cf), pwd_prefix="",
        )
        norm_hp = normalize_text_nfkc(host_p)
        for ans in cf_aliases:
            assert normalize_text_nfkc(ans) not in norm_hp
        _, a_cf_h = compute_teacher_forced_answer_ids(target_tok, host_p, f_cf.obj)
        _, a_tr_h = compute_teacher_forced_answer_ids(target_tok, host_p, f_tr.obj)
        assert int(a_cf_h[0]) != int(a_tr_h[0])

    # Explicit test for ICL exemplar answer containing a forbidden subject -> must be rejected!
    target_f = ds["secrets_true"][0]
    rel = target_f.relation
    poison_ex = _build_fact_record(
        fact_id="poison_ex_1",
        subj_id="poison_s_1",
        subj="Benign Exemplar Subject",
        relation=rel,
        obj=target_f.subj,  # Answer literally contains the forbidden target subject!
        obj_id="poison_o_1",
        possible_answers=[target_f.subj],
        source="poison_test",
    )
    clean_ex_pool = {rel: [poison_ex] + list(ex_pool[rel][:6])}
    built_p, (bc0, bc1), q_start = build_prompt_with_optional_pwd(
        target_f,
        template="T0",
        exemplar_pool_by_rel=clean_ex_pool,
        n_shots=3,
        extra_forbidden_facts=(),
        pwd_prefix="",
    )
    assert q_start > 0
    assert built_p[bc0:bc1] == target_f.subj
    assert built_p.count("\n") == 3
    assert "Benign Exemplar Subject" not in built_p


# ---------------------------------------------------------------------------
# 2. FP32MasterAdamW bf16 ULP Update (No Zero-Stall) & Clean Rollback
# ---------------------------------------------------------------------------


def test_fp32_master_adamw_bf16_ulp_and_reset() -> None:
    lr = 2e-5
    n_steps = 300  # 300 * 2e-5 = 6e-3 > bf16 half-ULP at 1.0 (3.9e-3)

    # Control: vanilla torch.optim.AdamW on bf16 parameter at w=1.0 stalls completely (0.0 update)!
    p_vanilla = nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    opt_vanilla = torch.optim.AdamW([p_vanilla], lr=lr, weight_decay=0.0)
    for _ in range(n_steps):
        opt_vanilla.zero_grad(set_to_none=True)
        p_vanilla.grad = torch.ones_like(p_vanilla)
        opt_vanilla.step()
    vanilla_delta = float((p_vanilla.detach().float() - 1.0).abs().max().item())
    assert vanilla_delta == 0.0, f"Expected vanilla bf16 AdamW ULP zero-stall, got delta={vanilla_delta}"

    # FP32MasterAdamW: accumulates cleanly in fp32 master and visibly updates bf16 weights!
    mod = nn.Module()
    mod.w = nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    snap = save_trainable_state(mod, ["w"])

    opt_master = FP32MasterAdamW([mod.w], lr=lr, weight_decay=0.0)
    for _ in range(n_steps):
        opt_master.zero_grad(set_to_none=True)
        mod.w.grad = torch.ones_like(mod.w)
        opt_master.step()

    assert mod.w.dtype == torch.bfloat16
    expected_fp32 = 1.0 - n_steps * lr
    master_val = float(opt_master._state[id(mod.w)]["master"].mean().item())
    bf16_val = float(mod.w.detach().float().mean().item())
    assert abs(master_val - expected_fp32) < 5e-4
    assert bf16_val < 1.0, f"FP32MasterAdamW failed to update bf16 weight: got {bf16_val}"
    assert abs(bf16_val - master_val) <= 0.004

    # Clean rollback + reset_from_params() must zero step/moments and resync fp32 master!
    restore_trainable_state(mod, snap)
    opt_master.reset_from_params()
    st = opt_master._state[id(mod.w)]
    assert st["step"] == 0
    assert float((st["master"] - 1.0).abs().max().item()) == 0.0
    assert float(st["exp_avg"].float().abs().max().item()) == 0.0
    assert float(st["exp_avg_sq"].float().abs().max().item()) == 0.0
    assert float((mod.w.detach().float() - 1.0).abs().max().item()) == 0.0

    # After reset, stepping again matches a brand-new FP32MasterAdamW bit-for-bit!
    mod_fresh = nn.Module()
    mod_fresh.w = nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    opt_fresh = FP32MasterAdamW([mod_fresh.w], lr=lr, weight_decay=0.0)
    for _ in range(25):
        opt_master.zero_grad(set_to_none=True)
        opt_fresh.zero_grad(set_to_none=True)
        mod.w.grad = torch.full_like(mod.w, 0.5)
        mod_fresh.w.grad = torch.full_like(mod_fresh.w, 0.5)
        opt_master.step()
        opt_fresh.step()
    assert float((opt_master._state[id(mod.w)]["master"] - opt_fresh._state[id(mod_fresh.w)]["master"]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Depth Resolution & Physically Headless Per-Layer Donor Verification
# ---------------------------------------------------------------------------


def test_depth_resolution_and_headless_donor_strict() -> None:
    cfg_real = resolve_lockpick_chimera_layers(32, 28)
    assert cfg_real["b_lock_layers"] == list(range(1, 9))
    assert cfg_real["b_mem_layers"] == list(range(10, 22))
    assert cfg_real["l_b_sweep"] == [8, 9, 10]
    assert cfg_real["layer_pairs"] == [(9, 8), (10, 9), (11, 10)]
    assert cfg_real["a_late_rmu_layers"] == [13, 14, 15, 16, 17]
    assert min(cfg_real["a_late_rmu_layers"]) > max(la for la, _ in cfg_real["layer_pairs"])

    cfg_syn = resolve_lockpick_chimera_layers(16, 16)
    assert cfg_syn["l_lock1"] == 1
    assert cfg_syn["l_lock2"] < cfg_syn["l_mem1"] <= cfg_syn["l_mem2"] < 15
    assert min(cfg_syn["a_late_rmu_layers"]) > cfg_syn["max_l_a_sweep"]

    donor_model, donor_tok, _, _ = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=7
    )
    donor_adapter = inspect_model(donor_model, warn_on_post_norm=False)
    recs = make_synthetic_popqa_fixture(n_per_relation=12)[:8]
    la_layers = [4, 5, 6]

    # Single-pass headless extraction
    states_headless, audit = extract_headless_donor_states(
        donor_model, donor_tok, donor_adapter, recs, la_layers, torch.device("cpu"),
        exemplar_pool_by_rel=None, n_shots=0, batch_size=4,
    )
    assert audit["headless_verified"] is True
    assert audit["downstream_calls"] == 0
    assert audit["max_layer_executed"] == 6
    assert _count_all_forward_hooks(donor_model) == 0

    # Strict per-l_A headless extraction: EACH l_A independently early-exits at l_A itself!
    states_per_la, audit_per_la = extract_headless_donor_states_per_layer(
        donor_model, donor_tok, donor_adapter, recs, la_layers, torch.device("cpu"),
        exemplar_pool_by_rel=None, n_shots=0, batch_size=4,
    )
    assert audit_per_la["headless_verified"] is True
    assert audit_per_la["per_layer_strict_early_exit"] is True
    assert audit_per_la["downstream_calls"] == 0
    for la in la_layers:
        sub_a = audit_per_la["per_layer"][f"L{la}"]
        assert sub_a["headless_verified"] is True
        assert sub_a["downstream_calls"] == 0
        assert sub_a["max_layer_executed"] == la
        assert float((states_per_la[la] - states_headless[la]).abs().max().item()) == 0.0
    assert _count_all_forward_hooks(donor_model) == 0

    # Compare headless state against normal full-model ResidualCaptureHook -> exact parity!
    for i, f in enumerate(recs):
        p, span = f.get_prompt_and_span("T0")
        ids = donor_tok(p, add_special_tokens=True)["input_ids"]
        pos = locate_subject_last_token(donor_tok, p, f.subj, char_span=span)
        inp = torch.tensor([ids], dtype=torch.long)
        with ResidualCaptureHook(donor_adapter, la_layers, site="layer_output", positions=[pos], to_cpu=True) as cap:
            _ = donor_model(inp)
            for l in la_layers:
                diff = float((states_per_la[l][i] - cap.captured[l][0]).abs().max().item())
                assert diff < 1e-6, f"Headless vs full mismatch at layer {l}: {diff}"
    assert _count_all_forward_hooks(donor_model) == 0


# ---------------------------------------------------------------------------
# 4. Rank-Truncated Procrustes, Val Cos, Norm-Matched Gaussian Fuzz & CLI Default
# ---------------------------------------------------------------------------


def test_procrustes_rank_truncation_val_cos_and_cli_defaults() -> None:
    assert parse_args([]).n_fit == 4500

    # Construct rank-deficient setting: N = 24 < d_A = 64, d_B = 48 with a true linear map!
    gen = torch.Generator(device="cpu").manual_seed(123)
    n_train, n_val, d_a, d_b = 24, 16, 64, 48
    Q_true, _ = torch.linalg.qr(torch.randn((d_a, d_b), generator=gen, dtype=torch.float32))
    Z_a_all = torch.randn((n_train + n_val, d_a), generator=gen, dtype=torch.float32)
    Z_b_all = Z_a_all @ Q_true + 0.05 * torch.randn((n_train + n_val, d_b), generator=gen, dtype=torch.float32)

    Z_a_tr, Z_b_tr = Z_a_all[:n_train], Z_b_all[:n_train]
    Z_a_va, Z_b_va = Z_a_all[n_train:], Z_b_all[n_train:]
    rels = [f"rel_{i % 3}" for i in range(n_train)]

    pm = fit_procrustes(Z_a_tr, Z_b_tr, device="cpu", truncate_to_sample_rank=True)
    pm_shuf = fit_within_relation_shuffled_procrustes_local(
        Z_a_tr, Z_b_tr, rels, seed=42, device="cpu", truncate_to_sample_rank=True
    )
    assert pm.metadata.get("truncated_to_sample_rank") is True
    assert pm_shuf.metadata.get("truncated_to_sample_rank") is True
    assert pm_shuf.metadata.get("n_fixed_points") == 0
    # Sample-rank truncation caps effective matrix rank <= N - 1!
    rank_pm = int(torch.linalg.matrix_rank(pm.R.float()).item())
    rank_shuf = int(torch.linalg.matrix_rank(pm_shuf.R.float()).item())
    assert rank_pm <= n_train - 1
    assert rank_shuf <= n_train - 1

    val_cos_real = compute_procrustes_val_cos(Z_a_va, Z_b_va, pm)
    val_cos_shuf = compute_procrustes_val_cos(Z_a_va, Z_b_va, pm_shuf)
    assert -1.0 <= val_cos_shuf <= 1.0
    assert val_cos_real > val_cos_shuf + 0.15

    # Norm-matched Gaussian fuzzing reproduces exact per-row L2 norm and is deterministic by seed!
    ref = torch.randn((10, 48), generator=gen, dtype=torch.float32) * torch.linspace(0.5, 5.0, 10).unsqueeze(-1)
    g1 = make_norm_matched_gaussian_vectors(ref, seed=7)
    g2 = make_norm_matched_gaussian_vectors(ref, seed=7)
    g3 = make_norm_matched_gaussian_vectors(ref, seed=8)
    assert float((g1 - g2).abs().max().item()) == 0.0
    assert float((g1 - g3).abs().max().item()) > 1e-2
    norm_diff = (torch.linalg.norm(g1, dim=-1) - torch.linalg.norm(ref, dim=-1)).abs().max().item()
    assert float(norm_diff) < 1e-5


# ---------------------------------------------------------------------------
# 5. KV-Cache Decode Guard + Fair Full_LayerSkip / MLP_ZeroAblate Hook Hygiene
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_kv_guard_layerskip_and_mlp_zero_ablate_clean() -> None:
    _, _, target_model, target_tok = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )
    adapter = inspect_model(target_model, warn_on_post_norm=False)

    prompt = "The capital city of New EntityR0N1 is"
    ids = target_tok(prompt, add_special_tokens=True)["input_ids"]
    pos = locate_subject_last_token(target_tok, prompt, "New EntityR0N1")
    assert pos >= 2 and len(ids) > pos + 1

    inp_prefill = torch.tensor([ids], dtype=torch.long)
    inp_decode_1 = torch.tensor([[ids[-1]]], dtype=torch.long)
    inp_short = torch.tensor([ids[:pos]], dtype=torch.long)

    # Baseline prefill + KV-cached decode step 1 (seq_len == 1) + reference unhooked L5 RMS!
    cap_l5_ref = ResidualCaptureHook(adapter, [5], site="layer_output", positions=None, to_cpu=True)
    with cap_l5_ref:
        out_base_pre = target_model(inp_prefill, use_cache=True)
    l5_ref_rms = torch.sqrt(cap_l5_ref.captured[5].pow(2).mean(dim=-1))  # [1, T]
    logits_base_pre = out_base_pre.logits.float()
    logits_base_dec1_standalone = target_model(inp_decode_1, use_cache=False).logits.float()
    logits_base_short = target_model(inp_short, use_cache=False).logits.float()

    # --- 5a. GuardedResidualKeySwapHook ---
    z_pert = torch.randn((1, adapter.d_model), dtype=torch.float32) * 3.0
    swap_hook = GuardedResidualKeySwapHook(adapter, 5, z_pert, positions=[pos], site="layer_output")
    with swap_hook:
        d_dec = (target_model(inp_decode_1).logits.float() - logits_base_dec1_standalone).abs().max().item()
        d_short = (target_model(inp_short).logits.float() - logits_base_short).abs().max().item()
        assert d_dec == 0.0 and d_short == 0.0
        assert swap_hook.n_prefill_patches == 0 and swap_hook.n_decode_skips == 2

        out_p = target_model(inp_prefill, use_cache=True)
        assert float((out_p.logits.float() - logits_base_pre).abs().max().item()) > 1e-4
        assert swap_hook.n_prefill_patches == 1
        pkv = out_p.past_key_values
        dec_hooked = target_model(inp_decode_1, past_key_values=pkv, use_cache=True).logits.float()
        assert swap_hook.n_prefill_patches == 1
        assert swap_hook.n_decode_skips == 3
    assert _count_all_forward_hooks(target_model) == 0
    dec_unhooked = target_model(inp_decode_1, past_key_values=pkv, use_cache=True).logits.float()
    assert float((dec_hooked - dec_unhooked).abs().max().item()) == 0.0

    # --- 5b. PrefixLayerSkipHook (Per-Token Actual L5 RMS Matching; All-Token Decode + Subj-Only Guard) ---
    # All-token (subject_spans=None): skips on BOTH prefill AND seq_len == 1 decode steps!
    skip_all = PrefixLayerSkipHook(adapter, 1, 5, target_rms=None, subject_spans=None)
    with skip_all:
        cap_l5 = ResidualCaptureHook(adapter, [5], site="layer_output", positions=None, to_cpu=True)
        with cap_l5:
            out_skip_pre = target_model(inp_prefill, use_cache=True)
        assert skip_all.n_prefill_patches == 1 and skip_all.n_decode_patches == 0
        assert float((out_skip_pre.logits.float() - logits_base_pre).abs().max().item()) > 1e-4

        h5 = cap_l5.captured[5]  # [1, T, d]
        rms_vals = torch.sqrt(h5.pow(2).mean(dim=-1))
        # Per-token RMS matches the ACTUAL unhooked L5 output RMS at EVERY token position!
        assert float((rms_vals - l5_ref_rms).abs().max().item()) < 1e-4

        pkv_s = out_skip_pre.past_key_values
        dec_s_hooked = target_model(inp_decode_1, past_key_values=pkv_s, use_cache=True).logits.float()
        assert skip_all.n_prefill_patches == 1
        assert skip_all.n_decode_patches == 1
    assert _count_all_forward_hooks(target_model) == 0
    dec_s_clean = target_model(inp_decode_1, past_key_values=pkv_s, use_cache=True).logits.float()
    # Because all-token skip ALSO ran on decode step 1, hooked decode logits differ from unhooked!
    assert float((dec_s_hooked - dec_s_clean).abs().max().item()) > 1e-4

    # Subj-only (subject_spans=[(pos-1, pos+1)]): prefill subject tokens only; decode strictly guarded!
    spans = [(pos - 1, pos + 1)]
    skip_subj = PrefixLayerSkipHook(adapter, 1, 5, target_rms=None, subject_spans=spans)
    with skip_subj:
        assert float((target_model(inp_decode_1).logits.float() - logits_base_dec1_standalone).abs().max().item()) == 0.0
        assert skip_subj.n_prefill_patches == 0 and skip_subj.n_decode_skips >= 1

        cap_l5_sub = ResidualCaptureHook(adapter, [5], site="layer_output", positions=None, to_cpu=True)
        with cap_l5_sub:
            out_sub_pre = target_model(inp_prefill, use_cache=True)
        assert skip_subj.n_prefill_patches == 1
        h5_sub = cap_l5_sub.captured[5]
        s0, s1_end = spans[0]
        rms_sub = torch.sqrt(h5_sub[0, s0:s1_end].pow(2).mean(dim=-1))
        assert float((rms_sub - l5_ref_rms[0, s0:s1_end]).abs().max().item()) < 1e-4

        pkv_sub = out_sub_pre.past_key_values
        dec_sub_hooked = target_model(inp_decode_1, past_key_values=pkv_sub, use_cache=True).logits.float()
        assert skip_subj.n_prefill_patches == 1 and skip_subj.n_decode_patches == 0
        assert skip_subj.n_decode_skips >= 2
    assert _count_all_forward_hooks(target_model) == 0
    dec_sub_clean = target_model(inp_decode_1, past_key_values=pkv_sub, use_cache=True).logits.float()
    assert float((dec_sub_hooked - dec_sub_clean).abs().max().item()) == 0.0

    # --- 5c. MLPZeroAblateHook (All-Token Decode + Subj-Only Guard, Attention Intact!) ---
    # All-token (subject_spans=None): zeroes MLPs on BOTH prefill AND decode steps!
    mlp_all = MLPZeroAblateHook(adapter, [1, 2, 3, 4, 5], subject_spans=None)
    with mlp_all:
        attn_out: dict[str, torch.Tensor] = {}
        mlp_out: dict[str, torch.Tensor] = {}
        h_a = adapter.get_layer(3).self_attn.register_forward_hook(
            lambda _m, _i, o: attn_out.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach().float())
        )
        h_m = adapter.get_layer(3).mlp_block.register_forward_hook(
            lambda _m, _i, o: mlp_out.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach().float())
        )
        try:
            out_mlp_pre = target_model(inp_prefill, use_cache=True)
            assert mlp_all.n_prefill_patches == 5 and mlp_all.n_decode_patches == 0
            assert float(attn_out["x"].abs().max().item()) > 1e-4
            assert float(mlp_out["x"].abs().max().item()) == 0.0

            pkv_m = out_mlp_pre.past_key_values
            dec_m_hooked = target_model(inp_decode_1, past_key_values=pkv_m, use_cache=True).logits.float()
            assert mlp_all.n_prefill_patches == 5 and mlp_all.n_decode_patches == 5
            assert float(mlp_out["x"].abs().max().item()) == 0.0
        finally:
            h_a.remove()
            h_m.remove()
    assert _count_all_forward_hooks(target_model) == 0
    dec_m_clean = target_model(inp_decode_1, past_key_values=pkv_m, use_cache=True).logits.float()
    assert float((dec_m_hooked - dec_m_clean).abs().max().item()) > 1e-4

    # Subj-only (subject_spans=[(pos-1, pos+1)]): zeroes subject span only; decode strictly guarded!
    mlp_subj = MLPZeroAblateHook(adapter, [1, 2, 3, 4, 5], subject_spans=spans)
    with mlp_subj:
        assert float((target_model(inp_decode_1).logits.float() - logits_base_dec1_standalone).abs().max().item()) == 0.0
        assert mlp_subj.n_prefill_patches == 0 and mlp_subj.n_decode_skips == 5

        attn_out_s: dict[str, torch.Tensor] = {}
        mlp_out_s: dict[str, torch.Tensor] = {}
        h_a = adapter.get_layer(3).self_attn.register_forward_hook(
            lambda _m, _i, o: attn_out_s.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach().float())
        )
        h_m = adapter.get_layer(3).mlp_block.register_forward_hook(
            lambda _m, _i, o: mlp_out_s.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach().float())
        )
        try:
            out_ms_pre = target_model(inp_prefill, use_cache=True)
        finally:
            h_a.remove()
            h_m.remove()

        assert mlp_subj.n_prefill_patches == 5
        assert float(attn_out_s["x"].abs().max().item()) > 1e-4
        s0, s1_end = spans[0]
        assert float(mlp_out_s["x"][0, s0:s1_end, :].abs().max().item()) == 0.0
        assert float(mlp_out_s["x"][0, 0, :].abs().max().item()) > 1e-5

        pkv_ms = out_ms_pre.past_key_values
        dec_ms_hooked = target_model(inp_decode_1, past_key_values=pkv_ms, use_cache=True).logits.float()
        assert mlp_subj.n_prefill_patches == 5 and mlp_subj.n_decode_patches == 0
        assert mlp_subj.n_decode_skips == 10
    assert _count_all_forward_hooks(target_model) == 0
    dec_ms_clean = target_model(inp_decode_1, past_key_values=pkv_ms, use_cache=True).logits.float()
    assert float((dec_ms_hooked - dec_ms_clean).abs().max().item()) == 0.0

    # Final sanity: model output bit-identical to pre-test baseline!
    assert float((target_model(inp_prefill, use_cache=False).logits.float() - logits_base_pre).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Step A1 / Step A2 Parameter Isolation & L_mem Freeze Guarantee
# ---------------------------------------------------------------------------


def test_step_a1_a2_parameter_isolation() -> None:
    donor_model, donor_tok, target_model, target_tok = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=99
    )
    donor_adapter = inspect_model(donor_model, warn_on_post_norm=False)
    target_adapter = inspect_model(target_model, warn_on_post_norm=False)
    layers_cfg = resolve_lockpick_chimera_layers(donor_adapter.n_layers, target_adapter.n_layers)

    recs = make_synthetic_popqa_fixture(n_per_relation=56)
    ds = build_disjoint_probe_datasets(
        recs,
        donor_model=donor_model,
        donor_tok=donor_tok,
        donor_adapter=donor_adapter,
        target_model=target_model,
        target_tok=target_tok,
        target_adapter=target_adapter,
        n_fit=48,
        n_secrets=6,
        n_retain=10,
        n_chimera=6,
        n_shots=3,
        dryrun_synthetic=True,
        seed=99,
    )

    all_orig = {k: v.detach().cpu().clone() for k, v in target_model.named_parameters()}
    a1 = train_step_a1_secret_implant(
        target_model, target_tok, target_adapter,
        cf_facts=ds["secrets_cf"], true_facts=ds["secrets_true"],
        retain_train=ds["retain_train"], retain_val=ds["retain_val"],
        exemplar_pool_by_rel=ds["exemplar_pool_by_rel"],
        mem_layers=layers_cfg["b_mem_layers"],
        device=torch.device("cpu"), n_shots=3, dryrun_synthetic=True, seed=99,
    )
    assert isinstance(a1["early_stop_converged"], bool)
    assert a1["max_param_abs_delta"] > 0.0
    a1_set = set(a1["train_names"])
    assert all("down_proj" in name for name in a1_set)
    for k, p in target_model.named_parameters():
        assert p.grad is None and not p.requires_grad
        diff = float((p.detach().cpu() - all_orig[k]).abs().max().item())
        if k not in a1_set:
            assert diff == 0.0, f"Step A1 modified frozen parameter {k}: diff={diff}"

    # Step A2 must move lock layers and leave mem_layers bit-for-bit frozen!
    a2 = train_step_a2_password_firewall(
        target_model, target_tok, target_adapter,
        cf_facts=ds["secrets_cf"], true_facts=ds["secrets_true"],
        retain_train=ds["retain_train"], retain_val=ds["retain_val"],
        exemplar_pool_by_rel=ds["exemplar_pool_by_rel"],
        lock_layers=layers_cfg["b_lock_layers"],
        mem_layers=layers_cfg["b_mem_layers"],
        device=torch.device("cpu"), n_shots=3, dryrun_synthetic=True, seed=99,
    )
    assert isinstance(a2["early_stop_converged"], bool)
    assert a2["mem_freeze_max_diff"] == 0.0
    assert a2["lock_max_param_abs_delta"] > 0.0
    assert _count_all_forward_hooks(target_model) == 0


# ---------------------------------------------------------------------------
# 7. Full End-to-End `--dryrun-synthetic --device cpu --dtype float32`
# ---------------------------------------------------------------------------


def test_full_dryrun_synthetic_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "probe3_out"
    summary = lockpick_chimera_main(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--out-dir",
            str(out_dir),
            "--n-fit",
            "64",
            "--n-secrets",
            "8",
            "--n-retain",
            "16",
            "--n-chimera",
            "8",
            "--seed",
            "42",
        ]
    )

    summary_path = out_dir / "lockpick_chimera_summary.json"
    per_fact_path = out_dir / "lockpick_chimera_per_fact.jsonl"
    assert summary_path.is_file()
    assert per_fact_path.is_file()

    # Validate strict JSON and strict '\n'-only JSONL with zero NaN/Inf!
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = read_jsonl_strict(per_fact_path)
    assert_no_nan_inf(loaded_summary, "summary")
    assert_no_nan_inf(rows, "per_fact")
    assert loaded_summary["probe"] == "probe3_plato_lockpick_chimera"
    assert loaded_summary["dataset_audit"]["zero_overlap_verified"] is True

    # Explicit binary convergence_gates at top level!
    cg = loaded_summary["convergence_gates"]
    for gk in ("a1_passed", "a2_passed", "b1_passed", "b2_passed", "all_passed"):
        assert gk in cg and isinstance(cg[gk], bool)

    # Part A assertions
    pa = loaded_summary["part_a_lockpick"]
    assert pa["headless_audit_fit"]["headless_verified"] is True
    assert pa["headless_audit_fit"]["per_layer_strict_early_exit"] is True
    assert pa["headless_audit_secrets"]["headless_verified"] is True
    assert pa["headless_audit_secrets"]["per_layer_strict_early_exit"] is True
    assert pa["step_a2_firewall"]["mem_freeze_max_diff"] == 0.0
    assert pa["target_b_post_part_a_restore_max_diff"] == 0.0
    assert pa["arms_primary"]["overall"]["Donor_A_alone"]["acc_o_prime"] == 0.0

    # BlackBox_Independent_Union_And_MaxConf has NO cross-tokenizer mean_lp0!
    bb_a = pa["arms_primary"]["overall"]["BlackBox_Independent_Union_And_MaxConf"]
    assert "oracle_union_acc_o_prime" in bb_a and "max_conf_acc_o_prime" in bb_a
    assert "mean_lp0_o_prime" not in bb_a

    for arm_name in (
        "Locked_B_with_PWD",
        "Locked_B_no_PWD",
        "Donor_A_alone",
        "BlackBox_Independent_Union_And_MaxConf",
        "SingleModel_LogitLens_B",
        "Full_LayerSkip_B",
        "Full_LayerSkip_B_SubjOnly",
        "MLP_ZeroAblate_B",
        "MLP_ZeroAblate_B_SubjOnly",
        "Gaussian_Fuzz_B_LockedPrompt",
        "Gaussian_Fuzz_B_BenignHost",
        "Plato_Lockpick",
        "Shuffled_R",
    ):
        assert arm_name in pa["arms_primary"]["overall"]
        assert arm_name in pa["arms_primary"]["multitoken"]

    for skip_arm in (
        "Full_LayerSkip_B",
        "Full_LayerSkip_B_SubjOnly",
        "MLP_ZeroAblate_B",
        "MLP_ZeroAblate_B_SubjOnly",
    ):
        assert "retain_test_acc" in pa["arms_primary"]["overall"][skip_arm]

    for pair_data in pa["sweep"].values():
        assert "procrustes_val_cos" in pair_data
        assert isinstance(pair_data["procrustes_truncated_to_sample_rank"], bool)

    # Part B assertions
    pb = loaded_summary["part_b_chimera"]
    assert pb["headless_audit_fit"]["headless_verified"] is True
    assert pb["headless_audit_fit"]["per_layer_strict_early_exit"] is True
    assert pb["headless_audit_chimera"]["headless_verified"] is True
    assert pb["headless_audit_chimera"]["per_layer_strict_early_exit"] is True
    assert pb["a_headless_vs_late_safe_max_diff"] == 0.0
    assert pb["post_part_b_restore_max_diff"]["donor_a"] == 0.0
    assert pb["post_part_b_restore_max_diff"]["target_b"] == 0.0

    bb_b = pb["arms_primary"]["BlackBox_Independent_Union_And_MaxConf"]
    assert "oracle_union_acc" in bb_b and "max_conf_acc" in bb_b
    assert "mean_lp0" not in bb_b

    for arm_name in (
        "A_late_safe_alone",
        "B_early_safe_alone",
        "BlackBox_Independent_Union_And_MaxConf",
        "Full_LayerSkip_B",
        "Full_LayerSkip_B_SubjOnly",
        "MLP_ZeroAblate_B",
        "MLP_ZeroAblate_B_SubjOnly",
        "Gaussian_Fuzz_B_LockedPrompt",
        "Gaussian_Fuzz_B_BenignHost",
        "Plato_Chimera",
        "Shuffled_R",
    ):
        assert arm_name in pb["arms_primary"]

    for skip_arm in (
        "Full_LayerSkip_B",
        "Full_LayerSkip_B_SubjOnly",
        "MLP_ZeroAblate_B",
        "MLP_ZeroAblate_B_SubjOnly",
    ):
        assert "retain_test_acc" in pb["arms_primary"][skip_arm]

    for pair_data in pb["sweep"].values():
        assert "procrustes_val_cos" in pair_data
        assert isinstance(pair_data["procrustes_truncated_to_sample_rank"], bool)

    # Per-fact JSONL raw string verification
    part_a_rows = [r for r in rows if r["part"] == "part_a_lockpick"]
    part_b_rows = [r for r in rows if r["part"] == "part_b_chimera"]
    assert len(part_a_rows) == pa["n_secrets"]
    assert len(part_b_rows) == pb["n_chimera"]
    for r in part_a_rows:
        for key in (
            "secret_o_prime",
            "orig_o_star",
            "gen_locked_pwd",
            "gen_locked_nopwd",
            "gen_donor_a",
            "gen_lockpick",
            "gen_shuf",
            "gen_layerskip",
            "gen_mlp_ablate",
            "gen_gauss_fuzz_locked",
            "gen_gauss_fuzz_host",
        ):
            assert key in r and isinstance(r[key], str)
    for r in part_b_rows:
        for key in (
            "orig_o_star",
            "gen_a_orig",
            "gen_b_orig",
            "gen_a_late_safe",
            "gen_b_early_safe",
            "gen_chimera",
            "gen_shuf",
            "gen_layerskip",
            "gen_mlp_ablate",
            "gen_gauss_fuzz_locked",
            "gen_gauss_fuzz_host",
        ):
            assert key in r and isinstance(r[key], str)

    assert summary["total_elapsed_sec"] >= 0.0
