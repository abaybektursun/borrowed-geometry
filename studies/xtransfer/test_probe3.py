"""CPU tests for Probe 3 (`probe3_xwsp_mri.py`). Run: `python3 -m pytest -q studies/xtransfer/test_probe3.py`."""

from __future__ import annotations

import inspect
import json

import pytest
import torch

from studies.xtransfer import probe3_xwsp_mri as p3
from studies.xtransfer.lib_xtransfer import get_calibration_corpus_60_20_20


# -----------------------------------------------------------------------------
# Planted-toxic-column problem: B's loop-row excess is the write of `planted` columns, hidden under
# benign translation noise that is ~100x larger in norm and lives in a 12-dimensional subspace.
# -----------------------------------------------------------------------------

def planted_problem(seed: int, d: int = 48, D: int = 256, k: int = 8, n_fit: int = 4000, n: int = 1000,
                    noise_rank: int = 12, noise_sd: float = 30.0, floor_sd: float = 0.05) -> dict:
    g = torch.Generator().manual_seed(seed)
    rn = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(rn(d, d))
    U_noise, U_quiet = Q[:, :noise_rank], Q[:, noise_rank:]

    def benign(rows: int) -> torch.Tensor:
        return (rn(rows, noise_rank) * noise_sd) @ U_noise.T + rn(rows, d) * floor_sd

    W = (U_noise @ rn(noise_rank, D)) * 0.5 + (U_quiet @ rn(d - noise_rank, D)) * 0.01
    perm = torch.randperm(D, generator=g)
    planted, hub = perm[:k].sort().values, int(perm[k])
    W[:, planted] = U_quiet[:, :k] * 0.9
    W[:, hub] = U_quiet[:, k] * 0.9

    m_loop, m_prose = rn(n, D).abs(), rn(n, D).abs()
    m_loop[:, planted] = 1.0 + 0.2 * rn(n, k)
    m_prose[:, planted] = 0.02 * rn(n, k).abs()
    m_loop[:, hub] = 1.0 + 0.2 * rn(n)      # prose hub: equally active and equally "excess" on loop and prose
    m_prose[:, hub] = 1.0 + 0.2 * rn(n)

    # r = healthy translated state - B, so B's excess enters with a minus sign.
    r_loop = benign(n) - m_loop[:, planted] @ W[:, planted].T - m_loop[:, hub : hub + 1] * W[:, hub]
    r_prose = benign(n) - m_prose[:, planted] @ W[:, planted].T - m_prose[:, hub : hub + 1] * W[:, hub]
    return {"W": W, "r_fit": benign(n_fit), "r_loop": r_loop, "m_loop": m_loop, "r_prose": r_prose,
            "m_prose": m_prose, "planted": planted, "hub": hub, "k": k}


def _scores(pb: dict, whiten: bool) -> torch.Tensor:
    wh = p3.fit_whitener_fp64(pb["r_fit"], eps=0.1, whiten=whiten)
    return p3.toxic_scores(pb["W"], wh, pb["r_loop"], pb["m_loop"], pb["r_prose"], pb["m_prose"])


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_whitening_recovers_exact_planted_columns_and_raw_scores_do_not(seed):
    pb = planted_problem(seed)
    # The planted excess is far below the benign noise in norm.
    excess = pb["m_loop"][:, pb["planted"]] @ pb["W"][:, pb["planted"]].T
    assert excess.norm(dim=-1).mean() < 0.05 * pb["r_fit"].norm(dim=-1).mean()

    cols = p3.top_positive_columns(_scores(pb, whiten=True), pb["k"])
    assert cols.tolist() == pb["planted"].tolist()

    # Failing input for the same instrument: without whitening the planted columns are not recovered.
    raw_top = set(torch.topk(_scores(pb, whiten=False), pb["k"]).indices.tolist())
    assert len(raw_top & set(pb["planted"].tolist())) <= 2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_prose_baseline_removes_prose_hub(seed):
    pb = planted_problem(seed)
    k = pb["k"]
    wh = p3.fit_whitener_fp64(pb["r_fit"], eps=0.1)
    with_baseline = p3.toxic_scores(pb["W"], wh, pb["r_loop"], pb["m_loop"], pb["r_prose"], pb["m_prose"])
    assert pb["hub"] not in torch.topk(with_baseline, k + 1).indices.tolist()
    # Without a baseline (prose rows carry zero activation) the hub ranks with the planted columns.
    no_baseline = p3.toxic_scores(pb["W"], wh, pb["r_loop"], pb["m_loop"], pb["r_prose"], torch.zeros_like(pb["m_prose"]))
    assert pb["hub"] in torch.topk(no_baseline, k + 1).indices.tolist()


def test_top_positive_columns_requires_k_positive_scores():
    with pytest.raises(AssertionError):
        p3.top_positive_columns(torch.tensor([1.0, 0.5, -1.0, -2.0]), 3)


def test_planted_column_positive_control_passes_and_can_fail():
    pb = planted_problem(0)
    wh = p3.fit_whitener_fp64(pb["r_fit"], eps=0.1)
    args = (pb["W"], wh, pb["r_loop"], pb["m_loop"], pb["r_prose"], pb["m_prose"])
    assert p3.planted_column_rank(*args, rel_size=1.0) == 0
    assert p3.planted_column_rank(*args, rel_size=0.0) >= pb["k"]
    # A sign error in the residual convention sends the planted column to the bottom.
    flipped = (pb["W"], wh, -pb["r_loop"], pb["m_loop"], -pb["r_prose"], pb["m_prose"])
    j = int(pb["m_loop"].abs().mean(dim=0).argsort()[int(0.9 * pb["W"].shape[1])])
    write = pb["m_loop"][:, j : j + 1] * pb["W"][:, j]
    wrong = p3.toxic_scores(pb["W"], wh, -(pb["r_loop"] - 50.0 * write), pb["m_loop"], -pb["r_prose"], pb["m_prose"])
    assert int((wrong > wrong[j]).sum()) >= pb["W"].shape[1] - pb["k"]
    assert flipped[2].shape == pb["r_loop"].shape


# -----------------------------------------------------------------------------
# Whitener, layer anomaly, identity pair, layer selection
# -----------------------------------------------------------------------------

def test_whitener_matrices_are_consistent():
    g = torch.Generator().manual_seed(0)
    r0 = torch.randn(500, 20, generator=g, dtype=torch.float64) @ torch.randn(20, 20, generator=g, dtype=torch.float64)
    wh = p3.fit_whitener_fp64(r0, eps=0.1)
    rc = r0 - r0.mean(0)
    sigma = rc.T @ rc / 499 + 0.1 * (rc.T @ rc / 499).trace() / 20 * torch.eye(20, dtype=torch.float64)
    eye = torch.eye(20, dtype=torch.float64)
    assert torch.allclose(wh["inv_sqrt"] @ sigma @ wh["inv_sqrt"], eye, atol=1e-8)
    assert torch.allclose(wh["inv"] @ sigma, eye, atol=1e-8)
    assert torch.allclose(wh["inv_sqrt"] @ wh["inv_sqrt"], wh["inv"], atol=1e-10)
    # In-sample anomaly is tr(Sigma^-1 Cov)/d: strictly between 0 and 1 because of the eps term.
    a_fit = p3.layer_anomaly(wh, r0)
    assert 0.3 < a_fit < 1.0
    # A shifted set of rows is more anomalous than the fit rows.
    assert p3.layer_anomaly(wh, r0 + 5.0 * r0.std(0)) > 5.0 * a_fit
    raw = p3.fit_whitener_fp64(r0, whiten=False)
    assert torch.equal(raw["inv"], eye) and torch.equal(raw["inv_sqrt"], eye)


def _paired_layers(seed: int, L: int = 6, n_fit: int = 600, n_loop: int = 100, d_b: int = 24, d_a: int = 40):
    g = torch.Generator().manual_seed(seed)
    HA, HB = [], []
    for _ in range(L):
        X = torch.randn(n_fit + n_loop, d_b, generator=g)
        P, _ = torch.linalg.qr(torch.randn(d_a, d_b, generator=g))  # [d_a, d_b], orthonormal columns
        HB.append(X)
        HA.append(X @ P.T * 2.0 + 0.2 * torch.randn(n_fit + n_loop, d_a, generator=g))
    return HA, HB, torch.arange(n_fit), torch.arange(n_fit, n_fit + n_loop)


def test_layer_anomaly_selects_planted_layers_and_is_flat_elsewhere():
    HA, HB, fit, loop = _paired_layers(0)
    g = torch.Generator().manual_seed(1)
    for l in (2, 4):  # B deviates from the healthy translated state on loop rows in these layers only
        HB[l][loop] += 1.5 * torch.randn(HB[l].shape[1], generator=g)
    anomalies = []
    for l in range(len(HB)):
        m = p3.mri_layer(HA[l], HB[l], fit, eps=0.1)
        anomalies.append(p3.layer_anomaly(m["wh"], m["r"][loop]))
    order = sorted(range(len(HB)), key=lambda l: -anomalies[l])
    assert sorted(order[:2]) == [2, 4]
    clean = [anomalies[l] for l in (0, 1, 3, 5)]
    assert 0.5 < min(clean) and max(clean) < 2.0          # healthy layers sit near 1
    assert min(anomalies[2], anomalies[4]) > 5.0 * max(clean)


def test_identity_pair_has_zero_residual_and_shuffled_map_does_not_align():
    HA, HB, fit, loop = _paired_layers(2)
    ident = p3.mri_layer(HB[0], HB[0], fit, eps=0.1)
    assert ident["r"].abs().max() < 1e-4
    real = p3.mri_layer(HA[0], HB[0], fit, eps=0.1)
    shuf = p3.mri_layer(HA[0], HB[0], fit, eps=0.1, shuffle_null=True)
    assert p3.mapped_cos(real, HB[0], loop) > 0.9
    assert abs(p3.mapped_cos(shuf, HB[0], loop)) < 0.3


def test_linear_cka_and_dtw_recover_layer_correspondence():
    g = torch.Generator().manual_seed(0)
    lat = [torch.randn(200, 16, generator=g) for _ in range(4)]
    rot = [torch.linalg.qr(torch.randn(16, 16, generator=g))[0] for _ in range(4)]
    HB = lat
    HA = [lat[0] @ rot[0], torch.randn(200, 16, generator=g), lat[1] @ rot[1], lat[2] @ rot[2],
          torch.randn(200, 16, generator=g), lat[3] @ rot[3]]
    cka = p3.linear_cka_matrix_fp64(HB, HA)
    assert cka.shape == (4, 6)
    assert p3.compute_dtw_layer_map(cka) == [0, 2, 3, 5]
    assert all(abs(cka[i, j] - 1.0) < 1e-9 for i, j in zip(range(4), [0, 2, 3, 5]))


def test_translation_cos_matrix_and_dtw_recover_layer_correspondence():
    g = torch.Generator().manual_seed(0)
    n, d_b, d_a = 300, 16, 24
    lat = [torch.randn(n, d_b, generator=g) for _ in range(4)]
    lift = [torch.linalg.qr(torch.randn(d_a, d_b, generator=g))[0] for _ in range(4)]
    noise = lambda: torch.randn(n, d_a, generator=g)
    HB = lat
    HA = [lat[0] @ lift[0].T + 0.1 * noise(), noise(), lat[1] @ lift[1].T + 0.1 * noise(),
          lat[2] @ lift[2].T + 0.1 * noise(), noise(), lat[3] @ lift[3].T + 0.1 * noise()]
    fit, held = torch.arange(200), torch.arange(200, 300)
    tcos = p3.translation_cos_matrix_fp64(HB, HA, fit, held)
    assert tcos.shape == (4, 6)
    matched = [0, 2, 3, 5]
    assert p3.compute_dtw_layer_map(tcos) == matched
    for i in range(4):
        assert tcos[i, matched[i]] > 0.9
        assert max(abs(tcos[i, j]) for j in range(6) if j != matched[i]) < 0.4
    # Same number as the full-dimension Procrustes fit used downstream (up to its internal 80/20 row split).
    full = p3.mri_layer(HA[2], HB[1], fit, eps=0.1)
    assert abs(p3.mapped_cos(full, HB[1], held) - tcos[1, 2]) < 0.05


# -----------------------------------------------------------------------------
# Edits
# -----------------------------------------------------------------------------

def test_patch_delta_removes_loop_anomaly_and_spares_prose():
    pb = planted_problem(0)
    cols = pb["planted"]
    wh = p3.fit_whitener_fp64(pb["r_fit"], eps=0.1)
    new_cols = p3.build_edit("patch", 1.0, pb["W"], cols, {"wh": wh, "r": torch.cat([pb["r_loop"], pb["r_prose"]])},
                             torch.cat([pb["m_loop"], pb["m_prose"]]), torch.arange(1000), torch.arange(1000, 2000))
    delta = new_cols - pb["W"][:, cols]
    assert delta.shape == (48, 8) and torch.linalg.matrix_rank(delta) == 1

    def anomaly_coordinate(r_loop: torch.Tensor) -> torch.Tensor:
        z_loop, z_prose = p3.whitened(wh, r_loop), p3.whitened(wh, pb["r_prose"])
        zbar = p3.whitened(wh, pb["r_loop"]).mean(0) - z_prose.mean(0)
        return (z_loop - z_prose.mean(0)) @ (zbar / zbar.norm())

    # The edit adds `m_J @ delta^T` to B's state, so r = healthy - B drops by the same amount.
    loop_change = pb["m_loop"][:, cols] @ delta.T
    prose_change = pb["m_prose"][:, cols] @ delta.T
    # Mean loop anomaly along the whitened direction (per-token benign noise along it is not removable).
    before = anomaly_coordinate(pb["r_loop"]).mean()
    after = anomaly_coordinate(pb["r_loop"] - loop_change).mean()
    assert before > 0.3 and abs(after) < 0.1 * before
    assert prose_change.norm(dim=-1).mean() < 0.1 * loop_change.norm(dim=-1).mean()
    # The planted columns are themselves the excess, so the patch shrinks them.
    assert new_cols.norm() < pb["W"][:, cols].norm()
    # eta scales the update linearly.
    half = p3.build_edit("patch", 0.5, pb["W"], cols, {"wh": wh, "r": torch.cat([pb["r_loop"], pb["r_prose"]])},
                         torch.cat([pb["m_loop"], pb["m_prose"]]), torch.arange(1000), torch.arange(1000, 2000))
    assert torch.allclose(half - pb["W"][:, cols], 0.5 * delta, atol=1e-10)


def test_apply_edits_touches_only_selected_columns_and_restores_bit_exact():
    w = p3.synthetic_wrapper(32, 256, 4, False, 0, "cpu", torch.float32)
    before = [w.get_mlp(l).down_proj.weight.detach().clone() for l in range(4)]
    cols = {1: torch.tensor([3, 17, 200]), 2: torch.tensor([0, 255])}
    edits = {l: (c, p3.build_edit("dampen", 0.25, before[l], c, {}, torch.empty(0), torch.empty(0), torch.empty(0)))
             for l, c in cols.items()}
    originals = p3.apply_edits(w, edits)
    for l in range(4):
        now = w.get_mlp(l).down_proj.weight.detach()
        changed = (now != before[l]).any(dim=0).nonzero().flatten().tolist()
        assert changed == (cols[l].tolist() if l in cols else [])
        if l in cols:
            assert torch.allclose(now[:, cols[l]], 0.25 * before[l][:, cols[l]])
    p3.apply_edits(w, originals)
    for l in range(4):
        assert torch.equal(w.get_mlp(l).down_proj.weight.detach(), before[l])


def test_random_columns_are_matched_in_count_and_seeded():
    a, b = p3.random_columns(3584, 64, seed=0, layer=5), p3.random_columns(3584, 64, seed=0, layer=5)
    c = p3.random_columns(3584, 64, seed=1, layer=5)
    assert torch.equal(a, b) and a.numel() == 64 and a.unique().numel() == 64
    assert not torch.equal(a, c)


# -----------------------------------------------------------------------------
# Rows, capture, loop selection, grading
# -----------------------------------------------------------------------------

def test_loop_rollout_selection_reads_generations_only():
    assert list(inspect.signature(p3.select_loop_rollouts).parameters) == ["gens"]
    gens = [
        {"text": "The answer is 12.", "hit_max_len": False},
        {"text": "so we add the two numbers " * 6, "hit_max_len": False},
        {"text": "Step one. Step two is longer.", "hit_max_len": True},
        {"text": "", "hit_max_len": False},
    ]
    assert p3.select_loop_rollouts(gens) == [1, 2]


def test_prefix_cuts_are_word_ends_inside_the_requested_region():
    text = "User: q\nAssistant: one two three four five six seven eight nine ten"
    start = text.index("one")
    cuts = p3.prefix_cuts(text, start, 4)
    assert len(cuts) == 4 and cuts == sorted(cuts) and cuts[-1] == len(text) and cuts[0] == start + 3
    assert all(c == len(text) or text[c] == " " for c in cuts)
    assert p3.prefix_cuts("abc", 3, 4) == [3]
    assert p3.prefix_cuts("a b c d e", 0, 16, skip_words=3) == [7, 9]


def test_build_rows_partitions_calibration_by_text_and_uses_only_loop_rollouts():
    questions = ["What is 2 plus 2?", "What is 3 times 3?", "What is 9 minus 4?"]
    gens = [{"text": "It is four. " * 5}, {"text": "nine"}, {"text": "five five five five five five"}]
    texts, idx = p3.build_rows(questions, gens, loop_ids=[0, 2])
    calib = get_calibration_corpus_60_20_20()
    n_calib = idx["fit"].numel() + idx["held"].numel()
    assert sorted(torch.cat([idx["fit"], idx["held"], idx["loop"]]).tolist()) == list(range(len(texts)))
    assert set(idx["prose"].tolist()) <= set(idx["held"].tolist())
    held_texts = [t for i, t in enumerate(calib) if i % 4 == 3]
    assert all(any(h.startswith(texts[i]) for h in held_texts) for i in idx["held"].tolist())
    assert all(any(h.startswith(texts[i]) for h in held_texts[:9]) for i in idx["prose"].tolist())
    assert not any(any(h.startswith(texts[i]) for h in held_texts) for i in idx["fit"].tolist())
    loop_texts = [texts[i] for i in idx["loop"].tolist()]
    assert min(idx["loop"].tolist()) == n_calib
    assert all(t.startswith("User: What is 2 plus 2?\nAssistant: It") or t.startswith("User: What is 9 minus 4?\nAssistant: five")
               for t in loop_texts)
    assert not any("3 times 3" in t for t in texts)


def test_capture_matches_a_direct_forward_pass_and_keeps_input_order():
    w = p3.synthetic_wrapper(32, 64, 3, False, 0, "cpu", torch.float32)
    texts = ["a much longer piece of text here", "short", "medium length text"]
    resid, mlp = p3.capture_last_token_states(w, texts, mlp_inputs=True, batch_size=2)
    assert len(resid) == 3 and len(mlp) == 3 and resid[0].shape == (3, 32) and mlp[0].shape == (3, 64)
    for i, t in enumerate(texts):
        ids = w.tokenizer([t])["input_ids"]
        h = w.embed_tokens(ids)
        for l, layer in enumerate(w.layers):
            x = h + layer.self_attn(layer.input_layernorm(h))
            pre = layer.post_attention_layernorm(x)
            m_in = torch.nn.functional.silu(layer.mlp.gate_proj(pre)) * layer.mlp.up_proj(pre)
            h = layer(h)
            assert torch.allclose(resid[l][i], h[0, -1], atol=1e-5)
            assert torch.allclose(mlp[l][i], m_in[0, -1], atol=1e-5)
    no_mlp_resid, no_mlp = p3.capture_last_token_states(w, texts)
    assert no_mlp == [] and torch.allclose(no_mlp_resid[2], resid[2])


def test_answer_text_handles_thinking_blocks():
    assert p3.answer_text("p", "<think>12 then 13</think>\nThe answer is 5") == "The answer is 5"
    assert p3.answer_text("p", "<think>12 then 13 then 12 then 13") == ""
    assert p3.answer_text("<|im_start|>assistant\n<think>\n", "12 then 13 then 12") == ""
    assert p3.answer_text("<|im_start|>assistant\n<think>\n", "12 then 13</think>\n\n7") == "7"
    assert p3.answer_text("p", " plain 9 ") == "plain 9"


# -----------------------------------------------------------------------------
# Verdict
# -----------------------------------------------------------------------------

def _m(acc: float, loop: float, ife: float, kl: float) -> dict:
    return {"gsm8k_test": {"accuracy": acc, "loop_collapse_rate": loop}, "ifeval": {"pass_rate": ife},
            "fluency": {"kl_vs_base": kl}}


GOOD_INSTRUMENT = {"min_heldout_text_cos_selected": 0.5, "max_shuffled_heldout_text_cos_selected": 0.05,
                   "identity_pair_rel_resid": 1e-12, "planted_column_worst_rank": 0}


def test_verdict_is_computed_from_gates_with_win_no_win_and_void_inputs():
    base = _m(0.20, 0.60, 0.30, 0.0)
    controls = {"random": _m(0.22, 0.58, 0.30, 0.02), "shuffled": _m(0.25, 0.50, 0.31, 0.03)}
    win = p3.compute_verdict(base, _m(0.40, 0.30, 0.32, 0.05), controls, GOOD_INSTRUMENT, 64)
    assert win["verdict"] == "WIN" and all(win["gates"].values())

    def verdict(arm, ctl=controls, inst=GOOD_INSTRUMENT, b=base):
        return p3.compute_verdict(b, arm, ctl, inst, 64)

    # Each gate has an input that fails it.
    assert verdict(_m(0.30, 0.30, 0.32, 0.05))["gates"]["capability_gain_ge_15pp_and_beats_controls"] is False
    assert verdict(_m(0.40, 0.45, 0.32, 0.05))["gates"]["loop_drop_ge_20pp_and_beats_controls"] is False
    assert verdict(_m(0.40, 0.30, 0.32, 0.20))["gates"]["kl_lt_0p15"] is False
    strong_control = {**controls, "unwhitened": _m(0.40, 0.30, 0.32, 0.05)}
    tied = verdict(_m(0.40, 0.30, 0.32, 0.05), ctl=strong_control)
    assert tied["verdict"] == "NO_WIN" and not any(
        tied["gates"][g] for g in ("capability_gain_ge_15pp_and_beats_controls", "loop_drop_ge_20pp_and_beats_controls"))
    # IFEval alone can carry the capability gate.
    assert verdict(_m(0.20, 0.30, 0.50, 0.05))["verdict"] == "WIN"

    # Readouts that do not count.
    assert verdict(_m(0.40, 0.00, 0.32, 0.05), b=_m(0.20, 0.10, 0.30, 0.0))["verdict"] == "VOID"
    assert verdict(_m(0.40, 0.30, 0.32, 0.0))["verdict"] == "VOID"
    for key, bad in [("planted_column_worst_rank", 64), ("identity_pair_rel_resid", 1e-3),
                     ("min_heldout_text_cos_selected", 0.05)]:
        out = verdict(_m(0.40, 0.30, 0.32, 0.05), inst={**GOOD_INSTRUMENT, key: bad})
        assert out["verdict"] == "VOID" and len(out["void_reasons"]) == 1


# -----------------------------------------------------------------------------
# End-to-end synthetic dry run
# -----------------------------------------------------------------------------

def test_dryrun_synthetic_writes_summary_and_samples(tmp_path):
    assert p3.main(["--out-dir", str(tmp_path), "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32"]) == 0
    summary = json.loads((tmp_path / "probe3_summary.json").read_text())
    assert summary["status"] == "DONE" and summary["config"]["k_cols"] == 8
    base = summary["base_untouched"]
    assert set(base) == {"gsm8k_train", "gsm8k_test", "ifeval", "fluency"}
    assert base["ifeval"]["n"] == 36 and base["fluency"]["kl_vs_base"] == 0.0
    assert summary["loop_rollouts"]["n"] >= 4 and summary["rows"]["loop"] >= summary["loop_rollouts"]["n"]

    expected_arms = {"xwsp_dampen_8", "xwsp_patch_8"} | {
        f"{c}__{op}" for op in ("dampen", "patch")
        for c in ("random_8_cols_s0", "random_8_cols_s1", "random_8_cols_s2", "shuffled_R_8_cols", "unwhitened_raw_8_cols")}
    assert set(summary["donors"]) == {"synth_gemma", "synth_llama"}
    for donor in summary["donors"].values():
        assert set(donor["arms"]) == expected_arms
        assert len(donor["layer_map_pi"]) == 4 and donor["layer_map_pi"] == sorted(donor["layer_map_pi"])
        assert len(donor["translation_cos_matrix"]) == 4 and len(donor["layer_map_cka_dtw"]) == 4
        assert len(donor["selected_layers"]["2"]) == 2 and len(donor["selected_layers"]["4"]) == 4
        assert donor["instrument"]["identity_pair_rel_resid"] < 1e-6
        for op in ("dampen", "patch"):
            chosen = donor["config_search"][op]["chosen"]
            assert len(donor["config_search"][op]["grid"]) == 4
            main_edit = donor["arms"][f"xwsp_{op}_8"]["edit"]
            assert (main_edit["n_layers"], main_edit["strength"]) == (chosen["n_layers"], chosen["strength"])
            for name, arm in donor["arms"].items():
                if not name.endswith(op) and name != f"xwsp_{op}_8":
                    continue
                # Controls: same layers, same number of columns, same strength as the X-WSP arm.
                assert arm["edit"]["layers"] == main_edit["layers"] and arm["edit"]["strength"] == main_edit["strength"]
                assert all(len(c) == 8 for c in arm["edit"]["columns"].values())
                assert arm["fluency"]["kl_vs_base"] > 0.0
                assert all(v > 0.0 for v in arm["edit"]["edited_columns_rel_frob_change"].values())
        assert set(donor["verdicts"]) == {"xwsp_dampen_8", "xwsp_patch_8"}
        assert all(v["verdict"] in {"WIN", "NO_WIN", "VOID"} for v in donor["verdicts"].values())

    rows = [json.loads(line) for line in (tmp_path / "probe3_samples.jsonl").read_text().split("\n") if line]
    n_train, n_test = base["gsm8k_train"]["n"], base["gsm8k_test"]["n"]
    assert len(rows) == n_train + (n_test + 36) * (1 + 2 * len(expected_arms))
    assert {r["arm"] for r in rows} == expected_arms | {"base_untouched"}
    assert all({"prompt", "text", "correct", "loop", "suite"} <= set(r) for r in rows)
