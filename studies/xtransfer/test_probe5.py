"""CPU tests for probe5_llama_qwen_7b8b.py on the synthetic models. Each instrument gets an input that must pass and
an input that must fail."""
import dataclasses
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P  # noqa: E402

ARMS = {"donor_spec_native_math", "donor_spec_native_instruct", "base_untouched", "skill1_math_compile_0grad",
        "skill1_math_cascade_60s", "skill1_shuffled_R_60s", "skill2_instruct_compile_0grad",
        "skill2_instruct_cascade_60s", "plato_soup_naive_sum", "plato_soup_biorth_0grad", "plato_soup_cascade_60s",
        "constant_xcaa_instruct"}


@pytest.fixture(scope="module")
def env():
    """Phases 1-3 of the pipeline on the synthetic models. The target gets a wide MLP (552 o_proj + down_proj input
    coordinates) and one prose text, so the compile rows of both skills and the prose rows fit in the input space."""
    old = P.SYNTHETIC[P.TARGET]
    P.SYNTHETIC[P.TARGET] = (3, 8, 40, 512, 0.0, 0)
    cfg = dataclasses.replace(P.dry_cfg(), n_prose=1)
    out = {"skills": {}, "gates": {}, "arms": {}}
    st = P.prepare(cfg, P.load_synthetic, P.compile_users(cfg, X.OFFLINE_MATH_PROBLEMS[:16]), out)
    yield st, cfg, out, P.backup(st.B, st.layers)
    P.SYNTHETIC[P.TARGET] = old


def _params(w):
    return torch.cat([p.detach().flatten() for p in w.model.parameters()]).clone()


def _train(st, names=("math", "instruct")):
    return {s: st.sets[s]["train"] for s in names}


# ---- texts and points -----------------------------------------------------------------------------------------------

def test_trajectory_cuts_end_at_the_same_word_in_both_strings():
    t = P.trajectory_text("User: q\nAssistant:", "<|im_start|>assistant\n", " Ann has 3 apples.\nUser: next question")
    assert t.b == "User: q\nAssistant: Ann has 3 apples." and t.a == "<|im_start|>assistant\nAnn has 3 apples."
    assert t.cuts[0] == (len("User: q\nAssistant:"), len("<|im_start|>assistant\n"))      # the end of the prompt
    assert [t.b[:cb].split()[-1] for cb, _ in t.cuts[1:]] == ["Ann", "has", "3", "apples."]
    assert all(t.b[:cb].split()[-1] == re.split(r"\s", t.a[:ca])[-1] for cb, ca in t.cuts[1:])
    empty = P.trajectory_text("head_b", "head_a", "\nUser: again")                        # a rollout with no answer
    assert empty.b == "head_b" and empty.cuts == [(6, 6)]


class MergeTok:
    """One token per character, except that '.\\n\\n' is a single token."""
    padding_side = "right"

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=64):
        seqs = [[1] + [300 if m.group(0) == ".\n\n" else 3 + ord(m.group(0)) for m in re.finditer(r"\.\n\n|.", t, re.S)] for t in texts]
        n = max(len(s) for s in seqs)
        ids, mask = torch.zeros((len(seqs), n), dtype=torch.long), torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)], mask[i, :len(s)] = torch.tensor(s), 1
        return {"input_ids": ids, "attention_mask": mask}


def test_select_points_rejects_a_cut_inside_a_token():
    chars = P.load_synthetic(P.TARGET).tokenizer
    text = P.calibration_text("one two three.\n\nfour five six seven")
    assert [text.b[:c].split()[-1] for c, _ in text.cuts] == ["three.", "four", "five", "six", "seven"]
    assert P.valid_positions(MergeTok(), text.b, [c for c, _ in text.cuts])[0] is None    # 'three.' ends inside '.\n\n'
    both = P.select_points(chars, chars, [text], 5)
    assert both.n_rejected == 0 and both.n == 5 and both.pos_b[0] == [c for c, _ in text.cuts]   # char tokens: BOS + c
    one = P.select_points(MergeTok(), chars, [text], 5)
    assert one.n_rejected == 1 and one.n == 4 and text.cuts[0] not in one.cuts[0]
    assert one.pos_a[0] == [c for c, _ in text.cuts[1:]] and one.pos_b[0] == [c - 2 for c, _ in text.cuts[1:]]
    assert len(P.select_points(chars, chars, [text], 3).pos_b[0]) == 3
    with pytest.raises(AssertionError):
        P.select_points(MergeTok(), chars, [P.Text("a.\n\nb", "a.\n\nb", [(2, 2)])], 1)   # its only cut is invalid


def test_calibration_points_are_360_prefixes_of_60_texts(env):
    st, cfg, out, _ = env
    for skill in P.SKILLS:
        assert out["skills"][skill]["alignment"]["n_calibration_prefixes"] == 360
        assert out["skills"][skill]["n_points_train"] == st.sets[skill]["train"].n


def test_a_point_on_the_full_text_equals_the_last_token_of_its_prefix(env):
    st, _, _, _ = env
    ps = st.sets["math"]["train"]
    t, cuts, pos = ps.texts[0], ps.cuts[0], ps.pos_b[0]
    full = P.capture(st.B, [t.b], [pos], resid=[3], mlp_in=[3], mlp_out=[3], attn_in=[3])
    for k, (cb, _) in enumerate(cuts):
        n = len(P.token_lists(st.B.tokenizer, [t.b[:cb]])[0])
        pre = P.capture(st.B, [t.b[:cb]], [[n - 1]], resid=[3])
        assert torch.allclose(full["h"][3][k], pre["h"][3][0], atol=1e-5)
    assert not torch.allclose(full["h"][3][0], full["h"][3][-1], atol=1e-3)               # points differ
    assert torch.allclose(full["m"][3] @ st.B.get_mlp(3).down_proj.weight.T, full["u"][3], atol=1e-4)
    assert full["a"][3].shape == (len(pos), st.B.hidden_size)
    with pytest.raises(AssertionError):
        P.capture(st.B, [t.b], [[10_000]], resid=[3])                                     # past the last token


# ---- Procrustes, gate, targets ---------------------------------------------------------------------------------------

def test_procrustes_recovers_a_planted_rectangular_isometry():
    g = torch.Generator().manual_seed(0)
    Q = torch.linalg.qr(torch.randn(48, 32, generator=g, dtype=torch.float64))[0]         # [48, 32], Q^T Q = I
    Xs = torch.randn(200, 32, generator=g, dtype=torch.float64)
    Ys = Xs @ Q.T + 3.0
    R, mx, my = P.fit_procrustes_fp64(Xs[:150], Ys[:150])
    assert R.shape == (48, 32) and torch.allclose(R, Q, atol=1e-8)
    assert P.mean_cos((Xs[150:] - mx) @ R.T, Ys[150:] - my) > 0.999
    Rs, mx, my = P.fit_procrustes_fp64(Xs[:150], Ys[:150], shuffle=True)
    assert abs(P.mean_cos((Xs[150:] - mx) @ Rs.T, Ys[150:] - my)) < 0.3                   # the shuffled null
    Ri = P.fit_procrustes_fp64(Xs, Xs)[0]
    assert torch.allclose(Ri, torch.eye(32, dtype=torch.float64), atol=1e-8)              # the identity pair


def test_procrustes_is_zero_outside_the_calibration_span():
    g = torch.Generator().manual_seed(1)
    basis = torch.linalg.qr(torch.randn(32, 32, generator=g, dtype=torch.float64))[0]
    Xs = torch.randn(40, 6, generator=g, dtype=torch.float64) @ basis[:, :6].T           # rows in a 6-dim subspace
    R = P.fit_procrustes_fp64(Xs, torch.randn(40, 48, generator=g, dtype=torch.float64))[0]
    assert (R @ basis[:, 6:]).norm() < 1e-8 and (R @ basis[:, :6]).norm() > 1.0
    assert torch.linalg.matrix_rank(R) <= 6


def test_alignment_gate_pass_fail_void():
    rows = lambda v, s: [{"val_cos": v, "shuffled_val_cos": s}, {"val_cos": v + 0.02, "shuffled_val_cos": -s}]   # noqa: E731
    assert P.alignment_gate(rows(0.70, 0.01), 0.60)["verdict"] == "PASS"
    low = P.alignment_gate(rows(0.40, 0.01), 0.60)
    assert low["verdict"] == "FAIL" and low["n_layers_at_or_above_bar"] == 0
    assert P.alignment_gate(rows(0.9995, 0.0), 0.60)["verdict"] == "VOID"                 # above the upper bound
    assert P.alignment_gate(rows(0.70, 0.30), 0.60)["verdict"] == "VOID"                  # the null control failed
    assert P.alignment_gate(rows(float("nan"), 0.01), 0.60)["verdict"] == "VOID"


def test_alignment_fit_separates_real_from_shuffled_pairs(env):
    _, _, out, _ = env
    for skill in P.SKILLS:
        for row in out["skills"][skill]["alignment"]["per_layer"]:
            assert row["val_cos"] > 0.5 > 0.2 > abs(row["shuffled_val_cos"])
            assert row["donor_layer"] == round(row["layer"] * 5 / 7)                      # the proportional depth map


def test_targets_keep_the_donor_delta_as_a_fraction_of_the_residual_norm(env):
    st, _, _, _ = env
    ps, l = st.sets["math"]["train"], st.layers[2]
    la = X.proportional_layer_map(st.B.num_layers, 6)[l]
    d_B, d_A = st.B.hidden_size, ps.dA[la].shape[1]
    R = {l: torch.eye(d_B, d_A)}                                                          # an isometry: |R x| = |x|
    T = P.make_targets(ps, R, {l: la}, [l], st.B.device)[l]
    assert torch.allclose(T.norm(dim=-1) / ps.h_base[l].norm(dim=-1), ps.dA[la].norm(dim=-1) / ps.nA[la], rtol=1e-4)
    assert torch.allclose(T[:, :d_A] * (ps.nA[la] / ps.h_base[l].norm(dim=-1))[:, None], ps.dA[la], atol=1e-4)
    zero = dataclasses.replace(ps, dA={la: torch.zeros_like(ps.dA[la])})                  # spec == base
    assert P.make_targets(zero, R, {l: la}, [l], st.B.device)[l].abs().max() == 0


# ---- compile ----------------------------------------------------------------------------------------------------------

def test_clip_rows_caps_long_rows_and_leaves_short_rows():
    E = torch.tensor([[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]])
    out = P.clip_rows(E, 1.0)
    assert torch.allclose(out[0], torch.tensor([0.6, 0.8])) and torch.equal(out[1:], E[1:])


def test_top_rank_solve_equals_the_library_rank_r_solve():
    g = torch.Generator().manual_seed(2)
    M, E, gen = torch.randn(30, 200, generator=g), torch.randn(30, 24, generator=g), torch.randn(50, 200, generator=g)
    Ec, Q = P.top_rank(E, 8)
    assert torch.allclose(Q.T @ Q, torch.eye(8), atol=1e-4)
    S = torch.linalg.svdvals(E)
    assert torch.allclose(torch.linalg.svdvals(Ec), S[:8], rtol=1e-4)                     # the top-8 part, not another
    Bl, Al, _ = X.solve_closed_form_lora_fp32(M, E, gen, gamma_gen=2.0, rank=8)
    Bf, A, st = P.solve_cartridges({"s": M}, {"s": E}, gen, P.Cfg(rank=8))["s"]
    assert torch.allclose(Bf @ A, Bl @ Al, atol=1e-4)
    assert st["rank_r_energy_frac"] == pytest.approx(float(S[:8].pow(2).sum() / S.pow(2).sum()), rel=1e-4)


def _two_skills(overlap: float, disjoint: bool = False, seed: int = 3):
    """Features of two skills in a 400-dim input space. Skill b's rows are `overlap` * skill a's rows + new rows.
    With `disjoint`, skill a, skill b and the prose rows each use their own block of coordinates."""
    g = torch.Generator().manual_seed(seed)
    M1, G2, gen = (torch.randn(n, 400, generator=g) for n in (40, 40, 60))
    if disjoint:
        M1[:, 150:], G2[:, :150], G2[:, 300:], gen[:, :300] = 0.0, 0.0, 0.0, 0.0
    feats = {"a": M1, "b": overlap * M1 + (1 - overlap**2) ** 0.5 * G2}
    E = {"a": torch.randn(40, 24, generator=g), "b": torch.randn(40, 24, generator=g)}
    return feats, E, gen


def _soup_error(sol, feats, E):
    dW = sum(Bf @ A for Bf, A, _ in sol.values())
    return {s: float((feats[s] @ dW.T - E[s]).norm() / E[s].norm()) for s in feats}


def test_biorth_solve_removes_interference_between_two_skills():
    cfg = P.Cfg(rank=24)
    feats, E, gen = _two_skills(overlap=0.8)
    naive = P.solve_cartridges(feats, E, gen, cfg, biorth=False)
    bi = P.solve_cartridges(feats, E, gen, cfg, biorth=True)
    xt_naive, xt_bi = P.crosstalk(naive, feats, E), P.crosstalk(bi, feats, E)
    err_naive, err_bi = _soup_error(naive, feats, E), _soup_error(bi, feats, E)
    for s in feats:
        assert xt_naive[s] > 0.5                                  # the naive sum writes the other skill's update
        assert xt_bi[s] < 0.2 * xt_naive[s]
        assert err_bi[s] < 0.5 * err_naive[s]                     # the merged update is closer to each skill's target
    feats0, E0, gen0 = _two_skills(overlap=0.0, disjoint=True)    # orthogonal rows: nothing to remove
    assert max(P.crosstalk(P.solve_cartridges(feats0, E0, gen0, cfg, biorth=False), feats0, E0).values()) < 1e-3
    assert P.crosstalk({"a": naive["a"]}, {"a": feats["a"]}, {"a": E["a"]}) == {"a": 0.0}   # one skill: no other


def test_biorth_compile_has_less_interference_than_the_naive_compile_on_synthetic_models(env):
    st, cfg, _, saved = env
    train = _train(st)
    _, stats_naive = P.compile_pass(st.B, train, "real", st.prose, st.layers, cfg, biorth=False)
    P.restore(st.B, saved)
    carts, stats_bi = P.compile_pass(st.B, train, "real", st.prose, st.layers, cfg, biorth=True)
    after = {s: P.transfer_readout(st.B, train[s], "real", st.layers) for s in train}
    P.restore(st.B, saved)
    for s in train:
        first_naive, first_bi = stats_naive[0][s]["crosstalk_from_other_skills"], stats_bi[0][s]["crosstalk_from_other_skills"]
        assert first_naive > 0.1 and first_bi < 0.5 * first_naive      # layer 1: identical inputs in both runs
        assert np.mean([r[s]["crosstalk_from_other_skills"] for r in stats_bi]) < \
            0.5 * np.mean([r[s]["crosstalk_from_other_skills"] for r in stats_naive])
        assert after[s]["cos_last_layer"] > 0.5                         # one checkpoint carries both skills
        assert set(carts[s]) == set(st.layers)


def test_compile_moves_held_out_points_toward_the_real_target_only(env):
    st, cfg, _, saved = env
    before = _params(st.B)
    held = st.sets["math"]["held"]
    assert abs(P.transfer_readout(st.B, held, "real", st.layers)["cos_last_layer"]) < 1e-6    # untouched: no delta
    _, stats = P.compile_pass(st.B, _train(st, ["math"]), "real", st.prose, st.layers, cfg)
    real = P.transfer_readout(st.B, held, "real", st.layers)
    assert not torch.equal(_params(st.B), before)
    P.restore(st.B, saved)
    assert torch.equal(_params(st.B), before)                                                 # exact restore
    P.compile_pass(st.B, _train(st, ["math"]), "shuffled", st.prose, st.layers, cfg)
    shuf_vs_real = P.transfer_readout(st.B, held, "real", st.layers)
    shuf_vs_own = P.transfer_readout(st.B, held, "shuffled", st.layers)
    P.restore(st.B, saved)
    assert real["cos_last_layer"] > 0.5 and real["cos_mean_layers"] > 0.5
    assert shuf_vs_real["cos_last_layer"] < 0.5 * real["cos_last_layer"]
    assert shuf_vs_own["cos_last_layer"] > 0.5                    # the shuffled compile reaches its own target
    for row in stats:
        assert row["math"]["write_rms_norm"] <= row["math"]["cap"] * (1 + 1e-5)               # the energy cap
        assert row["math"]["realized"]["down_proj"]["realized_cos"] > 0.999


# ---- cascade ----------------------------------------------------------------------------------------------------------

def test_side_paths_equal_the_merged_weights(env):
    st, cfg, _, saved = env
    ps = st.sets["math"]["train"]
    carts, _ = P.compile_pass(st.B, _train(st, ["math"]), "real", st.prose, st.layers, cfg)
    strings, last = [t.b for t in ps.texts], st.layers[-1]
    merged = P.capture(st.B, strings, ps.pos_b, resid=[last])["h"][last]
    P.restore(st.B, saved)
    plain = P.capture(st.B, strings, ps.pos_b, resid=[last])["h"][last]
    hooks = P.lora_hooks(st.B, carts["math"], st.layers)
    side = P.capture(st.B, strings, ps.pos_b, resid=[last])["h"][last]
    for h in hooks:
        h.remove()
    assert torch.allclose(side, merged, atol=1e-4) and not torch.allclose(side, plain, atol=1e-2)
    assert torch.allclose(P.capture(st.B, strings, ps.pos_b, resid=[last])["h"][last], plain, atol=1e-6)


def test_cascade_lowers_the_alignment_loss_and_leaves_the_weights_alone(env):
    st, cfg, _, saved = env
    train = _train(st, ["math"])
    carts, _ = P.compile_pass(st.B, train, "real", st.prose, st.layers, cfg)
    P.restore(st.B, saved)
    before = _params(st.B)
    full = dataclasses.replace(cfg, steps=30, texts_per_step=len(train["math"].texts), lr_rel=0.02)   # full batch
    trained, log = P.cascade(st.B, train, "real", [carts["math"]], st.prose, st.layers, full)
    assert torch.equal(_params(st.B), before)                                                 # B is frozen
    assert log["align_last"] < log["align_first"] - 0.01 and log["rank"] == cfg.rank and len(log["log"]) == 4
    assert not torch.equal(trained[st.layers[0]][1], carts["math"][st.layers[0]][1])
    frozen, log0 = P.cascade(st.B, train, "real", [carts["math"]], st.prose, st.layers, dataclasses.replace(full, lr_rel=0.0))
    assert log0["align_last"] == pytest.approx(log0["align_first"], abs=1e-6)                 # no step, no change
    assert all(torch.equal(frozen[l][i], carts["math"][l][i]) for l in st.layers for i in (0, 1))
    assert log0["kl_first"] > 0                                                               # the compile moved prose


def test_cascade_on_two_skills_concatenates_the_cartridges(env):
    st, cfg, _, saved = env
    train = _train(st)
    carts, _ = P.compile_pass(st.B, train, "real", st.prose, st.layers, cfg)
    P.restore(st.B, saved)
    trained, log = P.cascade(st.B, train, "real", [carts["math"], carts["instruct"]], st.prose, st.layers,
                             dataclasses.replace(cfg, steps=2))
    l, d, D = st.layers[0], st.B.hidden_size, st.B.hidden_size + st.B.intermediate_size
    assert log["rank"] == 2 * cfg.rank and trained[l][0].shape == (d, 2 * cfg.rank) and trained[l][1].shape == (2 * cfg.rank, D)


# ---- <eos> binding and the constant reference -----------------------------------------------------------------------

def test_bind_eos_raises_the_eos_logit_along_the_direction(env):
    st, cfg, _, saved = env
    eos, W = st.B.tokenizer.eos_token_id, st.B.lm_head.weight
    v = st.v_eos / st.v_eos.norm()
    before = W.data.clone()
    info = P.bind_eos(st.B, st.v_eos, 0.5)
    assert float((W.data[eos] - before[eos]) @ v) == pytest.approx(0.5 * float(before[eos].norm()), rel=1e-4)
    assert info["added_norm"] == pytest.approx(0.5 * info["row_norm"], rel=1e-5)
    rows = torch.arange(W.shape[0]) != eos
    assert torch.equal(W.data[rows], before[rows])                                            # no other row moved
    P.restore(st.B, saved)
    assert torch.equal(W.data, before)
    tied = P.load_synthetic(P.TARGET)
    tied.lm_head.weight = tied.embed_tokens.weight
    with pytest.raises(AssertionError):
        P.bind_eos(tied, torch.ones(tied.hidden_size), 0.5)
    embed = tied.embed_tokens.weight.data.clone()
    assert P.untie_lm_head(tied) is True and P.untie_lm_head(tied) is False
    P.bind_eos(tied, torch.ones(tied.hidden_size), 0.5)
    assert torch.equal(tied.embed_tokens.weight.data, embed)                                  # the embedding is untouched


def test_constant_steer_adds_one_vector_per_layer_and_removal_undoes_it(env):
    st, cfg, _, _ = env
    ps = st.sets["instruct"]["train"]
    hooks, stats = P.constant_steer(st.B, ps, "real", st.layers, cfg)
    assert len(hooks) == len(st.layers) and all(r["const_norm"] <= cfg.cap * ps.u_rms[r["layer"]] * (1 + 1e-5) for r in stats)
    on = P.transfer_readout(st.B, ps, "real", st.layers)
    for h in hooks:
        h.remove()
    off = P.transfer_readout(st.B, ps, "real", st.layers)
    assert on["cos_last_layer"] > 0.2 and abs(off["cos_last_layer"]) < 1e-6


# ---- the whole pipeline ---------------------------------------------------------------------------------------------

def test_dryrun_writes_every_arm_and_restores_the_target(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe5_summary.json").read_text())
    assert out["status"] == "complete" and out["synthetic"] is True and out["target_restored_exactly"] is True
    assert set(out["arms"]) == ARMS
    assert set(out["gates"]) == {"alignment_math", "alignment_instruct"}
    base = out["arms"]["base_untouched"]
    assert base["kl_vs_base"] == 0.0 and base["delta_ppl"] == 0.0                             # the identity pair
    for arm in ARMS - {"donor_spec_native_math", "donor_spec_native_instruct", "base_untouched"}:
        m = out["arms"][arm]
        assert set(m["ho_cos"]) == {"math", "instruct"} and m["kl_vs_base"] > 0
        assert ("eos" in m) == (arm.startswith(("skill2", "plato_soup")))
    assert out["arms"]["skill1_math_cascade_60s"]["cascade"]["steps"] == 6
    assert out["arms"]["plato_soup_cascade_60s"]["cascade"]["rank"] == 16
    assert "ho_cos_vs_shuffled_target" in out["arms"]["skill1_shuffled_R_60s"]
    rows = [json.loads(line) for line in (tmp_path / "probe5_samples.jsonl").read_text().splitlines()]
    assert len(rows) == len(ARMS) * sum(out["n_eval"].values())
    assert {r["arm"] for r in rows} == ARMS and all(r["prompt"] and "text" in r for r in rows)
    pairs = json.loads((tmp_path / "probe5_8_before_after.json").read_text())
    assert len(pairs) == 8 and [p["n"] for p in pairs] == list(range(1, 9))
    assert {(p["arm"], p["suite"]) for p in pairs} == set(P.BEFORE_AFTER)
    by_key = {(r["arm"], r["suite"], r["item_id"]): r for r in rows}
    for p in pairs:
        assert p["before"]["text"] == by_key["base_untouched", p["suite"], p["item_id"]]["text"]
        assert p["after"]["text"] == by_key[p["arm"], p["suite"], p["item_id"]]["text"]


def test_compile_users_are_unlabeled_and_disjoint_from_the_eval_items():
    cfg = P.Cfg()
    gsm = [(f"question {i}", f"{i}") for i in range(84)]
    users = P.compile_users(cfg, gsm)
    assert len(users["math"]["train"]) == 60 and len(users["instruct"]["train"]) == 72
    assert users["math"]["held"] == [f"question {i}" for i in range(60, 84)]
    assert all(isinstance(u, str) for part in users["math"].values() for u in part)           # questions, no answers
    eval_users = {it["user"] for items in P.build_suites([("eval q", "1")] * 60, cfg.n_eval).values() for it in items}
    assert not eval_users & set(users["math"]["train"]) and not eval_users & set(users["instruct"]["train"])
    assert set(users["instruct"]["held"]) <= eval_users                                       # read out only, never fit
