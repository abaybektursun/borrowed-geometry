"""CPU tests for Probe 3-THINK (`probe3_xwsp_think.py`). Run: `python3 -m pytest -q studies/xtransfer/test_probe3_think.py`."""

from __future__ import annotations

import json

import pytest
import torch

from studies.xtransfer import probe3_xwsp_think as pt
from studies.xtransfer.lib_xtransfer import get_calibration_corpus_60_20_20, proportional_layer_map
from studies.xtransfer.probe3_xwsp_mri import apply_edits, fit_whitener_fp64, layer_anomaly, mri_layer


def synth(seed: int = 0):
    return pt.synthetic_think_wrapper(32, 256, 4, False, seed, "cpu", torch.float32)


# -----------------------------------------------------------------------------
# Prompting and grading
# -----------------------------------------------------------------------------

def test_prompt_ends_with_open_think_block():
    tok = synth().tokenizer
    prompt = pt.format_think_prompt(tok, "What is 2 + 2?")
    assert prompt.endswith("<|im_start|>assistant\n<think>\n") and "</think>" not in prompt and "What is 2 + 2?" in prompt


def test_prompt_check_rejects_a_closed_think_block():
    class ClosedTok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
            return synth().tokenizer.apply_chat_template(messages, tokenize, add_generation_prompt, enable_thinking=False)

    with pytest.raises(AssertionError, match="open thinking block"):
        pt.format_think_prompt(ClosedTok(), "What is 2 + 2?")


def test_grade_think_reads_only_the_text_after_the_block():
    closed = pt.grade_think("48 / 2 = 24, so 99 maybe\n</think>\n\nThe answer is 72.", hit_max_len=False)
    assert closed == {"think_closed": True, "stuck_in_think": False, "answer": "The answer is 72."}
    # Never closed and ran out of tokens: stuck, and the numbers inside the block are not an answer.
    stuck = pt.grade_think("48 / 2 = 24. 48 / 2 = 24. 48 / 2 = 24.", hit_max_len=True)
    assert stuck == {"think_closed": False, "stuck_in_think": True, "answer": ""}
    # Closed but the answer ran out of tokens: not stuck in the thinking block.
    assert pt.grade_think("a\n</think>\nb", hit_max_len=True)["stuck_in_think"] is False
    # Stopped inside the block before the token limit: not stuck, and no answer.
    early = pt.grade_think("thinking", hit_max_len=False)
    assert early["stuck_in_think"] is False and early["answer"] == ""
    assert pt.grade_think("x</think>first</think>second", False)["answer"] == "first</think>second"


def test_rates_and_rollout_record():
    gens = [
        {"text": "one two three four five " * 4, "ids": [5] * 20, "n_tokens": 20, "hit_eos": False, "hit_max_len": True},
        {"text": "short thought</think> 7", "ids": [5] * 6, "n_tokens": 6, "hit_eos": True, "hit_max_len": False},
    ]
    recs = [pt.rollout_record("gsm8k", i, "p", g) for i, g in enumerate(gens)]
    assert [r["stuck_in_think"] for r in recs] == [True, False] and [r["loop"] for r in recs] == [True, False]
    assert recs[1]["answer"] == "7"
    r = pt.rates(recs)
    assert r == {"n": 2, "stuck_in_think_rate": 0.5, "think_closed_rate": 0.5, "loop_rate": 0.5,
                 "hit_max_len_rate": 0.5, "clean_eos_rate": 0.5, "mean_tokens": 13.0}


def test_generate_greedy_keeps_ids_and_flags_the_token_limit():
    w = synth()
    prompts = [pt.format_think_prompt(w.tokenizer, q) for q in ("What is 3 + 4?", "Name a colour.", "Count to five please.")]
    gens = pt.generate_greedy(w, prompts, max_new_tokens=20, batch_size=2)
    assert len(gens) == 3
    stops = pt.stop_token_ids(w.tokenizer)
    for g in gens:
        assert g["n_tokens"] == len(g["ids"]) == len(g["text"]) <= 20
        assert not set(g["ids"]) & set(stops)
        assert g["hit_max_len"] == (g["n_tokens"] == 20) and g["hit_eos"] == (g["n_tokens"] < 20)
    # A stop token inside the row ends the rollout there.
    w.tokenizer.eos_token_id = gens[0]["ids"][3]
    cut = pt.generate_greedy(w, prompts[:1], max_new_tokens=20, batch_size=2)[0]
    assert cut["hit_eos"] and not cut["hit_max_len"] and cut["n_tokens"] <= 3


# -----------------------------------------------------------------------------
# Rows
# -----------------------------------------------------------------------------

def test_window_cuts_are_word_ends_inside_the_window():
    text = " ".join(f"w{i}" for i in range(400))
    cuts = pt.window_cuts(text, 800, 1200, 12)
    assert len(cuts) == 12 and cuts == sorted(set(cuts)) and all(800 <= c <= 1200 for c in cuts)
    for c in cuts:
        assert text[c - 1] != " " and (c == len(text) or text[c] == " ")
    assert pt.window_cuts("x" * 3000, 800, 2000, 12) == []          # no word end inside the window
    assert pt.window_cuts("short text", 800, 2000, 12) == []


def test_build_rows_alignment_and_split():
    questions = ["Q zero?", "Q one?", "Q two?"]
    prompts_B = [f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n" for q in questions]
    rollouts = [{"text": " ".join(f"a{i}" for i in range(900))}, {"text": "y" * 3000}, {"text": " ".join(f"c{i}" for i in range(900))}]
    texts_B, texts_A, idx, used = pt.build_rows(prompts_B, questions, rollouts, [0, 1, 2], pt.WINDOWS)
    assert used == [0, 2]                                             # rollout 1 has no word end in the windows
    assert len(texts_B) == len(texts_A)
    n_cal = idx["fit"].numel() + idx["held"].numel()
    assert n_cal == 300 and idx["fit"].numel() == 225 and idx["held"].numel() == 75
    corpus = get_calibration_corpus_60_20_20()
    for i in torch.cat([idx["fit"], idx["held"]]).tolist():
        assert texts_B[i] == texts_A[i] and any(t.startswith(texts_B[i]) for t in corpus)
        assert texts_B[i][-1] != " "
    held_texts = {ti for ti, t in enumerate(corpus) for i in idx["held"].tolist() if t.startswith(texts_B[i])}
    assert held_texts == set(range(3, 60, 4))
    assert idx["late"].numel() == 2 * 12 and idx["early"].numel() == 2 * 8
    for name, (lo, hi) in (("late", pt.WINDOWS["late_chars"]), ("early", pt.WINDOWS["early_chars"])):
        for i in idx[name].tolist():
            q = 0 if "Q zero?" in texts_B[i] else 2
            body_B = texts_B[i][len(prompts_B[q]):]
            assert texts_B[i].startswith(prompts_B[q]) and texts_A[i] == f"User: {questions[q]}\nAssistant: <think>\n" + body_B
            assert lo <= len(body_B) <= hi and rollouts[q]["text"].startswith(body_B)
    all_rows = torch.cat(list(idx.values()))
    assert all_rows.unique().numel() == all_rows.numel() == len(texts_B)


def test_proportional_depth_map_formula():
    for L_B, L_A in ((24, 34), (24, 32), (4, 6)):
        pi = proportional_layer_map(L_B, L_A)
        assert pi == [round(l * (L_A - 1) / (L_B - 1)) for l in range(L_B)]
        assert pi[0] == 0 and pi[-1] == L_A - 1 and pi == sorted(pi)


def test_token_window_means_match_a_manual_replay():
    w = synth()
    prompts = [pt.format_think_prompt(w.tokenizer, q) for q in ("What is 3 + 4?", "Name a colour.")]
    gens = pt.generate_greedy(w, prompts, max_new_tokens=30, batch_size=2)
    windows = {"late": (18, 28), "early": (2, 10)}
    got = pt.capture_token_window_means(w, prompts, gens, windows)
    want = {name: torch.zeros(4, 32, dtype=torch.float64) for name in windows}
    for prompt, g in zip(prompts, gens):
        p_ids = w.tokenizer([prompt], max_length=4096)["input_ids"]
        h = w.model.model.embed_tokens(torch.cat([p_ids, torch.tensor([g["ids"]])], dim=1))
        for l, layer in enumerate(w.model.model.layers):
            h = layer(h)
            for name, (lo, hi) in windows.items():
                want[name][l] += h[0, p_ids.shape[1] + lo : p_ids.shape[1] + hi].double().mean(dim=0) / len(prompts)
    for name in windows:
        assert got[name].shape == (4, 32) and torch.allclose(got[name].double(), want[name], atol=1e-5)
    with pytest.raises(AssertionError, match="window ends at"):
        pt.capture_token_window_means(w, prompts, gens, {"late": (18, 31)})


# -----------------------------------------------------------------------------
# Loop vector, layer score, identity pair
# -----------------------------------------------------------------------------

def paired(seed: int, n_fit: int = 600, n_roll: int = 80, d_b: int = 24, d_a: int = 40, noise: float = 0.2):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n_fit + 2 * n_roll, d_b, generator=g)
    P, _ = torch.linalg.qr(torch.randn(d_a, d_b, generator=g))
    hA = X @ P.T * 2.0 + noise * torch.randn(n_fit + 2 * n_roll, d_a, generator=g)
    fit, late, early = torch.arange(n_fit), torch.arange(n_fit, n_fit + n_roll), torch.arange(n_fit + n_roll, n_fit + 2 * n_roll)
    return hA, X.clone(), fit, late, early, g


def test_loop_vector_recovers_a_planted_direction_and_cancels_a_static_offset():
    hA, hB, fit, late, early, g = paired(0)
    u = torch.randn(24, generator=g)
    hB[late] += 3.0 * u
    v = pt.loop_vector(mri_layer(hA, hB, fit, 0.1)["r"], late, early)
    assert pt.cosine(v, u) > 0.99 and abs(float(v.norm()) / float(3.0 * u.norm()) - 1.0) < 0.1
    # The same offset on late and early rows (a static A-vs-B difference on rollout text) leaves v unchanged.
    offset = 10.0 * torch.randn(24, generator=g)
    hB2 = hB.clone()
    hB2[late] += offset
    hB2[early] += offset
    v2 = pt.loop_vector(mri_layer(hA, hB2, fit, 0.1)["r"], late, early)
    assert torch.allclose(v, v2, atol=1e-4)
    # Sign: the vector points from the early state to the late state of B.
    assert float(v @ u.double()) > 0


def test_identity_pair_gives_a_zero_loop_vector_and_a_planted_shift_does_not():
    _, hB, fit, late, early, g = paired(1, d_b=64, d_a=96)
    hB[late] += 2.0 * torch.randn(64, generator=g)        # B itself changes between early and late
    assert pt.loop_vector_rel_norm(hB, hB, fit, late, early, 0.1) < 1e-3
    shifted = hB.clone()
    shifted[late] += 2.0 * torch.randn(64, generator=g)   # the donor does not follow this shift
    assert pt.loop_vector_rel_norm(hB, shifted, fit, late, early, 0.1) > 0.3


def test_anomaly_excess_marks_the_planted_layer_only():
    excess = []
    for l in range(4):
        hA, hB, fit, late, early, g = paired(10 + l)
        shift = 1.5 * torch.randn(24, generator=g)
        if l == 2:
            hB[late] += shift                              # loop-specific deviation
        if l == 3:
            hB[late] += shift                              # the same deviation on late and early rows: static
            hB[early] += shift
        m = mri_layer(hA, hB, fit, 0.1)
        excess.append(layer_anomaly(m["wh"], m["r"][late]) - layer_anomaly(m["wh"], m["r"][early]))
    assert max(range(4), key=lambda l: excess[l]) == 2
    assert excess[2] > 10 * max(abs(excess[0]), abs(excess[1]), abs(excess[3]))


# -----------------------------------------------------------------------------
# Column scores and the planted-column control
# -----------------------------------------------------------------------------

def planted_columns(seed: int, d: int = 48, D: int = 256, k: int = 8, n: int = 400):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(d, D, generator=g, dtype=torch.float64) * 0.1
    cols = torch.randperm(D, generator=g)[:k].sort().values
    W[:, cols] = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))[0]   # distinct write directions
    m_late = torch.randn(n, D, generator=g, dtype=torch.float64) * 0.3
    m_gen = torch.randn(n, D, generator=g, dtype=torch.float64) * 0.3
    m_late[:, cols] += 2.0                                 # these columns fire in the loop only
    v = (m_late.mean(0) - m_gen.mean(0))[cols] @ W[:, cols].T   # the loop vector is their extra write
    return W, cols, m_late, m_gen, v


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_column_scores_recover_planted_columns(seed):
    W, cols, m_late, m_gen, v = planted_columns(seed)
    d = pt.direction(W, v, None, m_late, m_gen, 8)
    assert d["cols"].tolist() == cols.tolist() and abs(float(d["v_hat"].norm()) - 1.0) < 1e-12
    explicit = (m_late * (v @ W)).mean(0) - (m_gen * (v @ W)).mean(0)   # E_late[m_j <w_j, g>] - E_gen[...]
    assert torch.allclose(pt.column_scores(W, v, m_late, m_gen), explicit, atol=1e-12)
    # Failing input: with the vector's sign flipped the planted columns get the lowest scores.
    flipped = pt.column_scores(W, -v, m_late, m_gen)
    assert set(torch.topk(-flipped, 8).indices.tolist()) == set(cols.tolist())
    # A whitener is applied to the vector before scoring.
    inv = fit_whitener_fp64(torch.randn(500, 48, generator=torch.Generator().manual_seed(seed), dtype=torch.float64), eps=0.1)["inv"]
    assert torch.allclose(pt.column_scores(W, inv @ v, m_late, m_gen), (inv @ v) @ W * (m_late.mean(0) - m_gen.mean(0)), atol=1e-12)


def test_planted_column_control_passes_and_can_fail():
    g = torch.Generator().manual_seed(3)
    W = torch.randn(48, 256, generator=g, dtype=torch.float64) * 0.1
    m_gen = torch.randn(400, 256, generator=g, dtype=torch.float64) * 0.3
    m_late = torch.randn(400, 256, generator=g, dtype=torch.float64) * 0.3 + 0.5 * torch.randn(256, generator=g, dtype=torch.float64)
    v = torch.randn(48, generator=g, dtype=torch.float64)
    assert pt.planted_column_rank(W, None, v, m_late, m_gen, rel_size=20.0) == 0
    assert pt.planted_column_rank(W, None, v, m_late, m_gen, rel_size=0.0) >= 8      # nothing planted
    assert pt.planted_column_rank(W, None, v, m_late, m_gen, rel_size=-20.0) >= 8    # sign error


# -----------------------------------------------------------------------------
# Edits
# -----------------------------------------------------------------------------

def test_edit_columns_formulas():
    g = torch.Generator().manual_seed(0)
    Wc = torch.randn(16, 5, generator=g, dtype=torch.float64)
    v = torch.randn(16, generator=g, dtype=torch.float64)
    v_hat = v / v.norm()
    sub = pt.edit_columns(Wc, v_hat, "sub", 0.5)
    for j in range(5):
        assert torch.allclose(sub[:, j], Wc[:, j] - 0.5 * (Wc[:, j].norm() / v_hat.norm()) * v_hat, atol=1e-12)
    assert torch.allclose((Wc - sub).norm(dim=0) / Wc.norm(dim=0), torch.full((5,), 0.5, dtype=torch.float64), atol=1e-12)
    proj = pt.edit_columns(Wc, v_hat, "proj", 1.0)
    for j in range(5):
        assert torch.allclose(proj[:, j], Wc[:, j] - (Wc[:, j] @ v_hat) * v_hat, atol=1e-12)
    assert float((v_hat @ proj).abs().max()) < 1e-12                     # nothing left along v_hat
    # rank1_wdown on the full matrix, restricted to the selected columns, is the "proj" mode.
    W = torch.randn(16, 12, generator=g, dtype=torch.float64)
    S = torch.tensor([1, 4, 7])
    full = W - 2.0 * torch.outer(v_hat, v_hat @ W)
    assert torch.allclose(pt.edit_columns(W[:, S], v_hat, "proj", 2.0), full[:, S], atol=1e-12)
    assert torch.allclose(pt.edit_columns(W[:, S], v_hat, "proj", 2.0).norm(dim=0), W[:, S].norm(dim=0), atol=1e-12)  # reflection
    assert torch.equal(pt.edit_columns(Wc, v_hat, "scale", 0.25), 0.25 * Wc)
    assert float(pt.edit_columns(Wc, v_hat, "scale", 0.0).abs().max()) == 0.0
    with pytest.raises(AssertionError):
        pt.edit_columns(Wc, v_hat, "patch", 1.0)
    assert pt.OP_GRID["sub_vec"][-1] == pt.OP_GRID["rank1_wdown"][0] == ("proj", 1.0)


def _toy_arms(w, fh=None):
    prompts = {"train": [pt.format_think_prompt(w.tokenizer, q) for q in ("What is 3 + 4?", "What is 9 - 2?", "Count to five please.")]}
    ctx = {"wB": w, "prompts": prompts, "max_new_tokens": 16, "gen_bs": 2}
    WB = [w.get_mlp(l).down_proj.weight.detach().float().cpu().clone() for l in range(w.num_layers)]
    return pt.Arms("toy", ctx, [], WB, sum(x.numel() for x in w.model.parameters()), fh), WB


def test_arms_edit_only_the_selected_columns_and_restore_b():
    w = synth()
    arms, WB = _toy_arms(w)
    g = torch.Generator().manual_seed(0)
    S = {l: {"sel": {"v_hat": torch.nn.functional.normalize(torch.randn(32, generator=g, dtype=torch.float64), dim=0),
                     "cols": torch.tensor([3, 50, 200])}} for l in (1, 2)}
    edits = arms.build(S, [1, 2], "sel", "sub", 0.5)
    assert abs(arms.rel_change(edits) - 0.5) < 1e-9
    originals = apply_edits(w, edits)
    for l in range(4):
        now = w.get_mlp(l).down_proj.weight.detach()
        changed = (now != WB[l]).any(dim=0).nonzero().flatten().tolist()
        assert changed == ([3, 50, 200] if l in (1, 2) else [])
    apply_edits(w, originals)
    assert all(torch.equal(w.get_mlp(l).down_proj.weight.detach(), WB[l]) for l in range(4))

    sw = arms.sweep(S, [1, 2], "toy_ls", "sel", "sub_vec")
    assert [(e["mode"], e["strength"]) for e in sw["grid"]] == list(pt.OP_GRID["sub_vec"])
    best = min(sw["grid"], key=lambda e: (e["stuck_in_think_rate"], e["rel_change"]))
    assert sw["chosen"] == {"mode": best["mode"], "strength": best["strength"]}
    assert all(torch.equal(w.get_mlp(l).down_proj.weight.detach(), WB[l]) for l in range(4))
    # "proj" 1.0 was generated by the sub_vec sweep; the rank1_wdown sweep reuses it.
    n_cached = len(arms.train_cache)
    arms.sweep(S, [1, 2], "toy_ls", "sel", "rank1_wdown")
    assert len(arms.train_cache) == n_cached + 1


# -----------------------------------------------------------------------------
# Verdict
# -----------------------------------------------------------------------------

def _m(acc, stuck, ife, kl):
    return {"gsm8k_test": {"acc": acc, "stuck_in_think_rate": stuck}, "ifeval": {"ifeval_acc": ife}, "fluency": {"kl_vs_base": kl}}


GOOD_CHECK = {"procrustes_val_cos": 0.6, "heldout_text_cos": 0.5, "shuffled_heldout_text_cos": 0.0, "identity_pair_rel_norm": 1e-7, "planted_column_rank": 0}


def test_verdict_gates_and_void_branches():
    base = _m(0.15, 0.80, 0.20, 0.0)
    controls = {"random": _m(0.20, 0.70, 0.25, 0.01), "shuffled": _m(0.18, 0.75, 0.22, 0.01)}
    win = pt.compute_verdict(base, _m(0.60, 0.10, 0.60, 0.05), controls, [GOOD_CHECK], 64)
    assert win["verdict"] == "WIN" and all(win["gates"].values()) and win["void_reasons"] == []
    assert abs(win["stuck_in_think_rate_drop"] - 0.70) < 1e-12 and abs(win["delta_gsm8k_acc"] - 0.45) < 1e-12
    # Each gate has an input that fails it.
    assert pt.compute_verdict(base, _m(0.25, 0.10, 0.30, 0.05), controls, [GOOD_CHECK], 64)["gates"]["capability_gain_ge_15pp_and_beats_controls"] is False
    assert pt.compute_verdict(base, _m(0.60, 0.65, 0.60, 0.05), controls, [GOOD_CHECK], 64)["gates"]["stuck_drop_ge_20pp_and_beats_controls"] is False
    assert pt.compute_verdict(base, _m(0.60, 0.10, 0.60, 0.20), controls, [GOOD_CHECK], 64)["gates"]["kl_lt_0p15"] is False
    tied = {"random": _m(0.60, 0.10, 0.60, 0.01)}                       # a control that matches the arm
    lost = pt.compute_verdict(base, _m(0.60, 0.10, 0.60, 0.05), tied, [GOOD_CHECK], 64)
    assert lost["verdict"] == "NO_WIN" and not any([lost["gates"]["capability_gain_ge_15pp_and_beats_controls"], lost["gates"]["stuck_drop_ge_20pp_and_beats_controls"]])
    # Each instrument readout has an input that stamps VOID.
    arm = _m(0.60, 0.10, 0.60, 0.05)
    for bad in ({"procrustes_val_cos": 0.50}, {"heldout_text_cos": -0.1}, {"identity_pair_rel_norm": 0.5}, {"planted_column_rank": 64}):
        v = pt.compute_verdict(base, arm, controls, [GOOD_CHECK, {**GOOD_CHECK, **bad}], 64)
        assert v["verdict"] == "VOID" and len(v["void_reasons"]) == 1
    assert pt.compute_verdict(_m(0.15, 0.10, 0.20, 0.0), arm, controls, [GOOD_CHECK], 64)["verdict"] == "VOID"
    assert pt.compute_verdict(base, _m(0.60, 0.10, 0.60, 0.0), controls, [GOOD_CHECK], 64)["verdict"] == "VOID"


def test_two_layers_of_64_columns_is_the_stated_parameter_fraction():
    n_params, d = 852985920, 1024          # Qwen/Qwen3.5-0.8B, from results/xtransfer/probe3/probe3_summary.json
    assert round(100 * 2 * 64 * d / n_params, 3) == 0.015


# -----------------------------------------------------------------------------
# End to end on tiny random models
# -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dryrun(tmp_path_factory):
    out = tmp_path_factory.mktemp("think_all")
    assert pt.main(["--out-dir", str(out), "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32"]) == 0
    return out


def _samples(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh.read().split("\n") if line]


def test_dryrun_summary_has_every_arm_and_control(dryrun):
    s = json.loads((dryrun / "probe3_think_summary.json").read_text())
    assert s["status"] == "DONE" and s["config"]["prompt_ends_with_open_think"] is True
    assert s["config"]["example_prompt"].endswith("<think>\n")
    base = s["base_untouched"]
    assert set(base) == {"gsm8k_test", "ifeval", "fluency", "gsm8k_train"} and "acc" not in base["gsm8k_train"]
    for key in ("acc", "stuck_in_think_rate", "loop_rate", "mean_tokens"):
        assert key in base["gsm8k_test"]
    for key in ("ifeval_acc", "stuck_in_think_rate", "clean_eos_rate"):
        assert key in base["ifeval"]
    assert base["fluency"]["kl_vs_base"] == 0.0 and base["fluency"]["ppl"] > 1.0
    assert s["rows"]["fit"] == 225 and s["rows"]["held"] == 75 and s["rows"]["late"] > 0 and s["rows"]["early"] > 0
    assert set(s["donors"]) == {"synth_gemma", "synth_llama", "self"}

    ops = ("sub_vec", "dampen", "rank1_wdown")
    mains = ("xwsp_sub_vec_8", "xwsp_dampen_8", "xwsp_rank1_wdown")
    for name, L_A in (("synth_gemma", 6), ("synth_llama", 5)):
        d = s["donors"][name]
        assert d["status"] == "DONE" and d["layer_map_pi"] == proportional_layer_map(4, L_A)
        assert len(d["selected_layers"]["2"]) == 2 and len(d["selected_layers"]["4"]) == 4
        assert d["layer_sets"] == {"mri_top2": d["selected_layers"]["2"], "ref_1_2": [1, 2]}
        want = {f"{m}@{ls}" for m in mains for ls in d["layer_sets"]}
        want |= {f"{c}__{op}@mri_top2" for op in ops for c in ("random_8_cols_s0", "shuffled_R_8_cols", "unwhitened_raw_8_cols", "self_wsp_ceiling")}
        assert set(d["arms"]) == want
        assert set(d["verdicts"]) == {f"{m}@mri_top2" for m in mains}
        assert set(d["sweeps"]) == {f"{op}@{ls}" for op in ops for ls in d["layer_sets"]}
        for arm, m in d["arms"].items():
            e = m["edit"]
            assert len(e["layers"]) == 2 and all(len(c) == 8 for c in e["columns"].values())
            assert abs(e["param_fraction"] - 2 * 8 * 32 / s["target"]["n_params"]) < 1e-12
            assert (e["mode"], e["strength"]) in {g for grid in pt.OP_GRID.values() for g in grid}
            if e["mode"] != "scale" or e["strength"] != 1.0:
                assert m["fluency"]["kl_vs_base"] > 0.0 and all(v > 0 for v in e["rel_change_applied_per_layer"].values())
        # A control uses the layers, mode and strength of its X-WSP arm, and different columns for random.
        for op, main in zip(ops, mains):
            x = d["arms"][f"{main}@mri_top2"]["edit"]
            for c in ("random_8_cols_s0", "shuffled_R_8_cols", "unwhitened_raw_8_cols", "self_wsp_ceiling"):
                e = d["arms"][f"{c}__{op}@mri_top2"]["edit"]
                assert (e["layers"], e["mode"], e["strength"]) == (x["layers"], x["mode"], x["strength"])
            assert d["arms"][f"random_8_cols_s0__{op}@mri_top2"]["edit"]["columns"] != x["columns"]
        for check in d["instrument"].values():
            assert check["identity_pair_rel_norm"] < 1e-3 and 0.0 <= check["frac_selected_columns_with_positive_late_input"] <= 1.0
    self_arms = s["donors"]["self"]["arms"]
    assert set(self_arms) == {f"self_wsp_ceiling__{op}@ref_1_2" for op in ops}
    assert all(m["edit"]["selector"] == "self_wsp_ceiling" and m["edit"]["layers"] == [1, 2] for m in self_arms.values())


def test_dryrun_samples_and_before_after(dryrun):
    s = json.loads((dryrun / "probe3_think_summary.json").read_text())
    samples = _samples(dryrun / "probe3_think_samples.jsonl")
    base = [r for r in samples if r["arm"] == "base_untouched"]
    n_test, n_if, n_train = s["base_untouched"]["gsm8k_test"]["n"], s["base_untouched"]["ifeval"]["n"], s["base_untouched"]["gsm8k_train"]["n"]
    assert len(base) == n_test + n_if + n_train and n_if == 36
    assert all(r["prompt"].endswith("<think>\n") for r in samples)
    assert sum(r["stuck_in_think"] for r in base if r["suite"] == "gsm8k") / n_test == s["base_untouched"]["gsm8k_test"]["stuck_in_think_rate"]
    for name, d in s["donors"].items():
        ran = {arm for arm, m in d["arms"].items() if "same_edit_as" not in m}
        assert {r["arm"] for r in samples if r["donor"] == name} == ran
        for arm in ran:
            recs = [r for r in samples if r["donor"] == name and r["arm"] == arm]
            assert len(recs) == n_test + n_if
            assert sum(r["correct"] for r in recs if r["suite"] == "gsm8k") / n_test == d["arms"][arm]["gsm8k_test"]["acc"]
    ba = json.loads((dryrun / "probe3_think_8_before_after.json").read_text())
    assert ba["arm"].startswith("xwsp_") and ba["arm"].endswith("@mri_top2") and len(ba["items"]) == 8
    for item in ba["items"]:
        assert item["before"]["stuck_in_think"] is True and item["prompt"].endswith("<think>\n")
        match = [r for r in base if r["suite"] == item["suite"] and r["idx"] == item["idx"]]
        assert len(match) == 1 and match[0]["text"] == item["before"]["text"]


def test_staged_run_reproduces_the_single_process_run(dryrun, tmp_path):
    flags = ["--out-dir", str(tmp_path), "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32"]
    assert pt.main(flags + ["--stage", "capture"]) == 0
    partial = json.loads((tmp_path / "capture.json").read_text())
    assert set(partial["donor_models"]) == {"synth_gemma", "synth_llama"}
    for name in ("synth_llama", "self"):
        assert pt.main(flags + ["--stage", "arms", "--donor", name]) == 0
    assert pt.main(flags + ["--stage", "merge"]) == 0
    staged = json.loads((tmp_path / "probe3_think_summary.json").read_text())
    whole = json.loads((dryrun / "probe3_think_summary.json").read_text())
    assert staged["status"] == "PARTIAL" and set(staged["donors"]) == {"synth_llama", "self"}   # one donor was not run
    assert staged["base_untouched"] == whole["base_untouched"]
    for name in ("synth_llama", "self"):
        for arm, m in whole["donors"][name]["arms"].items():
            got = staged["donors"][name]["arms"][arm]
            assert got["gsm8k_test"] == m["gsm8k_test"] and got["ifeval"] == m["ifeval"] and got["edit"]["columns"] == m["edit"]["columns"]
    with pytest.raises(AssertionError, match="--donor must be one of"):
        pt.main(flags + ["--stage", "arms", "--donor", "qwen3_4b"])
