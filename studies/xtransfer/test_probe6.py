"""CPU tests for probe6_unembed_bridge_4b.py on tiny models. Each instrument gets an input that must pass and an input
that must fail."""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe1_plato_compile_soul as P1  # noqa: E402
import probe6_unembed_bridge_4b as P  # noqa: E402

USERS = ["How do I stop a stuck process?", "List three colors.", "What is 12 plus 7?", "Tell me the weather in Tokyo."]


def _ctx(models, direction="qwen3_to_gemma3_pt", cfg=None):
    spec = P.DIRECTIONS[direction]
    A_spec, A_base, B = models[spec["donor_spec"]], models[spec["donor_base"]], models[spec["target"]]
    bridge = P.build_bridge(A_spec, B, cfg or P.dry_cfg())
    return P.Ctx(B, A_spec, A_base, P.unembed_of(B), P.unembed_of(A_spec), P.unembed_of(A_base), bridge,
                 spec["target_native_chat"], spec["sign"])


def _heads(ctx, users=USERS):
    return ([P1.chat_prompt(ctx.B, u, ctx.native_B) for u in users], [P1.chat_prompt(ctx.A_spec, u, True) for u in users])


@pytest.fixture(scope="module")
def models():
    return P.make_synthetic_models("lib")


@pytest.fixture(scope="module")
def ctx(models):
    return _ctx(models)


# ---- the ridge bridge -----------------------------------------------------------------------------------------------

def _rotated(K=600, d_B=24, d_A=20, noise=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    U_B = torch.randn((K, d_B), generator=g, dtype=torch.float64)
    T_true = torch.linalg.qr(torch.randn((d_B, d_B), generator=g, dtype=torch.float64))[0][:, :d_A] * 1.7
    return U_B @ T_true + noise * torch.randn((K, d_A), generator=g, dtype=torch.float64), U_B, T_true


def test_bridge_recovers_a_rotated_unembedding_exactly():
    U_A, U_B, T_true = _rotated()
    T, st = P.fit_unembed_bridge_fp64(U_A, U_B)
    assert T.dtype == torch.float64 and T.shape == (24, 20)
    assert torch.allclose(U_B @ T, U_A, atol=1e-7) and torch.allclose(T, T_true, atol=1e-7)
    assert st["val_r2"] > 1 - 1e-12 and st["val_cos"] > 1 - 1e-12 and st["lam_rel"] == min(P.Cfg.lam_grid)
    assert st["n_shared_tokens"] == 600 and st["n_val"] == 60 and st["n_fit"] == 540


def test_shuffled_pairing_does_not_fit_the_held_out_pairs():
    U_A, U_B, _ = _rotated()
    lam = P.fit_unembed_bridge_fp64(U_A, U_B)[1]["lam_rel"]
    _, st = P.fit_unembed_bridge_fp64(U_A, U_B, shuffle=True, lam_rel=lam)
    assert st["shuffled"] and st["val_r2"] < 0.1 and abs(st["val_cos"]) < 0.3


def test_lambda_is_chosen_on_the_held_out_pairs():
    """With few noisy pairs the smallest lam overfits: the chosen lam is larger and has the best held-out R^2."""
    U_A, U_B, _ = _rotated(K=40, d_B=24, d_A=20, noise=3.0, seed=3)
    _, st = P.fit_unembed_bridge_fp64(U_A, U_B, val_frac=0.3)
    assert st["lam_rel"] > min(P.Cfg.lam_grid)
    assert st["val_r2"] == max(r["val_r2"] for r in st["sweep"]) and len(st["sweep"]) == len(P.Cfg.lam_grid)


def test_weighted_pair_is_always_fit_and_fit_more_closely():
    U_A, U_B, _ = _rotated(K=60, d_B=24, d_A=20, noise=2.0, seed=4)
    err = {}
    for w_eos in (1.0 + 1e-9, 10.0, 1000.0):
        w = torch.ones(60, dtype=torch.float64)
        w[-1] = w_eos
        T, st = P.fit_unembed_bridge_fp64(U_A, U_B, w, lam_rel=1e-2)
        err[w_eos] = float((U_B[-1] @ T - U_A[-1]).norm())
        assert st["n_val"] == 6 and st["n_fit"] == 54            # 10 % of the 59 weight-1 rows; the weighted row is fit
    assert err[1000.0] < err[10.0] < err[1.0 + 1e-9]


class _DictTok:
    all_special_ids = [5]

    def __init__(self, strings):
        self.s = strings

    def __len__(self):
        return len(self.s)

    def decode(self, ids, **_):
        return self.s[ids[0]]


def test_decoded_vocab_keeps_one_id_per_string():
    tok = _DictTok([" the", "the", "dup", "dup", "", "<eos>", "a�", " x", "beyond"])
    assert P.decoded_vocab(tok, 8) == {" the": 0, "the": 1, " x": 7}     # duplicates, empty, special, U+FFFD, no row


def test_bridge_pairs_tokens_by_decoded_string_and_adds_the_eos_pair(ctx):
    tok_A, tok_B, br = ctx.A_spec.tokenizer, ctx.B.tokenizer, ctx.bridge
    sA = [tok_A.decode([i], skip_special_tokens=False) for i in br.ids_A.tolist()]
    sB = [tok_B.decode([i], skip_special_tokens=False) for i in br.ids_B.tolist()]
    assert sA[:-1] == sB[:-1] and " the" in sA and " " in sA
    assert (sA[-1], sB[-1]) == ("<|im_end|>", "<eos>") and br.stop_A == tok_A.index["<|im_end|>"] and br.eos_B == tok_B.index["<eos>"]
    n = len(P._CHARS) + len(P._PIECES["common"]) + len(set(P._PIECES["qwen"]) & set(P._PIECES["gemma"]))
    assert br.stats["n_string_pairs"] == n and br.stats["n_shared_tokens"] == n + 1 == len(sA)
    assert br.ids_A.tolist() != br.ids_B.tolist()                         # the two tokenizers number the strings differently
    assert abs(float(br.T_shuffled.norm() / br.T.norm()) - 1.0) < 1e-5    # the null has the energy of the bridge
    assert abs(br.stats["bridge_val_cos"]) < 0.3                          # two random unembeddings: nothing to fit


def test_donor_stop_and_target_stop_ids():
    q_it, g_it, g_pt = P.PieceTok("qwen", True), P.PieceTok("gemma", True), P.PieceTok("gemma", False)
    assert P.donor_stop_id(q_it) == q_it.index["<|im_end|>"] and P.donor_stop_id(g_it) == g_it.index["<end_of_turn>"]
    assert P.stop_ids(g_pt) == [g_pt.index["<eos>"], g_pt.index["<end_of_turn>"]]
    assert P.stop_ids(P.PieceTok("qwen", False)) == [q_it.index["<|endoftext|>"], q_it.index["<|im_end|>"]]


# ---- unembedding ----------------------------------------------------------------------------------------------------

def test_unembed_reproduces_bias_and_softcap():
    tok = P.PieceTok("qwen", False)
    w = X.wrap_loaded_model(P.TinyLM(len(tok), bias=True, softcap=2.0, seed=5).eval(), tok, "capped")
    torch.nn.init.normal_(w.lm_head.bias)
    r = P.logit_parity(w, "User: hello there\nAssistant:")
    assert r["max_abs_diff"] < 1e-5 and r["top1_agreement"] == 1.0
    u = P.unembed_of(w)
    assert u.cap == 2.0 and u.bias is not None
    wrong = dataclasses.replace(u, cap=None)                              # the softcap left out must show
    ids, mask = P.right_pad(P.encode(tok, ["User: hello there\nAssistant:"]), 0, w.device)
    h = P.tower_states(w, ids, mask).detach()
    assert float((wrong.logits(h) - u.logits(h)).abs().max()) > 0.1
    assert torch.allclose(u.logits(h[0], [3, 7]), u.logits(h[0])[:, [3, 7]], atol=1e-6)


# ---- prefix KV cache ------------------------------------------------------------------------------------------------

def _schedule(tok):
    """Calls that extend, re-merge the last tokens, repeat a sequence unchanged, shorten one and replace another."""
    e = lambda *texts: P.encode(tok, texts)   # noqa: E731
    return [e("User: what is th", "List"),
            e("User: what is the", "List three"),                       # 'th' + 'e' may merge into one piece
            e("User: what is the answer", "List three"),                # row 1 unchanged
            e("User: what is the answering", "List three colors and"),
            e("User: what is", "List three colors and more"),           # row 0 loses tokens
            e("Something else entirely", "List three colors and more."),
            e("Something else entirely.", "List three colors and more. ")]


@pytest.mark.parametrize("model_id", [P.QWEN_IT, P.GEMMA_IT])
def test_prefix_cache_equals_uncached_forward(models, model_id):
    w = models[model_id]
    sched = _schedule(w.tokenizer)
    r = P.cache_parity(w, sched)
    assert r["n_compared"] == 14 and r["max_abs_diff"] < 1e-5 and r["min_cos"] > 1 - 1e-6
    assert r["fed_tokens"] < 0.6 * r["read_tokens"]                      # the cache fed fewer tokens than it read


def test_prefix_cache_feeds_only_the_changed_suffix(models):
    w = models[P.QWEN_IT]
    c = P.PrefixCache(w)
    a = P.encode(w.tokenizer, ["User: what is th"])[0]
    c.step([a])
    assert c.fed_tokens == len(a)
    c.step([a + [7]])                                                    # a strict extension: one token
    assert c.fed_tokens == len(a) + 1
    c.step([a[:-1] + [9, 8]])                                            # the last two cached tokens changed
    assert c.fed_tokens == len(a) + 1 + 2 and c.valid.shape[1] == len(a) + 1 and bool(c.valid.all())
    c.step([a[:-1] + [9, 8]])                                            # unchanged: the last token is fed again
    assert c.fed_tokens == len(a) + 1 + 2 + 1


def test_cache_parity_detects_a_stale_cache(models):
    """A cache that keeps slots of a prefix that changed gives other states than the uncached pass."""
    w = models[P.QWEN_IT]

    class Stale(P.PrefixCache):
        def step(self, seqs):
            if self.prev is not None:                                    # pretend the old prefix still matches
                self.prev = [s[:len(p)] for p, s in zip(self.prev, seqs)]
            return super().step(seqs)

    real = P.PrefixCache
    P.PrefixCache = Stale
    try:
        r = P.cache_parity(w, _schedule(w.tokenizer))
    finally:
        P.PrefixCache = real
    assert r["max_abs_diff"] > 1e-2


@pytest.mark.parametrize("kind", ["qwen", "gemma"])
def test_prefix_cache_equals_uncached_forward_transformers(kind):
    pytest.importorskip("transformers")
    tok = P.PieceTok(kind, True)
    w = X.wrap_loaded_model(P._tiny_hf(kind == "gemma", 7, 3, tok).eval(), tok, f"hf_{kind}")
    r = P.cache_parity(w, _schedule(tok))
    assert r["n_compared"] == 14 and r["max_abs_diff"] < 1e-4 and r["min_cos"] > 1 - 1e-5
    p = P.logit_parity(w, "User: hello there\nAssistant:")
    assert p["max_abs_diff"] < 1e-4 and p["top1_agreement"] == 1.0


# ---- Mode 1 ---------------------------------------------------------------------------------------------------------

def _slow_proxy(ctx, arm, head_B, head_A, n_new):
    """Reference decoder for one prompt: every step is a full uncached pass of all three models."""
    tok_B, tok_A = ctx.B.tokenizer, ctx.A_spec.tokenizer
    stops, prompt, gen = set(P.stop_ids(tok_B)), P.encode(tok_B, [head_B])[0], []
    for _ in range(n_new):
        ids, mask = P.right_pad([prompt + gen], 0, ctx.B.device)
        z = ctx.uB.logits(P.tower_states(ctx.B, ids, mask)[:, -1])
        ids, mask = P.right_pad(P.encode(tok_A, P.donor_texts([head_A], [tok_B.decode(gen, skip_special_tokens=True)])), 0, ctx.B.device)
        hs, hb = P.tower_states(ctx.A_spec, ids, mask)[:, -1], P.tower_states(ctx.A_base, ids, mask)[:, -1]
        nxt = int((z + arm.alpha * P.delta_logits(ctx, arm, hs, hb)).argmax(-1))
        if nxt in stops:
            break
        gen.append(nxt)
    return tok_B.decode(gen, skip_special_tokens=True)


@pytest.mark.parametrize("kind,alpha", [("bridge", 1.0), ("bridge", -1.5), ("bridge_eos", 1.0), ("sparse", 1.0)])
def test_cached_batched_proxy_equals_uncached_reference(ctx, kind, alpha):
    arm = P.Arm(kind, alpha, ctx.bridge.T)
    hB, hA = _heads(ctx)
    got = P.generate_plato_proxy(ctx, arm, hB, hA, 12)
    assert [g["text"] for g in got] == [_slow_proxy(ctx, arm, b, a, 12) for b, a in zip(hB, hA)]
    assert got[0]["donor_fed_tokens"] < 0.5 * got[0]["donor_read_tokens"]


def test_alpha_zero_proxy_is_the_untouched_target(ctx):
    hB, hA = _heads(ctx)
    ref = X.batch_generate_greedy(ctx.B, hB, max_new_tokens=12, batch_size=4)
    for arm in (P.Arm("none"), P.Arm("bridge", 0.0, ctx.bridge.T)):
        got = P.generate_plato_proxy(ctx, arm, hB, hA, 12)
        assert [g["text"] for g in got] == [r["text"] for r in ref]
        assert [(g["n_tokens"], g["hit_eos"], g["hit_max_len"]) for g in got] == [(r["n_tokens"], r["hit_eos"], r["hit_max_len"]) for r in ref]
    moved = P.generate_plato_proxy(ctx, P.Arm("bridge", 3.0, ctx.bridge.T), hB, hA, 12)
    assert [g["text"] for g in moved] != [r["text"] for r in ref]         # a non-zero alpha changes the text


def test_proxy_stops_on_the_target_eos(ctx):
    """An EOS-only shift ends every row at the first step with hit_eos."""
    hB, hA = _heads(ctx)
    real = P.delta_logits

    def eos_only(c, arm, hs, hb):
        dz = torch.zeros((hs.shape[0], c.uB.W.shape[0]))
        dz[:, c.bridge.eos_B] = 1e4
        return dz

    P.delta_logits = eos_only
    try:
        got = P.generate_plato_proxy(ctx, P.Arm("bridge", 1.0, ctx.bridge.T), hB, hA, 12)
    finally:
        P.delta_logits = real
    assert all(g["hit_eos"] and g["n_tokens"] == 0 and g["text"] == "" and not g["hit_max_len"] for g in got)


def test_sparse_and_explicit_eos_shifts(ctx):
    br = ctx.bridge
    g = torch.Generator().manual_seed(0)
    hs, hb = torch.randn((3, ctx.A_spec.hidden_size), generator=g), torch.randn((3, ctx.A_spec.hidden_size), generator=g)
    exact = ctx.uS.logits(hs) - ctx.uA.logits(hb)
    sparse = P.delta_logits(ctx, P.Arm("sparse", 1.0), hs, hb)
    assert torch.allclose(sparse[:, br.ids_B], exact[:, br.ids_A])
    rest = torch.ones(sparse.shape[1], dtype=torch.bool)
    rest[br.ids_B] = False
    assert rest.sum() > 0 and float(sparse[:, rest].abs().max()) == 0.0
    pure = P.delta_logits(ctx, P.Arm("bridge", 1.0, br.T), hs, hb)
    assert torch.allclose(pure, ((hs - hb) @ br.T.T) @ ctx.uB.W.T, atol=1e-6) and float(pure[:, rest].abs().min()) > 0.0
    eos = P.delta_logits(ctx, P.Arm("bridge_eos", 1.0, br.T), hs, hb)
    assert torch.allclose(eos[:, br.eos_B], exact[:, br.stop_A], atol=1e-6)
    keep = torch.ones(eos.shape[1], dtype=torch.bool)
    keep[br.eos_B] = False
    assert torch.equal(eos[:, keep], pure[:, keep]) and not torch.allclose(eos[:, br.eos_B], pure[:, br.eos_B])


def test_logit_delta_corr_is_one_for_an_exactly_related_unembedding_and_not_for_the_null():
    """Donor rows set to U_B T_true on the paired tokens: the bridged shift equals the donor's logit difference there."""
    models = P.make_synthetic_models("lib")
    A_spec, A_base, B = models[P.QWEN_IT], models[P.QWEN_BASE], models[P.GEMMA_PT]
    br0 = P.build_bridge(A_spec, B, P.dry_cfg())
    T_true = torch.linalg.qr(torch.randn((32, 32), generator=torch.Generator().manual_seed(1)))[0]
    with torch.no_grad():
        for w in (A_spec, A_base):
            w.lm_head.weight[br0.ids_A] = B.lm_head.weight[br0.ids_B] @ T_true
    ctx = _ctx(models)
    assert ctx.bridge.stats["bridge_val_cos"] > 1 - 1e-6 and ctx.bridge.stats["bridge_val_r2"] > 1 - 1e-6
    assert abs(ctx.bridge.stats["eos_row_cos"] - 1.0) < 1e-6
    r = P.bridge_logit_corr(ctx, [P1.chat_prompt(A_spec, u, True) for u in USERS], None)
    assert r["n_positions"] == 4 and r["n_tokens"] == ctx.bridge.ids_A.numel()
    t, s = r["T_unembed"], r["T_shuffled"]
    assert t["logit_delta_corr"] > 1 - 1e-5 and t["logit_delta_corr_val_tokens"] > 1 - 1e-5 and t["rel_sq_err"] < 1e-6
    assert abs(t["norm_ratio"] - 1.0) < 1e-3 and t["top1_agree"] == 1.0
    assert abs(t["eos_shift_bridged_mean"] - t["eos_shift_exact_mean"]) < 1e-4
    assert s["logit_delta_corr"] < 0.5 and s["rel_sq_err"] > 0.5
    spread = P.bridge_logit_corr(ctx, X.get_calibration_corpus_60_20_20()[:3], 4)
    assert spread["n_positions"] == 12 and spread["T_unembed"]["logit_delta_corr"] > 1 - 1e-5


def test_proxy_fluency_at_alpha_zero_is_the_base_model(ctx):
    texts = X.FLUENCY_EVAL_TEXTS[:3]
    ppl, _, lps = X.compute_fluency_ppl_and_kl(ctx.B, texts)
    p0, k0 = P.proxy_fluency(ctx, P.Arm("bridge", 0.0, ctx.bridge.T), texts, lps)
    assert abs(p0 - ppl) / ppl < 1e-4 and k0 < 1e-6
    p1, k1 = P.proxy_fluency(ctx, P.Arm("bridge", 1.0, ctx.bridge.T), texts, lps)
    assert k1 > 1e-3 and abs(p1 - ppl) / ppl > 1e-3


# ---- Mode 2 ---------------------------------------------------------------------------------------------------------

def _logits(w, text="User: List three colors.\nAssistant: red"):
    ids, mask = P.right_pad(P.encode(w.tokenizer, [text]), 0, w.device)
    return w.model(input_ids=ids).logits[0].detach().clone()


def test_lora_starts_at_zero_and_merges_exactly():
    w = P.make_synthetic_models("lib")[P.GEMMA_PT]
    before, saved = _logits(w), P.backup_weights(w)
    loras = P.attach_lora(w, rank=4, seed=0)
    assert len(loras) == 7 * w.num_layers and all(isinstance(getattr(h, k[2]), P.LoRALinear) for k, h in P.lora_targets(w))
    assert all(m.A.dtype == torch.float32 and m.B.dtype == torch.float32 for m in loras.values())
    assert torch.equal(_logits(w), before)                                # B = 0: no change
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in loras.values():
            m.B.copy_(0.2 * torch.randn(m.B.shape, generator=g))
    with_lora = _logits(w)
    assert float((with_lora - before).abs().max()) > 1e-2
    rel = P.merge_lora(w, loras)
    assert rel > 0 and all(type(getattr(h, k[2])) is torch.nn.Linear for k, h in P.lora_targets(w))
    assert not any("lora" in n.lower() or n.endswith((".A", ".B")) for n, _ in w.model.named_parameters())
    assert torch.allclose(_logits(w), with_lora, atol=1e-5)               # merged weights reproduce the adapter
    P.restore_weights(w, saved)
    assert torch.equal(_logits(w), before)


def _trajectories(ctx, cfg, T):
    hB, hA = _heads(ctx)
    return P.generate_plato_proxy(ctx, P.Arm("bridge", 1.0, T), hB, hA, cfg.traj_tokens, record=True)


def test_recorded_teacher_reproduces_the_proxy_tokens(ctx):
    cfg = P.dry_cfg()
    traj = _trajectories(ctx, cfg, ctx.bridge.T)
    for r in traj:
        z = P.proxy_teacher_logits(ctx.uB, ctx.bridge.T, 1.0, r["hB"], r["dh"])
        assert z.argmax(-1).tolist() == r["step_ids"] and len(r["step_ids"]) == r["n_tokens"] + int(r["hit_eos"])
        z_shuf = P.proxy_teacher_logits(ctx.uB, ctx.bridge.T_shuffled, 1.0, r["hB"], r["dh"])
        assert not torch.allclose(z, z_shuf, atol=1e-3)                   # the shuffled teacher is another teacher


def test_distill_trains_only_the_lora_and_lowers_the_proxy_kl():
    models = P.make_synthetic_models("lib")
    ctx = _ctx(models)
    cfg = dataclasses.replace(P.dry_cfg(), steps=60, lr=3e-3, batch=4)
    traj, prose = _trajectories(ctx, cfg, ctx.bridge.T), P.prose_teacher(ctx.B, X.CALIB_PROSE_60[:4])
    frozen = {n: p.detach().clone() for n, p in ctx.B.model.named_parameters()}
    loras, st = P.distill(ctx.B, ctx.uB, traj, ctx.bridge.T, 1.0, prose, cfg)
    assert st["kl_proxy_last"] < 0.7 * st["kl_proxy_first"] and st["n_teacher_tokens"] == sum(len(r["step_ids"]) for r in traj)
    assert st["n_trainable_params"] == sum(m.A.numel() + m.B.numel() for m in loras.values()) and st["steps"] == 60
    now = dict(ctx.B.model.named_parameters())
    assert all(torch.equal(now[n.replace("_proj.weight", "_proj.base.weight")], p) for n, p in frozen.items())
    assert any(float(m.B.abs().max()) > 0 for m in loras.values())
    with_lora = _logits(ctx.B)
    P.merge_lora(ctx.B, loras)
    assert torch.allclose(_logits(ctx.B), with_lora, atol=1e-5)


def test_compile_prompts_are_unlabeled_and_disjoint_from_eval():
    cfg = P.Cfg()
    gsm = [(f"question {i}?", f"ANSWER{i}") for i in range(80)]
    users = P.compile_users(gsm[:40], cfg)
    assert len(users) == 112 and len(set(users)) == 112
    assert not any("ANSWER" in u for u in users)
    suites = P1.build_suites(gsm[40:])
    assert [len(suites[s]) for s in P.SUITES] == [30, 30, 36, 40]
    assert not {it["user"] for v in suites.values() for it in v} & set(users)
    with pytest.raises(AssertionError):
        P.compile_users(gsm[:10], cfg)                                    # too few questions must not pass silently


# ---- the whole pipeline ---------------------------------------------------------------------------------------------

def _check_run(out_dir, kind):
    s = json.loads((out_dir / "probe6_summary.json").read_text())
    assert s["status"] == "complete" and s["synthetic"] and s["synthetic_kind"] == kind and not s["compile_prompts_have_labels"]
    assert list(s["directions"]) == list(P.DIRECTIONS)
    rows = [json.loads(ln) for ln in (out_dir / "probe6_samples.jsonl").read_text().splitlines()]
    for name, d in s["directions"].items():
        assert set(d["arms"]) == set(P.ARMS)
        b = d["bridge"]
        assert b["n_shared_tokens"] > 100 and -1 <= b["bridge_val_cos"] <= 1 and b["T_shuffled"]["shuffled"]
        for part in ("calib_text", "chat_prompt_end"):
            assert -1 <= d["logit_delta_corr"][part]["T_unembed"]["logit_delta_corr"] <= 1
        assert all(r["top1_agreement"] == 1.0 for r in d["checks"]["logit_parity"].values())
        assert all(r["min_cos"] > 0.9999 for r in d["checks"]["kv_cache_parity"].values())
        assert d["checks"]["identity_alpha0"]["exact_text_match"] == 1.0
        sign = P.DIRECTIONS[name]["sign"]
        assert d["arms"]["plato_proxy_a1.0"]["alpha"] == sign and d["arms"]["plato_proxy_a1.5"]["alpha"] == 1.5 * sign
        assert d["arms"]["plato_proxy_a0.5"]["n_items"]["gsm8k"] == 2 and d["arms"]["plato_proxy_a1.0"]["n_items"]["gsm8k"] == 4
        assert d["arms"]["base_untouched"]["kl_vs_base"] is None and d["arms"]["plato_proxy_a1.0"]["kl_vs_base"] > 0
        for arm in ("plato_proxy_distill_standalone", "shuffled_T_distill_standalone"):
            st = d["arms"][arm]["distill"]
            assert st["steps"] == 6 and st["restore_kl_vs_base"] < 1e-6 and d["arms"][arm]["donor_models_on_gpu_at_eval"] == 0
            assert st["merge_parity"]["kl"] < 1e-6 and d["arms"][arm]["kl_vs_base"] > 0
        assert d["trajectories"]["n"] == 12
        n_full, n_quick = 4 * 4, 4 * 2
        for arm in P.ARMS:
            want = n_quick if arm in ("plato_proxy_a0.5", "plato_proxy_a1.5") else n_full
            assert sum(r["direction"] == name and r["arm"] == arm for r in rows) == want, (name, arm)
    assert s["directions"]["signed_subtraction"]["arms"]["base_untouched"]["reused_from_earlier_direction"]
    ba = json.loads((out_dir / "probe6_8_before_after.json").read_text())
    assert len(ba) == 8 and {x["direction"] for x in ba} == set(list(P.DIRECTIONS)[:2])
    assert all(isinstance(x["before_base_untouched"]["text"], str) and "after_plato_proxy_distill_standalone" in x for x in ba)


def test_dryrun_synthetic(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    _check_run(tmp_path, "lib")


def test_dryrun_synthetic_transformers(tmp_path):
    pytest.importorskip("transformers")
    P.main(["--dryrun-synthetic", "--synthetic-kind", "hf", "--out-dir", str(tmp_path)])
    _check_run(tmp_path, "hf")
