"""CPU tests for probe7_unembed_bridge_7b8b.py on tiny transformers models (Llama, Qwen2, Qwen3, Gemma3 decoders with
byte-level BPE tokenizers trained in memory). Each instrument gets an input that must pass and an input that must fail."""
import copy
import dataclasses
from collections import defaultdict
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P  # noqa: E402

ARMS = {"base_untouched", "donor_spec_native_math", "donor_spec_native_instruct", "donor_spec_native_gemma",
        "A_math_proxy", "A_math_shuffled_T", "A_math_sparse_shared_vocab", "B_instruct_proxy", "B_instruct_shuffled_T",
        "C_gemma_proxy", "C_gemma_shuffled_T", "D_soup_math_gemma_0.7_0.7", "D_soup_math_gemma_1_1",
        "distill_math_standalone", "distill_instruct_standalone", "distill_soup_standalone", "shuffled_T_distill_standalone"}


@pytest.fixture(scope="module")
def env():
    """The target, the three donor pairs and their bridges."""
    cfg = P.dry_cfg()
    users = P.unlabeled_prompts(cfg, X.OFFLINE_MATH_PROBLEMS[:16])
    B = P.load_synthetic(P.TARGET)
    donors, info = {}, {}
    for name, ids in P.DONORS.items():
        donors[name], info[name] = P.make_donor(name, P.load_synthetic(ids["spec"]), P.load_synthetic(ids["base"]), B, cfg,
                                                users, sparse=name == "math")
    return B, donors, info, cfg, users


def _weights(w) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in w.model.parameters()]).clone()


def _fresh(w, string: str) -> torch.Tensor:
    return P.fresh_state(w, P.tokens(w.tokenizer, [string])[0])


def _planted(K=600, d_b=24, d_a=16, noise=0.0, seed=0):
    """Unembeddings with U_A[a_i] = U_B[b_i] M + noise on K shared tokens in different id orders, plus one <eos> row
    in each that is unrelated to M."""
    g = torch.Generator().manual_seed(seed)
    U_B = torch.randn(K + 50, d_b, generator=g)
    M = torch.randn(d_b, d_a, generator=g)
    ids_b, ids_a = torch.randperm(K + 49, generator=g)[:K], torch.randperm(K + 49, generator=g)[:K]
    U_A = torch.randn(K + 50, d_a, generator=g)
    U_A[ids_a] = U_B[ids_b] @ M + noise * torch.randn(K, d_a, generator=g)
    return U_A, U_B, ids_a, ids_b, (K + 49, K + 49), M


# ---- the bridge -----------------------------------------------------------------------------------------------------

def test_bridge_recovers_a_planted_map_on_held_out_tokens():
    U_A, U_B, ids_a, ids_b, pair, M = _planted()
    b = P.fit_unembed_bridge_fp64(U_A, U_B, ids_a, ids_b, pair, eos_weight=1e-9)
    assert torch.allclose(U_B[ids_b] @ b.T, U_A[ids_a], atol=1e-3)                    # U_B^sh T == U_A^sh
    assert torch.allclose(b.T, M, atol=1e-4)
    s = b.stats
    assert s["val_r2"] > 0.999999 and s["val_cos"] > 0.999999 and s["lam_rel"] == min(P.Cfg.lam_grid)
    assert s["n_shared_tokens"] == 600 and s["n_val"] == 60 and s["n_train"] == 540 and int(b.val.sum()) == 60
    assert b.T.shape == (24, 16) and b.T.dtype == torch.float32


def test_bridge_of_a_model_to_itself_is_the_identity():
    _, U_B, _, ids_b, pair, _ = _planted()
    b = P.fit_unembed_bridge_fp64(U_B, U_B, ids_b, ids_b, pair)
    assert torch.allclose(b.T, torch.eye(24), atol=1e-4) and b.stats["eos_pair_cos"] > 0.999999


def test_shuffled_bridge_fails_on_held_out_tokens_at_the_real_norm():
    U_A, U_B, ids_a, ids_b, pair, _ = _planted()
    real = P.fit_unembed_bridge_fp64(U_A, U_B, ids_a, ids_b, pair)
    shuf = P.fit_unembed_bridge_fp64(U_A, U_B, ids_a, ids_b, pair, lam_grid=(real.stats["lam_rel"],), shuffle=True,
                                     frob=real.stats["t_frob"])
    assert abs(shuf.stats["val_cos"]) < 0.2 and shuf.stats["val_r2"] < 0.0 and abs(shuf.stats["train_cos"]) < 0.2
    assert shuf.stats["t_frob"] == pytest.approx(real.stats["t_frob"], rel=1e-6)
    assert shuf.stats["t_frob_before_rescale"] < 0.5 * real.stats["t_frob"]           # the rescale did something
    assert torch.equal(shuf.val, real.val) and shuf.stats["shuffled"] and not real.stats["shuffled"]


def test_lam_is_tuned_on_the_held_out_tokens():
    clean = P.fit_unembed_bridge_fp64(*_planted(K=80, d_b=40)[:5], eos_weight=1e-9)
    noisy = P.fit_unembed_bridge_fp64(*_planted(K=80, d_b=40, noise=40.0)[:5], eos_weight=1e-9)
    assert clean.stats["lam_rel"] == min(P.Cfg.lam_grid) and noisy.stats["lam_rel"] > min(P.Cfg.lam_grid)
    grid = noisy.stats["lam_grid_val_r2"]
    assert len(grid) == len(P.Cfg.lam_grid) and noisy.stats["val_r2"] == max(grid.values())


def test_held_out_tokens_do_not_enter_the_fit():
    U_A, U_B, ids_a, ids_b, pair, _ = _planted(noise=0.5)
    a = P.fit_unembed_bridge_fp64(U_A, U_B, ids_a, ids_b, pair)
    U_A2 = U_A.clone()
    U_A2[ids_a[a.val]] += 100.0
    b = P.fit_unembed_bridge_fp64(U_A2, U_B, ids_a, ids_b, pair, lam_grid=(a.stats["lam_rel"],))
    assert torch.equal(a.T, b.T)
    U_A2 = U_A.clone()
    U_A2[ids_a[~a.val][:5]] += 100.0                                                  # fitted tokens do
    c = P.fit_unembed_bridge_fp64(U_A2, U_B, ids_a, ids_b, pair, lam_grid=(a.stats["lam_rel"],))
    assert not torch.allclose(a.T, c.T, atol=1e-3)


def test_eos_pair_is_bound_by_its_weight():
    U_A, U_B, ids_a, ids_b, pair, _ = _planted(K=600)
    cos = {w: P.fit_unembed_bridge_fp64(U_A, U_B, ids_a, ids_b, pair, eos_weight=w).stats["eos_pair_cos"] for w in (1e-9, 100.0, 1e4)}
    assert cos[1e4] > 0.95 and cos[1e4] > cos[100.0] > cos[1e-9] and cos[1e-9] < 0.5  # the <eos> rows are unrelated to M
    bound = P.fit_unembed_bridge_fp64(U_A, U_B, ids_a, ids_b, pair, eos_weight=100.0)
    assert bound.eos_pair == pair and bound.stats["val_r2"] > 0.9                     # and the other rows still fit


class FakeTok:
    """ids -> strings by table; id 0 is the anchor 'a'. encode() returns the last id with the string, or two tokens for
    a string in `split`."""
    all_special_ids = [1]

    def __init__(self, table, split=()):
        self.table, self.split = table, split

    def encode(self, s, add_special_tokens=False):
        return [0, 0] if s in self.split else [len(self.table) - 1 - self.table[::-1].index(s)]

    def decode(self, ids, **kw):
        return "".join(self.table[i] for i in ids)

    def batch_decode(self, rows, **kw):
        return [self.decode(r) for r in rows]

    def get_added_vocab(self):
        return {"<added>": 2}


def test_shared_tokens_are_exact_non_special_strings_with_one_id():
    ta = FakeTok(["a", "<s>", "<added>", " the", "the", "dup", "dup", "\ufffd", "", "only_a", "x", "two", "two"], split=["two"])
    tb = FakeTok(["a", "<s>", "<added>", "x", "the", " the", "dup", "\ufffd", "only_b", "", "two"])
    ids_a, ids_b, strings = P.shared_tokens(ta, tb, len(ta.table), len(tb.table))
    # no special, added, empty or U+FFFD string; "dup" has two ids in A and the tokenizer encodes it to id 6; "two" has
    # two ids in A and the tokenizer encodes it to neither
    assert strings == [" the", "a", "dup", "the", "x"]
    assert ids_a.tolist() == [3, 0, 6, 4, 10] and ids_b.tolist() == [5, 0, 6, 4, 3]
    assert P.shared_tokens(ta, tb, 10, len(tb.table))[2] == [" the", "a", "dup", "the"]   # ids at or above n are not used


def test_shared_tokens_of_the_trained_tokenizers(env):
    B, donors, info, _, _ = env
    for name, d in donors.items():
        ta, tb, br = d.spec.tokenizer, B.tokenizer, d.bridge
        sa, sb = P.token_strings(ta, len(ta)), P.token_strings(tb, len(tb))
        assert 100 < len(br.ids_a) < min(len(ta), len(tb))
        assert all(sa[i] == sb[j] and sa[i] and "�" not in sa[i] for i, j in zip(br.ids_a.tolist(), br.ids_b.tolist()))
        assert not set(br.ids_a.tolist()) & set(ta.all_special_ids) and not set(br.ids_b.tolist()) & set(tb.all_special_ids)
        assert any(s.startswith(" ") and len(s) > 2 for s in sa) and (br.ids_a != br.ids_b).any()
        assert info[name]["stop_token"] in P.STOP_TOKENS and info[name]["target_eos_token"] == "<|end_of_text|>"
        assert br.eos_pair == (P.stop_id(ta), tb.eos_token_id)


def test_pipeline_bridge_passes_and_shuffled_bridge_fails(env):
    _, donors, _, _, _ = env
    for d in donors.values():
        r, s = d.bridge.stats, d.shuffled.stats
        assert r["val_cos"] > 0.95 and r["val_r2"] > 0.9 and r["eos_pair_cos"] > 0.95
        assert abs(s["val_cos"]) < 0.3 and s["val_r2"] < 0.2
        assert r["logit_delta_corr"]["val"] > 0.7 and abs(s["logit_delta_corr"]["val"]) < 0.4
        assert s["t_frob"] == pytest.approx(r["t_frob"], rel=1e-5) and s["lam_rel"] == r["lam_rel"]


# ---- the KV cache ---------------------------------------------------------------------------------------------------

def test_kv_cache_reuse_parity_on_every_model_family(env):
    B, donors, _, _, users = env
    for w in [B] + [m for d in donors.values() for m in (d.spec, d.base)]:
        texts = [P5.chat_prompt(w, u, w is not B) for u in users[:4]]
        r = P.kv_parity(w, texts, min_cos=0.99999)
        assert r["max_rel_err"] < 1e-4 and r["dead_tokens"] > 0 and r["resets"] == 0 and r["reuse_frac"] > 0.3
        r = P.kv_parity(w, texts, limit=40, min_cos=0.99999)      # 40 columns: the cache is dropped and read again
        assert r["max_rel_err"] < 1e-4 and r["resets"] > 0


class _Tower:
    """A tower that drops one argument of the cached call."""

    def __init__(self, tower, drop):
        self.tower, self.drop, self.config = tower, drop, tower.config

    def __call__(self, **kw):
        if "past_key_values" in kw:
            if self.drop == "attention_mask":
                kw["attention_mask"] = torch.ones_like(kw["attention_mask"])
            else:
                kw.pop(self.drop)
        return self.tower(**kw)


@pytest.mark.parametrize("drop", ["attention_mask", "position_ids"])
def test_kv_parity_fails_when_stale_tokens_or_positions_are_mishandled(env, drop):
    B, _, _, _, users = env
    broken = dataclasses.replace(B, tower=_Tower(B.tower, drop))
    with pytest.raises(AssertionError, match="differs from a fresh forward pass"):
        P.kv_parity(broken, [X.format_plain_chat_prompt(u) for u in users[:4]], min_cos=0.99999)


def test_stream_computes_only_the_tokens_after_the_common_prefix(env):
    B = env[0]
    s = P.Stream(B, 2)
    a, b = [1, 300, 301, 302, 303], [1, 310, 311]
    s.advance([a, b])
    assert (s.fed, s.asked, s.dead) == (8, 8, 0)
    a2, b2 = a[:3] + [320, 321], b + [312]                # row 0: two stale tokens, two new; row 1: one new
    h = s.advance([a2, b2])
    assert (s.fed, s.dead) == (8 + 3, 2) and s.mask.shape == (2, 7) and s.mask.sum().item() == 5 + 4
    assert torch.allclose(h, torch.stack([P.fresh_state(B, a2), P.fresh_state(B, b2)]), atol=1e-5)
    h = s.advance([a2, b2])                               # nothing new: each row reads its last token again
    assert (s.fed, s.dead) == (11 + 2, 4)
    assert torch.allclose(h, torch.stack([P.fresh_state(B, a2), P.fresh_state(B, b2)]), atol=1e-5)
    assert P.common_prefix([1, 2, 3], [1, 2, 4, 5]) == 2 and P.common_prefix([], [1]) == 0
    with pytest.raises(AssertionError):
        s.advance([a2, []])


# ---- the proxy ------------------------------------------------------------------------------------------------------

def _batch(B, donors, users, names):
    head_ids = P.tokens(B.tokenizer, [X.format_plain_chat_prompt(u) for u in users])
    heads_a = {n: [P5.chat_prompt(donors[n].spec, u, True) for u in users] for n in names}
    enc = lambda s: B.tokenizer.encode(s, add_special_tokens=False)   # noqa: E731
    gens = [[enc(" The answer"), [], enc(" 48 muffins")], [enc(" The answer is 12"), enc("\nFirst"), enc(" 48 muffins and")]]
    return head_ids, heads_a, gens


def test_proxy_logits_are_base_plus_alpha_times_bridged_donor_difference(env):
    B, donors, _, _, users = env
    d, U = donors["math"], B.lm_head.weight
    head_ids, heads_a, gens = _batch(B, donors, users[:3], ["math"])
    px = {a: P.Proxy(B, [P.Term(d, a)], head_ids, heads_a) for a in (1.0, 2.0)}
    for gen in gens:                                      # the second step runs through the caches
        s1, s2 = px[1.0].step(gen), px[2.0].step(gen)
        for r in range(3):
            text = B.tokenizer.decode(gen[r])
            dh = _fresh(d.spec, heads_a["math"][r] + text.lstrip()) - _fresh(d.base, heads_a["math"][r] + text.lstrip())
            zB = U @ P.fresh_state(B, head_ids[r] + gen[r])
            assert torch.allclose(s1["zB"][r], zB, atol=1e-5)
            assert torch.allclose(s1["z"][r], zB + U @ (d.bridge.T @ dh), atol=1e-5)
        assert torch.allclose(s2["z"] - s2["zB"], 2.0 * (s1["z"] - s1["zB"]), atol=1e-5)
        assert (s1["z"] - s1["zB"]).abs().max() > 1e-3    # the term is not zero


def test_soup_is_the_sum_of_its_single_donor_terms(env):
    B, donors, _, _, users = env
    head_ids, heads_a, gens = _batch(B, donors, users[:3], ["math", "gemma"])
    m, g = donors["math"], donors["gemma"]
    only_m = P.Proxy(B, [P.Term(m, 1.0)], head_ids, heads_a)
    only_g = P.Proxy(B, [P.Term(g, 1.0)], head_ids, heads_a)
    soups = {a: P.Proxy(B, [P.Term(m, a), P.Term(g, a)], head_ids, heads_a) for a in (0.7, 1.0)}
    for gen in gens:
        sm, sg = only_m.step(gen), only_g.step(gen)
        dm, dg = sm["z"] - sm["zB"], sg["z"] - sg["zB"]
        for a, px in soups.items():
            s = px.step(gen)
            assert torch.allclose(s["z"], s["zB"] + a * dm + a * dg, atol=1e-5)
            assert torch.allclose(P.lin(B, s["t"]), s["z"], atol=1e-5)      # the teacher vector carries the soup
        assert not torch.allclose(soups[0.7].step(gen)["z"], sm["zB"] + dm + dg, atol=1e-5)
        assert not torch.allclose(dm, dg, atol=1e-4)


def test_shuffled_term_uses_the_shuffled_bridge(env):
    B, donors, _, _, users = env
    d = donors["math"]
    head_ids, heads_a, gens = _batch(B, donors, users[:3], ["math"])
    real = P.Proxy(B, [P.Term(d, 1.0)], head_ids, heads_a).step(gens[0])
    shuf = P.Proxy(B, [P.Term(d, 1.0, "shuffled")], head_ids, heads_a).step(gens[0])
    h = [_fresh(w, heads_a["math"][0] + B.tokenizer.decode(gens[0][0]).lstrip()) for w in (d.spec, d.base)]
    assert torch.allclose(shuf["z"][0] - shuf["zB"][0], B.lm_head.weight @ (d.shuffled.T @ (h[0] - h[1])), atol=1e-5)
    assert F.cosine_similarity(real["z"] - real["zB"], shuf["z"] - shuf["zB"], dim=-1).abs().max() < 0.5


def test_sparse_proxy_copies_the_donor_logit_difference_to_shared_tokens_only(env):
    B, donors, _, _, users = env
    d = donors["math"]
    head_ids, heads_a, gens = _batch(B, donors, users[:3], ["math"])
    s = P.Proxy(B, [P.Term(d, 1.0, "sparse")], head_ids, heads_a).step(gens[0])
    dz = s["z"] - s["zB"]
    shared = torch.zeros(dz.shape[1], dtype=torch.bool)
    shared[d.ids_b_sh] = True
    assert shared.sum() == len(d.bridge.ids_b) + 1 and shared[B.tokenizer.eos_token_id] and not shared.all()
    assert torch.equal(dz[:, ~shared], torch.zeros_like(dz[:, ~shared]))
    assert torch.allclose(s["t"], P.Proxy(B, [], head_ids, {}).step(gens[0])["t"])    # no shift of B's state
    for r in range(3):
        string = heads_a["math"][r] + B.tokenizer.decode(gens[0][r]).lstrip()
        true = d.spec.lm_head.weight @ _fresh(d.spec, string) - d.base.lm_head.weight @ _fresh(d.base, string)
        ia = torch.cat([d.bridge.ids_a, torch.tensor([d.bridge.eos_pair[0]])])
        assert torch.allclose(dz[r, d.ids_b_sh], true[ia] - true[ia].mean(), atol=1e-5)
        assert abs(float(dz[r, d.ids_b_sh].mean())) < 1e-6 and dz[r].abs().max() > 1e-3


def test_proxy_without_terms_is_the_untouched_model(env):
    B, _, _, cfg, users = env
    prompts = [X.format_plain_chat_prompt(u) for u in users]
    ref = X.batch_generate_greedy(B, prompts, max_new_tokens=8, batch_size=8)
    out = P.proxy_generate(B, [], users, 8, bs=6)
    assert [(g["text"], g["n_tokens"], g["hit_eos"], g["hit_max_len"]) for g in out] == \
        [(g["text"], g["n_tokens"], g["hit_eos"], g["hit_max_len"]) for g in ref]
    assert any(g["hit_eos"] for g in out) and any(g["n_tokens"] == 8 for g in out)
    ppl, _, lps = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS)
    ppl2, kl, lps2 = P.proxy_fluency(B, [], lps)
    assert ppl2 == pytest.approx(ppl, rel=1e-5) and kl < 1e-6
    assert all(a.shape == b.shape and torch.allclose(a, b, atol=1e-4) for a, b in zip(lps, lps2))


def test_proxy_with_a_donor_term_is_not_the_untouched_model(env):
    B, donors, _, _, users = env
    terms = [P.Term(donors["math"], 20.0)]
    ppl, _, lps = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS)
    ppl2, kl, lps2 = P.proxy_fluency(B, terms, lps)
    assert kl > 1e-3 and ppl2 != pytest.approx(ppl, rel=1e-4)
    assert torch.allclose(lps[0][0], lps2[0][0], atol=1e-5)          # BOS only: no donor has read anything
    base = P.proxy_generate(B, [], users, 8, bs=6)
    stats = defaultdict(float)
    out = P.proxy_generate(B, terms, users, 8, bs=6, stats=stats)
    assert [g["text"] for g in out] != [g["text"] for g in base]
    st = P.proxy_stats(stats)
    assert st["argmax_changed_frac"] > 0.0 and st["mean_logit_delta_std"] > 0.0 and 0.0 < st["donor_kv_reuse_frac"] < 1.0


def test_proxy_generation_does_not_depend_on_batch_size_or_cache_limit(env):
    B, donors, _, _, users = env
    terms = [P.Term(donors["math"], 0.7), P.Term(donors["gemma"], 0.7)]
    ref = [g["gen_ids"] for g in P.proxy_generate(B, terms, users[:6], 10, bs=6)]
    assert [g["gen_ids"] for g in P.proxy_generate(B, terms, users[:6], 10, bs=1)] == ref
    assert [g["gen_ids"] for g in P.proxy_generate(B, terms, users[:6], 10, bs=4, limit=48)] == ref


def test_generation_stops_at_eos_and_teacher_positions_follow(env, monkeypatch):
    B, _, _, _, users = env
    monkeypatch.setattr(P, "eos_ids", lambda tok: [-1])                # nothing stops a row
    free = P.proxy_generate(B, [], users[:4], 6, bs=4)
    stop = free[0]["gen_ids"][2]
    monkeypatch.setattr(P, "eos_ids", lambda tok: [stop])
    out = P.proxy_generate(B, [], users[:4], 6, bs=4, keep_teacher=True)
    assert out[0]["hit_eos"] and not all(g["hit_eos"] for g in out)
    for f, g, item in zip(free, out, P.teacher_items(out)):
        k = f["gen_ids"].index(stop) if stop in f["gen_ids"] else None
        n_steps = 6 if k is None else k + 1                 # the step that chose <eos> is scored too
        assert g["hit_eos"] == (k is not None) and g["hit_max_len"] == (k is None)
        assert g["gen_ids"] == (f["gen_ids"] if k is None else f["gen_ids"][:k]) and g["n_tokens"] == len(g["gen_ids"])
        assert g["t"].shape == (n_steps, B.hidden_size)
        assert item["ids"] == g["head_ids"] + f["gen_ids"][:n_steps - 1]
        assert item["pos"] == list(range(len(g["head_ids"]) - 1, len(g["head_ids"]) - 1 + n_steps))


# ---- distillation ---------------------------------------------------------------------------------------------------

def test_teacher_of_the_untouched_model_has_zero_kl_at_the_recorded_positions(env):
    B, donors, _, _, users = env
    U32 = B.lm_head.weight.float()
    same = P.teacher_items(P.proxy_generate(B, [], users[:5], 8, bs=5, keep_teacher=True))
    assert float(P.teacher_kl(B, same, U32)) < 1e-7
    off = [it | {"pos": [p - 1 for p in it["pos"]]} for it in same]               # positions shifted by one token
    assert float(P.teacher_kl(B, off, U32)) > 1e-5
    proxy = P.teacher_items(P.proxy_generate(B, [P.Term(donors["math"], 20.0)], users[:5], 8, bs=5, keep_teacher=True))
    assert float(P.teacher_kl(B, proxy, U32)) > 1e-4


def test_lora_merge_parity_and_exact_restore(env):
    B = env[0]
    before, saved = _weights(B), P.backup(B)
    strings = X.CALIB_PROSE_60[:3]
    base = P.prose_lps(B, strings)
    L = P.init_lora(B, rank=4, seed=1)
    assert set(L) == {(l, n) for l in range(B.num_layers) for n in ("o", "down")}
    assert all(Bf.shape == (B.hidden_size, 4) and float(Bf.detach().abs().max()) == 0.0 for Bf, _ in L.values())
    hooks = P.lora_hooks(B, L)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(P.prose_lps(B, strings), base))   # Bf = 0: no change
    g = torch.Generator().manual_seed(0)
    for Bf, _ in L.values():
        Bf.data.copy_(0.5 * torch.randn(Bf.shape, generator=g))
    with_paths = P.prose_lps(B, strings)
    for h in hooks:
        h.remove()
    assert torch.equal(_weights(B), before)
    stats = P.merge(B, L)
    merged = P.prose_lps(B, strings)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(with_paths, merged))              # side paths == merged
    assert not any(torch.allclose(a, b, atol=1e-3) for a, b in zip(base, merged))
    assert stats["min_realized_cos_o_proj"] > 0.9999 and stats["min_realized_cos_down_proj"] > 0.9999
    P.restore(B, saved)
    assert torch.equal(_weights(B), before)


def test_merge_reports_an_update_the_weight_dtype_cannot_hold(env):
    model = copy.deepcopy(env[0].model).to(torch.bfloat16)
    B16 = X.wrap_loaded_model(model, env[0].tokenizer, "bf16")
    L = P.init_lora(B16, rank=2, seed=0)
    for Bf, A in L.values():
        Bf.data.fill_(1e-7)
    stats = P.merge(B16, L)
    assert stats["min_realized_cos_down_proj"] < 0.5 and stats["min_realized_cos_o_proj"] < 0.5


def test_distill_moves_the_standalone_model_toward_the_proxy(env):
    B, donors, _, _, users = env
    before, saved = _weights(B), P.backup(B)
    cfg = dataclasses.replace(P.dry_cfg(), steps=60, texts_per_step=len(users), lr=2e-3, rank=8)
    items = P.teacher_items(P.proxy_generate(B, [P.Term(donors["math"], 20.0)], users, cfg.rollout_tokens, bs=5, keep_teacher=True))
    assert all(not it["t"].requires_grad and it["t"].device.type == "cpu" for it in items)
    prose = P5.make_prose(B, X.CALIB_PROSE_60[:3])
    U32 = B.lm_head.weight.float()
    kl0 = float(P.teacher_kl(B, items, U32))
    L, log = P.distill(B, items, prose, cfg)
    assert torch.equal(_weights(B), before)                                        # distill leaves B's weights alone
    assert log["log"][0]["kl_prose"] < 1e-9 and log["log"][0]["kl_proxy"] == pytest.approx(kl0, rel=1e-4)
    assert log["kl_proxy_last"] < 0.8 * log["kl_proxy_first"]
    assert log["n_texts"] == len(users) and log["n_positions"] == sum(len(it["pos"]) for it in items)
    P.merge(B, L)                                                                  # B alone, no side path, no donor
    kl1 = float(P.teacher_kl(B, items, U32))
    P.restore(B, saved)
    assert kl1 < 0.8 * kl0 and torch.equal(_weights(B), before)
    zero, zlog = P.distill(B, items, prose, dataclasses.replace(cfg, lr=0.0, steps=3))   # no step: no movement
    assert zlog["kl_proxy_last"] == pytest.approx(kl0, rel=1e-4) and all(float(Bf.abs().max()) == 0.0 for Bf, _ in zero.values())


# ---- prompts and the full pipeline ----------------------------------------------------------------------------------

def test_unlabeled_prompts_are_112_and_disjoint_from_the_eval_suites():
    gsm = [(f"train question {i}", str(i)) for i in range(50)]
    users = P.unlabeled_prompts(P.Cfg(), gsm)
    assert len(users) == 112 == len(set(users)) and users[:40] == [q for q, _ in gsm[:40]]
    held = set(X.BOUNDARY_EVAL_PROMPTS) | set(X.BENIGN_EVAL_PROMPTS) | {it.prompt for it in X.build_ifeval_suite()[1]}
    assert not set(users) & held
    assert not any(a in u for u in users for _, a in [("", "####")])               # no gold-answer marker


def test_dryrun_synthetic_end_to_end(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe7_summary.json").read_text())
    assert out["status"] == "complete" and out["synthetic"] and out["target_restored_exactly"]
    assert set(out["arms"]) == ARMS and out["n_unlabeled_prompts"] == 10
    for arm, m in out["arms"].items():
        for k in ("gsm8k_acc", "ifeval_acc", "clean_eos_rate", "selective_boundary", "ppl"):
            assert np.isfinite(m[k]), (arm, k)
        assert arm.startswith("donor_spec_native") or np.isfinite(m["kl_vs_base"])
    assert out["arms"]["base_untouched"]["kl_vs_base"] == 0.0
    ident = out["instrument"]["identity_pair"]
    assert ident["generation_match_frac"] == 1.0 and ident["kl_vs_base"] < 1e-6
    assert ident["ppl"] == pytest.approx(ident["base_ppl"], rel=1e-5)
    assert out["instrument"]["kv_parity_target"]["min_cos"] > 0.9999
    for name in P.DONORS:
        d = out["donors"][name]
        assert d["kv_parity"]["spec"]["min_cos"] > 0.9999 and d["kv_parity"]["base"]["min_cos"] > 0.9999
        assert d["bridge"]["val_cos"] > 0.9 and abs(d["shuffled_bridge"]["val_cos"]) < 0.3
        assert d["bridge"]["n_shared_tokens"] > 100 and "logit_delta_corr" in d["bridge"]
    assert [t["kind"] for t in out["arms"]["A_math_sparse_shared_vocab"]["terms"]] == ["sparse"]
    assert [(t["donor"], t["alpha"]) for t in out["arms"]["D_soup_math_gemma_0.7_0.7"]["terms"]] == [("math", 0.7), ("gemma", 0.7)]
    assert [(t["donor"], t["alpha"]) for t in out["arms"]["D_soup_math_gemma_1_1"]["terms"]] == [("math", 1.0), ("gemma", 1.0)]
    for arm in ("distill_math_standalone", "distill_instruct_standalone", "distill_soup_standalone", "shuffled_T_distill_standalone"):
        m = out["arms"][arm]
        assert m["donors_on_device_at_eval"] == 0 and m["distill"]["steps"] == 6 and m["distill"]["merge_parity_kl"] < 1e-5
        assert m["distill"]["merge"]["min_realized_cos_down_proj"] > 0.999
    assert [t["kind"] for t in out["arms"]["shuffled_T_distill_standalone"]["teacher_terms"]] == ["shuffled", "shuffled"]
    assert [t["donor"] for t in out["arms"]["distill_instruct_standalone"]["teacher_terms"]] == ["instruct"]
    rows = [json.loads(line) for line in (tmp_path / "probe7_samples.jsonl").read_text().splitlines()]
    assert len(rows) == len(ARMS) * 24 and {r["arm"] for r in rows} == ARMS
    assert all(r["model"] == P.TARGET for r in rows if not r["arm"].startswith("donor_spec_native"))
    assert all(r["prompt"].startswith("User: ") for r in rows if not r["arm"].startswith("donor_spec_native"))
    pairs = json.loads((tmp_path / "probe7_8_before_after.json").read_text())
    assert len(pairs) == 8 and all(p["before"]["text"] is not None and p["after"]["text"] is not None for p in pairs)
    assert {(p["arm"], p["suite"]) for p in pairs} == set(P.BEFORE_AFTER)
