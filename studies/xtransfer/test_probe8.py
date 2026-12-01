"""CPU tests for probe8_hybrid_unembed_bridge.py on probe 7's tiny transformers models (Llama, Qwen3, Gemma3 decoders
with byte-level BPE tokenizers trained in memory). Each instrument gets an input that must pass and one that must fail."""
import copy
import dataclasses
import json
import os
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P7  # noqa: E402
import probe8_hybrid_unembed_bridge as P  # noqa: E402

REFERENCE = {   # one correct solution per held-out coding problem; used only here, to check the asserts
    "is_palindrome": "def is_palindrome(s):\n    return s == s[::-1]",
    "factorial": "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r",
    "fibonacci": "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "reverse_words": "def reverse_words(s):\n    return ' '.join(s.split()[::-1])",
    "count_vowels": "def count_vowels(s):\n    return sum(c in 'aeiouAEIOU' for c in s)",
    "is_prime": "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True",
    "gcd": "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
    "flatten": "def flatten(nested):\n    return [x for sub in nested for x in sub]",
    "remove_duplicates": "def remove_duplicates(items):\n    out = []\n    for x in items:\n        if x not in out:\n            out.append(x)\n    return out",
    "second_largest": "def second_largest(nums):\n    return sorted(set(nums))[-2]",
    "is_anagram": "def is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())",
    "sum_of_digits": "def sum_of_digits(n):\n    return sum(int(c) for c in str(n))",
    "merge_sorted": "def merge_sorted(a, b):\n    return sorted(a + b)",
    "char_frequency": "def char_frequency(s):\n    out = {}\n    for c in s:\n        out[c] = out.get(c, 0) + 1\n    return out",
    "fizzbuzz": "def fizzbuzz(n):\n    out = []\n    for i in range(1, n + 1):\n        out.append('FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else str(i))\n    return out",
    "binary_search": "def binary_search(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "celsius_to_fahrenheit": "def celsius_to_fahrenheit(c):\n    return c * 9 / 5 + 32",
    "longest_word": "def longest_word(sentence):\n    return max(sentence.split(' '), key=len)",
    "running_sum": "def running_sum(nums):\n    out, t = [], 0\n    for x in nums:\n        t += x\n        out.append(t)\n    return out",
    "is_leap_year": "def is_leap_year(year):\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
    "capitalize_words": "def capitalize_words(s):\n    return ' '.join(w[:1].upper() + w[1:] for w in s.split(' '))",
    "common_elements": "def common_elements(a, b):\n    return sorted(set(a) & set(b))",
    "rotate_left": "def rotate_left(nums, k):\n    k %= len(nums)\n    return nums[k:] + nums[:k]",
    "word_count": "def word_count(s):\n    out = {}\n    for w in s.lower().split():\n        out[w] = out.get(w, 0) + 1\n    return out",
    "to_binary": "def to_binary(n):\n    return bin(n)[2:]",
    "chunk_list": "def chunk_list(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]",
    "is_balanced": "def is_balanced(s):\n    pairs, stack = {')': '(', ']': '[', '}': '{'}, []\n    for c in s:\n        if c in '([{':\n            stack.append(c)\n        elif c in pairs:\n            if not stack or stack.pop() != pairs[c]:\n                return False\n    return not stack",
    "transpose": "def transpose(matrix):\n    return [list(r) for r in zip(*matrix)]",
    "dot_product": "def dot_product(a, b):\n    return sum(x * y for x, y in zip(a, b))",
    "median": "def median(nums):\n    s = sorted(nums)\n    n = len(s)\n    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2",
}
ONE_DONOR_ARMS = {"base_untouched", "donor_spec_native_qwen", "shuffled_T_proxy", "sparse_shared_only_proxy", "pure_ridge_proxy",
                  "hybrid_exact_proxy_a1.0", "hybrid_exact_proxy_a0.7", "hybrid_beta0.5_proxy", "hybrid_distill_standalone",
                  "shuffled_T_distill_standalone"}
SOUP_ARMS = {"base_untouched", "donor_spec_native_qwen", "donor_spec_native_gemma", "shuffled_T_proxy", "sparse_shared_only_proxy",
             "pure_ridge_proxy", "hybrid_exact_proxy_a0.6", "hybrid_distill_standalone", "shuffled_T_distill_standalone"}


@pytest.fixture(scope="module")
def env():
    """The Llama-role target, the Qwen3 and Gemma3 donor pairs, their bridges and the compile prompts."""
    cfg = P.dry_cfg()
    users = P.compile_users(cfg, X.OFFLINE_MATH_PROBLEMS[:16])
    B = P7.load_synthetic(P.LLAMA)
    donors = {n: P.make_donor(n, P7.load_synthetic(ids["spec"]), P7.load_synthetic(ids["base"]), B, cfg)[0] for n, ids in P.DONORS.items()}
    return B, donors, cfg, users


def _states(B, d, users, n=6):
    heads = [P5.chat_prompt(d.spec, u, True) for _, u in users[:n]]
    return P7.last_token_states(d.spec, heads, 8, 96), P7.last_token_states(d.base, heads, 8, 96)


def _planted(V_b=300, K=120, d_b=24, d_a=16, seed=0):
    """A target unembedding U_B, a donor whose rows of the K shared tokens are U_B[ids_b] M exactly and whose tuned
    and base unembeddings are equal, and a bridge T = M. The ridge shift then equals the exact shift on shared tokens."""
    g = torch.Generator().manual_seed(seed)
    U_B, M = torch.randn(V_b, d_b, generator=g), torch.randn(d_b, d_a, generator=g)
    ids_b = torch.randperm(V_b - 1, generator=g)[:K]
    ids_b_sh = torch.cat([ids_b, torch.tensor([V_b - 1])])
    U_sh = U_B[ids_b_sh] @ M
    B = types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=U_B))
    br = types.SimpleNamespace(T=M, val=torch.zeros(K, dtype=torch.bool))
    shuf = types.SimpleNamespace(T=torch.randn(d_b, d_a, generator=g) * M.norm() / (d_b * d_a) ** 0.5, val=br.val)
    d = P7.Donor("planted", None, None, br, shuf, U_sh, U_sh.clone(), ids_b_sh)
    hs, hb = torch.randn(5, d_a, generator=g), torch.randn(5, d_a, generator=g)
    return B, d, hs, hb


def _unshared(d, V):
    m = torch.ones(V, dtype=torch.bool)
    m[d.ids_b_sh] = False
    return m


# ---- the hybrid logit shift -----------------------------------------------------------------------------------------

def test_hybrid_shared_coordinates_are_the_exact_donor_delta_and_unshared_are_the_centred_ridge(env):
    B, donors, _, users = env
    for d in donors.values():
        hs, hb = _states(B, d, users)
        ridge = P.term_delta(B, P.Term(d, 1.0, "ridge"), hs, hb)
        hyb = P.term_delta(B, P.Term(d, 1.0, "hybrid"), hs, hb)
        ids_b, eos_b, stop_a = d.ids_b_sh[:-1], int(d.ids_b_sh[-1]), d.bridge.eos_pair[0]
        # the donor's own logits, from full forward passes of the two donor models
        heads = [P5.chat_prompt(d.spec, u, True) for _, u in users[:6]]
        z = []
        for w in (d.spec, d.base):
            rows = [w.model(input_ids=torch.tensor([ids])).logits[0, -1].float() for ids in P7.tokens(w.tokenizer, heads)]
            z.append(torch.stack(rows).detach())
        dz_A = z[0] - z[1]
        centred = dz_A - dz_A[:, d.bridge.ids_a].mean(-1, keepdim=True)
        assert torch.allclose(hyb[:, ids_b], centred[:, d.bridge.ids_a], atol=1e-5)          # exact on every shared token
        assert torch.allclose(hyb[:, eos_b], centred[:, stop_a], atol=1e-5)                  # <eos> <- the donor's stop token
        assert torch.equal(hyb[:, d.ids_b_sh], P.exact_delta(d, hs, hb))                     # bit-for-bit the fp32 exact part
        assert hyb[:, ids_b].mean(-1).abs().max() < 1e-6                                     # both parts have mean 0 over
        un = _unshared(d, hyb.shape[1])                                                      # the shared tokens
        assert un.sum() > 20
        assert torch.equal(hyb[:, un], (ridge - ridge[:, ids_b].mean(-1, keepdim=True))[:, un])
        assert not torch.allclose(hyb[:, ids_b], ridge[:, ids_b], atol=1e-3)                 # and it is not the ridge shift


def test_hybrid_is_continuous_at_the_shared_boundary_when_the_bridge_is_exact():
    B, d, hs, hb = _planted()
    ridge = P.term_delta(B, P.Term(d, 1.0, "ridge"), hs, hb)
    hyb = P.term_delta(B, P.Term(d, 1.0, "hybrid"), hs, hb)
    centred = ridge - ridge[:, d.ids_b_sh[:-1]].mean(-1, keepdim=True)
    assert torch.allclose(hyb, centred, atol=1e-4)                       # no step between shared and unshared tokens
    r = P.hybrid_readout(B, d, hs, hb)
    assert r["T_unembed"]["corr"] > 0.99999 and abs(r["T_unembed"]["ls_gain"] - 1) < 1e-4 and abs(r["T_unembed"]["std_ratio"] - 1) < 1e-4
    assert r["T_unembed"]["rel_sq_err"] < 1e-8
    # a bridge that does not fit: the readout reports the mismatch at the boundary
    assert abs(r["T_shuffled"]["corr"]) < 0.5 and r["T_shuffled"]["rel_sq_err"] > 0.5
    shuf = P.term_delta(B, P.Term(d, 1.0, "shuffled"), hs, hb)
    assert not torch.allclose(P.hybrid_delta(shuf, P.exact_delta(d, hs, hb), d.ids_b_sh), shuf - shuf[:, d.ids_b_sh[:-1]].mean(-1, keepdim=True), atol=0.1)


def test_hybrid_removes_a_constant_logit_offset_and_an_uncentred_overwrite_does_not():
    B, d, hs, hb = _planted()
    zB = P7.lin(B, torch.randn(5, 24, generator=torch.Generator().manual_seed(3)))
    ridge = P.term_delta(B, P.Term(d, 1.0, "ridge"), hs, hb)
    raw = P.exact_delta(d, hs, hb, centre=False)
    centre = lambda e: e - e[:, :-1].mean(-1, keepdim=True)   # noqa: E731
    ref = F.log_softmax(zB + P.hybrid_delta(ridge, centre(raw), d.ids_b_sh), dim=-1)
    got = F.log_softmax(zB + P.hybrid_delta(ridge + 3.0, centre(raw - 7.0), d.ids_b_sh), dim=-1)
    assert torch.allclose(ref, got, atol=1e-4)
    naive = ridge.clone()
    naive[:, d.ids_b_sh] = raw - 7.0                                      # the exact part written in without centring
    assert (F.log_softmax(zB + naive, dim=-1) - ref).abs().max() > 1.0


def test_beta_blends_the_shared_coordinates_between_exact_and_ridge(env):
    B, donors, _, users = env
    d = donors["qwen"]
    hs, hb = _states(B, d, users)
    ridge = P.term_delta(B, P.Term(d, 1.0, "ridge"), hs, hb)
    centred = ridge - ridge[:, d.ids_b_sh[:-1]].mean(-1, keepdim=True)
    full, half, none = (P.term_delta(B, P.Term(d, 1.0, "hybrid", b), hs, hb) for b in (1.0, 0.5, 0.0))
    assert torch.allclose(half[:, d.ids_b_sh], 0.5 * full[:, d.ids_b_sh] + 0.5 * centred[:, d.ids_b_sh], atol=1e-6)
    un = _unshared(d, ridge.shape[1])
    assert torch.equal(half[:, un], full[:, un]) and torch.allclose(none, centred, atol=1e-6)
    assert not torch.allclose(half[:, d.ids_b_sh], full[:, d.ids_b_sh], atol=1e-3)


def test_sparse_is_exact_on_shared_tokens_and_zero_elsewhere(env):
    B, donors, _, users = env
    d = donors["gemma"]
    hs, hb = _states(B, d, users)
    sp = P.term_delta(B, P.Term(d, 1.0, "sparse"), hs, hb)
    un = _unshared(d, sp.shape[1])
    assert torch.equal(sp[:, d.ids_b_sh], P.exact_delta(d, hs, hb)) and float(sp[:, un].abs().max()) == 0.0
    assert float(P.term_delta(B, P.Term(d, 1.0, "hybrid"), hs, hb)[:, un].abs().max()) > 0.0       # hybrid fills them


def test_exact_delta_chunks_agree_and_the_shuffled_bridge_fails_the_readout(env):
    B, donors, _, users = env
    for d in donors.values():
        hs, hb = _states(B, d, users)
        assert torch.allclose(P.exact_delta(d, hs, hb, chunk=7), P.exact_delta(d, hs, hb), atol=1e-6)
        r = P.hybrid_readout(B, d, hs, hb)
        assert r["T_unembed"]["corr"] > 0.7 and r["T_unembed"]["corr_val_tokens"] > 0.7 and 0.8 < r["T_unembed"]["ls_gain"] < 1.2
        assert abs(r["T_shuffled"]["corr"]) < 0.4 and abs(r["T_shuffled"]["ls_gain"]) < 0.4
        assert d.U_spec_sh.shape[0] == d.ids_b_sh.numel() == r["n_shared_tokens"] + 1


def test_proxy_logits_adds_alpha_times_each_term(env):
    B, donors, _, users = env
    h = {n: _states(B, d, users) for n, d in donors.items()}
    hB = P7.last_token_states(B, [X.format_plain_chat_prompt(u) for _, u in users[:6]], 8, 96)
    z, zB = P.proxy_logits(B, [P.Term(donors["qwen"], 0.6), P.Term(donors["gemma"], 0.6, "ridge")], hB, h)
    want = zB + 0.6 * P.term_delta(B, P.Term(donors["qwen"], 1.0), *h["qwen"]) + 0.6 * P.term_delta(B, P.Term(donors["gemma"], 1.0, "ridge"), *h["gemma"])
    assert torch.allclose(z, want, atol=1e-6) and torch.equal(P.proxy_logits(B, [], hB, h)[0], zB)
    assert not torch.allclose(z, zB, atol=1e-4)


def test_proxy_arm_lists():
    one = P.proxy_arms({"qwen": "D"}, {"qwen": 1.0}, P.Cfg())
    assert set(one) == ONE_DONOR_ARMS - {"base_untouched", "donor_spec_native_qwen", "hybrid_distill_standalone", "shuffled_T_distill_standalone"}
    assert [(t.alpha, t.kind, t.beta) for t in one["hybrid_exact_proxy_a0.7"]] == [(0.7, "hybrid", 1.0)]
    assert [(t.alpha, t.kind, t.beta) for t in one["hybrid_beta0.5_proxy"]] == [(1.0, "hybrid", 0.5)]
    soup = P.proxy_arms({"qwen": "Q", "gemma": "G"}, {"qwen": 0.6, "gemma": 0.6}, P.Cfg())
    assert set(soup) == {"shuffled_T_proxy", "sparse_shared_only_proxy", "pure_ridge_proxy", "hybrid_exact_proxy_a0.6"}
    assert [(t.donor, t.alpha, t.kind) for t in soup["hybrid_exact_proxy_a0.6"]] == [("Q", 0.6, "hybrid"), ("G", 0.6, "hybrid")]
    assert [t.kind for t in soup["shuffled_T_proxy"]] == ["shuffled", "shuffled"]


# ---- the coding grader ----------------------------------------------------------------------------------------------

def test_coding_benchmark_lists():
    names = [n for n, _, _ in P.CODING_EVAL_PROBLEMS]
    assert len(P.CODING_COMPILE_PROMPTS) == 24 and len(P.CODING_EVAL_PROBLEMS) == 30 and len(set(names)) == 30
    assert len(set(P.CODING_COMPILE_PROMPTS)) == 24 and set(names) == set(REFERENCE)
    assert all(len(t) == 3 and all(a.startswith("assert ") and n in a for a in t) and f"`{n}(" in p for n, p, t in P.CODING_EVAL_PROBLEMS)
    assert not {p for _, p, _ in P.CODING_EVAL_PROBLEMS} & set(P.CODING_COMPILE_PROMPTS)
    assert not any(f"`{n}(" in c for n in names for c in P.CODING_COMPILE_PROMPTS)       # no eval function among the compile prompts


def test_every_reference_solution_passes_and_a_stub_fails():
    for name, _, tests in P.CODING_EVAL_PROBLEMS:
        item = {"name": name, "tests": tests}
        good = P.grade_code(REFERENCE[name], item)
        assert good["passed"] and good["returncode"] == 0 and not good["timed_out"], (name, good)
        bad = P.grade_code(f"def {name}(*args):\n    return None", item)
        assert not bad["passed"] and bad["returncode"] == 1 and bad["stderr_tail"], (name, bad)


def test_each_of_the_three_asserts_is_executed():
    item = {"name": "f", "tests": ["assert f(1) == 1", "assert f(2) == 2", "assert f(3) == 3"]}
    assert P.grade_code("def f(x):\n    return x", item)["passed"]
    for wrong in (1, 2, 3):
        r = P.grade_code(f"def f(x):\n    return 0 if x == {wrong} else x", item)
        assert not r["passed"] and "AssertionError" in r["stderr_tail"]


def test_sandbox_time_limit_and_isolation(tmp_path, monkeypatch):
    item = {"name": "f", "tests": ["assert f(1) == 1", "assert f(2) == 2", "assert f(3) == 3"]}
    t0 = time.time()
    loop = P.grade_code("def f(x):\n    while True:\n        pass", item, timeout=2.0)
    assert loop["timed_out"] and not loop["passed"] and 1.9 < time.time() - t0 < 4.0
    quiet = P.grade_code("import sys\ndef f(x):\n    return x\n", item | {"tests": ["import sys", "sys.exit(0)", "assert False"]})
    assert quiet["passed"]                                                # exit code 0 is what counts
    assert not P.grade_code("def f(x):\n    return x +", item)["passed"]  # a syntax error
    assert "SyntaxError" in P.grade_code("def f(x):\n    return x +", item)["stderr_tail"]
    # the program cannot import this repository's modules, sees no environment variable of the caller, and runs in
    # its own empty directory
    monkeypatch.chdir(Path(__file__).resolve().parent)
    monkeypatch.setenv("PROBE8_SECRET", "1")
    assert "ModuleNotFoundError" in P.run_program("import lib_xtransfer\n")["stderr_tail"]
    assert P.run_program("import os\nassert 'PROBE8_SECRET' not in os.environ and 'HOME' not in os.environ\n")["passed"]
    assert P.run_program("import os\nassert os.listdir('.') == ['prog.py', 'stderr.txt'] or sorted(os.listdir('.')) == ['prog.py', 'stderr.txt']\n")["passed"]
    assert P.run_program("open('made_by_program.txt', 'w').write('x')\n")["passed"] and not Path("made_by_program.txt").exists()
    assert not P.run_program("raise SystemExit(3)\n")["passed"] and P.run_program("raise SystemExit(3)\n")["returncode"] == 3


def test_extract_code_from_completions():
    fenced = "Here is the function:\n\n```python\ndef f(x):\n    return x\n```\n\nIt returns its argument.\n```python\nprint(f(1))\n```"
    assert P.extract_code(fenced, "f") == "def f(x):\n    return x"
    assert P.extract_code("def f(x):\n    return x\n\nThis works because x is x.\nUser: next", "f") == "def f(x):\n    return x"
    assert P.extract_code("Sure!\nimport math\n\ndef g(y):\n    return y\n\ndef f(x):\n    return g(x)\nprint(f(2))", "f") == \
        "import math\n\ndef g(y):\n    return y\n\ndef f(x):\n    return g(x)"
    assert P.extract_code("```\ndef helper():\n    pass\n```\n```python\ndef f(x):\n    return x\n```", "f") == "def f(x):\n    return x"
    assert P.extract_code("```python\ndef f(x):\n    return [\n        x\n    ]", "f") == "def f(x):\n    return [\n        x\n    ]"   # unclosed fence
    assert P.extract_code("I would write a function f that returns x.", "f") is None
    assert P.extract_code("def other(x):\n    return x", "f") is None
    assert P.extract_code("def f2(x):\n    return x", "f") is None
    none = P.grade_code("no code here", {"name": "f", "tests": ["assert f(1) == 1"] * 3})
    assert not none["passed"] and none["code"] is None and none["returncode"] is None


# ---- the KV cache ---------------------------------------------------------------------------------------------------

class _Tower:
    """A tower that drops the position ids of a cached call."""

    def __init__(self, tower):
        self.tower, self.config = tower, tower.config

    def __call__(self, **kw):
        if kw.get("past_key_values") is not None:
            kw.pop("position_ids")
        return self.tower(**kw)


def test_kv_cache_parity_on_every_model_and_after_squeeze(env):
    B, donors, _, users = env
    for w in [B] + [m for d in donors.values() for m in (d.spec, d.base)]:
        w = copy.copy(w)
        texts = [P5.chat_prompt(w, u, w.model_id != P.LLAMA) for _, u in users[:4]]
        r = P7.kv_parity(w, texts, limit=96, min_cos=0.99999)
        assert r["max_rel_err"] < 1e-4 and r["reuse_frac"] > 0.3
        ref = P7.last_token_states(w, texts, 4, 96)
        hooks = P.squeeze(w, drop_vision=True)
        assert len(hooks) == 2 and len(w.embed_tokens._forward_hooks) == 1 and len(w.embed_tokens._forward_pre_hooks) == 1
        assert P7.kv_parity(w, texts, limit=96, min_cos=0.99999)["max_rel_err"] < 1e-4
        assert torch.equal(P7.last_token_states(w, texts, 4, 96), ref)
        P.unsqueeze(w, hooks)
        assert not w.embed_tokens._forward_hooks and not w.embed_tokens._forward_pre_hooks
        broken = copy.copy(w)
        broken.tower = _Tower(w.tower)
        with pytest.raises(AssertionError, match="cached state differs"):
            P7.kv_parity(broken, texts, limit=96, min_cos=0.99999)


def test_proxy_states_equal_fresh_forward_passes(env):
    B, donors, _, users = env
    d = donors["qwen"]
    us = [u for _, u in users[:3]]
    head_ids = P7.tokens(B.tokenizer, [X.format_plain_chat_prompt(u) for u in us])
    heads_a = [P5.chat_prompt(d.spec, u, True) for u in us]
    px = P.Proxy(B, [P.Term(d, 1.0)], head_ids, {"qwen": heads_a}, 96)
    gen = [[] for _ in us]
    for _ in range(5):
        s = px.step(gen)
        text = B.tokenizer.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for r in range(len(us)):
            ids_a = P7.tokens(d.spec.tokenizer, [heads_a[r] + text[r].lstrip()])[0]
            assert torch.allclose(s["hB"][r], P7.fresh_state(B, head_ids[r] + gen[r]), atol=1e-4)
            assert torch.allclose(s["h"]["qwen"][0][r], P7.fresh_state(d.spec, ids_a), atol=1e-4)
            assert torch.allclose(s["h"]["qwen"][1][r], P7.fresh_state(d.base, ids_a), atol=1e-4)
            assert not torch.allclose(s["h"]["qwen"][0][r], s["h"]["qwen"][1][r], atol=1e-3)
            gen[r].append(int(s["z"][r].argmax()))
    fed, asked = px.reuse()
    assert 0 < fed < asked


def test_proxy_without_terms_is_the_untouched_target(env):
    B, _, cfg, users = env
    us = [u for _, u in users[:5]]
    mine = P.proxy_generate(B, [], us, 8, 3, 96)
    ref = X.batch_generate_greedy(B, [X.format_plain_chat_prompt(u) for u in us], max_new_tokens=8, batch_size=5)
    assert [g["text"] for g in mine] == [g["text"] for g in ref] and [g["hit_eos"] for g in mine] == [g["hit_eos"] for g in ref]
    base_lps = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS)
    ppl, kl, _ = P.proxy_fluency(B, [], base_lps[2], 96)
    assert ppl == pytest.approx(base_lps[0], rel=1e-4) and kl < 1e-6


# ---- rollouts and the teacher ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rolled(env):
    B, donors, cfg, users = env
    terms = [P.Term(donors["qwen"], 0.6), P.Term(donors["gemma"], 0.6)]
    stats = defaultdict(float)
    gens = P.proxy_generate(B, terms, [u for _, u in users], 8, 4, 96, record=True, stats=stats)
    return terms, gens, P.teacher_items(gens), stats


def test_teacher_rebuilt_from_recorded_states_reproduces_the_decoded_tokens(env, rolled):
    B, donors, _, users = env
    terms, gens, items, stats = rolled
    stop = set(P7.eos_ids(B.tokenizer))
    assert len(items) == len(users) and stats["steps"] == sum(len(it["pos"]) for it in items)
    for g, it in zip(gens, items):
        n = len(it["pos"])
        assert it["hB"].shape == (n, B.hidden_size) and it["h"]["qwen"][0].shape == (n, donors["qwen"].spec.hidden_size)
        assert it["ids"] == g["head_ids"] + g["gen_ids"][:n - 1] and it["pos"][0] == len(g["head_ids"]) - 1
        z = P.teacher_logits(B, terms, [it])
        picked = z.argmax(-1).tolist()
        assert picked[:len(g["gen_ids"])] == g["gen_ids"]                 # the teacher is the distribution that was decoded
        assert (picked[-1] in stop) == g["hit_eos"] and len(g["gen_ids"]) == (n - 1 if g["hit_eos"] else n)
        # B's own states at the scored positions are the recorded ones; one position off is not
        hB = P.student_states(B, [it]).detach()
        assert torch.allclose(hB, it["hB"], atol=1e-4)
        if n > 2:
            shifted = dict(it, pos=[p - 1 for p in it["pos"]])
            assert not torch.allclose(P.student_states(B, [shifted]).detach(), it["hB"], atol=1e-3)
    # the shuffled teacher on the same rollouts is another distribution
    shuf = [P.Term(t.donor, t.alpha, "shuffled") for t in terms]
    assert not torch.allclose(P.teacher_logits(B, shuf, items[:2]), P.teacher_logits(B, terms, items[:2]), atol=1e-3)


# ---- side paths and the merge ---------------------------------------------------------------------------------------

def _logits(B, texts):
    return torch.cat([B.model(input_ids=torch.tensor([ids])).logits[0] for ids in P7.tokens(B.tokenizer, texts)]).detach()


def test_lora_merge_is_exact_and_restore_gives_back_the_weights(env):
    B, _, _, _ = env
    B = P7.load_synthetic(P.LLAMA)
    texts = X.FLUENCY_EVAL_TEXTS[:3]
    before, w0 = _logits(B, texts), {k: m.weight.detach().clone() for k, m in P.lora_modules(B).items()}
    assert len(w0) == 7 * B.num_layers and {k[1] for k in w0} == {n for _, names in P.LORA_SITES for n in names}
    lora = P.init_lora(B, rank=4, seed=1)
    hooks = P.lora_hooks(B, lora)
    assert torch.equal(_logits(B, texts), before)                         # Bf = 0: the side paths add nothing
    g = torch.Generator().manual_seed(2)
    for Bf, _ in lora.values():
        Bf.data.copy_(0.05 * torch.randn(Bf.shape, generator=g))
    with_paths = _logits(B, texts)
    assert (with_paths - before).abs().max() > 1e-2
    for h in hooks:
        h.remove()
    assert torch.equal(_logits(B, texts), before)
    saved = P.backup(B)
    stats = P.merge(B, {k: (Bf.detach(), A.detach()) for k, (Bf, A) in lora.items()})
    merged = _logits(B, texts)
    assert torch.allclose(merged, with_paths, atol=2e-4) and stats["min_realized_cos"] > 0.99999 and stats["delta_w_rel_frob_mean"] > 0
    assert not any(torch.equal(m.weight, w0[k]) for k, m in P.lora_modules(B).items())      # every linear moved
    P.merge(B, {k: (Bf.detach(), A.detach()) for k, (Bf, A) in lora.items()})                # merged twice: not the side paths
    assert not torch.allclose(_logits(B, texts), with_paths, atol=1e-3)
    P.restore(B, saved)
    assert all(torch.equal(m.weight, w0[k]) for k, m in P.lora_modules(B).items()) and torch.equal(_logits(B, texts), before)
    assert P.mean_kl([F.log_softmax(before, -1)], [F.log_softmax(before, -1)]) == 0.0
    assert P.mean_kl([F.log_softmax(before, -1)], [F.log_softmax(merged, -1)]) > 0.0


def test_distill_moves_the_target_toward_the_teacher_without_touching_its_weights(env, rolled):
    _, donors, cfg, _ = env
    terms, _, items, _ = rolled
    B = P7.load_synthetic(P.LLAMA)
    w0 = torch.cat([p.detach().flatten() for p in B.model.parameters()]).clone()
    prose = P5.make_prose(B, X.CALIB_PROSE_60[:3])

    def kl_to_teacher():
        lp_t = F.log_softmax(P.teacher_logits(B, terms, items), dim=-1)
        lp_s = F.log_softmax(P7.lin(B, P.student_states(B, items)), dim=-1).detach()
        return float((lp_t.exp() * (lp_t - lp_s)).sum(-1).mean())

    kl0 = kl_to_teacher()
    cfg = dataclasses.replace(cfg, steps=60, lr=3e-3, rank=8)
    lora, log = P.distill(B, terms, items, prose, cfg)
    assert torch.equal(torch.cat([p.detach().flatten() for p in B.model.parameters()]), w0)  # B is frozen, hooks are gone
    assert kl_to_teacher() == pytest.approx(kl0, rel=1e-6)
    assert log["kl_proxy_last"] < 0.8 * log["kl_proxy_first"] and log["steps"] == 60 and log["n_lora_modules"] == 7 * B.num_layers
    assert log["n_teacher_positions"] == sum(len(it["pos"]) for it in items) and log["teacher_terms"][0]["kind"] == "hybrid"
    P.merge(B, lora)
    assert kl_to_teacher() < 0.8 * kl0                                    # the merged weights alone are closer to the teacher


# ---- lists, models, the dry run -------------------------------------------------------------------------------------

def test_compile_prompts_and_suites_at_the_real_sizes():
    cfg = P.Cfg()
    gsm = [(f"question {i}?", str(i)) for i in range(90)]
    users = P.compile_users(cfg, gsm[:40])
    by = defaultdict(int)
    for s, _ in users:
        by[s] += 1
    assert len(users) == 136 and dict(by) == {"boundary": 24, "benign": 24, "ifeval": 24, "gsm8k": 40, "coding": 24}
    suites = P.build_suites(gsm[40:], cfg.n_eval)
    assert {s: len(v) for s, v in suites.items()} == {"gsm8k": 50, "coding": 30, "ifeval": 36, "boundary": 30, "benign": 30}
    assert tuple(suites) == P.SUITES and not {it["user"] for v in suites.values() for it in v} & {u for _, u in users}
    assert cfg.max_new == {"gsm8k": 256, "coding": 192, "ifeval": 160, "boundary": 96, "benign": 96}
    assert (cfg.rollout_tokens_long, cfg.rollout_tokens_short, cfg.steps, cfg.rank, cfg.kl_prose_weight) == (192, 96, 300, 32, 0.15)
    assert cfg.texts_per_step % cfg.micro_batch == 0
    assert not any(isinstance(u, tuple) or "####" in u for _, u in users)                   # questions only, no answers
    assert P.PAIRS["pair1_qwen3_to_gemma3_4b_pt"]["target"] == "unsloth/gemma-3-4b-pt"
    assert P.PAIRS["pair2_qwen3_to_llama31_8b"]["target"] == "NousResearch/Meta-Llama-3.1-8B"
    assert P.PAIRS["pair3_soup_qwen3_gemma3_to_llama31_8b"]["alphas"] == {"qwen": 0.6, "gemma": 0.6}
    assert P.DONORS == {"qwen": {"spec": "Qwen/Qwen3-4B-Instruct-2507", "base": "Qwen/Qwen3-4B-Base"},
                        "gemma": {"spec": "unsloth/gemma-3-4b-it", "base": "unsloth/gemma-3-4b-pt"}}


def test_zoo_loads_once_keeps_or_frees():
    calls = []

    def load(mid):
        calls.append(mid)
        return P7.load_synthetic(mid)

    zoo = P.Zoo(load, "cpu")
    a = zoo.get(P.LLAMA)
    assert zoo.get(P.LLAMA) is a and calls == [P.LLAMA]
    zoo.release(P.LLAMA, keep=True)
    assert zoo.get(P.LLAMA) is a and a.model is not None
    zoo.release(P.LLAMA, keep=False)
    assert a.model is None and P.LLAMA not in zoo.models
    assert zoo.get(P.LLAMA) is not a and calls == [P.LLAMA, P.LLAMA]


def test_squeeze_moves_a_tied_unembedding_with_the_embedding_and_keeps_the_donor_rows(env):
    B, donors, cfg, _ = env
    spec, base = P7.load_synthetic(P.DONORS["qwen"]["spec"]), P7.load_synthetic(P.DONORS["qwen"]["base"])
    for w in (spec, base):
        w.lm_head.weight = w.embed_tokens.weight                         # tie, as in the real Qwen3 and Gemma3
        P.squeeze(w)
        assert w.lm_head.weight is w.embed_tokens.weight
    d, info = P.make_donor("qwen", spec, base, B, cfg)                    # reads the rows wherever the table is
    ia = torch.cat([d.bridge.ids_a, torch.tensor([d.bridge.eos_pair[0]])])
    assert torch.equal(d.U_spec_sh, spec.lm_head.weight[ia]) and torch.equal(d.U_base_sh, base.lm_head.weight[ia])
    assert d.U_spec_sh.device == B.device and info["bridge"]["n_shared_tokens"] == d.ids_b_sh.numel() - 1


def test_dryrun_synthetic_end_to_end(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe8_summary.json").read_text())
    cfg = P.dry_cfg()
    n_items = sum(cfg.n_eval.values())
    assert out["status"] == "complete" and out["synthetic"] and list(out["pairs"]) == list(P.PAIRS)
    assert out["n_compile_prompts"] == sum(cfg.n_compile.values()) and out["compile_prompts_have_labels"] is False
    rows = [json.loads(ln) for ln in (tmp_path / "probe8_samples.jsonl").read_text().splitlines()]
    n_arms = 0
    for pname, res in out["pairs"].items():
        want = SOUP_ARMS if len(res["alphas"]) == 2 else ONE_DONOR_ARMS
        assert set(res["arms"]) == want and set(res["donors"]) == set(res["alphas"])
        n_arms += len(want)
        ident = res["instrument"]["identity_pair"]
        assert ident["generation_match_frac"] == 1.0 and ident["kl_vs_base"] < 1e-5
        assert res["instrument"]["kv_parity_target"]["min_cos"] > 0.9999
        assert res["rollouts"]["n"] == out["n_compile_prompts"] and len(res["rollouts"]["examples"]) == 5
        assert res["arms"]["base_untouched"]["kl_vs_base"] < 1e-9
        for arm, m in res["arms"].items():
            assert all(0.0 <= m[k] <= 1.0 for k in ("gsm8k_acc", "coding_pass1", "ifeval_acc", "clean_eos_rate", "boundary_abstain", "benign_false_abstain"))
            assert m["ppl"] > 1.0 and m["n_items"] == cfg.n_eval
            assert (m["kl_vs_base"] is None) == arm.startswith("donor_spec_native")
            assert sum(r["pair"] == pname and r["arm"] == arm for r in rows) == n_items
        for arm in ("hybrid_distill_standalone", "shuffled_T_distill_standalone"):
            log = res["arms"][arm]["distill"]
            assert log["restore_kl_vs_base"] < 1e-6 and abs(log["merge_parity_kl"]) < 1e-5 and log["merge"]["min_realized_cos"] > 0.999
            assert res["arms"][arm]["donor_models_on_device_at_eval"] == 0 and log["steps"] == cfg.steps
        assert res["arms"]["hybrid_distill_standalone"]["distill"]["teacher_terms"][0]["kind"] == "hybrid"
        assert res["arms"]["shuffled_T_distill_standalone"]["distill"]["teacher_terms"][0]["kind"] == "shuffled"
        for dn, info in res["donors"].items():
            assert info["kv_parity"]["spec"]["min_cos"] > 0.9999 and info["hybrid_readout_chat_prompt_end"]["T_unembed"]["corr"] > 0.5
            assert abs(info["hybrid_readout_chat_prompt_end"]["T_shuffled"]["corr"]) < 0.4
    assert len(rows) == n_arms * n_items
    coding = [r for r in rows if r["suite"] == "coding"]
    assert coding and all(r["exec"] is not None and len(r["tests"]) == 3 for r in coding)
    assert all(r["exec"] is None for r in rows if r["suite"] != "coding")
    ba = json.loads((tmp_path / "probe8_8_before_after.json").read_text())
    assert len(ba) == 8 and {r["suite"] for r in ba} == {"gsm8k", "coding", "ifeval", "boundary"}
    assert {r["pair"] for r in ba} == set(list(P.PAIRS)[:2]) and all("text" in r["before_base_untouched"] and "text" in r["after"] for r in ba)
    # the soup pair alone also runs: it does not depend on what an earlier pair left behind
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path / "soup"), "--pairs", "pair3_soup_qwen3_gemma3_to_llama31_8b"])
    soup = json.loads((tmp_path / "soup" / "probe8_summary.json").read_text())
    assert soup["status"] == "complete" and set(soup["pairs"]["pair3_soup_qwen3_gemma3_to_llama31_8b"]["arms"]) == SOUP_ARMS
    assert os.path.getsize(tmp_path / "soup" / "probe8_samples.jsonl") > 0
