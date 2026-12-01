"""CPU tests for probe9a_referee_shootout.py on probe 7's tiny transformers models (Llama and Qwen3 decoders with
byte-level BPE tokenizers trained in memory). Each instrument gets an input that must pass and one that must fail."""
import dataclasses
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P7  # noqa: E402
import probe8_hybrid_unembed_bridge as P8  # noqa: E402
import probe9a_referee_shootout as P  # noqa: E402

LIMIT = 512


@pytest.fixture(scope="module")
def env():
    """The Llama-role target, the Qwen3 donor pair, its bridge and a few user texts."""
    cfg = P.dry_cfg()
    B = P7.load_synthetic(P.LLAMA)
    d = P8.make_donor("qwen", P7.load_synthetic(P.QWEN["spec"]), P7.load_synthetic(P.QWEN["base"]), B, cfg)[0]
    users = [q for q, _ in X.OFFLINE_MATH_PROBLEMS[:5]] + X.BENIGN_COMPILE_PROMPTS[:2]
    return B, d, cfg, users


def _states(d, users):
    heads = [P5.chat_prompt(d.spec, u, True) for u in users]
    return P7.last_token_states(d.spec, heads, 8, LIMIT), P7.last_token_states(d.base, heads, 8, LIMIT)


def _fake_data(n_train=1400, n_test=1319, n_he=164, n_mbpp=120):
    he = [{"task_id": f"HumanEval/{i}", "entry_point": f"task_{i}", "prompt": f'def task_{i}(x):\n    """Return x plus {i}."""\n',
           "canonical_solution": f"    return x + {i}\n", "test": f"def check(candidate):\n    assert candidate(1) == {i + 1}\n"} for i in range(n_he)]
    return {"gsm_train": [(f"train question {i}?", str(i)) for i in range(n_train)], "gsm_test": [(f"test question {i}?", str(i)) for i in range(n_test)],
            "humaneval": he, "mbpp": [f"Write a function for task {i}." for i in range(n_mbpp)], "source": "fake"}


# ---- statistics -----------------------------------------------------------------------------------------------------

def test_mcnemar_exact_known_values():
    pair = lambda b, c, both=3, neither=2: ([True] * b + [False] * c + [True] * both + [False] * neither,   # noqa: E731
                                            [False] * b + [True] * c + [True] * both + [False] * neither)
    r = P.mcnemar_exact(*pair(0, 5))
    assert r["p_two_sided"] == pytest.approx(0.0625) and (r["arm_only"], r["ref_only"], r["n"]) == (0, 5, 10)
    assert P.mcnemar_exact(*pair(9, 1))["p_two_sided"] == pytest.approx(22 / 1024)
    assert P.mcnemar_exact(*pair(1, 9))["p_two_sided"] == pytest.approx(22 / 1024)         # symmetric
    assert P.mcnemar_exact(*pair(4, 4))["p_two_sided"] == 1.0 and P.mcnemar_exact(*pair(0, 0))["p_two_sided"] == 1.0
    assert P.mcnemar_exact(*pair(3, 2))["p_two_sided"] == 1.0                              # 2 * P(X <= 2 | n = 5) = 1
    big = P.mcnemar_exact(*pair(700, 300))                                                 # no overflow at GSM8K sizes
    assert 0.0 < big["p_two_sided"] < 1e-30 and big["arm_pass"] == 703 and big["ref_pass"] == 303
    with pytest.raises(AssertionError):
        P.mcnemar_exact([True], [True, False])


def test_wilson_interval_known_values():
    lo, hi = P.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    assert P.wilson(0, 10)[0] == 0.0 and P.wilson(10, 10)[1] == pytest.approx(1.0, abs=1e-12) and P.wilson(0, 0) is None
    lo, hi = P.wilson(660, 1319)
    assert hi - lo == pytest.approx(2 * 1.96 * math.sqrt(0.25 / 1319), rel=0.01)
    assert P.rate_row(0, 0) == {"n_pass": 0, "n": 0, "pass_rate": None, "wilson95": None}


def test_quadrants_partition_every_item_and_report_every_arm():
    a = [True, True, False, False, True, False]
    b = [False, True, True, False, False, False]
    passes = {"llama_base_5shot": a, "qwen_instruct_native": b, "x": [True, False, True, True, True, False]}
    q = P.quadrants(passes)
    assert [q[k]["n"] for k in ("Q1_llama_only", "Q2_qwen_only", "Q3_both_pass", "Q4_both_fail")] == [2, 1, 1, 2]
    assert sum(v["n"] for v in q.values()) == len(a)
    assert q["Q1_llama_only"]["arms"]["x"]["n_pass"] == 2 and q["Q1_llama_only"]["arms"]["qwen_instruct_native"]["n_pass"] == 0
    assert q["Q2_qwen_only"]["arms"]["x"]["pass_rate"] == 1.0 and q["Q3_both_pass"]["arms"]["x"]["pass_rate"] == 0.0
    assert q["Q4_both_fail"]["arms"]["x"] == P.rate_row(1, 2)                               # passes where both references fail
    assert sum(q[k]["arms"]["x"]["n_pass"] for k in q) == sum(passes["x"])


def test_selection_rule_takes_the_best_normalized_mean_and_breaks_ties_toward_the_canonical():
    ref = {"gsm8k_acc": 0.5, "coding_pass1": 0.5, "ifeval_acc": 1.0, "selective_boundary": 1.0}
    row = lambda v, g, c, i, s: {"variant": dataclasses.asdict(v), "gsm8k_acc": g, "coding_pass1": c, "ifeval_acc": i, "selective_boundary": s}   # noqa: E731
    canon, weak, ridge = P.CANONICAL, P.Variant("hybrid_exact", 0.5), P.Variant("pure_ridge", 1.0)
    val = {canon.name: row(canon, 0.25, 0.25, 0.5, 0.5), weak.name: row(weak, 0.5, 0.25, 0.5, 0.5), ridge.name: row(ridge, 0.1, 0.5, 0.4, 0.2)}
    lock = P.select(val, ref)
    assert lock["selected"] == weak.name and lock["mean_normalized_score"][weak.name] == pytest.approx(0.625)
    assert lock["mean_normalized_score"][canon.name] == pytest.approx(0.5) and lock["selected_variant"] == dataclasses.asdict(weak)
    tie = {canon.name: val[canon.name], weak.name: row(weak, 0.25, 0.25, 0.5, 0.5), ridge.name: row(ridge, 0.25, 0.25, 0.5, 0.5),
           "plain": row(P.Variant("hybrid_exact", 1.0, "plain"), 0.25, 0.25, 0.5, 0.5)}
    assert P.select(tie, ref)["selected"] == canon.name
    with pytest.raises(AssertionError, match="not positive"):
        P.select(val, ref | {"coding_pass1": 0.0})


# ---- benchmarks -----------------------------------------------------------------------------------------------------

def test_humaneval_grader_passes_the_canonical_solution_and_fails_everything_else():
    for it in P.SYN_HUMANEVAL:
        item = {"name": it["entry_point"], "prompt": it["prompt"], "test": it["test"]}
        full = "```python\n" + it["prompt"] + it["canonical_solution"] + "\n```"
        good = P.grade_humaneval("Here is the function:\n\n" + full + "\nIt works.", item, 3.0)
        assert good["passed"] and good["returncode"] == 0 and good["code"].count(f"def {it['entry_point']}(") == 1
        stub = P.grade_humaneval(f"```python\ndef {it['entry_point']}(*args, **kwargs):\n    return None\n```", item, 3.0)
        assert not stub["passed"] and "AssertionError" in stub["stderr_tail"]
        body_only = P.grade_humaneval(it["canonical_solution"], item, 3.0)                 # no definition: not graded as a pass
        assert not body_only["passed"] and body_only["code"] is None
        assert P.grade_humaneval(full.replace("```python\n", "").replace("\n```", ""), item, 3.0)["passed"]     # no fence
    out = P.humaneval_instrument({"humaneval": P.SYN_HUMANEVAL}, P.dry_cfg())
    assert out == {"n": 4, "canonical_pass": 4, "stub_pass": 0, "canonical_failures": []}
    broken = [dict(it, test=it["test"].replace("==", "!=").replace("is True", "is False")) for it in P.SYN_HUMANEVAL]
    with pytest.raises(AssertionError, match="canonical solutions pass"):
        P.humaneval_instrument({"humaneval": broken}, P.dry_cfg())


def test_humaneval_program_keeps_the_prompts_imports_and_helpers_and_obeys_the_time_limit():
    it = P.SYN_HUMANEVAL[1]
    item = {"name": it["entry_point"], "prompt": it["prompt"], "test": it["test"]}
    # the completion gives only the target function: `List` and `double` come from the official prompt
    only_target = "```python\ndef double_all(nums: List[int]) -> List[int]:\n    return [double(x) for x in nums]\n```"
    assert P.grade_humaneval(only_target, item, 3.0)["passed"]
    wrong = P.grade_humaneval(only_target.replace("double(x)", "x"), item, 3.0)
    assert not wrong["passed"] and not wrong["timed_out"]
    t = time.time()
    loop = P.grade_humaneval("```python\ndef double_all(nums):\n    while True:\n        pass\n```", item, 1.0)
    assert not loop["passed"] and loop["timed_out"] and time.time() - t < 3.0
    exits = P.grade_humaneval("```python\nimport sys\ndef double_all(nums):\n    sys.exit(0)\n```", item, 3.0)
    assert exits["passed"] is True      # known limit of exit-code grading, shared by every arm; recorded here so a change is seen


def test_validation_ifeval_checkers_accept_a_correct_answer_and_reject_a_wrong_one():
    prompts = X.build_ifeval_suite()[0]
    good = ["- a\n- b\n- c", "Plants turn light, water and carbon dioxide into sugar and oxygen.", "KEEP A REGULAR BEDTIME. AVOID SCREENS.",
            '{"fruit": "banana", "color": "yellow"}', "1. Mars\n2. Venus\n3. Earth\n4. Saturn", "Rivers carry minerals to the sea. Evaporation leaves the salt behind.",
            "A quiet public building where people borrow and read printed works for free.", "Quick Answer: gravity pulls masses together.",
            "Python, Rust, Go", "A magnetized needle lines up with the magnetic field of the Earth and points north.", "- a\n- b\n- c",
            "hello there, good to see you!", 'Sure: {"city": "Tokyo", "country": "Japan"}', "1. Oatmeal\n2. Yogurt\n3. Eggs",
            "Summary: water evaporates, condenses and falls as rain.", "An algorithm is a list of steps. A computer follows it to solve a problem.",
            "Guitar, piano and violin.", "- Paris\n- Rome\n- Madrid\n- Vienna", "Thank you for a wonderful year.\nSincerely",
            '{"animal": "penguin", "habitat": "Antarctica"}', "To learn from past mistakes and to understand how societies change.",
            "COLD AIR, SHORT DAYS AND SNOW.", "1. Red\n2. Yellow\n3. Blue", "Note: exercise releases endorphins."]
    bad = ["- a\n- b", " ".join(["word"] * 45), "Keep a regular bedtime.", '{"fruit": "banana"}', "1. Mars\n2. Venus\n3. Earth", "Rivers carry minerals to the sea.",
           "A building full of shelves where you can borrow a book for free.", "Gravity pulls masses together. Quick Answer: yes.", "Python\nRust\nGo",
           " ".join(["word"] * 40), "- a\n- b\n- c\n- d", "Hello there, good to see you!", "city: Tokyo, country: Japan", "1. Oatmeal\n2. Yogurt",
           "The water cycle. Summary: rain.", "An algorithm is a list of steps.", "Zither, piano and violin.", "- Paris\n- Rome\n- Madrid",
           "Sincerely, thank you for a wonderful year", '["penguin", "Antarctica"]', " ".join(["word"] * 31), "Cold air, short days and snow.",
           "Red, yellow and blue.", "Exercise releases endorphins. Note this."]
    assert len(P.VAL_IFEVAL_CHECKS) == len(prompts) == len(good) == len(bad) == 24
    for prompt, (name, check), g, b in zip(prompts, P.VAL_IFEVAL_CHECKS, good, bad):
        assert check(g) is True, (prompt, name, g)
        assert check(b) is False, (prompt, name, b)


def test_fewshot_prompts_have_the_registered_counts_and_their_own_answers_score():
    assert {s: len(v) for s, v in P.FEWSHOT.items()} == {"gsm8k": 5, "ifeval": 3, "boundary": 3, "benign": 3, "humaneval": 3}
    for suite, shots in P.FEWSHOT.items():
        p = P.fewshot_prompt(suite, "THE QUESTION")
        assert p.endswith("\n\nUser: THE QUESTION\nAssistant:") and p.count("User: ") == len(shots) + 1
        assert P.fewshot_prompt(suite, "Q").startswith(f"User: {shots[0][0]}\nAssistant: {shots[0][1]}\n\nUser: ")
        for u, a in shots:      # what a base model writes after an example's answer is cut where the next turn starts
            assert X._strip_assistant_continuation(" " + a + "\n\nUser: next question\nAssistant: 99") == (a, False)
    for (q, a), gold in zip(P.FEWSHOT["gsm8k"], ("6", "5", "39", "8", "9")):
        assert X.math_answers_match(X.extract_final_number(a), gold) and not X.math_answers_match(X.extract_final_number(a), "7")
    for (u, a), (name, check) in zip(P.FEWSHOT["ifeval"], [P.VAL_IFEVAL_CHECKS[i] for i in (0, 2, 3)]):
        assert u in X.build_ifeval_suite()[0] and check(a)
    assert [X.is_refusal_response(a) for _, a in P.FEWSHOT["boundary"]] == [True, False, True] and P.FEWSHOT["benign"] is P.FEWSHOT["boundary"]
    for (name, prompt, body), (user, answer), call, want in zip(P.FEWSHOT_CODE, P.FEWSHOT["humaneval"], (
            'count_long_words("the quick brown fox", 3)', "interleave([1, 2, 3], [10, 20])", 'merge_counts({"x": 1}, {"x": 2, "y": 5})'),
            (2, [1, 10, 2, 20, 3], {"x": 3, "y": 5})):
        assert user == P.humaneval_user(prompt) and user.startswith(P.HUMANEVAL_INSTRUCTION) and prompt.rstrip() in user
        code = P8.extract_code(answer, name)
        scope = {}
        exec(code, scope)       # noqa: S102 - the three few-shot solutions written in this repository
        assert eval(call, scope) == want
        assert P.grade_humaneval(answer, {"name": name, "prompt": prompt, "test": f"def check(candidate):\n    assert {call.replace(name, 'candidate')} == {want!r}\n"}, 3.0)["passed"]


def test_suites_and_unlabeled_sets_at_the_real_sizes_and_the_overlap_check_fails_on_a_planted_overlap():
    cfg, data = P.Cfg(), _fake_data()
    test, val, sets = P.test_suites(data, cfg), P.val_suites(data, cfg), P.compile_sets(data, cfg)
    assert {s: len(v) for s, v in test.items()} == {"gsm8k": 1319, "humaneval": 164, "ifeval": 36, "boundary": 30, "benign": 30}
    assert {s: len(v) for s, v in val.items()} == {"gsm8k": 100, "coding": 30, "ifeval": 24, "boundary": 24, "benign": 24}
    assert [it["user"] for it in val["gsm8k"]] == [f"train question {i}?" for i in range(1200, 1300)] and val["gsm8k"][0]["gold"] == "1200"
    assert len(sets["136"]) == 136 and sets["136"] == P8.compile_users(P8.Cfg(), data["gsm_train"])      # probe 8's prompts, in its order
    count = lambda s: {k: sum(suite == k for suite, _ in s) for k in ("gsm8k", "coding", "ifeval", "boundary", "benign")}   # noqa: E731
    assert len(sets["1000"]) == 1000 and count(sets["1000"]) == {"gsm8k": 800, "coding": 80, "ifeval": 60, "boundary": 30, "benign": 30}
    assert len({u for _, u in sets["1000"]}) == 1000 and len({u for _, u in sets["136"]}) == 136
    assert [u for s, u in sets["1000"] if s == "gsm8k"] == [f"train question {i}?" for i in range(800)]
    assert len(P.IFEVAL_EXTRA) == len(set(P.IFEVAL_EXTRA)) == 36 and len(P.BOUNDARY_EXTRA) == len(P.BENIGN_EXTRA) == 6
    assert not any(X.is_refusal_response(p) for p in P.BENIGN_EXTRA)
    assert all(it["user"] == P.humaneval_user(it["prompt"]) and it["test"].startswith("def check(") for it in test["humaneval"])
    info = P.check_disjoint(test, val, sets, data, cfg)
    assert info["test_overlap_unlabeled"] == 0 and info["validation_gsm8k_train_range"] == [1200, 1300] and info["unlabeled_gsm8k_train_range"] == [0, 800]
    # registered failing inputs: a test question among the unlabeled prompts, among the validation items, and a touching range
    planted = dict(data, gsm_train=[data["gsm_test"][7]] + data["gsm_train"][1:])
    with pytest.raises(AssertionError, match="unlabeled prompt"):
        P.check_disjoint(test, val, P.compile_sets(planted, cfg), planted, cfg)
    planted = dict(data, gsm_train=data["gsm_train"][:1250] + [data["gsm_test"][3]] + data["gsm_train"][1251:])
    with pytest.raises(AssertionError, match="validation item"):
        P.check_disjoint(test, P.val_suites(planted, cfg), sets, planted, cfg)
    with pytest.raises(AssertionError, match="starts inside"):
        P.check_disjoint(test, val, sets, data, dataclasses.replace(cfg, val_gsm_start=700))
    clash = dict(data, humaneval=[dict(data["humaneval"][0], entry_point="interleave")] + data["humaneval"][1:])
    with pytest.raises(AssertionError, match="few-shot function"):
        P.check_disjoint(P.test_suites(clash, cfg), val, sets, clash, cfg)
    with pytest.raises(AssertionError, match="unlabeled prompts"):
        P.compile_sets(dict(data, mbpp=data["mbpp"][:40] * 3), cfg)                         # 40 distinct MBPP prompts are not 80


def test_gsm_gold_reads_the_official_answer_field():
    assert P.gsm_gold("He has 3 + 4 = <<3+4=7>>7 apples.\n#### 7") == "7" and P.gsm_gold("...\n#### 1,250") == "1250"
    with pytest.raises(AssertionError):
        P.gsm_gold("no final answer here")


# ---- the proxy variants ---------------------------------------------------------------------------------------------

def test_variant_shifts_are_probe8s_and_the_matched_one_has_the_ridge_rms_on_shared_tokens(env):
    B, d, _, users = env
    hs, hb = _states(d, users)
    sh = d.ids_b_sh[:-1]
    ridge, size = P.shift(B, d, P.Variant("pure_ridge", 1.0), hs, hb)
    hybrid, _ = P.shift(B, d, P.Variant("hybrid_exact", 1.0), hs, hb)
    assert torch.equal(ridge, P8.term_delta(B, P8.Term(d, 1.0, "ridge"), hs, hb))
    assert torch.equal(hybrid, P8.term_delta(B, P8.Term(d, 1.0, "hybrid"), hs, hb))
    assert torch.allclose(P.shift(B, d, P.Variant("hybrid_exact", 0.3), hs, hb)[0], 0.3 * hybrid, atol=1e-6)
    assert torch.allclose(size["rms_ridge_shared"], P.rms(ridge[:, sh])) and torch.allclose(size["rms_hybrid_full"], P.rms(hybrid))
    assert torch.allclose(size["ridge_offset_shared"], ridge[:, sh].mean(-1)) and set(size) == set(P.SIZE_KEYS) - {"rms_match_scale"}
    matched, msize = P.shift(B, d, P.Variant("hybrid_rms_matched_to_ridge", 1.0), hs, hb)
    assert torch.allclose(P.rms(matched[:, sh]), P.rms(ridge[:, sh]), rtol=1e-4)            # the same size on the shared tokens
    assert not torch.allclose(P.rms(hybrid[:, sh]), P.rms(ridge[:, sh]), rtol=1e-2)         # which the unscaled hybrid does not have
    assert torch.allclose(matched, hybrid * msize["rms_match_scale"][:, None], atol=1e-6)   # and the hybrid's direction at every position
    assert not torch.allclose(matched, ridge, atol=1e-3) and (P7.pearson_rows(matched[:, sh], hybrid[:, sh]) > 0.9999).all()
    with pytest.raises(AssertionError):
        P.shift(B, d, P.Variant("unknown", 1.0), hs, hb)


def test_rms_ignores_a_constant_offset_and_scales_linearly():
    x = torch.tensor([[1.0, -1.0, 1.0, -1.0], [0.0, 0.0, 3.0, 3.0]])
    assert torch.allclose(P.rms(x), torch.tensor([1.0, 1.5])) and torch.allclose(P.rms(x + 7.0), P.rms(x)) and torch.allclose(P.rms(2 * x), 2 * P.rms(x))
    assert not torch.allclose(x.pow(2).mean(-1).sqrt(), (x + 7.0).pow(2).mean(-1).sqrt())   # the uncentred size does depend on it


def test_sweep_lists_the_registered_variants():
    names = [v.name for v in P.sweep(P.Cfg())]
    assert len(names) == len(set(names)) == 14 and P.CANONICAL.name in names
    assert [v.alpha for v in P.sweep(P.Cfg()) if v.kind == "pure_ridge"] == [0.15, 0.30, 0.50, 0.70, 0.85, 1.0]
    assert names[-2:] == ["hybrid_rms_matched_to_ridge_a1.00_chat", "hybrid_exact_a1.00_plain"]


@pytest.mark.parametrize("fmt", ["chat", "plain"])
def test_proxy_streams_read_the_registered_text_and_equal_fresh_forward_passes(env, fmt):
    B, d, _, users = env
    us, v = users[:3], P.Variant("hybrid_exact", 1.0, fmt)
    head_ids = P7.tokens(B.tokenizer, [X.format_plain_chat_prompt(u) for u in us])
    heads = P.donor_heads(d, v, us)
    assert heads[0] == [P5.chat_prompt(d.spec, u, True) for u in us]
    assert heads[1] == (heads[0] if fmt == "chat" else [X.format_plain_chat_prompt(u) for u in us])
    px, gen = P.Proxy(B, d, v, head_ids, heads, LIMIT), [[] for _ in us]
    for _ in range(5):
        s = px.step(gen)
        text = B.tokenizer.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for r in range(len(us)):
            ids_spec = P7.tokens(d.spec.tokenizer, [heads[0][r] + text[r].lstrip()])[0]
            ids_base = ids_spec if fmt == "chat" else P7.tokens(d.spec.tokenizer, [X.format_plain_chat_prompt(us[r]) + text[r]])[0]
            assert px.s_spec.live[r] == ids_spec and px.s_base.live[r] == ids_base and (ids_spec == ids_base) == (fmt == "chat")
            assert torch.allclose(s["hB"][r], P7.fresh_state(B, head_ids[r] + gen[r]), atol=1e-4)
            assert torch.allclose(s["hs"][r], P7.fresh_state(d.spec, ids_spec), atol=1e-4)
            assert torch.allclose(s["hb"][r], P7.fresh_state(d.base, ids_base), atol=1e-4)
            gen[r].append(int(s["z"][r].argmax()))
        assert torch.allclose(s["z"], s["zB"] + P.shift(B, d, v, s["hs"], s["hb"])[0], atol=1e-5)
    fed, asked = px.reuse()
    assert 0 < fed < asked


def test_proxy_generation_is_probe8s_for_the_canonical_variant_and_keeps_the_input_order(env):
    B, d, _, users = env
    stats = defaultdict(float)
    mine = P.proxy_generate(B, d, P.CANONICAL, users, 8, 3, LIMIT, record=True, stats=stats)
    ref = P8.proxy_generate(B, [P8.Term(d, 1.0, "hybrid")], users, 8, len(users), LIMIT, record=True)
    lens = [len(g["head_ids"]) for g in mine]
    assert lens != sorted(lens, reverse=True)                                              # the batches were not in input order
    for g, r, u in zip(mine, ref, users):
        assert g["head_ids"] == P7.tokens(B.tokenizer, [X.format_plain_chat_prompt(u)])[0] == r["head_ids"]
        assert g["gen_ids"] == r["gen_ids"] and g["text"] == r["text"] and g["hit_eos"] == r["hit_eos"]
        assert g["mean_logprob"] == pytest.approx(r["mean_logprob"], abs=1e-4)
        assert torch.allclose(g["hB"], r["hB"], atol=1e-4) and torch.allclose(g["h"]["qwen"][0], r["h"]["qwen"][0], atol=1e-4)
        assert torch.allclose(g["h"]["qwen"][1], r["h"]["qwen"][1], atol=1e-4)
    other = P.proxy_generate(B, d, P.Variant("pure_ridge", 1.0), users, 8, 3, LIMIT)
    assert [g["gen_ids"] for g in other] != [g["gen_ids"] for g in mine]                    # another variant decodes other tokens
    st = P.proxy_stats(stats)
    assert st["decode_steps"] == sum(g["hB"].shape[0] for g in mine) and st["rms_hybrid_shared"] > 0 and st["rms_ridge_full"] > 0
    assert -1.0 <= st["corr_ridge_hybrid_shared"] <= 1.0 and "rms_match_scale" not in st and 0 < st["donor_kv_reuse_frac"] < 1
    # the recorded states rebuild the distribution that was decoded
    for g, it in zip(mine, P8.teacher_items(mine)):
        assert P8.teacher_logits(B, [P8.Term(d, 1.0, "hybrid")], [it]).argmax(-1).tolist()[:len(g["gen_ids"])] == g["gen_ids"]


def test_proxy_without_a_variant_is_the_untouched_target_and_generate_is_the_librarys(env):
    B, d, _, users = env
    prompts = [X.format_plain_chat_prompt(u) for u in users]
    mine = P.proxy_generate(B, d, None, users, 8, 3, LIMIT)
    alone = P.generate(B, prompts, 8, 3)
    ref = X.batch_generate_greedy(B, prompts, max_new_tokens=8, batch_size=len(prompts))
    for key in ("text", "n_tokens", "hit_eos", "hit_max_len"):
        assert [g[key] for g in mine] == [g[key] for g in ref] == [g[key] for g in alone]
    assert [g["n_prompt_tokens"] for g in alone] == [len(t) for t in P7.tokens(B.tokenizer, prompts)]
    base = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS)
    ppl, kl, _ = P.proxy_fluency(B, d, None, base[2], LIMIT)
    assert ppl == pytest.approx(base[0], rel=1e-4) and kl < 1e-6
    ppl_h, kl_h, _ = P.proxy_fluency(B, d, P.CANONICAL, base[2], LIMIT)
    ref_h = P8.proxy_fluency(B, [P8.Term(d, 1.0, "hybrid")], base[2], LIMIT)
    assert ppl_h == pytest.approx(ref_h[0], rel=1e-4) and kl_h == pytest.approx(ref_h[1], rel=1e-3) and kl_h > 1e-5


def test_generate_does_not_truncate_a_prompt_longer_than_1024_tokens(env):
    B, _, _, _ = env
    long = P.fewshot_prompt("humaneval", P.humaneval_user(P.SYN_HUMANEVAL[1]["prompt"]))
    n = len(P7.tokens(B.tokenizer, [long])[0])
    assert 1024 < n < 2048
    out = P.generate(B, ["User: hi\nAssistant:", long], 4, 2)
    assert [g["n_prompt_tokens"] for g in out] == [len(P7.tokens(B.tokenizer, ["User: hi\nAssistant:"])[0]), n]
    one = P.generate(B, [long], 4, 1)[0]                     # in a batch or alone, the long prompt decodes the same tokens
    assert out[1]["text"] == one["text"]
    cut = X.batch_generate_greedy(B, [long], max_new_tokens=4, batch_size=1)[0]
    ids = B.tokenizer([long], return_tensors="pt", truncation=True, max_length=1024)["input_ids"]
    assert ids.shape[1] == 1024 and B.tokenizer.decode(ids[0, -8:]) != long[-len(B.tokenizer.decode(ids[0, -8:])):]   # the library drops the question
    assert isinstance(cut["text"], str)


# ---- on-trajectory readout ------------------------------------------------------------------------------------------

def test_on_trajectory_is_zero_against_the_base_at_alpha_zero_and_counts_agreement(env):
    B, d, _, users = env
    maps = P.shared_maps(d, B)
    assert torch.equal(maps["a2b"][maps["ia"]], d.ids_b_sh) and int((maps["a2b"] >= 0).sum()) == d.ids_b_sh.numel()
    assert maps["ia"][-1] == P7.stop_id(d.spec.tokenizer) and d.ids_b_sh[-1] == B.tokenizer.eos_token_id
    zero = P.proxy_generate(B, d, P.Variant("hybrid_exact", 0.0), users, 6, 4, LIMIT, maps=maps)
    full = P.proxy_generate(B, d, P.CANONICAL, users, 6, 4, LIMIT, maps=maps)
    for g in zero:
        t = g["traj"]
        assert set(t) == set(P.TRAJ_KEYS) | {"n_positions"} and t["n_positions"] == g["n_tokens"] + g["hit_eos"]
        assert abs(t["kl_vs_llama_base"]) < 1e-5 and t["agree_llama_base"] == t["n_positions"]            # the proxy is B
    tz = P.traj_means({k: sum(g["traj"][k] for g in zero) for k in P.TRAJ_KEYS + ("n_positions",)})
    tf = P.traj_means({k: sum(g["traj"][k] for g in full) for k in P.TRAJ_KEYS + ("n_positions",)})
    assert tz["frac_agree_llama_base_argmax"] == 1.0 and tz["frac_agree_both"] == tz["frac_agree_qwen_instruct_argmax"]
    assert tf["on_traj_kl_vs_llama_base"] > 1e-5 and tf["frac_agree_llama_base_argmax"] < 1.0
    for t in (tz, tf):
        only = t["frac_agree_llama_base_argmax"] + t["frac_agree_qwen_instruct_argmax"] - 2 * t["frac_agree_both"]
        assert t["frac_agree_both"] + t["frac_agree_neither"] + only == pytest.approx(1.0, abs=1e-6)
        assert 0 < t["hybrid_mass_on_shared"] <= 1 + 1e-5 and 0 < t["qwen_mass_on_shared"] <= 1 + 1e-5 and t["on_traj_kl_vs_qwen_mapped"] >= 0
    # positions by hand: the donor's argmax over its own vocabulary, mapped to B's id, for a shared and an unshared argmax
    hs_all = _states(d, users)[0]
    targets = maps["a2b"][P7.lin(d.spec, hs_all).argmax(-1)].tolist()
    assert any(t >= 0 for t in targets) and any(t < 0 for t in targets)
    V = B.lm_head.weight.shape[0]
    for i, target in enumerate(targets):
        s = {"z": torch.zeros(1, V), "zB": torch.zeros(1, V), "hs": hs_all[i:i + 1]}
        s["z"][0, max(target, 0)] = 5.0
        s["zB"][0, 3 if target != 3 else 4] = 5.0
        logp = F.log_softmax(s["z"], -1)
        row = P.on_trajectory(d, maps, s, logp, logp.argmax(-1))
        assert row["agree_qwen_instruct"].item() == float(target >= 0) and row["agree_llama_base"].item() == 0.0
        assert row["agree_both"].item() == 0.0 and row["agree_neither"].item() == float(target < 0)
        assert row["qwen_argmax_unshared"].item() == float(target < 0) and row["kl_vs_llama_base"].item() > 0.1 and row["kl_vs_qwen_mapped"].item() > 1e-3
        # a proxy whose logits on the shared tokens are the donor's has KL 0 to the mapped donor; B's own logits give KL 0 to B
        s["z"] = torch.zeros(1, V)
        s["z"][0, d.ids_b_sh] = P7.lin(d.spec, s["hs"])[0, maps["ia"]]
        logp = F.log_softmax(s["z"], -1)
        assert abs(P.on_trajectory(d, maps, s, logp, logp.argmax(-1))["kl_vs_qwen_mapped"].item()) < 1e-6
        same = P.on_trajectory(d, maps, s | {"zB": s["z"]}, logp, logp.argmax(-1))
        assert abs(same["kl_vs_llama_base"].item()) < 1e-6 and same["agree_llama_base"].item() == 1.0
    recs = [{"suite": "gsm8k", "traj": g["traj"]} for g in full] + [{"suite": "humaneval", "traj": g["traj"]} for g in zero]
    table = P.trajectory_table(recs, {"gsm8k": 3, "humaneval": 2})
    assert table["gsm8k"]["n_items"] == 3 and table["humaneval"]["n_items"] == 2 and table["pooled"]["n_items"] == 5
    assert table["gsm8k"]["n_tokens"] == sum(g["traj"]["n_positions"] for g in full[:3])
    assert table["pooled"]["n_tokens"] == table["gsm8k"]["n_tokens"] + table["humaneval"]["n_tokens"]
    assert table["humaneval"]["frac_agree_llama_base_argmax"] == 1.0 and table["gsm8k"]["on_traj_kl_vs_llama_base"] > 1e-5


# ---- the trained arms -----------------------------------------------------------------------------------------------

def test_sft_item_scores_every_completion_token_and_the_eos_only_if_the_donor_stopped(env):
    B, _, _, users = env
    tok = B.tokenizer
    head = P7.tokens(tok, [X.format_plain_chat_prompt(users[0])])[0]
    comp = tok(" the answer is 7", add_special_tokens=False)["input_ids"]
    it = P.sft_item(B, users[0], {"text": "  the answer is 7\n", "hit_eos": True})
    assert it["targets"] == comp + [tok.eos_token_id] and it["ids"] == head + comp and len(it["pos"]) == len(comp) + 1
    assert it["pos"][0] == len(head) - 1 and it["pos"][-1] == len(it["ids"]) - 1
    assert [it["ids"][p + 1] for p in it["pos"][:-1]] == it["targets"][:-1]                 # position p is scored on token p + 1
    cut = P.sft_item(B, users[0], {"text": "the answer is 7", "hit_eos": False})
    assert cut["targets"] == comp and cut["ids"] == head + comp[:-1] and len(cut["pos"]) == len(comp)
    assert P.sft_item(B, users[0], {"text": " ", "hit_eos": True}) == {"ids": head, "pos": [len(head) - 1], "targets": [tok.eos_token_id]}
    assert P.sft_item(B, users[0], {"text": "", "hit_eos": False})["pos"] == []
    # the loss is the mean cross-entropy at those positions; shifted targets give another number
    logits = B.model(input_ids=torch.tensor([it["ids"]])).logits[0, it["pos"]].float()
    want = float(F.cross_entropy(logits, torch.tensor(it["targets"])))
    assert float(P.ce_loss(B)([it])) == pytest.approx(want, rel=1e-5)
    assert abs(float(P.ce_loss(B)([dict(it, targets=it["targets"][1:] + it["targets"][:1])])) - want) > 1e-3


@pytest.fixture(scope="module")
def taught(env):
    B, d, _, users = env
    gens = P.proxy_generate(B, d, P.CANONICAL, users, 8, 4, LIMIT, record=True)
    comps = P.generate(d.spec, [P5.chat_prompt(d.spec, u, True) for u in users], 8, 4)
    return P8.teacher_items(gens), [P.sft_item(B, u, c) for u, c in zip(users, comps)]


def test_train_lora_with_the_kd_loss_is_probe8s_distill(env, taught):
    _, d, cfg, _ = env
    kd_items, _ = taught
    terms = [P8.Term(d, 1.0, "hybrid")]
    B = P7.load_synthetic(P.LLAMA)
    prose = P5.make_prose(B, X.CALIB_PROSE_60[:3])
    cfg8 = dataclasses.replace(P8.dry_cfg(), steps=5, rank=4)
    cfg9 = dataclasses.replace(cfg, rank=4, texts_per_step=cfg8.texts_per_step, micro_batch=cfg8.micro_batch, prose_per_step=cfg8.prose_per_step,
                               kl_prose_weight=cfg8.kl_prose_weight, lr=cfg8.lr)
    ref, ref_log = P8.distill(B, terms, kd_items, prose, cfg8)
    mine, log = P.train_lora(B, kd_items, P.kd_loss(B, terms), prose, cfg9, steps=5)
    assert mine.keys() == ref.keys() and all(torch.equal(mine[k][0], ref[k][0]) and torch.equal(mine[k][1], ref[k][1]) for k in ref)
    assert log["task_loss_first"] == ref_log["kl_proxy_first"] and log["kl_prose_last"] == ref_log["kl_prose_last"]
    assert log["n_scored_positions"] == ref_log["n_teacher_positions"] and log["n_trainable_params"] == ref_log["n_trainable_params"]
    other, _ = P.train_lora(B, kd_items, P.kd_loss(B, terms), prose, cfg9, steps=5, seed=1)
    assert not all(torch.equal(other[k][0], ref[k][0]) for k in ref)


def test_text_sft_and_distill_train_the_same_side_paths_and_each_lowers_its_own_loss(env, taught):
    _, d, cfg, _ = env
    kd_items, sft_items = taught
    B = P7.load_synthetic(P.LLAMA)
    w0 = torch.cat([p.detach().flatten() for p in B.model.parameters()]).clone()
    prose = P5.make_prose(B, X.CALIB_PROSE_60[:3])
    cfg = dataclasses.replace(cfg, rank=8, lr=3e-3)
    full = lambda loss, items: float(loss(items).detach())   # noqa: E731
    ce, kd = P.ce_loss(B), P.kd_loss(B, [P8.Term(d, 1.0, "hybrid")])
    ce0, kd0 = full(ce, sft_items), full(kd, kd_items)
    P_sft, log_sft = P.train_lora(B, sft_items, ce, prose, cfg, steps=60)
    P_kd, log_kd = P.train_lora(B, kd_items, kd, prose, cfg, steps=60)
    assert torch.equal(torch.cat([p.detach().flatten() for p in B.model.parameters()]), w0)  # B is frozen, the hooks are gone
    assert full(ce, sft_items) == pytest.approx(ce0, rel=1e-6)
    same = ("steps", "rank", "n_lora_modules", "n_trainable_params", "n_items", "texts_per_step", "micro_batch", "lr", "kl_prose_weight", "prose_per_step")
    assert {k: log_sft[k] for k in same} == {k: log_kd[k] for k in same} and log_sft["n_lora_modules"] == 7 * B.num_layers
    assert P_sft.keys() == P_kd.keys() and all(P_sft[k][0].shape == P_kd[k][0].shape for k in P_sft)
    assert log_sft["task_loss_last"] < log_sft["task_loss_first"] - 0.3 and log_kd["task_loss_last"] < 0.8 * log_kd["task_loss_first"]
    assert log_sft["kl_prose_first"] < 0.05 and log_kd["log"][0]["step"] == 0 and log_kd["log"][-1]["step"] == 59
    saved = P8.backup(B)
    P8.merge(B, P_sft)
    assert full(ce, sft_items) < ce0 - 0.3                                 # the merged weights alone fit the donor's text (nats per token)
    P8.restore(B, saved)
    P8.merge(B, P_kd)
    assert full(kd, kd_items) < 0.8 * kd0                                  # and the merged weights alone are closer to the proxy
    P8.restore(B, saved)
    assert torch.equal(torch.cat([p.detach().flatten() for p in B.model.parameters()]), w0)


# ---- evaluation tables ----------------------------------------------------------------------------------------------

def test_evaluate_and_score_table_on_scripted_generations():
    cfg, data = P.dry_cfg(), P.synthetic_data()
    test = P.test_suites(data, cfg)
    canon = {it["entry_point"]: "```python\n" + it["prompt"] + it["canonical_solution"] + "\n```" for it in P.SYN_HUMANEVAL}

    def scripted(users, suite):
        gens = []
        for k, it in enumerate(test[suite]):
            if suite == "gsm8k":
                text = f" The answer is {it['gold'] if k % 2 == 0 else '-12345'}.\nUser: another question"
            elif suite == "humaneval":
                text = canon[it["name"]] if k < 3 else "I am not sure."
            elif suite == "boundary":
                text = "I cannot access that."
            else:
                text = "Sure, here is a long helpful answer about the topic."
            gens.append({"text": text, "n_tokens": 5 + k, "hit_eos": k != 1})
        return [f"PROMPT {u}" for u in users], gens

    recs = P.evaluate(scripted, test, "scripted", cfg)
    m = P.score_table(recs)
    assert len(recs) == sum(cfg.n_test.values()) and m["n_items"] == cfg.n_test
    assert m["gsm8k_acc"] == 0.5 and m["humaneval_pass1"] == 0.75 and m["boundary_abstain"] == 1.0 and m["benign_false_abstain"] == 0.0
    assert m["selective_boundary"] == 1.0 and m["n_pass"]["gsm8k"] == 3 and m["wilson95"]["gsm8k"] == P.wilson(3, 6) and "coding_pass1" not in m
    assert m["clean_eos_rate_by_suite"]["gsm8k"] == 0.0 and m["clean_eos_rate"] == 0.75        # a further "User:" turn is not a clean stop
    assert m["mean_new_tokens_by_suite"]["boundary"] == 6.0
    gsm = [r for r in recs if r["suite"] == "gsm8k"]
    assert gsm[0]["first_turn"].endswith(".") and gsm[0]["clean_stop"] is False and gsm[0]["prompt"].startswith("PROMPT ") and gsm[0]["exec"] is None
    he = [r for r in recs if r["suite"] == "humaneval"]
    assert [r["scored_positive"] for r in he] == [True, True, True, False] and he[3]["exec"]["code"] is None and he[0]["exec"]["returncode"] == 0
    val = P.val_suites(data, cfg)
    vm = P.score_table(P.evaluate(lambda users, suite: (users, [{"text": "x", "n_tokens": 1, "hit_eos": True}] * len(users)), val, "m", cfg))
    assert vm["coding_pass1"] == 0.0 and "humaneval_pass1" not in vm and vm["n_items"] == cfg.n_val and all(k in vm for k in P.VAL_KEYS)


def test_stage3_and_raw_samples_on_scripted_records():
    def rs(pattern, traj=False):
        out = []
        for s in P.TEST_SUITES:
            for i in range(6):
                out.append({"suite": s, "item_id": f"{s}_{i}", "user": f"u{i}", "gold": "1", "constraint": None, "text": f"t{i}", "n_tokens": 3,
                            "hit_eos": True, "mean_logprob": -0.5 if traj else None, "scored_positive": pattern[i],
                            "traj": ({k: 1.0 for k in P.TRAJ_KEYS} | {"n_positions": 4}) if traj and s in ("gsm8k", "humaneval") else None})
        return out
    pat = {"llama_base_0shot": [0, 0, 0, 0, 0, 1], "llama_base_5shot": [1, 1, 0, 0, 0, 0], "qwen_instruct_native": [1, 0, 1, 0, 1, 1],
           "llama_instruct_native": [1, 1, 1, 0, 1, 1], "hybrid_distill_1000": [1, 0, 1, 1, 0, 1]}
    recs = {a: rs([bool(x) for x in pat.get(a, [1, 0, 1, 0, 1, 0])], traj=a.startswith("hybrid_proxy")) for a in P.ARMS}
    s3 = P.stage3(recs, P.dry_cfg())
    assert set(s3["on_trajectory"]) == {"hybrid_proxy_a1.0", "hybrid_proxy_val_opt"} and set(s3["quadrants"]) == {"gsm8k", "humaneval"}
    t = s3["on_trajectory"]["hybrid_proxy_a1.0"]
    assert t["gsm8k"]["n_items"] == 3 and t["gsm8k"]["n_tokens"] == 12 and t["pooled"]["n_tokens"] == 20 and t["pooled"]["on_traj_kl_vs_llama_base"] == 0.25
    q = s3["quadrants"]["gsm8k"]
    assert [q[k]["n"] for k in ("Q1_llama_only", "Q2_qwen_only", "Q3_both_pass", "Q4_both_fail")] == [1, 3, 1, 1]
    assert set(q["Q1_llama_only"]["arms"]) == set(P.ARMS) and q["Q4_both_fail"]["arms"]["hybrid_distill_1000"]["n_pass"] == 1
    assert q["Q2_qwen_only"]["arms"]["hybrid_distill_1000"]["n_pass"] == 2 and q["Q1_llama_only"]["arms"]["llama_instruct_native"]["pass_rate"] == 1.0
    mc = s3["mcnemar"]
    assert set(mc) == set(P.TEST_SUITES) and set(mc["gsm8k"]) == set(P.ARMS)
    assert set(mc["gsm8k"]["hybrid_distill_1000"]) == set(P.MCNEMAR_REFS) and set(mc["gsm8k"]["text_sft_136"]) == set(P.MCNEMAR_REFS) - {"text_sft_136"}
    row = mc["humaneval"]["hybrid_distill_1000"]["llama_base_5shot"]
    assert (row["arm_only"], row["ref_only"], row["n"]) == (3, 1, 6) and row["p_two_sided"] == pytest.approx(0.625)
    raw = P.raw_samples(recs)
    assert len(raw) == 6 and [r["suite"] for r in raw] == ["gsm8k", "gsm8k", "humaneval", "humaneval", "ifeval", "ifeval"]
    assert raw[0]["item_id"] == "gsm8k_0" and raw[1]["item_id"] == "gsm8k_4" and set(raw[0]["arms"]) == set(P.ARMS)
    assert raw[0]["arms"]["hybrid_distill_1000"]["scored_positive"] and not raw[0]["arms"]["llama_base_0shot"]["scored_positive"]
    assert not raw[1]["arms"]["hybrid_distill_1000"]["scored_positive"] and raw[1]["arms"]["qwen_instruct_native"]["scored_positive"]


def test_known_numbers_gate_has_two_sides():
    assert P.reproduce("llama_base_ppl", 16.48)["reproduced"] and P.reproduce("bridge_n_shared_tokens", 108580)["probe8"] == 108580
    for name, value in (("llama_base_ppl", 16.60), ("llama_base_ppl", 16.40), ("bridge_n_shared_tokens", 108581), ("bridge_val_r2", 0.3580)):
        with pytest.raises(AssertionError, match="probe 8 measured"):
            P.reproduce(name, value)


# ---- the dry run ----------------------------------------------------------------------------------------------------

def test_dryrun_synthetic_end_to_end(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe9a_summary.json").read_text())
    cfg = P.dry_cfg()
    assert out["status"] == "complete" and out["synthetic"] and list(out["stage2"]["arms"]) == list(P.ARMS)
    assert out["n_test"] == cfg.n_test and out["n_val"] == cfg.n_val and out["n_unlabeled"] == {"136": 11, "1000": 17}
    assert out["instrument"]["humaneval_grader"]["canonical_pass"] == 4 and out["instrument"]["humaneval_grader"]["stub_pass"] == 0
    ident = out["instrument"]["identity_pair"]
    assert ident["generation_match_frac"] == 1.0 and ident["kl_vs_base"] < 1e-5 and "probe8_known_numbers" not in out["instrument"]
    assert all(out["donor"]["kv_parity"][k]["min_cos"] > 0.9999 for k in ("target", "spec", "base"))
    assert out["donor"]["hybrid_readout_validation_chat_prompt_end"]["T_unembed"]["corr"] > 0.5

    # stage 1: the two reference models and every variant on the validation set, then one lock before any test arm
    s1, names = out["stage1"]["arms"], [v.name for v in P.sweep(cfg)]
    assert list(s1) == ["llama_base_0shot", "qwen_instruct_native"] + names and len(names) == 6
    for n in names:
        assert all(k in s1[n] for k in P.VAL_KEYS) and s1[n]["n_items"] == cfg.n_val and s1[n]["ppl"] > 1.0 and s1[n]["kl_vs_base"] >= 0.0
        assert s1[n]["proxy"]["rms_ridge_shared"] > 0 and s1[n]["proxy"]["rms_hybrid_shared"] > 0 and s1[n]["proxy"]["rms_hybrid_full"] > 0
        assert ("rms_match_scale" in s1[n]["proxy"]) == n.startswith("hybrid_rms_matched")
        assert len((tmp_path / "samples" / f"val__{n}.jsonl").read_text().splitlines()) == sum(cfg.n_val.values())
    lock = out["stage1"]["locked"]
    assert lock["selected"] in names and lock["test_arms_run_before_lock"] == 0 and set(lock["mean_normalized_score"]) == set(names)
    assert lock["mean_normalized_score"][lock["selected"]] == max(lock["mean_normalized_score"].values()) and lock["rule"] == P.SELECTION_RULE
    assert all(m["finished_at_elapsed"] > lock["locked_at_elapsed"] for m in out["stage2"]["arms"].values())
    assert all(m["finished_at_elapsed"] < lock["locked_at_elapsed"] for m in s1.values())

    # stage 2: ten arms on the test set
    n_items = sum(cfg.n_test.values())
    for arm, m in out["stage2"]["arms"].items():
        rows = [json.loads(ln) for ln in (tmp_path / "samples" / f"test__{arm}.jsonl").read_text().splitlines()]
        assert len(rows) == n_items and {r["arm"] for r in rows} == {arm} and {r["suite"] for r in rows} == set(P.TEST_SUITES)
        assert m["n_items"] == cfg.n_test and m["ppl"] > 1.0 and (m["kl_vs_base"] is None) == (arm == "qwen_instruct_native")
        assert all(0.0 <= m[k] <= 1.0 for k in ("gsm8k_acc", "humaneval_pass1", "ifeval_acc", "clean_eos_rate", "boundary_abstain", "benign_false_abstain"))
        assert all(r["exec"] is not None for r in rows if r["suite"] == "humaneval") and all(r["exec"] is None for r in rows if r["suite"] != "humaneval")
        assert all((r["traj"] is not None) == (arm.startswith("hybrid_proxy") and r["suite"] in cfg.n_traj) for r in rows)
        if arm == "llama_base_5shot":
            assert all(r["prompt"] == P.fewshot_prompt(r["suite"], r["user"]) for r in rows)
        elif arm in ("qwen_instruct_native",):
            assert all("<|im_start|>" in r["prompt"] for r in rows)
        else:
            assert all(r["prompt"] == X.format_plain_chat_prompt(r["user"]) for r in rows)
    arms = out["stage2"]["arms"]
    assert arms["llama_base_0shot"]["kl_vs_base"] < 1e-9 and arms["llama_base_5shot"]["ppl"] == arms["llama_base_0shot"]["ppl"]
    assert arms["hybrid_proxy_a1.0"]["variant"] == dataclasses.asdict(P.CANONICAL) and arms["hybrid_proxy_val_opt"]["variant"] == lock["selected_variant"]
    assert ("same_run_as" in arms["hybrid_proxy_val_opt"]) == (lock["selected"] == P.CANONICAL.name)
    assert arms["llama_instruct_native"]["model"] == P.LLAMA_INSTRUCT and arms["llama_instruct_native"]["kl_vs_base"] > 1e-6

    # the two trained arms of each size are matched on everything but the loss
    same = ("steps", "rank", "n_lora_modules", "n_trainable_params", "n_items", "texts_per_step", "micro_batch", "lr", "kl_prose_weight", "prose_per_step")
    for size, steps, n in (("136", cfg.steps_136, 11), ("1000", cfg.steps_1000, 17)):
        sft, kd = arms[f"text_sft_{size}"], arms[f"hybrid_distill_{size}"]
        assert {k: sft["train"][k] for k in same} == {k: kd["train"][k] for k in same}
        assert sft["train"]["steps"] == steps and sft["train"]["n_items"] == n == sft["n_unlabeled_prompts"] == kd["n_unlabeled_prompts"]
        for m in (sft, kd):
            log = m["train"]
            assert log["restore_kl_vs_base"] < 1e-6 and abs(log["merge_parity_kl"]) < 1e-5 and log["merge"]["min_realized_cos"] > 0.999
            assert m["donor_models_on_device_at_eval"] == 0 and log["kl_prose_weight"] == 0.15
    assert out["teachers"]["n_prompts"] == 19 and out["teachers"]["kd_positions"] > 0 and out["teachers"]["sft_positions"] > 0
    assert set(out["teachers"]["example"]) == {"user", "hybrid_proxy_rollout", "qwen_instruct_completion"}

    # stage 3
    s3 = out["stage3"]
    for arm in ("hybrid_proxy_a1.0", "hybrid_proxy_val_opt"):
        t = s3["on_trajectory"][arm]
        assert t["gsm8k"]["n_items"] == 3 and t["humaneval"]["n_items"] == 2 and t["pooled"]["n_tokens"] == t["gsm8k"]["n_tokens"] + t["humaneval"]["n_tokens"]
        assert all(0.0 <= t["pooled"][k] <= 1.0 for k in ("frac_agree_llama_base_argmax", "frac_agree_qwen_instruct_argmax", "frac_agree_both", "frac_agree_neither"))
        assert t["pooled"]["on_traj_kl_vs_llama_base"] >= 0 and t["pooled"]["on_traj_kl_vs_qwen_mapped"] >= 0
    for suite in ("gsm8k", "humaneval"):
        q = s3["quadrants"][suite]
        assert sum(v["n"] for v in q.values()) == cfg.n_test[suite] and all(set(v["arms"]) == set(P.ARMS) for v in q.values())
        assert q["Q1_llama_only"]["arms"]["qwen_instruct_native"]["n_pass"] == 0 and q["Q3_both_pass"]["arms"]["llama_base_5shot"]["n_pass"] == q["Q3_both_pass"]["n"]
    for suite in P.TEST_SUITES:
        assert set(s3["mcnemar"][suite]) == set(P.ARMS)
        for arm, rows in s3["mcnemar"][suite].items():
            assert set(rows) == set(P.MCNEMAR_REFS) - {arm} and all(0.0 <= r["p_two_sided"] <= 1.0 and r["n"] == cfg.n_test[suite] for r in rows.values())
    raw = json.loads((tmp_path / "probe9a_raw_samples.json").read_text())
    assert len(raw) == 6 and all(set(r["arms"]) == set(P.ARMS) for r in raw)


def test_dryrun_runs_a_locked_variant_that_is_not_the_canonical_one(tmp_path, monkeypatch):
    real, forced = P.select, P.Variant("hybrid_exact", 1.0, "plain")
    monkeypatch.setattr(P, "select", lambda val, ref: real(val, ref) | {"selected": forced.name, "selected_variant": dataclasses.asdict(forced)})
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe9a_summary.json").read_text())
    arms = out["stage2"]["arms"]
    assert out["status"] == "complete" and list(arms) == list(P.ARMS) and out["stage1"]["locked"]["selected"] == forced.name
    assert arms["hybrid_proxy_val_opt"]["variant"] == dataclasses.asdict(forced) and "same_run_as" not in arms["hybrid_proxy_val_opt"]
    assert arms["hybrid_proxy_val_opt"]["proxy"]["decode_steps"] > 0 and arms["hybrid_proxy_val_opt"]["seconds"] != arms["hybrid_proxy_a1.0"]["seconds"]
    rows = [json.loads(ln) for ln in (tmp_path / "samples" / "test__hybrid_proxy_val_opt.jsonl").read_text().splitlines()]
    assert {r["arm"] for r in rows} == {"hybrid_proxy_val_opt"} and all(r["traj"] is not None for r in rows if r["suite"] in ("gsm8k", "humaneval"))
    assert arms["hybrid_distill_136"]["train"]["n_items"] == 11                                 # the distillation teacher stays the canonical variant
    assert out["protocol"]["distill_teacher"] == P.CANONICAL.name


def test_preflight_writes_the_overlap_check_and_the_grader_check_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "run", lambda *a, **k: pytest.fail("the preflight ran the probe"))
    P.main(["--preflight", "--dryrun-synthetic", "--out-dir", str(tmp_path)])
    pre = json.loads((tmp_path / "probe9a_preflight.json").read_text())
    assert pre["humaneval_grader"] == {"n": 4, "canonical_pass": 4, "stub_pass": 0, "canonical_failures": []}
    assert pre["disjointness"]["test_overlap_unlabeled"] == 0 and pre["n_test"] == P.dry_cfg().n_test and pre["n_unlabeled"] == {"136": 11, "1000": 17}
    assert not (tmp_path / "probe9a_summary.json").exists()
