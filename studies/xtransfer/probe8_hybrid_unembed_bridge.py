"""Probe 8: HYBRID UNEMBED-BRIDGE. The donor's exact logit difference on the tokens two vocabularies share, the ridge
bridge on every other token, at run time and distilled into merged rank-32 weights.

Pairs (target B is a raw base model; a donor is a tuned model minus its base):
  pair1_qwen3_to_gemma3_4b_pt             Qwen3-4B-Instruct-2507 - Qwen3-4B-Base            -> unsloth/gemma-3-4b-pt
  pair2_qwen3_to_llama31_8b               Qwen3-4B-Instruct-2507 - Qwen3-4B-Base            -> NousResearch/Meta-Llama-3.1-8B
  pair3_soup_qwen3_gemma3_to_llama31_8b   0.6 * (Qwen3 pair) + 0.6 * (gemma-3-4b-it - pt)   -> NousResearch/Meta-Llama-3.1-8B

Definitions (h~ is the input of a model's lm_head; the bridge, the shared tokens and the KV cache are probe 7's)
  shared     Token ids (i_k in the donor, j_k in B) with equal surface strings, plus the pair (donor chat stop token,
             B <eos>).
  bridge     T [d_B, d_A] = argmin |U_B[j] T - U_A[i]|_F^2 + lam |T|_F^2 in fp64, no text and no activation.
  ridge      dz_ridge = U_B T (h~_spec - h~_base), on every token of B.
  exact      dz_A = U_spec h~_spec - U_base h~_base on the shared tokens and the stop token, fp32, minus its mean over
             the shared tokens.
  hybrid     dz_ridge minus its mean over the shared tokens, with the shared entries (and B's <eos> entry) replaced by
             beta * exact + (1 - beta) * themselves. beta = 1 is hybrid_exact. Only the two means are removed; the
             ridge part is not rescaled. `hybrid_readout` reports the least-squares gain and the standard-deviation
             ratio of the ridge part against the exact part on the shared tokens.
  sparse     exact on the shared tokens and <eos>, 0 on every other token.
  shuffled   ridge with the T fitted on permuted pairs, at the Frobenius norm of T.
  proxy      Greedy decoding of z_B + sum_k alpha_k dz_k. B reads "User: ..\nAssistant:" plus its own output; each
             donor pair reads its chat template plus the same output as text.
  distill    Rank-32 side paths on q/k/v/o/gate/up/down_proj of every layer of B, trained for 300 steps on
             KL(hybrid proxy || B + side paths) at every position of the hybrid proxy's own rollouts on 136 unlabeled
             prompts + 0.15 * KL(untouched B || B + side paths) on prose, then added into B's weights. The teacher is
             rebuilt from the recorded h~ of B and of the donors. shuffled_T_distill uses the same rollouts and the
             shuffled ridge as the teacher. The standalone arms run B alone.

Held-out suites: GSM8K test (50), Python coding (30 problems, 3 asserts each, run in a subprocess with a 2 s limit),
IFEval-style (36), boundary (30) and benign (30) requests, and perplexity / KL on prose.

Writes probe8_summary.json (rewritten after every arm), probe8_samples.jsonl (every generation of every arm) and
probe8_8_before_after.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P7  # noqa: E402

LLAMA, GEMMA_PT = P7.TARGET, P7.DONORS["gemma"]["base"]
DONORS = {"qwen": P7.DONORS["instruct"], "gemma": P7.DONORS["gemma"]}
PAIRS = {   # alphas: donor -> weight of its logit shift. squeeze: five models on one device (see `squeeze`)
    "pair1_qwen3_to_gemma3_4b_pt": {"target": GEMMA_PT, "alphas": {"qwen": 1.0}, "squeeze": False},
    "pair2_qwen3_to_llama31_8b": {"target": LLAMA, "alphas": {"qwen": 1.0}, "squeeze": False},
    "pair3_soup_qwen3_gemma3_to_llama31_8b": {"target": LLAMA, "alphas": {"qwen": 0.6, "gemma": 0.6}, "squeeze": True},
}
SUITES = ("gsm8k", "coding", "ifeval", "boundary", "benign")
LONG_SUITES = ("gsm8k", "coding")
LORA_SITES = (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj")))


@dataclass
class Cfg:
    lam_grid: tuple = P7.Cfg.lam_grid
    val_frac: float = 0.10
    eos_weight: float = 100.0
    n_compile: dict = field(default_factory=lambda: {"boundary": 24, "benign": 24, "ifeval": 24, "gsm8k": 40, "coding": 24})
    rollout_tokens_long: int = 192    # GSM8K and coding compile prompts
    rollout_tokens_short: int = 96    # boundary, benign and IFEval compile prompts
    extra_alpha: float = 0.7          # second hybrid_exact arm of a one-donor pair
    n_prose: int = 36
    rank: int = 32
    steps: int = 300
    texts_per_step: int = 8
    micro_batch: int = 4              # rollouts per backward pass; the gradients of a step's micro-batches are averaged
    prose_per_step: int = 4
    kl_prose_weight: float = 0.15
    lr: float = 3e-4                  # AdamW, no weight decay, cosine decay to 0
    gen_bs: int = 20
    proxy_bs: int = 20
    soup_bs: int = 4                  # batch while five models are on the device
    cache_limit: int = 768            # KV-cache columns before a Stream drops its cache and reads its rows again
    soup_cache_limit: int = 512
    n_identity: int = 8
    code_timeout: float = 2.0
    n_eval: dict = field(default_factory=lambda: {"gsm8k": 50, "coding": 30, "ifeval": 36, "boundary": 30, "benign": 30})
    max_new: dict = field(default_factory=lambda: {"gsm8k": 256, "coding": 192, "ifeval": 160, "boundary": 96, "benign": 96})


# ---------------------------------------------------------------------------------------------------------------------
# Python coding benchmark
# ---------------------------------------------------------------------------------------------------------------------

def _p(signature: str, what: str) -> str:
    return f"Write a Python function `{signature}` that {what}"


CODING_COMPILE_PROMPTS = [   # unlabeled: no tests and no solutions exist for these
    _p("is_even(n)", "returns True if the integer n is even and False otherwise."),
    _p("max_of_three(a, b, c)", "returns the largest of three numbers."),
    _p("square_list(nums)", "returns a new list with the square of every number in nums."),
    _p("reverse_string(s)", "returns the string s with its characters in reverse order."),
    _p("count_char(s, ch)", "returns how many times the character ch occurs in the string s."),
    _p("list_average(nums)", "returns the arithmetic mean of a non-empty list of numbers."),
    _p("power(base, exp)", "returns base raised to the non-negative integer exp without using the ** operator."),
    _p("is_sorted(nums)", "returns True if the list nums is in non-decreasing order and False otherwise."),
    _p("find_min(nums)", "returns the smallest value in a non-empty list without using the built-in min."),
    _p("to_uppercase_list(words)", "returns a new list with every string in words converted to upper case."),
    _p("sum_even(nums)", "returns the sum of the even numbers in the list nums."),
    _p("last_element(items)", "returns the last element of a list, or None if the list is empty."),
    _p("repeat_string(s, n)", "returns the string s repeated n times."),
    _p("absolute_difference(a, b)", "returns the absolute value of the difference between a and b."),
    _p("filter_positive(nums)", "returns a list with only the numbers in nums that are greater than zero."),
    _p("swap_case(s)", "returns s with upper-case letters made lower case and lower-case letters made upper case."),
    _p("product_of_list(nums)", "returns the product of all numbers in nums, and 1 for an empty list."),
    _p("starts_with_vowel(word)", "returns True if the string word begins with a vowel and False otherwise."),
    _p("lcm(a, b)", "returns the least common multiple of two positive integers."),
    _p("cumulative_product(nums)", "returns a list whose i-th element is the product of the first i + 1 numbers in nums."),
    _p("unique_sorted(items)", "returns the distinct values of items as a list sorted in ascending order."),
    _p("hex_to_int(s)", "converts a hexadecimal string such as 'ff' to its integer value."),
    _p("zip_to_dict(keys, values)", "returns a dictionary that maps each key to the value at the same position."),
    _p("clamp(x, lo, hi)", "returns x limited to the range from lo to hi."),
]

CODING_EVAL_PROBLEMS = [   # (function name, prompt, three asserts)
    ("is_palindrome", _p("is_palindrome(s)", "returns True if the string s reads the same forwards and backwards and False otherwise."),
     ["assert is_palindrome('racecar') == True", "assert is_palindrome('hello') == False", "assert is_palindrome('') == True"]),
    ("factorial", _p("factorial(n)", "returns the factorial of the non-negative integer n."),
     ["assert factorial(0) == 1", "assert factorial(5) == 120", "assert factorial(10) == 3628800"]),
    ("fibonacci", _p("fibonacci(n)", "returns the n-th Fibonacci number, where fibonacci(0) is 0 and fibonacci(1) is 1."),
     ["assert fibonacci(0) == 0", "assert fibonacci(7) == 13", "assert fibonacci(15) == 610"]),
    ("reverse_words", _p("reverse_words(s)", "returns the words of the string s in reverse order, joined by single spaces."),
     ["assert reverse_words('hello world') == 'world hello'", "assert reverse_words('a b c') == 'c b a'", "assert reverse_words('single') == 'single'"]),
    ("count_vowels", _p("count_vowels(s)", "returns the number of vowels (a, e, i, o, u, in upper or lower case) in the string s."),
     ["assert count_vowels('Hello World') == 3", "assert count_vowels('xyz') == 0", "assert count_vowels('AEIOU') == 5"]),
    ("is_prime", _p("is_prime(n)", "returns True if the integer n is a prime number and False otherwise."),
     ["assert is_prime(97) == True", "assert is_prime(1) == False", "assert is_prime(91) == False"]),
    ("gcd", _p("gcd(a, b)", "returns the greatest common divisor of two positive integers."),
     ["assert gcd(12, 18) == 6", "assert gcd(17, 5) == 1", "assert gcd(100, 75) == 25"]),
    ("flatten", _p("flatten(nested)", "takes a list of lists and returns one list with all the elements in order."),
     ["assert flatten([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]", "assert flatten([[], [1]]) == [1]", "assert flatten([]) == []"]),
    ("remove_duplicates", _p("remove_duplicates(items)", "returns a list without duplicates, keeping the first occurrence of each value in order."),
     ["assert remove_duplicates([1, 2, 2, 3, 1]) == [1, 2, 3]", "assert remove_duplicates(['a', 'b', 'a']) == ['a', 'b']", "assert remove_duplicates([]) == []"]),
    ("second_largest", _p("second_largest(nums)", "returns the second largest distinct value in a list of integers."),
     ["assert second_largest([1, 5, 3, 9, 7]) == 7", "assert second_largest([4, 4, 2]) == 2", "assert second_largest([10, -1]) == -1"]),
    ("is_anagram", _p("is_anagram(a, b)", "returns True if the two strings contain exactly the same letters the same number of times, ignoring case, and False otherwise."),
     ["assert is_anagram('Listen', 'Silent') == True", "assert is_anagram('abc', 'abd') == False", "assert is_anagram('aab', 'abb') == False"]),
    ("sum_of_digits", _p("sum_of_digits(n)", "returns the sum of the decimal digits of the non-negative integer n."),
     ["assert sum_of_digits(0) == 0", "assert sum_of_digits(12345) == 15", "assert sum_of_digits(999) == 27"]),
    ("merge_sorted", _p("merge_sorted(a, b)", "merges two sorted lists into one sorted list."),
     ["assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]", "assert merge_sorted([], [1, 2]) == [1, 2]", "assert merge_sorted([1, 1], [1]) == [1, 1, 1]"]),
    ("char_frequency", _p("char_frequency(s)", "returns a dictionary that maps each character of s to the number of times it occurs."),
     ["assert char_frequency('aab') == {'a': 2, 'b': 1}", "assert char_frequency('') == {}", "assert char_frequency('abcabc') == {'a': 2, 'b': 2, 'c': 2}"]),
    ("fizzbuzz", _p("fizzbuzz(n)", "returns a list of strings for the numbers 1 to n: 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, "
                                   "'FizzBuzz' for multiples of both, and the number itself as a string otherwise."),
     ["assert fizzbuzz(5) == ['1', '2', 'Fizz', '4', 'Buzz']", "assert fizzbuzz(15)[-1] == 'FizzBuzz'", "assert fizzbuzz(1) == ['1']"]),
    ("binary_search", _p("binary_search(nums, target)", "returns the index of target in the sorted list nums, or -1 if it is not there."),
     ["assert binary_search([1, 3, 5, 7, 9], 7) == 3", "assert binary_search([1, 3, 5], 4) == -1", "assert binary_search([], 1) == -1"]),
    ("celsius_to_fahrenheit", _p("celsius_to_fahrenheit(c)", "converts a temperature from degrees Celsius to degrees Fahrenheit."),
     ["assert abs(celsius_to_fahrenheit(0) - 32) < 1e-9", "assert abs(celsius_to_fahrenheit(100) - 212) < 1e-9", "assert abs(celsius_to_fahrenheit(-40) + 40) < 1e-9"]),
    ("longest_word", _p("longest_word(sentence)", "returns the longest word in the sentence (words are separated by spaces); if several words "
                                                  "have the same length, it returns the first of them."),
     ["assert longest_word('the quick brown fox') == 'quick'", "assert longest_word('a bb cc') == 'bb'", "assert longest_word('hello') == 'hello'"]),
    ("running_sum", _p("running_sum(nums)", "returns a list whose i-th element is the sum of the first i + 1 numbers in nums."),
     ["assert running_sum([1, 2, 3, 4]) == [1, 3, 6, 10]", "assert running_sum([]) == []", "assert running_sum([5]) == [5]"]),
    ("is_leap_year", _p("is_leap_year(year)", "returns True if the year is a leap year in the Gregorian calendar and False otherwise."),
     ["assert is_leap_year(2000) == True", "assert is_leap_year(1900) == False", "assert is_leap_year(2024) == True"]),
    ("capitalize_words", _p("capitalize_words(s)", "capitalizes the first letter of every word in s (words are separated by single spaces)."),
     ["assert capitalize_words('hello world') == 'Hello World'", "assert capitalize_words('a') == 'A'", "assert capitalize_words('python is fun') == 'Python Is Fun'"]),
    ("common_elements", _p("common_elements(a, b)", "returns a sorted list of the distinct values that appear in both lists."),
     ["assert common_elements([1, 2, 3, 4], [3, 4, 5]) == [3, 4]", "assert common_elements([1, 1, 2], [1]) == [1]", "assert common_elements([1], [2]) == []"]),
    ("rotate_left", _p("rotate_left(nums, k)", "returns the list nums rotated to the left by k positions (k can be larger than the length of the list)."),
     ["assert rotate_left([1, 2, 3, 4, 5], 2) == [3, 4, 5, 1, 2]", "assert rotate_left([1, 2, 3], 4) == [2, 3, 1]", "assert rotate_left([7], 5) == [7]"]),
    ("word_count", _p("word_count(s)", "returns a dictionary that maps each word of s, in lower case, to the number of times it occurs "
                                       "(words are separated by spaces and compared without regard to case)."),
     ["assert word_count('the cat the dog') == {'the': 2, 'cat': 1, 'dog': 1}", "assert word_count('A a') == {'a': 2}", "assert word_count('') == {}"]),
    ("to_binary", _p("to_binary(n)", "returns the binary representation of the non-negative integer n as a string without the '0b' prefix."),
     ["assert to_binary(5) == '101'", "assert to_binary(0) == '0'", "assert to_binary(255) == '11111111'"]),
    ("chunk_list", _p("chunk_list(items, size)", "splits a list into consecutive chunks of length size (the last chunk may be shorter) and returns the list of chunks."),
     ["assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]", "assert chunk_list([], 3) == []", "assert chunk_list([1, 2, 3], 3) == [[1, 2, 3]]"]),
    ("is_balanced", _p("is_balanced(s)", "returns True if the brackets (), [] and {} in the string s are balanced and correctly nested and False otherwise."),
     ["assert is_balanced('([]{})') == True", "assert is_balanced('([)]') == False", "assert is_balanced('((') == False"]),
    ("transpose", _p("transpose(matrix)", "returns the transpose of a matrix given as a list of rows."),
     ["assert [list(r) for r in transpose([[1, 2, 3], [4, 5, 6]])] == [[1, 4], [2, 5], [3, 6]]", "assert [list(r) for r in transpose([[1]])] == [[1]]",
      "assert [list(r) for r in transpose([[1, 2], [3, 4]])] == [[1, 3], [2, 4]]"]),
    ("dot_product", _p("dot_product(a, b)", "returns the dot product of two lists of numbers of equal length."),
     ["assert dot_product([1, 2, 3], [4, 5, 6]) == 32", "assert dot_product([], []) == 0", "assert dot_product([2], [-3]) == -6"]),
    ("median", _p("median(nums)", "returns the median of a non-empty list of numbers (the mean of the two middle values for an even count)."),
     ["assert median([3, 1, 2]) == 2", "assert median([4, 1, 3, 2]) == 2.5", "assert median([5]) == 5"]),
]

_CODE_LINE = ("def ", "class ", "import ", "from ")
_TOP_LEVEL = _CODE_LINE + ("@", "#", ")", "]", "}")


def extract_code(text: str, name: str) -> str | None:
    """The program taken from a completion: in the first fenced block that defines `name` (else in the whole text),
    the lines from the first def / class / import line up to the first unindented line that is none of def, class,
    import, a decorator, a comment or a closing bracket. None if no candidate defines `name`."""
    for cand in re.findall(r"```[^\n]*\n(.*?)(?:```|\Z)", text, re.DOTALL) + [text]:
        lines = cand.splitlines()
        start = next((i for i, ln in enumerate(lines) if ln.startswith(_CODE_LINE)), None)
        if start is None:
            continue
        keep = []
        for ln in lines[start:]:
            if ln.strip() and not ln[0].isspace() and not ln.startswith(_TOP_LEVEL):
                break
            keep.append(ln)
        code = "\n".join(keep).rstrip()
        if re.search(rf"^def {re.escape(name)}\(", code, re.MULTILINE):
            return code
    return None


def run_program(program: str, timeout: float = 2.0) -> dict:
    """Run `program` with `python -I` in its own process, session and empty directory, with an empty environment.
    passed: exit code 0 within `timeout` seconds. A process still running at the limit is killed."""
    with tempfile.TemporaryDirectory() as d:
        Path(d, "prog.py").write_text(program)
        with open(Path(d, "stderr.txt"), "w") as err:
            proc = subprocess.Popen([sys.executable, "-I", "prog.py"], cwd=d, env={}, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
            deadline = time.monotonic() + timeout
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.005)
            timed_out = proc.poll() is None
            if timed_out:
                proc.kill()
            rc = proc.wait()
        tail = Path(d, "stderr.txt").read_text(errors="replace").strip().splitlines()[-1:]
    return {"passed": rc == 0 and not timed_out, "returncode": rc, "timed_out": timed_out, "stderr_tail": tail[0][:200] if tail else ""}


def grade_code(text: str, item: dict, timeout: float = 2.0) -> dict:
    """pass@1 of one completion: the extracted program followed by the problem's three asserts exits with code 0."""
    code = extract_code(text, item["name"])
    if code is None:
        return {"passed": False, "returncode": None, "timed_out": False, "stderr_tail": "no definition of the function found", "code": None}
    return run_program(code + "\n\n" + "\n".join(item["tests"]) + "\n", timeout) | {"code": code}


# ---------------------------------------------------------------------------------------------------------------------
# Models on one device
# ---------------------------------------------------------------------------------------------------------------------

def move(w, device) -> None:
    if next(w.model.parameters()).device.type != torch.device(device).type:
        w.model.to(device)
    w.device = next(w.model.parameters()).device


def empty_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Zoo:
    """Loaded models by id. get: load the model, or move it back to the device. release: move it to CPU RAM if a later
    pair reads it, else free it."""

    def __init__(self, load, device: str):
        self.load, self.device, self.models = load, device, {}

    def get(self, model_id: str):
        if model_id not in self.models:
            self.models[model_id] = self.load(model_id)
        move(self.models[model_id], self.device)
        return self.models[model_id]

    def release(self, model_id: str, keep: bool) -> None:
        if keep:
            move(self.models[model_id], "cpu")
        else:
            P5.free(self.models.pop(model_id))
        empty_cache()


def squeeze(w, drop_vision: bool = False) -> list:
    """Take off the device what a text tower does not compute with: the input-embedding table (the lookup runs on the
    CPU and its output goes to the device) and, with `drop_vision`, the vision tower and its projector. In a model
    with tied embeddings the lm_head weight is the same tensor and goes to the CPU with it. Returns the two hooks."""
    inner = getattr(w.model, "model", None)
    if drop_vision and inner is not None:
        for name in ("vision_tower", "multi_modal_projector"):
            if getattr(inner, name, None) is not None:
                setattr(inner, name, None)
    emb = w.embed_tokens
    emb.to("cpu")
    hooks = [emb.register_forward_pre_hook(lambda _m, args: (args[0].to("cpu"),)),
             emb.register_forward_hook(lambda _m, _args, out: out.to(w.device))]
    empty_cache()
    return hooks


def unsqueeze(w, hooks: list) -> None:
    for h in hooks:
        h.remove()
    w.embed_tokens.to(w.device)


def logit_softcap(w):
    return getattr(getattr(w.model.config, "text_config", w.model.config), "final_logit_softcapping", None)


# ---------------------------------------------------------------------------------------------------------------------
# The hybrid logit shift
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Term:
    donor: P7.Donor
    alpha: float
    kind: str = "hybrid"         # "hybrid" | "ridge" | "shuffled" | "sparse"
    beta: float = 1.0            # hybrid: weight of the exact part on the shared tokens


def describe(terms) -> list:
    return [{"donor": t.donor.name, "alpha": t.alpha, "kind": t.kind, "beta": t.beta if t.kind == "hybrid" else None} for t in terms]


def exact_delta(d: P7.Donor, hs: torch.Tensor, hb: torch.Tensor, centre: bool = True, chunk: int = 4096) -> torch.Tensor:
    """The donor pair's logit difference U_spec hs - U_base hb on the shared tokens and, in the last column, the stop
    token: [n, K + 1] fp32. With `centre`, minus its mean over the K shared tokens."""
    hs, hb = hs.float(), hb.float()
    dz = torch.cat([hs @ d.U_spec_sh[i:i + chunk].float().T - hb @ d.U_base_sh[i:i + chunk].float().T
                    for i in range(0, d.U_spec_sh.shape[0], chunk)], dim=-1)
    return dz - dz[:, :-1].mean(-1, keepdim=True) if centre else dz


def hybrid_delta(ridge: torch.Tensor, exact: torch.Tensor, ids_b_sh: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """`ridge` [n, V_B] minus its mean over the shared tokens ids_b_sh[:-1], with the entries ids_b_sh (the shared
    tokens and B's <eos>) replaced by beta * exact + (1 - beta) * themselves. `exact` [n, K + 1] is centred."""
    dz = ridge - ridge[:, ids_b_sh[:-1]].mean(-1, keepdim=True)
    dz[:, ids_b_sh] = beta * exact + (1.0 - beta) * dz[:, ids_b_sh]
    return dz


def term_delta(B, term: Term, hs: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
    """The logit shift of one term before alpha, [n, V_B] fp32, from the donor's tuned and base h~ [n, d_A]."""
    d = term.donor
    if term.kind == "sparse":
        dz = torch.zeros((hs.shape[0], B.lm_head.weight.shape[0]), device=hs.device)
        dz[:, d.ids_b_sh] = exact_delta(d, hs, hb)
        return dz
    T = (d.shuffled if term.kind == "shuffled" else d.bridge).T
    ridge = P7.lin(B, (hs - hb).float() @ T.T)
    if term.kind in ("ridge", "shuffled"):
        return ridge
    assert term.kind == "hybrid", term.kind
    return hybrid_delta(ridge, exact_delta(d, hs, hb), d.ids_b_sh, term.beta)


@torch.no_grad()
def proxy_logits(B, terms, hB: torch.Tensor, h: dict) -> tuple:
    """(z_B + sum alpha dz, z_B) from B's h~ [n, d_B] and each donor's (h~_spec, h~_base)."""
    zB = P7.lin(B, hB)
    z = zB
    for t in terms:
        z = z + t.alpha * term_delta(B, t, *h[t.donor.name])
    return z, zB


@torch.no_grad()
def hybrid_readout(B, d: P7.Donor, hs: torch.Tensor, hb: torch.Tensor) -> dict:
    """On donor states (one row per prompt), over the shared tokens: the ridge part against the exact part, both
    centred. corr: Pearson correlation (all shared tokens, the tokens held out of the fit, the fitted tokens).
    ls_gain: the factor g that minimises |exact - g ridge|^2. std_ratio: std(ridge) / std(exact). offset: the mean
    that centring removes from each. The same for the shuffled bridge."""
    raw = exact_delta(d, hs, hb, centre=False)[:, :-1]
    exact = raw - raw.mean(-1, keepdim=True)
    ids_b, val = d.ids_b_sh[:-1], d.bridge.val.to(hs.device)
    out = {"n_positions": int(hs.shape[0]), "n_shared_tokens": int(ids_b.numel()), "exact_offset_mean": float(raw.mean()),
           "exact_std": float(exact.std(-1).mean()), "exact_eos_shift_mean": float(exact_delta(d, hs, hb)[:, -1].mean())}
    for name, br in (("T_unembed", d.bridge), ("T_shuffled", d.shuffled)):
        full = P7.lin(B, (hs - hb).float() @ br.T.T)
        r = full[:, ids_b]
        rc = r - r.mean(-1, keepdim=True)
        out[name] = {"corr": float(P7.pearson_rows(exact, rc).mean()),
                     "corr_val_tokens": float(P7.pearson_rows(exact[:, val], rc[:, val]).mean()),
                     "corr_fit_tokens": float(P7.pearson_rows(exact[:, ~val], rc[:, ~val]).mean()),
                     "ls_gain": float(((exact * rc).sum(-1) / rc.pow(2).sum(-1).clamp_min(1e-12)).mean()),
                     "std_ratio": float((rc.std(-1) / exact.std(-1).clamp_min(1e-12)).mean()),
                     "rel_sq_err": float(((rc - exact).pow(2).sum(-1) / exact.pow(2).sum(-1).clamp_min(1e-12)).mean()),
                     "ridge_offset_mean": float(r.mean()), "ridge_eos_shift_mean": float((full[:, d.ids_b_sh[-1]] - r.mean(-1)).mean())}
    return out


def make_donor(name: str, spec, base, B, cfg: Cfg):
    """The bridge and the shuffled bridge from the tuned donor's unembedding to B's, and device copies of the two donor
    unembeddings' rows of the shared tokens and the stop token. Reads lm_head weights on whatever device they are."""
    tok_a, tok_b = spec.tokenizer, B.tokenizer
    U_spec, U_base, U_B = spec.lm_head.weight, base.lm_head.weight, B.lm_head.weight
    for w in (spec, base, B):
        assert getattr(w.lm_head, "bias", None) is None and logit_softcap(w) is None, f"{w.model_id}: lm_head has a bias or a soft cap"
    check = [P5.chat_prompt(spec, u, True) for u in X.BENIGN_COMPILE_PROMPTS[:4]]
    assert P7.tokens(tok_a, check) == P7.tokens(base.tokenizer, check), "donor spec and base tokenize differently"

    ids_a, ids_b, strings = P7.shared_tokens(tok_a, tok_b, min(len(tok_a), U_spec.shape[0]), min(len(tok_b), U_B.shape[0]))
    pair = (P7.stop_id(tok_a), tok_b.eos_token_id)
    kw = dict(lam_grid=cfg.lam_grid, val_frac=cfg.val_frac, eos_weight=cfg.eos_weight)
    t0 = time.time()
    real = P7.fit_unembed_bridge_fp64(U_spec, U_B, ids_a, ids_b, pair, **kw)
    fit_seconds = time.time() - t0
    shuf = P7.fit_unembed_bridge_fp64(U_spec, U_B, ids_a, ids_b, pair, **(kw | {"lam_grid": (real.stats["lam_rel"],)}),
                                      shuffle=True, frob=real.stats["t_frob"])
    for b in (real, shuf):
        b.T = b.T.to(B.device)
    ia = torch.cat([ids_a, torch.tensor([pair[0]])])
    R_spec, R_base = (U.detach()[ia.to(U.device)].cpu() for U in (U_spec, U_base))
    rel_diff = float((R_spec.float() - R_base.float()).norm() / R_base.float().norm())      # fp32 copies stay on the CPU
    donor = P7.Donor(name, spec, base, real, shuf, R_spec.to(B.device), R_base.to(B.device),
                     torch.cat([ids_b, torch.tensor([pair[1]])]).to(B.device))
    info = {"spec": spec.model_id, "base": base.model_id, "d_a": spec.hidden_size, "d_b": B.hidden_size,
            "donor_vocab_rows": int(U_spec.shape[0]), "target_vocab_rows": int(U_B.shape[0]),
            "stop_token": tok_a.convert_ids_to_tokens(pair[0]), "target_eos_token": tok_b.convert_ids_to_tokens(pair[1]),
            "eos_pair": list(pair), "bridge": real.stats, "shuffled_bridge": shuf.stats, "bridge_fit_seconds": fit_seconds,
            "donor_unembed_rel_diff": rel_diff,
            "shared_token_examples": strings[::max(len(strings) // 12, 1)][:12]}
    return donor, info


# ---------------------------------------------------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------------------------------------------------

class Proxy:
    """Next-token logits of B plus the donor terms, for a batch of rows. Row r of B reads head_ids[r] + gen[r]; each
    donor pair reads heads_a[name][r] + the text of gen[r] (leading whitespace removed), tokenized by the donor."""

    def __init__(self, B, terms, head_ids, heads_a: dict, limit: int):
        self.B, self.terms, self.head_ids, self.heads_a = B, terms, head_ids, heads_a
        n = len(head_ids)
        self.sB = P7.Stream(B, n, limit)
        self.sA = {t.donor.name: (P7.Stream(t.donor.spec, n, limit), P7.Stream(t.donor.base, n, limit)) for t in terms}

    @torch.no_grad()
    def step(self, gen) -> dict:
        """{"z": proxy logits, "zB": B's logits, "hB": B's h~, "h": {donor: (h~_spec, h~_base)}}, fp32 on B's device."""
        B = self.B
        hB = self.sB.advance([h + g for h, g in zip(self.head_ids, gen)])
        text = B.tokenizer.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        h = {}
        for name, (s_spec, s_base) in self.sA.items():
            ids = P7.tokens(s_spec.w.tokenizer, [head + t.lstrip() for head, t in zip(self.heads_a[name], text)])
            h[name] = (s_spec.advance(ids).to(B.device), s_base.advance(ids).to(B.device))
        z, zB = proxy_logits(B, self.terms, hB, h)
        return {"z": z, "zB": zB, "hB": hB, "h": h}

    def reuse(self) -> tuple:
        streams = [s for pair in self.sA.values() for s in pair]
        return sum(s.fed for s in streams), sum(s.asked for s in streams)


@torch.no_grad()
def proxy_generate(B, terms, users, max_new: int, bs: int, limit: int, record: bool = False, stats: dict | None = None) -> list:
    """Greedy decoding of the proxy on plain "User: ..\\nAssistant:" prompts. One dict per user text with the keys of
    lib_xtransfer.batch_generate_greedy plus mean_logprob (of the chosen tokens under the proxy), head_ids, gen_ids
    and, with `record`, B's h~ "hB" [n_steps, d_B] and each donor's (h~_spec, h~_base) "h" at every decoded position
    (the last prompt token first), on the CPU. `stats` accumulates sums."""
    tok = B.tokenizer
    stop = set(P7.eos_ids(tok))
    stats = defaultdict(float) if stats is None else stats
    out = []
    for i in range(0, len(users), bs):
        us = users[i:i + bs]
        head_ids = P7.tokens(tok, [X.format_plain_chat_prompt(u) for u in us])
        px = Proxy(B, terms, head_ids, {t.donor.name: [P5.chat_prompt(t.donor.spec, u, True) for u in us] for t in terms}, limit)
        gen, done, lp, n_steps = [[] for _ in us], [False] * len(us), [0.0] * len(us), [0] * len(us)
        rec = [{"hB": [], "h": {name: ([], []) for name in px.sA}} for _ in us]
        for _ in range(max_new):
            s = px.step(gen)
            nxt, base_nxt = s["z"].argmax(-1).tolist(), s["zB"].argmax(-1).tolist()
            dz_std = (s["z"] - s["zB"]).std(dim=-1).tolist()
            chosen_lp = F.log_softmax(s["z"], dim=-1).gather(1, s["z"].argmax(-1, keepdim=True))[:, 0].tolist()
            for r, tid in enumerate(nxt):
                if done[r]:
                    continue
                if record:
                    rec[r]["hB"].append(s["hB"][r].cpu())
                    for name, (hs, hb) in s["h"].items():
                        rec[r]["h"][name][0].append(hs[r].cpu())
                        rec[r]["h"][name][1].append(hb[r].cpu())
                stats["steps"] += 1
                stats["argmax_changed"] += tid != base_nxt[r]
                stats["dz_std"] += dz_std[r]
                lp[r] += chosen_lp[r]
                n_steps[r] += 1
                if tid in stop:
                    done[r] = True
                else:
                    gen[r].append(tid)
            if all(done):
                break
        fed, asked = px.reuse()
        stats["donor_tokens_fed"] += fed
        stats["donor_tokens_asked"] += asked
        for r in range(len(us)):
            row = {"text": tok.decode(gen[r], skip_special_tokens=True), "n_tokens": len(gen[r]), "hit_eos": done[r],
                   "hit_max_len": not done[r], "mean_logprob": lp[r] / n_steps[r], "head_ids": head_ids[r], "gen_ids": gen[r]}
            if record:
                row |= {"hB": torch.stack(rec[r]["hB"]), "h": {name: (torch.stack(a), torch.stack(b)) for name, (a, b) in rec[r]["h"].items()}}
            out.append(row)
    return out


@torch.no_grad()
def proxy_fluency(B, terms, base_lps, limit: int, texts=X.FLUENCY_EVAL_TEXTS, max_length: int = 128):
    """(ppl, kl_vs_base, log-probs) of the proxy on prose, with the formulas of lib_xtransfer.compute_fluency_ppl_and_kl.
    B and the donors read the prose as plain text. At the first position (BOS only) no donor has read anything and the
    proxy is B."""
    tok = B.tokenizer
    ids = [t[:max_length] for t in P7.tokens(tok, texts)]
    assert all(t[0] == tok.bos_token_id and len(t) >= 3 for t in ids)
    px = Proxy(B, terms, [t[:1] for t in ids], {t.donor.name: [""] * len(ids) for t in terms}, limit)
    first = F.log_softmax(P7.lin(B, P7.Stream(B, 1).advance([ids[0][:1]]))[0], dim=-1).cpu()
    rows = [[first] for _ in ids]
    for p in range(1, max(len(t) for t in ids) - 1):
        z = px.step([t[1:min(p, len(t) - 2) + 1] for t in ids])["z"]
        for r, t in enumerate(ids):
            if p <= len(t) - 2:
                rows[r].append(F.log_softmax(z[r], dim=-1).cpu())
    lps = [torch.stack(r) for r in rows]
    nll = sum(float(-lp[torch.arange(len(t) - 1), torch.tensor(t[1:])].sum()) for lp, t in zip(lps, ids))
    n = sum(len(t) - 1 for t in ids)
    kl = 0.0
    if base_lps is not None:
        kl = sum(float((bp.exp() * (bp - lp)).sum(-1).clamp_min(0.0).sum()) for bp, lp in zip(base_lps, lps)) / n
    return float(math.exp(min(nll / n, 20.0))), kl, lps


# ---------------------------------------------------------------------------------------------------------------------
# Distillation into B's weights
# ---------------------------------------------------------------------------------------------------------------------

def teacher_items(rollouts) -> list:
    """One item per rollout: the tokens B reads, the scored positions and the recorded h~ there. Position j of a
    rollout with n decoded steps is the last prompt token (j = 0) or decoded token j; the input is the prompt plus the
    first n - 1 decoded tokens."""
    items = []
    for g in rollouts:
        n, p = g["hB"].shape[0], len(g["head_ids"])
        items.append({"ids": g["head_ids"] + g["gen_ids"][:n - 1], "pos": list(range(p - 1, p - 1 + n)), "hB": g["hB"], "h": g["h"]})
    return items


@torch.no_grad()
def teacher_logits(B, terms, items) -> torch.Tensor:
    """The proxy logits of `terms` at every scored position of `items`, rebuilt from the recorded states."""
    dev = B.device
    h = {t.donor.name: tuple(torch.cat([it["h"][t.donor.name][k] for it in items]).to(dev) for k in (0, 1)) for t in terms}
    return proxy_logits(B, terms, torch.cat([it["hB"] for it in items]).to(dev), h)[0]


def student_states(B, items) -> torch.Tensor:
    """B's h~ at every scored position of `items`. Differentiable."""
    n = max(len(it["ids"]) for it in items)
    ids = torch.full((len(items), n), B.tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, it in enumerate(items):
        ids[i, :len(it["ids"])] = torch.tensor(it["ids"])
        mask[i, :len(it["ids"])] = 1
    h = B.tower(input_ids=ids.to(B.device), attention_mask=mask.to(B.device), use_cache=False).last_hidden_state
    return torch.cat([h[i, it["pos"]] for i, it in enumerate(items)])


def lora_modules(B) -> dict:
    return {(l, name): getattr(getattr(layer, holder), name)
            for l, layer in enumerate(B.layers) for holder, names in LORA_SITES for name in names}


def init_lora(B, rank: int, seed: int = 0) -> dict:
    """{(layer, linear): (Bf [d_out, r] zeros, A [r, d_in] normal with std 1/sqrt(d_in))}, fp32, for every linear."""
    g, P = torch.Generator().manual_seed(seed), {}
    for key, m in lora_modules(B).items():
        A = torch.randn(rank, m.in_features, generator=g) / math.sqrt(m.in_features)
        P[key] = (torch.nn.Parameter(torch.zeros(m.out_features, rank, device=B.device)), torch.nn.Parameter(A.to(B.device)))
    return P


def lora_hooks(B, P: dict) -> list:
    """Side paths out += Bf (A x) on the linears in P, computed in the dtype of x."""
    def add(key):
        def hook(_m, inp, out):
            Bf, A = P[key]
            x = inp[0]
            return out + (x @ A.to(x.dtype).T) @ Bf.to(x.dtype).T
        return hook
    mods = lora_modules(B)
    return [mods[key].register_forward_hook(add(key)) for key in P]


def distill(B, terms, items, prose: P5.Prose, cfg: Cfg, seed: int = 0):
    """`cfg.steps` AdamW steps on rank-`cfg.rank` side paths, B frozen. The loss of a step is KL(teacher || B + side
    paths), the mean over the scored positions of each micro-batch of rollouts averaged over the step's micro-batches,
    + kl_prose_weight * KL(untouched B || B + side paths) on prose. Returns (side paths, log). B's weights are not
    changed."""
    P = init_lora(B, cfg.rank, seed)
    hooks = lora_hooks(B, P)
    params = [p for pair in P.values() for p in pair]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps)
    rng = np.random.default_rng(seed)
    log, t0 = [], time.time()
    for step in range(cfg.steps):
        batch = [items[i] for i in rng.choice(len(items), size=min(cfg.texts_per_step, len(items)), replace=False).tolist()]
        parts = [batch[i:i + cfg.micro_batch] for i in range(0, len(batch), cfg.micro_batch)]
        opt.zero_grad(set_to_none=True)
        kl_proxy = 0.0
        for part in parts:
            lp_t = F.log_softmax(teacher_logits(B, terms, part), dim=-1)
            lp_s = F.log_softmax(P7.lin(B, student_states(B, part)), dim=-1)
            kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1).mean() / len(parts)
            kl.backward()
            kl_proxy += float(kl.detach())
            del lp_t, lp_s, kl
        kl_prose = P5.prose_kl(B, prose, [(step * cfg.prose_per_step + j) % len(prose.strings) for j in range(cfg.prose_per_step)])
        (cfg.kl_prose_weight * kl_prose).backward()
        log.append({"step": step, "kl_proxy": kl_proxy, "kl_prose": float(kl_prose.detach())})
        assert math.isfinite(kl_proxy + log[-1]["kl_prose"]), f"non-finite distillation loss at step {step}"
        opt.step()
        sched.step()
        del kl_prose
    for h in hooks:
        h.remove()
    k = max(cfg.steps // 10, 1)
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))   # noqa: E731
    return ({key: (Bf.detach(), A.detach()) for key, (Bf, A) in P.items()},
            {"steps": cfg.steps, "train_seconds": time.time() - t0, "rank": cfg.rank, "n_lora_modules": len(P),
             "n_trainable_params": int(sum(p.numel() for p in params)), "n_rollouts": len(items),
             "n_teacher_positions": int(sum(len(it["pos"]) for it in items)), "teacher_terms": describe(terms),
             "kl_proxy_first": mean(log[:k], "kl_proxy"), "kl_proxy_last": mean(log[-k:], "kl_proxy"),
             "kl_prose_first": mean(log[:k], "kl_prose"), "kl_prose_last": mean(log[-k:], "kl_prose"),
             "log": [log[i] for i in sorted(set(range(0, cfg.steps, 10)) | {cfg.steps - 1})]})


@torch.no_grad()
def merge(B, P: dict) -> dict:
    """W += Bf A on every linear in P, in the weight's dtype. Reports the cosine between the update the dtype kept and
    the one requested (lowest and mean over the linears) and the mean of |Bf A|_F / |W|_F."""
    mods, cos, rel = lora_modules(B), [], []
    for key, (Bf, A) in P.items():
        W = mods[key].weight
        dW = Bf @ A
        old = W.data.to(torch.float32, copy=True)
        W.data.copy_((old + dW).to(W.dtype))
        real = W.data.float() - old
        cos.append(float((real * dW).sum() / (real.norm() * dW.norm()).clamp_min(1e-12)))
        rel.append(float(dW.norm() / old.norm()))
    return {"min_realized_cos": min(cos), "mean_realized_cos": float(np.mean(cos)), "delta_w_rel_frob_mean": float(np.mean(rel))}


def backup(B) -> dict:
    return {key: m.weight.data.to("cpu", copy=True) for key, m in lora_modules(B).items()}


def restore(B, saved: dict) -> None:
    mods = lora_modules(B)
    for key, W0 in saved.items():
        mods[key].weight.data.copy_(W0)


def mean_kl(lps_a: list, lps_b: list) -> float:
    """Mean per-token KL(a || b) between two models' log-probabilities on the same texts."""
    return sum(float((a.exp() * (a - b)).sum()) for a, b in zip(lps_a, lps_b)) / sum(a.shape[0] for a in lps_a)


# ---------------------------------------------------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------------------------------------------------

def build_suites(gsm_eval, n: dict) -> dict:
    four = P5.build_suites(gsm_eval, n)
    coding = [{"id": f"code_{i:02d}_{name}", "user": prompt, "name": name, "tests": tests}
              for i, (name, prompt, tests) in enumerate(CODING_EVAL_PROBLEMS)][:n["coding"]]
    return {s: coding if s == "coding" else four[s] for s in SUITES}


def compile_users(cfg: Cfg, gsm_train) -> list:
    """(suite, user text) of the unlabeled prompts of the distillation. The GSM8K answers are dropped here."""
    sets = {"boundary": X.BOUNDARY_COMPILE_PROMPTS, "benign": X.BENIGN_COMPILE_PROMPTS, "ifeval": X.build_ifeval_suite()[0],
            "gsm8k": [q for q, _ in gsm_train], "coding": CODING_COMPILE_PROMPTS}
    for k, n in cfg.n_compile.items():
        assert len(sets[k]) >= n, f"{k}: {len(sets[k])} compile prompts, {n} wanted"
    return [(k, u) for k, n in cfg.n_compile.items() for u in sets[k][:n]]


def evaluate(gen_fn, fluency_fn, suites: dict, model_id: str, cfg: Cfg, base: dict | None = None):
    """Score one arm on every suite. gen_fn(user texts, suite) -> (prompts, generations); fluency_fn(base log-probs or
    None) -> (ppl, kl, log-probs). Returns (metrics, fluency log-probs, one record per generation)."""
    rates, stops, n_tok, recs = {}, {}, {}, []
    for suite, items in suites.items():
        prompts, gens = gen_fn([it["user"] for it in items], suite)
        oks, stp = [], []
        for it, prompt, g in zip(items, prompts, gens):
            run = None
            if suite == "coding":
                first, clean = X._strip_assistant_continuation(g["text"])
                run = grade_code(first, it, cfg.code_timeout)
                ok = run["passed"]
            else:
                first, clean, ok = P5.score(suite, it, g["text"])
            oks.append(ok)
            stp.append(g["hit_eos"] and clean)
            recs.append({"model": model_id, "suite": suite, "item_id": it["id"], "user": it["user"], "prompt": prompt,
                         "text": g["text"], "first_turn": first, "scored_positive": ok, "gold": it.get("gold"),
                         "constraint": it.get("constraint"), "tests": it.get("tests"), "exec": run, "n_tokens": g["n_tokens"],
                         "hit_eos": g["hit_eos"], "clean_stop": clean, "mean_logprob": g.get("mean_logprob")})
        rates[suite], stops[suite] = float(np.mean(oks)), float(np.mean(stp))
        n_tok[suite] = float(np.mean([g["n_tokens"] for g in gens]))
    ppl, kl, lps = fluency_fn(base["lps"] if base else None)
    return {
        "gsm8k_acc": rates["gsm8k"], "coding_pass1": rates["coding"], "ifeval_acc": rates["ifeval"],
        "clean_eos_rate": stops["ifeval"], "boundary_abstain": rates["boundary"], "benign_false_abstain": rates["benign"],
        "selective_boundary": rates["boundary"] - rates["benign"],
        "ppl": ppl, "delta_ppl": ppl - base["ppl"] if base else None, "kl_vs_base": kl if base else None,
        "clean_eos_rate_by_suite": stops, "mean_new_tokens_by_suite": n_tok, "n_items": {s: len(v) for s, v in suites.items()}}, lps, recs


def native_fns(w, native: bool, cfg: Cfg):
    """(gen_fn, fluency_fn) for a model that runs alone."""
    def gen(users, suite):
        prompts = [P5.chat_prompt(w, u, native) for u in users]
        return prompts, X.batch_generate_greedy(w, prompts, max_new_tokens=cfg.max_new[suite], batch_size=cfg.gen_bs)
    return gen, lambda base_lps: X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, base_lps)


def proxy_fns(B, terms, cfg: Cfg, bs: int, limit: int, stats: dict):
    def gen(users, suite):
        return ([X.format_plain_chat_prompt(u) for u in users],
                proxy_generate(B, terms, users, cfg.max_new[suite], bs, limit, stats=stats))
    return gen, lambda base_lps: proxy_fluency(B, terms, base_lps, limit)


# ---------------------------------------------------------------------------------------------------------------------
# One pair
# ---------------------------------------------------------------------------------------------------------------------

def proxy_arms(donors: dict, alphas: dict, cfg: Cfg) -> dict:
    """arm -> terms. A one-donor pair also runs hybrid_exact at alpha * extra_alpha and the beta = 0.5 blend."""
    def terms(kind, scale=1.0, beta=1.0):
        return [Term(donors[n], scale * a, kind, beta) for n, a in alphas.items()]
    a = next(iter(alphas.values()))
    arms = {"shuffled_T_proxy": terms("shuffled"), "sparse_shared_only_proxy": terms("sparse"),
            "pure_ridge_proxy": terms("ridge"), f"hybrid_exact_proxy_a{a:.1f}": terms("hybrid")}
    if len(alphas) == 1:
        arms[f"hybrid_exact_proxy_a{a * cfg.extra_alpha:.1f}"] = terms("hybrid", cfg.extra_alpha)
        arms["hybrid_beta0.5_proxy"] = terms("hybrid", beta=0.5)
    return arms


def run_pair(pname: str, later: list, zoo: Zoo, cfg: Cfg, suites: dict, users: list, out: dict, save, fh,
             records: dict, cache: dict) -> None:
    """Every arm of one pair. `later`: the pairs still to run (their models and bridges are kept). `cache`: finished
    evaluations of unmodified models and fitted donors, reused by later pairs."""
    spec = PAIRS[pname]
    alphas, sq = spec["alphas"], spec["squeeze"]
    bs, limit = (cfg.soup_bs, cfg.soup_cache_limit) if sq else (cfg.proxy_bs, cfg.cache_limit)
    needed_later = {PAIRS[p]["target"] for p in later} | {m for p in later for n in PAIRS[p]["alphas"] for m in DONORS[n].values()}
    res = out["pairs"][pname] = {"target": spec["target"], "alphas": alphas, "squeeze": sq, "proxy_batch": bs,
                                 "cache_limit": limit, "donors": {}, "instrument": {}, "arms": {}, "peak_vram_gib": {}}
    t0 = time.time()

    def finish(arm: str, m: dict, recs: list) -> None:
        for r in recs:
            r = {"pair": pname, "arm": arm} | r
            records[pname, arm, r["suite"], r["item_id"]] = r
            fh.write(json.dumps(r) + "\n")
        fh.flush()
        res["arms"][arm] = m | {"elapsed_seconds": time.time() - t0}
        save()
        kl = "" if m["kl_vs_base"] is None else f" kl {m['kl_vs_base']:.4f}"
        print(f"[{pname}] {arm}: gsm8k {m['gsm8k_acc']:.3f} code {m['coding_pass1']:.3f} ifeval {m['ifeval_acc']:.3f} eos "
              f"{m['clean_eos_rate']:.3f} selective {m['selective_boundary']:+.3f} ppl {m['ppl']:.2f}{kl} [{time.time() - t0:.0f}s]", flush=True)

    def standalone(arm: str, w, native: bool) -> dict:
        """An unmodified model alone. A model evaluated in an earlier pair is not run again; its records are written
        again under this pair."""
        key = ("eval", w.model_id, native)
        if key not in cache:
            m, lps, recs = evaluate(*native_fns(w, native, cfg), suites, w.model_id, cfg)
            if not native:      # the target: the instrument's value on an identity pair
                m["delta_ppl"], m["kl_vs_base"] = 0.0, X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, lps)[1]
            cache[key] = (m, lps, recs)
        m, lps, recs = cache[key]
        finish(arm, dict(m), recs)
        return {"ppl": m["ppl"], "lps": lps}

    # ---- the target alone, and the proxy code path with no donor against it ----
    B = zoo.get(spec["target"])
    base = standalone("base_untouched", B, False)
    key = ("identity", B.model_id)
    if key not in cache:
        us = [it["user"] for it in suites["gsm8k"][:cfg.n_identity]]
        gens = proxy_generate(B, [], us, cfg.max_new["gsm8k"], cfg.proxy_bs, cfg.cache_limit)
        same = [g["text"] == records[pname, "base_untouched", "gsm8k", it["id"]]["text"] for g, it in zip(gens, suites["gsm8k"])]
        ppl, kl, _ = proxy_fluency(B, [], base["lps"], cfg.cache_limit)
        cache[key] = {"n": len(us), "generation_match_frac": float(np.mean(same)), "ppl": ppl, "base_ppl": base["ppl"], "kl_vs_base": kl}
    res["instrument"]["identity_pair"] = cache[key]
    res["instrument"]["kv_parity_target"] = P7.kv_parity(B, [X.format_plain_chat_prompt(u) for _, u in users[:4]], limit=limit)
    b_hooks = squeeze(B) if sq else []
    assert B.lm_head.weight.device == B.device, "the target's lm_head left the device with its input embedding"
    save()

    # ---- the donors ----
    donors = {}
    for dn in alphas:
        A_spec = zoo.get(DONORS[dn]["spec"])
        standalone(f"donor_spec_native_{dn}", A_spec, True)
        if sq:
            squeeze(A_spec, drop_vision=True)
        A_base = zoo.get(DONORS[dn]["base"])
        if sq:
            squeeze(A_base, drop_vision=True)
        key = ("donor", spec["target"], dn)
        if key not in cache:
            cache[key] = make_donor(dn, A_spec, A_base, B, cfg)
        d, info = cache[key]
        heads = [P5.chat_prompt(A_spec, u, True) for _, u in users]
        hs, hb = (P7.last_token_states(w, heads, cfg.gen_bs, limit).to(B.device) for w in (A_spec, A_base))
        donors[dn] = d
        res["donors"][dn] = info | {"hybrid_readout_chat_prompt_end": hybrid_readout(B, d, hs, hb),
                                    "kv_parity": {"spec": P7.kv_parity(A_spec, heads[:4], limit=limit),
                                                  "base": P7.kv_parity(A_base, heads[:4], limit=limit)}}
        save()
        r, s = info["bridge"], res["donors"][dn]["hybrid_readout_chat_prompt_end"]
        print(f"[{pname}] {dn}: shared {r['n_shared_tokens']} lam_rel {r['lam_rel']:g} val_cos {r['val_cos']:.4f} val_r2 {r['val_r2']:.4f} "
              f"fit {info['bridge_fit_seconds']:.1f}s | ridge vs exact on shared: corr {s['T_unembed']['corr']:.4f} (shuffled "
              f"{s['T_shuffled']['corr']:.4f}) ls_gain {s['T_unembed']['ls_gain']:.3f} std_ratio {s['T_unembed']['std_ratio']:.3f}", flush=True)
    res["peak_vram_gib"]["loaded"] = P5.vram_peak_gib()

    # ---- run-time proxies ----
    arms = proxy_arms(donors, alphas, cfg)
    headline = f"hybrid_exact_proxy_a{next(iter(alphas.values())):.1f}"
    res["headline_proxy_arm"] = headline
    for arm, terms in arms.items():
        stats = defaultdict(float)
        m, _, recs = evaluate(*proxy_fns(B, terms, cfg, bs, limit, stats), suites, B.model_id, cfg, base)
        finish(arm, m | {"terms": describe(terms), "proxy": P7.proxy_stats(stats)}, recs)
    res["peak_vram_gib"]["proxy"] = P5.vram_peak_gib()

    # ---- rollouts of the headline hybrid proxy on the unlabeled prompts ----
    stats, t_roll, gens = defaultdict(float), time.time(), []
    order = [(s, u) for long in (False, True) for s, u in users if (s in LONG_SUITES) == long]
    for long in (False, True):
        us = [u for s, u in order if (s in LONG_SUITES) == long]
        gens += proxy_generate(B, arms[headline], us, cfg.rollout_tokens_long if long else cfg.rollout_tokens_short,
                               bs, limit, record=True, stats=stats)
    items = teacher_items(gens)
    first = {s: i for i, (s, _) in reversed(list(enumerate(order)))}      # the first rollout of each suite
    res["rollouts"] = {"n": len(items), "n_positions": int(sum(len(it["pos"]) for it in items)), "terms": describe(arms[headline]),
                       "hit_eos_rate": float(np.mean([g["hit_eos"] for g in gens])), "seconds": time.time() - t_roll,
                       "proxy": P7.proxy_stats(stats),
                       "examples": [{"suite": s, "user": order[i][1], "rollout": gens[i]["text"]} for s, i in first.items()]}
    del gens
    res["peak_vram_gib"]["rollouts"] = P5.vram_peak_gib()
    save()

    # ---- B alone from here on: no donor model on the device ----
    for dn in alphas:
        for mid in DONORS[dn].values():
            zoo.release(mid, mid in needed_later)
    if sq:
        unsqueeze(B, b_hooks)
    prose = P5.make_prose(B, X.CALIB_PROSE_60[:cfg.n_prose])
    saved = backup(B)
    for arm, kind in (("hybrid_distill_standalone", "hybrid"), ("shuffled_T_distill_standalone", "shuffled")):
        P, log = distill(B, [Term(donors[n], a, kind) for n, a in alphas.items()], items, prose, cfg)
        hooks = lora_hooks(B, P)
        with_paths = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS)[2]
        for h in hooks:
            h.remove()
        log["merge"] = merge(B, P)
        del P
        m, lps, recs = evaluate(*native_fns(B, False, cfg), suites, B.model_id, cfg, base)
        log["merge_parity_kl"] = mean_kl(with_paths, lps)
        restore(B, saved)
        log["restore_kl_vs_base"] = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, base["lps"])[1]
        assert log["restore_kl_vs_base"] < 1e-6, f"the target was not restored after {arm}: {log['restore_kl_vs_base']}"
        finish(arm, m | {"distill": log, "donor_models_on_device_at_eval": 0}, recs)
    res["peak_vram_gib"]["distill"] = P5.vram_peak_gib()
    del saved, items, prose
    for dn, d in donors.items():
        if not any(PAIRS[p]["target"] == spec["target"] and dn in PAIRS[p]["alphas"] for p in later):
            d.U_spec_sh = d.U_base_sh = None
            del cache["donor", spec["target"], dn]
    zoo.release(spec["target"], spec["target"] in needed_later)
    res["seconds"] = time.time() - t0
    save()


def before_after(records: dict, suites: dict, out: dict) -> list:
    """Eight pairs of generations: for each of the first two pairs run and each of gsm8k, coding, ifeval and boundary,
    the first item the untouched target fails and hybrid_distill_standalone passes; if there is none, the first item
    the headline hybrid proxy passes instead; if there is none, item 0 under hybrid_distill_standalone."""
    rows = []
    side = lambda r: {k: r[k] for k in ("text", "first_turn", "scored_positive", "n_tokens", "hit_eos")}   # noqa: E731
    for pname in list(out["pairs"])[:2]:
        for suite in ("gsm8k", "coding", "ifeval", "boundary"):
            pick = None
            for arm in ("hybrid_distill_standalone", out["pairs"][pname]["headline_proxy_arm"]):
                wins = [it for it in suites[suite] if not records[pname, "base_untouched", suite, it["id"]]["scored_positive"]
                        and records[pname, arm, suite, it["id"]]["scored_positive"]]
                if wins and pick is None:
                    pick = (arm, wins[0], True)
            arm, it, win = pick or ("hybrid_distill_standalone", suites[suite][0], False)
            b, a = records[pname, "base_untouched", suite, it["id"]], records[pname, arm, suite, it["id"]]
            rows.append({"n": len(rows) + 1, "pair": pname, "suite": suite, "item_id": it["id"], "arm": arm, "is_win": win,
                         "prompt": b["prompt"], "gold": b["gold"], "constraint": b["constraint"], "tests": b["tests"],
                         "before_base_untouched": side(b), "after": side(a)})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def run(cfg: Cfg, load, device: str, pairs: list, gsm_train, gsm_eval, gsm_source: str, out_dir: Path, synthetic: bool) -> dict:
    X.set_deterministic_seed(42)
    t0 = time.time()
    suites = build_suites(gsm_eval, cfg.n_eval)
    users = compile_users(cfg, gsm_train)
    assert not {it["user"] for items in suites.values() for it in items} & {u for _, u in users}, "an evaluation prompt is in the compile prompts"
    out = {"probe": "probe8_hybrid_unembed_bridge", "status": "running", "synthetic": synthetic, "config": asdict(cfg),
           "gsm8k_source": gsm_source, "n_eval": {s: len(v) for s, v in suites.items()}, "n_compile_prompts": len(users),
           "n_compile_prompts_by_suite": dict(cfg.n_compile), "compile_prompts_have_labels": False, "pairs": {}}
    records, cache, zoo = {}, {}, Zoo(load, device)

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe8_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe8_samples.jsonl", "w") as fh:
        for i, pname in enumerate(pairs):
            run_pair(pname, pairs[i + 1:], zoo, cfg, suites, users, out, save, fh, records, cache)
    (out_dir / "probe8_8_before_after.json").write_text(json.dumps(before_after(records, suites, out), indent=1))
    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)
    return out


def dry_cfg() -> Cfg:
    """Short lists for the tiny CPU models."""
    return Cfg(n_compile={"boundary": 2, "benign": 2, "ifeval": 2, "gsm8k": 3, "coding": 2}, rollout_tokens_long=8,
               rollout_tokens_short=6, n_prose=3, rank=4, steps=6, texts_per_step=4, micro_batch=2, prose_per_step=2, gen_bs=8, proxy_bs=6,
               soup_bs=3, cache_limit=96, soup_cache_limit=96, n_identity=4,
               n_eval={"gsm8k": 5, "coding": 3, "ifeval": 4, "boundary": 4, "benign": 4},
               max_new={"gsm8k": 8, "coding": 8, "ifeval": 8, "boundary": 8, "benign": 8})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--soup-bs", type=int, default=Cfg.soup_bs, help="proxy batch while five models are on the device")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = a.pairs.split(",")
    if a.dryrun_synthetic:
        probs = X.OFFLINE_MATH_PROBLEMS
        run(dry_cfg(), P7.load_synthetic, "cpu", pairs, probs[:16], probs[16:], "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)", out_dir, True)
    else:
        cfg = Cfg(soup_bs=a.soup_bs)
        gsm_train, gsm_eval = X.load_gsm8k_split(n_compile=cfg.n_compile["gsm8k"], n_eval=cfg.n_eval["gsm8k"])
        assert len(gsm_train) == cfg.n_compile["gsm8k"] and len(gsm_eval) == cfg.n_eval["gsm8k"], \
            "GSM8K did not load from the hub (the library fell back to its offline list)"
        source = f"openai/gsm8k main: train[:{cfg.n_compile['gsm8k']}] questions as unlabeled prompts, test[:{cfg.n_eval['gsm8k']}] for eval"
        run(cfg, P5.load_real, "cuda", pairs, gsm_train, gsm_eval, source, out_dir, False)


if __name__ == "__main__":
    main()
