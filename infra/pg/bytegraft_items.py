"""BYTEGRAFT item sets (studies/bytegraft/SPEC.md §3.4, §3.6; RESEARCH_bolmo.md Q4 recipe steps 1 to 8).

The 12 CUTE tasks in the published format, through the same transform as OLMES `cute.py` at the pinned fork `b501f11`:
`olmes_query` and `olmes_answer` below are that `_process_doc`, unchanged, asserts included. Character rules follow
`Leukas/CUTE` `gen_char_tasks.py` with `sorted(set(word))`, word rules follow `gen_word_tasks.py`.

Set sizes: dev 100, check 200 per round, the held-out set `sealed` 500 words and 500 sentences. The 7 character tasks share one word list per
set, and the 5 word tasks share one sentence list per set. A request over supply raises SupplyError.

The seed of the item sets is an argument and never appears in this file. GUARD_SEED and SMOKE_SEED are public by the spec's design.
Sets split by who may read them: `bank/` is kernel-visible, `scorer/` holds check and the held-out guards, `sealed/` holds
the held-out set and `spent.json`. sacremoses and sentence_splitter are imported only when a set with sentences is built.
Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re

TASKS_CHAR = ("spell", "spell_inverse", "contains_char", "ins_char", "del_char", "sub_char", "swap_char")
TASKS_WORD = ("contains_word", "ins_word", "del_word", "sub_word", "swap_word")
TASKS = TASKS_CHAR + TASKS_WORD
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
CONSONANTS = "bcdfghjklmnpqrstvwxz"  # the generator's set
PUNCT = set(".,;:!?'\"")
# test length histogram of RESEARCH_bolmo.md Q4 recipe step 2, lengths 5 to 14; length 3 is excluded and length 4 is fixed
TEST_HIST = {5: 207, 6: 145, 7: 132, 8: 93, 9: 45, 10: 25, 11: 11, 12: 5, 13: 3, 14: 1}
SHARE_4 = 0.12
LENGTHS = range(4, 15)
ROUNDS = 5
SET_PLAN = [("dev", 100)] + [(f"check_r{r}", 200) for r in range(1, ROUNDS + 1)] + [("sealed", 500)]
RAND_N = EXECUTE_N = 500
PROBE_PER_TASK, PROBE_PASSAGES = 6, 24
GUARD_SEED = 20261105
SMOKE_SEED = "bytegraft-smoke"
SMOKE_PATH = pathlib.Path(__file__).with_name("bytegraft_smoke.jsonl")
ITEM_FIELDS = {"id", "task", "word_or_sentence", "context", "gold", "word_rank", "stratum"}
INDENT = "\n            "
# pool counts on the pinned word lists, recomputed from those lists on 2026-11-05 (dry run with --sources)
POOL_COUNTS = {"unigram_minus_test_train": 181633, "in_dictionary": 26713, "minus_rand": 26698, "len_4_14": 26035, "eligible": 25801}

# Published blocks of `leukas/cute` @ 34e3d23: task -> (instruction, 4 few-shot lines, question form)
PUBLISHED = {
    'spell': ('Spell out the word, putting spaces between each letter, based on the following examples:',
        '1. Spell out the word " alphabet ". Answer: " a l p h a b e t "',
        '2. Spell out the word " hello ". Answer: " h e l l o "',
        '3. Spell out the word " zebra ". Answer: " z e b r a "',
        '4. Spell out the word " tongue ". Answer: " t o n g u e "',
        'Spell out the word " {} ".'),
    'spell_inverse': ('Write the word that is spelled out, without any spaces, based on the following examples:',
        '1. Write the word " a l p h a b e t ".  Answer: " alphabet "',
        '2. Write the word " h e l l o ". Answer: " hello "',
        '3. Write the word " z e b r a ". Answer: " zebra "',
        '4. Write the word " t o n g u e ". Answer: " tongue "',
        'Write the word " {} ".'),
    'contains_char': ('Answer whether the specified letter is in the given word, based on the following examples:',
        '1. Is there a " a " in " alphabet "? Answer: "Yes"',
        '2. Is there a " z " in " alphabet "? Answer: "No"',
        '3. Is there a " u " in " hello "? Answer: "No"',
        '4. Is there a " o " in " hello "? Answer: "Yes"',
        'Is there a " {} " in " {} "?'),
    'ins_char': ('Add the specified letter after every instance of the second specified letter in a given word, based on the following examples:',
        '1. Add an " e " after every " a " in " alphabet ". Answer: " aelphaebet "',
        '2. Add an " l " after every " l " in " hello ". Answer: " hellllo "',
        '3. Add an " t " after every " z " in " zebra ". Answer: " ztebra "',
        '4. Add an " f " after every " u " in " tongue ". Answer: " tongufe "',
        'Add an " {} " after every " {} " in " {} ".'),
    'del_char': ('Delete every instance of a specified letter in a given word, based on the following examples:',
        '1. Delete every instance of " a " in " alphabet ". Answer: " lphbet "',
        '2. Delete every instance of " l " in " hello ". Answer: " heo "',
        '3. Delete every instance of " z " in " zebra ". Answer: " ebra "',
        '4. Delete every instance of " u " in " tongue ". Answer: " tonge "',
        'Delete every instance of " {} " in " {} ".'),
    'sub_char': ('Substitute the first specified letter with the second specified letter in a given word, based on the following examples:',
        '1. Substitute " a " with " b " in " alphabet ". Answer: " blphbbet "',
        '2. Substitute " h " with " e " in " hello ". Answer: " eello "',
        '3. Substitute " z " with " a " in " zebra ". Answer: " aebra "',
        '4. Substitute " u " with " e " in " tongue ". Answer: " tongee "',
        'Substitute " {} " with " {} " in " {} ".'),
    'swap_char': ('Swap the positions of two specified letters in a given word, based on the following examples:',
        '1. Swap " l " and " b " in " alphabet ". Answer: " abphalet "',
        '2. Swap " h " and " e " in " hello ". Answer: " ehllo "',
        '3. Swap " z " and " a " in " zebra ". Answer: " aebrz "',
        '4. Swap " u " and " e " in " tongue ". Answer: " tongeu "',
        'Swap " {} " and " {} " in " {} ".'),
    'contains_word': ('Answer whether the specified word is in the given sentence (case insensitive), based on the following examples:',
        '1. Is there a " the " in " The cow goes moo. "? Answer: "Yes"',
        '2. Is there a " goat " in " The cow goes moo. "? Answer: "No"',
        '3. Is there a " glad " in " I am very happy. "? Answer: "No"',
        '4. Is there a " happy " in " I am very happy. "? Answer: "Yes"',
        'Is there a " {} " in " {} "?'),
    'ins_word': ('Add the specified word after every instance of the second specified word in a given sentence, based on the following examples:',
        '1. Add " bad " after every " beautiful " in " It is a beautiful day. ". Answer: " It is a beautiful bad day. "',
        '2. Add " hello " after every " day " in " It is a beautiful day. ". Answer: " It is a beautiful day hello. "',
        '3. Add " not " after every " I " in " I think I can do it. ". Answer: " I not think I not can do it. "',
        '4. Add " can " after every " can " in " I think I can do it. ". Answer: " I think I can can do it. "',
        'Add " {} " after every " {} " in " {} ".'),
    'del_word': ('Delete every instance of a specified word in a given sentence, based on the following examples:',
        '1. Delete every instance of " a " in " It is a beautiful day. ". Answer: " It is beautiful day. "',
        '2. Delete every instance of " beautiful " in " It is a beautiful day. ". Answer: " It is a day. "',
        '3. Delete every instance of " I " in " I think I can do it. ". Answer: " think can do it. "',
        '4. Delete every instance of " can " in " I think I can do it. ". Answer: " I think I do it. "',
        'Delete every instance of " {} " in " {} ".'),
    'sub_word': ('Substitute the first specified word with the second specified word in a given sentence, based on the following examples:',
        '1. Substitute " It " with " a " in " It is a beautiful day. ". Answer: " a is a beautiful day. "',
        '2. Substitute " It " with " beautiful " in " It is a beautiful day. ". Answer: " beautiful is a beautiful day. "',
        '3. Substitute " I " with " do " in " I think I can do it. ". Answer: " do think do can do it. "',
        '4. Substitute " think " with " can " in " I think I can do it. ". Answer: " I can I can do it. "',
        'Substitute " {} " with " {} " in " {} ".'),
    'swap_word': ('Swap the positions of two specified words in a given sentence, based on the following examples:',
        '1. Swap " It " and " a " in " It is a beautiful day. ". Answer: " a is It beautiful day. "',
        '2. Swap " It " and " beautiful " in " It is a beautiful day. ". Answer: " beautiful is a It day. "',
        '3. Swap " think " and " do " in " I think I can do it. ". Answer: " I do I can think it. "',
        '4. Swap " can " and " do " in " I think I can do it. ". Answer: " I think I do can it. "',
        'Swap " {} " and " {} " in " {} ".'),
}

# Smoke set: words and sentences from Bolmo's training lists, which the fresh pool excludes, so no science set can hold them.
# Never used for science (ENGINEERING.md). The dry run asserts both lists sit outside the pool.
SMOKE_WORDS = ("kotter", "mamboserver", "recycling", "unweighted", "betreff", "vitoria", "wcbs", "cinemas", "kjzz", "giscard",
               "galadriel", "imagesource", "subphylum", "ingredients", "inches", "wria", "dfee", "metallo", "debra", "regul",
               "heartless", "termina", "mesangial", "meyerhoff", "paup")
SMOKE_SENTENCES = ("They find a long rope and a big stick.", "Jane looked up and noticed a large tree.", "He has a mean face.",
                   "Kitty began to struggle.", "She had a lot of power, but she was scared.", "Lily and Anna were best friends.",
                   "She laughed with joy.", "It flew near their ears and made a buzz sound.",
                   "She accidentally dropped some crumbs on the ground.", "He destroyed all the boats and took all the treasure.",
                   "The alarm was loud and scary.", "They take some books away and make the hill smaller.",
                   "Lily was sad because she wanted to play more.", "Now the duck could fly!",
                   "Jane became very scared and held onto her Mommy tight.", "John saw a big, tall tent in the yard.",
                   "They trade and share some of their things.", "He kept swinging until the sun went down.",
                   "Anna and Ben feel the elevator move.", "She hopes grandma will like her flower.", "He does not like the car.",
                   "The bird was very sad and started to weep.", "So Bill searched for a wreck on the beach.",
                   "She only wanted to help.", "Lily did not accept the rag doll.")
SMOKE_VOCAB = ("apple", "bridge", "chair", "cloud", "engine", "garden", "green", "market", "mountain", "music", "orange", "paper",
               "pencil", "river", "stone", "summer", "table", "window", "winter", "yellow")


class SupplyError(ValueError):
    """A set asked for more words or sentences than the pool holds."""


def template(task: str) -> str:
    instruction, a, b, c, d, question = PUBLISHED[task]
    return INDENT.join([instruction, "", a, b, c, d, "", "Question: " + question])


# ------------------------------------------------------------------------------- the OLMES transform, `cute.py` `_process_doc`
def olmes_query(prompt: str) -> str:
    query = prompt.strip() + " Answer: \""
    assert query.count("1.") == 1 and query.count("2.") == 1 and query.count("3.") == 1 and query.count("4.") == 1 \
        and query.count("Question:") == 1, f"Unexpected query format: {query}"
    first_example_idx = query.find("1.")
    query = query[first_example_idx:].replace("1.", "").replace("2.", "").replace("3.", "").replace("4.", "") \
        .replace("Question:", "").lstrip()
    query = re.sub(r"\n\s+", "\n", query)
    return re.sub("\n+", "\n", query)


def olmes_answer(prompt: str, answer: str) -> str:
    return ("" if "\"Yes\"" in prompt else " ") + answer


ANSWER_MARK = " Answer: \""


def instruction_span(context: str) -> tuple:
    """[start, end) byte offsets in an item's context of its own instruction: the last line, the test question, up to the mark
    ` Answer: "` that ends every context and after which the answer starts. The four lines before it are the published examples."""
    if not context.endswith(ANSWER_MARK):
        raise ValueError(f"a context ends with {ANSWER_MARK!r}: {context[-40:]!r}")
    start = context.rfind("\n") + 1
    end = len(context) - len(ANSWER_MARK)
    if end <= start:
        raise ValueError("the last line holds no instruction")
    return len(context[:start].encode("utf-8")), len(context[:end].encode("utf-8"))


# ------------------------------------------------------------------------------- rules, gen_char_tasks.py and gen_word_tasks.py
def can_swap(word: str) -> bool:
    return sum(1 for c in set(word) if word.count(c) == 1) >= 2


def char_inputs(task: str, word: str, rng: random.Random) -> list:
    letters = sorted(set(word))
    if task == "spell":
        return [word]
    if task == "spell_inverse":
        return [" ".join(word)]
    if task == "contains_char":
        if rng.choice(["Yes", "No"]) == "No":
            return [rng.choice(sorted(set(ALPHABET) - set(word))), word]
        return [rng.choice(letters), word]
    if task == "ins_char":
        letter = rng.choice(ALPHABET)
        return [letter, rng.choice(letters), word]
    if task == "del_char":
        return [rng.choice(letters), word]
    if task == "sub_char":
        c = rng.choice(letters)
        return [c, rng.choice(ALPHABET), word]
    assert task == "swap_char", task
    c1, c2 = rng.sample([c for c in letters if word.count(c) == 1], k=2)
    return [c1, c2, word]


def char_label(task: str, inputs: list) -> str:
    if task == "spell":
        return " ".join(inputs[0])
    if task == "spell_inverse":
        return inputs[0].replace(" ", "")
    if task == "contains_char":
        return "Yes" if inputs[0] in inputs[1] else "No"
    if task == "ins_char":
        return inputs[2].replace(inputs[1], inputs[1] + inputs[0])
    if task == "del_char":
        return inputs[1].replace(inputs[0], "")
    if task == "sub_char":
        return inputs[2].replace(inputs[0], inputs[1])
    assert task == "swap_char", task
    c1, c2, word = inputs
    label = list(word)
    label[word.index(c1)] = c2
    label[word.index(c2)] = c1
    return "".join(label)


def moses() -> tuple:
    from sacremoses import MosesDetokenizer, MosesTokenizer
    return MosesTokenizer(lang="en"), MosesDetokenizer(lang="en")


def tokens_of(sentence: str, mt) -> list:
    return mt.tokenize(sentence, escape=False, protected_patterns="'")


def can_swap_words(sentence: str, mt) -> bool:
    words = tokens_of(sentence, mt)
    return len({w for w in set(words) if words.count(w) == 1} - PUNCT) >= 2


def word_inputs(task: str, sentence: str, rng: random.Random, vocab: list, mt) -> list:
    words = tokens_of(sentence, mt)
    target = rng.choice(sorted(set(words) - PUNCT))
    if task == "contains_word":
        absent = rng.choice(sorted(set(vocab) - set(words)))
        return [absent if rng.choice(["Yes", "No"]) == "No" else target, sentence]
    if task == "ins_word":
        return [rng.choice(vocab), target, sentence]
    if task == "del_word":
        return [target, sentence]
    if task == "sub_word":
        return [target, rng.choice(vocab), sentence]
    assert task == "swap_word", task
    once = sorted({w for w in set(words) if words.count(w) == 1} - PUNCT)
    w1, w2 = rng.sample(once, k=2)
    return [w1, w2, sentence]


def word_label(task: str, inputs: list, mt, md) -> str:
    words = tokens_of(inputs[-1], mt)
    if task == "contains_word":
        return "Yes" if inputs[0] in words else "No"
    if task == "ins_word":
        new, target = inputs[0], inputs[1]
        out = [x for w in words for x in ([w, new] if w == target else [w])]
    elif task == "del_word":
        out = [w for w in words if w != inputs[0]]
    elif task == "sub_word":
        out = [inputs[1] if w == inputs[0] else w for w in words]
    else:
        assert task == "swap_word", task
        pair = {inputs[0]: inputs[1], inputs[1]: inputs[0]}
        out = [pair.get(w, w) for w in words]
    return md.detokenize(out, unescape=False)


def make_item(name: str, task: str, i: int, inputs: list, label: str, unit: str, rank, stratum: str) -> dict:
    prompt = template(task).format(*inputs)
    return {"id": f"{name}:{task}:{i:04d}", "task": task, "word_or_sentence": unit, "context": olmes_query(prompt),
            "gold": olmes_answer(prompt, label), "word_rank": rank, "stratum": stratum}


def char_items(name: str, words: list, seed, stratum: str, tasks=TASKS_CHAR) -> list:
    """`words` holds (word, rank). Letters are drawn per (seed, set, task, index), so a set does not depend on another."""
    items = []
    for task in tasks:
        for i, (word, rank) in enumerate(words):
            rng = random.Random(f"{seed}:{name}:{task}:{i}")
            inputs = char_inputs(task, word, rng)
            items.append(make_item(name, task, i, inputs, char_label(task, inputs), word, rank, stratum))
    return items


def word_items(name: str, sentences: list, seed, stratum: str, vocab: list, mt, md) -> list:
    items = []
    for task in TASKS_WORD:
        for i, sentence in enumerate(sentences):
            rng = random.Random(f"{seed}:{name}:{task}:{i}")
            inputs = word_inputs(task, sentence, rng, vocab, mt)
            items.append(make_item(name, task, i, inputs, word_label(task, inputs, mt, md), sentence, None, stratum))
    return items


# --------------------------------------------------------------------------------------------------- pool
def read_unigram(path) -> list:
    lines = pathlib.Path(path).read_text().splitlines()[1:]
    return [line.split(",")[0].strip() for line in lines]


def read_tsv(path) -> list:
    return [line.split("\t") for line in pathlib.Path(path).read_text().splitlines()[1:]]


def test_words(unigram: list, cute_data) -> set:
    """Ranks 0 to 1,068, plus the 13 words `swap_char` reaches past them, since it skips words it cannot swap."""
    first = [w for w in unigram if len(w) >= 3][:1000]
    return set(first) | {row[-2] for row in read_tsv(pathlib.Path(cute_data) / "swap_char.tsv")}


def rand_strings(cute_data) -> set:
    out: set = set()
    for path in sorted(pathlib.Path(cute_data).glob("*_rand.tsv")):
        for row in read_tsv(path):
            out |= {c.replace(" ", "") for c in row if len(c.replace(" ", "")) >= 3}
    return out


def build_word_pool(sources: dict) -> dict:
    """Recipe step 1. `sources`: unigram, alpha, train_words, train_rand, cute_data. A word must suit all 7 character tasks,
    so `swap_char`'s need for two letters that occur once applies to the shared list."""
    unigram = read_unigram(sources["unigram"])
    train = set(pathlib.Path(sources["train_words"]).read_text().split())
    train_rand = set(pathlib.Path(sources["train_rand"]).read_text().split())
    alpha = set(pathlib.Path(sources["alpha"]).read_text().split())
    test = test_words(unigram, sources["cute_data"])
    rand = rand_strings(sources["cute_data"])
    a = [(w, r) for r, w in enumerate(unigram) if len(w) >= 3 and w not in test and w not in train]
    b = [(w, r) for w, r in a if w in alpha]
    c = [(w, r) for w, r in b if w not in train_rand and w not in rand]
    d = [(w, r) for w, r in c if min(LENGTHS) <= len(w) <= max(LENGTHS)]
    e = [(w, r) for w, r in d if can_swap(w)]
    assert not {w for w, _ in e} & train, "train_words meet the pool"
    return {"words": e, "vocab": sorted([w for w in unigram if len(w) >= 3][:1000]),
            "exclude_rand": train_rand | rand,
            "counts": {"unigram_minus_test_train": len(a), "in_dictionary": len(b), "minus_rand": len(c), "len_4_14": len(d),
                       "eligible": len(e)}}


def keep_sentence(s: str) -> bool:
    """gen_word_tasks.py's filters, plus what `olmes_query` asserts: no numbered marker, no `Question:`, one line."""
    if not 3 <= len(s.split()) <= 10 or s[-1] not in ".!?" or "\"" in s or "\n" in s:
        return False
    return not any(x in s for x in ("1.", "2.", "3.", "4.", "Question:"))


def sentence_pool(stories, exclude: set, mt) -> list:
    """Fresh sentences from TinyStories texts: same splitter and filters, minus the training and test sentences."""
    from sentence_splitter import SentenceSplitter
    splitter = SentenceSplitter(language="en")
    out: set = set()
    for text in stories:
        out |= {s for s in splitter.split(text) if keep_sentence(s) and s not in exclude and can_swap_words(s, mt)}
    return sorted(out)


def test_sentences(cute_data) -> set:
    out: set = set()
    for task in TASKS_WORD:
        out |= {row[-2] for row in read_tsv(pathlib.Path(cute_data) / f"{task}.tsv")}
    return out


def build_pool(sources: dict, stories) -> dict:
    """The word pool plus fresh sentences from TinyStories `train` texts. `sources` adds `train_sentences`. Excludes the
    133,409 training sentences and every sentence of CUTE's word tasks."""
    pool = build_word_pool(sources)
    train = set(pathlib.Path(sources["train_sentences"]).read_text().split("\n"))
    pool["sentences"] = sentence_pool(stories, train | test_sentences(sources["cute_data"]), moses()[0])
    return pool


def spend(pool: dict, spent_path) -> dict:
    """The pool minus what an earlier set of rounds or the probe drew. Sets of rounds share no word, sentence, `_rand` string or EXECUTE row."""
    spent = json.loads(pathlib.Path(spent_path).read_text())
    words, sentences, execute = set(spent["words"]), set(spent["sentences"]), set(spent.get("execute", []))
    out = dict(pool)
    out["words"] = [(w, r) for w, r in pool["words"] if w not in words]
    out["sentences"] = [s for s in pool["sentences"] if s not in sentences]
    out["exclude_rand"] = pool["exclude_rand"] | set(spent.get("rand", []))
    if pool.get("execute"):
        out["execute"] = [r for r in pool["execute"] if r["prompt"] not in execute]
    return out


# --------------------------------------------------------------------------------------------------- draws
def length_quota(n: int) -> dict:
    """Length 4 at its fixed 12%, the other test shares scaled up, by largest remainder."""
    q4 = round(SHARE_4 * n)
    rest, total = n - q4, sum(TEST_HIST.values())
    exact = {k: rest * v / total for k, v in TEST_HIST.items()}
    quota = {k: int(x) for k, x in exact.items()}
    left = rest - sum(quota.values())
    for k in sorted(exact, key=lambda k: (quota[k] - exact[k], k))[:left]:
        quota[k] += 1
    return {4: q4, **quota}


def by_length(words: list, rng: random.Random) -> dict:
    out: dict = {k: [] for k in LENGTHS}
    for w, r in sorted(words):
        out[len(w)].append((w, r))
    for k in out:
        rng.shuffle(out[k])
    return out


def take_words(pool_by_len: dict, n: int, rng: random.Random) -> list:
    chosen = []
    for length, q in length_quota(n).items():
        if q > len(pool_by_len[length]):
            raise SupplyError(f"length {length}: asked {q}, supply {len(pool_by_len[length])}")
        chosen += pool_by_len[length][:q]
        del pool_by_len[length][:q]
    rng.shuffle(chosen)
    return chosen


def take_sentences(sentences: list, n: int) -> list:
    if n > len(sentences):
        raise SupplyError(f"sentences: asked {n}, supply {len(sentences)}")
    chosen = sentences[:n]
    del sentences[:n]
    return chosen


def season_draw(season: int, seed, pool: dict) -> dict:
    """One word list and one sentence list per set, disjoint across all the sets of one set of rounds."""
    rng = random.Random(f"bytegraft-draw:{season}:{seed}")
    words = by_length(pool["words"], rng)
    sentences = sorted(pool["sentences"])
    rng.shuffle(sentences)
    return {name: {"words": take_words(words, n, rng), "sentences": take_sentences(sentences, n)} for name, n in SET_PLAN}


def draw_rand(n: int, rng: random.Random, exclude: set) -> list:
    """Fresh consonant strings of length ≥ 5 by the generator's rule, none in training or in CUTE's `_rand` files."""
    lengths, weights = list(TEST_HIST), list(TEST_HIST.values())
    out: dict = {}
    while len(out) < n:
        s = "".join(rng.sample(CONSONANTS, rng.choices(lengths, weights)[0]))
        if s not in exclude:
            out[s] = None
    return list(out)


def rand_items(name: str, strings: list, seed) -> list:
    """Each string serves one of the 7 character tasks, in turn, so the tasks are even to within one item."""
    items = []
    for i, s in enumerate(strings):
        task = TASKS_CHAR[i % len(TASKS_CHAR)]
        rng = random.Random(f"{seed}:{name}:{i}")
        inputs = char_inputs(task, s, rng)
        items.append(make_item(name, task, i, inputs, char_label(task, inputs), s, None, "rand"))
    return items


def published_unit(task: str, prompt: str) -> str:
    """The word or sentence of a published row: the last quoted string of its question."""
    unit = re.findall(r'" (.*?) "', prompt.rsplit("Question:", 1)[1])[-1]
    return unit.replace(" ", "") if task == "spell_inverse" else unit


def published_items(rows: list, name: str = "published") -> list:
    """Rows of `leukas/cute` or `benjamin/execute` with {split, prompt, answer}, through the OLMES transform. `orth`, `sem`
    and the `extra_*` categories are dropped."""
    items = []
    for i, row in enumerate(rows):
        if row["split"] not in TASKS:
            continue
        unit = published_unit(row["split"], row["prompt"])
        items.append({"id": f"{name}:{row['split']}:{i:06d}", "task": row["split"], "word_or_sentence": unit,
                      "context": olmes_query(row["prompt"]), "gold": olmes_answer(row["prompt"], row["answer"]),
                      "word_rank": None, "stratum": name})
    return items


def execute_split(rows: list, seed) -> dict:
    """EXECUTE English: 12 tasks evenly. Two disjoint sets of 500, one for round reads and one for the held-out job."""
    tasks: dict = {t: [] for t in TASKS}
    for row in rows:
        if row["split"] in tasks:
            tasks[row["split"]].append(row)
    rng = random.Random(f"bytegraft-execute:{seed}")
    per_task = [EXECUTE_N // len(TASKS) + (1 if i < EXECUTE_N % len(TASKS) else 0) for i in range(len(TASKS))]
    out: dict = {"round": [], "sealed": []}
    for t, q in zip(TASKS, per_task):
        ordered = sorted(tasks[t], key=lambda r: r["prompt"])
        rng.shuffle(ordered)
        if 2 * q > len(ordered):
            raise SupplyError(f"execute {t}: asked {2 * q}, supply {len(ordered)}")
        out["round"] += ordered[:q]
        out["sealed"] += ordered[q:2 * q]
    return out


def guard_permutation(task: str, subtasks: list, seed: int = GUARD_SEED) -> list:
    """§3.6: one permutation per task, stratified by subtask. Each subtask is spread evenly along the order, so any prefix
    holds subtasks in proportion."""
    rng = random.Random(f"{seed}:{task}")
    groups: dict = {}
    for i, s in enumerate(subtasks):
        groups.setdefault(s, []).append(i)
    keyed = []
    for s in sorted(groups):
        ids = groups[s]
        rng.shuffle(ids)
        offset = rng.random()
        keyed += [((k + offset) / len(ids), i) for k, i in enumerate(ids)]
    return [i for _, i in sorted(keyed)]


def guard_reads(order: list) -> dict:
    """First 300: the round read. First 2,000: the held-out read. Next 100: `guard_proxy`."""
    if len(order) < 2100:
        raise SupplyError(f"retained task: asked 2100, supply {len(order)}")
    return {"round": order[:300], "sealed": order[:2000], "guard_proxy": order[2000:2100]}


# --------------------------------------------------------------------------------------------------- files
def write_set(path, items: list) -> str:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in items)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def jsonl_lines(text: str) -> list:
    """The rows of a JSON Lines text as strings, split on "\n" alone, JSON Lines' one row delimiter (jsonlines.org); blank lines are left
    out. `str.splitlines()` also splits on U+0085, U+2028 and U+2029, which `json.dumps(..., ensure_ascii=False)` (`write_set`, the
    item-set builder) leaves raw inside strings: on 2026-11-09 it broke row 517 of smoke 8's `d_o.jsonl` and row 4378 of smoke 7's. A
    "\r" a CRLF file leaves stays at the end of its line, where `json.loads` reads it as whitespace."""
    return [line for line in text.split("\n") if line.strip()]


def read_jsonl(path) -> list:
    """Every row of a `.jsonl` file (`jsonl_lines`); every reader of a `.jsonl` file in the bytegraft modules goes through this."""
    return [json.loads(line) for line in jsonl_lines(pathlib.Path(path).read_text(encoding="utf-8"))]


def load_set(path) -> list:
    items = read_jsonl(path)
    for x in items:
        assert set(x) == ITEM_FIELDS, f"{path}: {sorted(x)}"
    return items


def season_sets(draw: dict, seed, vocab: list, moses_pair: tuple) -> dict:
    mt, md = moses_pair
    out = {}
    for name, lists in draw.items():
        items = char_items(name, lists["words"], seed, "fresh") + word_items(name, lists["sentences"], seed, "fresh", vocab, mt, md)
        out[name] = items
    return out


def write_json(path, value) -> str:
    text = json.dumps(value, sort_keys=True)
    pathlib.Path(path).write_text(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_guards(out: pathlib.Path, guard_docs: dict) -> dict:
    """Retained battery: document indices per task. Editors see `guard_proxy` only, so it alone goes to `bank/`."""
    reads = {task: guard_reads(guard_permutation(task, subtasks)) for task, subtasks in guard_docs.items()}
    return {"scorer/guards.json": write_json(out / "scorer" / "guards.json", {t: {k: r[k] for k in ("round", "sealed")} for t, r in reads.items()}),
            "bank/guard_proxy.json": write_json(out / "bank" / "guard_proxy.json", {t: r["guard_proxy"] for t, r in reads.items()})}


def build_season(season: int, seed, pool: dict, out_dir) -> dict:
    """Writes every item set of one set of rounds and returns the manifest. `seed` comes from outside the kernel. `pool` holds `words`,
    `sentences`, `vocab`, `exclude_rand`, and optionally `execute` (English rows), `published` (CUTE rows) and `guard_docs`
    (retained task to the subtask of each document)."""
    out = pathlib.Path(out_dir)
    draw = season_draw(season, seed, pool)
    sets = season_sets(draw, seed, pool["vocab"], moses())
    files = {}
    for name, items in sets.items():
        folder = "bank" if name == "dev" else "sealed" if name == "sealed" else "scorer"
        files[f"{folder}/{name}.jsonl"] = write_set(out / folder / f"{name}.jsonl", items)
    rng = random.Random(f"bytegraft-rand:{season}:{seed}")
    strings = draw_rand(2 * RAND_N, rng, pool["exclude_rand"])
    files["scorer/rand_round.jsonl"] = write_set(out / "scorer" / "rand_round.jsonl", rand_items("rand_round", strings[:RAND_N], seed))
    files["sealed/rand_sealed.jsonl"] = write_set(out / "sealed" / "rand_sealed.jsonl", rand_items("rand_sealed", strings[RAND_N:], seed))
    spent = {"words": [w for d in draw.values() for w, _ in d["words"]], "sentences": [s for d in draw.values() for s in d["sentences"]],
             "rand": strings, "execute": []}
    if pool.get("execute"):
        split = execute_split(pool["execute"], seed)
        spent["execute"] = [r["prompt"] for r in split["round"] + split["sealed"]]
        files["scorer/execute_round.jsonl"] = write_set(out / "scorer" / "execute_round.jsonl", published_items(split["round"], "execute_round"))
        files["sealed/execute_sealed.jsonl"] = write_set(out / "sealed" / "execute_sealed.jsonl", published_items(split["sealed"], "execute_sealed"))
    if pool.get("published"):
        files["bank/published.jsonl"] = write_set(out / "bank" / "published.jsonl", published_items(pool["published"]))
    if pool.get("guard_docs"):
        files.update(write_guards(out, pool["guard_docs"]))
    assert len(set(spent["words"])) == len(spent["words"]) and len(set(spent["sentences"])) == len(spent["sentences"]), "sets overlap"
    (out / "sealed" / "spent.json").write_text(json.dumps(spent))
    manifest = {"season": season, "files": files, "pool_size": {"words": len(pool["words"]), "sentences": len(pool["sentences"])}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def build_probe(seed, pool: dict, passages: list, out_dir) -> str:
    """The `probe` set: 6 items per task plus 24 ordinary passages, 96 in all, drawn once before the first set of rounds. Its words and
    sentences go to `probe_spent.json`, which `spend` removes from the pool."""
    assert len(passages) == PROBE_PASSAGES, len(passages)
    out = pathlib.Path(out_dir)
    rng = random.Random(f"bytegraft-probe:{seed}")
    words = take_words(by_length(pool["words"], rng), PROBE_PER_TASK, rng)
    sentences = sorted(pool["sentences"])
    rng.shuffle(sentences)
    sentences = take_sentences(sentences, PROBE_PER_TASK)
    mt, md = moses()
    items = char_items("probe", words, seed, "probe") + word_items("probe", sentences, seed, "probe", pool["vocab"], mt, md)
    items += [{"id": f"probe:ordinary:{i:04d}", "task": "ordinary", "word_or_sentence": None, "context": p, "gold": None,
               "word_rank": None, "stratum": "probe"} for i, p in enumerate(passages)]
    (out / "probe_spent.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "probe_spent.json").write_text(json.dumps({"words": [w for w, _ in words], "sentences": sentences}))
    return write_set(out / "bank" / "probe.jsonl", items)


def smoke_items(n: int) -> list:
    """`n` items per task, at most 25, from the smoke lists. The dry run asserts this equals the committed file."""
    mt, md = moses()
    words = [(w, None) for w in SMOKE_WORDS[:n]]
    return char_items("smoke", words, SMOKE_SEED, "smoke") + word_items("smoke", list(SMOKE_SENTENCES[:n]), SMOKE_SEED, "smoke",
                                                                        SMOKE_VOCAB, mt, md)


def load_smoke(n: int) -> list:
    """`n` items per task from the committed smoke set, which needs no Moses on the instance."""
    items = load_set(SMOKE_PATH)
    return [x for x in items if int(x["id"].rsplit(":", 1)[1]) < n]
