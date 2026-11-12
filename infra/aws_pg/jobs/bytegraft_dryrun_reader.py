"""BYTEGRAFT reader dry run (SPEC.md §8 reader runs R-A and R-B and the two control runs; studies/bytegraft/scripts/READER_BRIEF.md). No
network, no key, no GPU: the SDK client is a fake that lists models, counts tokens as characters / 4, and answers with canned job lines
and a canned DIAGNOSIS.md. Every other line that runs is bytegraft_reader's own, the usage rows and the retry path included.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_reader --work <dir>

The fake editor's data folder: a small stage_a.json (S50 set, the O reads under o_reads), the swap and layer maps, BOARD_editor.md,
slice_keep.json, lessons.jsonl, two opening-read records, a neurons.json with 4 chosen and 4 uniform neurons (and 2 comparison neurons
whose contexts the mixed control may draw), S.json and F.json with 3 contexts per sign, and one archive patch file no reading names.
The fake stage A job out/: ten samples files (eight in the subset at S50, one keep entry at another patch size, one alpha entry), one
`check`-set row among R1.S's samples, and LESSONS.md with an S50 row that prints a ratio. The fake stage B job out/:
board/rounds/R1/stage_b.json with raw `check` values off the η grid, four stage B samples files (one `check`-set row among them), and
LESSONS.md with the same ratio row. The fake results-table root: eta.jsonl with round 1's η. The folder also holds R-A's DIAGNOSIS.md,
which R-B reads. Each check has a registered failing input. Prints BYTEGRAFT_DRYRUN_READER_OK <n> checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
import pathlib
import re
import shutil
import sys
import threading
from types import SimpleNamespace

import anthropic
import httpx2

from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_reader as RD
from infra.pg import neurons_llm
from infra.pg.bytegraft_scorer import prices, row_dollars

COUNT = {"checks": 0}
CHECK_WORDS = ["zoea", "fade", "The quiet zebra sang."]
CHOSEN = [(14, 101, 9, 9), (15, 7, 6, 7), (12, 33, 6, 6), (15, 900, 2, 3)]       # layer, neuron, score, gained; the order is the gain order
UNIFORM = [(0, 5), (3, 2047), (8, 640), (11, 1500)]
COMPARISON = [(15, 4), (13, 77)]
SAMPLE_FILES = ("R1.S", "R1.F", "R1.empty", "R1.swap.body", "R1.swap.twin_body", "R1.keep.norm.100000", "R1.keep.grad.100000",
                "R1.keep.norm.1000000", "R1.slice.gate.100000", "R1.alpha.all.0.5")
AT_S50 = sorted(n for n in SAMPLE_FILES if n not in ("R1.keep.norm.1000000", "R1.alpha.all.0.5"))      # S50 = 100,000
AT_TOP = sorted(n for n in SAMPLE_FILES if n not in ("R1.keep.norm.100000", "R1.keep.grad.100000", "R1.alpha.all.0.5"))   # S50 null
CHECK_ROW = "check_r1:spell:0003"
B_SAMPLE_FILES = ("R1.reset.norm.100000", "R1.nodelta.100000", "R1.gains.cap", "R1.fprime")   # every stage B entry of the fake
ETA = 1.5
RAW_B = {"fits": {"100000": {"norm": 12.34, "random": 3.21}}, "gains": {"cap": 9.87}, "fprime": {"state": 12.34, "100000": 4.44}}
SHOWN_B = {"fits": {"100000": {"norm": 12.0, "random": 3.0}}, "gains": {"cap": 10.5}, "fprime": {"state": 12.0, "100000": 4.5}}  # by hand, η 1.5
RATIO_ROW = "| yes | step_down | ratio 0.73 leaves little room above P0 at 100000 | step down one patch size, to 31623 |\n"
A_DIAGNOSIS = "# R-A diagnosis of the fake\n\n## 7. Openings\nnone seen\n"
ARCHIVE_MARKER = "archive-patch-no-reading-names"
USAGE_FIELDS = {"id", "model", "message_id", "latency_s", "finish_reason", "prompt_tokens", "completion_tokens", "cache_creation_input_tokens",
                "cache_read_input_tokens", "utc", "request_id", "cache_1h_tokens", "attempts"}   # bytegraft_loop's usage row (SPEC §9.4)
WINDOW = 1_000_000


def check(name: str, ok, detail=""):
    assert ok, f"FAILED {name} {detail}"
    COUNT["checks"] += 1


def raises(name: str, exc, fn, fragment: str = ""):
    try:
        fn()
    except exc as e:
        check(name, fragment in str(e), f"message {e!r} lacks {fragment!r}")
        return
    raise AssertionError(f"FAILED {name}: nothing raised")


# ------------------------------------------------------------------------------------------------ the fake folders
def write(path: pathlib.Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value, indent=1), encoding="utf-8")


def context(key: str, model: str, sign: str, i: int) -> dict:
    v = round((3 - i) * (1.0 if sign == "+" else -1.0) * (1 + len(key) / 10), 4)
    return {"value": v, "doc": f"d_c:{key}:{model}{sign}{i}", "set": "d_c" if i % 2 == 0 else "d_o",
            "before": f"Is there a \" k \" in \" market \"? Answer: \"Yes\" {key} {model}{sign}{i}", "at": " \"", "after": "No\"\n"}


def fake_folder(root: pathlib.Path) -> pathlib.Path:
    m = root / "mount"
    if m.exists():
        shutil.rmtree(m)
    write(m / "rounds/R1/stage_a.json", {"gap": {"gap_f": 30.5, "route": "gap_wide"}, "table": [{"id": "gap_wide", "fired": True}],
                                         "s50": {"S50": 100000, "by_rung": {"10000": {"id": "R1.keep.norm.10000", "G": 5.0},
                                                                            "100000": {"id": "R1.keep.norm.100000", "G": 15.0},
                                                                            "1000000": {"id": "R1.keep.norm.1000000", "G": 25.0}}},
                                         "o_reads": {"O": 20.0, "O_with_F_body": 31.0, "O_with_F_body_alpha_0.5": 25.0},
                                         "v26": {"A1_ulp": {"dev": {"G": 0.0, "changed": 0}}}})
    write(m / "rounds/R1/stage_a_ulp.json", {"dev": {"C": 23.8, "G": 0.0, "rows": "rounds/R1/ulp/items_dev.parquet"}})
    write(m / "rounds/R1/stage_a_dare.json", {"0.01": {"G": 3.0, "items": 120}})
    write(m / "rounds/R1/slice_keep.json", {"rungs": [100000, 10000], "100000": {"gate": {"G_dev": 4.0, "G_check": 4.0, "N": 100000}}})
    write(m / "swap_map.json", {"embed": 0.5, "body": 28.0, "decoder": 1.0, "head": 0.0, "norm": 0.2,
                                "body+decoder": {"G": 30.1, "G_tasks": {"spell": 40.0}, "items": "the 1,200 published items"}})
    write(m / "layer_map.json", {"n_layers": 16, "S_dev": 23.8, "single": {"15": 6.0}, "last_k": {"4": 22.0}})
    write(m / "BOARD_editor.md", "| id | G_dev | G_check | N |\n|---|---|---|---|\n| R1.F | 30.6 | 30.0 | 805306368 |\n"
                                 "| R1.keep.norm.100000 | 15.2 | 16.0 | 100000 |\n| R1.slice.gate.100000 | 4.1 | 4.0 | 100000 |\n")
    write(m / "lessons.jsonl", json.dumps({"id": "L1", "round": 1, "cause_tag": "late_layers", "claim": "the skill is in the last 4 layers"}) + "\n")
    write(m / "archive/R1.keep.norm.100000/patch.json", json.dumps([{"name": ARCHIVE_MARKER}]))
    write(m / "rounds/R1/DIAGNOSIS.md", A_DIAGNOSIS)
    write(m / "rounds/R1/first_errors.jsonl", "".join(json.dumps(r) + "\n" for r in first_error_rows()))
    write(m / "neurons_topk/neurons.json", {
        "chosen": [{"layer": l, "neuron": n, "source": "delta_norm", "gained": g, "lost": g - s, "score": s, "delta_norm": 1.0,
                    "why": ["copy_effect"]} for l, n, s, g in reversed(CHOSEN)],
        "comparison_by_delta_norm": [{"layer": l, "neuron": n, "delta_norm": 2.0, "why": ["delta"]} for l, n in COMPARISON],
        "uniform_comparison": [{"layer": l, "neuron": n, "why": ["uniform"]} for l, n in UNIFORM]})
    keys = [f"L{l}N{n}" for l, n, *_ in CHOSEN] + [f"L{l}N{n}" for l, n in UNIFORM + COMPARISON]
    for model in RD.MODELS:
        write(m / f"neurons_topk/{model}.json", {key: {sign: [context(key, model, sign, i) for i in range(3)] for sign in RD.SIGNS} for key in keys})
    return m


def sample_row(set_name: str, task: str, i: int, unit: str, correct: bool) -> dict:
    return {"id": f"{set_name}:{task}:{i:04d}", "task": task, "unit": unit, "word_rank": 1000 + i, "stratum": "fresh", "in_fit": 0,
            "prompt": f"Spell out the word \" {unit} \".\nAnswer: \"", "boundaries": [0, 2, 8, 10, 12, 14, 16, 19],
            "generated": " ".join(unit) if correct else unit, "gold": " ".join(unit), "stop": "L", "gold_prob": [0.9, 0.8],
            "gold_rank": [1, 1], "gen_prob": [0.9, 0.8], "first_error": None if correct else 1, "correct": correct,
            "strict_correct": correct, "strict_stop": "L"}


FE_WRONG = {"spell": 45, "del_word": 3}       # S-wrong `dev` rows per task in the fake first-divergence table; 45 > the 40 a request holds


def first_error_rows() -> list:
    """The fake first-divergence table: S-wrong and S-right `dev` rows and S-wrong published rows of two tasks."""
    rows = []
    for task, n in FE_WRONG.items():
        for i in range(n + 3):
            rows.append({"set": "dev", "id": f"dev:{task}:{i:04d}", "task": task, "question": f"Spell out the word \" market{i} \". Answer: \"",
                         "source": f"market{i}", "gold": " m a r k e t", "S": " m a r k e" if i < n else " m a r k e t", "F": " m a r k e t",
                         "S_correct": i >= n, "j_star": 10 if i < n else None, "margin": -0.5 if i < n else None, "deciding_byte_class": "letter"})
        rows.append({"set": "published", "id": f"published:{task}:0001", "task": task, "question": "Spell out the word \" garden \". Answer: \"",
                     "source": "garden", "gold": " g a r d e n", "S": " g a r d e", "F": " g a r d e n", "S_correct": False, "j_star": 10, "margin": -1.0,
                     "deciding_byte_class": "letter"})
    return rows


def fake_job_a(root: pathlib.Path) -> pathlib.Path:
    j = root / "job_a"
    if j.exists():
        shutil.rmtree(j)
    for name in SAMPLE_FILES:
        rows = [sample_row("dev", "spell", 0, "market", True), sample_row("dev", "spell", 1, "garden", False)]
        if name == "R1.S":
            rows.append(sample_row("check_r1", "spell", 3, "zoea", False))      # a `check` row the set filter must drop
        write(j / f"samples/{name}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    write(j / "LESSONS.md", "# Round 1, stage A\n\n| fired | read | lesson | next |\n|---|---|---|---|\n| yes | gap_wide | the gap is wide | read S50 |\n"
          "\n## S50\n| fired | read | lesson | next |\n|---|---|---|---|\n" + RATIO_ROW)
    return j


def fake_job_b(root: pathlib.Path) -> pathlib.Path:
    j = root / "job_b"
    if j.exists():
        shutil.rmtree(j)
    write(j / "board/rounds/R1/stage_b.json", {"rungs": [100000, 316228], **RAW_B, "fprime_half": False, "nodelta_wins": False,
                                               "table": [{"id": "fit_beats_keep", "fired": True}]})
    for name in B_SAMPLE_FILES:
        rows = [sample_row("dev", "spell", 0, "market", True), sample_row("dev", "spell", 1, "garden", False)]
        if name == "R1.fprime":
            rows.append(sample_row("check_r1", "spell", 3, "zoea", False))      # a `check` row the set filter must drop
        write(j / f"samples/{name}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    write(j / "LESSONS.md", "# Round 1, stage B and pre-registration 2\n\n## S50\n| fired | read | lesson | next |\n|---|---|---|---|\n" + RATIO_ROW)
    return j


def fake_board(root: pathlib.Path, rows=({"round": 1, "eta": ETA},), name: str = "board") -> pathlib.Path:
    """A results-table root holding eta.jsonl with `rows` (none: no eta.jsonl)."""
    b = root / name
    if b.exists():
        shutil.rmtree(b)
    b.mkdir(parents=True)
    if rows:
        write(b / "eta.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    return b


def check_file(root: pathlib.Path) -> str:
    path = root / "check_r1.jsonl"
    write(path, "".join(json.dumps({"word_or_sentence": w, "task": "spell"}) + "\n" for w in CHECK_WORDS))
    return str(path)


def copy_of(src: pathlib.Path, name: str) -> pathlib.Path:
    dst = src.parent / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


# ------------------------------------------------------------------------------------------------ the fake SDK client
def canned_line(key: str) -> dict:
    layer = int(re.match(r"L(\d+)N", key).group(1))
    return {"fires_in_S": f"{key}: the quote byte after Answer:", "changed_in_F": "fires on the quote before the edited word",
            "job": RD.JOBS[layer % 3]}


def canned_diagnosis(heads: list, openings: str = "- swap_map.json body+decoder G 30.1 exceeds the body alone 28.0; test: one entry.") -> str:
    body = {1: "The body, late layers (layer_map.json last_k.4 = 22.0).", 3: "S50 = 100,000 (stage_a.json s50.S50).", 7: openings}
    return "\n\n".join(f"{h}\n{body.get(i + 1, 'From the files above.')}" for i, h in enumerate(heads)) + "\n"


class FakeStream:
    def __init__(self, msg):
        self.msg, self.request_id = msg, "req_fake"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.msg


class FakeClient:
    """models.list, messages.count_tokens and messages.stream, the three the reader calls. `refuse` names one label whose job-line
    reply is a refusal; `fail_once` makes the first stream call a connection error, which call_with_retry must retry."""

    def __init__(self, model: str, window: int = WINDOW, diagnosis: str = "", refuse: str = "", fail_once: bool = False, listed=None):
        self.model, self.diagnosis, self.refuse, self.fail_once = model, diagnosis, refuse, fail_once
        self.counted, self.sent, self.n, self.lock = [], [], 0, threading.Lock()
        ids = [model, "claude-other-1"] if listed is None else listed
        self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id=i, max_input_tokens=window) for i in ids])
        self.messages = SimpleNamespace(count_tokens=self.count_tokens, stream=self.stream)

    def count_tokens(self, **b):
        assert "max_tokens" not in b, "count_tokens takes no max_tokens"
        self.counted.append(b)
        return SimpleNamespace(input_tokens=len(json.dumps(b, ensure_ascii=False)) // 4)

    def stream(self, **b):
        with self.lock:
            fail, self.fail_once = self.fail_once, False
            self.n += 1
            n = self.n
        if fail:
            raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
        self.sent.append(b)
        user = b["messages"][0]["content"]
        stop, content = "end_turn", [{"type": "thinking", "thinking": "summary", "signature": "sig"}]
        if "format" in b["output_config"]:
            key = re.match(r"Neuron (L\d+N\d+):", user).group(1)
            if key == self.refuse:
                stop, content = "refusal", []
            else:
                content.append({"type": "text", "text": json.dumps(canned_line(key))})
        else:
            content.append({"type": "text", "text": self.diagnosis})
        msg = anthropic.types.Message.model_validate({
            "id": f"msg_fake_{n}", "type": "message", "role": "assistant", "model": self.model, "content": content, "stop_reason": stop,
            "stop_sequence": None, "usage": {"input_tokens": len(user) // 4, "output_tokens": 120, "cache_creation_input_tokens": 0,
                                             "cache_read_input_tokens": 0}})
        return FakeStream(msg)


def go(m: pathlib.Path, job: pathlib.Path, out: pathlib.Path, kind: str, checks: str, client: FakeClient, reading: str = "R-A", **kw) -> int:
    keep = kw.pop("keep", False)
    if out.exists() and not keep:
        shutil.rmtree(out)
    return RD.run(RD.Api(client=client), m, job, reading, kind, 20261108, out, [checks], concurrency=kw.pop("concurrency", 3), key_name="key 0", **kw)


def bodies_of(out: pathlib.Path) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted((out / "requests" / "phase1").glob("*.json"))}


def phase2_text(out: pathlib.Path) -> str:
    return json.loads((out / "requests" / "phase2.json").read_text())["messages"][0]["content"]


def given_of(b: dict) -> dict:
    """The contexts a job-line request holds, read back from its text."""
    block = b["messages"][0]["content"].split(RD.CONTEXTS_OPEN, 1)[1].split(RD.CONTEXTS_CLOSE, 1)[0]
    out, where = {m: {s: [] for s in RD.SIGNS} for m in RD.MODELS}, None
    for line in block.splitlines():
        head = re.match(r"^([SF]), sign ([+-]): \d+ contexts$", line)
        if head:
            where = head.groups()
        else:
            out[where[0]][where[1]].append(json.loads(line))
    return out


def outside_contexts(b: dict) -> str:
    user = b["messages"][0]["content"]
    head, rest = user.split(RD.CONTEXTS_OPEN, 1)
    return json.dumps({**b, "messages": [{"role": "user", "content": head + rest.split(RD.CONTEXTS_CLOSE, 1)[1]}]}, sort_keys=True)


def is_permutation(reader: dict, control: dict) -> bool:
    """Every neuron's contexts (both models, both signs together) appear exactly once among the control's requests."""
    as_key = lambda g: json.dumps(g, sort_keys=True)  # noqa: E731
    return sorted(map(as_key, reader.values())) == sorted(map(as_key, control.values())) and len(set(map(as_key, control.values()))) == len(control)


def foreign_counts(mapping: dict) -> dict:
    return {(key, m, s): sum(src != key for src, _ in mapping["sources"][key][m][s]) for key in mapping["sources"] for m in RD.MODELS for s in RD.SIGNS}


def hash_mismatches(manifest: dict, roots: dict) -> list:
    return [key for key, h in manifest["inputs"].items()
            if hashlib.sha256((roots[key.split("/", 1)[0]] / key.split("/", 1)[1]).read_bytes()).hexdigest() != h]


def sample_labels(text: str) -> list:
    return sorted(re.findall(r'<file path="samples/(.+?)\.jsonl" from="the stage job\'s out/"', text))


# ------------------------------------------------------------------------------------------------ the checks
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    work = DRY.start("bytegraft_dryrun_reader", a.work)
    neurons_llm.RETRY_BASE_S = 0.0
    m, job, job_b, checks, board = fake_folder(work), fake_job_a(work), fake_job_b(work), check_file(work), fake_board(work)
    model, heads = RD.spec_model(), RD.headings(RD.BRIEF.read_text())
    good = canned_diagnosis(heads)
    n_neurons = len(CHOSEN) + len(UNIFORM)
    keys = [f"L{l}N{n}" for l, n, *_ in CHOSEN] + [f"L{l}N{n}" for l, n in UNIFORM]
    tables = {mm: json.loads((m / f"neurons_topk/{mm}.json").read_text()) for mm in RD.MODELS}

    # the brief's headings and the model id, read from the repo's files
    check("the brief's Output gives seven headings, 1 to 7, the last Openings", len(heads) == 7 and heads[-1] == "## 7. Openings", heads)
    check("the model id is SPEC §9.4's", model == "claude-opus-5-5", model)

    # the reader run, R-A: a connection error on the first request is retried, every reply is billed into usage.jsonl
    fake = FakeClient(model, diagnosis=good, fail_once=True)
    out = work / "out_reader"
    code = go(m, job, out, "reader", checks, fake)
    man = json.loads((out / "manifest.json").read_text())
    usage = RD.read_jsonl(out / "usage.jsonl")
    p2 = phase2_text(out)
    check("the reader run exits 0 with DIAGNOSIS.md as the reply", code == 0 and (out / "DIAGNOSIS.md").read_text() == good)
    check("the job-line neurons are the chosen in gain order, then the uniform", list(bodies_of(out)) == sorted(keys)
          and [r["neuron"] for r in RD.neurons(m)] == keys)
    check("one usage row per billed reply, with the editor's fields", len(usage) == n_neurons + 1 and all(set(r) == USAGE_FIELDS for r in usage),
          [sorted(set(r) ^ USAGE_FIELDS) for r in usage])
    check("the connection error was retried once by call_with_retry", sorted(r["attempts"] for r in usage) == [1] * n_neurons + [2])
    check("the manifest's dollars are the usage rows at the PRICES table", abs(man["dollars"]["list"] - round(sum(row_dollars(r, prices()) for r in usage), 4)) < 1e-9)
    check("token-count path: every request was counted through the client's count_tokens before it was sent",
          len(fake.counted) == n_neurons + 2 and len(fake.sent) == n_neurons + 1, (len(fake.counted), len(fake.sent)))
    check("no count_tokens body carries max_tokens, and every counted job-line body equals the one sent",
          all("max_tokens" not in b for b in fake.counted)
          and sorted(json.dumps(b, sort_keys=True) for b in fake.counted[1:n_neurons + 1]) ==
          sorted(json.dumps({k: v for k, v in b.items() if k != "max_tokens"}, sort_keys=True) for b in fake.sent[:-1]))
    check("every request is SPEC §9.4's model at effort high with no fallbacks", all(b["model"] == model and b["output_config"]["effort"] == "high"
                                                                                       and "fallbacks" not in b for b in fake.sent))
    counts = man["job_lines"]
    check("brief section 5's count on each list, from the job lines", counts["chosen"]["n"] == 4 and counts["uniform"]["n"] == 4
          and counts["chosen"]["adjacent"] == sum(RD.JOBS[l % 3] == "adjacent" for l, *_ in CHOSEN)
          and counts["uniform"]["adjacent_share"] == sum(RD.JOBS[l % 3] == "adjacent" for l, _ in UNIFORM) / 4, counts)

    # every input of R-A's rows is in the request text, from the place the brief's table names
    roots = {"folder": m, "job_out": job}
    reader_given = {k: given_of(b) for k, b in bodies_of(out).items()}
    whole = [key for key in man["inputs"] if not key.startswith("job_out/samples/") and key.split("/", 1)[1] not in RD.CONTEXT_FILES
             and key != "folder/rounds/R1/first_errors.jsonl"]
    source = {"folder": RD.FOLDER, "job_out": RD.JOB}
    shown_text = lambda key: (roots[key.split("/", 1)[0]] / key.split("/", 1)[1]).read_text().replace("ratio 0.73", "ratio " + RD.RATIO_MARK)  # noqa: E731
    absent = [key for key in whole if f'<file path="{key.split("/", 1)[1]}" from="{source[key.split("/", 1)[0]]}">\n'
              f'{shown_text(key)}\n</file>' not in p2]
    check("every R-A input but the contexts and samples is in the diagnosis request, whole, labelled with where it came from",
          not absent and len(whole) == 9 and len(man["inputs"]) == 11 + 1 + len(AT_S50), (absent, len(whole), len(man["inputs"])))
    sent = man["check_shown"]["first_errors"]["rows_sent"]
    fe_block = p2.split('<file path="rounds/R1/first_errors.jsonl"', 1)[1].split("</file>", 1)[0]
    fe_ids = re.findall(r'"id": "([^"]+)"', fe_block)
    check("the first-divergence table: up to 40 S-wrong dev rows per task (40 of spell's 45, all 3 of del_word's), no S-right or published row, "
          "after the per-task counts of the whole table; the manifest names the rows sent",
          sum(i.startswith("dev:spell:") for i in sent) == 40 and sum(i.startswith("dev:del_word:") for i in sent) == 3 and fe_ids == sent
          and all(int(i.rsplit(":", 1)[1]) < FE_WRONG[i.split(":")[1]] for i in sent) and "published:" not in fe_block
          and '"per_task_counts_of_the_whole_table"' in fe_block and man["check_shown"]["first_errors"]["per_task_counts"]["spell"]["dev"] == {"rows": 48, "S_wrong": 45},
          (len(sent), fe_ids[:3]))
    check("the first-divergence table, failing input: without the cap the draw would send all 45 of spell's S-wrong rows", FE_WRONG["spell"] > RD.FIRST_ERRORS_PER_TASK)
    check("the O reads reach the request inside stage_a.json, and no o_reads.json or archive file is read",
          '"O_with_F_body": 31.0' in p2 and "o_reads.json" not in json.dumps(man["inputs"])
          and all(ARCHIVE_MARKER not in json.dumps(b) for b in fake.sent))
    check("each job-line request holds exactly its neuron's contexts on S and on F", all(reader_given[k] == {mm: tables[mm][k] for mm in RD.MODELS} for k in keys))
    check("no job-line request says which list its neuron came from or its gain", not any(re.search(r"chosen|uniform|gain|score", json.dumps(b))
                                                                                       for b in bodies_of(out).values()))
    check("the diagnosis request holds READER_BRIEF.md whole, MISSION's words table and the 8 job lines",
          RD.BRIEF.read_text() in p2 and "| bank mount | the editor's data folder |" in p2 and p2.count('"fires_in_S"') == n_neurons)
    for reading, rows in RD.READINGS.items():
        for row, src, pattern in rows:
            bare_m = copy_of(m, "mount_missing") if src == RD.FOLDER else m
            base_job = job if reading == "R-A" else job_b
            bare_j = copy_of(base_job, "job_missing") if src == RD.JOB else base_job
            for p in (bare_m if src == RD.FOLDER else bare_j).glob(pattern):
                p.unlink()
            fake_missing = FakeClient(model, diagnosis=good)
            raises(f"{reading} without {row} raises before any API call", RD.ReaderError,
                   lambda: go(bare_m, bare_j, work / "out_missing", "reader", checks, fake_missing, reading=reading, board=board), pattern)
            check(f"{reading}: nothing counted or sent without {row}", not fake_missing.counted and not fake_missing.sent)

    # the samples: the subset at S50, dev rows only, without boundaries; the check row dropped, and refused by the scan if left in
    sam = man["samples"]
    check("samples, S50 set: R1.S, R1.F, R1.empty, every swap, the keep entries at S50 = 100,000 and every slice, nothing else",
          sam["entries"] == AT_S50 and sample_labels(p2) == AT_S50 and sam["patch_size"] == 100000 and sam["patch_size_from"] == "s50.S50", sam)
    check("samples: the row count and the dropped check row are recorded", sam["rows"] == 2 * len(AT_S50) and sam["dropped_not_dev"] == 1, sam)
    raw_s = (job / "samples/R1.S.jsonl").read_text()
    check("samples: the boundaries field is in the files and not in the request", '"boundaries"' in raw_s and '"boundaries"' not in p2)
    check("samples: the check-set row is in R1.S's file and not in the request", CHECK_ROW in raw_s and CHECK_ROW not in p2)
    raises("samples, failing input: R1.S's rows unfiltered are refused by the leak scan", W.BoardError,
           lambda: RD.scan(W.leak_pattern(CHECK_WORDS), {"R1.S samples unfiltered": raw_s}), "R1.S samples unfiltered")
    null_m = copy_of(m, "mount_s50_null")
    stage_a = json.loads((null_m / "rounds/R1/stage_a.json").read_text())
    stage_a["s50"]["S50"] = None
    write(null_m / "rounds/R1/stage_a.json", stage_a)
    out_n = work / "out_s50_null"
    code_n = go(null_m, job, out_n, "reader", checks, FakeClient(model, diagnosis=good))
    sam_n = json.loads((out_n / "manifest.json").read_text())["samples"]
    check("samples, S50 null: the keep entries at the largest patch size read, 1,000,000, the rest as before",
          code_n == 0 and sam_n["entries"] == AT_TOP and sample_labels(phase2_text(out_n)) == AT_TOP and sam_n["patch_size"] == 1000000
          and "largest" in sam_n["patch_size_from"], sam_n)
    no_s = copy_of(job, "job_no_rs")
    (no_s / "samples/R1.S.jsonl").unlink()
    fake_no_s = FakeClient(model, diagnosis=good)
    raises("samples, failing input: a stage job out/ without R1.S's samples raises", RD.ReaderError,
           lambda: go(m, no_s, work / "out_no_rs", "reader", checks, fake_no_s), "['R1.S']")
    check("nothing counted or sent without R1.S's samples", not fake_no_s.counted and not fake_no_s.sent)

    # the S50 row's ratio, drawn from check: in the stage job's LESSONS.md, not in the request; the manifest counts it
    check("LESSONS.md's ratio: in the file, replaced in the request by the mark, counted in the manifest (R-A)",
          "ratio 0.73" in (job / "LESSONS.md").read_text() and "0.73" not in p2 and f"ratio {RD.RATIO_MARK} leaves little room" in p2
          and man["check_shown"]["ratios_removed"] == {"LESSONS.md": 1}, man["check_shown"])
    check("ratio, failing input: the LESSONS.md text as filed holds the ratio, so a request built from it unchanged would carry it",
          "ratio 0.73" in (job / "LESSONS.md").read_text() and RD.RATIO.search((job / "LESSONS.md").read_text()) is not None)

    # the leak scan: planted check words in a context and in LESSONS.md raise before any API call, without printing the word
    planted = copy_of(m, "mount_leak_context")
    s = json.loads((planted / "neurons_topk/S.json").read_text())
    s[keys[0]]["+"][1]["before"] += " the word Zoea here"
    write(planted / "neurons_topk/S.json", s)
    fake_leak = FakeClient(model, diagnosis=good)
    raises("a check word planted in a context of S.json raises", W.BoardError, lambda: go(planted, job, work / "out_leak", "reader", checks, fake_leak),
           f"the job-line request of {keys[0]}")
    check("nothing counted or sent after the context leak", not fake_leak.counted and not fake_leak.sent)
    for name, text in (("a check word", "| yes | gap | it said zoea | - |\n"), ("a spelled check word", "| yes | gap | f a d e | - |\n"),
                       ("a check sentence in another case", "| yes | gap | THE QUIET ZEBRA SANG. | - |\n")):
        planted_j = copy_of(job, "job_leak_lessons")
        write(planted_j / "LESSONS.md", (planted_j / "LESSONS.md").read_text() + text)
        fake_leak = FakeClient(model, diagnosis=good)
        raises(f"{name} planted in the stage job's LESSONS.md raises", W.BoardError,
               lambda: go(m, planted_j, work / "out_leak", "reader", checks, fake_leak), "the diagnosis request")
        check(f"nothing counted or sent after {name} in LESSONS.md", not fake_leak.counted and not fake_leak.sent)
    planted_j = copy_of(job, "job_leak_lessons")
    write(planted_j / "LESSONS.md", (planted_j / "LESSONS.md").read_text() + "zoea\n")
    raises("the leak message names the offset, not the word", W.BoardError,
           lambda: go(m, planted_j, work / "out_leak", "reader", checks, FakeClient(model)), "at character")
    check("the clean folders pass the same scan (the reader run above)", code == 0)

    # the shuffled control: a permutation of the 100 (here 8), fixed points counted and recorded
    out_s = work / "out_shuffled"
    code_s = go(m, job, out_s, "shuffled", checks, FakeClient(model, diagnosis=good))
    mapping = json.loads((out_s / "controls" / "shuffled_mapping.json").read_text())
    shuffled_given = {k: given_of(b) for k, b in bodies_of(out_s).items()}
    check("the shuffled run exits 0 and writes its mapping beside the outputs", code_s == 0 and mapping["seed"] == 20261108)
    check("shuffled: every neuron's contexts appear exactly once", is_permutation(reader_given, shuffled_given))
    check("shuffled: each label holds the contexts of the neuron its mapping names", all(shuffled_given[lab] == reader_given[src]
                                                                                       for lab, src in mapping["contexts_of"].items()))
    fixed = sum(lab == src for lab, src in mapping["contexts_of"].items())
    check("shuffled: the fixed-point count is recorded, in the mapping and the manifest",
          mapping["fixed_points"] == fixed == json.loads((out_s / "manifest.json").read_text())["controls"]["fixed_points"] and fixed < n_neurons, fixed)
    doubled = dict(shuffled_given)
    doubled[keys[0]] = doubled[keys[1]]
    check("shuffled, failing input: a label given twice is not a permutation", not is_permutation(reader_given, doubled))
    check("no request holds the mapping or the run's name", all("contexts_of" not in json.dumps(b) and "shuffled" not in json.dumps(b)
                                                                for b in bodies_of(out_s).values()))

    # the mixed control: exactly round(0.7 x n) foreign contexts per neuron, sign and model
    out_m = work / "out_mixed"
    code_m = go(m, job, out_m, "mixed", checks, FakeClient(model, diagnosis=good))
    mixing = json.loads((out_m / "controls" / "mixed_mapping.json").read_text())
    mixed_given = {k: given_of(b) for k, b in bodies_of(out_m).items()}
    want = (RD.MIX_TENTHS * 3 + 5) // 10
    check("the mixed run exits 0", code_m == 0 and want == 2)
    check("mixed: exactly round(0.7 x 3) = 2 foreign contexts per neuron, sign and model", set(foreign_counts(mixing).values()) == {want}
          and len(foreign_counts(mixing)) == n_neurons * 4)
    check("mixed: each request's contexts are the sources its mapping names, own ones from the neuron itself",
          all(mixed_given[k][mm][sg] == [tables[mm][src][sg][j] for src, j in mixing["sources"][k][mm][sg]]
              for k in keys for mm in RD.MODELS for sg in RD.SIGNS))
    check("mixed: the contexts kept are distinct contexts of the neuron itself, 3 - 2 = 1 per sign and model",
          all(len({j for src, j in mixing["sources"][k][mm][sg] if src == k}) == 3 - want for k in keys for mm in RD.MODELS for sg in RD.SIGNS))
    reverted = json.loads(json.dumps(mixing))
    first = reverted["sources"][keys[0]]["S"]["+"]
    first[[i for i, (src, _) in enumerate(first) if src != keys[0]][0]] = [keys[0], 0]
    check("mixed, failing input: one foreign context put back is counted 1, not 2", foreign_counts(reverted)[(keys[0], "S", "+")] == want - 1)

    # the three runs' prompts are byte-identical apart from the contexts
    runs = {"reader": bodies_of(out), "shuffled": bodies_of(out_s), "mixed": bodies_of(out_m)}
    check("job-line requests: identical across the three runs outside the contexts", all(outside_contexts(runs["reader"][k]) == outside_contexts(runs[r][k])
                                                                                          for k in keys for r in ("shuffled", "mixed")))
    check("the diagnosis requests are identical across the three runs (canned job lines)",
          len({(o / "requests" / "phase2.json").read_text() for o in (out, out_s, out_m)}) == 1)
    check("the contexts did change: shuffled on every label but the fixed points, mixed on every label",
          sum(reader_given[k] != shuffled_given[k] for k in keys) == n_neurons - fixed and all(reader_given[k] != mixed_given[k] for k in keys))
    edited = json.loads(json.dumps(runs["mixed"][keys[0]]))
    edited["system"] = edited["system"].replace("byte-level", "byte level")
    check("identical-prompt check, failing input: one byte changed outside the contexts is seen", outside_contexts(edited) != outside_contexts(runs["reader"][keys[0]]))

    # the validator, and a rejected diagnosis kept as DIAGNOSIS.rejected.md with a non-zero exit
    pattern = W.leak_pattern(CHECK_WORDS)
    no_openings = "\n".join(line for line in good.splitlines() if line != "## 7. Openings")
    check("the validator accepts the canned diagnosis", RD.validate(good, heads, pattern) == [])
    check("the validator rejects a diagnosis without Openings", any("Openings" in r for r in RD.validate(no_openings, heads, pattern)))
    check("the validator rejects a diagnosis with a check word", any("check word" in r for r in RD.validate(good.replace("late layers", "late zoea layers"), heads, pattern)))
    check("the validator rejects an empty Openings", any("empty" in r for r in RD.validate(canned_diagnosis(heads, openings=""), heads, pattern)))
    check("the validator accepts Openings that say none seen", RD.validate(canned_diagnosis(heads, openings="none seen"), heads, pattern) == [])
    swapped = good.replace("## 1. Where the skill lives", "## 1. TEMP").replace("## 2. What kind of change made it", "## 1. Where the skill lives").replace("## 1. TEMP", "## 2. What kind of change made it")
    check("the validator rejects headings out of order", any("out of order" in r for r in RD.validate(swapped, heads, pattern)))
    out_r = work / "out_rejected"
    code_r = go(m, job, out_r, "reader", checks, FakeClient(model, diagnosis=no_openings))
    man_r = json.loads((out_r / "manifest.json").read_text())
    check("a rejected diagnosis: exit 1, DIAGNOSIS.rejected.md kept, no DIAGNOSIS.md, the reason in the manifest",
          code_r == 1 and (out_r / "DIAGNOSIS.rejected.md").read_text() == no_openings and not (out_r / "DIAGNOSIS.md").exists()
          and man_r["diagnosis"]["reasons"])
    raises("a second run into a folder that holds a phase-2 reply raises", RD.ReaderError,
           lambda: go(m, job, out_r, "reader", checks, FakeClient(model, diagnosis=good), keep=True), "already holds a phase-2 reply")

    # the manifest's file hashes, over both sources
    check("the manifest's input hashes match the files of both sources", hash_mismatches(man, roots) == [] and set(man["repo_files"]) ==
          {"studies/bytegraft/scripts/READER_BRIEF.md", "studies/bytegraft/MISSION.md", "studies/bytegraft/SPEC.md"}
          and any(k.startswith("job_out/") for k in man["inputs"]) and any(k.startswith("folder/") for k in man["inputs"]))
    altered_m, altered_j = copy_of(m, "mount_altered"), copy_of(job, "job_altered")
    write(altered_m / "swap_map.json", (altered_m / "swap_map.json").read_text() + " ")
    write(altered_j / "LESSONS.md", (altered_j / "LESSONS.md").read_text() + " ")
    check("hash check, failing input: a file changed after the run is named, in either source",
          hash_mismatches(man, {"folder": altered_m, "job_out": altered_j}) == ["folder/swap_map.json", "job_out/LESSONS.md"])

    # the drop-rows path: an oversized per-item array leaves the record and is named; an oversized record without one is refused
    out_c = work / "out_count"
    go(m, job, out_c, "reader", checks, FakeClient(model, diagnosis=good), count_only=True)
    before = json.loads((out_c / "manifest.json").read_text())["tokens"]["counted"]["phase2_before_job_lines"]
    window = before + RD.JOB_LINE_TOKENS * n_neurons + RD.MAX_TOKENS["phase2"] + 1000
    big = copy_of(m, "mount_big")
    write(big / "rounds/R1/stage_a_dare.json", {"0.01": {"G": 3.0, "items": 120, "per_task": {"rows": [{"id": f"dev:spell:{i:04d}", "correct": i % 2 == 0}
                                                                                                         for i in range(2000)]}}})
    fake_big = FakeClient(model, window=window, diagnosis=good)
    code_b = go(big, job, work / "out_big", "reader", checks, fake_big)
    man_b = json.loads((work / "out_big" / "manifest.json").read_text())
    check("count-only counts and sends nothing", json.loads((out_c / "manifest.json").read_text())["count_only"] and not (out_c / "usage.jsonl").exists())
    check("drop rows: the oversized array leaves the record, is named in the manifest, and the run stands",
          code_b == 0 and man_b["dropped"] == {"rounds/R1/stage_a_dare.json": ["0.01.per_task.rows"]}
          and "dev:spell:1999" not in fake_big.sent[-1]["messages"][0]["content"] and '"items": 120' in fake_big.sent[-1]["messages"][0]["content"],
          man_b["dropped"])
    check("drop rows: the count before and after the drop are both recorded", man_b["tokens"]["counted"]["phase2_before_job_lines"] + RD.JOB_LINE_TOKENS * n_neurons
          > window - RD.MAX_TOKENS["phase2"] >= man_b["tokens"]["counted"]["phase2_before_job_lines_after_drop"] + RD.JOB_LINE_TOKENS * n_neurons)
    blob = copy_of(m, "mount_blob")
    write(blob / "rounds/R1/stage_a_dare.json", {"0.01": {"G": 3.0, "note": "x" * 80000}})
    fake_blob = FakeClient(model, window=window, diagnosis=good)
    raises("drop rows, failing input: an oversized record with no per-item array is refused", RD.ReaderError,
           lambda: go(blob, job, work / "out_blob", "reader", checks, fake_blob), "Nothing was sent")
    check("nothing sent when the diagnosis request cannot fit", not fake_blob.sent)

    # the model list, and the resume of phase 1 after a billed refusal
    fake_list = FakeClient(model, listed=["claude-other-1"])
    raises("a model list without SPEC §9.4's id stops with the list printed", RD.ReaderError,
           lambda: go(m, job, work / "out_list", "reader", checks, fake_list), "['claude-other-1']")
    check("nothing counted or sent when the model is not listed", not fake_list.counted and not fake_list.sent)
    out_f = work / "out_resume"
    fake_refuse = FakeClient(model, diagnosis=good, refuse=keys[-1])
    raises("a refused job line stops the run after the others are kept", RD.ReaderError,
           lambda: go(m, job, out_f, "reader", checks, fake_refuse, concurrency=1), keys[-1])
    kept = RD.read_jsonl(out_f / "phase1" / "job_lines.jsonl")
    check("the refused reply is billed into usage.jsonl and kept, the other lines kept",
          len(RD.read_jsonl(out_f / "usage.jsonl")) == n_neurons and (out_f / "phase1" / "failed" / f"{keys[-1]}.json").exists()
          and len(kept) == n_neurons - 1 and not (out_f / "phase2").exists())
    fake_resume = FakeClient(model, diagnosis=good)
    code_f = go(m, job, out_f, "reader", checks, fake_resume, keep=True)
    check("a rerun into the same folder sends only the neuron it lacks, then the diagnosis",
          code_f == 0 and len(fake_resume.sent) == 2 and len(RD.read_jsonl(out_f / "usage.jsonl")) == n_neurons + 2)
    # the dollar cap: the reply that reaches it stops phase 1, a rerun still at the cap sends nothing, and the diagnosis waits for room
    out_cap, fake_cap = work / "out_cap", FakeClient(model, diagnosis=good)
    raises("the dollar cap stops phase 1 after the reply that reaches it", RD.ReaderError,
           lambda: go(m, job, out_cap, "reader", checks, fake_cap, concurrency=1, max_dollars=1e-9), "dollar cap")
    one = RD.spent(out_cap)
    check("one reply billed, kept with its line, no diagnosis request", len(fake_cap.sent) == 1 and len(RD.read_jsonl(out_cap / "usage.jsonl")) == 1
          and len(RD.read_jsonl(out_cap / "phase1" / "job_lines.jsonl")) == 1 and one > 0 and not (out_cap / "phase2").exists())
    fake_held = FakeClient(model, diagnosis=good)
    raises("a rerun with the cap already reached sends nothing", RD.ReaderError,
           lambda: go(m, job, out_cap, "reader", checks, fake_held, max_dollars=one, keep=True), "dollar cap")
    check("nothing sent by the held rerun", not fake_held.sent)
    fake_p1 = FakeClient(model, diagnosis=good)
    raises("the diagnosis request is not sent once phase 1 reaches the cap", RD.ReaderError,
           lambda: go(m, job, out_cap, "reader", checks, fake_p1, max_dollars=one * 1.5, keep=True), "dollar cap")
    check("phase 1 ran to the cap and stopped, no diagnosis request", len(fake_p1.sent) >= 1 and all("format" in b["output_config"] for b in fake_p1.sent)
          and not (out_cap / "phase2").exists())
    code_cap = go(m, job, out_cap, "reader", checks, FakeClient(model, diagnosis=good), keep=True)
    check("with the default cap the same folder finishes", code_cap == 0 and len(RD.read_jsonl(out_cap / "usage.jsonl")) == n_neurons + 1
          and json.loads((out_cap / "manifest.json").read_text())["dollars"]["max"] == RD.MAX_DOLLARS)
    other = work / "out_other"
    shutil.copytree(out_f, other, dirs_exist_ok=True)
    (other / "phase2" / "response.json").unlink()
    raises("a stored job line from another request raises", RD.ReaderError,
           lambda: go(m, job, other, "shuffled", checks, FakeClient(model, diagnosis=good), keep=True), "from another request")

    # R-B: stage_b.json, the samples and LESSONS.md from the stage B job's out/; BOARD_editor.md, lessons.jsonl, R-A's DIAGNOSIS.md and
    # the neuron map from the folder; stage_b.json's check values rounded with round 1's η from eta.jsonl at the results-table root
    out_rb = work / "out_rb"
    code_rb = go(m, job_b, out_rb, "reader", checks, FakeClient(model, diagnosis=good), reading="R-B", board=board)
    man_rb, p2_rb = json.loads((out_rb / "manifest.json").read_text()), phase2_text(out_rb)
    check("R-B exits 0 and reads exactly its rows, the three new ones among them (stage B's samples and LESSONS.md, R-A's DIAGNOSIS.md)",
          code_rb == 0 and man_rb["reading"] == "R-B" and sorted(man_rb["inputs"]) == sorted(
              ["job_out/board/rounds/R1/stage_b.json", "folder/BOARD_editor.md", "folder/lessons.jsonl", "folder/rounds/R1/DIAGNOSIS.md",
               "folder/neurons_topk/neurons.json", "folder/neurons_topk/S.json", "folder/neurons_topk/F.json", "job_out/LESSONS.md", "folder/rounds/R1/first_errors.jsonl",
               *[f"job_out/samples/{n}.jsonl" for n in B_SAMPLE_FILES]]), sorted(man_rb["inputs"]))
    stage_b_shown = json.loads(re.search(r'<file path="board/rounds/R1/stage_b.json" from="[^"]+">\n(.*?)\n</file>', p2_rb, re.S).group(1))
    check("R-B, η grid: stage_b.json's raw 12.34 and the other check values land on round 1's η grid of 1.5, by hand",
          {k: stage_b_shown[k] for k in SHOWN_B} == SHOWN_B and "12.34" not in p2_rb and "9.87" not in p2_rb
          and man_rb["check_shown"]["check_rounded"] == {"board/rounds/R1/stage_b.json": ETA}, {k: stage_b_shown[k] for k in SHOWN_B})
    check("R-B: stage_b.json's pass/fail flags and outcome rows pass as the job wrote them",
          stage_b_shown["fprime_half"] is False and stage_b_shown["table"] == [{"id": "fit_beats_keep", "fired": True}])
    sam_b = man_rb["samples"]
    check("R-B samples: every stage B entry, dev rows only, without boundaries; the check row dropped",
          sam_b["entries"] == sorted(B_SAMPLE_FILES) and sample_labels(p2_rb) == sorted(B_SAMPLE_FILES) and sam_b["rows"] == 2 * len(B_SAMPLE_FILES)
          and sam_b["dropped_not_dev"] == 1 and CHECK_ROW not in p2_rb and '"boundaries"' not in p2_rb, sam_b)
    check("R-B: stage B's LESSONS.md with its ratio replaced, and R-A's DIAGNOSIS.md whole from the folder; no stage A record",
          "Round 1, stage B and pre-registration 2" in p2_rb and "0.73" not in p2_rb and f"ratio {RD.RATIO_MARK}" in p2_rb
          and man_rb["check_shown"]["ratios_removed"] == {"LESSONS.md": 1}
          and f'<file path="rounds/R1/DIAGNOSIS.md" from="{RD.FOLDER}">\n{A_DIAGNOSIS}\n</file>' in p2_rb and "stage_a.json" not in json.dumps(man_rb["inputs"]))
    check("R-B's job-line requests equal R-A's (the same neuron map)", bodies_of(out_rb) == bodies_of(out))
    whole_fields = dict(W.CHECK_FIELDS)
    del W.CHECK_FIELDS["stage_b.json"]
    out_raw = work / "out_rb_raw"
    go(m, job_b, out_raw, "reader", checks, FakeClient(model, diagnosis=good), reading="R-B", board=board)
    W.CHECK_FIELDS.update(whole_fields)
    check("η grid, failing input: with no stage_b.json entry in CHECK_FIELDS the raw 12.34 reaches the request",
          "12.34" in phase2_text(out_raw) and json.loads((out_raw / "manifest.json").read_text())["check_shown"]["check_rounded"] == {})
    for label, b in (("no eta.jsonl", fake_board(work, rows=(), name="board_none")),
                     ("an eta.jsonl without round 1", fake_board(work, rows=({"round": 2, "eta": 2.0},), name="board_r2")), ("no results-table root", None)):
        fake_eta = FakeClient(model, diagnosis=good)
        raises(f"R-B with {label} stops before any API call", RD.ReaderError,
               lambda: go(m, job_b, work / "out_rb_eta", "reader", checks, fake_eta, reading="R-B", board=b), "has no η")
        check(f"R-B with {label}: nothing counted or sent", not fake_eta.counted and not fake_eta.sent)

    # the CLI: main() on local folders, the SDK client replaced through Api's own `client` argument
    real_api, asked = RD.Api, []

    def cli(out_dir: pathlib.Path, root: pathlib.Path, run_kind: str, *extra: str, diagnosis: str = good) -> int:
        RD.Api = lambda key_env: asked.append(key_env) or real_api(client=FakeClient(model, diagnosis=diagnosis))
        shutil.rmtree(out_dir, ignore_errors=True)
        sys.argv = ["bytegraft_reader", "--reading", "R-A", "--mount", str(m), "--job-out", str(job), "--board", str(root), "--run", run_kind,
                    "--seed", "7", "--key-env", "NO_KEY_IN_A_DRY_RUN", "--key-name", "key 0", "--check-words", checks, "--out", str(out_dir),
                    "--concurrency", "2", *extra]
        try:
            return RD.main()
        finally:
            RD.Api = real_api
    out_cli, root_ctl = work / "out_cli", fake_board(work, name="board_control")
    code_cli = cli(out_cli, root_ctl, "mixed")
    check("the reader wrote its command beside its output, the key's variable name and no key", json.loads((out_cli / "args.json").read_text())["args"]["key_env"] == "NO_KEY_IN_A_DRY_RUN")
    man_cli = json.loads((out_cli / "manifest.json").read_text())
    check("the CLI runs end to end on local folders: exit 0, DIAGNOSIS.md, the reading, run, seed and key variable as given",
          code_cli == 0 and (out_cli / "DIAGNOSIS.md").exists() and man_cli["reading"] == "R-A" and man_cli["run"] == "mixed" and man_cli["seed"] == 7
          and asked == ["NO_KEY_IN_A_DRY_RUN"] and (out_cli / "controls" / "mixed_mapping.json").exists())
    check("a control run leaves the results-table root as it was: eta.jsonl alone, no DIAGNOSIS.md",
          sorted(str(p.relative_to(root_ctl)) for p in root_ctl.rglob("*")) == ["eta.jsonl"])
    raises("publish, failing input: --publish on a control run stops before any request", RD.ReaderError,
           lambda: cli(work / "out_cli_pub_mixed", root_ctl, "shuffled", "--publish"), "--publish is for the reader run")
    check("nothing copied by the refused control run, which wrote only its command", not (root_ctl / RD.PUBLISH["R-A"]).exists()
          and sorted(q.name for q in (work / "out_cli_pub_mixed").iterdir()) == ["args.json"])

    # the copy of R-A's DIAGNOSIS.md to the results-table root, through a local root
    root_pub, out_pub = fake_board(work, name="board_publish"), work / "out_cli_pub"
    code_pub = cli(out_pub, root_pub, "reader", "--publish")
    check("publish: R-A's reader run copies DIAGNOSIS.md that passed its check to rounds/R1/DIAGNOSIS.md under the root",
          code_pub == 0 and (root_pub / "rounds/R1/DIAGNOSIS.md").read_text() == (out_pub / "DIAGNOSIS.md").read_text() == good)
    write(root_pub / "rounds/R1/DIAGNOSIS.md", "an earlier diagnosis\n")
    raises("publish, failing input: a DIAGNOSIS.md already at the root is not copied over", RD.ReaderError,
           lambda: cli(work / "out_cli_pub2", root_pub, "reader", "--publish"), "already exists")
    check("the earlier file stands", (root_pub / "rounds/R1/DIAGNOSIS.md").read_text() == "an earlier diagnosis\n")
    root_rej = fake_board(work, name="board_rejected")
    code_rej = cli(work / "out_cli_rej", root_rej, "reader", "--publish", diagnosis=no_openings)
    check("publish: a rejected diagnosis (exit 1) is not copied", code_rej == 1 and not (root_rej / "rounds").exists())

    DRY.done(work)
    print(f"BYTEGRAFT_DRYRUN_READER_OK {COUNT['checks']} checks")


if __name__ == "__main__":
    main()
