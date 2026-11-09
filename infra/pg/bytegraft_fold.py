"""BYTEGRAFT `fold` on a subset of an OLMES task (SPEC §3.6, NOTES_core P5).

The OLMES CLI has no filter by document index, only `limit` with `random_subsample_seed`, and the guards need the first 300 and the
first 2,000 of a fixed permutation. So this reader builds OLMES's own request instances once, keeps the documents asked for, and calls
OLMES's own `loglikelihood_verbose`. Contexts, few-shot blocks and the folded score are OLMES's. What it leaves out is the second copy
of each request with the unconditioned prompt, which only `acc_uncond` reads and no retained task uses as its primary metric.

A retained task's document index runs across its subtasks in suite order, so `mmlu:rc::olmes` is one list of all 57 subjects, and
`limit` is dropped, since the permutation covers all documents.

`pretrained` is the live working model, so a read takes whatever state that model holds and no second copy goes on the GPU.
Row fields are those of `items_fold.parquet` (§6), plus `unit` and `task`, so `bootstrap_pair` reads them. `oe_eval` is imported inside
the functions that need it, since it is only on an instance.
Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import collections
import copy
import sys
import types

from infra.pg.bytegraft_items import TASKS

CUTE = "cute"
RETAINED = ("arc:rc::olmes:full", "mmlu:rc::olmes", "hellaswag:rc::olmes:full", "lambada")
UNCOND_OFFSET = 1_000_000     # OLMES's `uncond_docid_offset`: a doc id above it is the unconditioned copy of a request
PUBLISHED_PER_TASK = None     # `published` reads every document of the 12 tasks; the GPU smoke test sets 2, the first two of each task


def group_requests(instances: list, offset: int = UNCOND_OFFSET) -> list:
    """OLMES request instances to one group per document, in doc id order. The unconditioned copies go."""
    docs: dict = {}
    for ins in instances:
        if ins.doc_id < offset:
            docs.setdefault(ins.doc_id, []).append(ins)
    assert sorted(docs) == list(range(len(docs))), "OLMES doc ids have a hole"
    return [sorted(docs[d], key=lambda x: x.idx) for d in sorted(docs)]


def uncond_requests(instances: list, offset: int = UNCOND_OFFSET) -> dict:
    """The unconditioned copies, {doc id: instances in idx order}, for a task whose primary metric is `acc_uncond`."""
    docs: dict = {}
    for ins in instances:
        if ins.doc_id >= offset:
            docs.setdefault(ins.doc_id - offset, []).append(ins)
    return {d: sorted(group, key=lambda x: x.idx) for d, group in docs.items()}


def per_char(continuation: str, sum_logits: float) -> float:
    return sum_logits / max(len(continuation), 1)


def choice_scores(group: list, outputs: list, primary: str) -> list:
    """The per-choice score the task's primary metric picks by, from `metrics_metric.py` `MCAccuracy.process_one_doc`."""
    assert primary in ("acc_raw", "acc_per_char", "greedy_acc", "acc_uncond"), primary
    if primary == "acc_per_char":
        return [per_char(ins.request.continuation, out["sum_logits"]) for ins, out in zip(group, outputs)]
    if primary == "acc_uncond":      # `outputs` holds the group, then its unconditioned copies
        n = len(group)
        assert len(outputs) == 2 * n, (len(outputs), n)
        return [c["sum_logits"] - u["sum_logits"] for c, u in zip(outputs[:n], outputs[n:])]
    return [out["sum_logits"] for out in outputs]


def doc_row(name: str, index: int, doc: dict, outputs: list) -> dict:
    """One `items_fold` row. `greedy_acc` reads whether the gold bytes are the greedy path, and the rest pick the best choice."""
    group, primary = doc["group"], doc["primary"]
    scores = choice_scores(group, outputs, primary)
    if primary == "greedy_acc":
        assert len(group) == 1, name
        chosen, gold, correct = 0, 0, bool(outputs[0]["is_greedy"])
    else:
        chosen = group[scores.index(max(scores))].idx
        gold = group[0].label
        correct = chosen == gold
    return {"id": f"{name}:{index:05d}", "task": name, "unit": str(index), "subtask": doc["subtask"], "scores": scores,
            "chosen": chosen, "gold": gold, "correct": correct}


# OLMES at the eval pin b501f111 reads the `revision` key (read 2026-11-09): `Task.download` passes
# `revision=self.task_config.get("revision")` to `MOUNTED_WEKA_DATASET_WRAPPER.load_dataset` (oe_eval/tasks/base_task.py:172-180, the key
# at :178), which hands it to `datasets.load_dataset` (oe_eval/utilities/datasets_wrapper.py:379-395, `fallback_to_hf`; :324-330 on the
# mounted-cache path, which needs a cache this instance does not have). `Task.__init__` keeps every key of the config it is given
# (`get_dict_with_defaults`, oe_eval/utils.py:80-95), and the ARC, MMLU and HellaSwag task classes (oe_eval/tasks/oe_eval_tasks/arc.py,
# mmlu.py, hellaswag.py) do not override `download`.
def task_config(alias: str, suite: str, revisions: dict, configs: dict) -> dict:
    """OLMES's config of task `alias` from `configs` (TASK_CONFIGS), a subtask of `suite` (the same name when it is not a suite), with its
    dataset revision: the subtask's own key in `revisions`, else the suite's key, so a pin keyed by a suite name (`mmlu:rc::olmes`, 57
    subtasks; `arc:rc::olmes:full`, 2) reaches every subtask; no revision, OLMES's default, when neither is pinned."""
    config = copy.deepcopy(configs[alias])
    config.pop("limit", None)
    config.setdefault("metadata", {})["alias"] = alias
    pin = revisions.get(alias, revisions.get(suite))
    if pin is not None:
        config["revision"] = pin
    return config


def aliases(name: str, suites: dict) -> list:
    """The subtasks of `name` in `suites` (TASK_SUITE_CONFIGS), in suite order, or `name` alone when it is not a suite."""
    return list(suites[name]["tasks"]) if name in suites else [name]


def no_judges() -> None:
    """`oe_eval.metrics.model_judge` imports every model backend for LLM judge metrics, which no task here uses. Call before any `oe_eval`
    task import. A judge call raises."""
    def load_judge_model(*args, **kwargs):
        raise RuntimeError("BYTEGRAFT has no judge models")
    stub = types.ModuleType("oe_eval.utilities.model_utils")
    stub.load_judge_model = load_judge_model
    sys.modules["oe_eval.utilities.model_utils"] = stub


def load_task(config: dict):
    """OLMES `run_eval.load_task` at the pin, on the task registry. `run_eval` itself imports every model backend, none of them used here."""
    no_judges()
    from oe_eval.default_configs import TASK_DEFAULTS
    from oe_eval.tasks.eleuther_task import EleutherTask
    from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY
    from oe_eval.utils import hash_dict
    args = copy.deepcopy(config)
    name = args.pop("task_name")
    task = (TASK_REGISTRY[name] if name in TASK_REGISTRY else EleutherTask)(task_name=name, task_config=args)
    task._task_hash = hash_dict(task.task_config, TASK_DEFAULTS)
    task._output_dir = None
    return task


def load_docs(name: str, revisions: dict) -> list:
    """All documents of a retained task, each {"subtask", "primary", "group"}, in suite order, each subtask at its pin (`task_config`)."""
    from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
    from oe_eval.configs.tasks import TASK_CONFIGS
    docs = []
    for alias in aliases(name, TASK_SUITE_CONFIGS):
        task = load_task(task_config(alias, name, revisions, TASK_CONFIGS))
        task.download()
        task.build_all_requests()
        primary = task.task_config["primary_metric"]
        uncond = uncond_requests(task._instances)
        docs += [{"subtask": alias, "primary": primary, "group": g, "uncond": uncond.get(i, [])} for i, g in enumerate(group_requests(task._instances))]
    return docs


class FoldReader:
    """`read(name, doc_ids)` scores those documents of an OLMES task on whatever `model` holds, batch 1. OLMES's requests take a minute
    to build, so a task's documents load at its first read."""

    def __init__(self, model, tokenizer, revisions: dict):
        no_judges()
        from oe_eval.models.eleuther_huggingface_bolmo import HFLM_Bolmo_Verbose
        self.lm = HFLM_Bolmo_Verbose(pretrained=model, tokenizer=tokenizer, batch_size=1, add_bos_token=True, max_length=16384)
        self.revisions = revisions
        self.docs: dict = {}

    def docs_of(self, name: str) -> list:
        if name not in self.docs:
            self.docs[name] = load_docs(name, self.revisions)
        return self.docs[name]

    def published(self) -> list:
        """`fold` on published CUTE, the 12 tasks of the score. `orth` and `sem` go. `unit` counts a task's documents, so a row meets the
        same word's item by order within its task."""
        docs = self.docs_of(CUTE)
        tasks = [cute_task(d["group"][0].native_id) for d in docs]
        keep = [i for i, t in enumerate(tasks) if t is not None]
        if PUBLISHED_PER_TASK is not None:
            first, count = [], collections.Counter()
            for i in keep:
                count[tasks[i]] += 1
                if count[tasks[i]] <= PUBLISHED_PER_TASK:
                    first.append(i)
            keep = first
        rows, seen = [], collections.Counter()
        for row, i in zip(self.read(CUTE, keep), keep):
            task = tasks[i]
            rows.append({**row, "task": task, "unit": str(seen[task]), "id": f"fold:{task}:{seen[task]:06d}"})
            seen[task] += 1
        return rows

    def read(self, name: str, doc_ids: list) -> list:
        docs = self.docs_of(name)
        chosen = [docs[i] for i in doc_ids]
        sets = [doc["group"] + doc["uncond"] if doc["primary"] == "acc_uncond" else doc["group"] for doc in chosen]
        requests = [ins.request for group in sets for ins in group]
        outputs = self.lm.loglikelihood_verbose(requests=requests, disable_tqdm=True)
        assert len(outputs) == len(requests), name
        rows, at = [], 0
        for i, doc, group in zip(doc_ids, chosen, sets):
            rows.append(doc_row(name, i, doc, outputs[at:at + len(group)]))
            at += len(group)
        return rows


def cute_task(native_id: str):
    """One of the 12 tasks from OLMES's `native_id`, `<task>_<split>_<index>`, or None for `orth`, `sem` and what else OLMES holds.
    Longest name first, since `spell` is a prefix of `spell_inverse`."""
    for task in sorted(TASKS, key=len, reverse=True):
        if native_id.startswith(task + "_"):
            return task
    return None


def subtasks(docs: list) -> list:
    """The subtask of each document, for `bytegraft_items.guard_permutation`."""
    return [d["subtask"] for d in docs]


def as_item(name: str, index: int, doc: dict, stratum: str) -> dict:
    """A document as a set item, gold choice as gold, for `guard_proxy` and Lambada by `decode`."""
    group = doc["group"]
    gold = group[0] if doc["primary"] == "greedy_acc" else next(x for x in group if x.idx == group[0].label)
    return {"id": f"{stratum}:{name}:{index:05d}", "task": name, "word_or_sentence": str(index), "context": gold.request.context,
            "gold": gold.request.continuation, "word_rank": None, "stratum": stratum}
