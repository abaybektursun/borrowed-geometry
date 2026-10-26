"""NEURONRW judge records (studies/neuronrw/SCHEMA.md v2 §4; SPEC §5.1, §5.7, §5.8, §9.5). Laptop only: builds blind
request files for the parent's client (`infra/pg/neurons_llm.py`, unchanged from `neurons/explain`) and collects its
responses through `neurons_llm.collect`. No API call here.

    python -m infra.pg.neuron_rw_judge build --step J0|A0 --model M --bank <arm0 out> [--plan-dir studies/neuronrw/plan] \
        [--out studies/neuronrw/judge]
    python -m infra.pg.neuron_rw_judge build --step J2|A2 --model M --bank <arm2 out> --arm0-bank <arm0 out> [...]
    python -m infra.pg.neurons_llm run-many --explain studies/neuronrw/judge --batches <printed by build> \
        --settings infra/pg/settings/deepinfra_neuronrw_judge.json --concurrency 8
    python -m infra.pg.neuron_rw_judge collect --step <step> --model M [--out studies/neuronrw/judge] \
        [--results-dir studies/neuronrw/results] [--backend openai_compat|manual|mixed]

Layout (SCHEMA §4): <out>/requests/<batch>.jsonl (the parent's request lines, keys in REQUEST_KEYS order),
<out>/keys/<batch>.jsonl (never shown to the judge); the client writes <out>/responses/ and <out>/calls.jsonl.
Collected answers: <results-dir>/judge_<batch>.jsonl, one line per id: key fields + "answer" + "correct" (+ "declined").
Every file is new: an existing file is never overwritten.

Rules fixed here where SCHEMA, SPEC and the plan files are silent (for the spec writer to ratify):
- K1 Request order: numpy default_rng([20261025, model_index, ORDER_SEED[batch kind]]).permutation of the batch's
  requests in build order; ids "<batch>:<6-digit index>" in the permuted order. (The parent's make_request wants ids
  that start with "judge:"; its write, run and collect steps do not check the prefix, and SCHEMA §4 fixes this form.)
- K2 Token lists: Arm 0 the attested "top" list of arm0/projections.jsonl (20 strings, strongest first); G-judge0 the
  20 strings of arm0/firing_tokens.jsonl; both through the a0_yn templates (pc_true: the pole's label; pc_shuf: its
  frozen shuf1 label).
- K3 J0 = the first 20 items of judge_draws.items (yn_true, yn_shuf1, yn_shuf2, fc3) and the first 20 judge0_pc poles
  (pc_true, pc_shuf), preflight true. J2 = the first 20 Arm 2 ONE poles by draw_index: their label-prompted cell and
  their alpha = 0 cells, preflight true. A0 and A2 hold every item again with preflight false.
- K4 Arm 2 coherence: the Arm 2 band of SPEC §5.2 (the sweep's alpha = 0 samples and Arm 2's pooled, natural
  calibration spans; neuron_rw_core.coherence_band) decides which samples are shown; a cell needs >= 3 coherent
  samples; texts in k order. alpha = 0 cells (pole null rows, shared) are judged with each pole's own triple (task
  fc3_alpha0); the label-prompted cell is the pole's label_prompt rows (task fc3_label_prompt, prompt_i null).
- K5 a2-retest: a seeded 10% (round half to even) of the a2-fc3 requests, default_rng([20261025, model_index, 126])
  .choice without replacement; a0-retest: the frozen judge_draws.retest items' yn_true and fc3.
Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np

from infra.pg.neuron_rw_core import MODEL_INDEX, SEED, coherence_band, is_coherent, read_jsonl

REQUEST_KEYS = ("id", "role", "model", "temperature", "max_tokens", "system", "user", "schema")
KEY_FIELDS = ("id", "task", "model_key", "pole", "shown_label_pole", "candidates", "truth", "alpha", "prompt_i",
              "n_texts_shown", "retest_of", "preflight")
ORDER_SEED = {"j0": 19, "a0-yn": 20, "a0-fc3": 21, "a0-retest": 22, "a0-pc": 23, "j2": 27, "a2-fc3": 24, "a2-guess": 25,
              "a2-retest": 26}
SETTINGS = pathlib.Path(__file__).resolve().parent / "settings" / "deepinfra_neuronrw_judge.json"
N_PREFLIGHT = 20
MIN_SHOWN = 3
LETTERS = ("A", "B", "C")
STEP_BATCHES = {"J0": ("j0",), "A0": ("a0-yn", "a0-fc3", "a0-pc", "a0-retest"), "J2": ("j2",),
                "A2": ("a2-fc3", "a2-guess", "a2-retest")}


def render(strings: list) -> str:
    """judge_prompts.json render rule: one JSON string per line, json.dumps(s, ensure_ascii=False)."""
    return "\n".join(json.dumps(s, ensure_ascii=False) for s in strings)


def load_prompts(plan_dir) -> dict:
    jp = json.loads((pathlib.Path(plan_dir) / "judge_prompts.json").read_text())
    assert jp["schema"] == "neuronrw/judge-prompts/v1", jp["schema"]
    st = json.loads(SETTINGS.read_text())
    assert jp["model"] == st["models"]["judge"], f"judge_prompts model {jp['model']} != settings {st['models']['judge']}"
    assert (jp["backend"], jp["base_url"], jp["temperature"]) == (st["backend"], st["base_url"], st["temperature"]), \
        "judge_prompts and the settings file differ"
    return jp


class Builder:
    def __init__(self, model_key: str, roles: dict, jp: dict, preflight: bool):
        self.mk, self.jp, self.pre = model_key, jp, preflight
        self.lab = {p: roles["poles"][p]["label"] for p in roles["poles"]}

    def req(self, template: str, schema: str, **fields) -> dict:
        t, jp = self.jp[template], self.jp
        return {"id": None, "role": jp["role"], "model": jp["model"], "temperature": float(jp["temperature"]),
                "max_tokens": int(jp["max_tokens"]), "system": t["system"], "user": t["user"].format(**fields),
                "schema": jp["schemas"][schema]}

    def key(self, task, pole, shown=None, candidates=None, truth=None, alpha=None, prompt_i=None, n_texts=None) -> dict:
        return dict(zip(KEY_FIELDS, (None, task, self.mk, pole, shown, candidates, truth, alpha, prompt_i, n_texts, None,
                                     self.pre)))

    def labels3(self, c: list) -> dict:
        return {"A": self.lab[c[0]], "B": self.lab[c[1]], "C": self.lab[c[2]]}

    def finish(self, kind: str, pairs: list) -> tuple:
        """K1: permute (request, key) pairs and assign ids; returns (batch name, requests, keys)."""
        batch = f"{kind}-{self.mk}"
        perm = np.random.default_rng([SEED, MODEL_INDEX[self.mk], ORDER_SEED[kind]]).permutation(len(pairs))
        reqs, keys = [], []
        for j, i in enumerate(perm):
            r, k = pairs[i]
            rid = f"{batch}:{j:06d}"
            reqs.append({**r, "id": rid})
            keys.append({**k, "id": rid})
            assert tuple(reqs[-1]) == REQUEST_KEYS
        return batch, reqs, keys

    def retest(self, kind: str, src: list) -> tuple:
        return self.finish(kind, [({**r, "id": None}, {**k, "id": None, "retest_of": r["id"]}) for r, k in src])


# ------------------------------------------------------------------------------------------ Arm 0 (J0, A0)
def arm0_pairs(b: Builder, draws: dict, projections: dict, firing_tokens: dict, items: list, pc: list) -> dict:
    def toks(p):
        top = projections[p]["top"]
        assert len(top) == 20, f"{p}: {len(top)} attested top tokens"
        return render([x["str"] for x in top])
    out = {"yn": [], "fc3": [], "pc": []}
    for p in items:
        d = draws["draws"][p]
        for task, shown in (("yn_true", p), ("yn_shuf1", d["shuf1"]), ("yn_shuf2", d["shuf2"])):
            out["yn"].append((b.req("a0_yn", "yn", tokens=toks(p), label=b.lab[shown]), b.key(task, p, shown)))
        c = d["fc3_candidates"]
        assert c[LETTERS.index(d["fc3_truth"])] == p, f"{p}: the truth letter does not point at the pole"
        out["fc3"].append((b.req("a0_fc3", "fc3", tokens=toks(p), **b.labels3(c)),
                           b.key("fc3", p, candidates=list(c), truth=d["fc3_truth"])))
    for e in pc:
        ft = firing_tokens[e["pole"]]["tokens"]
        assert len(ft) == 20, f"{e['pole']}: {len(ft)} firing tokens"
        for task, shown in (("pc_true", e["pole"]), ("pc_shuf", e["shuf1"])):
            out["pc"].append((b.req("a0_yn", "yn", tokens=render(ft), label=b.lab[shown]), b.key(task, e["pole"], shown)))
    return out


def build0_compute(step: str, model_key: str, roles: dict, draws: dict, jp: dict, projections: dict, firing_tokens: dict) -> list:
    assert draws["model_key"] == roles["model_key"] == model_key, "draws, roles and --model differ"
    if step == "J0":
        b = Builder(model_key, roles, jp, True)
        x = arm0_pairs(b, draws, projections, firing_tokens, draws["items"][:N_PREFLIGHT], draws["judge0_pc"][:N_PREFLIGHT])
        return [b.finish("j0", x["yn"] + x["fc3"] + x["pc"])]
    assert step == "A0", step
    b = Builder(model_key, roles, jp, False)
    x = arm0_pairs(b, draws, projections, firing_tokens, draws["items"], draws["judge0_pc"])
    yn, fc3 = b.finish("a0-yn", x["yn"]), b.finish("a0-fc3", x["fc3"])
    orig = {(k["task"], k["pole"]): (r, k) for _, reqs, keys in (yn, fc3) for r, k in zip(reqs, keys)}
    re_items = set(draws["retest"])
    src = [orig[(t, p)] for p in draws["items"] if p in re_items for t in ("yn_true", "fc3")]
    return [yn, fc3, b.finish("a0-pc", x["pc"]), b.retest("a0-retest", src)]


# ------------------------------------------------------------------------------------------ Arm 2 (J2, A2)
def arm2_pairs(b: Builder, roles: dict, plan: dict, d_p: float, samples: list, band: dict, poles: list) -> dict:
    ent = {e["pole"]: e for e in roles["arm2"]}
    cells = {}
    for r in samples:
        key = ("label", r["pole"], None) if r["condition"] == "label_prompt" else (r["pole"], r["alpha"], r["prompt_i"])
        cells.setdefault(key, []).append(r)

    def shown(rows):
        rows = sorted((r for r in rows if is_coherent(r, band)), key=lambda r: r["k"])
        return rows if len(rows) >= MIN_SHOWN else None
    out = {"fc3": [], "guess": []}
    for p in poles:
        e = ent[p]
        c = e["candidates"]
        assert c[LETTERS.index(e["truth"])] == p, f"{p}: the truth letter does not point at the pole"
        doses = [0.0] if b.pre else [0.0] + [float(x) for x in plan["doses"]]
        for alpha in doses:
            for i in range(len(plan["neutral_prompts"])):
                rows = shown(cells.get((None if alpha == 0 else p, alpha, i), []))
                if rows is None:
                    continue
                texts = render([r["completion"] for r in rows])
                out["fc3"].append((b.req("a2_fc3", "fc3", texts=texts, **b.labels3(c)),
                                   b.key("fc3_alpha0" if alpha == 0 else "fc3_steer", p, candidates=list(c), truth=e["truth"],
                                         alpha=alpha, prompt_i=i, n_texts=len(rows))))
                if alpha == d_p:
                    out["guess"].append((b.req("a2_guess", "guess", texts=texts),
                                         b.key("guess", p, alpha=alpha, prompt_i=i, n_texts=len(rows))))
        rows = shown(cells.get(("label", p, None), []))
        if rows is not None:
            out["fc3"].append((b.req("a2_fc3", "fc3", texts=render([r["completion"] for r in rows]), **b.labels3(c)),
                               b.key("fc3_label_prompt", p, candidates=list(c), truth=e["truth"], alpha=0.0,
                                     n_texts=len(rows))))
    return out


def build2_compute(step: str, model_key: str, roles: dict, jp: dict, plan: dict, d_p: float, samples: list,
                   band: dict) -> list:
    assert {e["pole"] for e in roles["arm2"]} == {q["pole"] for q in plan["poles"]}, "roles.arm2 and the plan differ"
    assert d_p in plan["doses"], f"primary dose {d_p} not in the plan's doses {plan['doses']}"
    if step == "J2":
        b = Builder(model_key, roles, jp, True)
        first = [e["pole"] for e in sorted(roles["arm2"], key=lambda e: e["draw_index"]) if e["role"] == "ONE"][:N_PREFLIGHT]
        return [b.finish("j2", arm2_pairs(b, roles, plan, d_p, samples, band, first)["fc3"])]
    assert step == "A2", step
    b = Builder(model_key, roles, jp, False)
    x = arm2_pairs(b, roles, plan, d_p, samples, band, [q["pole"] for q in plan["poles"]])
    fc3 = b.finish("a2-fc3", x["fc3"])
    n = int(round(0.10 * len(fc3[1])))
    pick = sorted(np.random.default_rng([SEED, MODEL_INDEX[model_key], 126]).choice(len(fc3[1]), n, replace=False).tolist())
    return [fc3, b.finish("a2-guess", x["guess"]), b.retest("a2-retest", [(fc3[1][j], fc3[2][j]) for j in pick])]


def arm2_band(arm0_bank, samples: list) -> dict:
    b0 = pathlib.Path(arm0_bank)
    a0 = [r for r in read_jsonl(b0 / "sweep" / "samples.jsonl") if r["alpha"] == 0] + \
        [r for r in samples if r["condition"] == "steer" and r["pole"] is None]
    return coherence_band(a0, [r for r in read_jsonl(b0 / "arm0" / "natural_spans.jsonl") if r["set"] == "calibration"])


# ------------------------------------------------------------------------------------------ files
def write_new(path, rows: list):
    path = pathlib.Path(path)
    assert not path.exists(), f"refusing to overwrite {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def cmd_build(a):
    pd = pathlib.Path(a.plan_dir)
    roles = json.loads((pd / f"roles_{a.model}.json").read_text())
    jp, bank = load_prompts(pd), pathlib.Path(a.bank)
    if a.step in ("J0", "A0"):
        draws = json.loads((pd / f"judge_draws_{a.model}.json").read_text())
        proj = {r["pole"]: r for r in read_jsonl(bank / "arm0" / "projections.jsonl")}
        ft = {r["pole"]: r for r in read_jsonl(bank / "arm0" / "firing_tokens.jsonl")}
        out = build0_compute(a.step, a.model, roles, draws, jp, proj, ft)
    else:
        assert a.arm0_bank, "J2 and A2 need --arm0-bank (the sweep's alpha = 0 samples and the calibration spans)"
        plan = json.loads((pd / f"arm2_{a.model}.json").read_text())
        d_p = json.loads((pd / f"dose_scale_{a.model}.json").read_text())["alpha_c"] / 2
        samples = read_jsonl(bank / "arm2" / "samples.jsonl")
        band = arm2_band(a.arm0_bank, samples)
        out = build2_compute(a.step, a.model, roles, jp, plan, d_p, samples, band)
    for batch, reqs, keys in out:
        write_new(pathlib.Path(a.out) / "requests" / f"{batch}.jsonl", reqs)
        write_new(pathlib.Path(a.out) / "keys" / f"{batch}.jsonl", keys)
    print("BUILD_OK", a.step, ",".join(b for b, _, _ in out), json.dumps({b: len(r) for b, r, _ in out}))


def collect_compute(keys: list, answers: dict, declined: set) -> list:
    """One line per key: key fields + answer + correct + declined (answers: neurons_llm.collect's {id: object})."""
    out = []
    for k in keys:
        v = answers.get(k["id"])
        assert v is not None or k["id"] in declined, f"{k['id']}: neither answered nor declined"
        if v is None:
            ans, correct = None, None
        elif "match" in v:
            ans, correct = v["match"], v["match"] == "yes"
        elif "choice" in v:
            ans, correct = v["choice"], v["choice"] == k["truth"]
        else:
            ans, correct = v["guess"], None
        out.append({**k, "answer": ans, "correct": correct, "declined": v is None})
    return out


def cmd_collect(a):
    from infra.pg import neurons_llm as L
    backend = a.backend or json.loads(SETTINGS.read_text())["backend"]
    for kind in STEP_BATCHES[a.step]:
        batch = f"{kind}-{a.model}"
        answers = L.collect(a.out, batch, backend)
        rows = collect_compute(read_jsonl(pathlib.Path(a.out) / "keys" / f"{batch}.jsonl"), answers,
                               set(L.declined(a.out, batch)))
        path = pathlib.Path(a.results_dir) / f"judge_{batch}.jsonl"
        write_new(path, rows)
        print("COLLECT_OK", batch, json.dumps({"n": len(rows), "declined": sum(r["declined"] for r in rows),
                                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="neuron_rw_judge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--step", required=True, choices=["J0", "A0", "J2", "A2"])
    b.add_argument("--model", required=True)
    b.add_argument("--bank", required=True, help="J0, A0: the arm0 out dir; J2, A2: the arm2 out dir")
    b.add_argument("--arm0-bank", default=None)
    b.add_argument("--plan-dir", default="studies/neuronrw/plan")
    b.add_argument("--out", default="studies/neuronrw/judge")
    c = sub.add_parser("collect")
    c.add_argument("--step", required=True, choices=sorted(STEP_BATCHES))
    c.add_argument("--model", required=True)
    c.add_argument("--out", default="studies/neuronrw/judge")
    c.add_argument("--results-dir", default="studies/neuronrw/results")
    c.add_argument("--backend", default=None, help="neurons_llm collect backend; default the settings file's")
    a = ap.parse_args(argv)
    {"build": cmd_build, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
