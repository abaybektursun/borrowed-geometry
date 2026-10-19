"""neurons_explain on synthetic banked files (DATA_CONTRACT §1-§3): context rendering, the
prepare -> manual answers -> collect round trip for every role, the gates each collect enforces,
and the judge's records. No downloads, no model.

    uv run --no-project --with pytest --with transformers --with tokenizers --with anthropic \
        --with numpy pytest infra/pg/tests/test_neurons_explain.py -q
"""
from __future__ import annotations

import json
import re
import shutil

import numpy as np
import pytest

from infra.pg import neurons_explain as NE
from infra.pg import neurons_llm as llm
from infra.pg import neurons_verdict as NV
from infra.pg.tests import neurons_fixture as F

POLES = ["L00N0+", "L00N1-", "L01N2+", "L01N3-"]


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    root = tmp_path_factory.mktemp("bank")
    corpus = F.build_corpus(root)
    harvest = F.build_harvest(root / "harvest", corpus, poles=POLES)
    return corpus, harvest


def _explanation(req):
    pole = req["id"].split(":")[1]
    if pole == "L00N0+":
        return {"explanation": "Fires on boats at sea.", "jobs": [
            {"name": "Boats at sea.", "related_to_others": False, "reasoning": "one job"}],
            "class": "ONE", "confidence": 0.8}
    if pole == "L00N1-":
        return {"explanation": "Fires on rain and on bread.", "jobs": [
            {"name": "Rain falling on a town.", "related_to_others": False, "reasoning": "weather"},
            {"name": "Bread in a kitchen.", "related_to_others": False, "reasoning": "food"}],
            "class": "UNREL", "confidence": 0.4}
    return {"explanation": "Fires on birds and their songs.", "jobs": [
        {"name": "Birds.", "related_to_others": True, "reasoning": "animal"},
        {"name": "Bird songs.", "related_to_others": True, "reasoning": "sound of the animal"}],
        "class": "TWO-REL", "confidence": 0.6}


def _writer(req):
    return {"positives": ["the boat sailed"] * 5, "near_misses": ["the boat in a park"] * 5,
            "distant_concept": "bread", "distant": ["the bread on the hill"] * 5, "max": "the ship sails the sea"}


def _prepare_explain(bank, out, batch="d1"):
    corpus, harvest = bank
    (out / "poles.json").write_text(json.dumps(POLES))
    NE.main(["prepare", "--harvest", str(harvest), "--corpus", str(corpus), "--out", str(out), "--batch", batch,
             "--roles", "explainer,second_reader", "--poles", str(out / "poles.json"), "--model", "test-model"])
    return out / "explain"


def test_render_is_document_bounded_and_marks_the_right_token(bank):
    corpus, _ = bank
    tokens, offsets, tok = NE.corpus(str(corpus), F.TOKNAME)
    lengths = np.diff(offsets)
    d = int(np.argmax(lengths))                                       # a document longer than 80 tokens
    start, end = int(offsets[d]), int(offsets[d + 1])
    near_start = NE.render(tokens, offsets, tok, start + 2)
    assert near_start["doc"] == d and near_start["pos"] == 2
    assert near_start["before"].split() == [tok.decode([int(t)]) for t in tokens[start:start + 2]]
    assert near_start["token"] == tok.decode([int(tokens[start + 2])])
    near_end = NE.render(tokens, offsets, tok, end - 3)
    assert near_end["after"].split() == [tok.decode([int(t)]) for t in tokens[end - 2:end]]
    assert near_end["after"].split()[-1] == F.EOS                     # the document's own EOS, then stop
    middle = NE.render(tokens, offsets, tok, start + 80)
    assert len(middle["before"].split()) == 64 and len(middle["after"].split()) == min(16, end - start - 81)
    prev = NE.render(tokens, offsets, tok, start)                      # first token: nothing before it
    assert prev["before"] == "" and prev["pos"] == 0


def test_pole_contexts_from_topk_and_from_samples(bank, tmp_path):
    corpus, harvest = bank
    tokens, offsets, tok = NE.corpus(str(corpus), F.TOKNAME)
    ctxs = NE.pole_contexts(harvest, corpus, "L00N0+", 30)
    top = NV.layer_file(str(harvest), "topk", 0)["tok"][0, 0]
    assert [c["rank"] for c in ctxs] == list(range(30)) and [c["tok"] for c in ctxs] == top[:30].tolist()
    assert ctxs[0]["token"] == tok.decode([int(tokens[top[0]])])
    assert NE.marked(ctxs[0]).count("⟦") == 1 and "⟦" + ctxs[0]["token"] + "⟧" in NE.marked(ctxs[0])
    copy = tmp_path / "h"
    shutil.copytree(harvest, copy)
    rows = [{"rank": i, "tok": int(t), "doc": 0, "pos": 0, "a": 1.0, "g": 1.0, "u": 1.0,
             "before": "SAMPLED", "token": "x", "after": ""} for i, t in enumerate(top)]
    (copy / "samples").mkdir()
    (copy / "samples" / "contexts.jsonl").write_text(json.dumps({"pole": "L00N0+", "topk": rows}) + "\n")
    assert NE.pole_contexts(copy, corpus, "L00N0+", 5)[0]["before"] == "SAMPLED"
    wrong = tmp_path / "w"
    shutil.copytree(copy, wrong)
    rows[3]["tok"] += 1
    (wrong / "samples" / "contexts.jsonl").write_text(json.dumps({"pole": "L00N0+", "topk": rows}) + "\n")
    with pytest.raises(ValueError, match="differ from topk"):
        NE.pole_contexts(wrong, corpus, "L00N0+", 5)


def test_explainer_round_trip(bank, tmp_path):
    explain = _prepare_explain(bank, tmp_path)
    reqs = {r: llm.read_jsonl(llm.requests_path(explain, f"d1-{r}")) for r in ("explainer", "second_reader")}
    first = reqs["explainer"][0]
    assert first["id"] == "explainer:L00N0+:0" and reqs["second_reader"][0]["id"] == "second_reader:L00N0+:1"
    assert first["user"] == reqs["second_reader"][0]["user"] and first["temperature"] == 1.0
    assert len(re.findall(r"^#\d+ a=", first["user"], re.M)) == 30
    assert "double negative" in first["user"] and "Output vocabulary, most suppressed" in first["user"]
    assert not NE.PLACEHOLDER_RE.search(first["user"])
    manifest = NV.read_json(explain / "manifest.json")
    assert manifest["prompts"]["explainer"] == llm.sha256_text((NE.PROMPT_DIR / "explainer.md").read_text())
    for role in ("explainer", "second_reader"):
        F.answer_batch(explain, f"d1-{role}", _explanation)
    NE.main(["collect", "--out", str(tmp_path), "--batch", "d1", "--roles", "explainer,second_reader",
             "--backend", "manual"])
    rows = llm.read_jsonl(explain / "explanations.jsonl")
    assert sorted((r["pole"], r["sample"]) for r in rows) == sorted((p, s) for p in POLES for s in (0, 1))
    assert len(llm.read_jsonl(explain / "calls.jsonl")) == 8


def test_malformed_explainer_answer_fails_collect_naming_the_id(bank, tmp_path):
    explain = _prepare_explain(bank, tmp_path)

    def bad(req):
        x = _explanation(req)
        if req["id"] == "explainer:L01N2+:0":
            x["confidence"] = 1.5
        return x
    F.answer_batch(explain, "d1-explainer", bad)
    with pytest.raises(ValueError, match=r"explainer:L01N2\+:0: \$\.confidence: 1\.5 > maximum 1"):
        NE.main(["collect", "--out", str(tmp_path), "--batch", "d1", "--roles", "explainer", "--backend", "manual"])
    assert not (explain / "explanations.jsonl").exists() and not (explain / "calls.jsonl").exists()


VALID = {"explainer": {"explanation": "e", "jobs": [{"name": "n", "related_to_others": False, "reasoning": "r"}],
                       "class": "ONE", "confidence": 0.5},
         "writer": {"positives": ["a"] * 5, "near_misses": ["b"] * 5, "distant_concept": "c",
                    "distant": ["d"] * 5, "max": "m"},
         "writer_job": {"positives": ["a"] * 5},
         "clusterer": {"clusters": [{"c": 0, "name": "n", "exemplar_ranks": [0, 1]}], "pairs": []},
         "judge": {"answer": "A", "reason": "r"}}
INVALID = {"explainer": {**VALID["explainer"], "class": "MANY"},
           "writer": {**VALID["writer"], "positives": ["a"] * 4},
           "writer_job": {"positives": ["a"] * 6},
           "clusterer": {"clusters": [{"c": -1, "name": "n", "exemplar_ranks": [0]}], "pairs": []},
           "judge": {"answer": "C", "reason": "r"}}


@pytest.mark.parametrize("role", llm.ROLES)
def test_every_role_schema_is_enforced(role):
    key = "explainer" if role == "second_reader" else role
    assert llm.schema_errors(NE.SCHEMAS[role], VALID[key]) == []
    assert llm.schema_errors(NE.SCHEMAS[role], INVALID[key]) != []
    assert llm.schema_errors(NE.SCHEMAS[role], {**VALID[key], "extra": 1}) != []
    system, user, _ = NE.load_prompt(role)
    assert "JSON object" in system and NE.PLACEHOLDER_RE.search(user)


def test_changed_prompt_is_refused(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts"
    shutil.copytree(NE.PROMPT_DIR, prompts)
    monkeypatch.setattr(NE, "PROMPT_DIR", prompts)
    NE.ensure_manifest(tmp_path / "explain")
    (prompts / "judge.md").write_text((prompts / "judge.md").read_text() + "\nextra line\n")
    with pytest.raises(ValueError, match=r"prompts \['judge'\] changed"):
        NE.ensure_manifest(tmp_path / "explain")
    (prompts / "second_reader.md").write_text("<!-- system -->\nx\n<!-- user -->\n{pole}\n")
    with pytest.raises(ValueError, match="second_reader.md must equal explainer.md"):
        NE.ensure_manifest(tmp_path / "explain2")


def test_writer_sees_only_the_sentence_and_texts_carry_a_shuffle(bank, tmp_path):
    corpus, harvest = bank
    explain = _prepare_explain(bank, tmp_path)
    F.answer_batch(explain, "d1-explainer", _explanation)
    NE.main(["collect", "--out", str(tmp_path), "--batch", "d1", "--roles", "explainer", "--backend", "manual"])
    NE.main(["prepare-writer", "--out", str(tmp_path), "--batch", "w1", "--model", "test-model"])
    writer = llm.read_jsonl(llm.requests_path(explain, "w1-writer"))
    assert [r["user"] for r in writer if r["id"] == "writer:L00N0+:0"] == ["Explanation: Fires on boats at sea."]
    jobs = llm.read_jsonl(llm.requests_path(explain, "w1-writer_job"))
    assert [(r["id"], r["user"]) for r in jobs] == [("writer_job:L00N1-:j0", "Job: Rain falling on a town."),
                                                    ("writer_job:L00N1-:j1", "Job: Bread in a kitchen.")]
    for r in writer + jobs:                                           # no context ever reaches the writer
        assert "⟦" not in r["user"] and "⟦" not in r["system"]
    F.answer_batch(explain, "w1-writer", _writer)
    F.answer_batch(explain, "w1-writer_job", lambda r: {"positives": ["rain on the town"] * 5})
    NE.main(["collect-writer", "--out", str(tmp_path), "--batch", "w1", "--backend", "manual",
             "--harvest", str(harvest), "--seed", "7"])
    texts = llm.read_jsonl(explain / "texts.jsonl")
    assert len(texts) == 4 * 16 + 2 * 5
    assert {t["text_id"] for t in texts if t["kind"] == "job_pos"} == {f"L00N1-:job_pos:{k}" for k in range(10)}
    shuffle = NV.read_json(explain / "shuffle.json")
    assert shuffle["seed"] == 7 and NV.read_json(explain / "manifest.json")["seeds"]["shuffle"] == 7
    for pole, other in shuffle["pairs"].items():
        assert NV.parse_pole(other)[0] == NV.parse_pole(pole)[0] and NV.parse_pole(other)[1] != NV.parse_pole(pole)[1]
    assert set(NV.read_json(explain / "probe_poles.json")) == set(POLES) | set(shuffle["pairs"].values())


# --- clusters and judge on a 16-checkpoint grid ----------------------------------------------

S = ["L00N0+", "L00N1-", "L00N2+"]


def design(t, pole):
    """c0 = ranks 0-24 (main, born T_1), c1 = ranks 25-49 (born T_4, late); q999 1, max 10."""
    mag = np.zeros(50)
    if t >= 1:
        mag[:25] = 8.0
    if t >= 4:
        mag[25:] = 5.0
    return mag, 1.0, 10.0


def two_clusters(req):
    return {"clusters": [{"c": 0, "name": "first", "exemplar_ranks": list(range(25))},
                         {"c": 1, "name": "second", "exemplar_ranks": list(range(25, 50))}],
            "pairs": [{"a": 0, "b": 1, "relation": "related"}]}


@pytest.fixture(scope="module")
def grid(bank, tmp_path_factory):
    corpus, _ = bank
    root = tmp_path_factory.mktemp("grid")
    dirs = F.build_grid(root, corpus, S, design)
    # Put the late cluster's exemplar positions at the top of every pole's T_3 record, so the
    # exclusion has something to remove (T_3 is that cluster's t_before).
    end_tok = NV.layer_file(str(dirs[-1]), "topk", 0)["tok"]
    path = dirs[3] / "topk" / "layer_00.npz"
    tk = NV.load_npz(path)
    for n in range(tk["tok"].shape[0]):
        for s in (0, 1):
            tk["tok"][n, s, :5] = end_tok[0, 0, 25:30]
    np.savez(path, **tk)
    NV.layer_file.cache_clear()
    return dirs


def _clusters(tmp_path, corpus, grid, answer=two_clusters):
    (tmp_path / "S.json").write_text(json.dumps(S))
    NE.main(["positions", "--harvest", str(grid[-1]), "--out", str(tmp_path), "--poles", str(tmp_path / "S.json")])
    NE.main(["prepare-clusters", "--harvest", str(grid[-1]), "--corpus", str(corpus), "--out", str(tmp_path),
             "--batch", "c1", "--model", "test-model"])
    explain = tmp_path / "explain"
    for s in (0, 1):
        F.answer_batch(explain, f"c1-clusterer-s{s}", answer)
    return explain


def test_cluster_answers_must_partition_the_top50(bank, grid, tmp_path):
    corpus, _ = bank

    def bad(req):
        x = two_clusters(req)
        if req["id"] == "clusterer:L00N1-:0":
            x["clusters"][1]["exemplar_ranks"] = list(range(24, 50))      # rank 24 twice
        return x
    explain = _clusters(tmp_path, corpus, grid, bad)
    req = llm.read_jsonl(llm.requests_path(explain, "c1-clusterer-s0"))[0]
    assert len(re.findall(r"^#\d+ \(", req["user"], re.M)) == 50
    with pytest.raises(ValueError, match=r"clusterer:L00N1-:0: exemplar_ranks do not cover 0\.\.49"):
        NE.main(["collect-clusters", "--out", str(tmp_path), "--batch", "c1", "--backend", "manual"])
    assert not (explain / "calls.jsonl").exists()


def test_judge_records_exclude_exemplars_and_show_no_numbers(bank, grid, tmp_path):
    corpus, _ = bank
    explain = _clusters(tmp_path, corpus, grid)
    NE.main(["collect-clusters", "--out", str(tmp_path), "--batch", "c1", "--backend", "manual"])
    NE.main(["prepare-judge", "--grid", ",".join(map(str, grid)), "--corpus", str(corpus), "--out", str(tmp_path),
             "--batch", "j1", "--model", "test-model", "--seed", "3"])
    plans = {p["id"]: p for p in llm.read_jsonl(explain / "plans" / "j1-judge.jsonl")}
    reqs = [r for s in (0, 1) for r in llm.read_jsonl(llm.requests_path(explain, f"j1-judge-s{s}"))]
    assert len(reqs) == len(plans) == len(S) * 12                     # (4 random + 2 hard) x (test + control)
    for pole in S:
        late = [p for p in plans.values() if p["cluster"] == f"{pole}:c1"]
        ctrl = [p for p in plans.values() if p["cluster"] == f"{pole}:c0"]
        assert {p["t_before"] for p in late} == {"T_3"} and all(not p["control"] for p in late)
        assert {p["t_before"] for p in ctrl} == {"T_14"} and all(p["control"] for p in ctrl)
        assert sorted(p["decoy_type"] for p in late) == ["hard"] * 2 + ["random"] * 4
    t3 = grid[3]
    end_tok = NV.layer_file(str(grid[-1]), "topk", 0)["tok"]

    def exemplar_contexts(pole):                                     # the late cluster's E_c, rendered
        _, n, s = NV.parse_pole(pole)
        return {NE.marked(NE.render(*NE.harvest_corpus(t3, corpus), int(t))) for t in end_tok[n, s, 25:50]}
    for r in reqs:
        assert not re.search(r"\d", r["user"]), r["id"]               # no numbers anywhere the judge looks
        head, rec_b = r["user"].split("\n\nRecord B:\n")
        exemplars, rec_a = head.split("\n\nRecord A:\n")
        a_lines, b_lines = rec_a.splitlines(), rec_b.splitlines()
        assert len(a_lines) == len(b_lines) == 20
        cluster = plans[r["id"]]["cluster"]
        if cluster.endswith(":c1"):
            assert not exemplar_contexts(cluster.split(":")[0]) & {x[2:] for x in a_lines + b_lines}
            assert len(exemplars.splitlines()) == 1 + 10
    # the exclusion had something to remove: at T_3 every pole's top five are L00N0+'s exemplars
    for pole in ("L00N0+", "L00N3+"):
        assert {NE.marked(c) for c in NE.pole_contexts(t3, corpus, pole, 5)} <= exemplar_contexts("L00N0+")
    for s in (0, 1):                                                  # answer "A" everywhere
        F.answer_batch(explain, f"j1-judge-s{s}", lambda r: {"answer": "A", "reason": "r"})
    NE.main(["collect-judge", "--out", str(tmp_path), "--batch", "j1", "--backend", "manual"])
    for j in llm.read_jsonl(explain / "judgments.jsonl"):
        assert j["correct"] == (j["shown_order"][0] == "true")
    assert all(re.fullmatch(r"judge:L\d\dN\d+[+-]:c\d+:\d+", r["id"]) for r in reqs)   # ids carry no tags
