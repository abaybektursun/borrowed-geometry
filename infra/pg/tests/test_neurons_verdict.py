"""neurons_verdict: every frozen rule on constructed inputs with known answers, the PREDICTIONS
gate, p_u recovery on synthetic judgments, and the unblind CLI end to end on synthetic banked
files. No model, no downloads.

    uv run --no-project --with pytest --with transformers --with tokenizers --with anthropic \
        --with numpy pytest infra/pg/tests/test_neurons_verdict.py -q
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from infra.pg import neurons_explain as NE
from infra.pg import neurons_llm as llm
from infra.pg import neurons_verdict as NV
from infra.pg.tests import neurons_fixture as F


# --- Q1 rules --------------------------------------------------------------------------------

def test_score_by_pole_sign():
    assert NV.score(3.0, -1.0, 6.0, 0) == 0.5
    assert NV.score(3.0, -1.5, 6.0, 1) == 0.25
    assert NV.score(-0.1, -2.0, 6.0, 0) < 0                           # a text that never fires positive
    with pytest.raises(ValueError, match="dead pole"):
        NV.score(1.0, 0.0, 0.0, 0)


def test_theta_s_on_known_scores_and_its_gate():
    scores = [i / 100 for i in range(100)]
    assert NV.theta_s(scores) == pytest.approx(0.9801)              # linear: 0.98 + 0.01 * 0.01
    assert NV.theta_gate(NV.theta_s(scores)) == "fail_ceiling"       # > 0.5: W1-C does not start
    assert NV.theta_s([0.3 * s for s in scores]) == pytest.approx(0.29403)
    assert NV.theta_gate(0.29403) == "pass"
    assert NV.theta_gate(NV.theta_s([0.0] * 100)) == "void_floor"
    with pytest.raises(ValueError, match="at least 100"):
        NV.theta_s(scores[:99])


def test_pass_rule_and_the_essay_rule():
    th = 0.2
    pos, near, dist = [0.5, 0.5, 0.5, 0.0, 0.0], [0.3, 0.3, 0.0, 0.0, 0.0], [0.3, 0.0, 0.0, 0.0, 0.0]
    assert NV.explanation_passes(pos, near, dist, th)
    assert not NV.explanation_passes([0.5, 0.5, 0, 0, 0], near, dist, th)       # 2/5 positives
    assert not NV.explanation_passes(pos, [0.3] * 3 + [0, 0], dist, th)         # 3/5 near misses
    assert not NV.explanation_passes(pos, near, [0.3, 0.3, 0, 0, 0], th)        # 2/5 distant
    with pytest.raises(ValueError, match="exactly 5"):
        NV.explanation_passes(pos[:4], near, dist, th)
    assert NV.essay_rule([0.3] * 2 + [0] * 3, [0.3] + [0] * 4) == "win"
    assert NV.essay_rule([0.3] + [0] * 4, [0.31] + [0] * 4) == "tie"
    assert NV.essay_rule([0.29] * 5, [0.3] + [0] * 4) == "lose"


def J(*related):
    return [{"name": f"job {i}", "related_to_others": r, "reasoning": ""} for i, r in enumerate(related)]


def test_class_assignment_on_constructed_cases():
    A = NV.assign_class
    assert A(True, "ONE", J(False), True, {}) == "RARE"
    assert NV.is_rare(49, 3.0) and NV.is_rare(500, 0.0) and not NV.is_rare(50, 3.0)
    assert A(False, "ONE", J(False), True, {}) == "ONE"
    assert A(False, "ONE", J(False), False, {}) == "UNK"                       # fails §6.1
    assert A(False, "ONE", J(False, False), True, {}) == "UNK"                 # label and jobs disagree
    assert A(False, "TWO-REL", J(True, True), True, {}) == "TWO-REL"
    assert A(False, "TWO-REL", J(True, True, True), True, {}) == "TWO-REL"
    assert A(False, "TWO-REL", J(True, True, True, True), True, {}) == "UNK"   # four jobs
    assert A(False, "TWO-REL", J(True, False), True, {}) == "UNK"
    assert A(False, "TWO-REL", J(True, True), False, {}) == "UNK"
    # UNREL: support clause, explanation pass not required
    assert A(False, "UNREL", J(False, False), False, {0: True, 1: True}) == "UNREL"
    assert A(False, "UNREL", J(False, False), True, {0: True, 1: False}) == "UNK"
    assert A(False, "UNREL", J(False, False, False), True, {0: False, 1: True, 2: True}) == "UNREL"
    assert A(False, "UNREL", J(True, True, False), True, {2: True}) == "UNK"   # one unrelated job only
    with pytest.raises(KeyError):                                              # support never computed
        A(False, "UNREL", J(False, False), True, {0: True})
    assert A(False, "UNK", J(False), True, {}) == "UNK"


def test_wilson_against_a_hand_value():
    lo, hi = NV.wilson(8, 10)                    # (0.8 + 0.19207)/1.38415 -/+ 0.22658
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    assert NV.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        NV.wilson(1, 0)


def test_kappa_and_holm_hand_values():
    assert NV.cohen_kappa(["ONE", "ONE", "UNK", "UNK"], ["ONE", "UNK", "UNK", "UNK"]) == pytest.approx(0.5)
    assert NV.cohen_kappa(["ONE"] * 3, ["ONE"] * 3) is None
    assert NV.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_single_token_suppressor():
    assert NV.single_token_suppressor({"promoted": [["a", 0.4]], "suppressed": [["b", -0.9], ["c", -0.3]]})
    assert not NV.single_token_suppressor({"promoted": [["a", 0.5]], "suppressed": [["b", -0.9]]})


# --- presence and births ---------------------------------------------------------------------

def test_birth_requires_staying_present():
    assert NV.birth([0, 1, 0, 1, 1, 0]) == 3
    assert NV.birth([0] * 15 + [1]) == 15                             # last grid point: no next point
    assert NV.birth([0, 1, 0, 1, 0]) is None
    assert NV.late_flags([0, 3, None, 0]) == [False, True, False, False]
    pct, raw = NV.presence([0.0, 2.0, 5.0], [0.0, 1.0, 1.0], [0.0, 10.0, 10.0])
    assert pct.tolist() == [False, True, True] and raw.tolist() == [False, False, True]   # zero is never present


def table_case():
    """One pole, five sample-0 clusters of ten exemplars each; q99.9 = 4 everywhere; max|a| = 6 up
    to T_4 and 20 from T_5 (an activation-scale change)."""
    T = len(NV.GRID_STEPS)
    med = np.zeros((T, 5))
    med[:, 0] = 10.0                                       # c0: present from T_0 under both readings
    med[6:, 1] = 6.0                                       # c1: born T_6 under both readings
    med[:5, 2], med[5:, 2] = 2.5, 8.0                      # c2: raw says T_0, percentile says T_5
    med[1:, 3] = 5.0                                       # c3: born T_1 under both readings
    med[7:, 4] = 9.0                                       # c4: born T_7, split in sample 1
    mag = np.repeat(med, 10, axis=1)
    max_abs = np.where(np.arange(T) <= 4, 6.0, 20.0)
    c0 = [{"c": i, "name": f"c{i}", "exemplar_ranks": list(range(10 * i, 10 * i + 10))} for i in range(5)]
    c1 = c0[:4] + [{"c": 4, "name": "a", "exemplar_ranks": list(range(40, 45))},
                   {"c": 5, "name": "b", "exemplar_ranks": list(range(45, 50))}]
    return mag, np.full(T, 4.0), max_abs, c0, c1


def test_cluster_table_statuses_including_a_scale_drift_exclusion():
    mag, q999, max_abs, c0, c1 = table_case()
    rows = NV.cluster_table("L00N0+", c0, c1, mag, q999, max_abs, q999_alt=np.full(16, 7.0), max_abs_alt=max_abs)
    by = {r["c"]: r for r in rows}
    assert [by[c]["status"] for c in range(5)] == ["earliest", "late_primary", "readings_disagree",
                                                   "formed_before_step_1000", "unmatched_in_sample_1"]
    assert (by[2]["birth_pct"], by[2]["birth_raw"]) == (5, 0)          # the two readings disagree
    assert by[2]["late_pct"] and not by[2]["late_raw"] and by[2]["t_before"] is None
    assert by[1]["t_before"] == 5 and by[1]["r_at_birth"] == pytest.approx(6.0 / 20.0)
    assert by[0]["is_main"] and sum(r["is_main"] for r in rows) == 1
    assert by[1]["split_changed_10m"] and not by[0]["split_changed_10m"]   # c1 never reaches 7 on 10M
    mag[:, 30:40] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        NV.cluster_table("L00N0+", c0, c1, mag, q999, max_abs)


def test_signed_magnitude_counts_only_the_pole_direction():
    assert NV.signed_magnitude([2.0, -3.0], 0).tolist() == [2.0, 0.0]
    assert NV.signed_magnitude([2.0, -3.0], 1).tolist() == [0.0, 3.0]


# --- p_u, birth order, vestigial -------------------------------------------------------------

def synthetic(p_u, seed, n=400, a_ctrl=0.95):
    rng = np.random.default_rng(seed)
    unrelated = rng.random(n) < p_u
    acc = np.where(unrelated, rng.binomial(4, 0.5, n), rng.binomial(4, a_ctrl, n)) / 4
    return [[x] for x in acc], list(rng.binomial(4, a_ctrl, n) / 4)


@pytest.mark.parametrize("truth,rule", [(0.05, "H_RG"), (0.30, "H_SP")])
def test_p_u_recovery_on_random_synthetic_judgments(truth, rule):
    """n = 400 clusters, a_ctrl = 0.95, four judgments each, seed 0 (the first seed run)."""
    clusters, ctrl = synthetic(truth, seed=0)
    r = NV.p_u_bootstrap(clusters, ctrl, n_boot=NV.N_BOOT, seed=0)
    assert r["ci95"][0] <= truth <= r["ci95"][1]
    assert NV.p_u_rule(r["ci95"]) == rule


@pytest.mark.parametrize("truth,rule", [(0.05, "H_RG"), (0.30, "H_SP")])
def test_p_u_recovery_at_the_expected_realization(truth, rule):
    """Exact proportions: related clusters at accuracy 0.95 (3/4 or 4/4), unrelated at 0.5 (2/4),
    controls at 0.95. A and a_ctrl equal their §7 values, so the point is the truth."""
    n_un = int(round(400 * truth))
    related = [[0.75] if i % 5 == 0 else [1.0] for i in range(400 - n_un)]
    clusters = related + [[0.5]] * n_un
    ctrl = [0.75 if i % 5 == 0 else 1.0 for i in range(400)]
    r = NV.p_u_bootstrap(clusters, ctrl, n_boot=NV.N_BOOT, seed=0)
    assert r["a_ctrl"] == pytest.approx(0.95) and r["point"] == pytest.approx(truth)
    assert r["ci95"][0] <= truth <= r["ci95"][1] and NV.p_u_rule(r["ci95"]) == rule


def test_p_u_refuses_a_chance_level_control():
    with pytest.raises(ValueError, match="a_ctrl"):
        NV.p_u_bootstrap([[0.5]] * 10, [0.5] * 10, n_boot=100)
    assert NV.p_u_rule([0.0, 0.099]) == "H_RG" and NV.p_u_rule([0.201, 0.4]) == "H_SP"
    assert NV.p_u_rule([0.05, 0.15]) == "mixed" and NV.p_u_rule([0.1, 0.2]) == "mixed"


def test_birth_order_permutation_test_on_a_planted_ordering():
    rng = np.random.default_rng(1)
    planted = [([1, 4, 7], 0)] * 100                                 # main always earliest of three
    r = NV.birth_order_test(planted, n_perm=NV.N_PERM, seed=0)
    assert r["b"] == 1.0 and r["null_mean"] == pytest.approx(1 / 3, abs=0.01)
    assert r["supports_main_oldest"] and r["p"] == pytest.approx(1 / (NV.N_PERM + 1))
    shuffled = [([1, 4, 7], int(rng.integers(3))) for _ in range(100)]   # main at a random rank
    r = NV.birth_order_test(shuffled, n_perm=NV.N_PERM, seed=0)
    assert not r["supports_main_oldest"] and r["drift_share"] == pytest.approx(1 - r["b"])
    tie = NV.birth_order_test([([2, 2], 1)] * 10, n_perm=100, seed=0)   # a tie counts as earliest
    assert tie["b"] == 1.0 and tie["null_mean"] == 1.0 and not tie["supports_main_oldest"]


def test_vestigial_rule():
    assert NV.vestigial([(3, 3)] * 50, n_boot=1000)["label"] == "H_VEST"
    r = NV.vestigial([(1, 3)] * 50, n_boot=1000)
    assert r["label"] == "not H_VEST" and r["v"] == pytest.approx(1 / 3)


# --- §9.3 gate -------------------------------------------------------------------------------

def manifest(path, started):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"started_utc": started}))
    return path


def test_predictions_gate_refuses_and_accepts(tmp_path, capsys):
    journal = tmp_path / "JOURNAL.md"
    m1 = manifest(tmp_path / "a" / "manifest.json", "2026-10-20T00:00:00Z")
    m2 = manifest(tmp_path / "b" / "manifest.json", "2026-10-21T09:00:00Z")
    journal.write_text("# journal\n## 2026-10-19 notes\n")
    with pytest.raises(SystemExit) as e:
        NV.predictions_gate(journal, [m1, m2])
    assert e.value.code == 2 and str(journal) in capsys.readouterr().err
    journal.write_text("## PREDICTIONS 2026-10-20T12:00Z\n")
    with pytest.raises(SystemExit) as e:
        NV.predictions_gate(journal, [m1, m2])
    assert e.value.code == 2 and str(m1) in capsys.readouterr().err
    journal.write_text("## PREDICTIONS 2026-10-20\n")                 # date only = end of that day
    with pytest.raises(SystemExit):
        NV.predictions_gate(journal, [manifest(tmp_path / "c" / "manifest.json", "2026-10-20T23:00:00Z")])
    assert str(tmp_path / "c") in capsys.readouterr().err
    journal.write_text("text\n## PREDICTIONS (2026-10-19T08:30Z)\nH_RG ...\n## PREDICTIONS 2026-10-25\n")
    assert NV.predictions_gate(journal, [m1, m2]).isoformat() == "2026-10-19T08:30:00+00:00"
    with pytest.raises(SystemExit):
        NV.predictions_gate(journal, [tmp_path / "missing.json"])


# --- unblind end to end on synthetic banked files --------------------------------------------

POLES = ["L00N0+", "L00N0-", "L00N1+", "L00N2-", "L01N0+", "L01N1-", "L01N3+", "L01N4-"]
PLAN = {"L00N0+": ("ONE", "pass"), "L00N0-": ("ONE", "fail"), "L00N1+": ("TWO-REL", "pass"),
        "L00N2-": ("UNREL", "both"), "L01N0+": ("UNREL", "one"), "L01N1-": ("UNK", "pass"),
        "L01N3+": ("ONE", "pass"), "L01N4-": ("ONE", "pass")}
EXPECTED = {"L00N0+": "ONE", "L00N0-": "UNK", "L00N1+": "TWO-REL", "L00N2-": "UNREL", "L01N0+": "UNK",
            "L01N1-": "UNK", "L01N3+": "ONE", "L01N4-": "RARE"}
JOURNAL = "# JOURNAL\n\n## PREDICTIONS 2026-10-01T00:00Z\n\nH_RG ...\n"


def explanation(req):
    pole = req["id"].split(":")[1]
    label = PLAN[pole][0]
    jobs = {"ONE": J(False), "TWO-REL": J(True, True), "UNREL": J(False, False), "UNK": J(False)}[label]
    if req["role"] == "second_reader" and pole == "L01N3+":
        label = "UNK"
    return {"explanation": f"sentence for {pole}", "jobs": jobs, "class": label, "confidence": 0.5}


def writer(req):
    return {"positives": ["p"] * 5, "near_misses": ["n"] * 5, "distant_concept": "c", "distant": ["d"] * 5,
            "max": "m"}


@pytest.fixture(scope="module")
def q1_bank(tmp_path_factory):
    root = tmp_path_factory.mktemp("q1")
    corpus = F.build_corpus(root)
    harvest = F.build_harvest(root / "harvest", corpus, poles=POLES)
    st = NV.load_npz(harvest / "stats" / "layer_01.npz")
    st["density"][4, 1] = 10                                          # L01N4- is RARE
    F.set_stats(harvest, 1, density=st["density"])
    out = root / "w2"
    (root / "poles.json").write_text(json.dumps(POLES))
    NE.main(["prepare", "--harvest", str(harvest), "--corpus", str(corpus), "--out", str(out), "--batch", "a",
             "--roles", "explainer,second_reader", "--poles", str(root / "poles.json"), "--model", "test-model"])
    explain = out / "explain"
    for role in ("explainer", "second_reader"):
        F.answer_batch(explain, f"a-{role}", explanation)
    NE.main(["collect", "--out", str(out), "--batch", "a", "--roles", "explainer,second_reader", "--backend", "manual"])
    NE.main(["prepare-writer", "--out", str(out), "--batch", "w", "--model", "test-model"])
    F.answer_batch(explain, "w-writer", writer)
    F.answer_batch(explain, "w-writer_job", lambda r: {"positives": ["j"] * 5})
    NE.main(["collect-writer", "--out", str(out), "--batch", "w", "--backend", "manual",
             "--harvest", str(harvest), "--seed", "11"])
    texts = llm.read_jsonl(explain / "texts.jsonl")

    def activation(t, pole):
        """Designed probe values: the explained pole fires per PLAN; every other pole gets a
        deterministic value in [0, 0.2) of its max|a| (the shuffle null)."""
        _, _, s = NV.parse_pole(pole)
        max_abs = NV.pole_stats(harvest, pole)["max_abs"]
        v = (sum(map(ord, t["text_id"] + pole)) % 97) / 97 * 0.2
        if pole == t["pole"]:
            outcome = PLAN[pole][1]
            v = {"pos": 0.8, "max": 0.9, "distant": 0.0,
                 "near": 0.8 if outcome == "fail" else 0.05}.get(t["kind"])
            if t["kind"] == "job_pos":
                v = 0.8 if outcome == "both" or t["job"] == 0 else 0.05
        return (v * max_abs, -0.01) if s == 0 else (0.01, -v * max_abs)
    probe = F.write_probe(root / "probe", texts, NV.read_json(explain / "probe_poles.json"), activation)
    return root, harvest, probe, out


def test_unblind_q1_end_to_end(q1_bank, tmp_path, capsys):
    root, harvest, probe, out = q1_bank
    v = tmp_path / "v"
    NV.main(["theta", "--stats", str(harvest), "--probe", str(probe), "--explain", str(out), "--out", str(v)])
    theta = NV.read_json(v / "verdict" / "theta.json")
    # shuffle values lie in [0, 0.2); the designed weak (0.05) and strong (0.8) texts straddle θ_s
    assert theta["gate"] == "pass" and theta["n_scores"] == 8 * 15 and 0.05 < theta["theta_s"] < 0.2
    journal = tmp_path / "JOURNAL.md"
    journal.write_text("## PREDICTIONS 2026-10-20T12:00Z\n")          # after the probe job started
    args = ["unblind", "--journal", str(journal), "--theta", str(v / "verdict" / "theta.json"),
            "--q1", f"TOY={harvest},{probe},{out}", "--seed", "0", "--out", str(v)]
    with pytest.raises(SystemExit) as e:
        NV.main(args)
    assert e.value.code == 2 and "refusing to run" in capsys.readouterr().err
    journal.write_text(JOURNAL)
    NV.main(args)
    metrics = NV.read_json(v / "verdict" / "metrics.json")
    q1 = metrics["q1"]["TOY"]
    got = {r["pole"]: r["class"] for r in llm.read_jsonl(v / "verdict" / "samples" / "q1_TOY.jsonl") if r["pole"]}
    assert all(EXPECTED[p] == c for p, c in got.items())
    assert {c: q1["fractions"][c]["k"] for c in NV.CLASSES} == {"ONE": 2, "TWO-REL": 1, "UNREL": 1, "UNK": 3, "RARE": 1}
    assert q1["kappa_label"] < 1 and q1["n_rated_twice"] == 8
    assert q1["strong_rates"]["pos"]["rate"] == 1.0 and q1["strong_rates"]["distant"]["rate"] == 0.0
    assert q1["essay_rule"]["win"] >= 5
    grid = (v / "verdict" / "grid.md").read_text()
    assert "| Q1 fractions (descriptive)" in grid and "PENDING (no Q2 input)" in grid
    samples = llm.read_jsonl(v / "verdict" / "samples" / "q1_TOY.jsonl")
    one_pass = next(s for s in samples if s["class"] == "ONE" and s["which"] == "passing")
    assert "⟦" in one_pass["explainer_saw"] and len(one_pass["texts"]["pos"]) == 5
    with pytest.raises(FileExistsError):
        NV.main(args)                                                 # the grid is filled once
    bad = tmp_path / "theta_fail.json"
    bad.write_text(json.dumps({**theta, "gate": "fail_ceiling"}))
    with pytest.raises(SystemExit) as e:
        NV.main([*args[:3], "--theta", str(bad), *args[5:-1], str(tmp_path / "v2")])
    assert e.value.code == 2 and "theta_fail.json" in capsys.readouterr().err


S = ["L00N0+", "L00N1-", "L00N2+"]


def design(t, pole):
    mag = np.zeros(50)
    if t >= 1:
        mag[:25] = 8.0                                                # c0: main, born T_1
    if t >= 4:
        mag[25:] = 5.0                                                # c1: late, born T_4
    return mag, 1.0, 10.0


def test_unblind_q2_end_to_end(tmp_path):
    corpus = F.build_corpus(tmp_path)
    grid = F.build_grid(tmp_path / "grid", corpus, S, design)
    out = tmp_path / "w4"
    (tmp_path / "S.json").write_text(json.dumps(S))
    NE.main(["positions", "--harvest", str(grid[-1]), "--out", str(out), "--poles", str(tmp_path / "S.json")])
    NE.main(["prepare-clusters", "--harvest", str(grid[-1]), "--corpus", str(corpus), "--out", str(out),
             "--batch", "c", "--model", "test-model"])
    explain = out / "explain"
    for s in (0, 1):
        F.answer_batch(explain, f"c-clusterer-s{s}", lambda r: {
            "clusters": [{"c": 0, "name": "a", "exemplar_ranks": list(range(25))},
                         {"c": 1, "name": "b", "exemplar_ranks": list(range(25, 50))}],
            "pairs": [{"a": 0, "b": 1, "relation": "related"}]})
    NE.main(["collect-clusters", "--out", str(out), "--batch", "c", "--backend", "manual"])
    NE.main(["prepare-judge", "--grid", ",".join(map(str, grid)), "--corpus", str(corpus), "--out", str(out),
             "--batch", "j", "--model", "test-model", "--seed", "5"])
    plans = {p["id"]: p for p in llm.read_jsonl(explain / "plans" / "j-judge.jsonl")}
    right_random = {"L00N0+": 4, "L00N1-": 2, "L00N2+": 0}            # correct random-decoy judgments

    def answer(req):
        p = plans[req["id"]]
        truth = "A" if p["shown_order"][0] == "true" else "B"
        pole = p["cluster"].split(":")[0]
        correct = p["control"] or p["decoy_type"] == "hard" or 2 * p["draw"] + p["sample"] < right_random[pole]
        return {"answer": truth if correct else ("B" if truth == "A" else "A"), "reason": "r"}
    for s in (0, 1):
        F.answer_batch(explain, f"j-judge-s{s}", answer)
    NE.main(["collect-judge", "--out", str(out), "--batch", "j", "--backend", "manual"])
    v = tmp_path / "v"
    NV.main(["judge-gate", "--explain", str(out), "--out", str(v)])
    assert NV.read_json(v / "verdict" / "judge_gate.json")["gate"] == "pass"
    (v / "verdict" / "theta.json").write_text(json.dumps({"theta_s": 0.2, "gate": "pass"}))
    journal = tmp_path / "JOURNAL.md"
    journal.write_text(JOURNAL)
    NV.main(["unblind", "--journal", str(journal), "--theta", str(v / "verdict" / "theta.json"),
             "--judge-gate", str(v / "verdict" / "judge_gate.json"), "--q2-grid", ",".join(map(str, grid)),
             "--q2-explain", str(out), "--seed", "0", "--out", str(v)])
    q2 = NV.read_json(v / "verdict" / "metrics.json")["q2"]
    assert q2["status_counts"]["late_primary"] == 3 and q2["status_counts"]["earliest"] == 3
    assert q2["p_u"]["A"] == pytest.approx(0.5) and q2["p_u"]["a_ctrl"] == 1.0
    assert q2["p_u"]["point"] == pytest.approx(1.0) and q2["p_u"]["underpowered"]
    assert q2["flags"]["n_flagged"] == 1 and q2["H_MIG"]["count"] == 0
    assert q2["hard"]["accuracy"] == 1.0 and q2["hard"]["measurable"]
    assert q2["birth_order"]["b"] == 1.0 and q2["vestigial"]["v"] == 0.0
    assert q2["r_at_birth"]["median_late_primary"] == pytest.approx(0.5)
    grid_md = (v / "verdict" / "grid.md").read_text()
    assert "| `p_u` (§6.3)" in grid_md and "H_SP" in grid_md
    parent = llm.read_jsonl(v / "verdict" / "samples" / "q2_parent.jsonl")
    assert any(s.get("correct") is False and "Record A" in s["judge_saw"] for s in parent)
    # judge validity gate failed: the parent test is not read
    failed, _ = NV.q2_readouts(grid, explain, {"gate": "fail", "a_ctrl": 0.7}, 0, False, None)
    assert failed["p_u"]["valid"] is False and failed["H_MIG"]["valid"] is False
    assert failed["birth_order"]["b"] == 1.0                          # birth order is still read
