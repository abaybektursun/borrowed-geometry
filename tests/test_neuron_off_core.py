"""Offline gate for infra/pg/neuron_off_core.py on tiny random bf16 models of the three architectures (no downloads).

Run: python -m pytest tests/test_neuron_off_core.py -q
"""
import math

import numpy as np
import pytest
import torch

from infra.aws_pg.jobs.neuron_off_dryrun import ARCHS, VOCAB, tiny_model, tiny_tokenizer
from infra.pg import neuron_off_core as C
from infra.pg.neurons_harvest import MLPTap, forward


def ids_batch(seed=1, B=3, T=24):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, VOCAB - 3, (B, T), generator=g)


def recomputed_a(model, ids, layer):
    """a = act(g) * u in fp32 from the model's own gate_proj / up_proj outputs (MLPTap), not from down_proj."""
    layers = C.decoder_layers(model)
    tap, out = MLPTap(layers), {}

    def fn(lyr, g, u, a_model):
        if lyr == layer:
            out["a"] = layers[lyr].mlp.act_fn(g.float()) * u.float()
    tap.run(fn, lambda: forward(model, ids, False))
    return out["a"]


def mixed_pole(a, sign):
    """A neuron whose pole fires at some positions but not all, and not at position 0 of row 0."""
    fire = a > 0 if sign == "+" else a < 0
    for n in range(a.shape[-1]):
        f = fire[..., n]
        if 0 < f.sum() < f.numel() and not f[0, 0]:
            return n
    raise AssertionError("no mixed neuron")


@pytest.fixture(scope="module", params=ARCHS)
def model(request):
    return tiny_model(request.param)


def test_identity_reproduces_logits_exactly(model):
    for layer in (0, 1):
        r = C.nll_clean_hooked(model, ids_batch(), C.PoleAblator(model, "identity", layer))
        assert r["max_abs_dlogit"].max().item() == 0.0
        assert torch.equal(r["clean"], r["hooked"])


def test_floor_gives_zero_dnll(model):
    ids = ids_batch()
    for sign in C.SIGNS:
        n = mixed_pole(recomputed_a(model, ids, 0), sign)
        r = C.nll_clean_hooked(model, ids, C.PoleAblator(model, "floor", 0, n, sign))
        assert r["fire"].any()                      # the coordinate fires; the floor still edits nothing
        assert torch.equal(r["hooked"] - r["clean"], torch.zeros_like(r["clean"]))


@pytest.mark.parametrize("sign", C.SIGNS)
def test_pole_changes_only_where_it_fires(model, sign):
    ids = ids_batch()
    last = len(C.decoder_layers(model)) - 1
    for layer in (0, last):
        n = mixed_pole(recomputed_a(model, ids, layer), sign)
        abl = C.PoleAblator(model, "pole", layer, n, sign)
        seen = {}
        h = abl.down.register_forward_hook(lambda m, args, out: seen.__setitem__("x", args[0].float()))
        C.next_token(model, ids)
        x_clean = seen["x"]
        r = C.nll_clean_hooked(model, ids, abl)
        x_hooked = seen["x"]
        h.remove()
        fire = abl.fire
        # (1) the down_proj input changes exactly at (firing positions, neuron n), to 0
        changed = x_hooked != x_clean
        assert torch.equal(changed[..., n], fire) and not changed[..., :n].any() and not changed[..., n + 1:].any()
        assert (x_hooked[..., n][fire] == 0).all()
        # (2) logits before a row's first firing position are untouched (causal)
        dl = r["max_abs_dlogit"]
        for b in range(ids.shape[0]):
            first = int(fire[b].nonzero()[0]) if fire[b].any() else ids.shape[1]
            assert (dl[b, :first] == 0).all()
        # (3) at the last layer nothing mixes positions afterwards: logits change only where the pole fires
        if layer == last:
            moved = dl > 0
            assert moved.any() and not (moved & ~fire[:, :-1]).any()


def test_mlp_zero_changes_nll(model):
    for layer in (0, 1):
        r = C.nll_clean_hooked(model, ids_batch(), C.PoleAblator(model, "mlp_zero", layer))
        assert (r["hooked"] - r["clean"]).abs().max().item() > 0


@pytest.mark.parametrize("sign", C.SIGNS)
def test_fire_mask_matches_recomputed_sign(model, sign):
    ids = ids_batch()
    for layer in (0, 1):
        a = recomputed_a(model, ids, layer)
        for n in (0, 7, 127):
            abl = C.PoleAblator(model, "pole", layer, n, sign)
            C.next_token(model, ids, abl)
            expect = a[..., n] > 0 if sign == "+" else a[..., n] < 0
            assert torch.equal(abl.fire.cpu(), expect)


def test_exclude_first_never_edits_leading_positions(model):
    ids = ids_batch()
    for mode in ("pole", "mlp_zero"):
        abl = C.PoleAblator(model, mode, 0, 3, "+", exclude_first=2)
        seen = {}
        h = abl.down.register_forward_hook(lambda m, args, out: seen.__setitem__("x", args[0].float()))
        C.next_token(model, ids)
        x_clean = seen["x"]
        C.next_token(model, ids, abl)
        x_hooked = seen["x"]
        h.remove()
        assert torch.equal(x_hooked[:, :2], x_clean[:, :2]) and not torch.equal(x_hooked[:, 2:], x_clean[:, 2:])


def test_sample_matches_reference_sampler(model):
    """Cached generation with the hook = a no-cache loop of full forwards (positions counted across cached steps)."""
    m32, tok = tiny_model(model.config.model_type, dtype=torch.float32), tiny_tokenizer()
    abl = C.PoleAblator(m32, "pole", 1, 17, "-", exclude_first=2)
    got = C.sample(m32, tok, "import numpy", abl, n=4, seed=7, max_new_tokens=12)
    ids = tok("import numpy", return_tensors="pt").input_ids.repeat(4, 1)
    P = ids.shape[1]
    torch.manual_seed(7)
    for _ in range(12):
        with abl:
            logits = forward(m32, ids, True).logits[:, -1].float()
        ids = torch.cat([ids, torch.multinomial(torch.softmax(logits / 0.7, -1), 1)], 1)
    ref = [o[:o.index(2)] if 2 in o else o for o in ids[:, P:].tolist()]
    assert [g["completion_token_ids"] for g in got] == ref


def test_cached_generation_counts_positions(model):
    """In a cached generate, step k feeds position P+k: the hook edits it exactly as one full forward would."""
    m32, tok = tiny_model(model.config.model_type, dtype=torch.float32), tiny_tokenizer()
    ids = tok("import numpy as np", return_tensors="pt").input_ids
    P = ids.shape[1]
    kw = dict(attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=16, min_new_tokens=16, pad_token_id=0)
    clean = m32.generate(ids, **kw)
    a = recomputed_a(m32, clean, 1)[0, P:-1]                          # a neuron whose - pole fires on generated tokens
    n = int(((a < 0).sum(0) >= 3).nonzero()[0])
    abl = C.PoleAblator(m32, "pole", 1, n, "-", exclude_first=2)
    with abl:
        out = m32.generate(ids, **kw)
    n_gen = abl.n_edited
    ref = C.next_token(m32, out[:, :-1], abl)                        # every position the generation fed in
    assert n_gen == int(ref["edit"].sum())
    assert ref["edit"][:, P:].any() and not ref["edit"][:, :2].any()


def test_match_controls_nearest_same_layer_unk(tmp_path):
    B = 400
    edges = (10.0 ** np.linspace(-6, 4, B + 1)).astype(np.float32)
    hist = np.zeros((4, 2, B), np.int32)
    hist[0, 0, 200], hist[1, 0, 204], hist[2, 1, 300], hist[3, 0, 200] = 50, 50, 50, 50   # |a| ~1e-1, ~1.3e-1, ~3e1
    npt = np.array([[50, 50], [50, 50], [50, 50], [50, 50]])
    for lyr in (0, 1):
        np.savez(tmp_path / f"layer_{lyr:02d}.npz", hist=hist, hist_edges=edges, n_pole_tokens=npt)
    classes = {"L00N0+": {"layer": 0, "class": "ONE"}, "L00N1+": {"layer": 0, "class": "UNK"},
               "L00N2-": {"layer": 0, "class": "TWO-REL"}, "L00N3+": {"layer": 0, "class": "ONE"},
               "L01N3+": {"layer": 1, "class": "UNK"}}
    feats = C.pole_features(tmp_path, list(classes))
    assert feats["L00N0+"]["rate"] == 0.5
    m = C.match_controls(classes, feats)
    # L01N3+ is identical to L00N0+ but in another layer; L00N3+ is identical but ONE; L00N2- is TWO-REL;
    # the nearest legal pick (class UNK, same layer) is L00N1+
    assert [(x["test"]["pole"], x["control"]["pole"]) for x in m] == [("L00N0+", "L00N1+"), ("L00N3+", "L00N1+")]


@pytest.mark.parametrize("arch", ARCHS)
def test_job_aborts_on_planted_gate_failure(arch, tmp_path):
    """A banked known number 1 nat off must stop the job before any pole, with status aborted_gate on disk."""
    import json
    from infra.aws_pg.jobs.neuron_off_dryrun import build

    def plant(plan):
        plan["known"]["nll_corpus_first_120k"] += 1.0
    job = build(arch, tmp_path, edit_plan=plant, n_pairs=2, n_null=1)
    with pytest.raises(SystemExit, match="gate failure"):
        job.run()
    m = json.loads((job.out / "metrics.json").read_text())
    assert m["status"] == "aborted_gate" and m["gates"]["known_number_pass"] is False
    assert m["progress"]["n_poles_done"] == 0 and not list((job.out / "poles").iterdir())


def test_readout_positions_match_full_forward(model):
    """logits_to_keep readout (the SCHEMA §2 memory rule) gives the full forward's NLL and top-5 at those positions."""
    m32 = tiny_model(model.config.model_type, dtype=torch.float32)
    ids = ids_batch(B=1)
    full = C.next_token(m32, ids)
    pos = [3, 10, 22]
    r = C.next_token(m32, ids, positions=pos, targets=[int(ids[0, p + 1]) for p in pos])
    assert torch.allclose(r["nll"][0], full["nll"][0, pos], atol=1e-5)
    assert torch.equal(r["top5_id"][0], full["top5_id"][0, pos])


# ------------------------------------------------------------------------------------------ analysis (SPEC §9.6)
from infra.pg import neuron_off_analysis as A  # noqa: E402

SPREAD = [0.01 * (k + 1) * (1 if k % 2 == 0 else -1) for k in range(22)]       # median |d| = (0.11 + 0.12) / 2


def rec(pid, own_d, coll_d, norm=1.0, pc=1.0):
    sign = 1 if pid.endswith("+") else -1
    return {"pole": pid, "layer": int(pid[1:3]), "sign": sign,
            "own": {"contexts": [{"rank": 30, "tok": 100, "pos": 5, "a_ours": 2.0 * sign, "a_banked": 2.0 * sign,
                                  "dnll": own_d, "removed_norm": norm, "clean_nll": 3.0}]},
            "identity": {"max_abs_dlogit_identity": 0.0, "max_abs_dlogit_clean_repeat": 0.0, "pass": True},
            "reproduction": {"median_rel_tol": 0.03, "p95_rel_tol": 0.15, "pass": True, "failing_input": {"pass": False}},
            "positive_control": {"contexts": [{"dnll": pc}], "floor_nats": 0.05, "ceiling_nats": 15.0,
                                 "pass": 0.05 <= pc <= 15.0, "failing_input": {"pass": False}},
            "collateral": {"dnll": coll_d}}


def world(D, Dc, null_d=SPREAD, null_dc=SPREAD, ctrl_norm=1.0):
    """64 pairs and 22 null pairs: own(one_k) - own(ctrl_k) = D[k], coll likewise Dc[k];
    own(ctrl_k) - own(extra_k) = null_d[k] for k < 22."""
    poles, pairs, nulls = {}, [], []
    for k in range(64):
        one, ctrl, extra = f"L00N{3 * k}+", f"L00N{3 * k + 1}+", f"L00N{3 * k + 2}+"
        c_own, c_coll = (null_d[k], null_dc[k]) if k < 22 else (0.0, 0.0)
        poles[ctrl] = rec(ctrl, c_own, c_coll, norm=ctrl_norm)
        poles[one] = rec(one, c_own + D[k], c_coll + Dc[k])
        pairs.append({"pair_id": f"A{k}", "layer": 0, "one": one, "ctrl": ctrl})
        if k < 22:
            poles[extra] = rec(extra, 0.0, 0.0, norm=ctrl_norm)
            nulls.append({"pair_id": f"N{k}", "layer": 0, "ctrl": ctrl, "extra": extra, "source": "extra"})
    return {"model_key": "T", "pairs": pairs, "null_pairs": nulls, "arm_b": []}, poles


GATES_OK = {"gates": {"known_number_pass": True, "determinism_pass": True, "identity_failing_input_fails": True,
                      "floor": {"n_layers": 1, "n_pass": 1, "n_not_constructible": 0}}}
CONTROLS_OK = {"determinism": {"max_abs_dlogit_clean_repeat": 0.0}}


def run_unblind(D, Dc, **kw):
    pairs, poles = world(D, Dc, **kw)
    thr = A.freeze_compute(pairs, {q: poles[q] for q in A.null_ids(pairs)}, {})
    rows = {x["one"]: {"explainer_model": ["opus", "sonnet"][i % 2], "tercile": 0} for i, x in enumerate(pairs["pairs"])}
    return thr, A.unblind_compute(pairs, poles, GATES_OK, CONTROLS_OK, thr, rows, {}, {})


def test_freeze_refuses_a_one_row(tmp_path):
    pairs, poles = world([0.0] * 64, [0.0] * 64)
    bank = A.Bank(tmp_path, A.null_ids(pairs))
    with pytest.raises(PermissionError, match="blind protocol"):
        bank.pole(pairs["pairs"][0]["one"])
    with pytest.raises(AssertionError, match="outside the null pairs"):
        A.freeze_compute(pairs, {pairs["pairs"][0]["one"]: poles[pairs["pairs"][0]["one"]]}, {})


def test_freeze_delta_room_and_no_room():
    pairs, poles = world([0.0] * 64, [0.0] * 64)
    thr = A.freeze_compute(pairs, {q: poles[q] for q in A.null_ids(pairs)}, {})["arm_a"]
    assert thr["n_null_valid"] == 22 and thr["delta_own"] == pytest.approx(0.115) and thr["room"]["own"]["morcos_room"]
    # every |d| = 0.1: the resampled median sits at -0.1 or +0.1 in the tails, so hw = 0.1 = delta, not < delta
    pairs, poles = world([0.0] * 64, [0.0] * 64, null_d=[0.1] * 22)
    thr = A.freeze_compute(pairs, {q: poles[q] for q in A.null_ids(pairs)}, {})["arm_a"]
    assert thr["delta_own"] == pytest.approx(0.1) and thr["room"]["own"]["hw95"] == pytest.approx(0.1)
    assert thr["room"]["own"]["morcos_room"] is False
    # the same null data at unblind: an interval inside (-delta, delta) reads INCONCLUSIVE, stamped "no room"
    _, v = run_unblind([0.001 * (k % 5 - 2) for k in range(64)], [0.0] * 64, null_d=[0.1] * 22)
    assert v["label_own"] == "INCONCLUSIVE" and v["stamps"]["own"]["morcos"] == "no room"
    # every d = 0: delta = 0, R-a fails, the label is cancelled for "no range"
    thr, v = run_unblind([0.001 * (k % 5 - 2) for k in range(64)], [0.0] * 64, null_d=[0.0] * 22)
    assert thr["arm_a"]["room"]["own"]["R_a"] is False and v["label_own"] == "CANCELLED: no range"


@pytest.mark.parametrize("D, Dc, own_label, coll_label", [
    ([0.5 + 0.01 * (k % 5) for k in range(64)], [-0.5] * 64, "H_cause", "H_spec"),
    ([-0.5 - 0.01 * (k % 5) for k in range(64)], [0.5] * 64, "H_readout", "REVERSED"),
    ([0.001 * (k % 5 - 2) for k in range(64)], [0.001 * (k % 5 - 2) for k in range(64)], "H_morcos", "EQUIVALENT"),
    ([0.3 * (-1) ** k for k in range(64)], [0.3 * (-1) ** k for k in range(64)], "INCONCLUSIVE", "INCONCLUSIVE"),
    ([0.1 + 0.05 * (k % 5 - 2) for k in range(64)], [0.0] * 64, "INCONCLUSIVE directional", "EQUIVALENT"),
])
def test_unblind_lands_in_each_label(D, Dc, own_label, coll_label):
    """delta = delta_c = 0.115 from SPREAD; the medians are set by hand on either side of it."""
    thr, v = run_unblind(D, Dc)
    assert (v["label_own"], v["label_coll"], v["n_valid"]) == (own_label, coll_label, 64)
    assert v["delta"] == pytest.approx(0.115) and v["G_bal_pass"] and v["headline_own"] == own_label


def test_unblind_balance_gate_and_pair_cancellation():
    """G-bal's registered failing input: controls 3x the ONE poles' removed norm, B = log(1/3) < -log 1.5, so the
    energy-normalized label becomes the headline. A pole failing G-pc cancels its pair."""
    pairs, poles = world([0.5] * 64, [0.0] * 64, ctrl_norm=3.0)
    poles["L00N4+"] = rec("L00N4+", poles["L00N4+"]["own"]["contexts"][0]["dnll"], 0.0, norm=3.0, pc=0.0)
    thr = A.freeze_compute(pairs, {q: poles[q] for q in A.null_ids(pairs)}, {})
    rows = {x["one"]: {"explainer_model": "opus", "tercile": 0} for x in pairs["pairs"]}
    v = A.unblind_compute(pairs, poles, GATES_OK, CONTROLS_OK, thr, rows, {}, {})
    assert v["B"] == pytest.approx(math.log(1 / 3)) and not v["G_bal_pass"]
    assert v["headline_rule"] == "energy (G-bal failed)" and v["headline_own"] == v["label_energy"] == "H_cause"
    assert v["n_valid"] == 63 and v["cancelled"] == [{"pair_id": "A1", "reasons": ["L00N4+: G-pc"]}]
    assert thr["arm_a"]["n_null_valid"] == 21


def armb_lines(pole_drop, layer_drop, n=20):
    rng = np.random.default_rng(0)
    out = {c: {} for c in ("clean", "identity", "ablate_pole", "ablate_ctrl1", "ablate_ctrl2", "ablate_layer")}
    for i in range(n):
        lp = {"clean": 0.0, "identity": 0.0, "ablate_pole": -pole_drop, "ablate_ctrl1": -0.1,
              "ablate_ctrl2": -0.1 + 0.01 * rng.standard_normal(), "ablate_layer": -layer_drop}
        for c, v in lp.items():
            out[c][i] = {"prefix_property": True, "logp_sum": v, "logp_first": v, "logp_per_token": [v],
                         "max_abs_dlogit_vs_clean": 0.0, "pole_a_inputs": [5.0]}
    return out


@pytest.mark.parametrize("pole_drop, layer_drop, verdict", [(1.0, 2.0, "SPECIAL"), (0.1, 2.0, "NOT-SPECIAL"),
                                                            (1.0, 0.05, "instrument not shown to fire")])
def test_armb_verdict(pole_drop, layer_drop, verdict):
    """D_j = 0.9 or 0.0 against m_B from D0_j ~ 0.01 noise; room needs mean layer drop >= 5 m_B and >= 0.1."""
    lines = armb_lines(pole_drop, layer_drop)
    e = {"pole": "L01N1+", "ctrl1": "L01N2+", "ctrl2": "L01N3+"}
    pairs = {"pairs": [], "null_pairs": [], "arm_b": [e]}
    thr = A.freeze_compute(pairs, {}, {e["pole"]: {c: lines[c] for c in A.FREEZE_CONDITIONS}})["arm_b"][e["pole"]]
    assert 0 < thr["m_B"] < 0.02
    v = A.armb_verdict(e, lines, thr, banked_max_abs=10.0, sign=1, det_bound=0.0)
    assert v["verdict"] == verdict and v["readouts"]["R1"]["D"]["mean"] == pytest.approx(pole_drop - 0.1)
    assert v["readouts"]["R3"]["n_prompts"] == 20                     # a = 5.0 >= 0.3 * 10 on every prompt


def test_armb_counts_hand_fixture():
    """L11N5238+ (?i)\\bforeign\\s+key\\b on prompt[-200:] + completion, counted only when a match ends in the completion.
    Prompt 0 ends with 'FOREIGN': ' KEY' completes a match. Prompt 1 ends with 'FOREIGN KEY': that match never counts.
    Presence: prompt 0 clean 3/4, pole 1/4, ctrl1 3/4; prompt 1 clean 0/4, pole 0/4, ctrl1 1/4.
    diff_j = rate_ctrl1 - rate_pole = 0.5, 0.25; mean 0.375 >= 0.10; bootstrap of 2 prompts: lo = 0.25 > 0."""
    e = {"pole": "L11N5238+", "prompts": [{"i": 0, "prompt": "ADD CONSTRAINT fk FOREIGN"},
                                          {"i": 1, "prompt": "ADD CONSTRAINT fk FOREIGN KEY"}]}
    comp = {(0, "clean"): [" KEY (a)", " key (b) foreign key (c)", " CHECK", " Key x"],
            (0, "ablate_pole"): [" CHECK", " UNIQUE", " KEY (a)", " PRIMARY"],
            (0, "ablate_ctrl1"): [" KEY (a)", " key (b)", " CHECK", " Key x"],
            (1, "clean"): [" (id)"] * 4, (1, "ablate_pole"): [" (id)"] * 4,
            (1, "ablate_ctrl1"): [" (id)", " (id)", " (id)", " (id), FOREIGN KEY (x)"]}
    samples = [{"pole": e["pole"], "i": i, "condition": c, "completion": t} for (i, c), ts in comp.items() for t in ts]
    r = A.armb_counts_compute([e], {e["pole"]: samples}, A.PATTERNS)[e["pole"]]
    t = r["table"]
    assert [t[c]["0"]["presence"] for c in ("clean", "ablate_pole", "ablate_ctrl1")] == [3, 1, 3]
    assert [t[c]["1"]["presence"] for c in ("clean", "ablate_pole", "ablate_ctrl1")] == [0, 0, 1]
    assert t["clean"]["0"]["mean_matches"] == pytest.approx(1.0)              # counts 1, 2, 0, 1
    assert r["difference"]["mean"] == pytest.approx(0.375) and r["difference"]["lo"] == pytest.approx(0.25)
    assert r["behaviour_changed"] is True


@pytest.mark.parametrize("labels, study", [(["H_cause", "H_cause", "H_morcos"], "H_cause"),
                                           (["H_cause", "H_cause", "H_readout"], "MIXED"),
                                           (["H_cause", "H_readout"], "MIXED"), (["H_morcos", "H_morcos"], "H_morcos"),
                                           (["H_cause"], "MIXED")])
def test_study_label(labels, study):
    assert A.study_label(labels) == study


def test_unblind_refuses_without_committed_thresholds_and_prior_predictions(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                       capture_output=True)
    git("init", "-q")
    thr, jr = tmp_path / "thresholds_T.json", tmp_path / "JOURNAL.md"
    thr.write_text("{}")
    jr.write_text("# journal\n")
    git("add", "JOURNAL.md")
    git("commit", "-q", "-m", "journal")
    with pytest.raises(PermissionError, match="not committed"):
        A.unblind_refusals(thr, jr)                                     # thresholds untracked
    git("add", "thresholds_T.json")
    git("commit", "-q", "-m", "thresholds")
    with pytest.raises(PermissionError, match="no PREDICTIONS heading"):
        A.unblind_refusals(thr, jr)
    jr.write_text("# journal\n\n## 2026-10-25T00:00Z — PREDICTIONS\n")
    git("add", "JOURNAL.md")
    git("commit", "-q", "-m", "predictions after thresholds")
    with pytest.raises(PermissionError, match="not strictly before"):
        A.unblind_refusals(thr, jr)
    thr2 = tmp_path / "thresholds_U.json"                              # a file first added after the predictions
    thr2.write_text("{}")
    git("add", "thresholds_U.json")
    git("commit", "-q", "-m", "thresholds after predictions")
    A.unblind_refusals(thr2, jr)                                        # passes
    thr2.write_text('{"x": 2}')
    with pytest.raises(PermissionError, match="working-tree change"):
        A.unblind_refusals(thr2, jr)
