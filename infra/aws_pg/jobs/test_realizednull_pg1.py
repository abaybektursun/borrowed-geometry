"""REALIZEDNULL N3 job: pure-logic tests on tiny tensors, no model, no N1.

Run: python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py -q
"""
import inspect
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from infra.aws_pg.jobs import gutenberg_gb1, invariant_core_func
from infra.aws_pg.jobs import realizednull_pg1 as rn

T0 = "2026-11-01T00:00:00Z"


# ---------------- masks, positions, units ----------------

def test_forced_masks_on_toy_sequence_with_image_block():
    S, pos = 8, 3                                        # positions 0-2 = image block + bos
    lo = torch.finfo(torch.bfloat16).min
    allowed = {}
    for m in rn.FORCED:
        mk = rn.forced_mask(m, S, pos)
        assert mk.shape == (1, 1, S, S) and mk.dtype == torch.bfloat16
        assert set(mk.unique().tolist()) <= {0.0, lo}
        allowed[m] = mk[0, 0] == 0
    tri = torch.tril(torch.ones(S, S, dtype=torch.bool))
    assert torch.equal(allowed["causal"], tri)
    assert bool(allowed["bidir"].all())
    pl = tri.clone()
    pl[:pos, :pos] = True
    assert torch.equal(allowed["prefixlm"], pl)
    assert allowed["prefixlm"][0, 2] and not allowed["causal"][0, 2]       # image sees later image
    assert not allowed["prefixlm"][3, 4] and allowed["prefixlm"][7, 0]     # text stays causal


def test_position_bookkeeping_image_bos_text_newline():
    n_text, V = 7, 50
    win = torch.arange(10, 10 + n_text)
    ids = torch.cat([torch.full((rn.N_IMAGE,), 40), torch.tensor([2]), win, torch.tensor([3])])
    pos = rn.block_at(ids, win)
    assert pos == rn.N_PREFIX == 257 and ids.numel() == 256 + 1 + n_text + 1
    torch.manual_seed(0)
    logits = torch.randn(ids.numel(), V)
    for t in range(ids.numel() - 1):
        logits[t, ids[t + 1]] += 20.0                     # row t predicts token t+1
    logits = logits.to(torch.bfloat16)
    r = rn.score_logits(logits, pos, n_text, win)
    assert r["ntok"] == n_text - 1
    assert (r["top_id"] == win[1:].numpy()).all()         # scored rows pos..pos+n_text-2 → win[1:]
    ref = torch.log_softmax(logits[pos:pos + n_text - 1].float(), -1)[torch.arange(n_text - 1), win[1:]]
    assert np.allclose(r["lp"], ref.numpy(), atol=1e-5)
    assert r["nll"] == pytest.approx(-float(ref.sum()), rel=1e-5)


class _Tok:
    """Character tokenizer whose "x\\n" merges into one token, the processor's trailing-newline merge."""
    MERGE = 999

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            if text[i:i + 2] == "x\n":
                ids.append(self.MERGE)
                i += 2
            else:
                ids.append(ord(text[i]))
                i += 1
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def decode(self, ids):
        return "".join("x\n" if t == self.MERGE else chr(t) for t in ids)


class _Proc:
    def __init__(self, tok):
        self.tok = tok

    def __call__(self, text, images, return_tensors):
        ids = torch.tensor([[500] * 256 + [2] + self.tok(text[0] + "\n").input_ids[0].tolist()])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "pixel_values": torch.zeros(1, 3, 2, 2)}


def test_units_and_trailing_token_trim_match_gb1():
    assert rn.build_windows is gutenberg_gb1.build_windows
    assert rn._locate_text_block is invariant_core_func._locate_text_block
    tok = _Tok()
    units, trimmed = rn.make_units(["abc", "abx"], tok, _Proc(tok), image=None)
    assert trimmed == [1]                                 # "abx\n" merged → final token dropped once
    assert [u["text"] for u in units] == ["abc", "ab"]
    assert [u["n_text"] for u in units] == [3, 2]
    assert [u["pos"] for u in units] == [257, 257]
    with pytest.raises(AssertionError):                   # still absent after the trim → fail loud
        rn.make_units(["axx"], tok, _Proc(tok), image=None)


# ---------------- hooks ----------------

def test_probe_hooks_out_of_place():
    n, S = 4, 260
    torch.manual_seed(1)
    q, k, v = (torch.nn.Linear(n, n, bias=False) for _ in range(3))
    u = torch.as_tensor(rn.probe_vector(n), dtype=torch.float32)
    seen = {}
    k.register_forward_pre_hook(rn.probe_add_hook(u))
    v.register_forward_pre_hook(rn.probe_add_hook(u))
    for name, mod in (("q", q), ("k", k), ("v", v)):
        mod.register_forward_pre_hook(lambda _m, a, name=name: seen.__setitem__(name, a[0].clone()))
    x = torch.randn(1, S, n)
    x0 = x.clone()
    k(x), v(x), q(x)                                      # one shared input tensor, as at layer 0
    assert torch.equal(x, x0) and torch.equal(seen["q"], x0)
    g = x0[:, 200:256].norm(dim=-1, keepdim=True) * u
    for name in ("k", "v"):
        d = seen[name] - x0
        assert torch.equal(d[:, :200], torch.zeros_like(d[:, :200]))
        assert torch.equal(d[:, 256:], torch.zeros_like(d[:, 256:]))
        assert torch.allclose(d[:, 200:256], g, atol=1e-6)


def test_ablation_hook_identity_projection_and_realized_perturbation():
    n, S, p, nt = 6, 12, 5, 5
    torch.manual_seed(2)
    h = torch.randn(1, S, n).to(torch.bfloat16)
    h32 = h.float()
    state = {"pos": p, "n_text": nt, "acc": False}
    mu = torch.cat([h32[0, :p], h32[0, p:].mean(0, keepdim=True)])
    for op in ("zero", "zero_text", "mean"):                       # k = 0 is the identity, bitwise
        assert torch.equal(rn.ablation_hook(torch.zeros(n, 0), op, mu, state)(None, (h,))[0], h)
    U = torch.linalg.qr(torch.randn(n, 2))[0]
    z = rn.ablation_hook(U, "zero", mu, state)(None, (h,))[0].float()
    assert float((z @ U).abs().max()) < 0.05                       # span removed up to the bf16 cast
    zt = rn.ablation_hook(U, "zero_text", mu, state)(None, (h,))[0]
    assert torch.equal(zt[:, :p], h[:, :p]) and float((zt[:, p:].float() @ U).abs().max()) < 0.05
    mean = rn.ablation_hook(U, "mean", mu, state)(None, (h,))[0]
    assert torch.equal(mean[:, :p], h[:, :p])                      # prefix at its class mean: unchanged
    W = torch.randn(n, n)
    acc = {"num": [0.0], "den": [0.0]}
    out = rn.ablation_hook(U, "zero", mu, {**state, "acc": True}, W, acc, 0)(None, (h,))[0].float()
    t = slice(p, p + nt - 1)
    assert float(acc["num"][0]) == pytest.approx(float(((h32 - out)[0, t] @ W.T).pow(2).sum()), rel=1e-6)
    assert float(acc["den"][0]) == pytest.approx(float((h32[0, t] @ W.T).pow(2).sum()), rel=1e-6)


# ---------------- writers ----------------

ARMS = ["none", "none_causal", "band", "em_s0", "ident_zero", "band_dup", "topenergy32", "haar_s0",
        "ident_mean", "band_mean", "topsigma32_mean", "haar_mean_s0", "rt_s0"]


def _scores(arm, windows, f_shift):
    """Synthetic per-window NLL and per-position arrays. Windows >= 98 carry f_shift, so any number that
    reads them changes between two runs that differ only in f_shift."""
    k = ARMS.index(arm)
    out = {}
    for w in windows:
        rng = np.random.default_rng(1000 * k + w)
        tgt = np.arange(511) % 7
        top = np.where(rng.random(511) < 0.4, tgt, tgt + 1)
        shift = f_shift if w >= rn.F0 else 0.0
        out[w] = {"nll": 1500.0 + 3.0 * k + 0.01 * w + shift + (0 if k < 2 else rng.random()),
                  "ntok": 511, "lp": np.log(rng.uniform(0.01, 1.0, 511)) - shift,
                  "top_id": top, "top_lp": np.log(rng.uniform(0.3, 1.0, 511))}
    return out


def _run_writers(out, f_shift):
    sp = rn.splits(196, 32)
    sink = rn.Sink(out, "discovery", now=lambda: T0)
    rec = rn.Recorder(sink, sp, ARMS)
    targets = {w: np.arange(511) % 7 for w in range(196)}
    rec.stage("corpus")
    sink.json("sealed/corpus_f.json", {"window_text_sha256": "f" * 64, "trimmed": [101]})
    for arm in ARMS:
        sc = _scores(arm, sp["R"] if arm == "none_causal" else range(196), f_shift)
        sink.event("arm", arm=arm)
        rec.nll(arm, "zero", sc)
        sel, Y = rec.select(sc)

        def payload(s):                    # stands in for the N1 sample records: index and numbers
            if s is None:
                return None
            wins = [{"index": s[r], "role": r, "Y": Y[s[r]], "nll_sum_arm": sc[s[r]]["nll"],
                     "logp_arm": sc[s[r]]["lp"][:5]} for r in ("max", "min", "common")]
            ex = rn.sample_examples([s["common"], s["max"], s["min"]], targets, rec.none, sc,
                                    rn.N_PREFIX, str)
            return {"arm": arm, "windows": wins, "examples": ex}
        rec.write_samples(arm, payload(sel["open"]), payload(sel["sealed"]))
        rec.done(arm)
    sink.json("metrics.json", rn.metrics_doc(rec, {"G-PRE1": rn.pre1_gate(
        rec.summary["none"][rn.wkey("ppl", sp["R"])], sp["R"])}, {"smoke": False}))


def _open_files(root):
    return sorted(p.relative_to(root) for p in root.rglob("*")
                  if p.is_file() and p.relative_to(root).parts[0] != "sealed")


def _walk(obj, rel):
    if isinstance(obj, dict):
        for k, v in obj.items():
            for m in rn.WKEY.finditer(str(k)):
                assert int(m.group(2)) < rn.F0, (rel, k)
            if k in ("window", "windows", "index"):
                assert all(w < rn.F0 for w in (v if isinstance(v, list) else [v]) if isinstance(w, int)), (rel, k)
            _walk(v, rel)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, rel)


def test_no_confirm_stat_in_job_outputs(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    _run_writers(a, 0.0)
    log_a = capsys.readouterr().out
    _run_writers(b, 1000.0)
    log_b = capsys.readouterr().out
    # nothing outside sealed/ depends on windows >= 98: same files, same bytes, same log
    assert _open_files(a) == _open_files(b)
    for rel in _open_files(a):
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    assert log_a == log_b and all(int(m.group(2)) < rn.F0 for m in rn.WKEY.finditer(log_a))
    # no key, window field or sample index outside sealed/ names a window >= 98
    for rel in _open_files(a):
        text = (a / rel).read_text()
        docs = [json.loads(x) for x in text.splitlines()] if rel.suffix == ".jsonl" else [json.loads(text)]
        for d in docs:
            _walk(d, rel)
    # the sealed side holds windows 98-195 for every arm scored on them, and only those
    rows = [json.loads(x) for x in (a / "sealed/window_nll_confirm.jsonl").read_text().splitlines()]
    assert [r["arm"] for r in rows] == [x for x in ARMS if x != "none_causal"]
    assert all(r["windows"] == list(range(98, 196)) for r in rows)
    rd = [json.loads(x) for x in (a / "window_nll_rd.jsonl").read_text().splitlines()]
    assert [r["arm"] for r in rd] == ARMS and all(r["windows"] == list(range(98)) for r in rd)
    assert (a / "sealed/samples/band.json").exists() and not (a / "sealed/samples/none_causal.json").exists()
    sealed = json.loads((a / "sealed/samples/band.json").read_text())
    assert {w["index"] for w in sealed["windows"]} <= set(range(98, 196))
    assert (a / "sealed/window_nll_confirm.jsonl").read_bytes() != (b / "sealed/window_nll_confirm.jsonl").read_bytes()
    # the detectors fire on a leak: the write guard, and the two-run comparison
    sink = rn.Sink(a, "discovery", now=lambda: T0)
    for leak in ({"ppl_w0_195": 1.0}, {"windows": [97, 98]}, {"x": {"index": 150}}):
        with pytest.raises(AssertionError):
            sink.json("metrics.json", leak)
    leaky = lambda f: sum(s["nll"] for s in _scores("band", range(196), f).values())
    assert leaky(0.0) != leaky(1000.0)


def test_event_markers_in_order(tmp_path):
    sink = rn.Sink(tmp_path, "smoke", now=lambda: T0)
    sink.event("start", budget_s=2400)
    for st in ("model_load", "model_loaded", "probes", "forced_mask_selftest", "forced_mask_selftest_done"):
        sink.event(st)
    sink.event("arm", arm="none")
    rn.Sink(tmp_path, "smoke", now=lambda: T0).event("arm", arm="band")       # append-only
    rows = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in rows] == ["start", "model_load", "model_loaded", "probes",
                                          "forced_mask_selftest", "forced_mask_selftest_done", "arm", "arm"]
    assert rows[0] == {"stage": "start", "utc": T0, "budget_s": 2400}
    # the job itself emits them in this order, every arm after the self-test
    src = inspect.getsource(rn.main)
    at = [src.index(s) for s in ('sink.event("start"', 'sink.event("model_load")',
                                 'sink.event("model_loaded")', 'sink.event("forced_mask_selftest")',
                                 'sink.event("forced_mask_selftest_done")', 'sink.event("arm"')]
    assert at == sorted(at)
    assert src.index('_load_full_pg1(') > at[1] and src.index('_load_full_pg1(') < at[2]


def test_progress_rewritten_per_arm(tmp_path):
    sp = rn.splits(6, 4)
    rec = rn.Recorder(rn.Sink(tmp_path, "smoke", now=lambda: T0), sp, ["none", "band", "em_s0"])
    for k, arm in enumerate(["none", "band", "em_s0"], start=1):
        rec.nll(arm, "zero", {w: {"nll": 100.0 + k + w, "ntok": 511} for w in range(6)})
        rec.done(arm)
        p = json.loads((tmp_path / "progress.json").read_text())      # one document, replaced
        assert (p["arm"], p["n_done"], p["arms_done"]) == (arm, k, ["none", "band", "em_s0"][:k])
    assert not list(tmp_path.glob("*.tmp"))


def test_sample_writer_right_and_wrong_examples():
    targets = {4: np.array([5, 6, 7, 8]), 5: np.array([1, 2, 3, 4])}

    def sc(top):
        return {w: {"top_id": np.array(t), "lp": np.log(np.full(4, 0.25)), "top_lp": np.log(np.full(4, 0.5))}
                for w, t in top.items()}
    none = sc({4: [9, 6, 9, 9], 5: [1, 0, 0, 0]})
    arm = sc({4: [0, 0, 0, 0], 5: [0, 0, 3, 0]})
    ex = rn.sample_examples([4, 5], targets, none, arm, 257, lambda i: f"t{i}")
    r, w = ex["none"]["right"], ex["none"]["wrong"]
    assert (r["window"], r["scored_index"], r["position"], r["target"], r["right_none"]) == (4, 1, 258, "t6", True)
    assert (w["window"], w["scored_index"], w["target"], w["top1_none"], w["right_none"]) == (4, 0, "t5", "t9", False)
    ar = ex["arm"]["right"]
    assert (ar["window"], ar["scored_index"], ar["target"], ar["right_arm"], ar["right_none"]) == (5, 2, "t3", True, False)
    assert ex["arm"]["wrong"]["window"] == 4 and ex["arm"]["wrong"]["scored_index"] == 0
    assert ar["logp_target_arm"] == pytest.approx(np.log(0.25)) and ar["p_top1_none"] == pytest.approx(0.5)
    assert rn.sample_examples([4], targets, none, sc({4: [0, 0, 0, 0]}), 257, str)["arm"]["right"] is None
    with pytest.raises(AssertionError):                   # the unablated model must show both
        rn.sample_examples([4], targets, sc({4: [0, 0, 0, 0]}), arm, 257, str)


# ---------------- flags, roster, gates ----------------

def test_smoke_sets_windows_and_draws():
    a = rn.parse_args(["--out", "x", "--smoke"])
    assert (a.n_windows, a.n_construct) == (6, 4)
    sp = rn.splits(a.n_windows, a.n_construct)
    assert sp["R"] == list(range(6)) and sp["C"] == [0, 1, 2, 3] and sp["F"] == []
    names = [x[0] for x in rn.roster(a)]
    count = lambda pat: sum(bool(re.fullmatch(pat, n)) for n in names)
    assert {"em": count(r"em_s\d+"), "spec": count(r"spec_s\d+"), "haar": count(r"haar_s\d+"),
            "rt": count(r"rt_s\d+"), "emt": count(r"emt_s\d+"), "rtall": count(r"rtall_s\d+"),
            "rthalf": count(r"rthalf_s\d+"), "rt2x": count(r"rt2x_s\d+"),
            "rt_mean": count(r"rt_mean_s\d+"), "spec_mean": count(r"spec_mean_s\d+"),
            "haar_mean": count(r"haar_mean_s\d+"), "em_zt": count(r"em_zt_s\d+"),
            "rt_zt": count(r"rt_zt_s\d+")} == {
        "em": 4, "spec": 4, "haar": 4, "rt": 2, "emt": 2, "rtall": 1, "rthalf": 1, "rt2x": 1,
        "rt_mean": 1, "spec_mean": 1, "haar_mean": 1, "em_zt": 1, "rt_zt": 1}
    singles = {"ident_zero", "band", "band_dup", "topenergy32", "topsigma32", "bottomsigma32", "anti32",
               "band_zt", "ident_mean", "band_mean", "topenergy32_mean", "topsigma32_mean"}
    assert singles <= set(names) and len(names) == len(set(names)) == 40
    full = rn.roster(rn.parse_args(["--out", "x"]))
    assert len(full) == 214 and full[0][:2] == ("band", "zero")
    assert [x[0] for x in full if x[3] == "pre"][1:] == [
        "em_s0", "em_s1", "em_s2", "spec_s0", "spec_s1", "spec_s2", "topenergy32", "topsigma32",
        "bottomsigma32", "anti32", "haar_s0", "haar_s1", "haar_s2"]
    top = [x[0] for x in rn.roster(rn.parse_args(["--out", "x", "--topup-families", "em,rt",
                                                   "--slot-offset", "40"]))]
    assert len(top) == 65 and "em_mean_s59" in top and "rt_s40" in top and "emt_s40" not in top


def test_budget_from_parent_cmdline():
    raw = b"timeout\x00--signal=KILL\x002400s\x00/opt/pg/venv/bin/python\x00-m\x00" \
          b"infra.aws_pg.jobs.realizednull_pg1\x00--smoke\x00--out\x00/work/out\x00"
    assert rn.budget_s_from_cmdline(raw) == 2400
    with pytest.raises(AssertionError):
        rn.budget_s_from_cmdline(b"bash\x00run_job.sh\x00")


def test_preflight_bands_match_spec():
    R = list(range(98))
    want = {"band": (0.149161, 0.155250), "em_s0": (0.444819, 0.462975), "em_s1": (0.321908, 0.335048),
            "em_s2": (0.532018, 0.553733), "spec_s0": (0.435909, 0.453702), "spec_s1": (0.263437, 0.274189),
            "spec_s2": (0.390815, 0.406767), "topenergy32": (6.076418, 6.324435),
            "topsigma32": (4.015479, 4.179377), "anti32": (3.997623, 4.160791)}
    summary = {arm: {"dnll_w0_97": (lo + hi) / 2} for arm, (lo, hi) in want.items()}
    g = rn.pre_gate(summary, list(want), R)
    for arm, band in want.items():
        assert g["arms"][arm]["band"] == pytest.approx(list(band), abs=1e-6)
    assert g["pass"]
    summary["band"]["dnll_w0_97"] = 0.1560
    assert not rn.pre_gate(summary, ["band"], R)["pass"]
    assert rn.pre_gate(summary, ["em_s0"], R)["pass"]
    assert rn.pre1_gate(22.03, R)["pass"]
    for bad in (36.8, 22.08, 21.98):                      # 36.8: the sdpa failure mode
        assert not rn.pre1_gate(bad, R)["pass"]
