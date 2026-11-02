"""REALIZEDNULL session 2: tests for the Qwen2.5-14B cell (N7), its manifest (N8) and the corpus job's pure parts (N9).

Tiny tensors and a toy text-only model; no model weights, no S3, no GPU. The integration tests at the end call every
`# N1:` call site of N7, and the N1 calls N7 makes through N3's helpers, on inputs built by N7's own functions from
Gram and verification passes over the toy, as infra/aws_pg/jobs/test_realizednull_pg1.py does for N3.
Run: python3 -m pytest infra/vast/cells/test_realizednull_q14.py -q
"""
import inspect
import io
import json
import pathlib
import re
import shutil
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from infra.aws_pg.jobs import realizednull_pg1 as P
from infra.aws_pg.jobs import realizednull_q14_corpus as N9
from infra.pg import gutenberg_core as G
from infra.pg import realizednull_core as R
from infra.vast.cells import realizednull_q14 as Q

ROOT = pathlib.Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "studies/lineage/paligemma1-pi0/research"
T0 = "2026-11-02T00:00:00Z"


# ---------------- manifest (N8) ----------------

def test_manifest_matches_registered_fields():
    """§9.2 N8: image shackleton:v1-14b, disk 70, the gpu_query, cells q14_smoke then q14_full, watch {90, 4}, in
    gb3_am1b_harden.json's shape; baked weights; results land at results/mdl/mendeleev_realizednull_q14 (§9.6 step 7);
    the cells parse to the smoke's windows 0-5 and the full run's C = 0-63 (§0.4 P7)."""
    m = json.loads((ROOT / "infra/vast/manifests/realizednull_q14.json").read_text())
    gb3 = json.loads((ROOT / "infra/vast/manifests/gb3_am1b_harden.json").read_text())
    assert list(m) == list(gb3)
    assert m["image"] == gb3["image"] == "769063704696.dkr.ecr.us-east-1.amazonaws.com/shackleton:v1-14b"
    assert m["disk"] == 70 and m["gpu_query"] == gb3["gpu_query"] == \
        "gpu_ram>=48 num_gpus=1 cuda_vers>=12.8 compute_cap>=800"
    assert m["watch"] == {"load_backstop_min": 90, "max_billed_h": 4}
    assert (m["expected_gpu"], m["bound"]) == (gb3["expected_gpu"], gb3["bound"]) and "weights_mode" not in m
    assert [c["id"] for c in m["cells"]] == ["q14_smoke", "q14_full"]
    for c in m["cells"]:
        assert c["module"] == "infra.vast.cells.realizednull_q14" and c["model_dir"] == gb3["cells"][0]["model_dir"]
        assert (ROOT / (c["module"].replace(".", "/") + ".py")).exists()        # preflight.sh T1's check
    program = json.loads((ROOT / "infra/vast/program.json").read_text())
    assert f"{program['s3_results']}/{program['program']}_{m['rental']}" == \
        "s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14"
    smoke, full = (Q.cell_args(c) for c in m["cells"])
    assert (smoke["smoke"], smoke["n_windows"], smoke["n_construct"]) == (True, 6, 4)
    assert (full["smoke"], full["n_windows"], full["n_construct"]) == (False, 196, 64)
    assert P.splits(196, 64)["D"] == list(range(64, 98))
    for bad in ({"n_construct": 98}, {"n_windows": 98}, {"smoke": 1}):
        with pytest.raises((AssertionError, KeyError)):
            Q.cell_args({**m["cells"][1], **bad})


# ---------------- roster, slots, batches ----------------

def test_roster_is_session_one_minus_rtall_and_k1_plus_topenergy128():
    full = Q.roster(Q.cell_args({"smoke": False, "n_windows": 196, "n_construct": 64, "model_dir": "m"}))
    names = [x[0] for x in full]
    assert len(names) == len(set(names)) == 210            # session 1's 214, minus RT_all's 5, plus topenergy128
    assert [x[0] for x in full if x[3] == "pre"] == list(Q.PRE) and full[0][:3] == ("band", "zero", "band")
    count = lambda pat: sum(bool(re.fullmatch(pat, n)) for n in names)
    assert {f: count(rf"{f}_s\d+") for f in ("em", "spec", "haar", "rt", "rthalf", "rt2x", "emt", "rtall", "em_zt",
                                             "rt_zt", "em_mean", "rt_mean", "spec_mean", "haar_mean")} == {
        "em": 40, "spec": 5, "haar": 5, "rt": 40, "rthalf": 3, "rt2x": 3, "emt": 40, "rtall": 0, "em_zt": 5,
        "rt_zt": 5, "em_mean": 40, "rt_mean": 5, "spec_mean": 3, "haar_mean": 3}
    ops = {n: op for n, op, _, _ in full}
    assert ops["band_zt"] == ops["em_zt_s0"] == ops["rt_zt_s4"] == "zero_text" and ops["em_mean_s39"] == "mean"
    assert {"none_causal", "none_bidir", "none_prefixlm"}.isdisjoint(names)
    smoke = Q.roster(Q.cell_args({"smoke": True, "n_windows": 6, "n_construct": 4, "model_dir": "m"}))
    assert len(smoke) == 45 and {f"em_s{s}" for s in range(6)} <= {x[0] for x in smoke}


def test_two_arm_phases_cover_the_roster_once():
    """run() scores the arms whose bases exist without the constructions first (phase A, while construct_all runs)
    and the RT-family and EM_T arms after (phase B, while arm_stats runs): each arm once, roster order in a phase."""
    full = Q.roster(Q.cell_args({"smoke": False, "n_windows": 196, "n_construct": 64, "model_dir": "m"}))
    rest = [x for x in full if x[3] == "rest"]
    a = [x[0] for x in rest if not Q.needs_construction(x[2])]
    b = [x[0] for x in rest if Q.needs_construction(x[2])]
    assert sorted(a + b) == sorted(x[0] for x in rest) and not set(a) & set(b)
    assert len(b) == 40 + 3 + 3 + 40 + 5 + 5 and {"rt_zt_s0", "rt_mean_s4", "emt_s39", "rthalf_s2"} <= set(b)
    assert {"em_s0", "em_mean_s39", "spec_mean_s2", "haar_s4", "band_zt", "topsigma32_mean", "ident_mean"} <= set(a)
    assert not any(Q.needs_construction(x) for x in ("topsigma32", "bottomsigma32", "topenergy32", "ident", "band"))


def test_batches_follow_gb3_and_never_mix_open_and_sealed_windows():
    b = Q.batches(range(196))
    assert b[:2] == [[0, 1, 2, 3], [4, 5, 6, 7]] and [96, 97] in b and [98, 99, 100, 101] in b
    assert all(max(x) < Q.F0 or min(x) >= Q.F0 for x in b) and sum(b, []) == list(range(196))
    assert Q.batches(range(98)) == [list(range(i, min(i + 4, 98))) for i in range(0, 98, 4)]   # GB-3's corpus[:98]
    assert Q.batches(range(64, 98))[0] == [64, 65, 66, 67]


# ---------------- hooks ----------------

def test_ablation_hook_identity_x_rows_mean_classes_and_realized_change():
    B_, S, n = 3, 7, 6
    torch.manual_seed(2)
    h = torch.randn(B_, S, n).to(torch.bfloat16)
    h32 = h.float()
    mu = torch.stack([h32[:, 0].mean(0), h32[:, 1:].mean((0, 1))])
    for op in ("zero", "zero_text", "mean"):                          # k = 0 is the identity, bitwise
        assert torch.equal(Q.ablation_hook(torch.zeros(n, 0), op, mu, {})(None, (h,))[0], h)
    U = torch.linalg.qr(torch.randn(n, 2))[0]
    zt = Q.ablation_hook(U, "zero_text", mu, {})(None, (h,))[0]
    assert torch.equal(zt[:, 0], h[:, 0]) and float((zt[:, 1:].float() @ U).abs().max()) < 0.05
    one = h.clone()
    one[:, 0] = mu[0].to(torch.bfloat16)                              # position 0 at its class mean: unchanged
    mean = Q.ablation_hook(U, "mean", mu.to(torch.bfloat16).float(), {})(None, (one,))[0]
    assert torch.equal(mean[:, 0], one[:, 0])
    W = torch.randn(n, n)
    acc = {"num": [0.0], "den": [0.0]}
    rows = torch.tensor([True, False, True])
    out = Q.ablation_hook(U, "zero", None, {"acc_rows": rows}, W, acc, 0)(None, (h,))[0].float()
    assert float(acc["num"][0]) == pytest.approx(float(((h32 - out)[rows] @ W.T).pow(2).sum()), rel=1e-6)
    assert float(acc["den"][0]) == pytest.approx(float((h32[rows] @ W.T).pow(2).sum()), rel=1e-6)
    acc0 = {"num": [0.0], "den": [0.0]}
    Q.ablation_hook(U, "zero", None, {"acc_rows": torch.zeros(3, dtype=torch.bool)}, W, acc0, 0)(None, (h,))
    assert acc0 == {"num": [0.0], "den": [0.0]}


# ---------------- writers: sealed routing ----------------

class _Tok:
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"t{int(i)}" for i in ids)

    def convert_ids_to_tokens(self, ids):
        return f"t{int(ids)}" if np.ndim(ids) == 0 else [f"t{int(i)}" for i in ids]


CORPUS = (np.arange(196 * 512, dtype=np.int64).reshape(196, 512) * 7) % 1000
ARMS = ["none", "band", "anti32", "haar_s0", "em_s3", "em_s4", "em_s5", "topenergy128", "ident_zero", "rt_s0",
        "band_mean"]


def _scores(arm, windows, f_shift):
    """Synthetic per-window NLL and per-position arrays. Windows >= 98 carry f_shift, so any number that reads them
    changes between two runs that differ only in f_shift."""
    k = ARMS.index(arm)
    out = {}
    for w in windows:
        rng = np.random.default_rng(1000 * k + w)
        tgt = CORPUS[w][1:]
        shift = f_shift if w >= Q.F0 else 0.0
        out[w] = {"nll": 1500.0 + 3.0 * k + 0.01 * w + shift + (0 if k < 1 else rng.random()), "ntok": 511,
                  "lp": np.log(rng.uniform(0.01, 1.0, 511)) - shift,
                  "top_id": np.where(rng.random(511) < 0.4, tgt, tgt + 1),
                  "top_lp": np.log(rng.uniform(0.3, 1.0, 511))}
    return out


def _run_writers(out, f_shift):
    """N7's per-arm writes for a full cell's windows, then G14-PRE's record, arm_stats.json and metrics.json."""
    sp = P.splits(196, 64)
    sink = P.Sink(out, "discovery", now=lambda: T0)
    rec = P.Recorder(sink, sp, ARMS)
    sink.json("sealed/corpus_f.json", {"array_sha256": Q.array_sha256(CORPUS[98:])})
    ast = {P.wkey("under_ablation", sp["D"]): {}, "per_basis": None}
    for arm in ARMS:
        sc = _scores(arm, sp["R"] if arm in Q.R_ONLY else range(196), f_shift)
        sink.event("arm", arm=arm)
        Q.record_arm(rec, arm, "zero", sc, {"arm": arm}, CORPUS, _Tok())
        ast[P.wkey("under_ablation", sp["D"])][arm] = {"N": np.ones(3), "den": np.ones(3), "ratio": np.ones(3)}
        sink.json("arm_stats.json", ast)
    R_w = sp["R"]
    ref = {"ppl": {g: 6.0 for g in Q.G14_ARMS.values()}, "dnll_core32": 0.024, "E_over_C": 5.5, "source": "test"}
    run_ppl = {a: rec.summary[a][P.wkey("ppl", R_w)] if a in rec.summary else 6.0 for a in Q.G14_ARMS}
    g = Q.g14pre_gate(run_ppl, rec.summary["band"][P.wkey("dnll", R_w)], Q.run_e_over_c(rec.nll_open, R_w), ref, R_w)
    sink.json("g14pre.json", g)
    sink.json("metrics.json", Q.metrics_doc(rec, {"G14-PRE": g}, {"smoke": False, "stopped": None}, {"mask": "native"}))


def _open_files(root):
    return sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file() and p.relative_to(root).parts[0] != "sealed")


def test_writers_route_windows_from_98_only_into_sealed(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    _run_writers(a, 0.0)
    log_a = capsys.readouterr().out
    _run_writers(b, 1000.0)
    log_b = capsys.readouterr().out
    assert _open_files(a) == _open_files(b) and (a / "samples/discovery/band.json").exists()
    for rel in _open_files(a):                       # nothing outside sealed/ depends on windows >= 98
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    assert log_a == log_b and all(int(m.group(2)) < Q.F0 for m in P.WKEY.finditer(log_a))
    rows = [json.loads(x) for x in (a / "sealed/window_nll_confirm.jsonl").read_text().splitlines()]
    assert [r["arm"] for r in rows] == [x for x in ARMS if x not in Q.R_ONLY]
    assert all(r["windows"] == list(range(98, 196)) for r in rows)
    rd = [json.loads(x) for x in (a / "window_nll_rd.jsonl").read_text().splitlines()]
    assert [r["arm"] for r in rd] == ARMS and all(r["windows"] == list(range(98)) for r in rd)
    sealed = json.loads((a / "sealed/samples/band.json").read_text())
    assert {w["index"] for w in sealed["windows"]} <= set(range(98, 196))
    assert {w["index"] for w in json.loads((a / "samples/discovery/band.json").read_text())["windows"]} <= \
        set(range(64, 98))
    assert not (a / "sealed/samples/topenergy128.json").exists()
    assert (a / "sealed/window_nll_confirm.jsonl").read_bytes() != (b / "sealed/window_nll_confirm.jsonl").read_bytes()
    sink = P.Sink(a, "discovery", now=lambda: T0)        # the write guard fires on a leak
    for leak in ({"ppl_w0_195": 1.0}, {"windows": [97, 98]}, {"x": {"index": 150}}):
        with pytest.raises(AssertionError):
            sink.json("metrics.json", leak)


# ---------------- G14-PRE ----------------

def test_g14pre_constants_are_gb3s_banked_numbers():
    v = json.loads((RESEARCH / "gutenberg_gb3_verdict.json").read_text())
    assert Q.GB3_DNLL_CORE == v["dnll"]["core32"][0] and Q.GB3_E_OVER_C == v["E_over_C"][0]
    assert Q.G14_TOL == v["reproduction_gate"]["tol"] == 1e-3
    assert sorted(Q.G14_ARMS.values()) == v["reproduction_gate"]["checked"]
    assert list(Q.GB3_EM.values()) == v["fresh_draw_arms"]["ematch"] and v["n_windows"] == Q.F0
    assert list(Q.GB3_SPEC.values()) == v["fresh_draw_arms"]["spec"]


def _gb3_wnll(n=98, seed=3):
    """GB-3-shaped per-window NLL (v1abl_window_nll.json) with arm-dependent costs."""
    rng = np.random.default_rng(seed)
    base = 1500 + rng.random(n)
    cost = {"none": 0.0, "core32": 12.0, **{a: 66.0 + 4 * i for i, a in enumerate(Q.GB3_EM.values())},
            **{a: 60.0 for a in Q.GB3_SPEC.values()},
            **{g: 5.0 for g in Q.G14_ARMS.values() if g not in ("none", "core32")}}
    pw = {a: {"nll": (base + c * (1 + 0.1 * rng.random(n))).tolist(), "ntok": [511] * n} for a, c in cost.items()}
    return {"per_window": pw, "n_abl_windows": 98}


def test_g14pre_references_follow_gb3s_own_aggregation():
    """On fewer windows (the smoke), the references are gutenberg_core.build_gb3_metrics' dnll.core32[0] and
    E_over_C[0] on the same windows, and ppl over them; on windows 0-97 a per-window file that does not reproduce
    GB-3's banked numbers is refused."""
    wn = _gb3_wnll()
    R_w = list(range(6))
    sub = {a: {"nll": v["nll"][:6], "ntok": v["ntok"][:6]} for a, v in wn["per_window"].items()}
    gb3 = G.build_gb3_metrics(sub, None, {}, n_boot=10)
    ref = Q.g14pre_references(R_w, None, wn)
    assert ref["dnll_core32"] == pytest.approx(gb3["dnll"]["core32"][0], rel=1e-12)
    assert ref["E_over_C"] == pytest.approx(gb3["E_over_C"][0], rel=1e-12)
    assert ref["ppl"]["none"] == pytest.approx(np.exp(sum(sub["none"]["nll"]) / (6 * 511)))
    nll_open = {ours: dict(enumerate(sub[g]["nll"])) for ours, g in
                [("none", "none"), ("band", "core32")] + [(f"em_s{s}", g) for s, g in Q.GB3_EM.items()]}
    assert Q.run_e_over_c(nll_open, R_w) == pytest.approx(gb3["E_over_C"][0], rel=1e-12)
    rows = {"arms": [{"arm": g, "ppl": 6.0} for g in Q.G14_ARMS.values()], "n_abl_windows": 98}
    with pytest.raises(AssertionError, match="banked"):
        Q.g14pre_references(list(range(98)), rows, wn)


def test_g14pre_fails_on_a_planted_wrong_number():
    R_w = list(range(98))
    ref = {"ppl": {g: 6.0 + i for i, g in enumerate(Q.G14_ARMS.values())}, "dnll_core32": Q.GB3_DNLL_CORE,
           "E_over_C": Q.GB3_E_OVER_C, "source": "test"}
    ppl = {a: ref["ppl"][g] for a, g in Q.G14_ARMS.items()}
    ok = Q.g14pre_gate(ppl, Q.GB3_DNLL_CORE, Q.GB3_E_OVER_C, ref, R_w)
    assert ok["pass"] and ok["band_dnll"]["tol"] == 0.002 and "ppl_w0_97" in ok["rows"]["band"]
    bad = Q.g14pre_gate({**ppl, "topsigma32": ppl["topsigma32"] * 1.0015}, Q.GB3_DNLL_CORE, Q.GB3_E_OVER_C, ref, R_w)
    assert not bad["pass"] and [a for a, r in bad["rows"].items() if not r["pass"]] == ["topsigma32"]
    assert Q.g14pre_gate({**ppl, "none": ppl["none"] * 1.0009}, Q.GB3_DNLL_CORE, Q.GB3_E_OVER_C, ref, R_w)["pass"]
    assert not Q.g14pre_gate(ppl, Q.GB3_DNLL_CORE + 0.0021, Q.GB3_E_OVER_C, ref, R_w)["pass"]
    assert Q.g14pre_gate(ppl, Q.GB3_DNLL_CORE - 0.0019, Q.GB3_E_OVER_C, ref, R_w)["pass"]
    assert not Q.g14pre_gate(ppl, Q.GB3_DNLL_CORE, Q.GB3_E_OVER_C * 1.06, ref, R_w)["pass"]
    assert Q.g14pre_gate(ppl, Q.GB3_DNLL_CORE, Q.GB3_E_OVER_C * 0.96, ref, R_w)["pass"]


# ---------------- inputs, corpus, provenance, host ----------------

def test_input_table_covers_every_key_the_cell_reads():
    t = Q.input_table()
    banks = {Q.BANK.format(L=L, bank=b) for L in range(Q.N_LAYERS) for b in ("core", "anti")}
    assert set(t) == banks | {Q.TOPE, Q.V1A_ROWS, Q.GB3_BANKS, Q.GB3_WNLL}
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in t.values()) and len(set(t.values())) == len(t)
    assert Q.INPUTS == "s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs"


def test_fetch_reads_the_mirror_and_refuses_a_wrong_hash(tmp_path, monkeypatch):
    """fetch_inputs copies exactly INPUTS/<original key> for every input and the corpus, and verify_inputs fails on a
    file whose sha256 differs from the one recorded at the original prefix."""
    mirror = tmp_path / "mirror"
    table = {}
    for k, rel in enumerate([Q.BANK.format(L=0, bank="core"), Q.BANK.format(L=0, bank="anti"), Q.TOPE, Q.V1A_ROWS,
                             Q.GB3_BANKS, Q.GB3_WNLL, Q.CORPUS, Q.CORPUS_META]):
        (mirror / rel).parent.mkdir(parents=True, exist_ok=True)
        (mirror / rel).write_bytes(f"input {k}".encode())
        if rel not in (Q.CORPUS, Q.CORPUS_META):
            table[rel] = P.sha256_file(mirror / rel)
    seen = []

    def fake_run(cmd, check):
        assert cmd[:3] == ["aws", "s3", "cp"] and check
        args = [x for x in cmd[3:] if not x.startswith("--")]
        src, dst = args
        assert src.startswith(Q.INPUTS + "/")
        seen.append(src[len(Q.INPUTS) + 1:])
        s = mirror / src[len(Q.INPUTS) + 1:]
        shutil.copytree(s, dst) if "--recursive" in cmd else (
            pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True), shutil.copy(s, dst))
    monkeypatch.setattr(Q.subprocess, "run", fake_run)
    monkeypatch.setattr(Q, "input_table", lambda: table)
    got = Q.fetch_inputs(tmp_path / "in")
    assert got == table and seen == [Q.BANKS_DIR + "/", Q.TOPE, Q.V1A_ROWS, Q.GB3_BANKS, Q.GB3_WNLL, Q.CORPUS,
                                     Q.CORPUS_META]
    (tmp_path / "in" / Q.TOPE).write_bytes(b"a partial copy")
    with pytest.raises(AssertionError, match="stale or partial"):
        Q.verify_inputs(tmp_path / "in", table)


def test_corpus_check_and_the_corpus_writer(tmp_path):
    """N9: windows_from_ids is prepare_corpus.py's no-BOS cut, the writer writes (196, 512) int64 with its file hash,
    windows 0-97 must hash to GB-3's baked corpus; N7's check_corpus refuses a planted mismatch."""
    ids = np.random.default_rng(0).integers(0, 152064, 196 * 512 + 77)
    w = N9.windows_from_ids(ids)
    assert w.shape == (196, 512) and w.dtype == np.int64 and np.array_equal(w.ravel(), ids[:196 * 512])
    with pytest.raises(AssertionError, match="too short"):
        N9.windows_from_ids(ids[:1000])
    doc = N9.write_corpus(w, tmp_path, {"tokenizer": "tok@rev", "dataset": "wikitext"})
    back = np.load(tmp_path / "corpus196.npy")
    assert back.shape == (196, 512) and back.dtype == np.int64 and np.array_equal(back, w)
    assert doc == json.loads((tmp_path / "corpus196.json").read_text())
    assert doc["file_sha256"] == P.sha256_file(tmp_path / "corpus196.npy") and doc["shape"] == [196, 512]
    assert doc["first98_array_sha256"] == Q.array_sha256(w[:98]) == N9.check_baked(w, Q.array_sha256(w[:98]))
    with pytest.raises(AssertionError):
        N9.check_baked(w)                                   # random ids are not GB-3's corpus
    with pytest.raises(AssertionError):
        N9.write_corpus(w[:98], tmp_path, {})
    meta = json.loads((tmp_path / "corpus196.json").read_text())
    rec = Q.check_corpus(back, meta, doc["file_sha256"], back[:98].copy())
    assert rec["first98_equal_to_baked"] and rec["file_sha256"] == doc["file_sha256"]
    planted = back[:98].copy()
    planted[50, 7] += 1
    for args in ((back, meta, "0" * 64, back[:98]), (back[:98], {**meta, "shape": [98, 512]}, doc["file_sha256"],
                                                     back[:98]), (back, meta, doc["file_sha256"], planted)):
        with pytest.raises(AssertionError):
            Q.check_corpus(*args)


def test_corpus_job_constants_and_order():
    """N9's tokenizer revision is the commit shackleton:v1-14b baked, its baked-corpus hash has the prefix the
    shackleton manifest records, and main() calls hf_setup() before it loads the tokenizer or the dataset."""
    man = json.loads((RESEARCH / "shackleton_manifest.json").read_text())
    assert N9.REVISION == man["models"]["Qwen/Qwen2.5-14B"]["sha"]
    assert N9.GB3_CORPUS98_SHA256.startswith(man["corpus"]["sha256_prefix"])
    assert man["corpus"]["revision"] == N9.WIKITEXT_REV
    src = inspect.getsource(N9.main)
    assert src.index("hf_setup()") < src.index("AutoTokenizer.from_pretrained") < src.index("load_dataset(")
    assert src.index("check_baked(") < src.index("write_corpus(")


def test_code_provenance_reads_the_shipped_commit(tmp_path):
    sha = "aa583c922d57bd36d2ac8160f032e54158db51bc"
    p = tmp_path / "c.tgz"
    with tarfile.open(p, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": sha}) as t:
        data = b"{}"
        info = tarfile.TarInfo("infra/vast/program.json")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    prov = Q.code_provenance(p)
    assert prov["commit_sha"] == sha and prov["program"] == "realizednull"
    assert prov["code_archive_sha256"] == P.sha256_file(p)
    q = tmp_path / "plain.tgz"
    with tarfile.open(q, "w:gz") as t:
        t.add(p, arcname="x")
    with pytest.raises(AssertionError, match="no commit id"):
        Q.code_provenance(q)


def test_host_ram_reads_the_smallest_limit(tmp_path):
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal:       65970000 kB\nMemFree:  1 kB\n")
    v2, v1 = tmp_path / "memory.max", tmp_path / "limit"
    v2.write_text("max\n")
    v1.write_text(str(40 * 2 ** 30) + "\n")
    assert Q.host_ram_gib(mi, (v2,)) == pytest.approx(65970000 / 2 ** 20)
    assert Q.host_ram_gib(mi, (v2, v1, tmp_path / "absent")) == pytest.approx(40.0)


def test_ematch_floor_is_k_over_5120():
    t = [0.005, 0.01, 0.02]
    assert Q.ematch_gate(t, [0.009, 0.0105, 0.02], 5120)["pass"]               # 0.005 < 32/5120: not checked
    g = Q.ematch_gate(t, [0.005, 0.0112, 0.02], 5120)
    assert not g["pass"] and g["failing_layers"] == [1] and g["floor_k_over_d"] == 32 / 5120


# ---------------- integration with N1: every N1 call N7 makes, on inputs N7 builds ----------------

N_TOY, V_TOY, S_TOY, NL_TOY, K_TOY = 16, 64, 24, 6, 2
KW_TOY = {"k": K_TOY, "n_grid": 8, "n_probe": 8, "tol_sum": 0.005, "tol_layer": 0.05, "heavy_frac": 0.01,
          "max_resample": 2000, "max_closing": 50, "max_redraws": 3}


class _Attn(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.q_proj = torch.nn.Linear(n, n, bias=True)                # Qwen2's q_proj has a bias
        self.k_proj, self.v_proj, self.o_proj = (torch.nn.Linear(n, n, bias=False) for _ in range(3))


class _Layer(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.self_attn = _Attn(n)


class _ToyLM(torch.nn.Module):
    """A text-only causal LM called as AutoModelForCausalLM is (input_ids only), its decoder layers at model.layers.
    Token id+1 gets +8 on the logits, so top-1 is right where the next token is the successor."""

    def __init__(self, causal=True):
        super().__init__()
        torch.manual_seed(0)
        self.causal = causal
        self.emb = torch.nn.Embedding(V_TOY, N_TOY)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(_Layer(N_TOY) for _ in range(NL_TOY))
        self.out = torch.nn.Linear(N_TOY, V_TOY, bias=False)

    def forward(self, input_ids):
        h = self.emb(input_ids)
        S = h.shape[1]
        add = torch.full((S, S), float("-inf")).triu(1) if self.causal else torch.zeros(S, S)
        for layer in self.model.layers:
            a = layer.self_attn
            w = torch.softmax(a.q_proj(h) @ a.k_proj(h).transpose(-1, -2) / N_TOY ** 0.5 + add, dim=-1)
            h = h + a.o_proj(w @ a.v_proj(h))
        succ = torch.nn.functional.one_hot((input_ids + 1) % V_TOY, V_TOY)
        return SimpleNamespace(logits=self.out(h) + 8.0 * succ)


def _toy_corpus():
    rng = np.random.default_rng(5)
    c = rng.integers(0, V_TOY - 10, (6, S_TOY))
    c[:, 8:14] = np.arange(30, 36)                         # a successor run: right top-1 predictions exist
    return c.astype(np.int64)


@pytest.fixture(scope="module")
def toy():
    """N7's pipeline on the toy, as run() orders it: Grams on C (0-3) and D (4-5), eigen_stage, class means, a k = 2
    band inside the top-6 eigenvectors, band targets, grids and two draws of every family, verification on C, and
    the per-layer arm_stats / G-GEN pass the daemon thread runs."""
    model = _ToyLM().eval()
    layers = model.model.layers
    corpus = _toy_corpus()
    fw = Q.Forward(model, layers, corpus, "cpu", V_TOY)
    C_, D_ = [0, 1, 2, 3], [4, 5]
    Gm, sums = Q.gram_pass(fw, C_, class_sums=True)
    GD, _ = Q.gram_pass(fw, D_, class_sums=False)
    SC = [g.clone().numpy() for g in Gm]
    W64 = [layer.self_attn.q_proj.weight.detach().double().numpy() for layer in layers]
    Ws32 = [layer.self_attn.q_proj.weight.detach().float() for layer in layers]
    V0 = [Q.eigen_layer(Gm[L], layers[L].self_attn.q_proj.weight)["V"] for L in range(NL_TOY)]
    rng = np.random.default_rng(7)
    band = [V0[L][:, :6] @ G.haar_frame(6, K_TOY, rng) for L in range(NL_TOY)]
    spill = pathlib.Path(__import__("tempfile").mkdtemp())
    tope32 = [np.arange(K_TOY) for _ in range(NL_TOY)]
    eg = Q.eigen_stage(Gm, [layer.self_attn.q_proj.weight for layer in layers], band, tope32, spill)   # as run()
    mu, counts = Q.class_means_q14(sums, S_TOY)
    fam_in = {"N_T": (eg["Mp"], eg["Sp"], eg["V"]), "E_T": ([np.eye(N_TOY)] * NL_TOY, eg["Sp"], eg["V"])}
    th_c, box_c = Q.start_thread("q14-construct", Q.construct_all, fam_in, band, {f: [0, 1] for f in Q.FAMS}, KW_TOY)
    built = Q.thread_result(th_c, box_c, wait=True)                   # as run(): a thread, then its result
    tgt, grids, cons, bases, names = (built[k] for k in ("tgt", "grids", "cons", "bases", "fam_draws"))
    assert built["t_grid"] > 0 and built["t_con_s"] > 0
    hookq = Q.verify_pass(fw, C_, P.verify_entries(band, bases, cons), Ws32)
    SD = [g.numpy() for g in GD]
    U_by_basis = {"band": band, **{n: [u.astype(np.float32) for u in U] for n, U in bases.items()}}
    gen_keys = {"band|N_T": ("band", "N_T"), "band|E_T": ("band", "E_T"),
                **{n: (n, P.FAMILIES[cons[n]["family_name"]]["q"]) for n in bases}}
    means = Q.stats_means(mu, counts, sums, S_TOY)
    V32 = [v.astype(np.float32) for v in eg["V"]]
    load = lambda L: (np.load(spill / f"sigmaC_L{L}.npy").astype(np.float64), SD[L].astype(np.float64),
                      V32[L].astype(np.float64), W64[L])
    th, box = Q.start_thread("q14-stats", Q.stats_all_layers, NL_TOY, load, U_by_basis, means, gen_keys)
    stats, gen = Q.assemble_stats(Q.thread_result(th, box, wait=True))
    shutil.rmtree(spill)
    return SimpleNamespace(model=model, layers=layers, corpus=corpus, fw=fw, C=C_, D=D_, SC=SC, SD=SD, sums=sums,
                           W64=W64, Ws32=Ws32, band=band, eg=eg, mu=mu, counts=counts, fam_in=fam_in, tgt=tgt,
                           grids=grids, cons=cons, bases=bases, names=names, hookq=hookq, U_by_basis=U_by_basis,
                           V32=V32, stats=stats, gen=gen, tope32=tope32)


def _capture(toy, L, windows):
    """Every q_proj input row at layer L over the windows, with its position."""
    H = []
    hk = toy.layers[L].self_attn.q_proj.register_forward_pre_hook(lambda _m, a: H.append(a[0].double().clone()))
    toy.fw.plain(windows, [])
    hk.remove()
    H = torch.cat([h.reshape(-1, N_TOY) for h in H]).numpy()
    return H, np.tile(np.arange(S_TOY), len(windows))


def test_eigen_layer_gives_n1_eigencoords_quantities(toy):
    """eigen_layer (fp32 eigh and products, the §2.2 path for d = 5120) against N1's eigencoords in fp64: V
    orthonormal, the same eigenvalues and denominator, and the same realized quantity N(U) for any basis, which is
    the number every construction and target reads."""
    rng = np.random.default_rng(1)
    for L in (0, 3):
        S64, M64 = toy.SC[L].astype(np.float64), toy.W64[L].T @ toy.W64[L]
        ref = R.eigencoords(S64, M64, S64)
        ec = {k: toy.eg[k][L] for k in ("V", "mu", "Mp", "Sp", "denom")}
        assert np.abs(ec["V"].T @ ec["V"] - np.eye(N_TOY)).max() < 1e-12
        assert ec["mu"] == pytest.approx(ref["mu"], rel=1e-4, abs=1e-5 * ref["mu"][0])
        assert ec["denom"] == pytest.approx(ref["denom"], rel=1e-10)
        U = np.linalg.qr(rng.standard_normal((N_TOY, K_TOY)))[0]
        for Mp, Mp_ref in ((ec["Mp"], ref["Mp"]), (np.eye(N_TOY), np.eye(N_TOY))):
            got = R.realized_quantity(ec["V"].T @ U, Mp, ec["Sp"])
            want = R.realized_quantity(ref["V"].T @ U, Mp_ref, ref["Sp"])
            assert got == pytest.approx(want, rel=1e-4)


def test_n1_class_means_and_arm_stats_call_sites(toy):
    """class_means on gram_pass' sums (two classes: position 0, positions 1-23 here), and arm_stats on one-layer
    lists, assembled over layers, equal to N1's arm_stats called once on every layer, and to direct sums over the
    hook's rows."""
    assert toy.mu[0].shape == (2, N_TOY) and toy.counts == {0: 4, "text": 4 * (S_TOY - 1)}
    L = 2
    H, pos = _capture(toy, L, toy.C)
    mu_true = np.stack([H[pos == 0].mean(0), H[pos > 0].mean(0)])
    assert np.allclose(toy.mu[L], mu_true, rtol=1e-4, atol=1e-5)
    S64 = [s.astype(np.float64) for s in toy.SC]
    SD64 = [s.astype(np.float64) for s in toy.SD]
    Ms = [W.T @ W for W in toy.W64]
    V = [v.astype(np.float64) for v in toy.V32]
    g = lambda S: {"all": S, "T": S, "V": V, "denom_all": [float((M * s).sum()) for M, s in zip(Ms, S)],
                   "denom_T": [float((M * s).sum()) for M, s in zip(Ms, S)]}
    meansC = {"mu": toy.mu, "counts": [np.array([4.0, 4.0 * (S_TOY - 1)])] * NL_TOY, "text": [1] * NL_TOY,
              "T_sum": [toy.sums["pos0"][L_] + toy.sums["rest"][L_] for L_ in range(NL_TOY)],
              "T_count": [4 * S_TOY] * NL_TOY}
    for b in ("band", sorted(toy.bases)[0]):
        wantC = R.arm_stats(toy.U_by_basis[b], g(S64), toy.W64, meansC)
        wantD = R.arm_stats(toy.U_by_basis[b], g(SD64), toy.W64, None)
        for got, want in ((toy.stats["C"][b], wantC), (toy.stats["D"][b], wantD)):
            assert set(got) == set(want)
            for k in want:
                assert np.allclose(got[k], want[k], rtol=1e-10, atol=0), (b, k)
    st = toy.stats["C"]["band"]
    U, W = toy.band[L], toy.W64[L]
    Hc = H - mu_true[(pos > 0).astype(int)]
    assert st["e_all_centered"][L] == pytest.approx(((Hc @ U) ** 2).sum() / (Hc ** 2).sum(), rel=1e-4)
    assert st["N_T"][L] == pytest.approx(((H @ U @ U.T @ W.T) ** 2).sum(), rel=1e-4)
    assert st["rho_T"][L] == pytest.approx(st["N_T"][L] / ((H @ W.T) ** 2).sum(), rel=1e-4)
    HD, _ = _capture(toy, L, toy.D)
    assert toy.stats["D"]["band"]["rho_all"][L] == pytest.approx(
        ((HD @ U @ U.T @ W.T) ** 2).sum() / ((HD @ W.T) ** 2).sum(), rel=1e-4)
    assert toy.eg["e_target"][L] == pytest.approx(((H @ U) ** 2).sum() / (H ** 2).sum(), rel=1e-4)
    assert toy.eg["tope_overlap"][L] == len(set(np.argsort(np.diag(toy.SC[L]))[::-1][:Q.K].tolist()) & {0, 1})


def test_n1_realized_quantity_reach_grid_construct_draw_call_sites(toy):
    """band_targets, quantity_grids and construct_family on eigen_stage's matrices: targets equal the hook-measured
    band quantity over every position, grids reproduce with seed 190_000 + L, base seeds are §3.2's, and a matched
    draw's basis reproduces its constructed N through verify_pass and passes G-MATCH (N1's rule)."""
    for q, t in toy.tgt.items():
        assert t.shape == (NL_TOY,) and np.all(t > 0)
        assert toy.hookq[f"band|{q}"] == pytest.approx(t, rel=1e-4)
    Mp, Sp, _ = toy.fam_in["N_T"]
    again = R.reach_grid(Mp[3], Sp[3], k=K_TOY, n_grid=8, n_probe=8, seed=R.GRID_SEED_BASE + 3)
    assert all(np.array_equal(again[k], toy.grids["N_T"][3][k]) for k in again)
    assert list(toy.names) == list(Q.FAMS) == ["rt", "rthalf", "rt2x", "emt"]           # §3.8: no RT_all
    assert all(names == [f"{fam}_s0", f"{fam}_s1"] for fam, names in toy.names.items())
    matched = []
    for fam, names in toy.names.items():
        assert [toy.cons[n]["base_seed"] for n in names] == [P.FAMILIES[fam]["seed"] + 1000 * s for s in (0, 1)]
        for n, r in zip(names, P.verify_rows(toy.hookq, names, fam)):
            assert (r is None) == (not toy.cons[n]["matched"])
            if r is not None:
                matched.append(n)
                assert r["N"] == pytest.approx(toy.cons[n]["N"], rel=1e-4)
                assert P.match_gate(r["N"], r["targets"], toy.C)["pass"] == R._match_ok(r)
    assert matched, "no draw matched in the toy: the verification path did not run"


def test_n1_gen_rows_equal_n3s_on_whole_layer_lists(toy):
    """G-GEN from the per-layer quantities the thread computes equals N3's gen_rows over whole-layer lists, and its
    pass agrees with N1's rule."""
    Ms = [W.T @ W for W in toy.W64]
    SD64 = [s.astype(np.float64) for s in toy.SD]
    opD = {"N_T": (Ms, SD64), "E_T": ([np.eye(N_TOY)] * NL_TOY, SD64)}
    bandD = {q: P.summed_quantity(toy.band, *opD[q]) for q in opD}
    bases32 = {n: toy.U_by_basis[n] for n in toy.bases}
    for fam, names in toy.names.items():
        got = Q.gen_rows(names, fam, toy.gen)
        want = P.gen_rows(names, bases32, fam, opD, bandD)
        for x, y in zip(got, want):
            assert (x is None) == (y is None)
            if x is not None:
                assert x["N_sum"] == pytest.approx(y["N_sum"], rel=1e-10)
                assert x["target_sum"] == pytest.approx(y["target_sum"], rel=1e-10)
                assert R._gen_ok(x) == (abs(x["N_sum"] / x["target_sum"] - 1) <= R.GEN_TOL)
    gen = {"band|N_T": [1.0, 2.0], "band|E_T": [4.0, 4.0], "rthalf_s0": [0.5, 1.0], "rt2x_s0": [3.0, 3.0],
           "emt_s0": [4.0, 4.4]}
    assert Q.gen_rows(["rthalf_s0", "rthalf_s1"], "rthalf", gen) == [{"N_sum": 1.5, "target_sum": 1.5}, None]
    assert Q.gen_rows(["rt2x_s0"], "rt2x", gen) == [{"N_sum": 6.0, "target_sum": 6.0}]
    assert Q.gen_rows(["emt_s0"], "emt", gen) == [{"N_sum": 8.4, "target_sum": 8.0}]


def test_n1_sample_record_call_site(toy, tmp_path):
    """sample_payload hands N1 sample_record a text-only window and Forward.scores' per-position arrays: roles, the
    window as decoded, N1's NLL sums equal the readout, Y, and a right and a wrong example."""
    tok = _Tok()
    sp = P.splits(6, 4)
    none = toy.fw.scores(range(6))
    U = [torch.as_tensor(b, dtype=torch.float32) for b in toy.band]
    state = {}
    hooks = [(layer.self_attn.q_proj, Q.ablation_hook(U[L], "zero", None, state, toy.Ws32[L],
                                                      {"num": [0.0] * NL_TOY, "den": [0.0] * NL_TOY}, L))
             for L, layer in enumerate(toy.layers)]
    arm = toy.fw.scores(range(6), hooks, state, set(sp["D"]))
    rec = P.Recorder(P.Sink(tmp_path, "smoke", now=lambda: T0), sp, ["none", "band"])
    rec.nll("none", "none", none)
    rec.nll("band", "zero", arm)
    sel, Y = rec.select(arm)
    pay = Q.sample_payload({"arm": "band"}, sel["open"], arm, rec.none, toy.corpus, tok)
    assert [w["role"] for w in pay["windows"]] == ["max", "min", "common"] and sel["open"]["common"] == 4
    for w in pay["windows"]:
        i = w["index"]
        assert w["text_seen"] == tok.decode(toy.corpus[i]) and w["ntok"] == S_TOY - 1 == len(w["positions"])
        assert w["nll_sum_none"] == pytest.approx(none[i]["nll"], rel=1e-5)
        assert w["nll_sum_arm"] == pytest.approx(arm[i]["nll"], rel=1e-5)
        assert w["Y"] == pytest.approx(Y[i], rel=1e-4, abs=1e-6)
    ex = pay["examples"]["none"]
    assert ex["right"]["right_none"] and not ex["wrong"]["right_none"] and ex["right"]["position"] == \
        ex["right"]["scored_index"]


def test_n1_mask_probe_verdict_on_the_text_probe():
    """text_probe → mask_probe_verdict with NO_IMAGE_BLOCK: the causal toy reads causal; a bidirectional toy, the
    registered failing input, reads bidir."""
    corpus = _toy_corpus()
    for causal, want in ((True, "causal"), (False, "bidir")):
        m = _ToyLM(causal=causal).eval()
        fw = Q.Forward(m, m.model.layers, corpus, "cpu", V_TOY)
        p = Q.text_probe(fw, torch.as_tensor(corpus[0]), 3, 4, edit=8)
        assert (p["edit_start"], p["r_prior"], p["r_self"]) == (S_TOY - 8, 0.0, 1.0)
        assert (p["d_before"] == 0.0) == causal and p["d_after"] >= 0.05
        assert Q.probe_mode(p) == want


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_thread_failure_is_loud():
    """An error in the arm_stats / G-GEN thread fails the cell at the next check; its traceback goes to stderr."""
    def planted():
        raise ValueError("planted")
    th, box = Q.start_thread("q14-test", planted)
    with pytest.raises(AssertionError, match="thread q14-test died"):
        Q.thread_result(th, box, wait=True)
    th, box = Q.start_thread("q14-test", max, 3, 7)
    assert Q.thread_result(th, box, wait=True) == 7


def test_job_metrics_family_records_in_n1s_shape(toy):
    """The construction, verify_C and gen_D records run() writes into job_metrics have the keys and lengths N1's
    gates() reads, and N3's G-REACH/G-PIVOT/G-EXHAUST on them is N1's reading (tested in N3)."""
    gates = {}
    Q.family_records(toy.cons, toy.names, gates)
    for fam, names in toy.names.items():
        recs = [toy.cons[n] for n in names]
        ver = P.verify_rows(toy.hookq, names, fam)
        gen = Q.gen_rows(names, fam, toy.gen)
        assert len(recs) == len(ver) == len(gen) == 2
        assert {"reachable", "unreachable_layers", "pivot", "exhausted", "matched"} <= set(recs[0])
        assert gates["G-PIVOT"][fam]["share"] == sum(r["pivot"] for r in recs) / 2
        assert gates["G-REACH"][fam]["pass"] == all(r["reachable"] for r in recs)
    env = {k: "x" for k in R.ENV_KEYS}
    assert Q.env_gate({**env, "_attn_implementation": "sdpa"})["pass"]
    assert not Q.env_gate({**env, "_attn_implementation": "eager"})["pass"]
    assert Q.env_gate({**env, "gpu_name": None, "_attn_implementation": "sdpa"})["missing"] == ["gpu_name"]


# ---------------- run(): order of stages, and the start before any box step ----------------

def test_run_orders_its_stages():
    src = inspect.getsource(Q.run)
    order = ['sink.event("start"', "host_ram_gib()", "ensure_scipy()", "fetch_inputs(", "check_corpus(",
             'sink.event("model_load")', "AutoModelForCausalLM.from_pretrained(", 'sink.event("model_loaded")',
             'sink.event("probes")', 'sink.event("arm", arm="none")', "g14pre_gate(",
             'return stop("G14-PRE"', 'rec.stage("gram_c")', "em_fresh(", 'start_thread("q14-construct"',
             "if not needs_construction(", "thread_result(th_c, box_c, wait=True)", 'rec.stage("verify_c")',
             'rec.stage("gram_d")', 'start_thread("q14-stats"', "if needs_construction(",
             "thread_result(th, box, wait=True)"]
    at = [src.index(s) for s in order] + [src.rindex('sink.json("metrics.json"')]     # the first one is stop()'s
    assert at == sorted(at)


class _BeforeBox(Exception):
    pass


def test_run_writes_start_then_stops_at_the_first_box_step(tmp_path, monkeypatch):
    def before_box():
        raise _BeforeBox
    monkeypatch.setattr(Q, "host_ram_gib", before_box)
    with pytest.raises(_BeforeBox):
        Q.run({"id": "q14_smoke", "smoke": True, "n_windows": 6, "n_construct": 4, "model_dir": "m"}, str(tmp_path))
    rows = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in rows] == ["start"] and rows[0]["cell"] == "q14_smoke"
    assert (tmp_path / "samples/smoke").is_dir() and (tmp_path / "sealed/samples").is_dir()
