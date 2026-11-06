"""Weight-free offline gate of M2 (studies/next/07_PICKS/M2_OFFLINE_GATE.md). No weight download, no GPU, no AWS
call. CPU torch 2.12.0 and transformers 5.9.0 (the versions of the banked grid harvest).

    python -m infra.aws_pg.jobs.m2_dryrun --bank <BANK/neurons> --hf <HF text reads> --births studies/next/m2/births.json \
        --repeat <the T_14 L40S repeat exemplar_a.npz, m2.REPEAT_T14> --out <scratch dir>

--hf: a directory with tok/ (the OLMo 3 tokenizer files), config_stage1-step476838.json and the HF reads of the 11
branches the plan loads (config_stage1-stepN.json, index_stage1-stepN.json).
Sections, one CHECK line per check:
  REAL     the laptop banks: sha256 of every input; the dating rule reproduces every banked date; J1's failing input
           moves a date; the pre-check count; the split; the pseudo-birth twins; births.json is reproducible and
           registered; the example selection; the 11 branch configs pass G-CFG and fail on its failing input;
           amendment A1, its revision and A2: the tolerances recomputed from the T_14 device pair, the pass side
           across devices (A2: the cross-device G-EX gates |a_bank| >= 0.1 only), and every failing input of the
           known-number gates failing under the statistic in force.
  SCORE    the pure functions on small arrays with known answers (percentile, ranks with ties, matched poles,
           overlap, the pole sign, Wilson, the paired interval).
  JOB      a tiny random Olmo 3 (4 layers, hidden 64, MLP width 96, the real tokenizer) at four planted checkpoints;
           its banks written by neurons_harvest.run itself (topk/, stats/, poles/exemplar_a.npz); then
           m2_score.main from its entry point in a child process; every gate passes and every failing input fails.
           A2/A3: one more run with T_14's bank marked as another device, so the job's cross-device G-EX path runs
           (A3: reported, not gated) while G-TOPK stays a gate.
  FAIL     each instance gate on a planted failing input, in a child process: the job must exit non-zero naming it.
  VERDICT  freeze and verdict on the tiny job's records; then on synthetic records, one case per branch.
  PROJECT  GPU-hours of the launch from the real window plan.
Ends with M2_DRYRUN_OK when every check holds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
RESULTS = []
WINDOW, BATCH = 128, 4
TINY_T = [12, 13, 14, 15]


def check(name, ok, value=""):
    RESULTS.append((name, bool(ok)))
    print(f"CHECK {name:58s} {'PASS' if ok else 'FAIL'} {value}", flush=True)


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------- REAL
def real(bank: pathlib.Path, hf: pathlib.Path, births_path: pathlib.Path, repeat: pathlib.Path):
    from infra.pg import m1, m2
    from infra.aws_pg.jobs import m2_score as J
    B = m2.load_bank(bank)
    check("REAL bank arrays.npz and births.jsonl sha256 registered", True, "load_bank asserted both")
    ex_ok = all(m2.sha256_file(bank / "w3" / "grid" / m2.POINTS[t][1] / "poles" / "exemplar_a.npz") == m2.EXEMPLAR_SHA[t]
                for t in range(16))
    cx_ok = all(m2.sha256_file(bank / "w3" / "grid" / m2.POINTS[t][1] / "samples" / "contexts.jsonl") == m2.CONTEXTS_SHA[t]
                for t in range(16))
    check("REAL 16 exemplar_a.npz and 16 contexts.jsonl sha256 registered", ex_ok and cx_ok)
    # the arrays in arrays.npz are the 16 exemplar files themselves
    same = all(np.array_equal(np.load(bank / "w3" / "grid" / m2.POINTS[t][1] / "poles" / "exemplar_a.npz")["a"]
                              .astype(np.float64), B["a"][t]) for t in range(16))
    check("REAL arrays.npz a[t] equals exemplar_a.npz of point t (16 of 16)", same)
    n_ok = n_tot = 0
    for r in B["births"]:
        if r["sample"] != 0:
            continue
        i = B["row"][r["pole"]]
        k = int(m2.births_matrix(B["a_plus"][:, i, :], B["q999"][:, i], np.array([r["ranks"]]))[0])
        n_tot += 1
        n_ok += int(k == r["birth_pct"])
    check("REAL the dating rule reproduces every banked date (sample 0)", n_ok == n_tot == 2454, f"{n_ok} of {n_tot}")
    bj = json.loads(births_path.read_text())
    moved = 0
    for b in bj["births"]:
        ap = B["a_plus"][:, b["row"], :].copy()
        ap[b["k"], b["ranks"]] = 0.0                      # J1's failing input: the median at the birth point lowered
        k2 = int(m2.births_matrix(ap, B["q999"][:, b["row"]], np.array([b["ranks"]]))[0])
        moved += int(k2 > b["k"])
    check("REAL failing input: zeroing the birth-point exemplars moves every date later", moved == len(bj["births"]),
          f"{moved} of {len(bj['births'])}")
    check("REAL pre-check: at least 100 passing births", bj["n_births"] >= 100, bj["n_births"])
    check("REAL the count equals 10_RECOUNT2.md §8 (153 later than chance, R1t)", bj["n_births"] == 153)
    check("REAL split: every birth's half is its neuron parity",
          all(b["half"] == ("freeze" if b["neuron"] % 2 == 0 else "test") for b in bj["births"]), bj["halves"])
    check("REAL both halves at or above N_MIN", min(bj["halves"].values()) >= m2.N_MIN, bj["halves"])
    pb_ok = 0
    for b in bj["births"]:
        p = b["pb"]
        if p is None:
            continue
        k = int(m2.births_matrix(B["a_plus"][:, p["row"], :], B["q999"][:, p["row"]], np.array([p["ranks"]]))[0])
        pb_ok += int(k == b["k"] and p["layer"] == b["layer"] and p["neuron"] != b["neuron"] and len(p["ranks"]) ==
                     b["size"] and p["tok"] == B["tok15"][p["row"], p["ranks"]].tolist())
    n_pb = sum(b["pb"] is not None for b in bj["births"])
    check("REAL every pseudo-birth twin: same layer, other neuron, same size, dated k", pb_ok == n_pb, f"{pb_ok} of {n_pb}")
    check("REAL every exemplar position is the carrier's T_15 top-50 position",
          all(b["tok"] == B["tok15"][b["row"], b["ranks"]].tolist() for b in bj["births"]))
    fresh = m2.build_births(bank)
    check("REAL births.json reproduces from the banks (byte-identical JSON)",
          json.dumps(fresh, indent=1) == births_path.read_text())
    check("REAL births.json sha256 is registered in m2_score.BIRTHS_SHA", m2.sha256_file(births_path) == J.BIRTHS_SHA,
          m2.sha256_file(births_path)[:16])
    ex = bj["examples"]
    half = {b["id"]: b["half"] for b in bj["births"]}
    check("REAL examples: 10 freeze-half and 10 test-half ids",
          len(ex["freeze"]) == 10 and len(ex["test"]) == 10 and all(half[i] == "freeze" for i in ex["freeze"])
          and all(half[i] == "test" for i in ex["test"]))
    check("REAL examples: 5 with A_own >= 1 and 5 with A_own = 0",
          sorted(v >= 1 for v in ex["freeze_a_own"].values()) == [False] * 5 + [True] * 5)
    cfg_ok = cfg_fail = 0
    for t in range(5, 16):
        c = json.loads((hf / f"config_{m2.POINTS[t][2]}.json").read_text())
        g = m1.config_gate(c, m1.REF_CONFIG)
        cfg_ok += int(g["pass"] and g["diff_keys"] == [])
        cfg_fail += int(not m1.config_gate({**c, "model_type": "olmo2-retrofit"}, m1.REF_CONFIG)["pass"])
        idx = json.loads((hf / f"index_{m2.POINTS[t][2]}.json").read_text())
        assert sorted(set(idx["weight_map"].values())) == [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    check("REAL G-CFG passes on the 11 branch configs T_5..T_15 (diff empty)", cfg_ok == 11, cfg_ok)
    check("REAL G-CFG failing input (model_type renamed) fails on all 11", cfg_fail == 11, cfg_fail)
    check("REAL the 11 branch indexes name exactly 3 bf16 shards", True, "asserted")
    # K0 and G-EX on the real banks, offline: the bank against itself passes; the registered failing input fails
    grid = bank / "w3" / "grid"
    ex = {t: np.load(grid / m2.POINTS[t][1] / "poles" / "exemplar_a.npz")["a"] for t in range(16)}
    us = sorted((u for u in m2.units(bj["births"]) if u["kind"] == "real"), key=lambda u: u["unit"])
    k0 = []
    for u in us:
        if u["pole"] not in {x["pole"] for x in k0}:
            k0.append(u)
        if len(k0) == J.K0_POLES:
            break
    rows = np.array([u["row"] for u in k0 for _ in u["ranks"]])
    cols = np.array([r for u in k0 for r in u["ranks"]])
    # (new, bank) in the job's order: new = the forward (here the bank of the point itself), bank = the compared bank
    gi = m2.values_gate(ex[15][rows, cols], ex[15][rows, cols], m2.TOL["same"], 10, len(set(rows.tolist())))
    gf = m2.values_gate(ex[15][rows, cols], ex[14][rows, cols], m2.TOL["same"], 10, len(set(rows.tolist())))
    check("REAL K0 offline: the T_15 bank against itself passes", gi["pass"], f"{gi['n']} entries, {gi['n_poles']} poles")
    check("REAL K0 offline: T_14's values at the same entries fail", not gf["pass"],
          f"median {gf['median']:.4f}, p99 {gf['p99']:.4f} against {m2.TOL['same']['p99']:.4f}")
    pl = m2.plan(bj["births"])
    um = {u["unit"]: u for u in pl["units"]}
    worst = []
    for t, p in pl["points"].items():
        ent = sorted({(um[uid]["row"], r) for uid, _ in p["roles"] for r in um[uid]["ranks"]})
        rr, cc = np.array([x[0] for x in ent]), np.array([x[1] for x in ent])
        nb = t + 1 if t < 15 else t - 1
        f = m2.values_gate(ex[t][rr, cc], ex[nb][rr, cc], m2.tol_ex(t, m2.L40S))
        worst.append((t, len(ent), round(f["median"], 3), round(f["p99"], 3), f["pass"]))
    check("REAL G-EX offline: the neighbour point's values fail at all 11 points", not any(w[4] for w in worst),
          [(w[0], w[1], w[2], w[3]) for w in worst])
    # Amendment A1 (2026-11-05): the tolerance recomputes from the banked device pair at T_14; the pass side across
    # devices (the L40S repeat against the Blackwell bank) passes on all entries and on the plan's entries at T_14;
    # T_13's values in T_14's place fail.
    check("REAL A1 the T_14 L40S repeat has its registered sha256", m2.sha256_file(repeat) == m2.REPEAT_T14["sha256"],
          m2.sha256_file(repeat)[:16])
    rep = np.load(repeat)["a"]
    cp = m2.control_p99(ex[14], rep)
    # The revision of A1 (head, 2026-11-05 20:50 CST): across devices twice the p99 over |a_bank| < 0.5; same device as A1.
    check("REAL A1 control p99 recomputes to the registered tolerance", m2.CTRL_P99 == max(cp["all"]["p99"],
          cp["below_1"]["p99"]) and m2.CTRL_P99_X == cp["below_0.5"]["p99"] and
          m2.TOL["same"]["p99"] == m2.CTRL_P99 and m2.TOL["cross"]["p99"] == 2 * m2.CTRL_P99_X,
          f"all {cp['all']['n']}: p99 {cp['all']['p99']:.6f}; |a_bank| < 1, {cp['below_1']['n']}: p99 "
          f"{cp['below_1']['p99']:.6f}; < 0.5, {cp['below_0.5']['n']}: p99 {cp['below_0.5']['p99']:.6f}; < 0.25, "
          f"{cp['below_0.25']['n']}: p99 {cp['below_0.25']['p99']:.6f} (reported); same {m2.TOL['same']['p99']:.6f}, "
          f"cross {m2.TOL['cross']['p99']:.6f}")
    # Amendment A2 (head, 2026-11-06 03:45Z): the cross-device G-EX reads |a_bank| >= 0.1 only; its tolerance is twice
    # the pair's p99 of d on that subset. G-TOPK keeps "cross"; K0 and I-ID keep "same".
    ge = cp[f"ge_{m2.EX_ABS_MIN}"]
    check("REAL A2 control p99 over |a_bank| >= 0.1 recomputes to the registered tolerance",
          m2.CTRL_P99_EX == ge["p99"] and m2.TOL["ex_cross"] == {"p99": 2 * m2.CTRL_P99_EX, "abs_min": 0.1} and
          m2.tol_ex(14, m2.L40S) is m2.TOL["ex_cross"] and m2.tol_ex(15, m2.L40S) is m2.TOL["same"] and
          m2.tol_for(14, m2.L40S) is m2.TOL["cross"],
          f"{ge['n']} entries: median {ge['median']:.6f}, p99 {ge['p99']:.6f}; G-EX cross {m2.TOL['ex_cross']['p99']:.6f}")
    ga = m2.values_gate(rep.ravel(), ex[14].ravel(), m2.tol_ex(14, m2.L40S))
    check("REAL A2 pass side across devices: L40S repeat against the Blackwell bank, all 32,000", ga["pass"],
          f"gated {ga['n_gated']}: median {ga['median']:.5f}, p99 {ga['p99']:.5f}, max {ga['max']:.4f}; below 0.1 "
          f"{ga['below_abs_min']['n']}: p99 {ga['below_abs_min']['p99']:.5f}")
    e14 = sorted({(um[uid]["row"], r) for uid, _ in pl["points"][14]["roles"] for r in um[uid]["ranks"]})
    r14, c14 = np.array([x[0] for x in e14]), np.array([x[1] for x in e14])
    gp = m2.values_gate(rep[r14, c14], ex[14][r14, c14], m2.tol_ex(14, m2.L40S), 1, len(set(r14.tolist())))
    check("REAL A2 pass side across devices: the plan's entries at T_14 (score-01's 477)", gp["pass"] and gp["n"] == 477,
          f"{gp['n']} entries, {gp['n_poles']} poles, gated {gp['n_gated']}: median {gp['median']:.5f}, p99 "
          f"{gp['p99']:.5f}, max {gp['max']:.4f}; below 0.1 {gp['below_abs_min']['n']}: p99 {gp['below_abs_min']['p99']:.5f}")
    g13 = m2.values_gate(rep[r14, c14], ex[13][r14, c14], m2.tol_ex(14, m2.L40S))
    g13a = m2.values_gate(rep.ravel(), ex[13].ravel(), m2.tol_ex(14, m2.L40S))
    check("REAL A2 failing input: T_13's values in T_14's place fail (plan's 477; all 32,000)",
          not g13["pass"] and not g13a["pass"], f"p99 {g13['p99']:.4f} (gated {g13['n_gated']}); {g13a['p99']:.4f} "
          f"(gated {g13a['n_gated']})")
    return bj


# ------------------------------------------------------------------------------------------------------ SCORE
def score_checks():
    from infra.pg import m2
    edges = (10.0 ** np.linspace(-6, 4, 401)).astype(np.float32)
    hist = np.zeros((1, 2, 400), np.int64)
    hist[0, 0, 240] = 10                  # |a| in [1.0, 1.059)
    hist[0, 0, 280] = 30                  # |a| in [10, 10.59)
    hist[0, 1, 200] = 5
    v = np.array([[1.0, 0.0]])
    p = m2.percentile(v, hist, edges)
    check("SCORE percentile: v at a bin's lower edge counts the bins below", abs(p[0, 0] - 0.0) < 1e-12 and p[0, 1] == 0)
    p2 = m2.percentile(np.array([[10.0 ** 0.0125, 1.0]]), hist, edges)
    check("SCORE percentile: halfway through a bin counts half of it (log scale)", abs(p2[0, 0] - 5 / 40) < 1e-6, p2[0, 0])
    p3 = m2.percentile(np.array([[100.0, 1.0]]), hist, edges)
    check("SCORE percentile: above every token gives 1", abs(p3[0, 0] - 1.0) < 1e-12 and abs(p3[0, 1] - 1.0) < 1e-12)
    rng = np.random.default_rng(3)
    x = 10.0 ** rng.normal(-1, 0.6, 200000)
    b = np.clip(np.floor((np.log10(x) + 6) * 40), 0, 399).astype(int)
    h = np.bincount(b, minlength=400)[None, None, :].repeat(2, 1)
    q = 10.0 ** rng.uniform(-2, 0.5, 50)
    emp = np.array([(x < t).mean() for t in q])
    got = np.array([m2.percentile(np.array([[t, t]]), h, edges)[0, 0] for t in q])
    check("SCORE percentile within one bin's share of the empirical fraction", np.abs(got - emp).max() <= h.max() / x.size,
          f"max diff {np.abs(got - emp).max():.5f}")
    r = m2.ranks(np.array([[3.0, 3.0], [1.0, 0.5]]))
    check("SCORE ranks: ties count against (3, 3, 1, 0.5 -> 2, 2, 3, 4)", r.tolist() == [[2, 2], [3, 4]], r.tolist())
    ma = np.exp(np.linspace(0, 3, 400)).reshape(200, 2)
    m = m2.matched(ma, 50, 0, k=20)
    check("SCORE matched: K poles, the carrier's neuron excluded, nearest first",
          len(m) == 20 and all(n != 50 for n, _ in m) and m[0] in ([49, 1], [51, 0]), m[:2])
    tk = np.full((3, 2, 4), -1)
    tk[0, 0, :2] = [5, 7]
    tk[2, 1, 0] = 7
    sc = m2.scores(np.array([[1.0, -2.0, 0.5], [3.0, -1.0, 0.0]]), tk,
                   {"hist": np.ones((3, 2, 400)), "hist_edges": edges, "q999": np.ones((3, 2)),
                    "max_abs": np.ones((3, 2)), "density": np.ones((3, 2))}, np.ones(3), [5, 7])
    check("SCORE overlap counts exemplar positions, ignores -1 slots", sc["A"].tolist() == [[2, 0], [0, 0], [0, 1]],
          sc["A"].tolist())
    check("SCORE ratio uses a+ = max(a, 0) for + and max(-a, 0) for -",
          np.allclose(sc["ratio"], [[2.0, 0.0], [0.0, 1.5], [0.25, 0.0]]), sc["ratio"].tolist())
    w = m2.wilson(0, 71)
    check("SCORE Wilson 0 of 71: upper bound 0.0513", abs(w[2] - 0.0513) < 5e-4, w)
    pr = m2.paired(np.array([1] * 30 + [0] * 41), np.array([0] * 71))
    check("SCORE paired interval excludes 0 for 30 of 71 against 0", pr["lo"] > 0 and abs(pr["diff"] - 30 / 71) < 1e-12)


# ------------------------------------------------------------------------------------------------------ JOB
def make_corpus(d: pathlib.Path, hf: pathlib.Path, n_windows: int) -> dict:
    import transformers
    from infra.pg.matrix_models import vocab_sha256
    tok = transformers.AutoTokenizer.from_pretrained(hf / "tok")
    rng = np.random.default_rng(1)
    n = n_windows * WINDOW
    lens = []
    while sum(lens) < n:
        lens.append(int(rng.integers(200, 700)))
    lens[-1] -= sum(lens) - n
    tokens = np.concatenate([rng.integers(1000, 1000 + 40 * (i % 7 + 1), L) for i, L in enumerate(lens)]).astype(np.uint32)
    td = d / "tok" / "olmo3"
    td.mkdir(parents=True, exist_ok=True)
    np.save(td / "tokens.npy", tokens)
    np.save(td / "doc_offsets.npy", np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    shutil.copytree(hf / "tok", td / "tokenizer")
    man = {"tokenizers": {"olmo3": {"n_tokens": int(n), "sha256_of_tokens_npy": sha(td / "tokens.npy"),
                                    "vocab_sha256": vocab_sha256(tok), "bos_id": 100257}},
           "bands": {"1": {"tok_end": {"olmo3": int(n)}}}}
    (d / "manifest.json").write_text(json.dumps(man))
    return man


def tiny_cfg(hf: pathlib.Path) -> dict:
    c = json.loads((hf / "config_stage1-step476838.json").read_text())
    c.update(hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
             layer_types=c["layer_types"][:4])
    return c


def tiny_model(cfg: dict, seed: int, base=None, noise: float = 0.0):
    import torch
    from transformers import Olmo3Config, Olmo3ForCausalLM
    torch.manual_seed(seed)
    m = Olmo3ForCausalLM(Olmo3Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type",
                                                                                   "transformers_version")}))
    if base is not None:
        m.load_state_dict({k: v + noise * torch.randn_like(v) * v.std().clamp_min(1e-3)
                           for k, v in base.state_dict().items()})
    return m.eval()


def make_remote(d: pathlib.Path, model, cfg: dict, hf: pathlib.Path):
    import torch
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().clone() for k, v in model.state_dict().items()}
    names = sorted(sd)
    wm = {}
    for i, part in enumerate(np.array_split(np.array(names), 3), 1):
        f = f"model-{i:05d}-of-00003.safetensors"
        save_file({k: sd[k] for k in part}, str(d / f), metadata={"format": "pt"})
        wm.update({str(k): f for k in part})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps(cfg))
    for t in (hf / "tok").iterdir():
        shutil.copy(t, d / t.name)


def fake_hub(remotes: dict, commits: dict, cache: pathlib.Path):
    from huggingface_hub.utils import filter_repo_objects

    def hub(repo, revision, allow_patterns):
        src = pathlib.Path(remotes[revision])
        names = list(filter_repo_objects([p.name for p in src.iterdir()], allow_patterns=allow_patterns))
        snap = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / commits[revision]
        snap.mkdir(parents=True, exist_ok=True)
        for nm in names:
            if not (snap / nm).exists():
                shutil.copy(src / nm, snap / nm)
        return str(snap)
    return hub


def child(spec_path: str):
    """Entry point of a child process: m2_score.main with the stand-in hub and the tiny world's constants."""
    spec = json.loads(pathlib.Path(spec_path).read_text())
    from infra.pg import m2
    import infra.aws_pg.jobs.m2_score as J
    m2.WINDOW, m2.N_WINDOWS = WINDOW, spec["n_windows"]
    m2.N_WINDOWED = WINDOW * spec["n_windows"]
    m2.POINTS = [tuple(p) for p in spec["points"]]
    J.HUB = fake_hub(spec["remotes"], spec["commits"], pathlib.Path(os.environ["HF_HUB_CACHE"]))
    J.main(spec["argv"])


def run_child(scratch: pathlib.Path, name: str, spec: dict, env: dict) -> subprocess.CompletedProcess:
    p = scratch / f"child_{name}.json"
    p.write_text(json.dumps(spec))
    return subprocess.run([sys.executable, "-c", "import sys; from infra.aws_pg.jobs import m2_dryrun as D; "
                           "D.child(sys.argv[1])", str(p)], capture_output=True, text=True, env=env, cwd=REPO_ROOT)


def last_error(rc) -> str:
    lines = [x for x in rc.stderr.strip().splitlines() if x.strip()]
    return lines[-1][:160] if lines else ""


def launch(world: dict, name: str, reg_over=None, inputs_dir=None, budget: float = 60.0, cross_t=None, grid_dir=None):
    """m2_score.main in a child process on the tiny world, with an optional planted registry, inputs or grid directory.
    cross_t (A2, A3): that point's bank is marked as made on another device, so its G-EX takes the cross-device path."""
    scratch = world["scratch"]
    rp = scratch / f"registry_{name}.json"
    rp.write_text(json.dumps(dict(world["reg"], **(reg_over or {}))))
    out = scratch / f"out_{name}"
    e = dict(world["env"], HF_HUB_CACHE=str(scratch / f"hf_cache_{name}"))
    argv = ["--out", str(out), "--inputs", str(inputs_dir or world["inputs"]), "--corpus", str(world["corpus"]),
            "--grid", str(grid_dir or world["grid"]), "--budget-min", str(budget), "--registry", str(rp), "--device", "cpu"]
    spec = dict(world["spec"], argv=argv)
    if cross_t is not None:
        spec["points"] = [p[:4] + ["other-device"] if p[0] == cross_t else p for p in spec["points"]]
    return run_child(scratch, name, spec, e), out


def tiny_births(poles: list, pos15: np.ndarray) -> dict:
    from infra.pg import m2
    out = []
    by_layer = {}
    for i, p in enumerate(poles):
        by_layer.setdefault(m2.parse_pole(p)[0], []).append(i)
    for i, p in enumerate(poles):
        lyr, n, s = m2.parse_pole(p)
        m = 3 + i % 3
        ranks = list(range(m))
        j = [x for x in by_layer[lyr] if m2.parse_pole(poles[x])[1] != n][i % 3]
        lj, nj, sj = m2.parse_pole(poles[j])
        pb = None if i % 5 == 4 else {"pole": poles[j], "layer": lj, "neuron": nj, "sign": sj, "row": j,
                                      "ranks": list(range(10, 10 + m)), "tok": pos15[j, 10:10 + m].tolist()}
        out.append({"id": f"{p}:c0", "pole": p, "layer": lyr, "neuron": n, "sign": s, "c": 0, "name": "tiny",
                    "size": m, "ranks": ranks, "tok": pos15[i, :m].tolist(), "row": i, "k": 13 + i % 3,
                    "half": m2.half_of(n), "p_late": 0.0, "is_main": False, "pb": pb})
    fz = sorted(b["id"] for b in out if b["half"] == "freeze")
    te = sorted(b["id"] for b in out if b["half"] == "test")
    return {"n_births": len(out), "births": out, "examples": {"freeze": fz[:2], "test": te[:2]}}


def job(hf: pathlib.Path, scratch: pathlib.Path) -> pathlib.Path:
    import torch
    import transformers
    from infra.pg import m2
    from infra.pg import neurons_corpus as NC
    from infra.pg import neurons_harvest as NH
    n_windows = 64
    corpus_dir = scratch / "corpus"
    make_corpus(corpus_dir, hf, n_windows)
    corpus = NC.load_tok(corpus_dir, "olmo3")
    tok = transformers.AutoTokenizer.from_pretrained(corpus["tokenizer_dir"])
    cfg = tiny_cfg(hf)
    models = {15: tiny_model(cfg, 15)}
    for t, nz in ((14, 0.3), (13, 0.4), (12, 0.5)):
        models[t] = tiny_model(cfg, t, models[15], nz)
    points = [[t, f"{'1' if t in (0, 1, 2, 3, 4, 5, 6, 15) else '1b'}/out/t{t:02d}", f"stage1-step{t}",
               hashlib.sha1(f"stage1-step{t}".encode()).hexdigest(), "cpu"] for t in range(16)]
    poles = [NH.pole_id(lyr, n, s) for lyr in range(4) for n in (3, 17, 40, 63, 90) for s in (0, 1)]
    grid = scratch / "grid"
    remotes, commits = {}, {}
    pos15 = None
    for t in (15, 14, 13, 12):
        d = scratch / "remote" / points[t][2]
        make_remote(d, models[t], cfg, hf)
        remotes[points[t][2]], commits[points[t][2]] = str(d), points[t][3]
        model, _ = NH.load_model(str(d), "O7", device="cpu")
        NH.run(grid / points[t][1], model=model, tok=tok, corpus=corpus, model_key="O7", repo=m2.REPO,
               revision="bank", branch=points[t][2], max_tokens=n_windows * WINDOW, window=WINDOW, batch=BATCH,
               poles=poles, positions=pos15, device="cpu", nll_tokens=1000)
        if t == 15:
            pos15 = np.load(grid / points[t][1] / "poles" / "positions.npz")["tok"]
    inputs = scratch / "inputs"
    inputs.mkdir()
    bj = tiny_births(poles, pos15)
    (inputs / "births.json").write_text(json.dumps(bj))
    for t in range(16):
        src = grid / points[max(t, 12)][1] / "poles" / "exemplar_a.npz"
        shutil.copy(src, inputs / f"exemplar_a_t{t:02d}.npz")
    reg = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "births_sha": sha(inputs / "births.json"),
           "exemplar_sha": [sha(inputs / f"exemplar_a_t{t:02d}.npz") for t in range(16)],
           "tokens_sha256": corpus["tokens_sha256"], "points": {t: p for t, p in enumerate(points)},
           "ref_config": cfg, "window": WINDOW, "batch": BATCH, "bos": 100257, "cpu_device_name": "cpu"}
    spec = {"n_windows": n_windows, "points": points, "remotes": remotes, "commits": commits}
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    world = {"scratch": scratch, "inputs": inputs, "grid": grid, "corpus": corpus_dir, "reg": reg, "spec": spec,
             "env": env, "births": bj}
    rc, out = launch(world, "main")
    check("JOB m2_score.main exits 0 and prints M2_JOB_OK", rc.returncode == 0 and "M2_JOB_OK" in rc.stdout,
          f"exit {rc.returncode}")
    if rc.returncode != 0:
        print(rc.stderr[-4000:])
        raise SystemExit(1)
    jm = json.loads((out / "m2" / "metrics.json").read_text())
    check("JOB metrics complete, no checkpoint parked", jm["complete"] is True and jm["parked"] == [])
    check("JOB every gate passed", all(g["pass"] for g in jm["gates"].values()), sorted(jm["gates"]))
    fi = [n for n, g in jm["gates"].items() if "failing_input" in g]
    check("JOB every registered failing input failed", all(not jm["gates"][n]["failing_input"]["pass"] for n in fi),
          f"{len(fi)} failing inputs")
    k0 = jm["gates"]["K0"]
    check("JOB K0: known number on >= 10 poles before any score", k0["n_poles"] >= 10 and k0["pass"],
          f"poles {k0['n_poles']}, exact share {k0['exact_share']:.3f}, median {k0['median']:.2e}")
    check("JOB K0 failing input (T_14's banked values) fails", not k0["failing_input"]["pass"],
          f"median {k0['failing_input']['median']:.3f}, p99 {k0['failing_input']['p99']:.3f}")
    tk = [g for n, g in jm["gates"].items() if n.endswith("G_TOPK")]
    check("JOB G-TOPK compared banked top-50 entries at every point", all(g["n"] > 0 for g in tk), [g["n"] for g in tk])
    iid = jm["gates"]["I_ID"]
    check("JOB I-ID passes with 0 carrier flips; its failing input fails",
          iid["pass"] and iid["carrier_top10_flips_B"] == 0 and not iid["failing_input"]["pass"],
          f"median {iid['median']:.2e}; failing median {iid['failing_input']['median']:.3f}, "
          f"p99 {iid['failing_input']['p99']:.3f}")
    keys = json.dumps(jm)
    check("JOB metrics.json carries no hit rate or rank", '"rank' not in keys and "hit" not in keys)
    recs = {h: m2.read_jsonl(out / "m2" / f"ranks_{h}.jsonl") for h in ("freeze", "test")}
    m2.WINDOW = WINDOW
    plan = m2.plan(bj["births"])
    m2.WINDOW = 2048
    want = sorted((uid, role) for p in plan["points"].values() for uid, role in p["roles"])
    got = sorted((r["unit"], r["role"]) for h in recs for r in recs[h])
    check("JOB one record per planned (unit, role)", want == got, f"{len(got)} records")
    check("JOB records split by the unit's half", all(r["half"] == h for h in recs for r in recs[h]))
    end = [r for h in recs for r in recs[h] if r["role"] == "end" and r["kind"] == "real"]
    ra = [r["rank"]["A"] for r in end]
    check("JOB construction control: every carrier in the top 10 under A at T_15",
          max(ra) <= 10, f"ranks {sorted(set(ra))} (a rank above 1 is a tie with a pole holding the same positions)")
    check("JOB construction control under B: at least 0.9 of carriers in the top 10",
          np.mean([r["rank"]["B"] <= 10 for r in end]) >= 0.9, np.mean([r["rank"]["B"] <= 10 for r in end]))
    check("JOB construction failing input: the opposite pole is not in the top 10 under A",
          np.mean([r["rank_opposite"]["A"] <= 10 for r in end]) < 0.9)
    vec = list((out / "m2" / "vectors").rglob("*.npz"))
    check("JOB activations banked per (unit, role)", len(vec) == len(got), len(vec))
    exs = {h: m2.read_jsonl(out / "m2" / "samples" / f"raw_examples_{h}.jsonl") for h in ("freeze", "test")}
    ok = all(sorted(e["unit"] for e in exs[h]) == sorted(bj["examples"][h]) for h in exs) and all(
        len(e["top10"]["B"]) == 10 and e["top10"]["B"][0]["top3"] and "[[" in e["exemplars"][0]["text"]
        for h in exs for e in exs[h])
    check("JOB raw examples: the selected ids, top-10 lists with decoded contexts", ok)
    # the recomputation from the banked activations equals the record (the independent reader's path)
    r0 = recs["freeze"][0]
    t0 = r0["t"]
    u0 = {u["unit"]: u for u in plan["units"]}[r0["unit"]]
    am = np.load(out / "m2" / "vectors" / f"t{t0:02d}" / f"{r0['unit'].replace(':', '_')}_{r0['role']}.npz")["a"]
    st = np.load(grid / points[t0][1] / "stats" / f"layer_{u0['layer']:02d}.npz")
    tkz = np.load(grid / points[t0][1] / "topk" / f"layer_{u0['layer']:02d}.npz")
    sc = m2.scores(am, tkz["tok"], {k: st[k] for k in st.files}, np.ones(96), u0["tok"])
    n, s = u0["carrier"]
    check("JOB a record recomputes from the banked activations and the grid arrays",
          int(m2.ranks(sc["B"])[n, s]) == r0["rank"]["B"] and int(m2.ranks(sc["A"])[n, s]) == r0["rank"]["A"])
    # A2/A3: the job's cross-device G-EX path (T_14's bank marked as made on another device): reported, not gated
    rcx, outx = launch(world, "cross14", cross_t=14)
    jx = json.loads((outx / "m2" / "metrics.json").read_text())
    gx, rx = jx["gates"], jx.get("reports", {})
    g14 = rx.get("t14_G_EX", {})
    check("JOB A3 cross-device G-EX at T_14 is reported, not gated (A2 statistic); G-TOPK there a gate; T_13 G-EX a gate",
          rcx.returncode == 0 and "t14_G_EX" not in gx and g14.get("tol") == m2.TOL["ex_cross"] and g14["pass"] and
          0 < g14["n_gated"] <= g14["n"] and "below_abs_min" in g14 and g14["n_above_tol"] == len(g14["above"]) == 0
          and gx["t13_G_EX"]["tol"] == m2.TOL["same"] and gx["t14_G_TOPK"]["tol"] == m2.TOL["cross"]
          and not g14["failing_input"]["pass"] and jx["complete"] is True,
          f"exit {rcx.returncode}; read {g14.get('n_gated')} of {g14.get('n')}, p99 {g14.get('p99')}, above "
          f"{g14.get('n_above_tol')}; failing input p99 {g14.get('failing_input', {}).get('p99')}")
    check("JOB A3 the verdict's line: no reported point over the tolerance", m2.cross_device_gex(jx)["points_over"] == [],
          m2.cross_device_gex(jx)["line"])
    return world, out


def fails(world: dict):
    """Each instance gate on a planted failing input: the child must exit non-zero, naming the gate."""
    scratch, reg, inputs = world["scratch"], world["reg"], world["inputs"]
    from infra.pg import m2

    def planted_inputs(name, mutate):
        d = scratch / f"inputs_{name}"
        shutil.copytree(inputs, d)
        mutate(d)
        return d, {"births_sha": sha(d / "births.json"), "exemplar_sha": [sha(d / f"exemplar_a_t{t:02d}.npz")
                                                                         for t in range(16)]}

    cases = []
    cases.append(("G_SAME", {"versions": {**reg["versions"], "transformers": "0.0.0"}}, None))
    cases.append(("INPUTS", {"births_sha": "0" * 64}, None))
    cases.append(("G_CORPUS", {"tokens_sha256": "f" * 64}, None))
    pts = {k: list(v) for k, v in reg["points"].items()}
    pts[15][3] = "1" * 40
    cases.append(("t15_G_REV", {"points": pts}, None))
    cases.append(("t15_G_CFG", {"ref_config": {**reg["ref_config"], "intermediate_size": 97}}, None))
    d, over = planted_inputs("k0", lambda d: shutil.copy(d / "exemplar_a_t14.npz", d / "exemplar_a_t15.npz"))
    cases.append(("K0", over, d))
    d, over = planted_inputs("gex14", lambda d: shutil.copy(d / "exemplar_a_t13.npz", d / "exemplar_a_t14.npz"))
    cases.append(("t14_G_EX", over, d))

    def shift(d):
        b = json.loads((d / "births.json").read_text())
        for x in b["births"]:
            x["tok"] = [e + 1 for e in x["tok"]]
        (d / "births.json").write_text(json.dumps(b))
    d, over = planted_inputs("shift", shift)
    cases.append(("K0", over, d))
    for gate, over, d in cases:
        rc, _ = launch(world, f"fail_{gate}_{len(RESULTS)}", over, d)
        err = last_error(rc)
        check(f"FAIL {gate} on its planted input: exit non-zero, gate named", rc.returncode != 0 and gate in err, err)
    # A3: a planted excess at a cross-device point is written and does not stop the job (T_13's bank scaled by 1.2,
    # T_13 marked as made on another device)
    def scale13(d):
        z = dict(np.load(d / "exemplar_a_t13.npz"))
        z["a"] = (z["a"] * 1.2).astype(z["a"].dtype)
        np.savez(d / "exemplar_a_t13.npz", **z)
    d, over = planted_inputs("gex13x", scale13)
    rc, outf = launch(world, "a3_excess_t13", over, d, cross_t=13)
    jf = json.loads((outf / "m2" / "metrics.json").read_text())
    rf = jf.get("reports", {}).get("t13_G_EX", {})
    check("FAIL A3 a planted G-EX excess at a cross-device point (T_13 x 1.2) is written and does not stop the job",
          rc.returncode == 0 and "M2_JOB_OK" in rc.stdout and jf["complete"] is True and "t13_G_EX" not in jf["gates"]
          and rf.get("pass") is False and rf["n_above_tol"] > 0 and len(rf["above"]) == rf["n_above_tol"] and
          m2.cross_device_gex(jf)["points_over"] == [13],
          f"exit {rc.returncode}; p99 {rf.get('p99')}, {rf.get('n_above_tol')} of {rf.get('n_gated')} read entries above; "
          f"{m2.cross_device_gex(jf)['line'][:70]}")
    # A3: a planted G-TOPK excess still stops the job (T_14's banked top-50 values scaled by 1.1, T_14 cross-device)
    gd = scratch / "grid_topk14"
    shutil.copytree(world["grid"], gd)
    for f in (gd / "1b" / "out" / "t14" / "topk").glob("layer_*.npz"):
        z = dict(np.load(f))
        z["a"] = (z["a"] * 1.1).astype(z["a"].dtype)
        np.savez(f, **z)
    rc, _ = launch(world, "fail_t14_G_TOPK_cross", cross_t=14, grid_dir=gd)
    err = last_error(rc)
    check("FAIL A3 a planted G-TOPK excess (T_14 top-50 x 1.1, cross-device) stops the job, gate named",
          rc.returncode != 0 and "t14_G_TOPK" in err, err)
    rc, out = launch(world, "park", budget=0.01)
    jm = json.loads((out / "m2" / "metrics.json").read_text())
    check("FAIL stop rule: a 0.6 s budget parks every point after T_15", rc.returncode == 0 and jm["parked"] == [14, 13, 12]
          and jm["complete"] is True, jm["parked"])
    fz = m2.read_jsonl(out / "m2" / "ranks_freeze.jsonl")
    check("FAIL stop rule: parked births have no pre record (not usable)", m2.usable(fz) == [], len(fz))


# ---------------------------------------------------------------------------------------------------- VERDICT
def synth(root: pathlib.Path, n: dict, spec: dict, seed: int = 0, gates_fail: bool = False):
    """Planted job outputs: per half n births; per score the hit probability of each role (ranks 1 or 5,000)."""
    from infra.pg import m2
    rng = np.random.default_rng(seed)
    (root / "m2").mkdir(parents=True, exist_ok=True)
    for h in ("freeze", "test"):
        lines = []
        for i in range(n[h]):
            bid = f"L01N{2 * i + (h == 'test')}+:c0"

            def rk(p):
                return 1 if rng.random() < p else 5000
            base = {"birth": bid, "half": h, "layer": 1, "carrier": bid[:-3], "value": {}, "top10": {"A": [], "B": []}}
            pre = {**base, "unit": bid, "kind": "real", "role": "pre", "t": 12,
                   "rank": {sc: rk(spec["pre"].get(sc, 0.0)) for sc in m2.SCORES},
                   "matched_rank": {sc: [rk(spec.get("matched", 0.0)) for _ in range(m2.K_MATCH)]
                                    for sc in ("A", "B", "ratio")}}
            lines.append(pre)
            lines.append({**base, "unit": bid, "kind": "real", "role": "birth", "t": 13,
                          "rank": {sc: rk(spec["birth"]) for sc in m2.SCORES}})
            lines.append({**base, "unit": bid, "kind": "real", "role": "end", "t": 15,
                          "rank": {sc: rk(spec["end"]) for sc in m2.SCORES},
                          "rank_opposite": {"A": rk(spec["opp"]), "B": rk(spec["opp"])}})
            if i < n[h] * spec.get("pb_share", 1.0):
                lines.append({**base, "unit": bid + ":pb", "kind": "pb", "role": "pre", "t": 12,
                              "rank": {sc: rk(spec["pb"].get(sc, 0.0)) for sc in m2.SCORES}})
        (root / "m2" / f"ranks_{h}.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    gates = {"K0": {"pass": True, "failing_input": {"pass": False}}, "I_ID": {"pass": True,
             "failing_input": {"pass": gates_fail}}}
    (root / "m2" / "metrics.json").write_text(json.dumps({"complete": True, "gates": gates, "parked": []}))
    return root


def verdict_cases(scratch: pathlib.Path, tiny_out: pathlib.Path):
    from infra.pg import m2
    good = {"pre": {"A": 0.3, "B": 0.7, "ratio": 0.6}, "birth": 0.95, "end": 1.0, "opp": 0.0,
            "pb": {"A": 0.1, "B": 0.3}, "matched": 0.0}
    n = {"freeze": 82, "test": 71}

    def run(name, spec, nn=n, gates_fail=False, seed=0):
        root = synth(scratch / "synth" / name, nn, spec, seed, gates_fail)
        th = m2.freeze(root)
        th["_sha256"] = "planted"
        return m2.verdict(root, th), th, root

    v, th, root = run("good", good)
    L = v["labels"]
    # A3: a reported cross-device G-EX over the tolerance is written in the verdict's line and never changes the headline
    mp = root / "m2" / "metrics.json"
    jm = json.loads(mp.read_text())
    jm["reports"] = {"t13_G_EX": {"pass": False, "n": 717, "n_gated": 591, "median": 0.0047, "p99": 0.0519, "max": 0.0766,
                                  "n_above_tol": 7}, "t12_G_EX": {"pass": True, "n": 717, "n_gated": 650, "median": 0.004,
                                                                  "p99": 0.02, "max": 0.05, "n_above_tol": 2}}
    mp.write_text(json.dumps(jm))
    v2 = m2.verdict(root, th)
    check("VERDICT A3 the cross-device G-EX line names the points over the tolerance; the headline is unchanged",
          v2["headline"] == v["headline"] and v2["cross_device_gex"]["points_over"] == [13] and
          v["cross_device_gex"]["points_over"] == [], v2["cross_device_gex"]["line"])
    check("VERDICT satisfying case: H_A SUPPORTED, H_B SUPPORTED, H_AB LOSES, H_sel_B ABOVE",
          (L["H_A"]["label"], L["H_B"]["label"], L["H_AB"]["label"], L["H_sel_B"]["label"]) ==
          ("SUPPORTED", "SUPPORTED", "LOSES", "ABOVE_SELECTION"), v["headline"])
    check("VERDICT the bar is the largest of chance and the two floors", all(
        v["bars"][sc] == max(m2.CHANCE, th["floor_freeze"][sc]["q975"], v["test"][f"floor_{sc}"]["q975"])
        for sc in ("A", "B")), v["bars"])
    v, _, _ = run("a_none", {**good, "pre": {"A": 0.0, "B": 0.7}})
    check("VERDICT A never hits: H_A REFUTED", v["labels"]["H_A"]["label"] == "REFUTED", v["headline"])
    v, _, _ = run("a_eq_b", {**good, "pre": {"A": 0.5, "B": 0.5}}, seed=4)
    check("VERDICT A and B drawn alike: H_AB TIES", v["labels"]["H_AB"]["label"] == "TIES",
          (v["labels"]["H_AB"]["lo"], v["labels"]["H_AB"]["hi"]))
    v, _, _ = run("a_gt_b", {**good, "pre": {"A": 0.8, "B": 0.2}})
    check("VERDICT A above B: H_AB BEATS", v["labels"]["H_AB"]["label"] == "BEATS")
    v, _, _ = run("pb_eq", {**good, "pb": {"A": 0.3, "B": 0.7}}, seed=5)
    check("VERDICT twins drawn like the carriers: H_sel_B AT_SELECTION", v["labels"]["H_sel_B"]["label"] == "AT_SELECTION",
          (v["labels"]["H_sel_B"]["lo"], v["labels"]["H_sel_B"]["hi"]))
    v, _, _ = run("pb_hi", {**good, "pb": {"A": 0.3, "B": 1.0}})
    check("VERDICT twins above the carriers: H_sel_B BELOW_SELECTION", v["labels"]["H_sel_B"]["label"] == "BELOW_SELECTION")
    v, _, _ = run("pb_few", {**good, "pb_share": 0.5})
    check("VERDICT fewer than N_MIN twins: H_sel NOT_RUN", v["labels"]["H_sel_B"]["label"] == "NOT_RUN")
    v, _, _ = run("floor_hi", {**good, "matched": 0.6})
    check("VERDICT a floor above the carrier's value: H_A not SUPPORTED", v["labels"]["H_A"]["label"] != "SUPPORTED",
          (v["labels"]["H_A"]["label"], round(v["bars"]["A"], 3)))
    v, _, _ = run("ceiling", {**good, "pre": {"A": 0.9, "B": 0.95}, "birth": 0.2})
    check("VERDICT pre above the birth point: DOES NOT COUNT until inspected", "until inspected" in v["headline"],
          v["headline"])
    root = synth(scratch / "synth" / "ctrl", n, {**good, "end": 0.5})
    refused = subprocess.run([sys.executable, "-c", f"from infra.pg import m2; m2.freeze('{root}')"], cwd=REPO_ROOT,
                             env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True)
    check("VERDICT construction control at 0.5: freeze refuses", refused.returncode != 0 and "construction control"
          in refused.stderr, last_error(refused))
    v, th, root = run("good2", good)
    recs = m2.read_jsonl(root / "m2" / "ranks_test.jsonl")
    for r in recs:
        if r["role"] == "end":
            r["rank"]["A"] = 5000
    (root / "m2" / "ranks_test.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
    v = m2.verdict(root, th)
    check("VERDICT construction control failing on the test half: DOES NOT COUNT", v["headline"].startswith(
        "DOES NOT COUNT") and "construction control A" in v["headline"], v["headline"][:90])
    v, th, root = run("opp", good)
    recs = m2.read_jsonl(root / "m2" / "ranks_test.jsonl")
    for r in recs:
        if r["role"] == "end":
            r["rank_opposite"]["B"] = 1
    (root / "m2" / "ranks_test.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
    v = m2.verdict(root, th)
    check("VERDICT the construction failing input passing: DOES NOT COUNT", "failing input passed" in v["headline"])
    v, th, root = run("gate", good)
    jm = json.loads((root / "m2" / "metrics.json").read_text())
    jm["gates"]["I_ID"]["pass"] = False
    (root / "m2" / "metrics.json").write_text(json.dumps(jm))
    v = m2.verdict(root, th)
    check("VERDICT a failed gate: DOES NOT COUNT", v["headline"].startswith("DOES NOT COUNT: gates"), v["headline"][:80])
    root = synth(scratch / "synth" / "fi_pass", n, good, gates_fail=True)
    refused = subprocess.run([sys.executable, "-c", f"from infra.pg import m2; m2.freeze('{root}')"], cwd=REPO_ROOT,
                             env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True)
    check("VERDICT a failing input that passed: freeze refuses", refused.returncode != 0 and "failing input passed"
          in refused.stderr, last_error(refused))
    v, th, root = run("missing", good, nn={"freeze": 82, "test": 30})
    check("VERDICT 30 usable test births: DOES NOT COUNT (missing)", "missing" in v["headline"], v["headline"][:80])
    v, th, root = run("changed", good)
    p = root / "m2" / "ranks_freeze.jsonl"
    p.write_text(p.read_text() + "\n")
    refused = subprocess.run([sys.executable, "-c", "import json; from infra.pg import m2; "
                              f"m2.verdict('{root}', json.loads('{json.dumps(th)}'))"], cwd=REPO_ROOT,
                             env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True)
    check("VERDICT freeze records changed after freeze: verdict refuses", refused.returncode != 0 and
          "freeze records changed" in refused.stderr, last_error(refused))
    rc = m2.room_check()
    check("VERDICT room: each label branch reachable at the test half's size", rc["pass"], rc["labels"])
    # the tiny job's own records through freeze and verdict (20 + 20 births: below N_MIN, so N_MIN is lowered here)
    keep = m2.N_MIN
    m2.N_MIN = 5
    th = m2.freeze(tiny_out)
    th["_sha256"] = "tiny"
    v = m2.verdict(tiny_out, th)
    m2.N_MIN = keep
    check("VERDICT runs on the tiny job's records (N_MIN 5 for the tiny world)", "headline" in v and
          v["test"]["n_usable"] > 0, v["headline"][:100])


# ---------------------------------------------------------------------------------------------------- PROJECT
def project(bj: dict) -> dict:
    from infra.pg import m2
    p = m2.project(bj["births"])
    check("PROJECT the launch at the lowest banked rates fits 0.9 of a 150-minute budget",
          p["gpu_h_low_rate"] <= 0.9 * 150 / 60, f"{p['gpu_h_low_rate']} GPU-h low, {p['gpu_h_measured_rate']} measured")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--births", required=True)
    ap.add_argument("--repeat", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scratch = pathlib.Path(a.out)
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    os.environ.update(HF_TOKEN="dryrun-no-network", HF_HUB_CACHE=str(scratch / "hf_cache"),
                      HF_HUB_DISABLE_TELEMETRY="1")
    print("== REAL")
    bj = real(pathlib.Path(a.bank), pathlib.Path(a.hf), pathlib.Path(a.births), pathlib.Path(a.repeat))
    print("== SCORE")
    score_checks()
    print("== JOB")
    world, tiny_out = job(pathlib.Path(a.hf), scratch)
    print("== FAIL")
    fails(world)
    print("== VERDICT")
    verdict_cases(scratch, tiny_out)
    print("== PROJECT")
    p = project(bj)
    (scratch / "dryrun_summary.json").write_text(json.dumps({"project": p, "checks": RESULTS}, indent=1))
    failed = [nm for nm, ok in RESULTS if not ok]
    print(f"{len(RESULTS)} checks, {len(failed)} failed: {failed}")
    assert not failed, failed
    print("M2_DRYRUN_OK")


if __name__ == "__main__":
    main()
