"""Modal diagnostics app — forward-only probes. Reuses common.image (identical
definition ⇒ Modal reuses the cached build, no new image). The destroy-direction
probe shipped earlier in infra/modal_destroy.py; this hosts head_ablation and
future forward-only probes.

    scripts/run_modal.sh infra.modal_diagnostics::head_ablation_preflight
    scripts/run_modal.sh infra.modal_diagnostics::head_ablation_smoke
    scripts/run_modal.sh infra.modal_diagnostics::head_ablation_full

GPU B200. Forward-only (no optimizer/backward). §4 ranking analysis (Spearman)
and the verdict are LOCAL (scripts/plot_head_ablation.py) — the ranking files
stay on the laptop; this only produces raw.npz on GPU.
"""

from __future__ import annotations

import os

import modal

from src.diagnostics import common

APP_NAME = "ntm-diagnostics"
app = modal.App(APP_NAME, image=common.image)

OUT_DIR = common.OUT_BASE + "/head_ablation"

# Checkpoints (S0.2, verified). cube = L26 s1337 (the m1a/fig17 ranking source,
# best 88%); scene = L24 s42 (SOTA scene). final.pt = trained weights (config
# patching in .patched is irrelevant — we load only ckpt["trainable"]).
CUBE = dict(layer=26,
            ckpt="/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s1337__20260429T0750Z/checkpoints/final.pt",
            dataset="cube-double-play-singletask-task1-v0")
SCENE = dict(layer=24,
             ckpt="/vol/data/runs/phase1__E0_scene_play_iql_1L24_lr1e4__s42__20260428T2123Z/checkpoints/final.pt",
             dataset="scene-play-singletask-task1-v0")
TASKS = {"cube": CUBE, "scene": SCENE}


def _persist(results, n_states):
    import numpy as np
    tasks = list(results)
    npz = {
        "task_labels": np.array(tasks),
        "layers": np.array([results[t]["layer"] for t in tasks]),
        "n_heads": np.array([results[t]["n_heads"] for t in tasks]),
        "head_labels": np.array([[f"L{results[t]['layer']}.{h}" for h in range(results[t]["n_heads"])]
                                 for t in tasks]),
        "imp_per_state": np.stack([results[t]["imp_per_state"] for t in tasks]),  # [nt,32,ns]
        "imp_mean": np.stack([results[t]["imp_mean"] for t in tasks]),
        "head_norms": np.stack([results[t]["head_norms"] for t in tasks]),
        "dV": np.stack([results[t]["dV"] for t in tasks]),
        "dQ": np.stack([results[t]["dQ"] for t in tasks]),
        "noop_imp": np.array([results[t]["noop_imp"] for t in tasks]),
        "ablate_all_imp": np.array([results[t]["ablate_all_imp"] for t in tasks]),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(f"{OUT_DIR}/raw.npz", **npz)
    print(f"[stage] wrote {OUT_DIR}/raw.npz ({len(tasks)} tasks, n_states={n_states})", flush=True)


def _run(n_states: int, which: list | None = None) -> dict:
    import numpy as np
    from src.diagnostics import head_ablation as ha

    sel = which or list(TASKS)
    name = common.arch_guard()
    dev = "cuda"
    common.stage(f"run START n_states={n_states} tasks={sel}")

    # 1. slices FIRST (CUDA before any EGL env)
    common.stage(f"load slices {[TASKS[t]['layer'] for t in sel]} (CUDA before EGL)")
    slices = {t: common.load_slice(TASKS[t]["layer"], TASKS[t]["layer"], dev) for t in sel}
    # 2. datasets (mujoco/EGL) after CUDA is live
    common.stage("datasets")
    dss = {t: common.make_dataset(TASKS[t]["dataset"]) for t in sel}
    common.vol_data.commit()  # cache OGBench download

    results = {}
    for t in sel:
        common.stage(f"[{t}] build agent + load heads (L{TASKS[t]['layer']})")
        agent = common.build_agent(slices[t], dss[t], TASKS[t]["layer"], dev)
        common.load_heads(agent, TASKS[t]["ckpt"], dev)
        oproj = slices[t].layers[0].self_attn.o_proj
        n_heads = slices[t].cfg.num_attention_heads
        head_dim = oproj.weight.shape[1] // n_heads
        rng = np.random.default_rng(0)
        n = len(dss[t].observations)
        idx = rng.choice(n, size=min(n_states, n), replace=False)
        out = ha.head_importance(agent, oproj, n_heads, head_dim, dss[t], idx, dev)
        out.update(layer=TASKS[t]["layer"], n_heads=n_heads, head_dim=head_dim)
        common.stage(f"[{t}] OK  noop={out['noop_imp']:.2e}  ablate_all={out['ablate_all_imp']:.4f}  "
                     f"PR={ha.participation_ratio(out['imp_mean']):.2f}  "
                     f"max_imp_head=L{out['layer']}.{int(out['imp_mean'].argmax())} ({out['imp_mean'].max():.4f})")
        results[t] = out

    _persist(results, n_states)
    common.vol_data.commit()
    common.stage("run DONE — analysis/verdict is LOCAL (scripts/plot_head_ablation.py)")
    return {"tasks": list(results), "n_states": n_states, "gpu": name}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=900, retries=0)
def head_ablation_preflight() -> dict:
    """Fast (~30s) — arch + files + S2 selftest + slice + synthetic in-context
    ablation (hook fires, ablate-all >> single). NO dataset/env."""
    import torch
    from src.diagnostics import head_ablation as ha

    name = common.arch_guard()
    dev = "cuda"
    common.stage("file-check (ckpts + stats)")
    for p in (CUBE["ckpt"], SCENE["ckpt"], "data/gemma_stats.pt"):
        assert os.path.exists(p), f"MISSING required artifact: {p}"
    common.stage("GATE S2 selftest (PR/z/spearman)"); ha._selftest()
    common.stage("slice-load L26 (CUDA)")
    sl = common.load_slice(26, 26, dev)
    oproj = sl.layers[0].self_attn.o_proj
    n_heads = sl.cfg.num_attention_heads
    head_dim = oproj.weight.shape[1] // n_heads
    common.stage(f"n_heads={n_heads} head_dim={head_dim} (o_proj in={oproj.weight.shape[1]})")
    x = torch.randn(4, 2, sl.hidden_dim, device=dev)
    base = sl(x)
    h = oproj.register_forward_pre_hook(ha._ablate_pre_hook(0, head_dim)); d1 = (sl(x) - base).norm().item(); h.remove()
    h = oproj.register_forward_pre_hook(ha._ablate_pre_hook("all", head_dim)); dall = (sl(x) - base).norm().item(); h.remove()
    common.stage(f"synthetic ablation: head0 Δ={d1:.4f}  all Δ={dall:.4f} (all >> single expected)")
    assert d1 > 0 and dall > d1, "hook not affecting output, or ablate-all not > single"
    common.stage("PREFLIGHT GREEN — arch/files/S2/slice/ablation-hook all OK")
    return {"preflight": "GREEN", "gpu": name, "n_heads": n_heads, "head_dim": head_dim}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=3600, retries=0)
def head_ablation_smoke():
    """S4 — cube only, n_states=200; GATE S3 anchors must hold."""
    return _run(n_states=200, which=["cube"])


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=3600, retries=0)
def head_ablation_full():
    """S5 — cube + scene, n_states=10_000, one load-once container."""
    return _run(n_states=10_000)


# ============================ horizon-importance Phase 1 ====================
HORIZON_OUT = common.OUT_BASE + "/horizon_importance"
HORIZONS = [1, 5, 20, 100, 1000]


def _persist_horizon(results, n_starts, k_max):
    import numpy as np
    tasks = list(results)
    npz = {
        "task_labels": np.array(tasks),
        "n_heads": np.array([results[t]["div_mean"].shape[0] for t in tasks]),
        "horizons": np.array(results[tasks[0]]["horizons"]),
        "div_mean": np.stack([results[t]["div_mean"] for t in tasks]),       # [nt,H,K]
        "div": np.stack([results[t]["div"] for t in tasks]),                 # [nt,H,starts,K]
        "PR_of_k": np.stack([results[t]["PR_of_k"] for t in tasks]),         # [nt,K]
        "det": np.array([results[t]["det"] for t in tasks]),
        "noop": np.array([results[t]["noop"] for t in tasks]),
        "ablate_all": np.array([results[t]["ablate_all"] for t in tasks]),
        "n_starts": n_starts, "k_max": k_max,
    }
    os.makedirs(HORIZON_OUT, exist_ok=True)
    np.savez(f"{HORIZON_OUT}/raw.npz", **npz)
    print(f"[stage] wrote {HORIZON_OUT}/raw.npz ({len(tasks)} tasks)", flush=True)


def _run_horizon(n_starts: int, k_max: int, which: list) -> dict:
    import numpy as np
    from src.diagnostics import horizon_importance as hi

    common.arch_guard()
    dev = "cuda"
    common.stage(f"horizon START n_starts={n_starts} k_max={k_max} tasks={which}")
    common.stage(f"load slices {[TASKS[t]['layer'] for t in which]} (CUDA before EGL)")
    slices = {t: common.load_slice(TASKS[t]["layer"], TASKS[t]["layer"], dev) for t in which}
    common.stage("datasets")
    dss = {t: common.make_dataset(TASKS[t]["dataset"]) for t in which}
    common.vol_data.commit()

    horizons = [k for k in HORIZONS if k <= k_max]
    results = {}
    for t in which:
        common.stage(f"[{t}] build agent + load heads (L{TASKS[t]['layer']})")
        agent = common.build_agent(slices[t], dss[t], TASKS[t]["layer"], dev)
        common.load_heads(agent, TASKS[t]["ckpt"], dev)
        n_heads = slices[t].cfg.num_attention_heads
        common.stage(f"[{t}] rollout divergence: {n_heads} heads × {n_starts} starts × {k_max} steps")
        out = hi.phase1_divergence(agent, slices[t], dss[t], n_heads, n_starts, k_max, horizons, dev)
        out["PR_of_k"] = hi.pr_of_k(out["div_mean"])
        results[t] = out
        _persist_horizon(results, n_starts, k_max)   # save after EACH task (survives a later fail)
        common.vol_data.commit()
        common.stage(f"[{t}] OK gate={'PASS' if out['gate_ok'] else 'FAIL'} ({out['gate_msg']}) "
                     f"PR_of_k={np.round(out['PR_of_k'],1)}")
        assert out["gate_ok"], f"[{t}] GATE FAIL (data persisted first): {out['gate_msg']}"

    common.stage("horizon DONE — verdict/figs LOCAL (scripts/plot_horizon_importance.py)")
    return {"tasks": list(results), "n_starts": n_starts, "k_max": k_max}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=2 * 3600, retries=0)
def horizon_smoke():
    """S4 — cube, n_starts=5, k_max=100; determinism + anchors must hold."""
    return _run_horizon(n_starts=5, k_max=100, which=["cube"])


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=4 * 3600, retries=0)
def horizon_full():
    """S5 — cube + scene, n_starts=50, k_max=1000, one load-once container."""
    return _run_horizon(n_starts=50, k_max=1000, which=["cube", "scene"])


# ============================ fragility-null (matched-norm random) ==========
FRAG_OUT = common.OUT_BASE + "/fragility_null"
DOSE_HEADS = [18, 29, 30]   # top / median / bottom L26 head by fig17 C


def _run_fragility(n_start, heads, dose_heads, n_draws=3):
    import numpy as np
    from src.diagnostics import fragility_null as fn

    common.arch_guard()
    dev = "cuda"
    common.stage(f"fragility START n_start={n_start} heads={'all' if heads is None else heads}")
    common.stage("load slice L26 (CUDA before EGL)")
    sl = common.load_slice(CUBE["layer"], CUBE["layer"], dev)
    common.stage("dataset")
    ds = common.make_dataset(CUBE["dataset"])
    common.vol_data.commit()
    common.stage("build agent + load heads (L26)")
    agent = common.build_agent(sl, ds, CUBE["layer"], dev)
    common.load_heads(agent, CUBE["ckpt"], dev)
    n_heads = sl.cfg.num_attention_heads
    os.makedirs(FRAG_OUT, exist_ok=True)

    def persist(o):
        np.savez(f"{FRAG_OUT}/raw.npz",
                 heads=np.array(o["heads"]), base=o["base"], intact=o["intact"],
                 succ_ablate=o["succ_ablate"], succ_random=o["succ_random"],
                 drop_ablate=o["drop_ablate"], drop_random=o["drop_random"],
                 zero_drop=o["zero_drop"], big_drop=o["big_drop"],
                 dose_heads=np.array(o["dose_heads"]),
                 dose=np.array(o["dose"]) if o["dose"] else np.zeros((0,)),
                 norms=np.array(o["norms"]), n_start=n_start, n_draws=n_draws)
        common.vol_data.commit()

    def gate(zero_drop, big_drop, base):   # GATE S3 — fail fast BEFORE the head sweep
        common.stage(f"GATE S3: base={base:.1f} zero_drop={zero_drop:.3f} big_drop={big_drop:.3f}")
        assert abs(zero_drop) <= 1e-6, f"GATE S3 FAIL: zero-perturbation drop={zero_drop:.3e} ≠ 0"
        assert big_drop > 0.10, f"GATE S3 FAIL: 5× random barely dents (big_drop={big_drop:.3f})"
        assert base > 5.0, f"GATE S3 FAIL: base success {base:.1f} implausibly low (load?)"
        common.stage("GATE S3 PASS")

    def checkpoint(partial):               # persist after EACH head (Guardrail 6)
        persist(partial)
        common.stage(f"  persisted {len(partial['heads'])} heads")

    out = fn.run_fragility(agent, sl, ds, n_heads, n_start, n_draws, dev,
                           heads=heads, dose_heads=dose_heads, gate=gate, checkpoint=checkpoint)
    persist(out)  # final (includes dose-response)
    sel = fn.selectivity(out["drop_ablate"], out["drop_random"])
    common.stage(f"fragility OK base={out['base']:.1f} mean_drop_ablate={out['drop_ablate'].mean():.3f} "
                 f"mean_drop_random={out['drop_random'].mean():.3f} selectivity={sel:.2f}")
    common.stage("fragility DONE — verdict/figs LOCAL (scripts/plot_fragility_null.py)")
    return {"base": out["base"], "selectivity": sel, "n_start": n_start}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=3600, retries=0)
def fragility_smoke():
    """S4 — cube, 4 heads, n_start=5; anchors + pairing must hold."""
    return _run_fragility(n_start=5, heads=[18, 28, 5, 0], dose_heads=None)


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=4 * 3600, retries=0)
def fragility_full():
    """S5 — cube, all heads × {intact, ablate, random×3} paired over 50 starts + dose."""
    return _run_fragility(n_start=50, heads=None, dose_heads=DOSE_HEADS)


# ============================ control-subspace convergence ==================
# Spec: research/2026-05-28_control_subspace_convergence_spec.md
CS_OUT = common.OUT_BASE + "/control_subspace"
CS_LAYER = 26
CS_DATASET = CUBE["dataset"]
# 5 cube L26 seed-checkpoints (S0.2 VERIFIED on volume: final.pt loads; recorded
# success = best_eval.json best_success_rate — the canonical per-run record).
# NB: the spec PROSE quotes MPS-journal numbers (74/26/8/56/86/42 for 42/1337/99/
# 101/2024/7) which DIVERGE from the verified best_eval values below; per baseline
# discipline + spec §2/§3 ("use the verified recorded values") we use best_eval.
# Seed 7 from the prose does NOT exist on the volume → 5 seeds (spec §3 allows <6
# given ≥2 high + ≥2 low). Median verified success = 60 → HIGH {42,1337,101},
# LOW {99,2024}.
CS_SEEDS = [
    dict(seed=42,   success=96.0, ckpt="/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s42__20260429T0430Z/checkpoints/final.pt"),
    dict(seed=1337, success=88.0, ckpt="/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s1337__20260429T0750Z/checkpoints/final.pt"),
    dict(seed=101,  success=60.0, ckpt="/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s101__20260507T2326Z/checkpoints/final.pt"),
    dict(seed=99,   success=38.0, ckpt="/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s99__20260507T2326Z/checkpoints/final.pt"),
    dict(seed=2024, success=24.0, ckpt="/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s2024__20260429T0906Z/checkpoints/final.pt"),
]
N_STATES_EXTRACT = 5000
K_SAVE = 1024
CS_KSWEEP = [5, 10, 20, 50]   # + k_median (appended at validate from saved k_s)


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=900, retries=0)
def control_subspace_preflight() -> dict:
    """Fast (~40s) — arch + all 5 ckpts + stats + S1/S2 algebra selftest + slice
    load + a SYNTHETIC π-Jacobian (autograd grad → einsum Gram → eigh → U
    orthonormal). NO dataset/env. Catches import/path/grad/eig bugs instantly."""
    import torch
    from src.diagnostics import control_subspace as cs

    name = common.arch_guard()
    dev = "cuda"
    common.stage("file-check (5 ckpts + stats)")
    for sd in CS_SEEDS:
        assert os.path.exists(sd["ckpt"]), f"MISSING ckpt seed {sd['seed']}: {sd['ckpt']}"
    assert os.path.exists("data/gemma_stats.pt"), "MISSING data/gemma_stats.pt"
    common.stage("GATE S1/S2 algebra selftest"); cs._selftest()
    common.stage("slice-load L26 (CUDA)")
    sl = common.load_slice(CS_LAYER, CS_LAYER, dev)
    assert sl.hidden_dim == cs.D_EXPECT, f"hidden_dim {sl.hidden_dim} != d={cs.D_EXPECT}"
    common.stage("synthetic π-Jacobian → Gram → eigh")

    class _Fake:                       # exercise grad+einsum+eig path, no dataset
        action_dim = 4
        pi_head = torch.nn.Linear(64, 8).to(dev)
        enc_pi = staticmethod(lambda st, go: st)
    f = _Fake()
    states = torch.randn(16, 64, device=dev); goals = torch.zeros(16, 1, device=dev)
    G = cs.jacobian_gram(f, states, goals, f.action_dim, dev, chunk=8)
    assert G.shape == (64, 64) and torch.allclose(G, G.T, atol=1e-4), "G not symmetric"
    U, ev, ks, tr = cs.subspace_from_gram(G, k_save=8)
    I = U.T @ U
    assert torch.allclose(I, torch.eye(U.shape[1], device=dev), atol=1e-4), "U not orthonormal"
    assert (ev >= -1e-3).all() and 1 <= ks <= 8, f"bad spectrum k_s={ks}"
    common.stage(f"synthetic OK: G sym/psd, U^TU=I, k_s={ks} trace={tr:.3f}")
    common.stage("PREFLIGHT GREEN — arch/files/algebra/slice/jacobian-eig all OK")
    return {"preflight": "GREEN", "gpu": name, "n_seeds": len(CS_SEEDS)}


def _run_extract(n_states: int, seeds: list) -> dict:
    """S4 — per-seed π-Jacobian Gram → U_s/k_s. Slice loaded ONCE (frozen, shared);
    only interface+heads swap per seed. Same fixed states for all seeds (clean
    cross-seed comparison: same inputs, different g_s → different H_s)."""
    import numpy as np
    import torch
    from src.diagnostics import control_subspace as cs

    name = common.arch_guard()
    dev = "cuda"
    common.stage(f"extract START n_states={n_states} seeds={[s['seed'] for s in seeds]}")
    common.stage("load slice L26 (CUDA before EGL)")
    sl = common.load_slice(CS_LAYER, CS_LAYER, dev)
    assert sl.hidden_dim == cs.D_EXPECT, f"hidden_dim {sl.hidden_dim} != {cs.D_EXPECT}"
    common.stage("dataset")
    ds = common.make_dataset(CS_DATASET)
    common.vol_data.commit()
    common.stage("build agent (shared frozen slice)")
    agent = common.build_agent(sl, ds, CS_LAYER, dev)
    agent.eval()
    action_dim = ds.action_dim

    rng = np.random.default_rng(0)                 # SAME states for every seed
    idx = rng.choice(len(ds.observations), size=min(n_states, len(ds.observations)), replace=False)
    batch = common.make_batch(ds, idx, dev)
    states, goals = batch["states"], batch["goals"]
    common.stage(f"states={tuple(states.shape)} action_dim={action_dim}")

    os.makedirs(CS_OUT, exist_ok=True)
    Us, eigvals, k_s_list, traces, succ = [], [], [], [], []
    for sd in seeds:
        common.stage(f"[s{sd['seed']}] load heads")
        common.load_heads(agent, sd["ckpt"], dev)
        G = cs.jacobian_gram(agent, states, goals, action_dim, dev)
        U, ev, ks, tr = cs.subspace_from_gram(G, k_save=K_SAVE)
        I = U.T @ U
        assert torch.allclose(I, torch.eye(U.shape[1], device=dev), atol=1e-3), \
            f"[s{sd['seed']}] U not orthonormal"
        Us.append(U.float().cpu().numpy())
        eigvals.append(ev.float().cpu().numpy())
        k_s_list.append(ks); traces.append(tr); succ.append(sd["success"])
        common.stage(f"[s{sd['seed']}] OK  k_s={ks}  trace={tr:.3e}  "
                     f"top5_evr={np.round((ev[:5]/max(tr,1e-30)).float().cpu().numpy(),3)}")
        # persist incrementally (Guardrail 6 — never discard completed work)
        np.savez(f"{CS_OUT}/extract.npz",
                 seeds=np.array([s["seed"] for s in seeds[:len(Us)]]),
                 success=np.array(succ), k_s=np.array(k_s_list), trace=np.array(traces),
                 U_all=np.stack(Us), eigvals=np.stack(eigvals),
                 d=cs.D_EXPECT, action_dim=action_dim, n_states=int(states.shape[0]),
                 k_save=K_SAVE)
        common.vol_data.commit()

    k_median = int(np.median(k_s_list))
    common.stage(f"extract DONE — k_s={k_s_list} k_median={k_median}  → {CS_OUT}/extract.npz")
    return {"seeds": [s["seed"] for s in seeds], "k_s": k_s_list, "k_median": k_median, "gpu": name}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=2 * 3600, retries=0)
def control_subspace_extract_smoke():
    """S4 smoke — 2 seeds (1 high + 1 low), n_states=200; orthonormality + eig."""
    return _run_extract(n_states=200, seeds=[CS_SEEDS[0], CS_SEEDS[-1]])


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=2 * 3600, retries=0)
def control_subspace_extract():
    """S4 full — all 5 seeds, n_states=5000, one load-once container."""
    return _run_extract(n_states=N_STATES_EXTRACT, seeds=CS_SEEDS)


def _run_validate(n_start: int, n_random: int = 3) -> dict:
    """S5 — the METRIC GATE. On the highest-success seed (s42): paired rollouts
    projecting H onto the complement of U_s(k) vs a matched-rank random subspace,
    swept over k (incl. k_median from saved k_s). GATE S5: removing U_s crashes
    success AND random removal does not. Persist BEFORE the assert (horizon lesson:
    never discard paid rollouts behind a gate)."""
    import numpy as np
    import torch
    from src.diagnostics import control_subspace as cs
    from src.diagnostics import fragility_null as fn

    name = common.arch_guard()
    dev = "cuda"
    common.stage(f"validate START n_start={n_start} n_random={n_random}")
    common.stage("load slice L26 (CUDA before EGL)")
    sl = common.load_slice(CS_LAYER, CS_LAYER, dev)
    common.stage("dataset")
    ds = common.make_dataset(CS_DATASET)
    common.vol_data.commit()

    # validation seed = highest recorded success
    vseed = max(CS_SEEDS, key=lambda s: s["success"])
    common.stage(f"build agent + load heads (validation seed s{vseed['seed']}, succ={vseed['success']})")
    agent = common.build_agent(sl, ds, CS_LAYER, dev)
    common.load_heads(agent, vseed["ckpt"], dev)

    z = np.load(f"{CS_OUT}/extract.npz")           # use the SAME saved U (reproducible)
    sdlist = [int(x) for x in z["seeds"]]
    i = sdlist.index(vseed["seed"])
    U_full = torch.tensor(z["U_all"][i], device=dev, dtype=torch.float32)   # (d,K)
    d = U_full.shape[0]
    assert d == cs.D_EXPECT, f"saved d={d} != {cs.D_EXPECT}"
    k_median = int(np.median(z["k_s"]))
    ks = sorted(set(CS_KSWEEP + [k_median]))
    common.stage(f"k_sweep={ks} (k_median={k_median}); saved U for s{vseed['seed']} K={U_full.shape[1]}")
    assert max(ks) <= U_full.shape[1], f"k_median {k_median} > K_SAVE {U_full.shape[1]} — re-extract bigger"

    enc = agent.enc_pi

    def ev(U):
        hk = enc.register_forward_hook(cs.project_out_hook(U))
        s, _ = fn._eval(agent, ds, n_start, dev)
        hk.remove()
        return s

    intact, base = fn._eval(agent, ds, n_start, dev)
    base_frac = float(intact.mean())
    zero = ev(U_full[:, :0])                        # 0-dim anchor (identity)
    zero_drop = float((intact - zero).mean())
    common.stage(f"base={base:.1f}% base_frac={base_frac:.3f} zero_drop={zero_drop:.4f}")

    os.makedirs(CS_OUT, exist_ok=True)
    succ_us, succ_rand = {}, {}

    def persist():
        np.savez(f"{CS_OUT}/validate.npz",
                 vseed=vseed["seed"], ks=np.array(sorted(succ_us)),
                 intact=intact, base=base, base_frac=base_frac, zero_drop=zero_drop,
                 succ_us=np.stack([succ_us[k] for k in sorted(succ_us)]),
                 succ_rand=np.stack([succ_rand[k] for k in sorted(succ_us)]),
                 drop_us=np.array([float((intact - succ_us[k]).mean()) for k in sorted(succ_us)]),
                 drop_rand=np.array([float((intact - succ_rand[k].mean(0)).mean()) for k in sorted(succ_us)]),
                 k_median=k_median, n_start=n_start, n_random=n_random)
        common.vol_data.commit()

    for k in ks:
        succ_us[k] = ev(U_full[:, :k])
        draws = []
        for r in range(n_random):
            gen = torch.Generator(device=dev).manual_seed(1000 + r)
            draws.append(ev(cs.random_orthonormal(d, k, gen, dev)))
        succ_rand[k] = np.stack(draws)
        du = float((intact - succ_us[k]).mean()); dr = float((intact - succ_rand[k].mean(0)).mean())
        persist()                                  # after EACH k (paid)
        common.stage(f"  k={k:>4}  drop_Us={du:.3f}  drop_rand={dr:.3f}  (base_frac={base_frac:.3f})")

    # ---- GATE S5 (after persist) ----
    drop_us = {k: float((intact - succ_us[k]).mean()) for k in ks}
    drop_rand = {k: float((intact - succ_rand[k].mean(0)).mean()) for k in ks}
    crash = 0.5 * base_frac
    passing = [k for k in ks if drop_us[k] >= crash and drop_rand[k] <= 0.5 * drop_us[k]]
    control_rank = min(passing) if passing else -1
    gate_ok = len(passing) > 0 and abs(zero_drop) <= 1e-6
    msg = (f"control_rank={control_rank} crash_thr={crash:.3f} "
           f"drop_us={ {k: round(drop_us[k],3) for k in ks} } "
           f"drop_rand={ {k: round(drop_rand[k],3) for k in ks} } zero_drop={zero_drop:.4f}")
    common.stage(f"GATE S5 {'PASS' if gate_ok else 'FAIL'}: {msg}")
    assert gate_ok, ("GATE S5 FAIL (data persisted): U_s removal must crash success "
                     "AND random must not — " + msg)
    common.stage("validate DONE — cross-seed analysis/figs LOCAL (scripts/plot_control_subspace.py)")
    return {"vseed": vseed["seed"], "control_rank": control_rank, "base": base,
            "drop_us": drop_us, "drop_rand": drop_rand, "gpu": name}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=2 * 3600, retries=0)
def control_subspace_validate_smoke():
    """S5 smoke — s42, n_start=5, anchors + projection-hook + pairing must hold."""
    return _run_validate(n_start=5, n_random=1)


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=4 * 3600, retries=0)
def control_subspace_validate():
    """S5 full — s42, n_start=50 paired, n_random=3, k-sweep incl k_median."""
    return _run_validate(n_start=50, n_random=3)


# ============================ control-subspace DECODE ======================
# Spec: research/2026-05-28_control_subspace_decode_spec.md  (forward-only)
CD_OUT = common.OUT_BASE + "/control_decode"
CD_EXTRACT = CS_OUT + "/extract.npz"   # saved per-seed U_s (d×K) from convergence probe


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=900, retries=0)
def control_decode_inspect() -> dict:
    """S0.4 — dump the cube-double observation construction so we can map
    indices → named task variables. Prints ogbench's observation source + a
    sample obs + privileged info keys/shapes."""
    import inspect
    import numpy as np
    common.arch_guard()
    common.stage("dataset (cube-double)")
    ds = common.make_dataset(CS_DATASET)
    env = ds.env
    uw = env.unwrapped
    common.stage(f"obs_dim={ds.state_dim} goal_dim={ds.goal_dim} action_dim={ds.action_dim} "
                 f"unwrapped={type(uw).__name__}")
    # find the observation-construction method on the env class hierarchy
    for meth in ("compute_observation", "get_observation", "_get_obs", "_compute_obs",
                 "_get_observation", "get_obs"):
        fn = getattr(uw, meth, None)
        if fn is not None:
            common.stage(f"--- source of {type(uw).__name__}.{meth} ---")
            try:
                print(inspect.getsource(fn), flush=True)
            except OSError:
                print("(no source)", flush=True)
            break
    obs, info = env.reset(seed=0)
    obs = np.asarray(obs, dtype=np.float32)
    common.stage(f"sample obs (shape={obs.shape}):")
    print(np.array2string(obs, precision=3, max_line_width=200), flush=True)
    common.stage("info keys + shapes:")
    for k, v in sorted(info.items()):
        a = np.asarray(v)
        print(f"   {k:42s} shape={a.shape} {np.array2string(a.reshape(-1)[:6], precision=3)}", flush=True)
    # also dump any *_keys / ob_keys attribute describing layout
    for attr in ("ob_keys", "_ob_keys", "observation_keys", "_obs_keys", "state_keys"):
        if hasattr(uw, attr):
            common.stage(f"{attr} = {getattr(uw, attr)}")
    return {"obs_dim": ds.state_dim, "goal_dim": ds.goal_dim}


CD_SEEDS = CS_SEEDS                 # same 5 cube L26 seeds + verified success
CD_N = 8000                         # shared states (§5)
CD_N_RANDOM = 5                     # matched-rank random subspaces for chance
CD_K = 5                            # control_rank from the convergence probe


def _run_decode(N: int, seeds: list, n_random: int = CD_N_RANDOM) -> dict:
    """S4/S5 — FORWARD-ONLY. Same fixed N states for every seed; z_s = H_s @ U_s[:,:5];
    matched-rank random projections z'_s = H_s @ R_{s,r} for chance. Persist
    projections + raw states + goal (CCA/R²/verdict are LOCAL). No backward, no
    rollouts. Slice loaded ONCE (frozen, shared)."""
    import numpy as np
    import torch
    from src.diagnostics import control_subspace as cs

    name = common.arch_guard()
    dev = "cuda"
    common.stage(f"decode START N={N} seeds={[s['seed'] for s in seeds]} n_random={n_random}")
    common.stage("load slice L26 (CUDA before EGL)")
    sl = common.load_slice(CS_LAYER, CS_LAYER, dev)
    common.stage("dataset")
    ds = common.make_dataset(CS_DATASET)
    common.vol_data.commit()
    common.stage("build agent (shared frozen slice)")
    agent = common.build_agent(sl, ds, CS_LAYER, dev)
    agent.eval()
    d = sl.hidden_dim
    assert d == cs.D_EXPECT, f"d {d} != {cs.D_EXPECT}"

    rng = np.random.default_rng(0)                       # SAME states for all seeds
    idx = rng.choice(len(ds.observations), size=min(N, len(ds.observations)), replace=False)
    states_raw = ds.observations[idx].astype(np.float32)  # (N,37) for named vars
    goal = ds.goal.astype(np.float32)

    # saved U_s from the convergence probe (on the volume)
    z = np.load(CD_EXTRACT)
    ex_seeds = [int(x) for x in z["seeds"]]
    common.stage(f"loaded U_all {z['U_all'].shape} from {CD_EXTRACT} (using top-{CD_K})")

    os.makedirs(CD_OUT, exist_ok=True)
    Nf = len(idx)
    bs = 1000
    z_all, zr_all, done = [], [], []
    for sd in seeds:
        common.stage(f"[s{sd['seed']}] load heads + forward {Nf} states")
        common.load_heads(agent, sd["ckpt"], dev)
        U5 = torch.tensor(z["U_all"][ex_seeds.index(sd["seed"])][:, :CD_K], device=dev, dtype=torch.float32)
        # per-seed independent random subspaces (matched rank) for chance
        Rs = []
        for r in range(n_random):
            g = torch.Generator(device=dev).manual_seed(10_000 * sd["seed"] + r)
            Rs.append(cs.random_orthonormal(d, CD_K, g, dev))
        zc = np.zeros((Nf, CD_K), np.float32)
        zr = np.zeros((n_random, Nf, CD_K), np.float32)
        with torch.no_grad():
            for b in range(0, Nf, bs):
                bidx = idx[b:b + bs]
                batch = common.make_batch(ds, bidx, dev)
                H = agent.enc_pi(batch["states"], batch["goals"])     # (b,d) fp32
                zc[b:b + bs] = (H @ U5).float().cpu().numpy()
                for r in range(n_random):
                    zr[r, b:b + bs] = (H @ Rs[r]).float().cpu().numpy()
        assert np.isfinite(zc).all() and np.isfinite(zr).all(), f"[s{sd['seed']}] non-finite z"
        z_all.append(zc); zr_all.append(zr); done.append(sd["seed"])
        np.savez(f"{CD_OUT}/raw.npz",                    # persist incrementally
                 seeds=np.array(done),
                 success=np.array([s["success"] for s in seeds[:len(done)]]),
                 z=np.stack(z_all), z_rand=np.stack(zr_all),
                 states_raw=states_raw, goal=goal, N=Nf, k=CD_K, n_random=n_random)
        common.vol_data.commit()
        common.stage(f"[s{sd['seed']}] OK  z std={zc.std():.3f}  z_rand std={zr.std():.3f}")

    common.stage(f"decode DONE — analysis/verdict LOCAL (scripts/plot_control_decode.py) → {CD_OUT}/raw.npz")
    return {"seeds": done, "N": Nf, "gpu": name}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=1800, retries=0)
def control_decode_smoke():
    """S4 smoke — 1 high + 1 low seed, N=200; forward + persist + finite."""
    return _run_decode(N=200, seeds=[CD_SEEDS[0], CD_SEEDS[-1]], n_random=2)


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=2 * 3600, retries=0)
def control_decode_full():
    """S5 full — all 5 seeds, N=8000 shared states, n_random=5."""
    return _run_decode(N=CD_N, seeds=CD_SEEDS, n_random=CD_N_RANDOM)


# ============================ transfer-mechanism (substrate dissociation) ===
# Spec: research/2026-05-28_transfer_mechanism_spec.md  (forward-only, 3 substrates)
TM_OUT = common.OUT_BASE + "/transfer_mechanism"
TM_LAM_GRID = [1.0, 10.0, 100.0, 1000.0, 10000.0]
TM_JL_DIM = 256
TM_SEED_P = 0          # fixed shared input-projection seed (Guardrail 4)


def _tm_substrates(which, dev):
    """pretrained / random(NC1) / shuffled — same shape, only substrate differs."""
    from src.backbone import GemmaSlice
    from src.diagnostics import transfer_mechanism as tm
    out = {}
    if "pretrained" in which:
        out["pretrained"] = common.load_slice(CS_LAYER, CS_LAYER, dev)
    if "random" in which:
        out["random"] = GemmaSlice(start=CS_LAYER, end=CS_LAYER, model_dir="/vol/weights",
                                   randomize=True).to(dev)
    if "shuffled" in which:
        out["shuffled"] = tm.shuffle_slice_(common.load_slice(CS_LAYER, CS_LAYER, dev), seed=0)
    return out


def _tm_pick_lambda(H, y, grid):
    """held-out λ sweep (train 0:64% → val 64:80%); test slice (80:100%) untouched."""
    from src.diagnostics import transfer_mechanism as tm
    n = len(H); v = int(n * 0.8); k = int(n * 0.64)
    best = None
    for lam in grid:
        r = tm.ridge_multi(H[:v], {"y": y[:v]}, lam, split=k / v)["y"]
        if best is None or r > best[1]:
            best = (lam, r)
    return best[0], best[1]


def _run_transfer(N, which_sub, do_seeds) -> dict:
    import numpy as np
    import torch
    from src.diagnostics import transfer_mechanism as tm

    name = common.arch_guard(); dev = "cuda"
    common.stage(f"transfer START N={N} substrates={which_sub} seeds={do_seeds}")
    common.stage("load substrates (CUDA before EGL)")
    subs = _tm_substrates(which_sub, dev)
    hidden = subs[list(subs)[0]].hidden_dim
    common.stage("dataset"); ds = common.make_dataset(CS_DATASET); common.vol_data.commit()
    stats = torch.load("data/gemma_stats.pt", weights_only=False, map_location="cpu")
    fixed = tm.FixedInterface(ds.state_dim, ds.goal_dim, hidden,
                              stats["mean_ref"], stats["std_ref"], seed=TM_SEED_P).to(dev)

    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds.observations), size=min(N, len(ds.observations)), replace=False)
    Nf = len(idx)
    obs_s = ds.observations[idx].astype(np.float32); goal = ds.goal.astype(np.float32)
    rtg = tm.compute_rtg(ds.rewards, ds.terminals, gamma=0.99)
    steps = tm.steps_to_end(ds.terminals)
    targets, eps = tm.build_targets(obs_s, goal, rtg[idx], steps[idx])
    common.stage(f"targets={list(targets)} eps={eps:.3f} N={Nf}")

    bs = 1000
    @torch.no_grad()
    def forward_sub(sub):
        H = np.zeros((Nf, hidden), np.float32)
        for b in range(0, Nf, bs):
            batch = common.make_batch(ds, idx[b:b + bs], dev)
            H[b:b + bs] = tm.forward_H(sub, fixed, batch["states"], batch["goals"]).cpu().numpy()
        return H

    os.makedirs(TM_OUT, exist_ok=True)
    # JL projection for local audit (shared, seeded)
    gj = torch.Generator().manual_seed(123)
    JL = (torch.randn(hidden, TM_JL_DIM, generator=gj) * hidden ** -0.5).numpy().astype(np.float32)

    R2 = {}; H_jl = {}
    hpre_sub = "pretrained" if "pretrained" in subs else list(subs)[0]
    Hpre = forward_sub(subs[hpre_sub])
    lam, lam_val = _tm_pick_lambda(Hpre, targets["RTG"], TM_LAM_GRID)
    common.stage(f"λ={lam} (val R²(RTG)={lam_val:.3f})")
    shuffle_null = float(tm.ridge_multi(Hpre, {"RTG": targets["RTG"]}, lam,
                                        perm=rng.permutation(Nf))["RTG"])

    state = {"seeds": np.array([s["seed"] for s in CS_SEEDS]),
             "success": np.array([s["success"] for s in CS_SEEDS]),
             "targets": np.array(list(targets)), "eps": eps, "lam": lam,
             "shuffle_null": shuffle_null, "N": Nf, "P_seed": TM_SEED_P}

    def persist():
        np.savez(f"{TM_OUT}/raw.npz", **state,
                 **{f"R2__{sub}": np.array([R2[sub].get(t, np.nan) for t in targets]) for sub in R2},
                 **{f"Hjl__{sub}": H_jl[sub] for sub in H_jl},
                 target_labels=np.array(list(targets)),
                 targets_data=np.concatenate([targets[t] for t in targets], 1),
                 target_dims=np.array([targets[t].shape[1] for t in targets]),
                 **{k: v for k, v in seed_R2.items()})
        common.vol_data.commit()

    seed_R2 = {}
    for sub in subs:
        H = Hpre if sub == hpre_sub else forward_sub(subs[sub])
        R2[sub] = tm.ridge_multi(H, targets, lam)
        H_jl[sub] = H @ JL
        persist()
        common.stage(f"[{sub}] R²: " + "  ".join(f"{t}={R2[sub][t]:.2f}" for t in targets))

    # ---- across-seed variance leg (each seed's OWN trained interface) ----
    if do_seeds:
        @torch.no_grad()
        def forward_seed(agent):
            H = np.zeros((Nf, hidden), np.float32)
            for b in range(0, Nf, bs):
                batch = common.make_batch(ds, idx[b:b + bs], dev)
                H[b:b + bs] = agent.enc_pi(batch["states"], batch["goals"]).cpu().numpy()
            return H
        agent = common.build_agent(subs["pretrained"], ds, CS_LAYER, dev)
        ctrl = {t: targets[t] for t in tm.CONTROL_TARGETS}
        for sd in CS_SEEDS:
            common.load_heads(agent, sd["ckpt"], dev)
            r = tm.ridge_multi(forward_seed(agent), ctrl, lam)
            seed_R2[f"seedR2__{sd['seed']}"] = np.array([r[t] for t in tm.CONTROL_TARGETS])
            persist()
            common.stage(f"[seed s{sd['seed']} succ={sd['success']}] control R²: "
                         + "  ".join(f"{t}={r[t]:.2f}" for t in tm.CONTROL_TARGETS))

    persist()
    common.stage(f"transfer DONE — verdict/figs LOCAL (scripts/plot_transfer_mechanism.py) → {TM_OUT}/raw.npz")
    return {"substrates": list(R2), "lam": lam, "shuffle_null": shuffle_null, "gpu": name}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=1800, retries=0)
def transfer_preflight() -> dict:
    """S0.2/S2/S3 — 3 substrates load + S2 selftest + a tiny forward through each +
    anchor sanity (trivial joint_vel decodes from all 3). NO seeds."""
    import numpy as np, torch
    from src.diagnostics import transfer_mechanism as tm
    name = common.arch_guard(); dev = "cuda"
    common.stage("GATE S2 selftest"); tm._selftest()
    assert os.path.exists("data/gemma_stats.pt"), "MISSING data/gemma_stats.pt"
    for sd in CS_SEEDS:
        assert os.path.exists(sd["ckpt"]), f"MISSING seed ckpt {sd['ckpt']}"
    common.stage("load 3 substrates"); subs = _tm_substrates(["pretrained", "random", "shuffled"], dev)
    common.stage("dataset"); ds = common.make_dataset(CS_DATASET)
    stats = torch.load("data/gemma_stats.pt", weights_only=False, map_location="cpu")
    fixed = tm.FixedInterface(ds.state_dim, ds.goal_dim, subs["pretrained"].hidden_dim,
                              stats["mean_ref"], stats["std_ref"], seed=0).to(dev)
    idx = np.random.default_rng(0).choice(len(ds.observations), 600, replace=False)
    batch = common.make_batch(ds, idx, dev)
    jv = ds.observations[idx][:, 6:12].astype(np.float32)    # joint_vel (trivial)
    for sub in subs:
        H = tm.forward_H(subs[sub], fixed, batch["states"], batch["goals"]).cpu().numpy()
        assert np.isfinite(H).all() and H.shape == (600, subs[sub].hidden_dim), f"{sub} H bad"
        r = tm.ridge_multi(H, {"jv": jv}, 100.0)["jv"]
        common.stage(f"[{sub}] joint_vel R²={r:.3f}  (anchor: must be >0.5 for all)")
        assert r > 0.5, f"GATE S3 FAIL: trivial joint_vel R²={r:.3f} not decodable from {sub}"
    common.stage("PREFLIGHT GREEN — 3 substrates load, forward finite, trivial decodes from all")
    return {"preflight": "GREEN", "gpu": name}


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=2 * 3600, retries=0)
def transfer_smoke():
    """S4 — pretrained + random, N=500, no seeds; anchors + gap."""
    return _run_transfer(N=500, which_sub=["pretrained", "random"], do_seeds=False)


@app.function(volumes=common.VOLUMES, gpu="B200", timeout=3 * 3600, retries=0)
def transfer_full():
    """S5 — 3 substrates × all targets + 5 seed-checkpoints (control quantities)."""
    return _run_transfer(N=8000, which_sub=["pretrained", "random", "shuffled"], do_seeds=True)
