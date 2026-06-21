"""Modal entrypoint — Destroy-Direction Diagnostic (load-once, one container).

Spec: research/2026-05-27_destroy_direction_diagnostic_spec.md

    scripts/run_modal.sh infra.modal_destroy::preflight   # ~30s logic+arch check
    scripts/run_modal.sh infra.modal_destroy::smoke       # config #1, N=3, gates
    scripts/run_modal.sh infra.modal_destroy::full        # all 6, N=100

FAIL-FAST DESIGN (so a crash is located immediately, not after a blind cycle):
  * `preflight` exercises every cheap failure surface (image attach, imports,
    B200 arch, ckpt/stats files, slice load, ONE synthetic fwd+bwd through the
    real gradient-capture path) WITHOUT the dataset download — green in ~30s.
  * `_boot` is the ONLY load path; it fixes the order (slice/CUDA BEFORE any
    mujoco/EGL env — EGL-before-CUDA segfaults on B200) so it can't regress,
    and commits the OGBench download so re-runs are instant.
  * `_stage(...)` prints START before / OK after each step (flushed). The last
    START-without-OK localizes ANY crash, including a Python-less SIGSEGV.
  * image is set on the App once — functions can't forget it.

GPU: B200 (sm_100), torch 2.12.0/cu130 (recipe reused from the MPS worktree).
The "old ckpt on new torch -> 0% success" trap is a CLOSED-LOOP rollout effect
(per-step deltas compound over 1000 steps); this is OPEN-LOOP single-forward, so
df (a ratio of single-step gradient effects) is robust. A head-load sanity gate
(finite losses, printed) guards a catastrophic mismatch anyway.
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ntm-destroy-direction"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1-mesa-dri", "libglx-mesa0", "libegl1", "libglew2.2",
                 "libosmesa6", "ffmpeg")
    .pip_install("torch==2.12.0", extra_index_url="https://download.pytorch.org/whl/cu130")
    .pip_install(
        "transformers>=4.55", "accelerate", "safetensors", "h5py", "pyyaml",
        "numpy", "ogbench>=1.2.1", "gymnasium", "mujoco>=3.1.6",
        "dm_control>=1.0.20", "imageio", "imageio-ffmpeg",
    )
    .env({
        "PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1", "MUJOCO_GL": "egl",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OGBENCH_DATA_DIR": "/vol/data/ogbench",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    })
    .add_local_dir("src", "/repo/src")
    .add_local_dir("infra", "/repo/infra")
    .add_local_dir("configs", "/repo/configs")
    .add_local_dir("data", "/repo/data")
)

vol_data = modal.Volume.from_name("ntm-ogb-runs-data", create_if_missing=True)
vol_wts  = modal.Volume.from_name("gemma-4-31b",       create_if_missing=False)
vol_jit  = modal.Volume.from_name("ntm-ogb-torch-jit", create_if_missing=True)
VOLUMES = {"/vol/data": vol_data, "/vol/weights": vol_wts, "/vol/jit": vol_jit}

app = modal.App(APP_NAME, image=image)  # image on the App — functions inherit.

OUT_DIR = "/vol/data/diagnostics/destroy_direction"
CUBE_CKPT = "/vol/data/runs/phase1__E0_cube_double_iql_1L24_lr1e4__s42__20260428T1439Z/checkpoints/final.pt"
SCENE_CKPT = "/vol/data/runs/phase1__E0_scene_play_iql_1L24_lr1e4__s42__20260428T2123Z/checkpoints/final.pt"

# Grid: (task, substrate, head_mode, role). Exactly 6 (spec §5).
GRID = [
    ("cube",  "pretrained", "optimal", "PRIMARY"),
    ("scene", "pretrained", "optimal", "PRIMARY"),
    ("cube",  "pretrained", "random",  "robustness"),
    ("scene", "pretrained", "random",  "robustness"),
    ("cube",  "shuffled",   "random",  "CONTROL"),
    ("scene", "shuffled",   "random",  "CONTROL"),
]
TASK_CFG = {
    "cube":  ("configs/phase1__E0_cube_double_iql_1L24_lr1e4__s42.yaml", CUBE_CKPT),
    "scene": ("configs/phase1__E0_scene_play_iql_1L24_lr1e4__s42.yaml", SCENE_CKPT),
}


def _stage(msg: str) -> None:
    print(f"[stage] {msg}", flush=True)


def _arch_guard():
    """First executable check — fail loud if not B200 sm_100 with SASS."""
    import torch
    assert torch.cuda.is_available(), "no CUDA device"
    cap = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name(0)
    print(f"[stage] arch-guard: GPU={name} cap={cap} torch={torch.__version__}", flush=True)
    assert cap == (10, 0), f"expected B200 sm_100 (10,0), got {cap} on {name!r}"
    assert "sm_100" in " ".join(torch.cuda.get_arch_list()), "torch wheel lacks sm_100 SASS"
    os.chdir("/repo")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{cap[0]}{cap[1]}"
    return name


def _check_files():
    """Fail in seconds if a ckpt/stats/config path is wrong (not after a run)."""
    _stage("file-check: ckpts + stats + configs")
    for p in (CUBE_CKPT, SCENE_CKPT, "data/gemma_stats.pt",
              TASK_CFG["cube"][0], TASK_CFG["scene"][0]):
        assert os.path.exists(p), f"MISSING required artifact: {p}"
    _stage("file-check OK")


def _boot(dev: str):
    """The ONLY load path. Correct, un-reorderable order:
    slice (CUDA) BEFORE mujoco/EGL envs. Returns (slice, datasets, cfgs).
    Commits the OGBench download so every future run is instant."""
    import yaml
    from src.backbone import GemmaSlice
    from src.tasks.ogbench_iql_dataset import OGBenchIQLDataset

    cfgs = {t: yaml.safe_load(open(TASK_CFG[t][0])) for t in ("cube", "scene")}
    bb = cfgs["cube"]["backbone"]

    _stage(f"slice-load L{bb['start']}-{bb['end']} (CUDA init BEFORE any EGL env)")
    slice_pretrained = GemmaSlice(start=bb["start"], end=bb["end"],
                                  model_dir="/vol/weights").to(dev)
    _stage("slice-load OK")

    _stage("datasets (mujoco/EGL envs AFTER CUDA is live)")
    datasets = {t: (cfgs[t], OGBenchIQLDataset(cfgs[t]["env"]["dataset"]))
                for t in ("cube", "scene")}
    vol_data.commit()  # cache the OGBench download for all future runs
    _stage("datasets OK (+ committed to volume cache)")
    return slice_pretrained, datasets, cfgs


def _inject_slice(shell, sl):
    shell.shared_gemma = sl
    shell.enc_v.gemma = sl
    shell.enc_q.gemma = sl
    shell.enc_pi.gemma = sl


def _make_shell(slice_pretrained, cfg, ds, dev):
    """randomize=True => cheap random slice, NO disk read; inject the real one."""
    from src.agents.gemma_iql import GemmaIQL, IQLConfig
    shell = GemmaIQL(
        state_dim=ds.state_dim, action_dim=ds.action_dim, goal_dim=ds.goal_dim,
        cfg=IQLConfig(randomize_gemma=True),
        gemma_start=cfg["backbone"]["start"], gemma_end=cfg["backbone"]["end"],
        model_dir="/vol/weights", stats_path=cfg["stats_matcher"]["path"],
    ).to(dev)
    _inject_slice(shell, slice_pretrained)
    return shell


def _sampler_for(ds, dev):
    import numpy as np
    import torch

    def sample(cpu_gen):
        idx = torch.randint(0, len(ds), (1024,), generator=cpu_gen).numpy()
        s  = (ds.observations[idx] - ds.state_mean) / ds.state_std
        sp = (ds.next_obs[idx]     - ds.state_mean) / ds.state_std
        g  = np.broadcast_to((ds.goal - ds.goal_mean) / ds.goal_std, (1024, ds.goal.shape[0]))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a.astype(np.float32))).to(dev)
        return {"states": t(s), "actions": t(ds.actions[idx]), "rewards": t(ds.rewards[idx]),
                "next_states": t(sp), "goals": t(g), "masks": t(ds.masks[idx])}
    return sample


def _run(which: list[int], n_batches: int) -> dict:
    import copy
    import numpy as np
    import torch

    name = _arch_guard()
    dev = "cuda"
    _stage(f"run START which={which} N={n_batches}")
    from src.diagnostics import destroy_direction as dd

    slice_pretrained, datasets, cfgs = _boot(dev)

    _stage("build shells (shared pre-loaded slice)")
    shells = {t: _make_shell(slice_pretrained, *datasets[t], dev) for t in ("cube", "scene")}
    random_state = {
        t: copy.deepcopy({n: p.detach().clone()
                          for n, p in shells[t].named_parameters() if p.requires_grad})
        for t in shells
    }
    _stage("build shells OK")

    _stage("shuffled control slice (GATE S2)")
    sh = copy.deepcopy(slice_pretrained)
    gen = torch.Generator(device=dev).manual_seed(0)
    sh_params = dict(sh.named_parameters())
    for nm, p in slice_pretrained.named_parameters():
        flat = p.data.flatten()
        perm = torch.randperm(flat.numel(), generator=gen, device=dev)
        sh_params[nm].data = flat[perm].reshape(p.shape).contiguous()
        assert torch.allclose(sh_params[nm].data.float().mean(), p.data.float().mean(), atol=1e-4)
        assert torch.allclose(sh_params[nm].data.float().std(),  p.data.float().std(),  atol=1e-4)
    slice_shuffled = sh
    _stage("GATE S2 OK — shuffled matches per-matrix mean/std")

    def set_heads(shell, state):
        _, unexpected = shell.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected ckpt keys: {unexpected[:5]}"
        shell.q1_target.load_state_dict(shell.q1_head.state_dict())
        shell.q2_target.load_state_dict(shell.q2_head.state_dict())

    results = []
    for ci in which:
        task, substrate, head_mode, role = GRID[ci]
        shell = shells[task]
        _inject_slice(shell, slice_pretrained if substrate == "pretrained" else slice_shuffled)
        if head_mode == "optimal":
            ckpt = torch.load(TASK_CFG[task][1], map_location=dev, weights_only=False)["trainable"]
            set_heads(shell, ckpt)
        else:
            set_heads(shell, random_state[task])

        label = f"{task}/{substrate}/{head_mode}"
        sb = _sampler_for(datasets[task][1], dev)
        chk = sb(torch.Generator().manual_seed(0))
        with torch.no_grad():
            vl, cl, al = (shell.value_loss(chk).item(),
                          shell.critic_loss(chk).item(), shell.actor_loss(chk).item())
        assert all(np.isfinite([vl, cl, al])), f"non-finite loss after load: v={vl} c={cl} a={al}"
        _stage(f"config {ci} {label} ({role}) N={n_batches}  sanity v={vl:.4f} c={cl:.4f} a={al:.4f}")

        res = dd.run_config(shell, sb, n_batches=n_batches, device=dev, seed=42,
                            label=label, with_samples=(role == "PRIMARY"))
        res.update({"idx": ci, "task": task, "substrate": substrate,
                    "head_mode": head_mode, "role": role,
                    "sanity_losses": {"v": vl, "c": cl, "a": al}})
        _stage(f"config {ci} OK  df={res['df']:.4f}  "
               f"per_head={ {k: round(v,3) for k,v in res['df_per_head'].items()} }  "
               f"R_iso_gate={'PASS' if res['R_iso_gate_pass'] else 'FAIL'}")
        results.append(res)

    _stage("persist raw.npz + result.json")
    os.makedirs(OUT_DIR, exist_ok=True)
    _persist(results, n_batches, name)
    out = _summary(results, n_batches, name)
    vol_data.commit()
    _stage(f"run DONE  decision_df={out['decision_df']}  verdict={out['verdict']}")
    return out


def _persist(results, n_batches, gpu_name):
    import numpy as np
    from src.diagnostics.destroy_direction import HEADS
    nc = len(results)
    arr = lambda key: np.stack([np.stack([r[key][h] for h in HEADS]) for r in results])  # [nc,3,N]
    npz = {
        "config_labels": np.array([r["label"] for r in results]),
        "head_labels": np.array(list(HEADS)),
        "R_real": arr("R_real"), "R_iso": arr("R_iso"), "R_rand": arr("R_rand"),
        "df_per_config": np.array([r["df"] for r in results]),
        "df_per_config_per_head": np.array([[r["df_per_head"][h] for h in HEADS] for r in results]),
        "R_iso_gate_pass": np.array([r["R_iso_gate_pass"] for r in results]),
        "roles": np.array([r["role"] for r in results]),
    }
    npz["R_real_config"] = npz["R_real"].mean(axis=1)
    npz["R_iso_config"]  = npz["R_iso"].mean(axis=1)
    npz["R_rand_config"] = npz["R_rand"].mean(axis=1)
    npz["eps_grid"] = np.array([1e-2, 1e-3, 1e-4])
    prim = [r for r in results if r["role"] == "PRIMARY"]
    if prim:
        npz["R_real_eps"] = np.stack([r["eps_stability"] for r in prim])
        npz["sample_cos_gram"] = np.stack([r["sample_gram"] for r in prim])
        npz["sample_delta_gram"] = np.stack([r["sample_dgram"] for r in prim])
        npz["sample_task_labels"] = np.array([r["task"] for r in prim])
    np.savez(f"{OUT_DIR}/raw.npz", **npz)
    print(f"[stage] wrote {OUT_DIR}/raw.npz  ({nc} configs, N={n_batches})", flush=True)


def _summary(results, n_batches, gpu_name):
    """Apply the §1 pre-registered decision rule. No reinterpretation."""
    import json
    import shutil
    import subprocess
    by = {r["idx"]: r for r in results}
    cube_df = by[0]["df"] if 0 in by else None
    scene_df = by[1]["df"] if 1 in by else None
    decision_df = None
    verdict = "INCOMPLETE"
    if cube_df is not None and scene_df is not None:
        decision_df = (cube_df + scene_df) / 2
        verdict = ("GREENLIGHT" if decision_df <= 0.40
                   else "ABANDON" if decision_df >= 0.80 else "AMBIGUOUS")
    sha = (subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
           if shutil.which("git") else os.environ.get("GIT_SHA", "unknown"))
    out = {
        "spec": "research/2026-05-27_destroy_direction_diagnostic_spec.md",
        "commit": sha, "gpu": gpu_name, "B": 1024, "N_BATCHES": n_batches, "d": 5376,
        "image_note": "torch 2.12.0/cu130 on B200 (sm_100). Numerics trap is closed-loop "
                      "(rollout) only; this is open-loop single-forward -> df robust.",
        "head_tap_note": "df = mean over 3 slice taps (enc_v/enc_q/enc_pi); per-head reported "
                         "(spec single-H decomposes into 3; statistic unchanged).",
        "configs": [
            {"idx": r["idx"], "task": r["task"], "substrate": r["substrate"],
             "head_mode": r["head_mode"], "role": r["role"],
             "df": r["df"], "df_per_head": r["df_per_head"], "means": r["means"],
             "R_iso_gate_pass": r["R_iso_gate_pass"],
             "sanity_losses": r["sanity_losses"], "n_batches": n_batches}
            for r in results
        ],
        "decision_df": decision_df,
        "per_task_df": {"cube-double-task1": cube_df, "scene-play-task1": scene_df},
        "shuffled_control_df": {"cube-double-task1": by[4]["df"] if 4 in by else None,
                                "scene-play-task1": by[5]["df"] if 5 in by else None},
        "verdict": verdict,
        "raw_data": "raw.npz", "figures_dir": "figures/",
    }
    with open(f"{OUT_DIR}/result.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[stage] decision_df={decision_df}  verdict={verdict}", flush=True)
    return out


@app.function(volumes=VOLUMES, gpu="B200", timeout=900, retries=0)
def preflight() -> dict:
    """Fast (~30s) check of every cheap failure surface — NO dataset/env.
    Green => the only remaining surface for smoke/full is the data path."""
    import numpy as np
    import torch

    name = _arch_guard()
    dev = "cuda"
    _check_files()

    _stage("imports (agent/backbone/diagnostic)")
    from src.agents.gemma_iql import GemmaIQL, IQLConfig
    from src.backbone import GemmaSlice
    from src.diagnostics import destroy_direction as dd
    _stage("imports OK")

    _stage("slice-load (real weights, CUDA)")
    sl = GemmaSlice(start=24, end=24, model_dir="/vol/weights").to(dev)
    _stage("slice-load OK")

    _stage("synthetic agent + gradient-capture fwd/bwd (cube dims 37/5/37)")
    shell = GemmaIQL(state_dim=37, action_dim=5, goal_dim=37,
                     cfg=IQLConfig(randomize_gemma=True), gemma_start=24, gemma_end=24,
                     model_dir="/vol/weights", stats_path="data/gemma_stats.pt").to(dev)
    _inject_slice(shell, sl)
    B = 8
    rb = {"states": torch.randn(B, 37, device=dev), "actions": torch.randn(B, 5, device=dev),
          "rewards": torch.randn(B, device=dev), "next_states": torch.randn(B, 37, device=dev),
          "goals": torch.randn(B, 37, device=dev), "masks": torch.ones(B, device=dev)}
    hg = dd.grads_wrt_H(shell, rb)
    for h in dd.HEADS:
        H, g = hg[h]
        assert torch.isfinite(H).all() and torch.isfinite(g).all(), f"non-finite {h}"
        r_real = dd.R_real(H, g)
        r_iso = dd.R_iso(H, dd.make_rotation(H, torch.Generator(device=dev).manual_seed(0)))
        assert np.isfinite([r_real, r_iso]).all(), f"non-finite R for {h}"
        _stage(f"  head {h}: R_real={r_real:.4f} R_iso={r_iso:.4f} (iso<<real expected)")
    _stage("PREFLIGHT GREEN — image/imports/arch/files/slice/gradient all OK")
    return {"preflight": "GREEN", "gpu": name}


@app.function(volumes=VOLUMES, gpu="B200", timeout=3600, retries=0)
def smoke():
    """S4 — config #1 (cube/pretrained/optimal), N=3. Gate check before full."""
    return _run(which=[0], n_batches=3)


@app.function(volumes=VOLUMES, gpu="B200", timeout=3600, retries=0)
def full():
    """S5 — all 6 configs, N=100, one load-once container."""
    return _run(which=[0, 1, 2, 3, 4, 5], n_batches=100)
