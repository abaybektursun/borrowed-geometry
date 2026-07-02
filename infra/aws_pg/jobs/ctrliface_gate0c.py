"""CTRLIFACE Gate 0c — DATA plumbing preflight (§9.0 part 3): nail the demo-dataset →
forward/backward → action path on ONE real batch, so the discovery job's Gram estimation runs on
REAL (obs→action) demos (not synthetic). Staged WRITE-AS-YOU-GO; fail-loud science asserts.

Discovers/verifies:
  A. Build the demo dataset `HuggingFaceVLA/libero` (the training set per the model card) as a
     LeRobotDataset with the policy's required delta_timestamps (action chunk horizon). Print one
     batch's keys/shapes + dataset fps + episode/suite metadata (for the discovery/confirm split).
  B. REAL-batch forward → flow-matching loss → backward via a capture hook on backbone layer 9:
     assert ∂loss/∂h_L finite (the Gram wiring on real data, not the Gate-0b synthetic batch).
  C. `select_action` on a one-frame batch: action shape + DETERMINISM under a fixed torch seed
     (the noise-controlled proxy needs seeded reproducibility of the flow sampler).

  ./infra/aws_pg/pg run infra.aws_pg.jobs.ctrliface_gate0c --type g6e.8xlarge,p5.4xlarge \
      --no-weights --s3-prefix results/ctrliface_gate0c --budget-min 55
"""
import argparse
import importlib
import inspect
import json
import pathlib
import subprocess
import sys

POLICY_REPO = "lerobot/pi05_libero_finetuned"
DATASET_REPO = "HuggingFaceVLA/libero"
BACKBONE_PATH = "model.paligemma_with_expert.paligemma.model.language_model"
PROBE_L = 9


def _install():
    subprocess.run(["bash", "-lc",
                    "apt-get update -y && DEBIAN_FRONTEND=noninteractive apt-get install -y "
                    "git python3-dev build-essential libgl1 libglib2.0-0"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "lerobot[libero,pi] @ git+https://github.com/huggingface/lerobot.git"], check=True)


def _get_submodule(root, dotted):
    m = root
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


def _to_cuda(batch):
    import torch
    out = {}
    for k, v in batch.items():
        out[k] = v.to("cuda") if torch.is_tensor(v) else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default=DATASET_REPO)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {"policy": POLICY_REPO, "dataset": a.dataset}

    def _write():
        (out / "gate0c.json").write_text(json.dumps(rep, indent=2, default=str))

    _install()
    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    import torch
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    policy = PI05Policy.from_pretrained(POLICY_REPO).to("cuda").eval()
    cfg = policy.config

    # --- Stage A: dataset + delta_timestamps → one batch ---
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(a.dataset)
    rep["dataset_fps"] = meta.fps
    rep["dataset_features"] = {k: {"dtype": str(v.get("dtype")), "shape": list(v.get("shape", []))}
                               for k, v in meta.features.items()}
    rep["dataset_total_episodes"] = getattr(meta, "total_episodes", None)
    rep["dataset_tasks"] = list(getattr(meta, "tasks", []) or [])[:40]

    # delta_timestamps: the policy exposes obs/action delta INDICES; convert to seconds via fps.
    fps = meta.fps
    dt = {}
    obs_idx = getattr(cfg, "observation_delta_indices", None)
    act_idx = getattr(cfg, "action_delta_indices", None)
    rep["observation_delta_indices"] = obs_idx
    rep["action_delta_indices"] = act_idx
    # action key(s) get the action horizon; obs keys get the obs history (often just [0]).
    if act_idx is not None:
        dt["action"] = [i / fps for i in act_idx]
    if obs_idx is not None:
        for k in meta.features:
            if k.startswith("observation"):
                dt[k] = [i / fps for i in obs_idx]
    rep["delta_timestamps"] = dt
    _write()

    ds = LeRobotDataset(a.dataset, delta_timestamps=dt or None)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True, num_workers=2)
    raw = next(iter(loader))
    rep["batch_keys"] = {k: (list(v.shape) if torch.is_tensor(v) else str(type(v)))
                         for k, v in raw.items()}
    _write()

    batch = _to_cuda(raw)

    # --- Stage B: REAL-batch forward → loss → grad-flow on backbone layer 9 ---
    from infra.pg.ctrliface_run import capture_grad_hook
    layer = _get_submodule(policy, BACKBONE_PATH).layers[PROBE_L]
    store = {}
    h = layer.register_forward_hook(capture_grad_hook(store))
    policy.zero_grad(set_to_none=True)
    with torch.enable_grad():
        fwd = policy.forward(batch)
        loss = fwd[0] if isinstance(fwd, tuple) else (fwd["loss"] if isinstance(fwd, dict) else fwd)
        assert loss.requires_grad, "real-batch loss has no grad"
        loss.backward()
    h.remove()
    hs = store["h"]
    rep["real_forward"] = {
        "loss": float(loss.item()),
        "h_L_shape": list(hs.shape),
        "n_prefix": int(hs.shape[1]),
        "d": int(hs.shape[-1]),
        "grad_finite": bool(torch.isfinite(hs.grad).all()),
        "grad_norm": float(hs.grad.norm().item()),
    }
    assert hs.grad is not None and rep["real_forward"]["grad_finite"], "real-data grad bad"
    _write()

    # --- Stage C: select_action shape + determinism under a fixed seed ---
    one = {k: (v[:1] if torch.is_tensor(v) else v[:1]) for k, v in batch.items()}
    sig = str(inspect.signature(policy.select_action))
    rep["select_action_sig"] = sig
    torch.manual_seed(0)
    if hasattr(policy, "reset"):
        policy.reset()
    with torch.no_grad():
        a1 = policy.select_action(one)
    torch.manual_seed(0)
    if hasattr(policy, "reset"):
        policy.reset()
    with torch.no_grad():
        a2 = policy.select_action(one)
    rep["select_action"] = {
        "action_shape": list(a1.shape),
        "deterministic_under_seed": bool(torch.allclose(a1, a2)),
        "max_abs_diff_same_seed": float((a1 - a2).abs().max().item()),
    }
    # also expose whether a full-chunk predictor exists (better proxy target than one step)
    rep["has_predict_action_chunk"] = hasattr(policy, "predict_action_chunk")
    if rep["has_predict_action_chunk"]:
        rep["predict_action_chunk_sig"] = str(inspect.signature(policy.predict_action_chunk))
    _write()

    print("GATE0C_OK", json.dumps({k: rep[k] for k in
          ("dataset_fps", "delta_timestamps", "real_forward", "select_action",
           "has_predict_action_chunk")}, default=str))


if __name__ == "__main__":
    main()
