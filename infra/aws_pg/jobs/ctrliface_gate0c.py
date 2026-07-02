"""CTRLIFACE Gate 0c — DATA + PROCESSOR + ROLLOUT-API plumbing (§9.0 part 3, comprehensive).

π0.5's forward needs `observation.language.tokens`, produced by the lerobot PROCESSOR that
tokenizes the `task` string (make_pre_post_processors). This job resolves the ENTIRE remaining
recipe in one shot — dumping lerobot 0.5.2 SOURCE first (ground truth), then attempting the real
recipe — so the discovery/rollout jobs copy an exact, verified path:
  A. policy + backbone (d, 18 layers).
  B. LeRobotDataset(HuggingFaceVLA/libero) + delta_timestamps (dump lerobot's resolver source +
     policy delta indices) → one RAW batch (keys).
  C. Build preprocessor via make_pre_post_processors; apply to the batch (keys AFTER → confirm
     observation.language.tokens appears); forward → flow loss → grad-flow on backbone L9 →
     n_prefix, d, grad_norm (the Gram wiring on REAL data).
  D. select_action + determinism under a fixed seed; postprocessor.
  E. Dump the eval ROLLOUT function source + env-factory signature (for the ablation-rollout harness).

  ./infra/aws_pg/pg run infra.aws_pg.jobs.ctrliface_gate0c --type g6e.8xlarge,p5.4xlarge \
      --no-weights --s3-prefix results/ctrliface_gate0c --budget-min 60
"""
import argparse
import importlib
import importlib.util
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
                    "git python3-dev build-essential libgl1 libglib2.0-0 libegl1"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "lerobot[libero,pi] @ git+https://github.com/huggingface/lerobot.git"], check=True)


def _src(obj, limit=8000):
    return inspect.getsource(obj)[:limit]


def _get_submodule(root, dotted):
    m = root
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


def _find_and_dump(rep, key, modname, name_substrs):
    """Dump source of module-level functions whose name matches any substr (rollout/eval API)."""
    if importlib.util.find_spec(modname) is None:
        rep[key] = {modname: "MISSING"}
        return
    m = importlib.import_module(modname)
    d = {}
    for n, obj in inspect.getmembers(m, inspect.isfunction):
        if any(s in n.lower() for s in name_substrs):
            d[n] = {"sig": str(inspect.signature(obj)), "src": _src(obj)}
    rep[key] = {modname: d}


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

    # --- Stage E FIRST (source dumps = ground truth, cheap, no GPU) ---
    _find_and_dump(rep, "eval_api", "lerobot.scripts.eval", ("rollout", "eval_policy", "eval_main"))
    _find_and_dump(rep, "env_factory", "lerobot.envs.factory", ("make_env", "make_single"))
    _find_and_dump(rep, "processor_factory", "lerobot.policies.factory",
                   ("make_pre_post", "make_processor", "processor"))
    from lerobot.policies.factory import make_pre_post_processors
    rep["make_pre_post_sig"] = str(inspect.signature(make_pre_post_processors))
    _write()

    # --- Stage A: policy + backbone ---
    policy = PI05Policy.from_pretrained(POLICY_REPO).to("cuda").eval()
    cfg = policy.config
    backbone = _get_submodule(policy, BACKBONE_PATH)
    layers = backbone.layers
    d = int(next(layers[0].parameters()).shape[-1])
    rep["n_layers"], rep["d"] = len(layers), d
    rep["policy_public_methods"] = [n for n in dir(policy)
                                    if not n.startswith("_") and callable(getattr(policy, n))][:60]
    rep["obs_delta_indices"] = getattr(cfg, "observation_delta_indices", None)
    rep["act_delta_indices"] = getattr(cfg, "action_delta_indices", None)
    _write()

    # --- Stage B: dataset + delta_timestamps + raw batch ---
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(a.dataset)
    rep["fps"] = meta.fps
    rep["dataset_feature_keys"] = list(meta.features.keys())
    rep["n_tasks"] = len(getattr(meta, "tasks", []) or [])
    rep["sample_tasks"] = list(getattr(meta, "tasks", []) or [])[:20]
    fps = meta.fps
    dt = {}
    if rep["act_delta_indices"] is not None:
        dt["action"] = [i / fps for i in rep["act_delta_indices"]]
    if rep["obs_delta_indices"] is not None:
        for k in meta.features:
            if k.startswith("observation"):
                dt[k] = [i / fps for i in rep["obs_delta_indices"]]
    rep["delta_timestamps"] = dt
    ds = LeRobotDataset(a.dataset, delta_timestamps=dt or None)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True, num_workers=2)
    raw = next(iter(loader))
    rep["raw_batch_keys"] = {k: (list(v.shape) if torch.is_tensor(v) else str(type(v)))
                             for k, v in raw.items()}
    _write()

    # --- Stage C: processor → forward → grad-flow on real data ---
    pre, post = make_pre_post_processors(policy_cfg=policy, pretrained_path=POLICY_REPO,
                                         dataset_stats=meta.stats)
    batch = pre(raw)
    rep["post_processor_batch_keys"] = {k: (list(v.shape) if torch.is_tensor(v) else str(type(v)))
                                        for k, v in batch.items()}
    rep["has_language_tokens_after_pre"] = "observation.language.tokens" in batch
    _write()

    from infra.pg.ctrliface_run import capture_grad_hook
    store = {}
    h = layers[PROBE_L].register_forward_hook(capture_grad_hook(store))
    policy.zero_grad(set_to_none=True)
    with torch.enable_grad():
        fwd = policy.forward(batch)
        loss = fwd[0] if isinstance(fwd, tuple) else (fwd["loss"] if isinstance(fwd, dict) else fwd)
        assert loss.requires_grad, "real-batch loss has no grad"
        loss.backward()
    h.remove()
    hs = store["h"]
    rep["real_forward"] = {"loss": float(loss.item()), "h_L_shape": list(hs.shape),
                           "n_prefix": int(hs.shape[1]), "d": int(hs.shape[-1]),
                           "grad_finite": bool(torch.isfinite(hs.grad).all()),
                           "grad_norm": float(hs.grad.norm().item())}
    assert hs.grad is not None and rep["real_forward"]["grad_finite"], "real-data grad bad"
    _write()

    # --- Stage D: select_action + seed determinism ---
    one = pre({k: (v[:1] if torch.is_tensor(v) else v[:1]) for k, v in raw.items()})
    rep["select_action_sig"] = str(inspect.signature(policy.select_action))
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
    rep["select_action"] = {"shape": list(a1.shape),
                            "deterministic_under_seed": bool(torch.allclose(a1, a2)),
                            "max_abs_diff": float((a1 - a2).abs().max().item())}
    rep["has_predict_action_chunk"] = hasattr(policy, "predict_action_chunk")
    _write()

    print("GATE0C_OK", json.dumps({"n_prefix": rep["real_forward"]["n_prefix"], "d": rep["d"],
                                   "grad_norm": rep["real_forward"]["grad_norm"],
                                   "lang_tokens_after_pre": rep["has_language_tokens_after_pre"],
                                   "select_action_deterministic": rep["select_action"]["deterministic_under_seed"],
                                   "eval_api_fns": list(rep.get("eval_api", {}).get("lerobot.scripts.eval", {}).keys())},
                                  default=str))


if __name__ == "__main__":
    main()
