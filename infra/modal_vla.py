# GPU policy: only B200 / H200. Never H100, A100, L40S, or lower tier.
# Per project agreement — most powerful Modal GPU only.
"""Modal app for VLA experiments.

Architecture: cache once, train many.

    cache_vision   — One-time per dataset. Vision tower + projector over
                     LIBERO frames. Writes vision_tokens.pt + actions.pt +
                     states.pt + task/episode indices. Heavy (~$5).
    cache_slice    — One-time per substrate. Forwards cached vision tokens
                     through GemmaSlice(L_a..L_b), mean-pools, writes
                     pooled/L{a:02d}_{b:02d}.pt. Loads Gemma weights (~$1).
    train_probe    — Per (slice, hparams, seed). MLP on cached pooled
                     features. No Gemma weights touched (~$0.10 warm).
    eval_procrustes— Per substrate. SVD on pooled features vs target.
                     CPU only.

Entrypoints are thin parameterized wrappers. Spawn-based matrix variants
fan out across the 10-GPU Modal cap.

Volumes
    gemma-4-31b      read   — Gemma 4 31B weights (populated by other agents)
    ntm-vla-cache    rw     — vision_tokens, pooled features, indices
    ntm-vla-results  rw     — training results, eval JSON

GPU policy
    Vision/slice cache: H200 (need >60 GB for Gemma 4 31B bf16).
    Train probe:        H200 (small VRAM footprint, but H200 amortizes
                        cache hits cheaply; container warm-up = price flat).
    Procrustes eval:    CPU.
"""
from __future__ import annotations

import modal

from infra.image_base import vla_image_base, add_local_repo

APP_NAME = "ntm-vla"

# Cache pipeline image: shared base + datasets (for streaming LIBERO).
# numpy_constraint left empty → newest numpy (modal_vla doesn't use libero).
image = add_local_repo(
    vla_image_base().pip_install("datasets")
)

vol_gemma = modal.Volume.from_name("gemma-4-31b", create_if_missing=False)
vol_cache = modal.Volume.from_name("ntm-vla-cache", create_if_missing=True)
vol_results = modal.Volume.from_name("ntm-vla-results", create_if_missing=True)

VOLUMES = {
    "/vol/weights": vol_gemma,
    "/vol/cache":   vol_cache,
    "/vol/results": vol_results,
}
GEMMA = "/vol/weights"
CACHE = "/vol/cache"
RESULTS = "/vol/results"

hf_secret = modal.Secret.from_name("hf-token")
app = modal.App(APP_NAME, image=image, secrets=[hf_secret])


# ---------- Functions ----------

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 2)
def cache_vision(dataset: str = "libero_v1", num_chunks: int = 2000,
                 action_horizon: int = 10) -> str:
    """One-time: build LIBERO vision-token cache."""
    from src.vla.caching import cache_libero_vision_features
    out_dir = f"{CACHE}/{dataset}"
    cache_libero_vision_features(
        model_dir=GEMMA, out_dir=out_dir,
        num_chunks=num_chunks, action_horizon=action_horizon,
    )
    vol_cache.commit()
    return out_dir


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 2)
def cache_slice(slice_start: int, slice_end: int,
                dataset: str = "libero_v1") -> str:
    """One-time per substrate: build pooled-feature cache."""
    from src.vla.caching import cache_slice_pooled_features
    cache_dir = f"{CACHE}/{dataset}"
    out_path = cache_slice_pooled_features(
        cache_dir=cache_dir,
        out_dir=f"{cache_dir}/pooled",
        slice_start=slice_start, slice_end=slice_end,
        model_dir=GEMMA,
    )
    vol_cache.commit()
    return out_path


@app.function(
    gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 1,
    min_containers=0, scaledown_window=600,
)
def train_probe(slice_start: int, slice_end: int,
                dataset: str = "libero_v1",
                hidden_dim: int = 1024, epochs: int = 500,
                batch_size: int = 32, lr: float = 1e-3,
                weight_decay: float = 1.0, seed: int = 42,
                out_name: str | None = None) -> str:
    """Train MLP probe on cached pooled features.

    Loads /vol/cache/{dataset}/pooled/L{a:02d}_{b:02d}.pt + actions.pt.
    No Gemma weights touched. Saves checkpoint + metrics JSON.
    """
    from src.vla.train_baseline import train_from_cache
    if out_name is None:
        out_name = (f"L{slice_start:02d}_{slice_end:02d}"
                    f"_h{hidden_dim}_e{epochs}_s{seed}.json")
    cache_dir = f"{CACHE}/{dataset}"
    out_path = f"{RESULTS}/probe_train/{out_name}"
    train_from_cache(
        cache_dir=cache_dir, out_path=out_path,
        slice_start=slice_start, slice_end=slice_end,
        hidden_dim=hidden_dim, epochs=epochs, batch_size=batch_size,
        lr=lr, weight_decay=weight_decay, seed=seed,
    )
    vol_results.commit()
    return out_path


@app.function(volumes=VOLUMES, timeout=60 * 30)
def audit_actions(num_chunks: int = 500, action_horizon: int = 10) -> dict:
    """Print LIBERO action distribution stats. CPU only, ~$0.01.

    Required pre-flight for sim rollouts — tells us if actions are already
    normalized or need an inverse transform before env.step(). See [V20] G2.
    """
    from src.vla.caching import audit_libero_actions
    import json
    stats = audit_libero_actions(
        num_chunks=num_chunks, action_horizon=action_horizon,
    )
    out_path = f"{RESULTS}/audit/libero_actions.json"
    from pathlib import Path
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(stats, indent=2))
    vol_results.commit()
    return stats


@app.function(volumes=VOLUMES, timeout=60 * 30)
def eval_procrustes(slice_start: int, slice_end: int,
                    dataset: str = "libero_v1",
                    target: str = "actions") -> str:
    """Orthogonal Procrustes Discrepancy between pooled features and target.

    target = "actions" → flat action chunks; or path to reference features.
    Pure SVD, CPU.
    """
    from src.vla.probes.p_procrustes import run as run_procrustes
    cache_dir = f"{CACHE}/{dataset}"
    out_path = (f"{RESULTS}/procrustes/"
                f"L{slice_start:02d}_{slice_end:02d}_{target}.json")
    run_procrustes(
        cache_dir=cache_dir, out_path=out_path,
        slice_start=slice_start, slice_end=slice_end, target=target,
    )
    vol_results.commit()
    return out_path


# ---------- Entrypoints ----------

def _parse_specs(specs: str) -> list[tuple[int, int]]:
    """'24-29,30-35' → [(24, 29), (30, 35)]"""
    out = []
    for s in specs.split(","):
        s = s.strip()
        if not s:
            continue
        a, b = s.split("-")
        out.append((int(a), int(b)))
    return out


@app.local_entrypoint()
def audit(num_chunks: int = 500, action_horizon: int = 10):
    """CPU pre-flight: print LIBERO action distribution stats."""
    stats = audit_actions.remote(num_chunks=num_chunks,
                                 action_horizon=action_horizon)
    print(stats)


@app.local_entrypoint()
def cache(dataset: str = "libero_v1", num_chunks: int = 2000,
          action_horizon: int = 10):
    """One-time: build vision cache for a dataset."""
    print(cache_vision.remote(dataset=dataset, num_chunks=num_chunks,
                              action_horizon=action_horizon))


@app.local_entrypoint()
def slice(start: int, end: int, dataset: str = "libero_v1"):
    """One-time per slice: build pooled-feature cache."""
    print(cache_slice.remote(slice_start=start, slice_end=end, dataset=dataset))


@app.local_entrypoint()
def slices(specs: str, dataset: str = "libero_v1"):
    """Cache multiple slices in parallel. Example: --specs 24-29,30-35,36-41"""
    calls = [(s, e, cache_slice.spawn(slice_start=s, slice_end=e, dataset=dataset))
             for s, e in _parse_specs(specs)]
    for s, e, c in calls:
        print(f"L{s:02d}-L{e:02d}: {c.get()}")


@app.local_entrypoint()
def train(start: int, end: int,
          hidden_dim: int = 1024, epochs: int = 500,
          batch_size: int = 32, seed: int = 42,
          dataset: str = "libero_v1"):
    """Train one MLP probe on cached substrate."""
    print(train_probe.remote(
        slice_start=start, slice_end=end,
        hidden_dim=hidden_dim, epochs=epochs, batch_size=batch_size,
        seed=seed, dataset=dataset,
    ))


@app.local_entrypoint()
def train_matrix(specs: str,
                 hidden_dim: int = 1024, epochs: int = 500,
                 batch_size: int = 32, seed: int = 42,
                 dataset: str = "libero_v1"):
    """Train probes across slices in parallel."""
    calls = [(s, e, train_probe.spawn(
        slice_start=s, slice_end=e,
        hidden_dim=hidden_dim, epochs=epochs, batch_size=batch_size,
        seed=seed, dataset=dataset,
    )) for s, e in _parse_specs(specs)]
    for s, e, c in calls:
        print(f"L{s:02d}-L{e:02d}: {c.get()}")


@app.local_entrypoint()
def procrustes(start: int, end: int,
               target: str = "actions",
               dataset: str = "libero_v1"):
    """Procrustes eval for one substrate."""
    print(eval_procrustes.remote(
        slice_start=start, slice_end=end,
        target=target, dataset=dataset,
    ))


@app.local_entrypoint()
def procrustes_matrix(specs: str,
                      target: str = "actions",
                      dataset: str = "libero_v1"):
    """Procrustes eval across slices in parallel."""
    calls = [(s, e, eval_procrustes.spawn(
        slice_start=s, slice_end=e,
        target=target, dataset=dataset,
    )) for s, e in _parse_specs(specs)]
    for s, e, c in calls:
        print(f"L{s:02d}-L{e:02d}: {c.get()}")
