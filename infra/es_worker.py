"""Phase 2 ES — fitness evaluator + per-generation advancer.

Vanilla ES (Salimans 2017) with antithetic sampling on per-head mask μ ∈ R^D
where D = total Q heads in the frozen Gemma slice (32 heads/layer × num layers
in the slice; for L24-29 → D=192).

NOT EGGROLL: rank-r perturbations apply to matrix-shaped weights, not
scalar-per-head masks. D=192 is small; vanilla ES is the right tool.

See plan: research/2026-04-27_ogbench_antmaze_medium_spike_plan.md §9.

Antithetic convention
---------------------
Population size N must be even. For pop_idx i ∈ [0, N):
  pair_id = i // 2          ∈ [0, N/2)
  sign_id = i %  2          ∈ {0, 1}
  mask_seed = generation * MULT + pair_id   (depends on PAIR, not pop_idx)
  ε derived from mask_seed; both members of a pair share the same ε.
  pop_idx = 2*p     uses +ε
  pop_idx = 2*p + 1 uses -ε
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import registry

ES_SIGMA = 0.1
ES_LR = 0.05
ES_STATE_DIR = Path("/vol/data/runs")
SEED_MULT = 1_000_003   # large prime; collision-safe

# Default — overridden at parent ES run init by reading backbone config.
# Gemma 4 31B: 32 Q heads/layer × 6 layers (L24-29) = 192. Confirmed via HF config.
DEFAULT_N_HEADS = 192


def _eps_for_pair(pair_id: int, generation: int, n_heads: int) -> np.ndarray:
    """Deterministic ε ~ N(0, I_n_heads) from (generation, pair_id)."""
    seed = generation * SEED_MULT + pair_id
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n_heads)


def _mask_for_pop_idx(
    mu: np.ndarray, generation: int, pop_idx: int, sigma: float = ES_SIGMA,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build the binary head-keep mask for a single population member.

    Returns (alpha_continuous, binary_mask, pair_id) — pair_id needed by the
    advance step to reconstruct ε.
    """
    pair_id = pop_idx // 2
    sign_id = pop_idx % 2
    eps = _eps_for_pair(pair_id, generation, mu.shape[0])
    sign = +1.0 if sign_id == 0 else -1.0
    alpha = mu + sign * sigma * eps
    binary = (1.0 / (1.0 + np.exp(-alpha))) > 0.5
    return alpha, binary, pair_id


# ---------- ES state I/O ----------

def state_path(run_id: str) -> Path:
    return ES_STATE_DIR / run_id / "es_state.npz"


def init_es_state(
    run_id: str, *, n_heads: int, max_gen: int, sigma: float = ES_SIGMA,
    lr: float = ES_LR,
) -> None:
    """One-time init at parent ES run submission. Persists μ, σ, lr, max_gen,
    n_heads. Called by orchestrator when phase2_es run is first dispatched."""
    p = state_path(run_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        mu=np.zeros(n_heads, dtype=np.float64),
        sigma=np.array([sigma], dtype=np.float64),
        lr=np.array([lr], dtype=np.float64),
        n_heads=np.array([n_heads], dtype=np.int64),
        generation=np.array([0], dtype=np.int64),
        max_gen=np.array([max_gen], dtype=np.int64),
    )


def load_es_state(run_id: str) -> dict:
    p = state_path(run_id)
    if not p.exists():
        raise FileNotFoundError(f"ES state not initialised: {p}")
    return dict(np.load(p))


def save_es_state(run_id: str, state: dict) -> None:
    p = state_path(run_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **state)


# ---------- Fitness eval (Modal worker) ----------

def score_mask(*, run_id: str, generation: int, pop_idx: int, mask_seed: int) -> float:
    """Single fitness eval. Loads parent ES state + Phase 1 adapter ckpt,
    applies head-mask hook, runs N rollout episodes, returns success rate.

    Persists result to es_evals row in registry.

    The actual head-ablation forward + rollout is delegated to
    ``src.ablation_eval.eval_with_head_mask`` so this module stays pure
    (numpy + registry only) and testable without Gemma.
    """
    parent = registry.get_run(run_id)
    if parent is None:
        raise KeyError(run_id)

    state = load_es_state(run_id)
    mu = state["mu"]
    n_heads = int(state["n_heads"][0])
    sigma = float(state["sigma"][0])
    assert mu.shape[0] == n_heads, (
        f"mu shape {mu.shape} != n_heads {n_heads}"
    )

    _alpha, binary_mask, _pair_id = _mask_for_pop_idx(
        mu, generation=generation, pop_idx=pop_idx, sigma=sigma,
    )

    # Phase-1 adapter ckpt path: parent.parent_run_id is the Phase-1 run that
    # produced the trained adapter we ablate against.
    if parent.get("parent_run_id") is None:
        registry.update_es_eval(
            run_id=run_id, generation=generation, pop_idx=pop_idx,
            status="failed", completed_at=int(time.time()),
        )
        raise ValueError(
            f"phase2_es run {run_id} has no parent_run_id (Phase-1 adapter source)"
        )
    phase1_ckpt = (
        Path("/vol/data/runs") / parent["parent_run_id"]
        / "checkpoints" / "last.pt"
    )

    n_episodes = int(parent.get("n_eval_episodes", 50))

    from src.ablation_eval import eval_with_head_mask  # type: ignore

    fitness = eval_with_head_mask(
        phase1_ckpt=phase1_ckpt,
        head_mask=binary_mask,
        n_episodes=n_episodes,
    )

    registry.update_es_eval(
        run_id=run_id, generation=generation, pop_idx=pop_idx,
        status="completed", fitness=float(fitness),
        completed_at=int(time.time()),
    )
    return float(fitness)


# ---------- ES update (orchestrator) ----------

def advance_generation(parent_row, generation: int, evals: list) -> None:
    """All evals for `generation` are completed. Compute ES update,
    persist new μ, queue next generation's pending rows OR mark completed."""
    fitnesses_by_pop = {e["pop_idx"]: e["fitness"] for e in evals}

    pop_indices = sorted(fitnesses_by_pop.keys())
    if pop_indices != list(range(len(pop_indices))):
        registry.update_run(
            parent_row["id"], status="failed",
            error_msg=f"non-contiguous pop_idx in gen {generation}: {pop_indices[:5]}...",
        )
        return

    fitnesses = np.array(
        [fitnesses_by_pop[i] for i in pop_indices], dtype=np.float64
    )
    if np.isnan(fitnesses).any():
        registry.update_run(
            parent_row["id"], status="failed",
            error_msg=f"NaN fitness in generation {generation}",
        )
        return

    state = load_es_state(parent_row["id"])
    mu = state["mu"]
    sigma = float(state["sigma"][0])
    lr = float(state["lr"][0])
    n_heads = int(state["n_heads"][0])
    max_gen = int(state["max_gen"][0])

    N = len(fitnesses)
    if N % 2 != 0:
        registry.update_run(
            parent_row["id"], status="failed",
            error_msg=f"odd population size {N}; antithetic requires even",
        )
        return
    n_pairs = N // 2

    # Reconstruct ε once per pair (NOT per pop_idx).
    eps_pairs = np.stack([
        _eps_for_pair(p, generation, n_heads) for p in range(n_pairs)
    ])  # [n_pairs, n_heads]

    # Antithetic gradient estimator:
    #   grad ≈ (1 / (N σ)) · Σ_{p} [ F(+ε_p) - F(-ε_p) ] / 2 · ε_p
    # equivalent to centered-fitness with paired signs.
    F_plus = fitnesses[0::2]   # pop_idx 2p
    F_minus = fitnesses[1::2]  # pop_idx 2p+1
    F_diff = (F_plus - F_minus) * 0.5  # [n_pairs]
    grad = (F_diff[:, None] * eps_pairs).sum(axis=0) / (n_pairs * sigma)

    mu_next = mu + lr * grad

    state["mu"] = mu_next
    state["generation"] = np.array([generation + 1], dtype=np.int64)
    save_es_state(parent_row["id"], state)

    # G2: per-generation history file (paper-blocking — μ trajectory).
    # Naming standard §6: gen_NNNN.npz includes run_id + parent_run_id.
    history_dir = ES_STATE_DIR / parent_row["id"] / "es_history"
    history_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        history_dir / f"gen_{generation:04d}.npz",
        run_id=str(parent_row["id"]),
        parent_run_id=str(parent_row["parent_run_id"] or ""),
        generation=int(generation),
        mu=mu,                        # μ used to GENERATE this gen's perturbations
        mu_next=mu_next,              # μ AFTER this gen's update
        sigma=float(sigma),
        lr=float(lr),
        n_heads=int(n_heads),
        fitness=fitnesses,            # [N], indexed by pop_idx
        wall_clock_utc=__import__("datetime").datetime.utcnow().isoformat() + "Z",
    )

    if generation + 1 >= max_gen:
        registry.update_run(
            parent_row["id"], status="completed",
            completed_at=int(time.time()),
        )
        return

    # Queue next generation.
    for pop_idx in range(N):
        pair_id = pop_idx // 2
        registry.insert_es_eval(
            run_id=parent_row["id"],
            generation=generation + 1, pop_idx=pop_idx,
            mask_seed=(generation + 1) * SEED_MULT + pair_id,
        )
