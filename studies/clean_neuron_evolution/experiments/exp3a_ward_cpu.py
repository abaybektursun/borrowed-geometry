"""Stage 0 (Zero-GPU CPU) Validation: Clusterer-free Ward trajectory geometry
vs. Random Twins and Distinct-Token Twins on OLMo-3-1025-7B 640-pole bank.

Tests on recount2/arrays.npz (640 poles x 16 checkpoints x 50 exemplars) +
t15 surface tokens & document IDs:
  (a) Birth-order statistic `b` (fraction of poles where main cluster is older)
      for Ward bipartitions vs. random twins and distinct-token twins.
  (b) Out-of-sample threshold-free sup-F hinge-break excess `delta_birth_rand`
      and `delta_birth_dt` (fit Ward & detect t_b on D_cluster, evaluate on D_eval).
  (c) Out-of-sample split-half stability (25/25 split of 50 exemplars into
      D_cluster vs D_eval): ARI(OOS nearest-centroid, independent D_eval Ward)
      vs. random-twin null baseline.

Writes canonical StageSummary JSON to:
  studies/clean_neuron_evolution/results/exp3a_ward_cpu_summary.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from studies.clean_neuron_evolution.lib.banks import (
    DEFAULT_RECOUNT2_DIR,
    DEFAULT_W3_GRID_DIR,
    load_recount2_arrays,
    load_t15_exemplar_metadata,
    parse_pole_label,
)
from studies.clean_neuron_evolution.lib.schema import StageSummary
from studies.clean_neuron_evolution.lib.stats import (
    atomic_write_json,
    bh_fdr,
    hierarchical_bootstrap_ci,
)
from studies.clean_neuron_evolution.lib.ward_geometry import (
    adjusted_rand_index,
    assign_nearest_centroid,
    evaluate_hinge_break_at,
    sample_distinct_token_twins,
    sample_random_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)


def _split_25_25_doc_disjoint(
    doc_ids: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Split 50 exemplars into ~25/25 D_cluster and D_eval keeping docs disjoint."""
    rng = np.random.default_rng(seed)
    doc_to_idxs: Dict[int, List[int]] = {}
    for i, d in enumerate(doc_ids.tolist()):
        doc_to_idxs.setdefault(int(d), []).append(i)

    docs = list(doc_to_idxs.keys())
    rng.shuffle(docs)
    # Sort descending by multiplicity? No: random order with greedy balance hits 25/25
    clu: List[int] = []
    ev: List[int] = []
    for d in docs:
        idxs = doc_to_idxs[d]
        if len(clu) <= len(ev):
            clu.extend(idxs)
        else:
            ev.extend(idxs)

    clu.sort()
    ev.sort()
    return np.asarray(clu, dtype=np.int64), np.asarray(ev, dtype=np.int64)


def _threshold_birth_ckpt(y_med: np.ndarray, q999: np.ndarray) -> int:
    """First checkpoint t with y_med[t] >= q999[t] for >= 2 consecutive steps."""
    T = y_med.shape[0]
    present = y_med >= q999
    for t in range(T - 1):
        if present[t] and present[t + 1]:
            return int(t)
    if present[T - 1]:
        return int(T - 1)
    return int(T)


def _birth_order_outcome(
    y_traj: np.ndarray,
    q999: np.ndarray,
    g0: np.ndarray,
    g1: np.ndarray,
    mode: str = "sup_f",
) -> Tuple[float, bool]:
    """Return (older_main_score, is_non_tie) for a bipartition (g0, g1).

    Main cluster = higher final-checkpoint (t=15) median signed activation.
    Score = 1.0 if t_birth(main) < t_birth(other), 0.0 if >, 0.5 if tied.
    """
    m0 = np.median(y_traj[:, g0], axis=1)
    m1 = np.median(y_traj[:, g1], axis=1)
    if float(m0[-1]) >= float(m1[-1]):
        m_main, m_other = m0, m1
    else:
        m_main, m_other = m1, m0

    if mode == "sup_f":
        _, tb_main = sup_f_hinge_break(m_main)
        _, tb_other = sup_f_hinge_break(m_other)
    else:
        tb_main = _threshold_birth_ckpt(m_main, q999)
        tb_other = _threshold_birth_ckpt(m_other, q999)

    if tb_main < tb_other:
        return 1.0, True
    if tb_main > tb_other:
        return 0.0, True
    return 0.5, False


def run_exp3a_ward_cpu(
    recount2_dir: Path = DEFAULT_RECOUNT2_DIR,
    w3_grid_dir: Path = DEFAULT_W3_GRID_DIR,
    out_path: Path = Path(
        "studies/clean_neuron_evolution/results/exp3a_ward_cpu_summary.json"
    ),
    n_twin_draws: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
) -> StageSummary:
    """Run Stage 0 CPU Ward geometry & structured-twin validation on 640 OLMo-3 poles."""
    bank = load_recount2_arrays(recount2_dir)
    meta = load_t15_exemplar_metadata(w3_grid_dir)

    poles: List[str] = bank["poles"]
    if meta["poles"] != poles:
        raise RuntimeError("Pole ordering mismatch between arrays.npz and t15 contexts.jsonl")

    a_signed: np.ndarray = bank["a_signed"]  # [16, 640, 50], fp32
    q999: np.ndarray = bank["q999"]          # [16, 640], fp32
    doc_ids: np.ndarray = meta["doc_ids"]    # [640, 50], int64
    tokens: np.ndarray = meta["tokens"]      # [640, 50], object (str)

    n_ckpts, n_poles, n_ex = a_signed.shape

    # Per-pole neuron IDs (layer, neuron) and modal doc IDs for hierarchical bootstrap
    neuron_ids_pole: List[str] = []
    primary_doc_pole: List[int] = []

    # (a) Birth-order statistic b (full 50-exemplar Ward bipartition)
    b_real_supf_all: List[float] = []
    b_real_supf_nontie: List[float] = []
    b_rand_supf_all: List[float] = []
    b_dt_supf_all: List[float] = []

    b_real_thr_all: List[float] = []
    b_real_thr_nontie: List[float] = []
    b_rand_thr_all: List[float] = []
    b_dt_thr_all: List[float] = []
    valid_b_nids: List[str] = []
    valid_b_docs: List[int] = []

    # (b) Out-of-sample sup-F hinge-break excess on D_eval
    delta_rand_fixed: List[float] = []
    delta_dt_fixed: List[float] = []
    f_real_fixed_list: List[float] = []
    f_rand_fixed_list: List[float] = []
    f_dt_fixed_list: List[float] = []

    delta_rand_supf: List[float] = []
    delta_dt_supf: List[float] = []
    pvals_dt_fixed: List[float] = []
    pvals_rand_fixed: List[float] = []

    # Tracking neuron & doc IDs for cluster-level observations
    clu_neuron_ids: List[str] = []
    clu_doc_ids: List[int] = []

    # (c) Out-of-sample split-half stability (25/25 D_cluster vs D_eval)
    ari_oos_list: List[float] = []
    ari_null_list: List[float] = []
    centroid_cos_list: List[float] = []

    n_doc_disjoint_ok = 0

    for p in range(n_poles):
        parsed = parse_pole_label(poles[p])
        nid = f"L{parsed.layer:02d}N{parsed.neuron}"
        neuron_ids_pole.append(nid)
        primary_doc_pole.append(int(doc_ids[p, 0]))

        y_p = a_signed[:, p, :].astype(np.float64)       # [16, 50]
        q_p = np.maximum(q999[:, p].astype(np.float64), 1e-6)  # [16]
        # Trajectory feature matrix for Ward: normalized by q999 per checkpoint
        X_full = (y_p / q_p[:, None]).T                  # [50, 16]
        toks_p = tokens[p].tolist()

        # --- (a) Full-50 Ward bipartition birth-order statistic ---
        labels_full, _ = ward_cluster_fit(X_full, n_clusters=2, normalize=True)
        g0_full = np.nonzero(labels_full == 0)[0]
        g1_full = np.nonzero(labels_full == 1)[0]

        if g0_full.size >= 2 and g1_full.size >= 2:
            valid_b_nids.append(nid)
            valid_b_docs.append(int(doc_ids[p, 0]))
            sc_s, nt_s = _birth_order_outcome(y_p, q_p, g0_full, g1_full, mode="sup_f")
            b_real_supf_all.append(sc_s)
            if nt_s:
                b_real_supf_nontie.append(sc_s)

            sc_t, nt_t = _birth_order_outcome(y_p, q_p, g0_full, g1_full, mode="thr")
            b_real_thr_all.append(sc_t)
            if nt_t:
                b_real_thr_nontie.append(sc_t)

            sizes_full = [int(g0_full.size), int(g1_full.size)]
            r_twins = sample_random_twins(
                n_ex, sizes_full, n_draws=n_twin_draws, seed=seed + 1000 + p
            )
            dt_twins = sample_distinct_token_twins(
                toks_p, sizes_full, n_draws=n_twin_draws, seed=seed + 2000 + p
            )

            r_s_scores = []
            r_t_scores = []
            for tg0, tg1 in r_twins:
                rs, _ = _birth_order_outcome(y_p, q_p, tg0, tg1, mode="sup_f")
                rt, _ = _birth_order_outcome(y_p, q_p, tg0, tg1, mode="thr")
                r_s_scores.append(rs)
                r_t_scores.append(rt)
            b_rand_supf_all.append(float(np.mean(r_s_scores)))
            b_rand_thr_all.append(float(np.mean(r_t_scores)))

            dt_s_scores = []
            dt_t_scores = []
            for tg0, tg1 in dt_twins:
                ds, _ = _birth_order_outcome(y_p, q_p, tg0, tg1, mode="sup_f")
                dt, _ = _birth_order_outcome(y_p, q_p, tg0, tg1, mode="thr")
                dt_s_scores.append(ds)
                dt_t_scores.append(dt)
            b_dt_supf_all.append(float(np.mean(dt_s_scores)))
            b_dt_thr_all.append(float(np.mean(dt_t_scores)))

        # --- (b) & (c) 25/25 Doc-Disjoint Split: D_cluster vs D_eval ---
        idx_clu, idx_eval = _split_25_25_doc_disjoint(doc_ids[p], seed=seed + 5000 + p)
        if len(set(doc_ids[p, idx_clu].tolist()) & set(doc_ids[p, idx_eval].tolist())) == 0:
            n_doc_disjoint_ok += 1

        X_clu = X_full[idx_clu]
        X_eval = X_full[idx_eval]

        labels_clu, centroids_clu = ward_cluster_fit(X_clu, n_clusters=2, normalize=True)
        labels_oos = assign_nearest_centroid(X_eval, centroids_clu, normalize=True)
        labels_eval_indep, centroids_eval = ward_cluster_fit(
            X_eval, n_clusters=2, normalize=True
        )

        # (c) Split-half stability ARI + matched centroid cosine similarity
        ari_val = adjusted_rand_index(labels_oos, labels_eval_indep)
        ari_oos_list.append(ari_val)

        # Matched centroid cosine similarity (best permutation of 2 centroids)
        sim_mat = centroids_clu @ centroids_eval.T
        best_cos = 0.5 * max(
            float(sim_mat[0, 0] + sim_mat[1, 1]),
            float(sim_mat[0, 1] + sim_mat[1, 0]),
        )
        centroid_cos_list.append(best_cos)

        # Random-twin null ARI on D_eval
        n_e = int(idx_eval.size)
        n_e0 = int(np.sum(labels_oos == 0))
        n_e1 = n_e - n_e0
        if n_e0 > 0 and n_e1 > 0:
            null_twins_ari = sample_random_twins(
                n_e, [n_e0, n_e1], n_draws=10, seed=seed + 8000 + p
            )
            null_aris = []
            for tg0, tg1 in null_twins_ari:
                l_rand = np.zeros(n_e, dtype=np.int64)
                l_rand[tg1] = 1
                null_aris.append(adjusted_rand_index(l_rand, labels_eval_indep))
            ari_null_list.append(float(np.mean(null_aris)))
        else:
            ari_null_list.append(0.0)

        # (b) Out-of-sample sup-F hinge-break on D_eval
        if n_e0 >= 2 and n_e1 >= 2:
            y_clu = y_p[:, idx_clu]
            y_ev = y_p[:, idx_eval]
            toks_ev = [toks_p[i] for i in idx_eval.tolist()]

            # Detect t_b strictly on D_cluster
            tb_clu = []
            for c_id in (0, 1):
                c_members = np.nonzero(labels_clu == c_id)[0]
                if c_members.size >= 1:
                    _, tb = sup_f_hinge_break(np.median(y_clu[:, c_members], axis=1))
                else:
                    tb = -1
                tb_clu.append(tb)

            ev_groups = [
                np.nonzero(labels_oos == 0)[0],
                np.nonzero(labels_oos == 1)[0],
            ]
            ev_sizes = [int(ev_groups[0].size), int(ev_groups[1].size)]

            r_ev_twins = sample_random_twins(
                n_e, ev_sizes, n_draws=n_twin_draws, seed=seed + 12000 + p
            )
            dt_ev_twins = sample_distinct_token_twins(
                toks_ev, ev_sizes, n_draws=n_twin_draws, seed=seed + 14000 + p
            )

            for c_id in (0, 1):
                y_real_ev = np.median(y_ev[:, ev_groups[c_id]], axis=1)
                tb = tb_clu[c_id]
                if tb < 2:
                    continue

                f_real_fix = evaluate_hinge_break_at(y_real_ev, tb)
                f_real_sup, _ = sup_f_hinge_break(y_real_ev)

                f_rand_fix_draws = np.array(
                    [
                        evaluate_hinge_break_at(
                            np.median(y_ev[:, tw[c_id]], axis=1), tb
                        )
                        for tw in r_ev_twins
                    ],
                    dtype=np.float64,
                )
                f_dt_fix_draws = np.array(
                    [
                        evaluate_hinge_break_at(
                            np.median(y_ev[:, tw[c_id]], axis=1), tb
                        )
                        for tw in dt_ev_twins
                    ],
                    dtype=np.float64,
                )

                f_rand_sup_draws = np.array(
                    [
                        sup_f_hinge_break(np.median(y_ev[:, tw[c_id]], axis=1))[0]
                        for tw in r_ev_twins
                    ],
                    dtype=np.float64,
                )
                f_dt_sup_draws = np.array(
                    [
                        sup_f_hinge_break(np.median(y_ev[:, tw[c_id]], axis=1))[0]
                        for tw in dt_ev_twins
                    ],
                    dtype=np.float64,
                )

                # Empirical one-sided p-value: P(twin >= real) with +1 smoothing
                p_rand = float(
                    (1 + np.sum(f_rand_fix_draws >= f_real_fix))
                    / (n_twin_draws + 1)
                )
                p_dt = float(
                    (1 + np.sum(f_dt_fix_draws >= f_real_fix))
                    / (n_twin_draws + 1)
                )
                pvals_rand_fixed.append(p_rand)
                pvals_dt_fixed.append(p_dt)

                f_real_fixed_list.append(f_real_fix)
                f_rand_fixed_list.append(float(f_rand_fix_draws.mean()))
                f_dt_fixed_list.append(float(f_dt_fix_draws.mean()))

                delta_rand_fixed.append(f_real_fix - float(f_rand_fix_draws.mean()))
                delta_dt_fixed.append(f_real_fix - float(f_dt_fix_draws.mean()))

                delta_rand_supf.append(f_real_sup - float(f_rand_sup_draws.mean()))
                delta_dt_supf.append(f_real_sup - float(f_dt_sup_draws.mean()))

                clu_neuron_ids.append(nid)
                # Representative doc ID for this OOS cluster
                rep_idx = int(idx_eval[ev_groups[c_id][0]])
                clu_doc_ids.append(int(doc_ids[p, rep_idx]))

    # Compute hierarchical bootstrap 95% CIs (resampling over both neurons & docs)
    ci_ari_oos = hierarchical_bootstrap_ci(
        ari_oos_list, neuron_ids_pole, primary_doc_pole, n_boot=n_boot, seed=seed + 1
    )
    ci_delta_rand_fixed = hierarchical_bootstrap_ci(
        delta_rand_fixed, clu_neuron_ids, clu_doc_ids, n_boot=n_boot, seed=seed + 2
    )
    ci_delta_dt_fixed = hierarchical_bootstrap_ci(
        delta_dt_fixed, clu_neuron_ids, clu_doc_ids, n_boot=n_boot, seed=seed + 3
    )
    ci_delta_rand_supf = hierarchical_bootstrap_ci(
        delta_rand_supf, clu_neuron_ids, clu_doc_ids, n_boot=n_boot, seed=seed + 4
    )
    ci_delta_dt_supf = hierarchical_bootstrap_ci(
        delta_dt_supf, clu_neuron_ids, clu_doc_ids, n_boot=n_boot, seed=seed + 5
    )

    # Matching neuron/doc arrays for valid birth-order poles
    b_diff_rand_supf = [r - t for r, t in zip(b_real_supf_all, b_rand_supf_all)]
    b_diff_dt_supf = [r - t for r, t in zip(b_real_supf_all, b_dt_supf_all)]
    ci_b_real_supf = hierarchical_bootstrap_ci(
        b_real_supf_all, valid_b_nids, valid_b_docs, n_boot=n_boot, seed=seed + 6
    )
    ci_b_diff_dt_supf = hierarchical_bootstrap_ci(
        b_diff_dt_supf, valid_b_nids, valid_b_docs, n_boot=n_boot, seed=seed + 7
    )

    rej_rand = bh_fdr(pvals_rand_fixed, q=0.01)
    rej_dt = bh_fdr(pvals_dt_fixed, q=0.01)

    metrics: Dict[str, float] = {
        # (a) Birth-order statistic b (sup-F and threshold crossing)
        "b_real_supf_tie_half": float(np.mean(b_real_supf_all)),
        "b_real_supf_nontie": float(np.mean(b_real_supf_nontie)),
        "b_rand_twin_supf": float(np.mean(b_rand_supf_all)),
        "b_dt_twin_supf": float(np.mean(b_dt_supf_all)),
        "b_excess_over_rand_supf": float(np.mean(b_diff_rand_supf)),
        "b_excess_over_dt_supf": float(np.mean(b_diff_dt_supf)),
        "b_real_thr_tie_half": float(np.mean(b_real_thr_all)),
        "b_real_thr_nontie": float(np.mean(b_real_thr_nontie)),
        "b_rand_twin_thr": float(np.mean(b_rand_thr_all)),
        "b_dt_twin_thr": float(np.mean(b_dt_thr_all)),
        # (b) Out-of-sample hinge-break excess (D_cluster t_b -> D_eval)
        "f_break_real_oos_mean": float(np.mean(f_real_fixed_list)),
        "f_break_rand_twin_oos_mean": float(np.mean(f_rand_fixed_list)),
        "f_break_dt_twin_oos_mean": float(np.mean(f_dt_fixed_list)),
        "delta_birth_rand_oos_mean": float(np.mean(delta_rand_fixed)),
        "delta_birth_rand_oos_median": float(np.median(delta_rand_fixed)),
        "delta_birth_dt_oos_mean": float(np.mean(delta_dt_fixed)),
        "delta_birth_dt_oos_median": float(np.median(delta_dt_fixed)),
        "delta_birth_rand_supf_oos_mean": float(np.mean(delta_rand_supf)),
        "delta_birth_dt_supf_oos_mean": float(np.mean(delta_dt_supf)),
        "bh_fdr_reject_frac_rand_q001": float(np.mean(rej_rand)),
        "bh_fdr_reject_frac_dt_q001": float(np.mean(rej_dt)),
        # (c) Out-of-sample split-half stability
        "split_half_ari_oos_mean": float(np.mean(ari_oos_list)),
        "split_half_ari_oos_median": float(np.median(ari_oos_list)),
        "split_half_ari_null_mean": float(np.mean(ari_null_list)),
        "split_half_centroid_cos_mean": float(np.mean(centroid_cos_list)),
    }

    cis: Dict[str, Tuple[float, float]] = {
        "b_real_supf_tie_half": ci_b_real_supf,
        "b_excess_over_dt_supf": ci_b_diff_dt_supf,
        "delta_birth_rand_oos_mean": ci_delta_rand_fixed,
        "delta_birth_dt_oos_mean": ci_delta_dt_fixed,
        "delta_birth_rand_supf_oos_mean": ci_delta_rand_supf,
        "delta_birth_dt_supf_oos_mean": ci_delta_dt_supf,
        "split_half_ari_oos_mean": ci_ari_oos,
    }

    gates: Dict[str, bool] = {
        "all_640_poles_doc_disjoint_split": bool(n_doc_disjoint_ok == n_poles),
        "split_half_ari_beats_null": bool(
            ci_ari_oos[0] > float(np.mean(ari_null_list))
        ),
        "delta_birth_dt_ci_positive": bool(ci_delta_dt_fixed[0] > 0.0),
        "b_older_main_beats_dt_twin": bool(ci_b_diff_dt_supf[0] > 0.0),
    }

    summary = StageSummary(
        study="clean_neuron_evolution",
        stage="stage0_exp3a_ward_cpu",
        model_id="OLMo-3-1025-7B (recount2 640-pole bank)",
        n_neurons=n_poles,
        n_checkpoints=n_ckpts,
        gates=gates,
        metrics=metrics,
        cis=cis,
        metadata={
            "recount2_dir": str(recount2_dir),
            "w3_grid_dir": str(w3_grid_dir),
            "n_exemplars_per_pole": int(n_ex),
            "n_twin_draws": int(n_twin_draws),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "n_valid_birth_order_poles": int(len(b_real_supf_all)),
            "n_valid_oos_clusters": int(len(delta_dt_fixed)),
            "n_doc_disjoint_splits": int(n_doc_disjoint_ok),
        },
    )

    atomic_write_json(out_path, summary.to_dict())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 CPU Ward geometry validation")
    parser.add_argument("--recount2-dir", type=Path, default=DEFAULT_RECOUNT2_DIR)
    parser.add_argument("--w3-grid-dir", type=Path, default=DEFAULT_W3_GRID_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/exp3a_ward_cpu_summary.json"),
    )
    parser.add_argument("--n-twin-draws", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = run_exp3a_ward_cpu(
        recount2_dir=args.recount2_dir,
        w3_grid_dir=args.w3_grid_dir,
        out_path=args.out,
        n_twin_draws=args.n_twin_draws,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(f"Wrote Stage 0 summary to {args.out}")
    print("Gates:", summary.gates)
    for k, v in summary.metrics.items():
        ci = summary.cis.get(k)
        if ci is not None:
            print(f"  {k}: {v:.4f}  (95% CI: [{ci[0]:.4f}, {ci[1]:.4f}])")
        else:
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
