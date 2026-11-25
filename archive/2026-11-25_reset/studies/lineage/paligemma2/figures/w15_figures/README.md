# figures/w15_figures/ — carrier-gate figure suite (F1–F6)

Generated weight-free from the `results/w15/*.json` at §9.6/§9.7 by
`infra/pg/w15_figures.py` (to write at analysis; mirrors the `w12_figures` weight-free
pattern — no model, no GPU, reads only the result JSONs). Each figure = one claim backed
by number + CI + null, with a provenance footer (generating script + input content-hash +
DISCOVERY/CONFIRMATORY tag + commit SHA). PNG (review) + PDF (paper). **Regenerate after
any critic fold** (`feedback_post_critic_artifact_desync`).

| fig | claim | source fields |
|---|---|---|
| **F1** headline INSTALL | `R_cap` by selection {oracle, leverage, energy, whole-loss} at r* + random-rotation null band + recomputed energy@r* anchor + full-rank ceiling. Title = the install verdict. | `install_pt_metrics.json` |
| **F2** headline RETENTION | `O` vs permuted-null band + planted anchors (0,1) + magnitude-overlap reference. Title = separable / coincident / anti. | `retention_pt_metrics.json` |
| **F3** instrument validity | I_forget vs I_install scatter (top-k highlighted), `|M|` as a third color; base-vs-after leverage rank-corr inset. | both metrics + controls |
| **F4** out-of-span disclosure | install vs forget gradient energy; in-span M vs `f_perp`. | `retention_pt_metrics.json` |
| **F5** robustness | `O` and `R_cap` across 3 seeds + k∈{25,50,75}% with CIs (seed-stability gate). | both metrics (`per_seed`, `fracs`) |
| **F6** Stage-1 (only if greenlit) | the method frontier / ladder vs its baseline. | Stage-1 results |

Lead with F1+F2 (the forks), then controls F3–F5, then F6.
