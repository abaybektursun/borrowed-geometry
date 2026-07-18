# PARALLAX PG2 token-prior-invariant interaction result

Status: **post-hoc discovery; registered PG2 red preserved**  
Paid action: **none**  
Lineage: **PaliGemma 2 supporting only**

## Result in one sentence

PG2 contains a statistically clear held-out image-conditioned learning signal after global A/B/C
preference is removed, but acquisition is not uniform across codebooks: two rotations improve
strongly and the initially strongest rotation regresses.

## What the frozen replay found

The mapping-marginalized token-prior-invariant association gain is `+0.059944` nats. Its paired,
semantic-stratified 95% bootstrap interval is `[+0.044339, +0.076174]`. Under 9,999 balanced
semantic-label permutations, none matched the observed effect (`p=0.0001`). All three semantic
classes are positive after counterbalancing:

| semantic class | interaction gain |
|---|---:|
| angular leaf spot | `+0.056630` |
| bean rust | `+0.021931` |
| healthy | `+0.101271` |

The interface-uniformity gate nevertheless fails:

| codebook | base S | final S | ΔS |
|---|---:|---:|---:|
| cycle 0 | `+0.128988` | `+0.088432` | `−0.040556` |
| cycle 1 | `−0.051511` | `+0.064990` | `+0.116501` |
| cycle 2 | `−0.050537` | `+0.053351` | `+0.103888` |

The frozen post-hoc verdict is `RED_CODEBOOK_NONUNIFORM` because one admissible rotation loses
image-conditioned association rather than merely gaining less.

## The more interesting mechanism

The old raw-probability red and the new interaction result are not contradictory. The old negative
semantic followed output token B; once global token preference is canceled, every semantic class is
positive. Token identity therefore explains the apparent semantic failure in the raw interface.

But it does not explain all learning dynamics. Cycle 0 begins far above the other mappings, while
cycles 1 and 2 begin slightly negative. Training moves all three into a positive, much narrower
final band. The cross-codebook span contracts from `0.180499` at the fused base to `0.035081` at
step 16—an `80.56%` reduction. The live hypothesis is therefore:

> Fine-tuning normalizes unequal codebook associations, improving unfamiliar mappings while
> partially eroding the mapping already favored by the fused base.

That convergence is a discovery from already-seen data, not a registered result. Three mappings in
one PG2 cell cannot distinguish active normalization from regression to the mean, ceiling effects,
or this exact prompt's learning dynamics. A fresh held-out interface must test it.

## What this changes

- We now have a confound-resistant image-conditioned interface estimand with planted proof against
  pure token-prior and class-difficulty shifts.
- PG2's failed supporting arm contains a real image-learning signal; its failure is specifically
  uniform acquisition, not absence of visual learning.
- Codebook starting affinity becomes a measurable candidate moderator for the next interface study.

## What this does not change

- The registered PG2 verdict remains `RED_SEMANTIC_NONUNIFORM`; post-hoc analysis cannot rescue it.
- PG1 was not run. Its primary within-lineage evidence is unchanged.
- No G3, confirmation read, seed 29, promotion, raw cross-generation comparison, or single
  PG1→PG2 causal chain is licensed.
- Another PG2 rerun is not automatically justified. The next paid proposal must compete against the
  higher-priority primary PG1→π0 lineage and must answer something unavailable in this bank.

The machine-readable audit is
`results/parallax_training_interface_control_pg2_v3/interaction_metric_audit_v1.json`; the visual is
`visuals/parallax_pg2_token_prior_invariant_interaction_v1.svg`.
