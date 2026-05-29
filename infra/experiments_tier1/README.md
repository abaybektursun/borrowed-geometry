# Tier 1 experiments

For ICML camera-ready / next-venue resubmit. Addresses the four critical
weaknesses in the reviewer report (causal claim, null model, cross-modality
validation, control consistency).

## Quick sequencing

| Exp | Compute | Wall (parallel on Modal) | Run when |
|-----|---------|--------------------------|----------|
| E3  | CPU only, ~30 min        | n/a (run local)        | now |
| E2  | 5 jobs × 4 tasks = 20 jobs × ~10 min @ H100 | ~10 min | after E3 |
| E1  | ~6 jobs × 4 tasks = 24 jobs × ~30 min @ H100 | ~30 min | parallel with E2 |
| E4  | ~10 jobs × ~30 min @ H100 | ~30 min | parallel with E1/E2 |

All on Modal H100 with `max_containers=20` → mostly parallel.

## E3 — permutation null (CPU, run locally)

```bash
python -m infra.experiments_tier1.e3_permutation_null \
    --probe   results/text_probe/L24_29_v2.json \
    --out     results/tier1/e3_permutation.json \
    --trials  10000 \
    --target  named4
```

Output reports four variants: V1 (paper-config), V2 (best of 3 primitives),
V3 (best K), V4 (V2 ∪ V3). Worst-case empirical P is the headline.

**Decision**: V4 P < 0.001 → robust under maximal multiplicity.

## E1 / E2 / E4 — Modal H100

Deploy once:
```bash
modal deploy infra/modal_tier1.py
```

Launch all in parallel (~30-45 min total wall):
```bash
modal run -m infra.modal_tier1::launch_all
```

Or skip individual experiments:
```bash
modal run -m infra.modal_tier1::launch_all --skip-e1 --skip-e4
```

Outputs land on `/vol/data/tier1/{e1,e2,e4}/<exp>.json`. Pull locally with:
```bash
modal volume get ntm-ogb-runs-data tier1/ ./results/tier1/
```

## What each experiment does (recap)

### E3 — permutation null
Replaces hypergeometric P=0.0013 with empirical p preserving researcher
degrees of freedom. Variants account for: probe-dimension choice (TxtCopy /
Induction / PrevToken), threshold K (30 / 38 / 50), multiplicity over both.

### E2 — sufficiency
Mask all-but-named-heads. Tests whether {L26.28, L27.28, L27.2, L27.3} alone
suffice to solve copy / AR / CA R90 / addition. Modes: full, named_only,
named_inverse, random4_only (control), zero_all (floor).

### E1 — activation patching
Standard Wang-IOI-style causal test. Patch named head's clean-run activation
into corrupt run. Recovery R = P(patched output token = clean answer token).
R ≥ 0.7 → strong causal mediation. R ≈ 0.5 → null (head important by ablation,
not implementing predicted compute).

### E4 — cross-modality head ablation
Validates §8 prediction P1. Zero L26.28 in cube-task1 IQL → predicted collapse
(L26 is the recruited layer + L26.28 is named). Zero on Walker2d DT → predicted
null (Walker2d recruits L24 outside named triple).

## Interpretation matrix

| E3 P | E2 named-only / full | E1 R | E4 cube w/ L26.28 zero | Verdict |
|------|----------------------|------|------------------------|---------|
| < 0.001 | < 1.5× | > 0.7 | collapses | Strong: paper makes a real mech claim |
| < 0.01  | < 4×   | > 0.5 | partial | Indirect-evidence + sufficiency, paper holds |
| > 0.01  | > 4×   | ~ 0.5 | null | Reframe as observational, drop strong claim |

## What's NOT in Tier 1

Path patching (Q/K/V/O separately), causal scrubbing, cross-model probe,
held-out sentence probe — Tier 2/3, defer to next venue.
