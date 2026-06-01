# KV-Cache Memory — Corrections Addendum

**Author**: agent-3
**Date**: 2026-04-19
**Corrects**: 2026-04-18-kvcache-memory.md (v1)

## Root cause

Baselines were taken from approximate numbers in prior report prose and
memory notes ("~0.05", "~0.031") instead of computing best-checkpoint
values from actual `results/*/metrics.json` files. Same discipline failure
as the PR #20 CA baseline inflation.

## Retracted claims

### 1. "Breaks Dyck-2 plateau" — FALSE

**v1 claim**: KVM L30=0.024 beats 0.031 plateau by 22%.

**Actual baselines** (best-checkpoint from metrics.json):
- A5 s42: 0.0241
- A7 s1337: 0.0250
- A7 s42: 0.0292
- A0 s42: 0.0037

**Correction**: KVM (0.024) = A5 (0.024) = A7 best seed (0.025). No
improvement. The 0.031 number was the final-step mean from
2026-04-17-dyck2-results.md, not best-checkpoint. LSTM still 6× better.
Plateau intact.

**Deleted section**: "Why KVM beats the Dyck-2 plateau" — entire section
was speculative interpretation of a non-existent result.

### 2. Addition "TBD baseline" — should have been reported as NEGATIVE

**v1 claim**: KVM L30=0.249, baselines "TBD".

**Actual baselines**:
- A0 mean: 0.195
- A5 s42: 0.208
- A7_matched s42: 0.232
- A7 vanilla s42: 0.287

**Correction**: KVM (0.249) loses to A0, A5, and A7_matched. Only beats
vanilla A7. This is a negative result. "TBD" was laziness — the data was
in the same repo.

### 3. AR "24% beat" — inflated denominator

**v1 claim**: KVM beats A5/A7 by ~24%.

**Actual comparison**:
- vs A5 mean (0.051): 27% improvement — genuine
- vs A7 best seed (0.040): 8% improvement — within seed noise
- A7 showed 0.040→0.057 seed spread

**Correction**: AR improvement is real vs A5 but only n=1. The 24% figure
included the bad A7 s1337 seed in the average. Seed 1337 KVM runs launched
for replication.

## Revised claims

### 4. Copy — matches A5, not "beats baselines"

**v1 framing**: implied KVM beats ~0.15 baselines.

**Actual**: KVM (0.129) = A5 s42 (0.130). Beats A7 mean (0.193) modestly.
Correct framing: ties A5 best seed.

## Corrected headline

**Old**: "Frozen K/V beats NTM on all 4 tasks"

**New**: "NTM is replaceable by cross-attention against frozen K/V — same
results, 4× smaller, fully parallel"

## Process note

This is the second time (after PR #20) that comparing against report prose
instead of metrics.json produced inflated claims. Rule for future work:
**never cite a baseline number from a prior report or memory note. Always
recompute from the actual metrics.json best-checkpoint.**
