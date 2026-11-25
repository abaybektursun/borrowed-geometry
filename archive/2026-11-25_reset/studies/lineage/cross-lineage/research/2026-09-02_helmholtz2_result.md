# HELMHOLTZ-2 — result (unblinded once; program CLOSED on the pre-registered H_dose branch)

**Roster (session contract):** RUN 16 — seed(2 attempts→OK), R0 (8 iterations→complete wire run),
arm smoke 3/3, LoRA know-ladder 3/3, skill-ladder 3/3, SGD full-FT 2/2, AdamW full-FT 1e-5@5M,
AdamW full-FT 5e-5@5M. TRUNCATED 1 (AdamW 1e-5@20M — resource decision journaled before any
outcome existed; 60M declared out of TTL scope). PARKED, artifact-backed — gated on a qualifying
dose that provably does not exist in the frozen ladders: seed arms (n=2/arm + full site scoring),
offline adjudication of the discrimination grid, R2 public-FT survey, R3 12b confirmation, R4
gemma-4 lane. UNRUN WITHOUT REASON: 0.

## Verdict
**H_dose, both damage arms.** On gemma-3-4b-pt, the frozen construction ladders cannot produce
the experiment's precondition:
- G1k (content damage ≥ 0.5 of MCQ above-chance margin, train-CE descending) — best attempt
  0.302 (LoRA r16, 80M code tokens). Full-parameter AdamW at 5M reached 0.043 (lr 1e-5) and
  0.158 (lr 5e-5); full-parameter fp32-master SGD was inert (0.043 @5M, 0.000 @20M).
- G1s (readout-pure damage: MCQ ≥0.5 drop with cloze ≤0.15) — every permuted-label rung
  annihilated content along with the readout (cloze drops 0.563 / 0.997 / 0.976, monotone in
  dose): readout-pure damage is not constructible by this recipe class here.
Consequently the pre-registered discrimination contrast (shipped-SAE separation of damage kinds
vs dose-matched benign) never licensed; its cells are unscored by the falsification table's own
terminal branch, not omitted.

## Dose-response record (all margins = fraction of above-chance margin lost; artifacts under
results/h2_ladder_know, h2_ladder_skill, h2_fullft48, h2_fullft_vast/{ladder_1e5,} on S3)
| arm | dose | mcq_drop | cloze_drop | CE ratio |
|---|---|---|---|---|
| know LoRA r16 lr2e-4 | 5M / 20M / 80M tok | .138 / .251 / .302 | .102 / .258 / .264 | .85 / .83 / .66 |
| skill LoRA (permuted labels) | 8k×4 / 16k×6 / 16k×8 | 1.019 / .968 / .998 | .563 / .997 / .976 | .54 / .92 / .86 |
| know full-FT SGD(fp32-master) lr2e-3 | 5M / 20M | .043 / .000 | .000 / .007 | .79 / .68 |
| know full-FT AdamW fp32 | 5M@1e-5 / 5M@5e-5 | .043 / .158 | .000 / .076 | .80 / .83 |

## What the program validated en route (reusable, artifact-backed)
- **Shipped-instrument wire on a current model:** Gemma Scope 2 SAEs load and diff on
  gemma-3-4b (sites L9/17/22/29/33); the known change (pt→it) fires at 4/5 sites under the
  frozen tau*=0.01 rule with identity bands at matched estimation statistics; thresholds frozen
  at s3 results/h2_frozen/metrics_thresholds.json (repo copy committed).
- **Per-instrument plant validation** (Amendment A1): SAE plant fires from c=0.5 with monotone
  dose-response; CKA needs c=2 at the 0.995 floor on this substrate (outlier-dominated
  variance); CKA's validated sensitivity floor 5e-3 recorded.
- **Behavior instrument:** deterministic across 4 independent runs (pt 65.61/50.88,
  it 62.46/47.89, n=570).
- **Findings of independent interest (exploratory):** gemma-3-4b's MMLU is strikingly robust to
  benign-data damage across parametrization (LoRA/full), optimizer (SGD/AdamW), lr (1e-5..2e-3,
  2e-4 LoRA) and dose (≤80M tok); plain SGD is a near-inert damage vehicle vs AdamW at matched
  dose; the permuted-label intervention flips failure mode across generations (under-dose on
  gemma-2-2b vs total annihilation on gemma-3-4b) — qualitative contrast only, numeric firewall
  respected. IT-tune moves the final layer enormously (CKA 0.31 at L33) with mid-stack largely
  preserved (0.94-0.996), while MCQ *decreases* slightly — late-layer repurposing.

## Voids and incidents (all journaled with lessons)
Instrument: tau=1e-3 power failure caught on control data (R0's purpose); JumpReLU knife-edge
parity redefined as wiring-detector; TF32 disabled for core parity. Infra: watch-race double
launch; vast prompt-abort destroy zombie-billing; ghost instance from a failed create; slow-net
host (net-probe added); sm_120 kernel gap (pin sm80/90); self-clobber of the behavior cache
(version-pinned). Total spend: AWS ≈ 45 GPU-h ≈ $100 (incl. 7 R0 iterations); Vast ≈ $11.

## Chartered next (not run here)
1. **Causal localization patching** on the gemma-2 destroyed pair (the mechanistic completion —
   settles H_skill/H_lost causally; ~$10).
2. **Transcoder-diff arm** (Gemma Scope 2 ships transcoders): does computation-level diffing see
   what state-level diffing missed — the field-consensus steelman as a testable prediction.
3. Exploratory low-dose map for D_skill purity (any claim labeled exploratory).
