# Surprise-log mining report (director pass, 2026-08-14)

Sources: `darwin/darwin_figs2/surprise_log.parquet` (58 rows, 22 flagged),
`darwin_w0_1c` + `darwin_w0_7` per-arm logs, `w0_1c` atlas (per-bank Jaccard),
`2026-08-12_darwin_expectations.jsonl` (53 arms). All DISCOVERY register;
hypotheses-to-kill unless marked.

## Finding S1 — the q_proj "not-outlier-dims" verdict, now EXPLAINED (verdict refined)
The wide twin band that kept q_proj's outlier overlap unflagged comes ENTIRELY from
bottomsigma32 (Jaccard 0.297); haar x3, anti32, complement32 are all exactly 0.000.
Per-bank table (gemma-2b): core32 q=0.251 vs bottomsigma q=0.297 — the core's outlier
overlap in q_proj does NOT exceed its low-sigma structured twin, i.e. it is fully
accounted for by the core's known low-sigma character. In k/v the picture inverts:
core 0.385/0.318 vs bottomsigma 0.022/0.036 — a 10-45x SPECIFIC association no twin
explains. Sharpened statement: the sink-outlier connection is real and specific in
k/v, and a low-sigma-geometry byproduct in q. The strong-unification refutation
stands and now has its mechanism.

## Finding S2 — the outlier set is MOBILE; the sink is FIXED (new dynamic dissociation)
k_proj outlier-overlap vs the FIXED base-derived banks, per model:
gemma-2b 0.385 > ft-vqav2 0.313 > pi0-reshell 0.287 > pt224 0.281 > ft-refcoco 0.260
(v_proj: same ordering shape). Banks constant; each model's massive-activation set is
measured fresh -> the DRIFT is in the outlier coordinates, roughly increasing with
fine-tuning aggressiveness (base highest, catastrophic forgetter lowest). Hypothesis:
fine-tuning relocates the massive-activation machinery while the sink stays put —
a dynamic separation of the two objects beyond S1's static one. Cheap follow-up:
correlate per-model overlap drop vs ||dW|| per layer; add per-layer resolution.

## Finding S3 — pi0's band blindness + damage legibility (two cells for the pi0 cluster)
pi0-reshell is the ONLY model whose band-deviation detector fails on pathological
repetition (AUC 0.501 vs 0.51-0.555 elsewhere; flagged as a DOWNWARD surprise) and is
also downward on vqav2_real. Meanwhile ft-refcoco-seg (the catastrophic forgetter) has
the MOST detectable bands (code 0.566, repetition 0.555). Reading (hypothesis): band
legibility tracks how disturbed a model's stream economy is; pi0's reorganized sink
usage blunts its repetition response. Two more cells for the pi0-reorganization
cluster (F8 family).

## Process finding S4 — surprise machinery covered 2 of 39 executed arms
Expectations (direction + refuter) exist for all 53 arms; the MECHANICAL
observed-vs-expected comparison ran only in W0-1c and W0-7. Refuter-level outcomes
were journaled everywhere (honest), but direction-level fine predictions were never
mechanically compared for 37 arms. MERCATOR inherits this unless its executor wires
the comparison per arm — flagged in the post-start addendum.

## Disposition
S1 -> annotate the W0-1c verdict row + universality-table cell (post-fold).
S2 -> candidate arm for MERCATOR addendum (outlier-drift vs ||dW||; CPU + existing B1).
S3 -> rides the pi0 cluster (M-G / VLA census item 18).
S4 -> addendum note; MERCATOR executor action.

# HUMBOLDT unmined-artifact pass (same day; anomaly log non-core32 half + never-opened vectors)

## Finding H1 — the L0 highway is a language/modality signature (60-83x, never reported)
At layer 0, q_proj highway (anti32): image-minus-text energy = -0.27 to -0.33 across all
PG1 models (image patches carry ~30pp LESS highway energy than text); Swahili -0.085 and
Russian -0.064 paired deltas vs English, consistent across all models, 60-83x twin bands.
Reading: the embedding-layer highway is tuned to the pretraining distribution (English
text) — direct activation-side confirmation of the covariance-origin (AGA) story, and a
free input-type classifier. All from anomaly rows I had never opened (I mined core32 only).

## Finding H2 — down_proj's highway is HYPER-concentrated (60-92x; the strongest write
## concentration in the model, unexamined because down_proj was cost-excluded from Phase B)
gram_bank_energy anti32/down_proj: 11-23% of ALL consensus write energy in 32 of 16384
dims (~100x chance), rising with depth (L17 = 0.231). Fine-tune MLP-down writes are
hyper-low-rank. Practical: down_proj = the largest matrices = best delta-compression
target. External check rides A4 (FaceScanPaliGemma down_proj 130x twin band).

## Finding H3 — the sink's energy concentrates at the FIRST POSITION, 6-9x, growing with
## depth, strongest in pi0 (from the never-opened longdoc position curves)
core32 e_U by position (21-bin curves): L9 gemma pos0 = 0.506 vs 0.07-0.09 elsewhere
(7.6x); L17 = 5.8x; pi0 L9 pos0 = 0.704 (9.0x — the largest). At L0 the pattern INVERTS
(pos0 ~ 0, pos1 = 0.54) — the first-position concentration DEVELOPS with depth,
consistent with BOS/attention-sink accumulation. This is the first direct activation-side
anchor for the attention-sink-coupling mechanism story (feeds M-A4 and the induction
bridge M-12). pi0's maximal spike adds another cell to its reorganization cluster.

## Finding H4 — the avoidance spectrum is SMOOTH at 32 (k is a knob, now proven), with
## ONE ultra-avoided direction at L9 (from the never-opened gram spectra)
lam[32]/lam[31] = 1.00-1.01 at L0/9/17 — no cliff, no natural boundary at 32; the
"k=32 is an analysis knob" framing is now spectrally confirmed. EXCEPT: at L9 the single
bottom eigenvector is separated 4.4x from the rest — one most-avoided direction in the
model, never individually examined. L9 recurs across programs (position decodability,
peak core energy). Cheap follow-up: characterize that lone direction (leverage, overlap
with H3's first-position coordinates, activation energy).

## Honest remaining-unmined scope
B1 raw per-token series (9.9 GiB), autocorrelation vectors (24,948), the 81 figures
(never viewed by the director), coupling vectors beyond the summary stats, down_proj
cross-type pair cells. The anomaly log and headline vector families are now covered.
