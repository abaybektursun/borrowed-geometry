# VESALIUS — result

**1194 of 1194 cells run · 0 unrun · 0 blocked.** Seven banked `actstats.npz` sweeps
(Qwen2.5 7B/14B/32B/72B · Llama-3.1-70B slices a and b · gemma-2b), 3 sites × full depth.
**$0 GPU.** Pre-registration frozen at `2458f585` before any statistic below was computed;
`vesalius_freeze.json` carries the SHA, UTC and spec hash.

Every number here resolves to `vesalius_metrics.json`, `vesalius_exploratory.json` or
`vesalius_cells.csv` in this directory, all regenerable by
`infra/vast/analysis_vesalius.py` → `scripts/vesalius_score.py` → `scripts/vesalius_explore.py`.

---

## Preflight (W1)

714 of 714 Qwen and gemma cells re-derived from the raw npz reproduce the banked atlas
JSONL to **< 1e-9** on `pos0_share`, `top32_share` and `pos0_top_coord_share`. Item 94
re-derives independently: Qwen2.5-72B `gate_proj_in` L1 = **107.99× uniform**,
`o_proj_in` L1 = **90.54×**, argmax layer 1 of 80. The Llama slices have no banked atlas;
their preflight is the a/b agreement below, which is exact.

---

## Results

**Result 1. The frozen primary test returns AMBIGUOUS, and the reason is that the
estimand was sized wrong.** In the confirmation half's SPIKE stratum (n = 5 cells), the
median top-32 Jaccard between the position-0 coordinate address and the
rest-of-sequence address is **0.143**, against a layer-shuffle null median of **0.000**
and a uniform null of 0.0020; median `J − null` = 0.039, bootstrap 95% CI
**[0.000, 0.264]**, 40% of cells BH-significant. The frozen rule requires median
`J ≥ 0.25`, a CI excluding 0, and ≥ 2/3 BH-significant. It gets none of the three.
**Verdict as frozen: AMBIGUOUS.** No rule was changed after unblinding.

**Result 2. The spec's own width rider explains Result 1: the object is about one
coordinate wide, not thirty-two.** At Qwen2.5-72B L1 `gate_proj_in` — the 108× cell —
the effective width of the position-0 profile (`PR·d`) is **1.2 of 8192**, and a single
coordinate, index **733**, holds **92.25%** of all position-0 energy and **19.5% of the
entire sequence's energy at that site**. At Llama-3.1-70B L3 `gate_proj_in` the effective
width is **1.0**, coordinate **7306** holding **99.998%** of position-0 energy in slice a
and the identical figure in slice b. A k = 32 set-overlap statistic cannot resolve a
1-wide object; the k-ladder confirms it, returning AMBIGUOUS at k = 8 and k = 128 too.

**Result 3. The position-0 coordinate profile at `o_proj_in` is a structural artifact,
and every coordinate-address claim built on it is void.** At position 0 causal attention
can attend only to position 0, so the softmax is degenerate and `o_proj_in` receives the
value vector unmixed; under grouped-query attention the same value block is repeated
across every query head in a KV group. The banked data show this exactly. Per-model,
`pos0_sq` at `o_proj_in` has exactly `n_kv_heads × head_dim` distinct values with exact
float ties at stride `head_dim` and multiplicity `n_heads / n_kv_heads`:

| model | heads | distinct values in `pos0_sq` | tie multiplicity | predicted (`n_heads/n_kv`) | distinct in `sum_sq` (control) |
|---|---|---|---|---|---|
| Qwen2.5-7B | 28 | 512 = 4 × 128 | 7 | 28/4 = **7** ✓ | 3584 (all) |
| Qwen2.5-14B | 40 | 1024 = 8 × 128 | 5 | 40/8 = **5** ✓ | 5120 (all) |
| Qwen2.5-32B | 40 | 1024 = 8 × 128 | 5 | 40/8 = **5** ✓ | 5120 (all) |
| Qwen2.5-72B | 64 | 1024 = 8 × 128 | 8 | 64/8 = **8** ✓ | 8192 (all) |

The `sum_sq` column is the control: at the *same cells*, energy summed over all positions
shows no ties at all. The critic pass proves the mechanism more directly than tie counts
can: reshaping `pos0_sq` at `o_proj_in` to `(n_kv_heads, n_heads/n_kv_heads, head_dim)`,
**every query head within each KV group is bit-identical** at all four Qwen rungs, while
the same reshape of `sum_sq` is identical in none of them
(`scripts/vesalius_critic.py`). gemma-2b is consistent with MQA (stride 256, multiplicity 8, 251 of
256 distinct — the 5 missing are exact float collisions). Llama-3.1-70B is consistent in
kind but not exact (493 distinct, multiplicity 16 against a predicted 8), which its own
data explain: at its spike layers one coordinate holds ~100% of position-0 energy, so
thousands of others collide exactly at the bf16 floor.

*Scope of the damage, stated precisely.* This does **not** touch the γ-floor concentration
result, which is computed on `sum_sq` over all tokens. It voids **position-0 coordinate-set
claims at `o_proj_in`**, where the top-32 is an arbitrary tie-break among exactly-equal
values — which is 4 of the 5 confirmation SPIKE cells, and is why Result 1's stratum
median width (15.9) is so much larger than the two γ-scaled cells' (1.2 and 1.0). The
*magnitudes* remain real energy measurements. Downstream, SHACKLETON E11's "Qwen 32B
o_proj L63 ≈ 48× uniform remains the largest observed first-token concentration" and
AMUNDSEN AM-4's per-site `o_proj_in` numbers inherit the caveat, and **the frozen Q4
γ-discriminator is compromised** — see Result 6.

**Result 4. Removing the first token materially reduces the banked concentration at the
spike cells: frozen verdict CONTAMINATED.** Recomputing the top-32 share on
`rest_sq = sum_sq − pos0_sq`, the maximum absolute change over the confirmation SPIKE
stratum is **0.143**, at Qwen2.5-72B L1 `gate_proj_in`: **0.441 → 0.298**. Over the LOW
stratum (n = 811) the maximum is **0.0225** and the median **6.5e-5**, inside the frozen
0.05 tolerance. The largest proportional collapse is Llama-3.1-70B L3 `gate_proj_in`,
0.103 → 0.020 — four fifths of that cell's concentration is the first token. Any banked
concentration number quoted at a cell with `pos0_x_uniform ≥ 20` must travel with its
position-0 share.

**Result 5. Elevation extends past position 0: frozen verdict CONTEXT, on a hair.**
Over the confirmation SPIKE cells the median energy at position 1, relative to the
position-4-onward median, is **2.33**, then **1.38** at position 2 and **1.27** at
position 3, decaying monotonically in **5 of 5** cells. The frozen SINK/CONTEXT bar is
2.0, so this lands CONTEXT by 0.33. The discovery half (n = 2) gives **1.80** and lands
SINK. **The two halves straddle the frozen bar**; the headline is the confirmation half's
CONTEXT, and the honest reading is that this readout is not settled at n = 5 + 2.

**Result 6. The item-94 relocation is real and is not a γ-division artifact, but its
γ-free discriminator is no longer clean.** As frozen, RELOCATION-SURVIVES-γ fires:
Qwen2.5-72B `o_proj_in` puts its argmax at L1 with 90.5× ≥ 20. The verdict stands as
written. Its force is weaker than the spec assumed, because Result 3 shows `o_proj_in`
position-0 statistics carry a structural defect; the surviving clean evidence is at
`gate_proj_in`, which *is* γ-scaled. **Whether coordinate 733's spike is partly a large
RMSNorm γ entry is now an open question that these banked arrays cannot answer** — it
needs the 72B `post_attention_layernorm` weights, which is a GPU-free download but not
in this bank.

**Result 7. Depth, as frozen: DEPTH-INDEXED fires; SCALE-INDEXED does not.** Three of six
models (7B, 14B, 32B) put their overall first-token argmax at depth fraction ≥ 0.96 —
within the frozen 0.1 window — and both ≥70B models put theirs at ≤ 0.04. SCALE-INDEXED
required the two ≥70B argmax *layer indices* to match; they are L1 and L3, so it does not
fire. The substantive picture is two clusters, not one law, and n = 6 cannot separate
scale from the fact that Qwen-72B and Llama-70B both happen to have exactly 80 layers.

**Result 8. The Llama instrument is exactly stable across disjoint windows.** Slices a
and b (windows 0–48 and 49–97) agree on the per-layer dominant position-0 coordinate in
**80 of 80 layers**, on the same four-coordinate set {66, 1532, 6857, 7306}, and on the
L3 spike to 43.378 vs 43.440× uniform.

---

## EXPLORATORY (post-freeze, no confirmatory weight)

The frozen spec sized its estimand at k = 32. Result 2 showed the object is ~1 wide, so
the following pass looks at coordinate resolution. It was not pre-registered and is
labelled exploratory throughout. It is reported because the spec's width rider pointed
here, not because it came out interesting.

**E1. A handful of coordinates carry the first token across the entire stack, in
contiguous depth bands with sharp switches between them.** Tracking the argmax of
`pos0_sq` at `gate_proj_in` layer by layer: gemma-2b uses **one** coordinate (738) for all
18 layers; Qwen2.5-72B runs 733 (L0–L1) → 7730 (L2 onward, dominant in 57 of 80 layers,
median share 0.922); Llama-3.1-70B runs 66 (L0) → 7306 (L1–L4) → 1532 (L5–L79, dominant
in 65 of 80). Qwen2.5-14B and -32B both run transients → 1307 → 11 → 1307. A single
coordinate holds more than half of all position-0 energy in the majority of layers of
every model tested, and that dominance rises with scale within Qwen: median share 0.50
(7B) → 0.65 (14B) → 0.68 (32B) → **0.92** (72B).

**E2. Item 94's spike is the last layer of the first band.** Both ≥70B maxima sit
immediately before the first switch: Qwen-72B's 108× is coordinate 733 at L1, and 733 is
gone by L2 (rank 2784 of 8192); Llama-70B's 43× is coordinate 7306 at L3, and 1532 takes
over at L5. The banked description "the maximum RELOCATED from the last layer to layer 1"
describes one object moving. At coordinate resolution these are two bands of a switching
structure, and the late-layer maxima at 7B/14B/32B are at `o_proj_in`, where Result 3
voids the address. *Hypothesis-to-kill, not a finding:* the first-token maximum marks the
hand-over layer of the sink. It is killed by any model whose maximum sits mid-band.

**E3. Qwen2.5-14B and Qwen2.5-32B use the same coordinate indices for the same roles.**
Both have d = 5120. They share the coordinate set **{11, 1307, 3850, 4675}** and agree on
the layer-aligned dominant position-0 coordinate in **24 of 48** compared layers, against
a chance rate of 1/5120 (binomial P[X ≥ 24] ≈ **3e-76**). The cross-family control is
clean: Qwen2.5-72B vs Llama-3.1-70B, both d = 8192, share **0** coordinates and 0 of 80
aligned layers. *Limitation that must travel:* the banked data cannot establish that
Qwen2.5-14B and -32B were independently initialised and trained. If they share
initialisation or a distillation ancestor, this is expected rather than surprising. The
observation is reported; the interpretation is blocked on that fact.

---

## Critic pass (#9)

`scripts/vesalius_critic.py` re-derives every headline number by a path that imports
nothing from the instrument — `np.partition` where the instrument used `argsort`, a
reshape identity where it used `np.unique`, and the shipped CSV rather than in-memory
state. **All checks pass**, including the two exact conservation identities
(`Σ sum_sq = Σ pos_energy` and `Σ pos0_sq = pos_energy[0]`, both to 1e-12) and the two
alignment counts (24/48 and 80/80) recomputed from the raw npz.

---

## Pre-registered prediction grid, filled

| # | Prediction (logged before unblind) | Result | |
|---|---|---|---|
| P1 | Q1 SPIKE confirmation → IDENTITY | **AMBIGUOUS** (median J 0.143, CI [0.000, 0.264], 40% BH) | ✗ |
| P2 | Q1 LOW → trivial, ≥ 0.90 | **0.422** median J — position 0 does not simply read the global core even where it carries little energy | ✗ |
| P3 | layer-shuffle null median in SPIKE 0.10–0.40 | **0.000** | ✗ |
| P3b | effective width ≤ 8 → IDENTITY (narrow) | **15.9** stratum median (dragged by the Result-3 cells); **1.2 and 1.0** at the two γ-scaled spike cells | ✗ at the stratum |
| P4 | Q2 → SINK | **CONTEXT** at confirmation (2.33 vs a 2.0 bar); SINK at discovery (1.80) — the halves straddle | ✗ |
| P5 | Q3 → CONTAMINATED at the ≥100× cells | **CONTAMINATED**, worst Qwen2.5-72B L1 gate_proj_in, Δ32 = −0.143 | ✓ |
| P6 | relocation survives the γ-free site | rule **fires** (90.5× at L1) — but Result 3 compromises that site | ✓ (weakened) |
| P7 | scale vs depth → unresolved | **DEPTH-INDEXED fires**, SCALE-INDEXED does not | ✗ |
| P8 | Llama a/b stable | **stable**, 80/80 layer-aligned | ✓ |

**Two and a half of eight predictions landed.** The pre-registration did its job.

---

## What this changes

1. **Item 94 is verified and re-described.** The 108× is real, reproduces from the raw
   npz, and is the largest first-token concentration in the program. It is *one
   coordinate* at *one layer*, and calling it a relocation of the late-layer maximum
   conflates two structurally different objects (E2). The open-item register should carry
   the re-description, not the original phrasing.
2. **A live instrument defect (Result 3).** Position-0 coordinate claims at `o_proj_in`
   are void by construction. `o_proj_in` was named "the cleanest signature" in SHACKLETON
   E10 because it has no γ in front of it; for position-0 statistics it has a worse
   problem instead. Any future spec measuring position 0 must exclude `o_proj_in` or
   restrict to `sum_sq`.
3. **A reporting rule (Result 4).** Concentration numbers at cells with
   `pos0_x_uniform ≥ 20` are partly the first token and must be quoted with that share.
   Seven of 1194 banked cells are affected; all seven are listed in `vesalius_cells.csv`.
4. **The mission-facing question is still open.** Whether the first-token sink coordinate
   is *the same object* as `core32` is not answered: the frozen k = 32 test returned
   AMBIGUOUS and the honest reason is that the two objects are not the same size. The
   successor test is named below.

## Successor pre-registrations (Phase 0 inputs for the next spec)

- **V-1.** Re-ask Q1 at the object's own width: is the single sink coordinate a member of
  `core32` at the same cell, and does ablating *it alone* reproduce the `core32` ablation
  cost measured in AMUNDSEN AM-1? Killer: the sink coordinate sits outside `core32` and
  its ablation costs nothing. This is the intervention that would turn a description into
  a result (#7).
- **V-2.** The γ question Result 6 leaves open: download the Qwen2.5-72B
  `post_attention_layernorm` weights and test whether coordinate 733's L1 spike survives
  γ-normalisation. Killer: γ[733] is a top-decile entry and the spike is proportional.
- **V-3.** Settle Result 5 with more cells — it currently rests on n = 5 straddling the
  bar.
- **V-4.** Resolve E3's blocker: establish whether Qwen2.5-14B and -32B share
  initialisation. If independent, the shared coordinate indices are a substantive finding
  about where sinks land; if not, it is bookkeeping.

## Threats carried forward

The SPIKE stratum is **7 of 1194 cells** — the frozen 20× bar selected far less than
expected, and every stratum statistic here is small-n. All Qwen rungs have a single window
slice, so no within-model stability estimate exists for them; Llama's exact a/b agreement
bounds the instrument's slice sensitivity but is not transferable as a Qwen error bar.
One corpus (wikitext-103 test, 98 × 512 tokens); no corpus-generality claim is made.
Qwen has no BOS while Llama and gemma do, so "the first token" is not one object across
families — gemma, the model with a real BOS, shows the *weakest* first-token
concentration of all six (max 6.7× uniform, never reaching the SPIKE bar).

## Prior art

Not yet cited. Attention sinks (StreamingLLM), massive activations (Sun et al.) and
Chen et al. arXiv:2603.17771 are the obvious neighbours, and E1/E2 look like the
massive-activation phenomenon measured at a scale that work does not reach. Per spec §12
and the repo's cite-verify gate, **no citation enters this document until its specific
supporting sentence is checked at the source** and tagged predicted-by vs consistent-with.
That check is unrun; the neighbours are named here only to say where to look.
