# VESALIUS — program spec / pre-registration

**What is the first-token spike made of?** Mining the banked frontier-scale activation
atlases (Qwen2.5 7B/14B/32B/72B · Llama-3.1-70B · gemma-2b) at per-coordinate and
per-position resolution.

- **Status:** PRE-REGISTRATION. Confirmatory for §1 Q1–Q3; exploratory where labelled.
- **Freeze:** branch `science/vesalius`, worktree `../ntm-frozen-gemma-vesalius`.
  Freeze tag `vesalius-freeze-2026-08-20`; commit SHA and UTC stamped into
  `vesalius_freeze.json` at freeze, before any statistic in §6 is computed.
- **Parents:** SHACKLETON V1 (`2026-08-16_shackleton_journal.md`, closeout review
  `2026-08-18_shackleton_closeout_review.md`); AMUNDSEN AM-4
  (`2026-08-19_amundsen_result.md`); open-items H1/H5 and queue item **94**
  (`2026-08-19_open_items_collection.md`, `2026-08-14_queue_addendum_post_start.md`).
- **Compute:** **zero GPU.** Offline CPU over ~150 MB of banked `actstats.npz`
  sufficient statistics already on S3. This is the CLAUDE.md commitment-4 arm: the
  most interesting question here is already paid for.
- **Provenance rule (#6):** every number in the result doc resolves to a row of
  `vesalius_metrics.json`, which names the generating function, the input npz S3 key,
  and that file's ETag. No number is quoted from any prior report, journal, or memory
  note — including the numbers in §0.3 below, which are re-derived by this spec's own
  code from the raw npz before use.

---

## 0. What already exists, and what this spec is allowed to claim

### 0.1 The banked substrate (verified at the artifact, 2026-08-20)

`infra/vast/cells/v1_actstats.py` banks, per (model, layer, site), in float64:

| array | shape | meaning |
|---|---|---|
| `sum_sq` | (d,) | Σ over all tokens of h_j² — per-coordinate energy |
| `sum_quad` | (d,) | Σ over all tokens of h_j⁴ — per-coordinate 4th moment |
| `pos_energy` | (512,) | Σ over coordinates of h² at each window position |
| `pos0_sq` | (d,) | Σ of h_j² **at position 0 only** |

Sites: `q_proj_in`, `o_proj_in`, `gate_proj_in` (house `humboldt_act` discipline).
Corpus: wikitext-103-raw-v1 test, 98 windows × 512 tokens, per-model tokenizer
(`infra/vast/prepare_corpus.py`).

**Rung manifest** (S3 bucket `pg-lineage-769063704696`, all keys verified present):

| model | layers | d | cells | npz key |
|---|---|---|---|---|
| Qwen2.5-7B | 28 | 3584 | 84 | `results/shackleton_r_v1_7b/cells/v1_7b_actstats/actstats.npz` |
| Qwen2.5-14B | 48 | 5120 | 144 | `results/shackleton_r_v1_14b/cells/v1_14b_actstats/actstats.npz` |
| Qwen2.5-32B | 64 | 5120 | 192 | `results/shackleton_r_v1_32b/cells/v1_32b_actstats/actstats.npz` |
| Qwen2.5-72B | 80 | 8192 | 240 | `results/shackleton_r_v1_72b/cells/v1_72b_actstats/actstats.npz` |
| gemma-2b | 18 | 2048 | 54 | `results/shackleton_r_v1_anchor_gemma2b/cells/anchor_gemma2b_actstats/actstats.npz` |
| Llama-3.1-70B **slice a** | 80 | 8192 | 240 | `results/amundsen_am4_llama70b/cells/am4_actstats_a/actstats.npz` |
| Llama-3.1-70B **slice b** | 80 | 8192 | 240 | `results/amundsen_am4_llama70b/cells/am4_actstats_b/actstats.npz` |

Total **1194 cells** over 7 banked sweeps. Llama slices a/b are **disjoint window
sets** (windows 0–48 and 49–97 of the same corpus) — a built-in independent
replication of every Llama number.

**Position 0 is not the same object across families.** `prepare_corpus.py` prepends BOS
only when the tokenizer has one. Qwen2.5 has no BOS: position 0 is an ordinary content
token, and — because all four Qwen rungs share `corpus_sha256 = e7ab3704…` — it is the
**identical** token in the identical context at every rung. Llama-3.1 and gemma prepend
BOS (verified: `corpus_llama31_70b.npy[:,0]` is 128000 in all 98 windows). Every
cross-family statement in this spec carries that asymmetry explicitly.

### 0.2 What has already been mined from this substrate

Only four scalars per cell, all from `sum_sq` and two entries of `pos_energy`: the
top-k / bottom-k / random-band share curves at k ∈ {8,32,128,512}, `pos0_share`,
`pos_share_tail_mean`, `participation_ratio`, `top_coord`, and two kurtosis proxies
(`infra/vast/analysis_v1.py`).

**`pos0_sq` — the per-coordinate profile at position 0 — has never been used** beyond
its single scalar summary `pos0_top_coord_share`. **`pos_energy[1:]` has never been
used** beyond its mean. `sum_quad` has been used only at the argmax coordinate and the
median. That is the mine.

### 0.3 Disclosure — what the author saw before freeze (blind-analysis honesty, #2)

Before writing this spec the author computed, from the banked atlas JSONL and the
banked AM-4 artifacts, the per-model max and median of `pos0_share / pos_share_tail_mean`
and confirmed item 94 at the artifact. Those quantities, and every quantity derived from
`sum_sq` alone, are therefore **SEEN**. Results resting on them are labelled
**VERIFICATION**, not confirmation, throughout.

**Not seen, and blind at freeze:** every quantity derived from `pos0_sq`, from
`rest_sq := sum_sq − pos0_sq`, from `sum_quad`, or from `pos_energy[1:]` beyond its
mean. Q1, Q2 and Q3 below rest **only** on those. No threshold in §6 was chosen after
looking at any of them.

---

## 1. Question, competing hypotheses, falsification table

### The decision being made

The program's central object is `core32`: the top-32 coordinates by **all-token** energy
— the "conserved core" / optimizer sink that Paper 1 and Paper 2 are written about. The
largest concentration ever measured in the program is a **positional** object: 108×
uniform first-token energy at Qwen2.5-72B layer 1. Nobody has checked whether these are
the same thing.

- If they are the same → item 94 is a depth statement *about the program's own object*,
  it belongs in Paper 2's mechanism section, and every banked concentration number at a
  high-`pos0_share` cell must be reported with its position-0 share disclosed.
- If they are different → **the largest concentration in the program is not the object
  the program studies**, the sink account may not claim it, AM-4's cross-family "in kind"
  replication is about a third object, and item 94 becomes its own question.

Different next actions either way. The experiment is worth running.

### Q1 (primary, confirmatory) — is the first-token spike the core?

**H1-IDENTITY.** The coordinates carrying position-0 energy are the coordinates carrying
all-other-position energy. The first-token spike is the core, loaded positionally.

**H1-DISTINCT.** Position 0 concentrates on coordinates that the rest of the sequence does
not use. The spike is a distinct object.

**H1-GLOBAL-BASIS (the boring one).** There is no *position-specific* address at all.
Both rankings simply recover the model's global high-energy basis, which is shared
across the whole stack, so the position-0 ranking overlaps the rest-of-sequence ranking
of a **different layer** just as well as its own. Any overlap is then a fact about the
model's basis, not about position 0.

**H1-TRIVIAL-WIDTH (the second boring one).** The overlap is carried by a handful of
massive-activation coordinates that are large at every position, so the "shared address"
is 3–5 coordinates wide, not 32. (Item 91's standing rule in its live form: a
coordinate-localization claim needs a null that a magnitude artifact would also pass.
For a *set-overlap* statistic a label-permutation null is degenerate — permuting labels
of a vector yields a uniformly random top-k set, so it is exactly the uniform null and
adds nothing. The two structured controls below replace it.)

**Circularity control, and why the contrast is exactly computable.** `pos0_sq` is a
*component* of `sum_sq`, so overlap with `sum_sq` is mechanically inflated wherever
`pos0_share` is large — at Qwen-72B L1 that is ~21% of all energy. The contrast is
therefore run against the **complement**, `rest_sq := sum_sq − pos0_sq`, the energy at
positions 1–511 only. Both `sum_sq` and `pos0_sq` are banked in float64 and the
identity `Σ pos0_sq = pos_energy[0]`, `Σ sum_sq = Σ pos_energy` is asserted exactly by
the existing dry-run (`infra/vast/dryrun_v1.py`), so `rest_sq` is exact, not estimated.

### Q2 (confirmatory) — is position 0 a point, or the head of a decay?

**H2-SINK.** Position 0 alone is elevated; positions 1,2,3… sit at the corpus baseline.
The object is a positional sink.

**H2-CONTEXT.** Energy decays smoothly over the first several positions. The object is a
low-context effect of chunking wikitext into 512-token windows, and "first-token
concentration" is a window artifact that would shrink with context.

### Q3 (confirmatory) — is the banked concentration result position-0-driven?

The program's live claim — γ-floor concentration scale-stable 7B→72B — is computed on
`sum_sq`, which contains position 0. **H3-INDEPENDENT:** recomputing the top-32 share on
`rest_sq` leaves it materially unchanged at every cell. **H3-CONTAMINATED:** at
high-`pos0_share` cells the concentration collapses once position 0 is removed.

### Q4 (VERIFICATION, not confirmatory) — the item-94 relocation and its γ confound

**H4-RELOCATION.** The depth of maximum first-token concentration moves from the last
layer (7B/14B/32B) to layer 1 (72B), and Llama-3.1-70B does the same in kind.
**H4-GAMMA.** It is a γ-division artifact of the RMSNorm-scaled sites. `q_proj_in` and
`gate_proj_in` are post-RMSNorm; **`o_proj_in` has no γ in front of it** and is the
discriminator. The identical rider killed SHACKLETON's late-layer relocation claim
(journal E10) and was never applied to the pos0 statistic.
**H4-DEPTH.** It is not scale but depth: Qwen-72B and Llama-70B both have exactly 80
layers, Qwen-32B has 64. Discriminator: layer **index** vs **depth fraction**, plus the
18-layer gemma anchor.

### Falsification table

| Hypothesis | Killed by |
|---|---|
| H1-IDENTITY | median overlap of top-32(`pos0_sq`) with top-32(`rest_sq`) not clearing the permutation null at BH-FDR 0.05 in the confirmation half |
| H1-DISTINCT | that overlap clearing the null with median Jaccard ≥ 0.25 |
| H1-GLOBAL-BASIS | observed `J` exceeding the **layer-shuffle** null median at ≥ 2/3 of confirmation SPIKE cells, BH-significant |
| H1-TRIVIAL-WIDTH | `J` still clearing both nulls at **k = 128**, and the position-0 participation ratio implying an effective width > 8 coordinates |
| H2-SINK | `pos_energy[1]/median(pos_energy[4:])` ≥ 2 at the spike cells (elevation extends past position 0) |
| H2-CONTEXT | positions 1–3 sitting within [0.5, 2]× the position-4-onward median at the spike cells |
| H3-INDEPENDENT | top-32 share on `rest_sq` differing from the banked `sum_sq` value by > 0.05 absolute at any cell with `pos0_share` < 0.01 |
| H3-CONTAMINATED | that difference staying ≤ 0.05 at every cell, including the ≥100× spike cells |
| H4-RELOCATION | the 72B argmax layer moving off L ≤ 2 at the γ-free site `o_proj_in` |
| H4-GAMMA | the relocation surviving at `o_proj_in` at a ratio ≥ 20× uniform |
| H4-DEPTH | 32B (64 layers) and 72B (80 layers) sharing an argmax **depth fraction** rather than sharing an argmax **layer index** with Llama-70B |

### Minimum Decisive Experiment

**For one cell — Qwen2.5-72B, layer 1, `o_proj_in` (the γ-free site of the largest
spike) — compute the Jaccard overlap of top-32(`pos0_sq`) with top-32(`rest_sq`), and
its 1000-draw label-permutation null.** One npz, two `argsort`s, one loop. Everything
else in this spec is corroboration: the other 1193 cells, the other five models, the
positional profile, and the concentration recomputation.

### Pre-mortem (Klein) — and the pre-specified response

| Assumed failure | Response, frozen now |
|---|---|
| Overlap is trivially 1.0 everywhere because `pos0_share` is tiny and `rest_sq ≈ sum_sq` | Expected at low-`pos0_share` cells and **is not evidence**. The estimand is restricted to the pre-declared SPIKE stratum (§4.3); low-share cells are reported as the degenerate control, never pooled with them. |
| Dead coordinates (item 95(b): 370,688 dead entries at L0) make `argsort` ties arbitrary | Ties broken by coordinate index, logged; cells whose top-32 of either vector contains a zero-energy coordinate are flagged `degenerate` and excluded from the primary estimand, counted in the report. |
| `rest_sq` goes negative from float64 cancellation | Assert `rest_sq ≥ -1e-9 · max(sum_sq)` and clip at 0, logging the worst violation. Fail loud if it exceeds that. |
| Llama slices a/b disagree | That IS the stability readout. Disagreement (sign flip or >2× on any headline) is reported as INSTRUMENT-UNSTABLE for Llama and the Llama claim is withheld — Qwen claims stand. |
| Everything is null | The nulls are the result. Q1-null is a real, publishable constraint on the sink account and is written up in the same register as a positive. |
| S3 objects moved or differ from the local JSONL copies | Preflight (§9) fails loud on ETag/shape mismatch; there is no fallback path and no synthetic data. |

---

## 2. Estimand (ICH E9, five attributes)

- **Population.** The 1194 banked (model, layer, site) cells of §0.1; primary estimand
  restricted to the **SPIKE stratum** defined in §4.3 without reference to any Q1–Q3
  statistic.
- **Treatment / contrast.** Observed top-32 Jaccard overlap between the position-0
  coordinate ranking and the positions-1–511 coordinate ranking, **minus** the median of
  its magnitude-matched label-permutation null at the same cell.
- **Variable.** Per cell:
  `J = |top32(pos0_sq) ∩ top32(rest_sq)| / |top32(pos0_sq) ∪ top32(rest_sq)|`, i.e.
  `m/(64−m)` for intersection size `m`.
- **Intercurrent events.** Degenerate cells (zero-energy coordinate inside either
  top-32) are excluded and counted; cells failing the `rest_sq` non-negativity assert
  abort the run.
- **Summary measure.** Median `J − J_null` over the stratum, with a **10,000-draw
  bootstrap 95% CI over cells**; per-cell one-sided permutation p-values combined under
  **Benjamini–Hochberg at FDR 0.05**.

**Instrument identity (#13).** `infra/vast/analysis_vesalius.py`, functions
`cell_stats(sum_sq, sum_quad, pos_energy, pos0_sq, k, rng, n_draws)` →
dict of the §6 statistics, and `layer_shuffle_null(pos0_sq, rest_by_layer, k)` → array of null Jaccards,
one per other layer of the same model and site. Forward condition: none — the forwards were run and banked in
August 2026 under the frozen SHACKLETON/AMUNDSEN conditions (bf16, sdpa, `eval()`,
`no_grad`). Per-unit alignment key: `f"{rung}|L{layer:02d}|{site}"`.

---

## 3. Design

Four waves, all offline, all one session:

- **W1 — preflight (#12).** Re-derive `pos0_share`, `top_share@32` and
  `excess_over_random_p99@32` for every cell from the raw npz and match the banked
  atlas JSONL to < 1e-9. Nothing proceeds until this is green. This also re-derives
  item 94's 108× / 90.5× by an independent path from the artifact (Q4 VERIFICATION).
- **W2 — Q1**, the MDE and its 1193 corroborating cells.
- **W3 — Q2 and Q3**, both free once the npz are open.
- **W4 — Q4** depth/scale/γ table across all 7 sweeps.

Nothing more is built. The simplest instrument that answers Q1 is two `argsort`s and a
permutation loop; no new abstraction, no new forward, no GPU.

---

## 4. Data

### 4.1 Manifest
The seven npz of §0.1. Each is fetched once to the session scratchpad, its **S3 ETag and
byte size recorded** in `vesalius_metrics.json`, and its `actstats_flags.json`
cross-checked for `n_layers`, `window`, `corpus_sha256`, `dtype`, `sites`.

### 4.2 Discovery / confirmation split (#5)
- **Discovery half:** gemma-2b (54 cells) and Qwen2.5-7B (84 cells).
- **Confirmation half, sealed:** Qwen2.5-14B, -32B, -72B, Llama-3.1-70B slices a and b.
- Rules in §6 are frozen **before any cell is opened**; the discovery half exists to
  promote at most **k = 3** pattern claims, which are then tested **once** on the
  confirmation half under BH-FDR. Headline numbers are confirmation-half numbers.
- The analyst does not tune anything on the confirmation half. Llama slice **a** is the
  discovery slice *within* Llama and slice **b** its confirmation.

### 4.3 The SPIKE stratum (defined now, from SEEN quantities only)
A cell is in the SPIKE stratum iff `pos0_share × 512 ≥ 20`, i.e. position 0 carries at
least 20× uniform energy. **20× is not a new number**: it is the bar already frozen in
AMUNDSEN's AM-4 rule, imported here for stratum definition only, not as a decision
threshold for any Q1–Q3 claim. It depends only on `pos_energy[0]`, which is SEEN, and on
nothing this spec is testing. Cells below it form the LOW stratum, reported separately.

### 4.4 Forward-condition parity and contamination
All seven sweeps used the same code path, dtype and site discipline; the only deliberate
differences are model, tokenizer and — for Llama — the window slice. Contamination is not
applicable: no training, no held-out labels, one fixed public corpus.

---

## 5. Controls (#3) — each gating a named claim

| Control | Construction | Gates |
|---|---|---|
| **Positive** | W1 preflight: banked atlas values re-derived from raw npz to < 1e-9 | that the reader is wired to the right arrays at all |
| **Uniform null** | `E[J]` for two independent uniform top-k sets, computed analytically and by 1000 label-permutation draws (the two agree by construction) | Q1 — the floor; shows what the weak null alone would have licensed |
| **Layer-shuffle null** (primary matched null) | `J(top-k(pos0_sq at (L,site)), top-k(rest_sq at (L′,site)))` for every other layer L′ ≠ L of the same model and site | Q1 — H1-GLOBAL-BASIS. Preserves the model, the site, the magnitude class and the residual-stream basis; destroys only the layer-and-position pairing. A demanding null by construction, because neighbouring layers share a basis |
| **k-ladder + width** | `J` at k ∈ {8, 32, 128}, plus the participation ratio of `pos0_sq` (effective coordinate count `PR·d`) and the Spearman ρ between `pos0_sq` and `rest_sq` over all d coordinates | Q1 — H1-TRIVIAL-WIDTH; separates a 32-wide shared core from 3–5 massive activations |
| **Degenerate control** | the LOW stratum, where `rest_sq ≈ sum_sq` forces `J → 1` | Q1 — proves the statistic *can* return the trivial answer, so a high `J` in SPIKE is not automatic |
| **Slice replication** | Llama a vs b, disjoint windows | every Llama number |
| **Site control** | `o_proj_in` has no γ in front of it | Q4 — H4-GAMMA |
| **Shuffle** | position-label shuffle of `pos_energy` before the Q2 profile statistic | Q2 |
| **Scale control** | gemma-2b (18 layers) and Qwen-7B (28) anchor the depth-fraction reading | Q4 — H4-DEPTH |

---

## 6. Metrics and frozen decision rules

All thresholds below are fixed at freeze, before any `pos0_sq`/`rest_sq`/`sum_quad`/
`pos_energy[1:]` value is read.

**Q1.** Per cell, at k = 32 (primary) and k ∈ {8, 128} (the ladder): `J`,
`J_uniform_null` (analytic `E[J]`), `J_layer_null_median` over all L′ ≠ L, and a
one-sided p from the layer-shuffle draws with the +1/(n+1) correction. Stratum summary:
median `J − J_layer_null_median` with a 10,000-draw bootstrap 95% CI over cells; BH-FDR
0.05 over the stratum's cells.
- **IDENTITY** iff, in the confirmation half's SPIKE stratum at k = 32, median
  `J − J_layer_null_median` > 0 with a CI excluding 0, **and** ≥ 2/3 of cells are
  BH-significant against the layer-shuffle null, **and** median `J` ≥ 0.25.
- **DISTINCT** iff the CI excludes 0 in the **negative** direction, or median `J` < 0.05
  with < 1/3 of cells BH-significant.
- **GLOBAL-BASIS** iff median `J` ≥ 0.25 while the layer-shuffle CI covers 0 — the
  overlap is real against the uniform null but is not specific to the cell's own layer.
- **AMBIGUOUS** otherwise. No post-hoc rule may convert AMBIGUOUS into anything else.
- **Width rider, reported with every verdict:** the k-ladder and the effective width
  `PR(pos0_sq)·d`. A verdict of IDENTITY carrying effective width ≤ 8 is reported as
  **IDENTITY (narrow)** and may not be described as a 32-dimensional core.

**Q2.** Per SPIKE cell: `r_p = pos_energy[p] / median(pos_energy[4:])` for p ∈ {1,2,3}.
- **SINK** iff median `r_1` over SPIKE cells ∈ [0.5, 2] (and likewise `r_2`, `r_3`).
- **CONTEXT** iff median `r_1` ≥ 2 **and** `r_1 > r_2 > r_3` in ≥ 2/3 of SPIKE cells.
- **AMBIGUOUS** otherwise.

**Q3.** Per cell: `Δ32 = top32_share(rest_sq) − top32_share(sum_sq)`.
- **INDEPENDENT** iff `max |Δ32|` over the LOW stratum ≤ 0.05 **and** over the SPIKE
  stratum ≤ 0.05.
- **CONTAMINATED** iff `max |Δ32|` over the SPIKE stratum > 0.05.
- Reported either way as a per-cell table; the SPIKE-stratum maximum is stated in the
  result doc regardless of verdict, and any banked concentration number at an affected
  cell is flagged for the Paper-1/Paper-2 tables.

**Q4 (VERIFICATION).** Per (model, site): argmax layer and value of
`pos_energy[0] × 512`; depth fraction `layer / (n_layers − 1)`; the median over layers.
- **RELOCATION-SURVIVES-γ** iff the 72B `o_proj_in` argmax sits at L ≤ 2 with value ≥ 20.
- **SCALE-INDEXED** iff argmax **layer index** matches between Qwen-72B and Llama-70B
  while their depth fractions match trivially (both 80 layers) **and** Qwen-32B's argmax
  depth fraction differs from Qwen-72B's by ≥ 0.5.
- **DEPTH-INDEXED** iff argmax depth fraction is within 0.1 across ≥ 3 of the 6 models.

**Multiplicity.** BH-FDR 0.05 within each question, over the cells of that question's
stratum. Discovery-half values are reported as generators only and are labelled
upward-biased.

---

## 7. Statistical analysis plan

- Every summary carries a 10,000-draw bootstrap 95% CI resampling **cells**.
- Permutation nulls: 1000 draws per cell, `numpy.random.default_rng(1337)`, seed logged.
- Effects are reported against the matched null, never against zero.
- Llama a/b give a direct stability estimate for every Llama statistic; the reported
  Llama value is the **more conservative of the two slices** (AM-4's own convention:
  min of the maxima).
- No p-value is reported without its effect size and CI.

---

## 8. Threats-to-validity budget

| Threat | Effect on result | Mitigation |
|---|---|---|
| `pos0_sq ⊂ sum_sq` circularity | inflates Q1 overlap where the spike is large | contrast run against `rest_sq`, exactly computed |
| Magnitude profile shared by both rankings | manufactures overlap with no address structure | magnitude-matched label-permutation null (item 91 standing rule) |
| Dead / zero coordinates | arbitrary `argsort` ties | degenerate flag + exclusion + count reported |
| Max-over-1194-cells statistic | any headline max is a selected extremum | every max reported beside its stratum median and its cell count (item 48 lesson) |
| Qwen has no BOS; Llama and gemma do | "first token" is not one object across families | stated at every cross-family sentence; gemma is already VOID-INSTRUMENT for cross-family BOS comparison (SHACKLETON E11) and that token travels |
| 80-layer coincidence (72B, Llama-70B) | scale/depth confound | H4-DEPTH discriminator + gemma/7B anchors; if unresolved, reported as unresolved |
| Single window slice for all Qwen rungs | no within-model stability estimate for Qwen | disclosed as a limitation; Llama a/b bounds the instrument's slice sensitivity and that bound is quoted as an upper limit, not transferred as a Qwen error bar |
| 512-token window | position 0 is a chunk boundary, not a document start | Q2 is exactly this test |
| Author saw the `sum_sq`-derived quantities pre-freeze | Q4 cannot be confirmatory | Q4 labelled VERIFICATION throughout; Q1–Q3 rest on unseen arrays only |
| One corpus (wikitext) | external validity | disclosed; no corpus-generality claim is made |

---

## 9. Blind protocol and runbook (autonomous, no check-ins)

1. **Dry-run gate (weight-free, #13).** `pytest tests/test_vesalius.py` — pure logic on
   tiny synthetic tensors: `rest_sq` identity, Jaccard arithmetic, permutation-null
   symmetry, BH monotonicity, degenerate-tie flagging. Must pass before freeze.
2. **Freeze.** Commit spec + instrument + tests; write `vesalius_freeze.json` with SHA
   and UTC. Nothing after this edits §6.
3. **Fetch.** Seven npz to the session scratchpad; record ETag + size; cross-check flags.
4. **W1 preflight (#12).** Re-derive banked atlas values; abort loudly on any mismatch
   > 1e-9. This is the first computation of the run.
5. **W2 → W3 → W4** in order, discovery half opened before confirmation half within each.
6. **Unblind once.** Fill §11 exactly as frozen.
7. **Critic pass (#9).** Adversarial re-derivation of every headline number by an
   independent path before belief.

**Blocked-path pivot rule.** If a npz is unreadable or an assert fires, that sweep is
marked `BLOCKED` with its reason in the journal and the run continues on the remaining
sweeps; the affected question is reported with reduced coverage and an explicit count.
The run halts only if W1 fails for **all** sweeps.

**Session charter.** One session, four waves, ~1200 cells of pure numpy. If a session
boundary is reached it may fall only between waves, and requires
`vesalius_HANDOFF.md` (ledger, open items, exact next action).

**Every status line begins with run/unrun/blocked counts over the full 1194-cell roster.**

---

## 10. Artifacts

| Artifact | Contents |
|---|---|
| `vesalius_freeze.json` | freeze SHA, UTC, spec sha256 |
| `vesalius_cells.csv` | one row per cell: every §6 statistic |
| `vesalius_metrics.json` | every number the result doc or a figure cites, keyed, with generating function + input ETag |
| `vesalius_expectations.jsonl` | the §11 grid, written at freeze |
| `2026-08-20_vesalius_journal.md` | live journal, appended at each wave, predictions logged before unblind |
| `2026-08-20_vesalius_result.md` | result doc; headline = confirmation half |
| `figures/vesalius/` | F1 overlap-vs-null by stratum · F2 positional profile · F3 Δ32 concentration recomputation · F4 depth profile all 6 models. Every panel: CI, null overlaid, plain-language title, provenance footer, PNG + PDF, colourblind-safe |

---

## 11. Pre-registered prediction grid (filled at unblinding, whatever lands)

| # | Question | Frozen outcomes | Author's prediction, logged before unblind | Result |
|---|---|---|---|---|
| P1 | Q1 SPIKE stratum, confirmation half | IDENTITY / DISTINCT / MAGNITUDE-CONFOUNDED / AMBIGUOUS | IDENTITY | |
| P2 | Q1 LOW stratum (degenerate control) | `J → 1` trivially | trivial, ≥ 0.9 median | |
| P3 | Q1 layer-shuffle null median in SPIKE | value | 0.10–0.40 (neighbouring layers share a basis) | |
| P3b | Q1 effective width `PR(pos0_sq)·d` in SPIKE | value | ≤ 8 — i.e. IDENTITY (narrow) | |
| P4 | Q2 | SINK / CONTEXT / AMBIGUOUS | SINK | |
| P5 | Q3 | INDEPENDENT / CONTAMINATED | CONTAMINATED at the ≥100× cells | |
| P6 | Q4 γ discriminator | RELOCATION-SURVIVES-γ or not | survives | |
| P7 | Q4 scale vs depth | SCALE-INDEXED / DEPTH-INDEXED / unresolved | unresolved at n=6 | |
| P8 | Llama a/b stability | stable / INSTRUMENT-UNSTABLE | stable | |

---

## 12. Compute budget and references

**Budget: $0 GPU, ~150 MB transfer, one CPU-minute class of work.** No rental, no
image, no launcher. This spends nothing and can therefore only be paid for by curiosity —
CLAUDE.md commitment 4.

**Prior art, to be verified at claim level before any citation enters the result doc:**
attention sinks (Xiao et al., StreamingLLM), massive activations (Sun et al.), and
Chen et al. arXiv:2603.17771 — which, per the banked open-items note H1, stops at ~9B and
therefore does not cover the 72B/70B rungs here. **None of these is cited in the result
doc until its specific supporting sentence is checked at the source and recorded**; the
claim-level check and a predicted-by / consistent-with tag are mandatory (#Phase 4).
