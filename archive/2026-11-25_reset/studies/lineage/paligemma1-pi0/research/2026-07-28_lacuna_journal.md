# LACUNA — execution journal (live)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Spec: `2026-07-27_lacuna_program_spec.md` (sha256 `9964d5d6…`), frozen 2026-07-28T00:12:34Z on
`science/lacuna` @ `c97f7b2`, tag `lacuna-freeze-program-2026-07-28`. Worktree
`../ntm-frozen-gemma-lacuna`. Compute: AWS `pg` (no Modal credits).

Numbers here are pointers to artifacts, never the authority. Every value in the eventual result doc
is recomputed from `out/metrics.json` on S3.

---

## 2026-07-27 → 28 · implementation + G0 + freeze

**Substrate audit before writing any code.** The safetensors *headers* of `lerobot/pi0_base`,
`lerobot/pi05_base` and `google/paligemma-3b-pt-224` were read by HTTP range request (no weights
downloaded, control plane only). That single step decided the whole shell design and caught a
sizing trap:

| repo | paligemma-side inventory |
|---|---|
| pi0 @`25c379b` | vision_tower **437** · multi_modal_projector **2** · language_model **163** · `paligemma.lm_head` **[257152, 2048]** · (+ gemma_expert, action heads) |
| pi05 @`7de6639` | identical paligemma-side layout |
| PG1 @`35e4f46` | vision_tower 437 · projector 2 · language_model 163 · `embed_tokens` **[257216, 2048]** |

The 64-row gap is not padding-only: PaliGemma's `<image>` placeholder id **257152** lives inside
it. Resizing the shell down to the policy's head width — the obvious implementation — would delete
the image placeholder and silently break the multimodal forward. AMENDMENT-A2 writes the policy
head into rows `[0:257152]` and keeps PG1's rows above, which are a placeholder (overwritten by
projected image features every forward) plus padding.

**G0 caught a defect in the frozen decision rule — before freezing.** The spec's §6.1-G0 mandates
replaying a known event: *"a synthetic 'policy ≈ null' row must emit `consumed`"*. It did not. The
rule as written was `consumed := upper95(S) < θ_null`, but θ_null (the 97.5th percentile of the S a
floor row scores against itself) is **smaller than S's own sampling half-width**, so a genuinely
at-floor row cleared it about half the time and read `partial`. `consumed` could not reliably fire.
Corrected pre-freeze as AMENDMENT-A5: the LABEL is now a band-membership statement about the point
estimate plus a retention-exclusion guard; the CONFIRMATORY standard (`p_above_band` on the
bootstrap draws, which is what enters BH) is untouched. This is the dry-run doing its job — the
defect was in the rule, not the data, and it would have under-reported exactly the outcome the
program's primary hypothesis turns on.

**Eleven pre-freeze amendments** are tabulated in spec §0.1 with the artifact that forced each and
the direction each is conservative in. The load-bearing ones: A1 (R6's ΔW is matched to the
**PG1→π0** hop — the spec named no hop, and R6 is the denominator of every S), A4 (STITCH-0 keeps
PG1's extended-vocab embedding, so **Δ_install is a lower bound**), A10 (below).

**A10 — a power problem read off an artifact, not discovered after the fact.**
`results/vlat/metrics.json` records PG1's MMLU-MCQ at **27.35** against a random-decoder floor of
**24.33**. With PG1 as the text CEILING the band is 3.0pp — far under G3's 15pp. The text ladder
therefore reports S against *both* PG1 (lineage denominator) and base gemma-2b (power denominator),
each with its own gate, and carries no confirmatory weight either way. **Registered expectation:
the 4A-cloze cell is probably power-limited on the MCQ axis; the cloze axis may have more range
(REPRICE's letter-vs-content dissociation).**

**G0 result (`results/lacuna_offline`, exit 0, green).** Sections A–E: the two mandated replays fire
correctly; every failure branch fires (under-powered G3, inverted G3, saturated θ_null, G5 on and
off, BH with a VOID member excluded from m, range-guard saturated *and* collapsed); the hash-parity
splitter partitions 4000 real md5 keys 50.4/49.6; `install_canon` raises on both an unknown key and
a shape mismatch; the matched-ΔW surgery reproduces its target Frobenius norm to 1e-4 and leaves
1-D norms at base; a planted rank-1 ΔW falls below the shape-matched srank band while 8 fresh
full-rank draws do not; all four battery tasks stream and their gray-128 twins are constant.

**Freeze.** 36/36 reuse-ledger entries machine-verified against the tree (`scripts/lacuna_freeze.py`
fails the freeze if any cited symbol has moved). Resolved SHAs banked in
`lacuna/freeze.json`.

**First jobs away (runbook §9 steps 3–5, launched 2026-07-28T00:1x UTC):**
`lacuna_a2_bytes` (CPU r7i.4xlarge — the curiosity-first free shot, byte-compare first),
`lacuna_preflight` (g6e.2xlarge — P1/P2/G2/G4/S1/S2), `lacuna_a2_geom` (g6e.2xlarge — 2d),
`lacuna_a3_f0` (g6e.2xlarge — Arm-3 feasibility, run early on purpose: if Arm 3 is infeasible the
budget should move to Arms 1–2 now, not after the ladder).

---

## 2026-07-28 · step 3 — the free shot lands (Arm 2a)

**G2 passed digit-exact on the PG1 shell**: recomputed blank-image wikitext ppl
**22.42582860877315** against the invcore-FUNC anchor 22.42583, |Δ| = 1.4e-6. The shell is the
frozen instrument.

**The vision tower is NOT byte-frozen — and its principal subspaces ARE preserved.** From
`results/lacuna_a2_bytes` (recompute from the artifact; these are log values pending the final
aggregate):

| comparison | max\|Δ\| (stored fp32) | verdict |
|---|---|---|
| π0 vs PG1 vision tower (437 keys) | **0.9385** | **H_vision-frozen KILLED** |
| π0.5 vs PG1 vision tower | **1.8994** | **H_vision-frozen KILLED** |
| π0 top-k left-subspace overlap | median **0.6755** vs matched-rotation null p95 **0.0298** | **preserved** (≈23× the null) |

Both confirmatory 2a hypotheses were pre-registered with the observation that kills each. The first
died: the VLA hop *does* rewrite the vision tower, and π0.5 moves it about twice as far as π0 —
consistent with π0.5's web/VL co-training touching more of the VLM, though that reading is a
hypothesis-to-kill, not a finding. The second survives so far: what moved did not rotate the tower
out of its own principal subspaces.

This is exactly the cell the program was written to fill — 8A–8D, "planned day one, never
measured". It cost one CPU instance.

**Failure banked (fixed):** the first `lacuna_preflight` launch died at the CIDEr leg —
`pycocoevalcap` is not in the pg AMI; the house shim is `_inherit_shared.install_pg()`. Added to
every CIDEr-touching job and relaunched. The G2 gate had already passed before the crash, and the
incremental write kept it. A second launch died at P2: `pg` ships only `infra/` to the instance, so
`results/vlat/metrics.json` isn't there — the anchors now come from an S3 copy of the artifact with
its sha256 asserted in-run (still READ from the artifact, never transcribed).

---

## 2026-07-28 · the 2d instrument failed its own range check — rebuilt

`lacuna_a2_geom` v1 finished exit 0 and reported **pooled P = 4.60, label `preserved`**. P is a
normalised fraction; 4.60 is outside [0, 1]. The numbers say why: pooled overlap(base ↔ PG1) =
**0.5953** against a "CEILING" of **0.3700** and a floor of 0.3075. **The measured quantity exceeded
its own ceiling**, so the ceiling was not a ceiling and the normalisation was meaningless.

Diagnosis: v1 built CEILING as base gemma-2b's FIRST versus SECOND *contiguous* half of each
window's tokens. Those two halves are different **text** — different topics, different positions —
so their activation subspaces differ for reasons that have nothing to do with instrument noise. The
"ceiling" was measuring topic drift, and topic drift is larger than the base↔PG1 difference on the
same tokens.

Two things were wrong and both are fixed:

1. **The instrument.** v2 matches all three statistics by construction: each window's token
   positions are split at RANDOM into disjoint halves A and B, and every quantity is a half-vs-half
   overlap — OV = overlap(base·A, PG1·B), CEILING = overlap(base·A, base·B), FLOOR =
   overlap(base·A, PG1·B of a deranged window). PG1's own self-consistency overlap(PG1·A, PG1·B) is
   banked as a second ceiling, so a broken ceiling shows up as a disagreement between two ceilings
   rather than as a silent pass.
2. **The label could not fail upward.** `band_label_P` only ever tested `P ≥ 0.75` → `preserved`.
   With no upper range check, an impossible P of 4.6 read as the *best possible* verdict.
   `VOID-INVALID` now fires whenever a statistic exceeds its own ceiling or falls below its own
   floor, in the shared core rather than in one job (`feedback_one_sided_thresholds` — this is the
   same failure shape the memory names, found again in new code).

The v1 numbers are recorded here as a caught instrument failure and are **not** a result. What v1
does license, because it needs no ceiling: base↔PG1 overlap (0.595) sits far above the
window-permuted floor (0.308), lower-CI of the difference 0.261 — the geometry is not scrambled.
Whether that counts as *preserved* is exactly what the rebuilt ceiling decides.

**2b (assumption-gated exploratory), from the same census job:** PG1's vision tower vs the
SigLIP-so400m release — median ‖Δ‖/‖W‖ **0.1912**, median top-k overlap **0.9325**. If the release
is PG1's init (not byte-verifiable, hence the label), the VLM install moved the tower ~19% in
relative Frobenius while leaving 93% of its top-k subspace in place.

---

## 2026-07-28 · step 4 — every preflight gate and control PASSES

`results/lacuna_preflight`, exit 0, 280 s of GPU. Recompute from the artifact; the values below are
the log.

| gate | measured | verdict |
|---|---|---|
| **G2** shell identity by ppl | blank-image wikitext ppl **22.42582860877315** vs anchor 22.42583 (\|Δ\| = 1.4e-6) | PASS |
| **P1** harness | July `_cleave_shared.mm_battery` vs the LACUNA read, same model, same items: VQA **0.5300 vs 0.5300** (Δ = 0.00000), CIDEr **0.398717 vs 0.398717** (Δ = 0.00000) | PASS — bit-identical |
| **G4** the shell reads the image | Δ_perception(PG1) on VQAv2 = **0.2378**, lo95 **0.2006** (real 0.5556 / gray-128 0.3178) | PASS |
| **S1** the scorers track content | VQAv2 0.5556→**0.1044**, TextVQA 0.1640→**0.0088**, RefCOCO 0.2550→**0.0283** under answer permutation | PASS (all three) |
| **S2** the CIDEr pipeline | 0.3987 → **0.0148** under caption permutation | PASS |
| **P2** text-battery wiring | recomputed base gemma-2b MMLU **41.49** [38.51, 44.39] contains the VLAT-artifact anchor **40.97**; ppl **13.672** vs anchor 13.7 (0.20%) | PASS |

Two things worth stating plainly. First, **P1 came back bit-identical** — the July collateral read
and the LACUNA ladder read are the same computation on the same items, so "the harness changed" is
excluded as an explanation for anything downstream. Second, **the gray-128 forward still scores
0.318 on VQAv2** against 0.556 with the real image: a blank image is emphatically *not* a no-image
control, which is precisely why the spec kept R1 (question-only) as the pure-prior bound. Both
numbers are reported wherever Δ_perception is.

---

## 2026-07-28 · execution log — three defects, and a confound control added before unblinding

**A confound found by audit, not by a failure — and fixed before any ladder number existed.** The
frozen R6 is the matched-random-ΔW floor of the **PG1→π0** hop (AMENDMENT-A1), and the spec uses
that one floor for *both* policies. But 2a had just shown π0.5 moved its vision tower about twice
as far as π0 did (max|Δ| 1.90 vs 0.94). If π0.5's LM ΔW is likewise larger, scoring π0.5 against a
floor calibrated to a *smaller* perturbation is **anti-conservative for π0.5** — a bigger
perturbation is expected to do more damage, so a weaker-damage floor makes π0.5 look more
`consumed` than a matched floor would, and T2/T5/T16/T18 all ride on that. Added
`matched_dw_pi05`, the same construction matched to the PG1→π0.5 hop, as a **post-freeze,
pre-unblind** control. The frozen R6 remains the primary; the π0.5-matched floor is reported beside
it. (Pre-unblind matters: no ladder result had been scored when this was added.)

**Three execution defects, all caught by fail-loud asserts rather than by wrong numbers:**

1. **RefCOCO `testA` holds 1,975 unique items, not the frozen 2,000.** The loader asserts on a
   short read instead of silently returning fewer, so this surfaced as a crash on the first ladder
   launch rather than as a quietly smaller n. 1,975 *is* the whole split — the frozen 2,000 was
   never available. Recorded as a data-availability amendment; no other task is affected.
2. **A live `PI0Policy`'s state-dict nests the checkpoint namespace under `model.`** while the
   safetensors do not, so the Arm-3 unit builder's compartment gate found no `gemma_expert` keys
   and refused to build. The gate did exactly its job — a prefix-blind version would have written a
   U3 with an *untouched* expert and called it "fresh". Compartment detection is now
   spelling-agnostic and its assertion prints the key sample that disambiguates.
3. **The AMI has no `pycocoevalcap`** and `pg` ships only `infra/` to the instance (so
   `results/vlat/metrics.json` isn't there either). Both fixed: the house `install_pg()` shim, and
   the VLAT anchors read from an S3 copy of the artifact with its sha256 asserted in-run.

**Infrastructure note that shaped the plan.** The account's on-demand quotas are **32 vCPU for
G/VT** and **16 vCPU for standard** — four small GPU jobs and one CPU job at a time — and
`p5.4xlarge` (the P bucket, quota 128) was capacity-dry in every AZ on every attempt. Wall-clock is
therefore quota-bound, not compute-bound: the ladder was re-cut from four shards into one
policy-grouped job with a size-one checkpoint cache (π0 and π0.5 are ~13–14 GB each in fp32; both
resident alongside the PG1 CPU snapshot would OOM a 2xlarge). No science changes — the rows, items
and order are identical.

### 4. The G2 gate caught a cross-shard confound the spec did not anticipate

Chasing capacity put one ladder shard on an **L4** (`g6.2xlarge`) instead of the **L40S** the
preflight used. G2 failed it:

| hardware | recomputed blank-image wikitext ppl | vs the invcore anchor 22.42583 |
|---|---|---|
| L40S (`g6e.2xlarge`) | 22.42582860877315 | \|Δ\| = 1.4e-6 |
| L4 (`g6.2xlarge`) | 22.419299582102997 | \|Δ\| = 6.5e-3, **relative 2.9e-4** |

The shell is byte-identical in both runs; the difference is kernel-level. So **the anchor is
hardware-dependent**, and an absolute 1e-3 gate rejects a correct shell on different silicon while
a genuinely wrong shell moves ppl by orders of magnitude (the random-decoder floor is ~1e57).

The gate was the wrong place to look, though. The real hazard is that **every ladder row is
compared to every other row**, so a 3e-4 hardware shift sitting inside S, Δ_perception and
Δ_install is a confound in the contrast itself — and sharding across whatever GPU had capacity
would have introduced it silently, since each shard would have passed its own gate on a loosened
tolerance. Two changes, both fail-loud:

1. the G2 tolerance is **relative** (1e-3) and the **GPU name is banked with every job**;
2. the aggregator now **refuses to pool** ladder shards (or text shards) measured on different
   GPU models — a hard assert, not a warning.

And the plan changed to match: the entire multimodal ladder runs on **L40S only** (policy-grouped,
size-1 checkpoint cache), and the text shards are pinned to A10G to match the shard already
running. Hardware is now part of the instrument definition, which is where it belonged from the
start.

### 5. The re-shell needed a key RESOLVER, not a key map

The first policy re-shell died with *"437 update keys absent from the shell"*. The cause is a
transformers-version rename that changes **internal nesting depth**: the policy checkpoint carries
`vision_tower.vision_model.encoder.layers.N.…` while the shell built by the installed release
exposes `vision_tower.encoder.layers.N.…`. The `canon` rule (drop path components equal to `model`)
handles the `model.` nesting but not this.

Replaced the exact-string map with a **compartment-restricted longest-suffix resolver**: match only
within the update key's first path component (`vision_tower` / `multi_modal_projector` /
`language_model` / `lm_head`), take the longest suffix resolving to exactly one live key, and RAISE
on ambiguity or non-injectivity. The compartment restriction is load-bearing — without it the
vision tower's `…encoder.layers.0.self_attn.k_proj.weight` collides with the LM's
`layers.0.self_attn.k_proj.weight`.

Writing the unit test for it caught a second, worse bug in my own fix: with a short enough suffix,
a query for `…layers.9.self_attn.k_proj.weight` resolved to **layer 0**. That is a silent
wrong-but-plausible install — precisely the failure this code path exists to prevent. The resolver
now requires the **numeric address to survive the rename** (the ordered sequence of digit
components must match), and the test asserts the layer-9 query returns `None`. The same resolver
is now shared by the Arm-3 unit builder and the STITCH-0 SigLIP mapping, which had the identical
latent bug.

A third, related one from the Arm-3 builder: a **live** `PI0Policy` carries an
`…language_model.embed_tokens.weight` (257152 rows) that the π0 **safetensors drop** (the openpi
tied-embedding convention). Both vocab-width slots are now filled from PG1's table truncated to the
policy's own width.

---

## 2026-07-28 · Arm 2 lands — a registered hypothesis dies, and a control I added is vindicated

`results/lacuna_a2_bytes2`, exit 0, 1195 s of CPU. Recompute from the artifact.

### 2c — H_fullrank-A is KILLED by the frozen rule (with the reading still open)

| quantity | value |
|---|---|
| median stable rank of the `gemma-2b → PG1` LM ΔW (126 matrices) | **110.25** |
| Frobenius-matched random-ΔW band (median over matrices) | **[508.9, 518.2]** |
| matrices below **their own** band | **126 / 126** |
| median ‖Δ‖/‖W‖ · median RAW out-of-span | 0.3153 · 0.9739 |

The frozen §6.2 rule reads: *low-rank iff median stable rank is below the Frobenius-matched
random-ΔW band.* It is, unanimously. **H_fullrank-A — the registered expectation that the Gemma-1
install hop replicates W1's full-rank PG2 verdict — does not survive its own pre-registered test.**

**I did not assert "the install is low-rank", because the null looked unfailable.** A Gaussian 2048²
has stable rank ≈512 (analytically ‖M‖²_F/σ₁² ≈ mn/(√m+√n)² ≈ 512 — exactly where the band sits),
while *every* trained matrix is spectrally concentrated. So I ran the control the instrument lacked:
the stable rank of the BASE and UPDATED matrices on the identical band (`lacuna_a2_census3`).

### The control (2026-07-28) — the null IS unfailable, and the reading inverts

| quantity (gemma-2b → PG1 LM, 126 matrices) | value |
|---|---|
| median srank(ΔW) | 110.25 |
| median srank(**W_base**) | **82.83** |
| median srank(W_updated) | 82.28 |
| **srank(ΔW) / srank(W_base)** | **1.331** |
| ΔW matrices below the Gaussian band | 126 / 126 |
| **BASE matrices below the same band** | **123 / 126** |

**The base weights are themselves below the band.** "126/126 ΔW below the Gaussian band" therefore
carries no information about the update — it says "not Gaussian", which is equally true of the
weights being edited. Against the only meaningful reference, the update is **1.331× *higher* stable
rank than the matrices it edits** — the opposite of low-rank. The VLA hop reads the same way:
π0−PG1 ratio **0.938**, π0.5−PG1 **0.955**, i.e. the policy ΔW has essentially the same stable rank
as the weights themselves (122/126 base matrices below band there too).

So the frozen §6.2 rule mechanically outputs `low-rank` and kills H_fullrank-A, **and that output is
an artifact of a null the treatment cannot fail.** Both are reported: the rule's verdict as
computed, and the control that shows the rule was not diagnostic. The rule is **not** retroactively
swapped to flip the verdict (`feedback_no_post_unblind_rule_swap`) — what changes is the
*interpretation*, which now follows the control: **this program does not support "the gemma→PG1
install is low-rank".**

This is the same failure family as `feedback_one_sided_thresholds`, one level up: not a floor with
no ceiling, but a **null with no calibration against the object it is supposed to discriminate**.
The Frobenius-matched Gaussian stable-rank band is not a usable "is this ΔW low-rank" test for
trained networks, and any lineage result resting on it deserves the same control. Worth stating
plainly because I had already written the naive reading down before running the control — the
elegant number (126/126) is exactly the kind that earns belief before it earns scrutiny.

### 2e — the VLA hop, and why the π0.5-matched floor was necessary

| contrast | median ‖Δ‖/‖W‖ | median srank(ΔW) | median RAW out-of-span |
|---|---|---|---|
| π0 − PG1 | 0.4372 | 77.2 | 0.9757 |
| π0.5 − PG1 | **0.9423** | 78.6 | 0.9710 |
| π0.5 − π0 | 0.9353 | 95.4 | 0.9683 |

π0.5 moved the LM **more than twice as far** as π0 did. That is exactly the asymmetry that motivated
adding `matched_dw_pi05` as a pre-unblind control: the frozen R6 is calibrated to π0's ΔW, and
scoring π0.5 against a floor built from a *smaller* perturbation is anti-conservative for it. The
control was added before any ladder number existed; it is now measured to have been needed.

### 2d (v2) — the rebuilt geometry instrument works, and the answer is PARTIAL

`results/lacuna_a2_geom2`, exit 0. Every statistic is a half-vs-half overlap on random disjoint
token halves of the same window (§the v1 correction above).

| quantity | value |
|---|---|
| overlap(base ↔ PG1) | 0.3982 |
| CEILING — base split-half self-overlap | 0.5584 |
| **second ceiling — PG1's OWN self-overlap** | **0.5582** |
| FLOOR — window-permuted pairing | 0.2663 |
| **P = (ov − floor)/(ceiling − floor)** | **0.4515 → `partial`** |
| band gap [lower-CI] | 0.2921 [0.2587] → **not VOID** |
| `range_invalid` (the v1 failure signature) | **False** |
| T11: overlap − floor [lower-CI], p | 0.1319 [0.1233], **p = 2e-4** |

The instrument now passes checks v1 could not: P lands inside [0, 1], the band has real range, and
**the two independently-computed ceilings agree to 0.0002** — base and PG1 have the same
self-consistency level, so the ceiling is a genuine noise floor rather than a model-specific
artifact. That agreement is the check that would have exposed v1 immediately, which is why it is
banked.

Reading: across the `gemma-2b → PG1` install, text-activation geometry is **partially preserved** —
significantly above the permuted floor (p = 2e-4) but roughly midway to the same-model ceiling.
Not `preserved` (≥0.75), not `rewritten` (<0.25). W8's PG2 "text geometry PRESERVED" is a
verdict-level cross-reference across the generation firewall, not a number to compare against.

### 2a / 2f — the vision tower and the embedding interface

| | π0 | π0.5 |
|---|---|---|
| vision max\|Δ\| (stored fp32) | 0.93854 | 1.89936 |
| vision median ‖Δ‖/‖W‖ | 0.5215 | 1.0645 |
| vision median top-k overlap (null p95 = 0.0298) | **0.6755** | **0.4515** |
| own tied head vs PG1 embedding, rel ‖Δ‖_F | **0.0060** | **0.2818** |

Neither tower is byte-frozen, both are far above the matched-rotation null, and π0.5 is again the
one that moved further. The embedding census settles a question the spec flagged as a threat: π0's
head is *essentially PG1's* (0.6% relative), so the own-embed and PG1-embed rows should coincide for
it; π0.5's moved **28.2%**, so for π0.5 the interface control can actually differ. The spec's
"π0.5's 27%-moved embedding" is now a measurement, not a recollection.

---

## 2026-07-28 · the policy rows floor — and the frozen readout cannot say why

First π0 multimodal cells (`lacuna_ladder_pol`, L40S, G2 digit-exact **before** the install):
**VQAv2 real 0.0, gray 0.0, COCO-CIDEr 0.0.** Exactly zero, not small.

Checked against the artifact rather than assumed. The install is clean — 602 of 604 shell tensors
written, **0 untouched**, compartments 437/2/163, own head [257152, 2048], 437 keys resolved by the
suffix resolver, source sha pinned. The generations are not empty and not degenerate-constant:
**3,942 unique strings over 4,000 items**, all non-empty, consisting of rare vocabulary
("GraphicsUnit", "Савезне", "astéroïdes", "SneakyThrows"). That is a broken output *distribution*,
and it agrees with the independent prior artifact — VLAT measured π0's wikitext ppl at 5.59e13.

**The problem this creates is structural, not clerical.** Δ_perception is the spec's only
discriminator between H_uniform (the capability was consumed) and H_shell (the re-shell forward is
OOD). With real and gray both at a hard 0, Δ_perception is **identically zero** and adjudicates
nothing; G5 would cap the verdict and the program's central question would end in "cannot tell".
The frozen readout scores free generation, so it has no range at the floor — a limitation of the
instrument, not of the data.

**Added: a forced-choice multimodal readout** (`lacuna_mmcloze`, POST-HOC EXPLORATORY, outside the
confirmatory family, changing no frozen verdict). Per item, score the gold answer and three
in-distribution distractors as continuations of the same image+question prompt, length-normalised
argmax. Its floor is **0.25 by construction** — exact chance, not a band that can saturate — it
needs no parseable generation, and it yields a paired {real, gray} contrast that still has range.
Scoring core reused verbatim from the house cloze instrument. If π0 sits at chance on both
conditions, "nothing is readable" becomes a measurement on a readout that could have shown
otherwise; if it beats chance with real > gray, image information flows and H_uniform is wrong.

---

## 2026-07-28 · π0.5 BEATS the PG1 ceiling — H_uniform and H_shell both die

The next row of the same job, same shell, same items, same code path:

| row | VQAv2 real | VQAv2 gray | Δ_perception |
|---|---|---|---|
| **R3 PG1 (CEILING)** | 0.52075 | 0.30925 | 0.2115 |
| R4 π0 re-shell | 0.0 | 0.0 | 0.0 |
| **R5 π0.5 re-shell** | **0.69575** | 0.22558 | **0.4702** |

**π0.5 scores 0.696 against PG1's 0.521 — it exceeds its own CEILING by 0.175 — with an image
effect more than twice PG1's.**

Verified from the artifact before believing it. π0.5's real-image generations are canonical VQA
answers: `yes` (746), `no` (718), `2` (148), `1`, `white`, `red`, `3`, `blue`, `black`, `0` — 879
unique strings over 4,000 items, samples like `up`, `watch`, `bench`, `chopsticks`, `walking`. Under
the **gray** image the same model collapses to `unanswerable` (377) and rambling non-answers ("The
image is from the website www.", "The people in the background appear to be"). That is precisely
what a model genuinely conditioning on the image looks like, and it is not something a broken
forward can counterfeit. Install: 602/604 tensors, 0 untouched, compartments 437/2/163, sha
`7de6639`.

**What this settles.**

- **H_uniform is KILLED.** The VLA hop did not consume every non-action capability: π0.5's
  multimodal capability is intact and better than the PG1 checkpoint's on this readout.
- **H_shell is KILLED — and for π0 as well.** The re-shell is not OOD: the *identical* shell, code
  path, items and prompt yield canonical VQA from π0.5. So π0's hard 0.0 is a property of **π0's
  weights**, not of the instrument. This is the control the spec could not pre-specify and G5 could
  only have disclosed; the two-policy ladder produced it for free.
- **H_recipe-mm is SUPPORTED in its registered direction** (π0.5 − π0 > 0), by the whole range of
  the scale.
- The program's answer to its own decision (§1.2) is therefore **neither branch as posed**:
  consumption of the multimodal faculty is **recipe-dependent, not intrinsic to the VLA hop**.
  Naive robot-data fine-tuning (π0) destroys it; web/VL co-training (π0.5) preserves it.

**A methodological consequence, disclosed rather than patched away.** S = (x − FLOOR)/(CEILING −
FLOOR) is clamped to [0, 1], so a row that BEATS the ceiling reports S = 1.0 and is
indistinguishable from one that merely matches it — the saturation guard in the *upper* direction,
which the spec only guarded below. `exceeds_ceiling` and the raw excess are now banked beside S.
S itself is unchanged; this is a flag, not a rule swap.

The forced-choice readout remains worth running: it is now the instrument that can say whether π0
retains anything **below** the generation threshold, with π0.5 serving as its positive control.

### The forced-choice readout pays for itself: π0's image path is WORSE than useless

`results/lacuna_mmcloze`, n = 1500, chance = 0.25.

| row | real | gray | Δ_perception |
|---|---|---|---|
| PG1 | 0.7747 | 0.7107 | +0.0640 |
| matched-random-ΔW (FLOOR) | 0.2220 | 0.1900 | +0.0320 |
| **π0** | 0.3047 | **0.4087** | **−0.1040** |
| **π0.5** | **0.4987** | 0.4267 | **+0.0720** |

Four things the generation readout could not say:

1. **The floor is at chance** (0.222 / 0.190 vs 0.25) — so on this readout the floor is a genuine,
   non-degenerate reference, unlike the zero-variance generation floor.
2. **π0 is ABOVE generic damage.** With a gray image it scores 0.409 against the matched-ΔW floor's
   0.190. Something in π0 survives that a Frobenius-matched random perturbation of the same
   magnitude destroys — the language prior is partially intact even though free generation is
   rare-token gibberish. "π0 ≈ generic damage" is false.
3. **π0's Δ_perception is NEGATIVE (−0.104).** The real image makes π0 *worse* than a blank one.
   This is not "the image path is dead" (that reads Δ ≈ 0, as generation did); it is an image
   pathway that actively injects noise into a partially-working language prior. The frozen readout
   scored both conditions at 0.0 and was structurally incapable of distinguishing these. π0.5's
   Δ is **+0.072**, slightly larger than PG1's own +0.064 — so the image pathway is *functional* in
   π0.5 and *harmful* in π0, on the same readout, same items, same shell.

4. **The two readouts DISAGREE on whether π0.5 beats PG1 — so that claim does not survive.**
   On generation VQAv2, π0.5 is **above** PG1 (0.6958 vs 0.5208, +0.175). On forced choice, π0.5 is
   well **below** PG1 (0.4987 vs 0.7747, −0.276). Same model, same items, same shell; the two
   metrics reward different things — emitting the gold string versus ranking it above three
   frequent distractors by normalised likelihood — and they order the two models oppositely.

   **What survives readout choice** (and is therefore what the program may assert): π0.5 retains
   substantial VQA function while π0 does not, on *both* readouts, both far above the
   matched-random-ΔW floor; and π0.5's image pathway is functional while π0's is harmful.
   **What does NOT survive**: "π0.5's backbone is a better-than-PG1 VQA model." That holds only on
   the generation readout, so the practical-reuse reading I was tempted by after the first VQAv2
   cell is **not supported** — and the forced-choice arm, added for an unrelated reason, is what
   caught it. Reported as an instrument-dependence result in its own right: neither readout is
   "the" measure of retained multimodal capability, and a single-readout retention claim in this
   lineage should be treated as provisional.

### π0.5's preservation is FACULTY-SELECTIVE, in a clean ordering

| task | PG1 ceiling | π0.5 real | π0.5 gray | % of ceiling |
|---|---|---|---|---|
| VQAv2 (soft acc) | 0.5208 | **0.6958** | 0.2256 | **134%** |
| TextVQA (ANLS) | 0.1673 | 0.1349 | 0.0684 | 81% |
| COCO-CIDEr | 0.2671 | 0.0210 | 0.0007 | 7.9% |
| RefCOCO (acc@.5) | 0.2527 | **0.0** | 0.0 | **0%** |

Question-answering is **retained and improved**; captioning is **mostly lost**; referring-expression
localization is **entirely lost**. This ordering tracks the shape of π0.5's co-training data rather
than "multimodal capability" as a single thing — VQA-style supervision is in the recipe, caption
generation is not, and `<loc>`-token localization is neither in the recipe nor expressible if the
output distribution has moved off those tokens. Neither H_selective nor H_uniform, as posed,
describes this: the unit that survives or dies is the **faculty**, not the modality.

This is also the vindication of the pre-freeze battery widening (amendment 2026-07-27-b, TextVQA +
RefCOCO added because "OCR and spatial-grounding faculties were unrepresented"). On the original
{VQAv2, COCO} pair the result would have read as a flat contradiction — one task up, one task down —
instead of a monotone faculty ordering across four.

### The interface control answers a question the spec only listed as a threat

`lacuna_ladder_pol` complete (exit 0). The R4b/R5b rows — the policy VLM under **PG1's** embedding
table instead of its own — were added as AMENDMENT-A8 because the mm ladder had inherited PCR's
own-vs-base-embed confound with no control. They do not read as a nuisance term:

| row | VQAv2 real | VQAv2 gray |
|---|---|---|
| π0.5, **own** tied embedding | **0.69575** | 0.22558 |
| π0.5, **PG1** embedding | **0.09600** | 0.02933 |
| π0, own embedding | 0.0 | 0.0 |
| π0, PG1 embedding | 0.0 | 0.0 |

**Swapping π0.5's own embedding for PG1's destroys 86% of its retained VQA capability** (0.696 →
0.096). For π0 the swap changes nothing — consistent with 2f, where π0's tied head differs from
PG1's embedding by only 0.6% relative while π0.5's differs by **28.2%**.

So the 28% embedding movement that the spec's threat table listed as something to *control away* is
in fact **a load-bearing part of what π0.5 retained**. The decoder alone does not carry the
capability; the co-trained embedding does much of the work. The practical form of this is concrete
and testable: **a reuse recipe that transplants π0.5's decoder without its embedding table recovers
about one seventh of the capability.**

This also closes the interface-artifact question for π0 in the other direction: its floor cannot be
blamed on the own-embed interface, because the PG1-embed variant floors identically.

### The π0.5-matched floor: the confound was real, its effect is nil

`matched_dw_pi05` — the sensitivity floor added pre-unblind because π0.5's LM ΔW is 2.2× π0's —
scores **0.0 on all four tasks in both conditions**, exactly like the frozen π0-matched R6. A
Frobenius-matched random perturbation destroys generation completely at either magnitude, so S for
the π0.5 rows is unchanged by the choice of floor. The control was worth running and its result is
that the confound does not bite: worth stating plainly, because a control that comes back null is
still the reason the primary can be trusted.

### A hypothesis-to-kill: the embedding carries GENERATION, not RANKING

Three independent observations line up, and the temptation to unify them is exactly why this is
labelled a hypothesis rather than a finding.

| π0.5 readout | own embedding | base / PG1 embedding | ratio |
|---|---|---|---|
| VQAv2 **generation** (mm shell) | 0.6958 | 0.0960 | **7.2×** |
| wikitext **ppl** (text shell) | 4,134 | 5,607,542 | **1356×** |
| RFP-cloze **forced-choice ranking** | 31.05 | 31.70 | **1.0×** |

Readouts that require emitting tokens collapse when π0.5's co-trained embedding is replaced;
a 4-way likelihood ranking over fixed candidates does not move at all. If that is the mechanism, it
also explains the readout disagreement recorded above — π0.5 beats PG1 on generation VQA (0.696 vs
0.521) yet loses on forced choice (0.499 vs 0.775) — because π0.5's advantage is substantially
**carried by the embedding**, and ranking does not collect it.

**This is a hypothesis-to-kill, not a result.** Every observation is consistent with it and none of
them isolates it; no intervention has been run. The killing test is cheap and named: run the
forced-choice mm readout on **R5b** (π0.5's decoder under PG1's embedding). H_embed-carries-generation
predicts R5b's forced-choice ≈ R5's (both ≈ 0.499, since ranking is embedding-insensitive) even
though their generation scores differ 7×. If R5b's forced choice instead collapses toward the floor,
the embedding carries the capability itself and the generation/ranking split is not the mechanism.
Recorded as the successor rather than run here.

**Threat to the reuse reading, disclosed:** π0.5's web/VL co-training corpus is not public, so
**VQAv2 contamination cannot be excluded** and would inflate the 0.696. The gray-image control
bounds the pure-prior part (0.226), so the score is demonstrably image-dependent and not
question→answer memorisation alone; but image+question memorisation is not excluded by any
measurement here. Any practical "reuse π0.5's backbone as a VQA model" claim has to carry this
caveat until it is tested on a benchmark postdating the checkpoint.

### Cell 4A-cloze — the gap the program was built to fill, and it is not a small one

`lacuna_text_a` (A10G), full MMLU bank n = 14,042 and the RFP synthetic set. Raw accuracies; S and
its bands need the floor row (`text_b`, queued).

| readout | base gemma-2b | **PG1** | chance |
|---|---|---|---|
| MMLU **MCQ letters** | 40.91 | **27.36** | 25 |
| MMLU **cloze content** | 41.62 | **33.80** | 25 |
| RFP **cloze** (answer is IN the prompt) | 99.50 | **63.40** | 25 |
| RFP **MCQ letters** | 42.25 | **26.85** | 25 |
| wikitext ppl | 13.697 | — | — |

**PG1's letter-selection is at chance on a task it demonstrably performs at 63% by cloze.** RFP
needs no stored knowledge — the answer is in the passage — so this is not a knowledge-erasure
effect and cannot be explained by forgetting: the *reading* works and the *letter readout* does not.
The same split appears on MMLU (cloze 33.80 vs MCQ 27.36 against a ~25 chance level).

This is REPRICE's letter-vs-content dissociation appearing at the **install** hop rather than at a
fine-tuning hop, and it is exactly the measurement cell 4A-cloze was missing: every prior PG1 text
number in this lineage (VLAT's S_text 0.182, MMLU 27.35) is on the MCQ axis, i.e. on the readout
that is at chance here. The install does not erase PG1's text capability so much as break the
instrument previously used to measure it.

Two cautions kept attached: the text arm carries **no confirmatory weight** (amendment A10 — with
PG1 as CEILING the band is ~3pp, far under G3), and these are raw accuracies until `text_b` supplies
the random-decoder floor.

**Disclosure — the null band is zero-width on the generation readout.** The matched-random-ΔW floor
(R6) scores **exactly 0.0** on every generation task (VQAv2, COCO-CIDEr, TextVQA, and RefCOCO). A
floor with no variance produces a split-half band of zero width, so θ_null = 0.0 and
S = score / CEILING exactly. That is a true property of the data, not a defect — a Frobenius-matched
random perturbation of the VLA hop's magnitude destroys generation completely — but it means "above
the null band" degrades to "above exactly zero" on this readout, and the band contributes no
discrimination. G3 power is unaffected and passes on all four tasks (gaps 0.521 / 0.267 / 0.167 /
0.253 against the 0.15 gate) because the CEILING carries the range. The band only has content on a
readout with a non-degenerate floor — which is a third, independent reason the forced-choice arm
(exact 0.25 chance floor) is worth its GPU time. Verified end-to-end against synthetic zero-variance
floors before aggregation depended on it: labels, p-values and gates all behave.

---

## 2026-07-28 · Arm 3 — what F0 established, and where it stopped

**Buildability: SETTLED, and it is the fact that mattered.** The spec listed the U3/U4 constructors
as NEW / verified-absent, and pivot **P-A3-1** existed precisely because "PG1 backbone + fresh action
expert, π0 architecture" might not be constructible at all. It is:

| unit | kind | backbone installed | expert keys | total |
|---|---|---|---|---|
| U3 | PG1 backbone + fresh expert | 604 | 164 | 778 |
| U4 | random-init VLM + fresh expert | 604 | 164 | 778 |

604 tensors written through the shared key resolver, the 164-key expert compartment verified
untouched by the compartment gate, 778 keys total matching π0's own count, lerobot reporting
"All keys loaded successfully". Both are banked at
`s3://pg-lineage-769063704696/weights/lacuna_units/{U3,U4}`. **P-A3-1 is NOT triggered.**

**Three interface defects found on the way**, each a loud failure rather than a wrong number:
(1) a live `PI0Policy` nests the checkpoint namespace under `model.`; (2) it carries an
`embed_tokens` the safetensors drop, so BOTH vocab-width slots need PG1's table truncated to the
policy's 257152 rows; (3) π0's published config is the openpi 3-camera layout
(`base_0_rgb`/`left_wrist_0_rgb`/`right_wrist_0_rgb`, state 32) while `HuggingFaceVLA/libero` serves
`observation.images.{image,image2}` with state 8 / action 7 — a raw forward raises "All image
features are missing from the batch". Fixing (3) also removed an asymmetry the estimand should never
have had: U1/U2 were coming from the Hub with one interface while U3/U4 were built with another.
**All four units now share one LIBERO-shaped interface and differ only in backbone weights**, which
is what §2.3 actually requires.

**Where it stopped, precisely.** Four further F0 attempts, each removing the previous blocker:

| attempt | got to | blocker |
|---|---|---|
| f0b | builds ✓ | wedged 2.16 h mid-`apt-get update` (log fresh, bytes frozen) — killed |
| f0c | — | `apt-get update` exit 100 (Ubuntu archive) |
| f0d | builds ✓, **`_preprocess_images` PASSED** on a real LIBERO batch | `KeyError: observation.language.tokens` on a raw `policy.forward` |
| f0e | builds ✓ | **`no LIBERO-Spatial episodes matched (task naming drift)`** |

Two of these are worth keeping rather than deleting.

**f0d reproduced the N5a trap in my own code.** A raw `LeRobotDataset` batch has no
`observation.language.tokens` — lerobot's *training preprocessor* adds it — so the manual
`policy.forward(batch)` leg is exactly the hand-rolled obs→action path the N5a journal spent five
rollouts proving is a dead end, sitting in front of the `lerobot-train` smoke that actually matters.
That leg is now opt-in with the reason recorded inline. (The camera-layout fix *did* work: image
preprocessing passed, which was the prior blocker.)

**f0e hit a documented property of the substrate, not a bug.** `HuggingFaceVLA/libero` carries **no
per-episode suite tag** — independently recorded in this lineage by CTRLIFACE ("firewall at
rollout-suites (combined `HuggingFaceVLA/libero` has no per-episode suite tag)"). So §2.3's
population, *LIBERO-Spatial*, **is not expressible as an episode restriction on the dataset the spec
names**. That is a defect in the frozen estimand's substrate assumption, discovered by execution,
and it is the honest stopping point: the fix is a dataset-selection decision (a suite-specific
mirror, or an explicitly re-scoped population = the combined suite), not a patch to make tonight.

Combined with the quota reality (32 vCPU G / 16 vCPU standard = four concurrent GPU jobs, all of
which Arms 1–2 needed), the grid was never affordable regardless: **§12 designates Arm 3 the first
cut when the cap binds, and it bound.**

**Verdict language, and what it deliberately is not.** T12–T14 are **VOID-by-budget**.
**P-A3-2 is NOT triggered** — nothing established that the harness cannot work; the arm ran out of
compute, which is a different thing and is recorded as a different thing. Cell 5C/5D-action stays
**OPEN, not closed by scope**, and a successor starts from banked, interface-normalised units rather
than from the state-dict surgery that consumed most of this arm's effort.

## Closeout

Deliverables: `2026-07-28_lacuna_result.md` (results tables generated by
`scripts/lacuna_tables.py` from the banked artifacts, verdicts, machine-filled §11 grid, self-audit
+ attack surface, artifact registry, five named successors); F1–F4 under `results/lacuna_figs2/out/`
(F5 absent by construction — Arm 3 has no cells); `RESEARCH_INDEX.md` and `studies/lineage/README.md`
both updated; memory `reference_lacuna_{instruments,verdict}`.

**The independent-model critic (§9.9) was NOT run** — no separate model was available to this
execution. Recorded as not-done rather than glossed; the self-audit in the result doc lists the
seven places a critic should attack first, starting with VQAv2 contamination in π0.5's unpublished
co-training corpus and the near-binary generation readout behind T6.
