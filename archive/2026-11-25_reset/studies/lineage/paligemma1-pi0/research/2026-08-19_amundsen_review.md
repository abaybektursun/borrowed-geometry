# AMUNDSEN — result review (program depth)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Reviewer: the executor. **This is a self-audit, and a self-audit is not the critic pass a
program-depth review requires** — the different-model critic gate is OPEN and named in the
disposition table. Everything below was re-derived from artifacts, not read from the report.

**As-of:** 2026-08-19, branch `science/amundsen`, freeze tag `amundsen-freeze-v1.0`
(`f07c63a0`, 2026-08-19T05:35:45Z). Ten rentals, all destroyed; no live instance, no live EC2.
Spend **$8.29** of the $20.00 ceiling, reconciled to vast invoices.

---

## Phase 1 — Verified numbers (independent re-derivation)

Every load-bearing number was recomputed **by a second code path** — hand-written aggregation
over the banked rows, `scipy.stats.spearmanr` in place of the in-house exact permutation, npz
arithmetic in place of the scorer — and compared to what the verdict artifacts report.
Machine-readable: `amundsen_review_rederivation.json`.

| number | re-derived | reported | source of record |
|---|---|---|---|
| AM-1 E/C | 4.964806 | 4.964806 | `results/amundsen_am1_abl14b/.../v1abl_window_nll.json` |
| AM-1b S/C | 5.029077 | 5.029077 | `results/amundsen_am1b_spectral/.../v1abl_window_nll.json` |
| AM-2 R/U | 1.103520 | 1.103520 | `amundsen_am2_cells.json` ← 9 cell result jsons |
| AM-3 magnitude ρ | 0.936975 (scipy) | 0.936975 | `results/amundsen_am3_softread/.../softread_rows.jsonl` |
| AM-4 early L≤2 max | 7.612763 | 7.612763 | both `actstats.npz` |
| AM-4 last-3 max | 1.420816 | 1.420816 | both `actstats.npz` |
| AM-5b cumulative ratio @5000 | 1.323500 | 1.323500 | `results/amundsen_am5b_cont5000/.../v2b_rows.jsonl` |
| AM-5b windowed ratio @5000 | 0.951414 | 0.951414 | same |
| AM-6 cells keeping sign | 7 of 8 | 7 of 8 | new + banked `v3_rows.jsonl` |
| AM-7 mmlu_blankimg diff | +0.012427 | +0.012427 | `results/amundsen_am7_evals/.../am7_rows.jsonl` |
| AM-7 mmlu_cloze diff | −0.012427 | −0.012427 | same |

**11 of 11 agree exactly.** No number in the result doc rests only on the report.

## Phase 2 — Attack

### The exact ±17 coincidence, chased to the ground

AM-7's two benchmark differences are exact negatives of each other to ten digits — the kind of
symmetry that is usually a bug. Chased: the underlying counts are 361→378 correct
(`mmlu_blankimg`, +17 items of 1368) and 453→436 (`mmlu_cloze`, −17 of 1368); the two per-item
vectors are **different objects** (58.0% agreement, not identical). At 1/1368 = 0.000731
granularity, ±17 items is ±0.012427 in both. **Coincidence, not a shared array.**

### Cannot-fail battery

| gate | could it have come out otherwise? |
|---|---|
| AM-1 positive control (topenergy32 reproduces its banked cost + order) | **yes** — it is a real measurement on a fresh host and reproduced to 3.5e-4 |
| AM-1 planted clause (magmatched ≤ 0.5·C) | **yes — it fired**, which is why the token is VOID-INSTRUMENT |
| AM-3 identity control (s = 1 reproduces baseline) | **no, by construction** — Δ is exactly 0. It is a plumbing check on the hook, and is labelled as such; it is not evidence about the model |
| AM-3 positive-control range clause | **yes — the signed half failed**, which is how the mis-specification was caught |
| AM-4 two-batch stability (min of maxima) | **yes** — the batches could have disagreed; they agree to 0.7% |
| AM-5 "unrotated keeps its sink" (delivery < 1) | **weakly** — the unrotated arm sits at 0.10–0.17 against a bar of 1.0, an enormous margin. This gate can only catch a broken instrument, not a scientific surprise. Recorded as a near-cannot-fail |
| AM-6 haar-flat control | **yes** — the three haar slopes could have shared the structured banks' sign; they do not (−0.0039…+0.0057) |
| AM-7 BH-FDR at q = 0.10 | **yes** — with 1368 paired items a 3-point difference would have cleared it |

### Second-object question

- **"core32"** — the census bottom-32 of accumulated motion. Verified NOT the weight null space
  (2.4× chance overlap with q_proj's bottom-32 right-singular subspace; `bottomsigma32`, which IS
  that null space, has reader gain exactly 0 and ablation cost ≈ 0), and verified to sit 30% on the
  top-32 activation-energy coordinates (48× chance). Two distinct objects, separated.
- **"delivery"** — cumulative-over-windowed vs windowed-over-windowed. The whole AM-5 verdict turns
  on this; both are emitted and the verdict names which it consumed.
- **"energy-matched"** vs **"spectrum-matched"** — AM-1b exists precisely to separate them.
- **"wikitext ppl"** — **a live second object**: `mercator_mq2` scores it with `n_seq = 8`, while
  `v2b_continuation` uses `n_seq = 4`. AM-2's verdict compares like with like (both arms at
  n_seq = 8) and is unaffected, but **no AM-2 ppl may be compared to a banked V2b ppl**. Flagged
  here because the two numbers sit in the same journal.
- **"first token"** — BOS for Llama and gemma-2b, first content token for Qwen. Named in AM-4.

### Controls roster

Every claiming statistic carries a *structured* control, not only random twins: AM-1/AM-1b
(topenergy32 + magmatched32 + energymatched32 + specmatched32 beside haar32), AM-3 (topenergy32
positive control + two twins at matched realized motion), AM-4 (uniform-position null + the
last-3-layer contrast + a scorer positive-controlled on the banked Qwen npz), AM-5 (the unrotated
arm continues alongside), AM-6 (three haar banks as the within-run flat control), AM-7 (step-0
rows + chance + BH).

## Phase 3 — Mining: what nobody opened

**384 atlas rows** inside AM-2's nine cell results (`gauge × seed × bank × lr × horizon`) were
banked and never read. Opened here, and they answer a question nobody asked:

delivery_ratio(core32), mean over 3 seeds:

| horizon | arm | lr 3e-6 | 1e-5 | 3e-5 | 1e-4 |
|---|---|---|---|---|---|
| 120 | unrotated | 0.190 | 0.178 | 0.158 | 0.162 |
| 120 | hadamard | 2.570 | 2.532 | 2.195 | 2.507 |
| 1200 | unrotated | 0.179 | 0.158 | 0.149 | 0.145 |
| 1200 | hadamard | 2.560 | 2.358 | 2.385 | 2.829 |

with the haar band at 4.7–4.9 at both horizons.

**The sink's suppression is learning-rate-invariant across a 33× range** — the unrotated arm
delivers 0.15–0.19 of what the core's gradient share asks for at every lr and both horizons, and
the rotation lifts that to 2.2–2.8 equally at every lr. The sink is not an lr artifact, and
"de-sinking" is not an lr effect. Banked: `amundsen_am2_atlas_rows.json`.

One more row from the same table: `grad_share(core32)` is flat in lr for the unrotated arm
(0.074–0.079) but **falls with lr for the rotated arm at 1200 steps** (0.078 → 0.076 → 0.063 →
0.045), tracking the model's destruction at the top rung (ppl 247).

**Honest remainder — what stays unmined:** AM-3's per-window NLL (only aggregate ppl per rung was
scored); AM-7's ppl/task at the wall-clock rows; AM-1's per-layer arm shares beyond the medians;
the `complement32` and `topsigma32` banks in the AM-2 atlas; every arm's `gates.json` beyond the
booleans the cells asserted in-run.

## Phase 4 — Connect

- **Retrodiction (free confirmation).** SHACKLETON's closeout already recorded that "V1(a)
  band-specificity does NOT stand". AMUNDSEN says why and by how much: against an energy-matched
  null the effect inverts (E/C = 4.96), and against a spectrum-matched null it stays inverted
  (S/C = 5.03). The earlier verdict was right and under-explained.
- **Contradiction to re-scope.** Every sentence in the corpus of the form "the core band is
  load-bearing / live" now needs its null named. Against Haar it is live (6× a haar draw);
  against matched nulls it is the cheapest subspace of its size. Both are true and the sentence
  must say which.
- **Revival.** The high-leverage queue's item 1 (the profile-matched null job) is no longer a
  tidy-up: AM-1 shows the size of the error that null was invented to catch. It should run next.
- **Rhyme, recorded as a rhyme.** "High activation energy × low reader gain" is the anatomy the
  massive-activation / attention-sink literature describes. AMUNDSEN measured it in-house on
  gemma-2b (`amundsen_reader_gain.json`); it is NOT claimed as the same object until the
  constructive test below runs.
- **Lens sweep.** The engineer's lens produced what no other did: the harness starves on host RAM,
  logs leak credentials, and a cumulative tracker can never answer its own question. The
  newcomer's lens produced the plainest sentence in the result doc — "at matched energy, the sink
  is the cheapest thing to delete."

## Phase 5 — Opportunities (every verdict, including the dead ones)

| verdict | leverage |
|---|---|
| AM-1 / AM-1b inversion | the sharpest, cheapest re-audit in the program: re-run the corpus's "×-above-random" claims against an energy-matched null (CPU + banked artifacts) |
| AM-3 reads-but-robust | the read-side of the storage claim is measurable and cheap; a dose ladder is ~$0.05 per model |
| AM-4 replicates in kind | the first-token statistic is portable and cheap (~$1.20 including a 141 GB download); a 3-family sweep at depth-fraction windows is affordable |
| AM-5b re-formation | kills "the rotation leaves a permanent scar"; frees any plan that assumed a one-shot de-sink |
| AM-6 REAL | the noise trend is a real, unexplained mechanism — a $0 target for the closed-form track |
| AM-2 INTRINSIC-COST + AM-7 TRANSIENT-ONLY | **kills the de-sinking product line**: the rotation buys training-task loss, pays perplexity, and converts to no benchmark capability at any matching. A kill is a saving |
| reader-gain mechanism | one measurable quantity that unifies AM-1/AM-1b/AM-3 — and a constructive experiment that would make it causal |

## Phase 6 — Forward pre-registrations (logged before the data)

1. **Install-and-look.** Plant a high-activation-energy, low-reader-gain direction in a small model
   that has none, train, and measure delivery into it. **Prediction:** a gradient sink forms there
   (delivery < 0.5 within 1000 steps). **Death branch:** no sink forms → reader gain is a correlate
   of the sink, not its cause, and the mechanism claim is withdrawn.
2. **Energy-matched re-audit.** For each banked "×-above-random" claim, recompute against an
   energy-matched null. **Prediction:** at least half of them shrink by ≥2× or invert.
   **Death branch:** they survive → the Haar null was adequate and AM-1 is a special case of a
   high-energy object.
3. **Depth-fraction window (AM-4).** **Prediction:** with an early window defined as the first 5%
   of depth, ≥3 of 3 families show a single first-token spike above 20× uniform at `gate_proj_in`.
   **Death branch:** a family with no early spike at any window → the phenomenon is family-specific
   after all.
4. **lr-invariance (from the mining).** **Prediction:** delivery(core32) stays within ±25% of its
   value across any further 10× lr extension in the unrotated arm. **Death branch:** it moves
   monotonically → suppression is partly an lr effect and AM-6's noise result needs re-reading.

## Phase 7 — Disposition: every finding to exactly one home

| finding | home |
|---|---|
| the seven arm verdicts + three riders | `amundsen_arms.tsv`, `2026-08-19_amundsen_result.md`, `amundsen_registry.json` |
| the energy-matched-null lesson | memory `project_programs.md` (transferable lessons) |
| "a rule must pass its own positive control" | memory `project_programs.md` |
| "cumulative statistics integrate transients" | memory `project_programs.md` |
| "a benchmark at chance cannot evidence no-effect" | memory `project_programs.md` |
| vast host-RAM floor; EC2 preflight; credential leak; LOAD_KILL_POLLS vindication | memory `reference_infrastructure.md` |
| the lr-invariance mining result | this review + `amundsen_am2_atlas_rows.json`; forward pre-registration 4 |
| the n_seq=8 vs n_seq=4 ppl second object | this review (Phase 2) — flagged before any cross-run quote |
| forward pre-registrations 1–4 | this review; to be promoted into the high-leverage queue |
| **different-model critic pass** | **OPEN** — required before any AMUNDSEN claim propagates beyond this worktree |

## Scorecard

**What died, and what its death bought.** "The core band is load-bearing" died at 14B against a
matched null, and its death bought a mechanism (high energy × low reader gain) and a cheap re-audit
protocol for the whole corpus. The de-sinking product line died twice — AM-2 (the ppl cost is
intrinsic) and AM-7 (no capability at either matching) — and that death bought back the budget the
"practical leg" would have consumed. The director's SCAR prediction died; so did the executor's
RE-FORMATION token, on the tracker the rule names. Four of nine registered expectations landed.

**What survived which fire.** The AM-1 inversion survived an energy-matched control, then a
spectrum-matched control, then a bit-identical reproduction on a fresh rental. The AM-6 trend
survived two fresh minibatch seeds and a closed-form retrodiction attempt. The V2b trajectory
reproduced to 0.00e+00 twice across hosts.

**Defects caught, with blast radius.**

| defect | blast radius | rule minted |
|---|---|---|
| tie-blind Spearman rank | any dead readout would have scored ρ = 1 in AM-3 | ranks average ties; the dry-run feeds a dead positive control |
| §6.3's two branches overlapped | ROUTED-AROUND was unreachable | every verdict token must be reachable AND the positive control must reach the right one |
| AM-7 paired by concatenation order + `hash()` seed | wrong-seed pairing; non-reproducible CIs | pair by explicit seed key; never seed a bootstrap from `hash()` |
| AM-7 wall-clock rows filtered to one step | seeds silently dropped from that comparison | select per-seed, not per-step, for ragged rows |
| credentials in S3-uploaded logs | 14 pre-existing SHACKLETON build logs carry the AWS key and HF token | `set +x` around every credential export |
| host RAM starvation | one rental lost 30 min, GPU idle | `plan` prints RAM; offer filter needs a per-slot floor |
| `run_cells` unflushed prints | live-log lag only; detection unaffected | flush progress prints behind a pipe |

**Reviewer's own errors, named.** (1) I quoted the AM-3 twin-band ratio range from memory of the
figure as "1.3–2.9×" in both the journal and the result doc; recomputing per rung gave 1.28–2.14×
(nearer twin) and 2.33–5.11× (farther) — corrected in commit `d5667313`, and it is exactly the
failure mode this skill's first law exists to prevent. (2) I initially extrapolated AM-5's
cumulative ratio to "crosses 1.25 at ~11k steps" from a three-point slope; the five-point slope is
positive and the honest statement is that it has plateaued — the extrapolation never reached a
durable document. (3) The AM-4 scorer's early window was inherited from the spec without asking
whether an absolute layer index transfers across families; it does not, and the arm paid an
AMBIGUOUS token for it.

**The cheapest decisive next check.** Forward pre-registration 2, the energy-matched re-audit: it
is CPU-only on banked artifacts, it needs no rental, and it prices how much of the corpus's
"×-above-random" language survives the null AM-1 showed to matter.
