# AMUNDSEN — execution journal (append-only)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Executor's journal for `2026-08-18_amundsen_program_spec.md`. Board: `amundsen_board.md`.
Arm ledger: `amundsen_arms.tsv`. Recomputed reference numbers: `amundsen_reference.json`.

Rule of this file: **predictions before unblinding, verbatim results after**, and every
number cited by its artifact. Nothing here is a baseline source; `amundsen_reference.json`
is, and it is regenerated from the artifacts it names.

---

## 2026-08-19 — session 1 opens

### Freeze (spec §0)

- **Tag `amundsen-freeze-v1.0` → `f07c63a0b035438466c73187fe7b9486a442044a`, 2026-08-19T05:35:45Z.**
  What it freezes: the seven arms' cells and manifests, `analysis_amundsen.py`'s verbatim §6 rules
  (with the pre-launch disambiguations and secondary readings recorded as deviations 5–8 below),
  `dryrun_amundsen.py`, and the reference numbers recomputed from artifacts in
  `amundsen_reference.json`. Everything after the tag is execution — rentals, scoring, journal
  entries, and the infra fixes hosts forced, each of them journalled here.

### Substrate

- Worktree `../ntm-frozen-gemma-amundsen`, branch `science/amundsen`, forked from `main` at
  `4904c493` (the merge of PR #118, vast-hardening v2 — the harness this program rides).
- The spec, the queue, the SHACKLETON closeout review and the banked SHACKLETON artifacts were
  copied in from the main worktree / the shackleton worktree so this branch is self-contained.

### Reuse-ledger re-verification (spec §13, re-verified against THIS tree today)

| surface | spec status | verified here |
|---|---|---|
| `infra/vast/` controller/watchdog/policy/reaper/preflight/run_cells/manifests | REUSED verbatim | present at `4904c493`; `test_policy.py` green in preflight T1. **One deviation: program namespacing** (below) |
| `cells/v1_ablation.py::run` | REUSED + MODIFIED | `run(cell, out_dir)` confirmed; banked roster at lines 136–137 confirmed to EXCLUDE `energymatched32`; output confirmed aggregate-only → per-window NLL is NEW |
| `conserved_core_probes.energy_matched_subspace` | REUSED unmodified | `infra/pg/conserved_core_probes.py:237`, signature `(V_desc, mu_desc, e_target, k, seed, tol=0.03, max_resample=80)` confirmed |
| `cells/v2_gauge.py` → `infra.aws_pg.jobs.mercator_mq2` | REUSED verbatim | `--lr` present in the wrapper's flag list; `warmup` ABSENT → out of scope for v1.0, disclosed |
| `cells/v2b_continuation.py` | REUSED + MODIFIED | delivery at :206 confirmed `cumulative motion / windowed grad` → fixed; per-layer trackers confirmed collapsed to a max → fixed |
| `cells/v3_batchdial.py` | REUSED + **MODIFIED** (spec said verbatim) | the cell's minibatch seed was `default_rng(2026 + B)` — a function of the RUNG, so "two new seeds" was inexpressible. `sample_seed` added; its default reproduces the banked run exactly |
| `cells/v1_actstats.py` + `manifests/r_v1_72b_actstats.json` | REUSED, new manifest → **REUSED + MODIFIED** | present; AM-4 needs a corpus for a DOWNLOADED model's tokenizer and two disjoint window slices, neither expressible → `corpus_s3`, `window_offset`, `n_windows` added, all defaulting to the banked behaviour |
| `cells/softread.py`, `cells/desink_evals.py` | NEW | confirmed absent before creation |
| `scripts/amundsen_check.sh`, `amundsen_arms.tsv`, `amundsen_spend.json` | NEW | created |

Also verified before any spend: all four ECR images the arms need still exist with the digests
their banked manifests name (`v1-14b` `1c7a0993e2db4`, `v1-anchor-gemma2b` `df55c709afeb4`,
`v2-gauge` `04f43c47ab630`, `v1-72b` `50ec07fbba8af`), so **no image rebuild is needed for any
arm** — cell code ships at rent time. vast credit at freeze: $52.78. The reaper Lambda
`shackleton-reaper` is live on its 5-minute schedule — verified at the schedule, not just at the
function: `scheduler get-schedule shackleton-reaper-5min` returns `ENABLED`, `rate(5 minutes)`,
targeting the function ARN, and its log group shows events through the program's run. It was
redeployed with a prefix ALLOW-LIST so AMUNDSEN's differently-labelled instances are covered by the
same backstop, then smoke-invoked (`checked 0 harness instances, reaped 0`).

### Deviations from the spec, with reasons

1. **The ship gate moved to EC2.** `run_on_ubuntu.sh` targets the house box at 192.168.1.95,
   which is off-network today (ICMP + SSH both time out from 192.168.1.75). Rather than
   downgrade the gate to tier-1 static checks, `launch_preflight.sh` runs the SAME `preflight.sh`
   (real base image, real GPU, tiers 1–3) on an ephemeral self-terminating g6e.2xlarge and pulls
   the stamp back through S3. AWS side is unlimited by directive; only vast dollars are budgeted.
2. **Program namespacing.** §10 wants `results/amundsen_*` and §12 an `amundsen_spend.json`, but
   the harness hardcoded `shackleton_` in four layers including the deployed Lambda. Added
   `infra/vast/program.json` (one constant, read by controller + watchdog, passed to the instance
   env for `lifecycle.sh`); the reaper now accepts a prefix ALLOW-LIST and derives its S3 base
   from the label itself, so SHACKLETON's behaviour is byte-identical and AMUNDSEN is covered by
   the same money guarantee. Redeployed and smoke-invoked before any rental.
3. **`lifecycle.sh` download mode now excludes duplicate weight formats** (`*.pth`, `original/*`,
   `*.gguf`, `*.bin`, manifest-overridable). AM-4's repo ships the same 141 GB twice; without this
   the download would have doubled BILLED minutes for nothing. The image builder already excluded
   them — the download path did not.
4. **AM-1 arms are ×3 draws.** `energymatched32` and `magmatched32` each run as three independent
   draws (`_s0.._s2`), matching `haar32`'s three. §6.1's E and the planted check use the mean over
   draws; per-draw values are banked.
5. **§6.3's two branches disambiguated (pre-launch, no data seen).** ROUTED-AROUND ("inside the
   twin band at every rung") and GENERIC ("band overlap at ≥6/7 rungs") overlap by construction —
   all-inside implies 7/7. The discriminator the branches were written to express is whether the
   readout moves at all, so: ROUTED-AROUND = inside the band AND the core response is below 5% of
   the range the positive control demonstrates on the same ladder; GENERIC = inside the band and
   moving. Frozen in `analysis_amundsen.am3` before any run.
6. **§6.3 gains a second, pre-registered statistic.** The frozen rule tests Spearman against the
   SIGNED dose s. A model that reads the coordinates is hurt by moving them in EITHER direction,
   and that response is non-monotone in signed s by construction, so the frozen rule cannot
   express the very outcome the arm is looking for. The signed test still decides the token; the
   Spearman against |log s| (dose MAGNITUDE) is banked beside it. Registered before launch.
7. **§6.1 gains a secondary reading.** The frozen rule needs the C and E confidence intervals to
   OVERLAP for ENERGY-ACCOUNT. With 98 paired windows the instrument can be precise enough that
   energy explaining ~93% of core's cost still returns CORE-EXCEEDS-ENERGY. The E/C ratio with a
   paired bootstrap CI is therefore registered as the reading that carries the science under
   either token. (Demonstrated on synthetic data in the offline gate, not on any real result.)
8. **§6.6's "≥5 of 6 (bank × new-seed) cells" is read as FRACTIONS.** The literal 6 presumes 3
   banks × 2 seeds; the arm has 4 structured banks (core32, anti32, topsigma32, bottomsigma32) ×
   2 new seeds = 8 cells. Thresholds keep the fractions: REAL at ≥⌈5/6·n⌉, SEED-NOISE at ≤⌊3/6·n⌋.
9. **AM-5 takes its pre-specified pivot.** The banked V2b run banked rows only — no checkpoints,
   no optimizer state (verified: `shackleton_r_v2b` contains `v2b_rows.jsonl`, `gates.json`,
   `v2b_config.json` and nothing else). Per §2 AM-5's intercurrent branch, the continuation is a
   fresh 0→3000 with identical configs.
10. **AM-5's primary tracker stays the CUMULATIVE `fresh_bottom32_motion_share`**, because §6.5's
    1.25× / 2.0× thresholds were calibrated on the banked cumulative trajectory. The new windowed
    variant is banked and reported as the secondary reading; scoring a new construction against
    old thresholds would be a rule swap.

### Two defects the offline gate caught before any GPU time

- **Tie-blind Spearman.** `_rank` assigned ranks in index order, so a CONSTANT series ranked
  1..n and returned ρ = 1 against any increasing ladder — a dead positive control would have
  passed AM-3's monotonicity gate. Ties are now averaged; a constant series returns ρ = 0, p = 1.
  (Found by the dry-run case that feeds AM-3 a dead positive control and demands VOID-INSTRUMENT.)
- **The overlapping §6.3 branches** (deviation 5), found by demanding that every verdict token be
  reachable on synthetic inputs. A rule that can only emit one token is a cannot-fail statistic.

### Artifact-verified diagnosis of the two AM-5 instrument defects

- **Delivery horizon mismatch** (`v2b_continuation.py:206`): the numerator is `dW = W − pristine`
  (cumulative from step 0), the denominator is `gwin` (reset at every checkpoint, lines 221–222).
  Confirmed by reading the shipped source, not the review.
- **Layer-0-pinned trackers**: in the banked `shackleton_v2b_rows.jsonl`, the hadamard arm's
  `act_max_absx` takes exactly ONE distinct value across all 30 of its rows (recomputed in
  `amundsen_reference.json`). The statistic is `max over layers`, and layer 0's q_proj input is
  the embedding through a norm — invariant to every trained q_proj weight. So the tracker was
  pinned to a constant and could never have shown outlier re-growth.

### Registered expectations — executor, BEFORE any arm runs

Recorded here so the §11 grid can be filled 1:1 whatever lands. The director's row is in the
spec §11; where I disagree, I say so.

| arm | executor's expectation | conf | reasoning (from banked artifacts only) |
|---|---|---|---|
| AM-1 | **ENERGY-ACCOUNT**, E/C in [0.6, 1.2] | 0.70 | banked Δppl: haar (0.6% energy) +0.0249, core32 (9.0% energy) +0.1499, topenergy32 +103.6. A pure energy account interpolates the haar→core step almost exactly; the director's 0.65 for the same token is close |
| AM-2 | **PARTIAL** | 0.50 | at the banked lr the ratio is 1.408. Retuning should move it, but the mechanism (rotation spreads motion over more coordinates) predicts a residual cost. I split from the director's INTRINSIC-COST |
| AM-3 | **AMBIGUOUS** on the frozen rule, with the magnitude reading carrying the signal | 0.45 | attenuation-free / amplification-costly gives a monotone SIGNED response (→ READS-CORE); a symmetric response gives none. Both are live, and the twin band decides |
| AM-4 | **REPLICATES** | 0.70 | first-token attention sinks are a documented cross-family phenomenon; the Qwen-72B early max is 108× uniform vs 8.3× in its last three layers, so the 20×/5× thresholds sit well inside the demonstrated dynamic range |
| AM-5 | **RE-FORMATION** | 0.60 | the banked ratio hadamard/unrotated falls 8.96 → 1.885 over 120→1200 with log-log slope −0.685; extrapolated to 1.0 at step ≈2817. I split from the director's SCAR |
| AM-6 | pre-gate first; if it runs, **REAL** | 0.60 | all four structured banks share the negative sign; the three haar banks do not (−0.0017, −0.0035, +0.0063) |
| AM-7 | **TRANSIENT-ONLY** | 0.75 | 1200 steps of q_proj-only training at 1e-5; the achievable MMLU MDE at 8 items/subject is ~3 pp paired |

### AM-6's pre-gate is frozen before it is run

`infra/vast/sinkform_retrodict.py` carries its FIT rule and its resolution gate in the docstring
and was committed before being executed once.

---

## 2026-08-19 — AM-6 pre-gate (PRE, $0, CPU, main-side): **NO-FIT → RUN AM-6**

Artifact: `amundsen_am6_pregate.json` (`infra/vast/sinkform_retrodict.py --steps 60`, run once,
after its rule was committed at `f07c63a0`).

- The closed form predicts a **−0.95%** change in delivery(core32) from B=2 to B=32; the banked
  V3 rows show **−17.1%**. Sign matches in 2 of 4 structured banks. Both clauses of the FIT rule
  fail → the arm runs.
- The resolution gate is honest about the reason and returns `resolves: false`: in this regime the
  closed form's prediction (−0.95%) is nearly identical to a no-trend null (0%) and to the mutant
  (−0.95%), so the comparison cannot separate the model from either. The gate's branch is
  unaffected — all three are ~17 points from the observation — but the correct statement is
  "**this retrodiction has no power to discriminate here**", not "the theory is refuted".
- **The reason it has no power is itself a finding, and it is banked.** The only bank-specific
  quantity the model consumes is ρ_bank/ρ_pop, and in the banked V3 rows that ratio is
  **0.99–1.01 for EVERY bank at EVERY rung** — core32 included, haar included — while the observed
  delivery LEVEL separates core32 from the haar mean by ~8× (0.129 / 0.121 / 0.107 across the
  ladder). On this substrate, with this estimator (per-input-coordinate median of σ²/μ², then a
  subspace mean), the sink coordinates carry **no distinguishable consistency signature at all**,
  yet they are suppressed 8× in delivery. That sits uneasily beside SINKFORM Result 7 ("Adam's
  sink is the low-consistency set") and should go to that project's open audit as a question:
  is the signature destroyed by the estimator, or is the sink at this scale not consistency-
  selected? Registered here as a QUESTION, not a claim — one substrate, one seed, one estimator.

## 2026-08-19 — AM-4 substrate chosen and verified ONLINE (spec §2 requires it, house rule forbids memory)

- **`NousResearch/Meta-Llama-3.1-70B`**, sha `beb678ba`, gated=false, verified by fetching its
  `config.json` with our token: `LlamaForCausalLM`, 80 layers, hidden 8192, RMSNorm (eps 1e-5),
  bf16, BOS id 128000, `tie_word_embeddings: false`. 30 safetensors shards, 141.1 GB.
- The Meta originals (`meta-llama/Llama-3.1-70B`, `meta-llama/Meta-Llama-3-70B`) are gated
  `manual` and this token is NOT authorized — verified by fetching the file, which returns
  "restricted and you are not in the authorized list". So a mirror is the only route, and the
  mirror is cross-checked instead of trusted: **two independent mirrors** (NousResearch and
  unsloth, different repo shas, different packaging) publish the SAME
  `model.safetensors.index.json` — `total_size = 141107412992` and **723 identically named
  tensors** in both. Their shard LFS oids differ (0 of 30 byte-identical), so this is evidence of
  the same weights re-saved, not of a byte-for-byte provenance chain. Recorded as such.
- Corpus for its tokenizer, built with the same frozen `prepare_corpus.py` and the same pinned
  wikitext revision as every other rung: 98×512, sha256 `208686742220ef3e…`, position 0 is BOS
  (id 128000) in all 98 windows. Banked at
  `s3://pg-lineage-769063704696/results/amundsen_inputs/corpus_llama31_70b.npy` (+ hash json).
- **Scope note for the in-kind comparison:** the Qwen rungs' corpus has NO BOS (Qwen's tokenizer
  has none), while this one and the gemma-2b anchor do. "Position 0" therefore means *first
  token* in both cases but *BOS token* only here. Verdicts compare; numbers do not cross
  (the standing cross-generation numeric firewall).

## 2026-08-19 — WAVE 0 · AM-1 (the MDE) — BANKED

Rental `amundsen_am1_abl14b` on an RTX A6000 ($0.486/hr), 17.5 min billed, **realized $0.16**
(`controller.py ledger`). Artifacts: `results/amundsen_am1_abl14b/cells/am1_full/`.
Verdict artifact: `amundsen_am1_verdict.json`; shares: `amundsen_am1_arm_shares.json`;
exploratory: `amundsen_am1_exploratory.json`; figure: `figures/amundsen/am1_per_window_contrast.png`.

### Instrument checks, all inside the run

- **Reproduction gate (spec §9.1) PASSED on every banked arm**, against the banked ARTIFACT fetched
  at run time, not a number in the manifest: `none` `core32` `anti32` `haar32_s0..2`
  `bottomsigma32` `topsigma32` `topenergy32` `topenergy128` all within 1e-3 relative
  (largest 6.7e-4, on a different GPU from the banked run).
- **Energy match verified BY MEASUREMENT, two-directionally.** Median realized activation-energy
  share: core32 0.09040; energymatched32 draws 0.09128 / 0.09004 / 0.08933. Summed over all 48
  layers the energy-matched arm removes **+0.5 to +0.6%** more energy than core32 in total, and
  *all* of that excess comes from the 6 early layers where core32's own share sits below the
  random floor k/d = 0.00625 and no match exists (flagged per layer in the artifact). On the 42
  matchable layers the mean relative match error is 1.1%.
- **Positive control** reproduced its banked cost and order of magnitude (+103.58 vs +103.62).

### The frozen §6.1 expression returns **VOID-INSTRUMENT**

Because its planted-control clause fired: `magmatched32` (core32's own matrix, entries
sign-randomized, re-orthonormalised) must not exceed 0.5·C, and it exceeds C itself by 15×.
The clause was written to catch the planted control firing *like* core32; it fired *far harder*.

### What the numbers say (mean paired Δppl per window, 98 windows, 95% paired bootstrap)

| arm | mean Δ wikitext ppl | 95% CI | median realized energy share |
|---|---|---|---|
| core32 | **+0.1525** | [+0.1318, +0.1736] | 0.0904 |
| energymatched32 (3 draws) | **+0.7570** | [+0.6310, +0.8878] | 0.0902 |
| magmatched32 (3 draws, planted) | +2.3102 | [+2.0350, +2.5896] | 0.1496 |
| haar32 (3 draws) | +0.0238 | — | 0.0062 |
| topenergy32 (positive control) | +115.6 (per-window mean) | — | 0.3770 |

- **E/C = 4.96× [4.11, 5.94]**, the pre-registered secondary reading (deviation 7). Under the
  OTHER natural estimand — the difference of the aggregate corpus perplexities, which is what the
  banked rows report — the same contrast reads **E/C = 5.95** and the planted arm 15.7×. The two
  differ by Jensen's inequality on a per-window average of a convex function; the frozen estimand
  is the per-window one (§2 AM-1: "Variable: Δppl vs none, PER WINDOW"), and both are banked.
- C − E = **−0.605** [−0.730, −0.478]; core is cheaper than its energy-matched twin in **91 of 98
  windows**, and in 93 / 91 / 81 windows against the three draws individually.

### Reading, stated against BOTH pre-registered hypotheses

Both die. **H_energy** as written ("energy-matched reproduces core's ppl cost") is refuted: the
energy-matched arm costs 5× MORE at 0.6% more removed energy. **H_core** ("core exceeds
energy-matched") is refuted in the opposite direction. The result the data support is a third
account that was in neither row: **at matched removed energy, deleting the core subspace is
anomalously CHEAP.** Exploratory (post-hoc, labelled as such): across the four non-core arms the
cost is a clean power law in removed energy, Δppl ∝ share^1.88 (r² = 0.90); that curve predicts
+2.10 at core32's energy against +0.15 observed — core sits at **7%** of what its own energy
predicts.

So "the band is LIVE at 14B" survives only in the weak sense that ablating it costs something
measurable. As a claim about *these directions* being load-bearing it is now upside-down: the
directions are the least damaging way to remove that much energy from the stream.

**Named limitation, not smoothed over.** Energy-matched is not spectrum-matched. The control draws
its subspace from the leading eigenspace of the activation Gram (that is how the construction hits
the energy target), so it removes its energy from the top principal directions, while core32
spreads the same energy differently. "Matched energy, different spectral placement" is a live
alternative account of the 5×, and the experiment that kills it is a control matched on BOTH the
removed energy and the eigen-profile of what is removed. Registered as a forward item, not
claimed away.

### Prediction grid, filled 1:1 (both rows wrong)

| who | registered | actual | outcome |
|---|---|---|---|
| director (spec §11) | ENERGY-ACCOUNT, energymatched ≥ 0.7× core's cost, conf 0.65 | E = 4.96× core | **MISSED** — the direction of the failure was not on the table |
| executor (this journal) | ENERGY-ACCOUNT, E/C ∈ [0.6, 1.2], conf 0.70 | E/C = 4.96 [4.11, 5.94] | **MISSED** |

## 2026-08-19 — WAVE 1 launched (three concurrent rentals), with the costed record

| arm | rental | host | $/hr | projected billed | projected $ | declared max_billed_h |
|---|---|---|---|---|---|---|
| AM-3 | `am3_softread` | 1× RTX 3090 | 0.133 | ~20 min | ~$0.05 | 2 |
| AM-2 | `am2_lrsweep` | 1× RTX PRO 6000 WS | 1.222 | ~90 min | ~$1.85 | 5 |
| AM-4 | `am4_llama70b` | 4× RTX PRO 5000 | 2.632 | ~45 min | ~$2.00 | 3 |

Wave-1 projection **~$3.90**, program total after wave 1 ~$4.06 of the $20.00 ceiling.
§12's ">$5 single rental needs a costed record before launch" is not triggered by any projection
here, but AM-4's *declared ceiling* would allow $7.9 if it ran to its bound, so it gets the record
anyway (written minutes after launch, which is the honest timestamp): AM-4 bills a ~141 GB in-run
weights download plus two 49-window sweeps over an 80-layer model at three sites; if it is still
running at ~1.2 h billed the trade has already failed and it should be killed and re-scoped rather
than left to its ceiling.

## 2026-08-19 — AM-5 and AM-6 launched alongside wave 1 (five rentals live)

The spec staged AM-5/AM-6 into "session 2", and that staging is a SESSION-CAPACITY contract
(§9: two new instruments per session), not a scientific dependency: neither arm consumes AM-1's
or AM-2's output. Both instruments are implemented, offline-gated, and each opens with a smoke
cell, so they are launched concurrently. AM-7 stays blocked — it genuinely consumes AM-2's
best-of-lr pair.

Live: `am2_lrsweep` ($1.222/hr) · `am3_softread` ($0.133) · `am4_llama70b` ($2.632) ·
`am6_v3seeds` ($1.022) · `am5_cont3000` ($1.658). Projected wave total ~$5.5; ceiling $20;
one watchdog covers all five and the Lambda reaper backs them independently.

**A gap in AM-4's manifest, recorded now rather than after it bites:** every other arm opens with
a smoke cell; AM-4 does not, because its instrument is the REUSED actstats cell. Its first cell is
therefore the real one, after a ~141 GB billed download — so a cell-level bug there costs the
download twice. The mitigation in place is that the cell is the banked one (it has run on 7B/14B/
32B/72B/gemma-2b) and the only new surfaces are `corpus_s3` and the window slice, both exercised
in the offline gate. Recorded as a manifest-design lesson: a download-mode rental should carry a
2-window smoke cell precisely BECAUSE its setup cost is the expensive part.

## 2026-08-19 — AM-3 (soft-read) — BANKED

Rental `amundsen_am3_softread`, 1× RTX 3090 ($0.133/hr), ~20 min billed.
Artifacts: `results/amundsen_am3_softread/cells/am3_full/` · verdicts
`amundsen_am3_verdict.json` (matched twins, primary) and `amundsen_am3_verdict_nominal.json`
(second reading) · config `amundsen_am3_config.json` · figure `figures/amundsen/am3_dose_ladder.png`.

### Instrument checks

- **Identity control exact**: s = 1.0 reproduces the baseline ppl 12.1302 bit-for-bit (the hook's
  Δ is exactly 0), asserted in-cell.
- **Realized-motion matching verified by measurement**, which is the whole point of the standing
  guard: at s = 2.0 the realized ‖Δh‖/‖h‖ is core 0.2437, energymatched 0.2448, haar 0.2472,
  topenergy 0.2518 — within ~3%. At s = 0.25: core 0.1913 vs 0.1851 / 0.1871 / 0.1846.
- **Energy match** (median over layers): core32 0.05061, energymatched32 0.05049. 2 of 18 layers
  sit below the random floor and are flagged.
- One rung is flagged `far_dose`: matching haar's motion at s = 2.0 needs per-layer scales up to
  4.84 (haar carries a third of core's energy, so it must be pushed further to move as much).

### The frozen §6.3 expression returns **AMBIGUOUS** — and its own positive control refutes it

| s | 0.25 | 0.50 | 0.75 | 1.00 | 1.25 | 1.50 | 2.00 |
|---|---|---|---|---|---|---|---|
| **core32** Δppl | +0.844 | +0.328 | +0.083 | 0 | +0.061 | +0.296 | +1.514 |
| twin band lo (matched) | +1.110 | +0.450 | +0.106 | 0 | +0.131 | +0.545 | +3.183 |
| twin band hi (matched) | +2.471 | +0.893 | +0.192 | 0 | +0.253 | +1.138 | +7.738 |
| topenergy32 (pos. ctrl, nominal) | +5630.9 | +1017.0 | +41.1 | 0 | +1.85 | +11.6 | +176.4 |

Signed Spearman on core: ρ = 0.000, p = 1.000 — the response is a clean, near-symmetric U with its
minimum exactly at the identity, so a signed monotonicity test has nothing to detect. **The
positive control fails the same test** (ρ = −0.50, p = 0.267) while moving ppl by four orders of
magnitude: a rule that `topenergy32` cannot pass is not a rule that can detect reading. This was
registered as a mis-specification BEFORE launch (deviation 6), which is why the arm is not
VOID-INSTRUMENT — the pre-registered range clause accepts the magnitude reading.

### The pre-registered second statistic: **the model READS the core coordinates**

Spearman against dose MAGNITUDE |log s|: core ρ = **0.937, exact p = 0.0048**; positive control
ρ = 0.955, p = 0.0032. Moving the core coordinates in EITHER direction costs monotonically more.

### And it is the most robust subspace to move, at matched motion

core32 sits **below** the matched-motion twin band at **all six** non-identity rungs — **1.28× to
2.14×** below the nearer twin and **2.33× to 5.11×** below the farther one (recomputed per rung from
`amundsen_am3_verdict.json`). The second reading (nominal dose, twins
moving less than core) returns ROUTED-AROUND with core inside the band at every rung; that reading
is banked, and it is exactly the artefact the matched-motion guard exists to prevent, since at
nominal dose haar moves half as far as core.

**This is AM-1's finding on the read side, on a different model**: perturb the sink coordinates and
the readout moves monotonically with the size of the perturbation (so they are read), but at
matched perturbation size they are the CHEAPEST directions in the stream to disturb.

| who | registered | actual | outcome |
|---|---|---|---|
| director | ROUTED-AROUND (attenuation ~free, amplification near-inert, twins distinct), conf 0.5 | attenuation is NOT free; amplification is NOT inert; twins distinct and ABOVE core | **MISSED** |
| executor | AMBIGUOUS on the frozen rule, magnitude reading carries the signal, conf 0.45 | exactly that | **LANDED** |

## 2026-08-19 — AM-6 (V3 noise trend, 2 new seeds) — BANKED · **REAL**

Rental `amundsen_am6_v3seeds`, 1× RTX PRO 6000 WS ($1.022/hr), ~25 min billed.
Verdict `amundsen_am6_verdict.json`, figure `figures/amundsen/am6_batch_dial.png`.

delivery(core32) across the batch ladder, per minibatch seed (the banked row is the seed the
original run drew; the two new ones are the arm):

| seed | B=2 | B=8 | B=32 | change | σ²/μ² across the ladder |
|---|---|---|---|---|---|
| banked (2026) | 0.1342 | 0.1255 | 0.1112 | **−17.1%** | 49.7 → 18.3 → 5.9 |
| 3001 | 0.1351 | 0.1251 | 0.1139 | **−15.6%** | 49.9 → 17.8 → 5.9 |
| 3002 | 0.1359 | 0.1248 | 0.1082 | **−20.4%** | 43.7 → 18.3 → 5.8 |

Frozen rule: 7 of 8 (bank × new-seed) cells keep the banked slope's sign (threshold ⌈5/6·8⌉ = 7),
and the haar band is flat (six slopes spanning −0.0039…+0.0057, mean within 1σ of zero) → **REAL**.
The single flip is anti32 at seed 3002. core32 keeps its sign in both new seeds and is monotone
across all three rungs in all three seeds.

So the wrong-signed trend is not seed noise: **as gradient noise falls, Adam delivers less of the
sink's gradient share into motion**, the opposite of the noise-driven account the V3 arm was
built to test. Its pre-gate already showed the SINKFORM forward model does not retrodict this
(predicted −1.0% against −17%), and the reason is banked there: the model's only bank-specific
input, ρ_bank/ρ_pop, is 0.99–1.01 for every bank.

| who | registered | actual | outcome |
|---|---|---|---|
| director | REAL (ordering survives seeds), conf 0.5 | REAL, 7/8 cells | **LANDED** |
| executor | REAL, conf 0.6 | REAL | **LANDED** |

## 2026-08-19 — AM-4 (first-token relocation off the Qwen family) — BANKED

Rental `amundsen_am4_llama70b`, 4× RTX PRO 5000 ($2.632/hr), ~25 min billed (of which **20 min was
the 141 GB weights download** — 1201 s, with the duplicate-format exclusions working: no `*.pth`,
no `original/*`). Two disjoint 49-window eval batches, per the frozen stability control.
Verdict `amundsen_am4_verdict.json` · depth profiles `amundsen_am4_depth_profiles.json` ·
figure `figures/amundsen/am4_depth_profile.png`.

### Scorer positive control, run BEFORE the arm

`analysis_amundsen.am4` was run on the BANKED Qwen-72B `actstats.npz` and returned REPLICATES with
early-max 107.99 and last-3-max 8.30 — reproducing, by a second and independent path (raw npz vs
the banked atlas jsonl), the numbers recomputed in `amundsen_reference.json`. Banked as
`amundsen_am4_scorer_validation.json`. The scorer is not the thing under test.

### The frozen §6.4 expression returns **AMBIGUOUS**

Max first-token concentration in the L ≤ 2 window: **7.61×** uniform (min over the two batches;
7.61 / 7.66 per batch — the batches agree to 0.7%). The rule needs ≥ 20× for REPLICATES and < 5×
for DOES-NOT, so AMBIGUOUS is the token.

### What the depth profile shows (the reason the token is not the finding)

At `gate_proj_in`, first-token concentration by layer, first ten layers:

| layer | 0 | 1 | 2 | **3** | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-70B | 7.61 | 1.95 | 0.86 | **43.38** | 0.71 | 2.49 | 1.67 | 1.49 | 1.21 | 2.25 |
| Qwen2.5-72B (banked) | 2.06 | **107.99** | 2.86 | 1.13 | 0.73 | 0.27 | 0.10 | 0.42 | 1.07 | 0.89 |

Both families put **one sharp first-token spike in the first four layers of eighty, at the same
site (`gate_proj_in`), decaying to ≈1× by the last layers** (last-3 max: 1.47 vs 1.41; median over
layers 0.28 vs 0.18; layers above 5×: 2 vs 1). The frozen early-layer window is L ≤ 2 and the
Llama spike sits at L3 — **the rule misses it by one layer**.

Both readings are banked, and the token stays AMBIGUOUS: widening the window after seeing where the
spike landed would be a post-hoc rule swap, which is exactly the move the frozen-rule discipline
exists to forbid. The honest sentence is: *on the frozen rule the arm is AMBIGUOUS; in kind, the
phenomenon replicates on a second family — a single early-layer first-token concentration at
gate_proj_in — with the spike one layer deeper and smaller.* Magnitudes are NOT compared across
families (numeric firewall); the verdict is.

**Scope note.** Llama's position 0 is BOS (id 128000, present in all 98 windows); Qwen has no BOS,
so its position 0 is the first content token. "First token" means the same thing in both; "BOS
token" only here.

| who | registered | actual | outcome |
|---|---|---|---|
| director | REPLICATES in kind (early-layer relocation at ≥70B, magnitude unspecified), conf 0.4 | replicates in kind at L3; frozen token AMBIGUOUS | **PARTIAL — in-kind prediction landed, the frozen threshold did not** |
| executor | REPLICATES, conf 0.70 | same | **PARTIAL** |

## 2026-08-19 — AM-5 (scar vs re-formation at 3000 steps) — BANKED · **AMBIGUOUS-EXTEND**

Rental `amundsen_am5_cont3000`, 1× RTX PRO 6000 S ($1.658/hr), ~40 min billed. Fresh 0→3000 per
the pre-specified pivot (the banked V2b kept no optimizer state). Verdict
`amundsen_am5_verdict.json`, figure `figures/amundsen/am5_trajectory.png`.

### Both instrument fixes are demonstrably working

- **Per-layer activation trackers**: at step 3000 the hadamard arm reports **18 distinct** per-layer
  `max_absx` values (4.47, 3.06, 3.08, … 3.28). The banked run reported ONE number across all 30 of
  its rows, and that number was **4.469130516052246** — exactly this run's layer-0 value. The
  diagnosis is confirmed at the artifact: the old statistic was pinned to layer 0, whose q_proj
  input cannot depend on any trained q_proj weight.
- **Horizon-matched delivery** is emitted beside the banked construction, and the verdict records
  which key it consumed (`delivery_win` for the sink-kept validity gate).
- **Cross-run reproduction, bit-identical**: at every matched checkpoint (120 / 600 / 1200) the
  fresh run reproduces the banked V2b medians to **0.00e+00 relative error**, on a different host.
  A fresh run really is the continuation, which is what made the pivot legitimate.

### The trajectory

fresh-bottom-32 motion share, seed median, hadamard ÷ unrotated:

| step | 120 | 600 | 1200 | 1800 | 2400 | 3000 |
|---|---|---|---|---|---|---|
| ratio (cumulative tracker, the frozen rule's) | 8.963 | 2.802 | 1.885 | 1.452 | 1.360 | **1.341** |
| ratio (windowed tracker, secondary) | 8.963 | 2.677 | 1.711 | 1.290 | 1.186 | **1.240** |

Frozen §6.5 at step 3000: ratio **1.341** — above the RE-FORMATION bar (≤1.25), far below the SCAR
bar (≥2.0), and not at a plateau (|log-log slope over the last three checkpoints| = 0.219 > 0.15).
→ **AMBIGUOUS-EXTEND**, which pre-authorises ONE continuation to 5000 steps. Validity gates pass
inside the verdict: the unrotated control keeps its sink, and the per-layer trackers are distinct.

The secondary windowed reading crosses the bar (1.240) but is itself no longer falling (1.186 at
2400 → 1.240 at 3000), so the two readings agree on the substance: **the sink re-forms fast and
then stalls somewhere near — but not at — the established level.** The banked extrapolation
(parity at ~2817 steps, recomputed at freeze) was too optimistic; the decay decelerates.

Per the frozen rule, the pre-authorised 5000-step continuation is queued as `am5b_cont5000`.

| who | registered | actual | outcome |
|---|---|---|---|
| director | SCAR (plateau ≥2× at 3000), conf 0.55 | 1.34×, still falling | **MISSED** |
| executor | RE-FORMATION (banked extrapolation crosses ~2817), conf 0.60 | 1.34× primary / 1.24× secondary | **MISSED on the primary, landed on the secondary** |

## 2026-08-19 — CURIOSITY (free, banked artifacts, CPU): what IS core32, that it is so cheap?

AM-1 and AM-3 agree that the sink subspace is the least damaging thing in the stream to remove or
rescale at matched size, while carrying ~9% (14B) / ~5% (gemma-2b) of the activation energy. The
obvious suspect is the massive-activation / attention-sink channel, which is exactly "huge norm,
little function". So: how much of core32 lives on the top-energy COORDINATES?

`amundsen_core_topenergy_overlap.json` (48 layers, banked census banks + banked E7 top-energy sets):
the fraction of core32's energy carried by the 32 highest-activation-energy coordinates has median
**0.300** (max 0.463) against a chance level of 32/d = 0.00625 — **48× chance**. anti32 sits at
0.016 (2.5× chance).

So core32 is heavily, but not wholly, aligned with the massive-activation coordinates — and yet
ablating those coordinates outright (`topenergy32`) costs +103 ppl while ablating core32 costs
+0.15. **Same coordinates, different directions inside them, three orders of magnitude apart in
cost.** That is a sharper statement of the AM-1 result than AM-1 alone, and it says the cheapness
is not "core32 is off in some unused corner of the stream" — it is a specific 32-dimensional slice
*through the highest-energy part of the stream* that the function does not use.

EXPLORATORY, post-hoc, one model, one site. It is a hypothesis-to-kill, not a finding: the
intervention that would earn it is a control matched on removed energy AND on the coordinate
support (a "same-coordinates, random-directions-within" arm) — which is precisely what
`magmatched32` half-does, and `magmatched32` costs +2.31, i.e. 15× core32 at 1.65× the energy.

## 2026-08-19 — AM-2 defect: a host that starves the instrument of RAM, with the GPU idle

The first AM-2 rental (48086455, RTX PRO 6000 WS, Taiwan) took **48 minutes to load** (one poll
short of the watchdog's wedge kill — `LOAD_KILL_POLLS = 25` is documented as generous, and it was
right) and then sat for **~30 minutes inside the smoke cell** with:

- `gpu_util = 0.0` across three samples one minute apart,
- `cpu_util` pegged at exactly one core (6.26% of 16),
- `vmem_usage = 14.8 GB` — so the fp32 PG1 *was* resident on the GPU,
- `mem_usage = 9.0 GB` of host RAM against a per-GPU-slot share of about 12 GB
  (the machine advertises 192 GB across 16 GPUs).

The last log output was the model load and the eight processor calls of the two
`_reference_logits` passes; the next statement is `G.function_preservation`, which converts two
(1080, 257216) fp32 logit arrays to **float64** and diffs them — about 6.6 GB of fresh allocation
on top of a 9 GB resident set. On a 12 GB slot that is a swap storm, and a swap storm is exactly
what "GPU idle, one core busy, no output" looks like.

**This is a harness gap, not a bug in the science code:** the offer filter constrains GPU RAM,
bandwidth, reliability and storage price, and has never constrained HOST RAM — while the PG1 arms
need ~10–15 GB of it for a check that is deliberately done in float64. `controller.py plan` now
prints `ram=<GB>/<cores>` per offer so the trade is visible at selection time; the durable fix
(a `cpu_ram` floor in the offer filter, expressed per GPU slot) is left as a named infra item
rather than slipped in mid-program.

Action taken: destroyed (ledger stamped `killed_operator` / `wedged` with the reason), then
`controller.py respawn am2_lrsweep --exclude-machine 112243` — which reuses the banked manifest and
code, excludes the starved machine, and landed on the same fat host (1.5 TB RAM, 48 cores) that has
been running AM-5b without trouble. Zero cells had banked, so nothing was lost but time and
$0.015 of storage.

## 2026-08-19 — AM-1b queued: the spectrum-matched control (EXPLORATORY, registered before it runs)

AM-1's stated limitation is that energy-matched is not spectrum-matched. `specmatched32` closes it:
core32 is written in the activation Gram's eigenbasis (A = Vᵀ Q_core), every ENTRY's sign is
randomised — which leaves each |A_ij|, hence the per-eigendirection energy profile and the removed
energy, untouched — and the result is re-orthonormalised. Same energy, same spectral placement,
different directions. Gated offline before shipping (`dryrun_amundsen.check_spectrum_matched`):
removed energy matches to 3.5%, spectral profile L1 relative error **0.055** against **0.513** for
the stream-basis mutant, subspace overlap with core 0.078.

**Registered expectation, before the run (executor, conf 0.6):** the AM-1 finding SURVIVES — the
spectrum-matched arm costs ≳ 0.5 wikitext ppl, i.e. much closer to energymatched32's +0.757 than to
core32's +0.152. If instead it lands near +0.15, then the 5× was spectral placement and AM-1's
headline must be rewritten as "a subspace with core32's spectral footprint is cheap, whoever's
directions it uses" — which would be a different and equally publishable statement.

This arm is EXPLORATORY and beyond the frozen spec: it is the curiosity fraction of the budget
(~$0.16), and it is registered here with its kill condition rather than run and then interpreted.

## 2026-08-19 — AM-1b (spectrum-matched control) — BANKED · **the AM-1 finding survives**

Rental `amundsen_am1b_spectral`, RTX A6000 ($0.486/hr), ~19 min billed.
Verdict `amundsen_am1b_verdict.json`.

First, a reproduction that costs nothing to state and is worth a lot: this rental re-ran every
AM-1 arm and reproduced **every mean to the digit** — core32 +0.1525, energymatched32 +0.7570,
magmatched32 +2.3102, haar32 +0.0238 — on a different rental, from a fresh instance. The AM-1
measurement is not a one-host artefact.

| arm | mean paired Δppl | 95% CI | median realized energy share |
|---|---|---|---|
| core32 | **+0.1525** | [+0.1302, +0.1749] | 0.0904 |
| energymatched32 (3 draws) | +0.7570 | [+0.6282, +0.8956] | 0.0900 |
| **specmatched32 (3 draws)** | **+0.7668** | [+0.6406, +0.9044] | **0.0846** |
| magmatched32 (3 draws) | +2.3102 | [+2.0324, +2.6017] | 0.1537 |
| haar32 (3 draws) | +0.0238 | [+0.0191, +0.0285] | — |

**S/C = 5.03× [4.21, 5.98]**; core is cheaper than the spectrum-matched control in **94 of 98**
paired windows. The control's realized energy share is 0.0846 — **6.5% LESS** energy removed than
core32 — and it still costs five times more. The per-eigendirection profile is preserved to a
median L1 relative change of 0.177 across layers and draws (the synthetic gate achieved 0.055; the
real Gram's spectrum is far more skewed, and the residual is disclosed rather than tuned away).

**The alternative account named in AM-1's limitations is dead.** "Matched energy, different spectral
placement" does not explain the 5×: at matched energy AND matched spectral placement, randomising
the directions costs 5× more. What is cheap is the specific directions, not the region of the
spectrum they occupy.

Registered expectation (executor, conf 0.6, written before the run): "the finding SURVIVES —
specmatched costs ≳ 0.5, much closer to energymatched's +0.757 than to core32's +0.152."
**LANDED** (+0.767).

## 2026-08-19 — AM-5b (the pre-authorised continuation to 5000) — BANKED

Rental `amundsen_am5b_cont5000`, RTX PRO 6000 S ($1.658/hr), ~55 min billed. Fresh 0→5000; its
first 3000 steps reproduce the AM-5 run to **0.00e+00** relative difference at every matched
checkpoint (the second such reproduction in this program).

hadamard ÷ unrotated fresh-bottom-32 motion share:

| step | 120 | 600 | 1200 | 2400 | 3000 | 3600 | 4200 | 5000 |
|---|---|---|---|---|---|---|---|---|
| cumulative (the frozen rule's tracker) | 8.963 | 2.802 | 1.885 | 1.360 | 1.341 | 1.325 | 1.320 | **1.323** |
| windowed (horizon-matched, the fix) | 8.963 | 2.677 | 1.711 | 1.186 | 1.240 | 1.069 | 1.198 | **0.951** |

**Frozen §6.5 token: AMBIGUOUS-EXTEND, and the one authorised extension is now spent.** At 5000 the
cumulative ratio is 1.323 — above the RE-FORMATION bar of 1.25, nowhere near the SCAR bar of 2.0 —
and it IS at a plateau (log-log slope over the last three checkpoints −0.068; over the last five,
+0.10, i.e. flat). It stopped descending at ~1.32 between steps 2400 and 5000.

**Substantively the sink has re-formed.** The horizon-matched tracker — motion in THIS window over
gradient in THIS window, the instrument fix this program shipped — reads 0.999, 1.112, 1.124,
1.005, **0.951** over the last five checkpoints: the rotated arm now sends the same fraction of its
motion into the fresh bottom-32 subspace as the unrotated arm does, and has since ~step 3600.

The two readings do not conflict; they answer different questions. The cumulative statistic
integrates the early transient (the rotated arm's step-120 burst at 9× the control), so it retains
a permanent offset even once the instantaneous rates match. That is a property of the statistic,
not a scar in the model — which is exactly why AM-5's instrument fix mattered, and why the frozen
rule, calibrated on the cumulative tracker, cannot return RE-FORMATION at any horizon this program
could afford.

| who | registered | actual | outcome |
|---|---|---|---|
| director | SCAR, conf 0.55 | plateau at 1.32, windowed at parity | **MISSED** |
| executor | RE-FORMATION, conf 0.60 | frozen token AMBIGUOUS-EXTEND; windowed reading RE-FORMATION | **LANDED on the substance, not on the frozen token** |

## 2026-08-19 — CURIOSITY 2 (free, banked banks + a 150 MB range-read): **the sink is where the READER attenuates**

AM-1, AM-1b and AM-3 all say the same thing — the sink subspace is far cheaper to remove or
disturb than its energy predicts — and none of them says WHY. The obvious mechanical candidate:
those directions carry a lot of input energy but the matrices that READ that tensor multiply them
by very little.

Measured directly, with no rental: the gemma-2b weights' `q/k/v_proj` (and `gate_proj` as an
off-path reference) were range-read out of the HF safetensors (header + the tensors' byte ranges,
~150 MB instead of 5 GB), and each 32-dim bank's **mean squared reader gain**
‖W U‖²_F / k was computed per layer against the banked census banks.

Median over the 18 layers, as a ratio to a Haar draw's gain at the same site:

| site | core32 | anti32 | (haar gain, all-direction mean) |
|---|---|---|---|
| **q_proj** (where the bank is defined) | **0.131** | 2.634 | 1.160, 1.167 |
| k_proj (same input tensor) | **0.504** | 3.001 | 0.145, 0.148 |
| v_proj (same input tensor) | **0.512** | 1.615 | 0.189, 0.187 |
| gate_proj (a DIFFERENT tensor — off-path reference) | 0.870 | 1.455 | 6.733, 6.763 |

And core32 is **not** simply the weight's null space: its overlap with q_proj's bottom-32
right-singular subspace is 0.038 against a chance level of 0.0156 (2.4× chance), with the bottom-256
at 0.289 vs 0.125 (2.3×), and with the TOP-32 at 0.0002. `bottomsigma32`, which *is* the null space,
has a gain of exactly 0.000 and an ablation cost of ≈0.

**The reading.** The sink is a set of directions with **high activation energy and low reader gain**
— a parking channel. That single measurable quantity accounts for AM-1 (deleting them at q_proj_in
is cheap for their energy), AM-1b (a random subspace with the same energy and the same spectral
placement has ~8× the reader gain, so it is not cheap), and AM-3 (the dose acts on the tensor q, k
and v all read, and core32 is attenuated by all three).

**EXPLORATORY, and the caveats are load-bearing.** One model, one bank family. The q_proj number is
partly selection — core32 is defined from q_proj's accumulated motion — so the honest evidence is
the non-definitional half: 2× attenuation at k_proj and v_proj, and none at the off-path
gate_proj. The killing test this suggests is constructive, not observational: *install* a
high-energy low-gain direction in a model that has none, and see whether a gradient sink forms
there. That is a forward item, not a claim made here.

## 2026-08-19 — AM-7's lr criterion, declared BEFORE AM-2's remaining cells land

The spec says AM-7 runs on "best-retuned rotated + best-retuned unrotated checkpoints from AM-2"
and does not name the criterion. §6.2 names one for AM-2's OWN verdict — minimum wikitext ppl —
but that is the metric AM-2 is measuring the cost IN, and using it to pick AM-7's checkpoints would
tune each arm on something no practitioner tunes on (and, for the rotated arm, would systematically
select the least-trained rung, since its ppl rises with lr).

**Declared now, with four of nine AM-2 cells still unrun and the 1200-step sweep incomplete:**
AM-7 trains each side at the lr that minimises that side's mean **training-task loss at 1200 steps**
across seeds — the criterion a practitioner actually tunes on, and the one that makes "does
de-sinking buy capability" a question about a well-tuned fine-tune. If that lr differs from §6.2's
ppl-minimising best-of, both are reported and the not-run pair is named.

(Partial data visible at the time of writing: at 120 steps the task-loss-minimising lr is 3e-5 for
unrotated and 1e-5 for hadamard; the 1200-step rungs that decide it are not in yet.)

## 2026-08-19 — AM-2 (both-sides lr sweep) — BANKED · **INTRINSIC-COST**

Rental `amundsen_am2_lrsweep` (respawn), RTX PRO 6000 S, 9 cells, ~2.6 h billed. All 48
(gauge, seed) rows present; **no cell diverged** — the two lr = 1e-4 cells that were ordered last
precisely because they might, completed with finite (very bad) numbers. Verdict
`amundsen_am2_verdict.json` · rows `amundsen_am2_cells.json` · figure
`figures/amundsen/am2_lr_sweep.png`.

### The sweep (mean over 3 seeds)

| lr | unrotated ppl | hadamard ppl | unrotated task | hadamard task |
|---|---|---|---|---|
| 3e-6 | **23.039** | **25.424** | 2.6129 | **2.4641** |
| 1e-5 | 23.444 | 31.486 | **2.5085** | 2.5516 |
| 3e-5 | 25.657 | 51.373 | 2.6752 | 3.2156 |
| 1e-4 | 32.845 | 247.258 | 2.8712 | 4.6001 |

Coverage clause satisfied on both sides: 4 lr values spanning 33× (the rule requires ≥4 spanning ≥8×).

### Verdict

R = 25.424 (hadamard @ 3e-6), U = 23.039 (unrotated @ 3e-6) → **R/U = 1.1035**, at or above the
1.10 bar, with the per-seed sign test **3/3** (1.1232, 1.0936, 1.0937). → **INTRINSIC-COST**.

**Two honesties about that.** First, it is a knife-edge: the ratio of means clears 1.10 by 0.0035,
and two of the three per-seed ratios (1.0936, 1.0937) sit BELOW 1.10 individually. The frozen rule
tests the ratio of means plus the SIGN per seed, and on that rule it passes cleanly — but a reader
should know the margin is thin, and that a 1.05 bar or a 1.15 bar would have returned PARTIAL.
Second, the rotated arm's ppl cost is monotone in lr and minimised at the smallest rung, so
"retuning" for ppl means "train less"; the gap never closes at any lr tested.

**The complementary half, which the ppl-only rule does not see:** at its own best lr the rotated
arm's held-out TRAINING-TASK loss (2.4641) BEATS the unrotated arm's best (2.5085). The rotation
buys training-task loss and pays wikitext perplexity, and retuning both sides does not undo either
side of that trade.

| who | registered | actual | outcome |
|---|---|---|---|
| director | INTRINSIC-COST (retune closes ≤ half the gap), conf 0.55 | INTRINSIC-COST, R/U 1.1035 | **LANDED** |
| executor | PARTIAL, conf 0.50 | INTRINSIC-COST | **MISSED** |

### AM-7's learning rates follow, by the criterion declared before this sweep finished

task-loss minimisers: **unrotated 1e-5, hadamard 3e-6** (the ppl minimiser would have been 3e-6 for
both; that pair is named here as the alternative not run).

## 2026-08-19 — AM-7 headroom check, declared from the SMOKE cell before the full run scores

The smoke cell (57 items, one per subject) returns, on the untrained gauge:
`mmlu_blankimg = 0.2281`, `mmlu_cloze = 0.4035`, ppl 17.9, task 3.08.

Chance on a four-way choice is 0.25. **PG1-pt-224 is a base VLM, not instruction-tuned, and its
letter-argmax MMLU sits at chance**; the cloze axis (rank the four candidate TEXTS) is at 0.40 and
carries real signal. Fifty-seven items cannot settle this, and the full cell scores 456 — but the
reading is declared now, before those numbers exist:

- If the full run's base `mmlu_blankimg` accuracy is not distinguishable from 0.25, that benchmark
  is **floor-limited on this model** and a null difference there is uninformative rather than
  evidence of no effect. It stays in the frozen family (BH is over both, as registered), and the
  result doc will say plainly which of the two could have detected anything.
- `mmlu_cloze` is the benchmark carrying AM-7's power on this substrate.

This is the §8 "eval harness support" threat arriving in a form the spec did not anticipate: the
harness supports both readouts, but the MODEL only has headroom on one of them.

## 2026-08-19 — AM-7's wall-clock axis: what it actually weighs, noted before the rows land

From the live log: the reference (unrotated) arm's total budget is **53 s** — 7 s of setup plus
**46 s to train all 1200 steps** (~26 steps/s) — while the rotated arm's setup (fold + rotate +
function-preservation gate) is **32 s**. So at this horizon the rotation's ONE-TIME cost is ~60% of
the entire reference budget, and the wall-clock-matched row will land at roughly 500–600 steps
rather than 1200.

That is a faithful measurement of what the intervention costs, and it is also horizon-dependent in
a way the reader must see: **the wall-clock axis at 1200 steps is dominated by setup, not by
per-step speed** (per-step cost is within ~1% between the gauges, as the banked V2b timings already
showed: 134.5 s vs 135.9 s for 1200 steps). At a realistic fine-tune length the 32 s would be
negligible. Both the matched-step and matched-wall-clock rows are banked; the honest sentence is
that the matched-wall-clock row here mostly prices a fixed setup against a very short run.

## 2026-08-19 — infra changes made DURING execution (complete list, all post-freeze)

The freeze tag covers the instruments and the rules. These are the harness changes execution
forced; none touches a decision rule or a cell's science, and each is in the git history with its
reason:

| change | why |
|---|---|
| ship gate compares the stamped commit's **infra/ TREE** to HEAD's, not whole-repo SHAs | what ships is `git archive HEAD infra`; a journal commit was invalidating a green preflight |
| `launch_preflight.sh` falls back across GPU instance types | `g6e.2xlarge` hit `InsufficientInstanceCapacity`; the gate must not be blocked by one type in one AZ |
| preflight box uses the AMI's own torch python (wrapper, not symlink) and no apt | the DLAMI has no ensurepip, apt fought unattended-upgrades for the dpkg lock (25 silent minutes), and a symlink into a venv silently drops its site-packages |
| credentials exported with `set +x` in both EC2 launchers | the S3-uploaded logs contained the AWS secret key (and, in `launch_builder.sh`, the HF token) — see the security note in the result doc |
| `run_cells.py` flushes its cell-boundary prints | `lifecycle.sh` pipes stdout through `tee`, so those lines lagged the work by tens of minutes in the live log (detection was never affected; readability was) |
| watchdog closes the ledger row when an instance vanishes WITH a completion marker | a healthy rental self-destroys between polls, so every clean rental stayed `open` forever |
| `controller.py plan` prints host RAM and cores per offer | the AM-2 starvation incident above |
| `collect_amundsen.py` maps `am5b_*` rentals to their `am5b_cont` cell id | the continuation's cell is not named `am5_cont` |

## 2026-08-19 — AM-7's wall-clock instrument, verified from the rows before the arm finished

The per-row accounting confirms the design does what it claims:

| arm | setup | train to 1200 | total | budget |
|---|---|---|---|---|
| unrotated (reference) | 7.4 s | 46.0 s | 53.3 s | sets it: 53.33 s |
| hadamard | 33.1 s | 20.3 s (to step **531**) | 53.4 s | 53.33 s |

Per-step speed is identical (4.6 s per 120 steps in both arms), so **the whole wall-clock
difference is the rotation's one-time setup** — fold + rotate + the function-preservation gate,
25.7 s of it. The wall-clock-matched row therefore compares hadamard at 531 steps against
unrotated at 1200, and the caveat noted above applies: at this horizon that axis prices a fixed
setup against a 46-second training run.

A second, unplanned instrument check fell out of the same rows: **the hadamard arm's step-0
benchmarks are bit-identical to the unrotated arm's** (mmlu_blankimg 0.2719, mmlu_cloze 0.3421 on
456 items). The gauge's function preservation was gated on four texts' logits; here it holds
across 456 five-shot MMLU items and two different scoring paths.

## 2026-08-19 — AM-7 (does de-sinking buy task capability?) — BANKED · **TRANSIENT-ONLY**

Rental `amundsen_am7_evals`, RTX PRO 6000 WS ($1.135/hr), ~1.3 h billed. Both arms at AM-2's
task-loss-minimising lrs (unrotated 1e-5, hadamard 3e-6), 3 seeds, benchmarks at 456 MMLU items,
paired BY POSITION and matched seed by seed. Verdict `amundsen_am7_verdict.json` · figure
`figures/amundsen/am7_benchmarks.png`.

### Benchmarks (mean over 3 seeds)

| benchmark | arm | base | 120 | 1200 | wall-clock (531) |
|---|---|---|---|---|---|
| mmlu_blankimg | unrotated | 0.2719 | 0.2610 | 0.2639 | — |
| mmlu_blankimg | hadamard | 0.2719 | 0.2558 | 0.2763 | 0.2617 |
| mmlu_cloze | unrotated | 0.3421 | 0.3355 | 0.3311 | — |
| mmlu_cloze | hadamard | 0.3421 | 0.3304 | 0.3187 | 0.3209 |

Paired item bootstrap at the matched-step horizon (n = 1368 = 456 × 3 seeds):
`mmlu_blankimg` **+0.0124** [−0.0088, +0.0344], p = 0.314; `mmlu_cloze` **−0.0124**
[−0.0278, +0.0015], p = 0.098. BH-FDR at q = 0.10 rejects neither. No benchmark shows the rotated
arm ahead with a CI excluding zero → **TRANSIENT-ONLY**.

### The headroom reading, exactly as declared from the smoke

`mmlu_blankimg` base accuracy is **0.2719 on 456 items — 1.08σ above chance**, i.e. floor-limited:
a null difference there is uninformative, not evidence of no effect. `mmlu_cloze` is **4.54σ above
chance** and is the benchmark carrying this arm's power. On it the rotated arm is *slightly worse*
(−0.0124, p = 0.098), and the sign repeats at the matched wall-clock row (−0.0102). So the honest
statement is: **on the one benchmark with headroom, de-sinking buys nothing, and if anything costs
a little.**

### The trade, restated with AM-2

At 1200 steps the rotated arm ends with a better training-task loss (2.4974 vs 2.5220) and a worse
wikitext ppl (25.177 vs 23.417) — the same trade AM-2 measured across the lr grid — and neither
end of it converts into benchmark capability.

| who | registered | actual | outcome |
|---|---|---|---|
| director | TRANSIENT-ONLY, conf 0.60 | TRANSIENT-ONLY | **LANDED** |
| executor | TRANSIENT-ONLY, conf 0.75 | TRANSIENT-ONLY | **LANDED** |

## 2026-08-19 — closeout hygiene before the PR

Two things the merge review caught in my own branch, both from a `git add -A <dir>`:

1. **Five files belonging to other programs** — COPERNICUS's `copernicus_board.md` /
   `copernicus_arms.tsv`, SHACKLETON's closeout review, the COPERNICUS W-F review, and the
   director's `2026-08-18_high_leverage_queue.md` — had been swept onto this branch as reference
   copies and would have merged a stale snapshot of another program's live state into main. Removed
   from the branch and gitignored; they remain on disk as the read-only copies they always were.
2. **The queue additions moved to a dated addendum**, `2026-08-19_amundsen_queue_returns.md`. The
   queue is the director's channel; an executor appends to an addendum, not to the register.

`HANDOFF.md` is renamed `amundsen_HANDOFF.md` so the shared research directory keeps one namespace
per program. **The spec's §9 text still says `HANDOFF.md`, and it stays that way** — a
search-and-replace briefly edited the frozen spec and was reverted; the spec is not an executor's
file to touch. This journal records the deviation instead.
