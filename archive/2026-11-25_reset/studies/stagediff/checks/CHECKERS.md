# Checker subagents — non-blocking, read-only, limited scope

Purpose: catch the common interpretability-research defects while the executor keeps moving. Checkers
never block a wave. They report; the executor reads at the next gate. A FLAG on a load-bearing readout
is journaled and takes the spec's §14 response.

## Protocol

- **Spawn.** The executor spawns the checkers listed for a spawn point in one message, in parallel,
  with `subagent_type: Explore` (read-only tools; no Edit/Write). Each brief is copied verbatim from
  this file plus the concrete paths for the wave. Checkers get their own scratch directory under
  `/private/tmp/...` and never write into the worktree.
- **Scope.** Each checker has exactly the checks listed under it. It reads only the paths it is given.
  It does not re-run models, launch jobs, or read `research-evaluation/`, `studies/lineage/`,
  `archive/`, or `mats-application/`.
- **Report** (≤ 12 lines, plain text, saved by the executor to `checks/reports/<wave>_<checker>.md`):
  ```
  CHECKER: CK-n <name>   WAVE: <wave>   VERDICT: PASS | FLAG | VOID(cannot check)
  EVIDENCE: <path>:<line or key> — one line each, max 5
  FLAG DETAIL: <one sentence: what is wrong, why it matters>
  FIX: <one sentence>
  ```
  No prose beyond that. No suggestions outside scope.
- **Timing.** Each checker is time-boxed by its own reading; if a check cannot be done from the given
  artifacts it reports VOID with the missing path, never a guess.
- **Independence.** Checkers do not see each other's reports. The executor never edits a report.

## Spawn points and roster

| spawn point | checkers |
|---|---|
| after Phase 2 dry-runs, before freeze | CK-1, CK-2, CK-3, CK-9, CK-10 |
| after W0 smoke + preflight | CK-1, CK-3, CK-6, CK-8 |
| after W1 first batch, and again at the W1 gate | CK-2, CK-4, CK-5, CK-6, CK-7, CK-8 |
| after W2 | CK-3, CK-5, CK-6, CK-8 |
| after W3, before unblinding | CK-4, CK-5, CK-6, CK-7, CK-10 |
| after W4 and after every figure regeneration | CK-7, CK-11 |
| after a post-unblind review re-render (added 2026-09-05) | CK-7, CK-12 — once on the interim render, once on the final |

## Briefs

### CK-1 Forward-condition parity
Inputs: `infra/pg/stagediff_models.py`, `infra/pg/matrix_forward.py`, `out/samples/*.jsonl` of the cell.
Checks: (1) every sample's tokenized prompt begins with the same BOS presence across checkpoints;
(2) padding side is left and `position_ids` are content-relative in the call kwargs; (3) logits sliced
to ids < 151,936 before argmax; (4) dtype of the model is bf16 and the residual arithmetic in the lens
path is fp32; (5) `logits_to_keep=1` for next-token readouts. Report the first violation.

### CK-2 Tokenizer and target surfaces
Inputs: `stagediff_items.py`, one `out/samples/B1-beh__clean.jsonl`, tokenizer files of two checkpoints.
Checks: (1) `shared_prefix` = 151,936 for every pair; (2) each `target` and `intermediate` has both
surfaces (" X", "X") tokenized and the first-token ids recorded; (3) no intermediate is scored on a set
where it is multi-token in both surfaces without being marked; (4) prompt `rstrip(" ")` applied; (5)
poetry/typo/association excluded from B1-beh and included in B1-int.

### CK-3 Lens fit sanity
Inputs: `out/metrics.json` of a fit cell, `out/lens.pt` header, `out/manifest.json`.
Checks: (1) `n_prompts`, `seq_len`, `skip_first=16`, target layer, corpus sha256 logged; (2) no NaN/Inf
in any `J_ℓ`; (3) late-layer `mean(diag(J_ℓ))` within 0.5–1.5 for the last three layers; (4) the
unembed used is `lm_head(ln_f(·))` of the same checkpoint; (5) fit-corpus sequences are disjoint from
the trace corpus by split name.

### CK-4 Leakage and blinding
Inputs: `stagediff_items.py`, corpus manifests, `JOURNAL.md`, spec §6.
Checks: (1) no lens-eval prompt appears as a substring of any fit or trace sequence (report the
count checked); (2) discovery and confirmation item hashes are disjoint and 50/50 per set; (3) the
journal contains a `PREDICTIONS` entry positioned before any W3 result entry; (4) no threshold in §6
changed after W1 without a labelled amendment.

### CK-5 Control power
Inputs: `out/controls.json`, `out/metrics.json` of the cell, spec §5–§6.
Checks: (1) each pass condition in §5 has a computed value; (2) the kill condition of §6.1 has room to
fire (floor < τ_phen and CI width < 2·τ_phen); (3) random-difference vectors are norm-matched to δ̄
(ratio within 0.9–1.1); (4) positive controls fired before any child readout is compared; (5) VOID
stamps present where a control is missing.

### CK-6 Samples
Inputs: every `out/samples/*.jsonl` of the wave.
Checks, per readout × arm: (1) at least one `correct=true` and one `correct=false` line; (2) the prompt
field equals the spec's prompt construction for that item; (3) the top-1 token and its probability are
present and the probability is in (0, 1]; (4) for intervention arms, the same item hash appears in the
clean arm; (5) for I3, one sample per (item, α). Report PENDING readouts by name.

### CK-7 Numbers versus artifacts
Inputs: `JOURNAL.md`, `results/*.md`, `registry.json`, the `metrics.json` files.
Checks: every number quoted in prose resolves to a `metrics.json` key or registry row with matching
value to the printed precision. List the first five mismatches with both values.

### CK-8 Compute and liveness
Inputs: `pg ps`, `pg audit`, the wave's prefixes, `heartbeat.jsonl`, `out/metrics.json`.
Checks: (1) every running instance has a reaper; (2) no instance idle > 15 min after `STATUS`; (3)
every prefix is fresh (used by exactly one attempt); (4) budget-min set on every run; (5)
`metrics.json` belongs to this attempt's prefix, not a reused one.

### CK-9 Literature and novelty (once, before freeze)
Inputs: spec §13, the field-term query list.
Checks: run each listed query; for any paper whose title or abstract matches the primary claim (layer
or component localization of language loss after robot or VLA fine-tuning; J-lens on a VLM), report
id, one-line overlap, and whether it changes §1. Do not read beyond abstracts unless a match is close.

### CK-10 Statistics
Inputs: `scripts/stagediff_verdict.py`, `infra/pg/stagediff_*.py` bootstrap code.
Checks: (1) bootstrap resamples items, not positions, and pairs across arms by item hash; (2) 2000
resamples, percentile 2.5/97.5; (3) BH implemented as in `w5_verdict._bh_fdr` at q = 0.10 over exactly
six tests; (4) Wilson interval for rates; (5) no number computed on the confirmation half before the
`PREDICTIONS` entry.

### CK-11 Write-up against the criteria
Inputs: the closeout draft, spec §1 and §11, `CLAIMS.md`.
Checks: (1) every Result sentence maps to a grid row; (2) each of Nanda's nine questions has an
artifact behind its answer; (3) every citation has a `CLAIMS.md` check line; (4) the executive summary
is ≤ 600 words and contains F1–F6 references and randomly drawn samples; (5) no sentence claims more
than its interval supports. Report the first five violations.

### CK-12 Gate room (added 2026-09-05 after the reviews)
Inputs: `results/verdict/verdict.json` (`floors`, `hops`, `pairs.*.carry_gate_room`, `pairs.*.ROT.floor`, `flags`), `SPEC.md` §6.
Checks: for every gate the verdict reads (phenomenon Δ-clause and BH, carry clause per arm, J-lens informativeness,
TRACE relevance vs null, I3 positive control, ROT), state the floor, the ceiling, the achievable range of the statistic,
and whether the observed value could have fallen on either side of the threshold. A gate whose threshold lies outside
the achievable range, or inside the statistic's own noise (bootstrap seed, draw count), is a FLAG naming the label it
produced. Confirm that every such label is printed as UNDECIDED or VOID in `results/RESULTS.md` and
`results/EXECUTIVE_SUMMARY.md`, never as a finding.
