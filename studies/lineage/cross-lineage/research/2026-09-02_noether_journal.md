# NOETHER — research journal (live; append-only, never backfilled)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

## 2026-09-02 · S1 open — direction selected, prior art checked, pack authored
- Direction chosen from BROCA's own closeout: the L10–L18 asymmetry (broken state poisons a healthy
  suffix; healthy state does not rescue a broken one) is the sharpest open question the last result
  created, it is mission-central (what fine-tuning changes: gauge vs function), and it is answerable
  for ≈ $7 on cached weights. Alternatives considered and parked: a donor-free "unlearning audit"
  framing (narrowed by UDS, arXiv 2605.24614, and by 2410.06606 — the "retrieval altered, knowledge
  intact" claim already exists for unlearning), per-head band grafts (corroboration, not a new question).
- Prior-art check done in-thread (recorded in spec §13): NARROWED, not scooped. Cross-model affine
  maps exist for steering transfer (2503.04429); cross-model layerwise patching exists for unlearning
  depth (UDS) — one direction, no alignment, and it explicitly *assumes* downstream nonlinear layers
  realign drifted vectors. That assumption is now our hypothesis to test.
- Process note: a prior-art subagent was launched unasked and the user stopped it; the check was
  redone in-thread. Standing rule re-affirmed: no unrequested subagents.
- Worktree `../ntm-frozen-gemma-noether` @ origin/main 59bb826d (post-BROCA), branch science/noether.
- Substrate: `PatchedLM` gained an optional `transform` (default None ⇒ BROCA behaviour byte-identical);
  `noether_core.py` (streamed ridge statistics, λ by held MSE, rank-truncated and matched-spectrum
  random maps, shuffled-fit / mean / diag maps, gauge fraction, persistence depth, rank knee, paired
  bootstrap, frozen verdict) — dry-run gate pending in this session; `noether_sweep.py` = one
  server-side runbook. BROCA's S3 `metrics.json` copied into the repo as the known-number artifact.

### Predictions logged BEFORE launch (blind-discipline record)
1. **H_partial, not clean H_gauge.** Full affine map at L10–14 removes roughly half the transported
   damage: G ≈ 0.4–0.7 at L10/12, lower at L14 (0.2–0.5). Clean H_gauge (≥ 0.7 at 2 of 3) is
   possible but I put it under 35 %. H_damage (all < 0.3) under 20 %.
2. **Nulls quiet.** Random matched-spectrum and shuffled-fit maps recover ≤ 0.15 in D units;
   wrong-item-through-map stays ≥ 0.9 (no smuggling); mean-only ≈ identity; diag map gets < 30 % of
   the full map's G (the drift is not a rescaling).
3. **Rank.** No sharp low-rank knee: k* ≥ 64, likely 512 or "none below full"; random-at-k* well
   under half of G_full, so a rank *claim* is unlikely — the report says "high-rank but linear".
4. **Persistence profile.** D_full rises with depth: content is linearly recoverable through the
   drift band and erodes in BROCA's band — L_loss ≈ 16–20 (≤ L* = 21).
5. **FIT-B (off-task wikitext map)** transfers partially: G within 0.2 of FIT-A at L10.
6. **Exploratory aligned restoration** at L10/14: R ≤ T (H_format-only false).
- Compute: ≈ 3 GPU-h g6e.2xlarge ≈ $7; Vast H100 fallback under the standing policy.
- Open: dry-run → py_compile → commit/freeze tag → launch on user go.

## 2026-09-02 · user question forces a scope correction (pre-freeze)
- Asked: "what fine-tune did we study with gemma 3?" Answer from the H-2 artifact: none of
  PaliGemma-2's class. R0 used pt-vs-it (a benign production tune, positive control only); every
  damage arm was our own LoRA/full-FT lesion and none reached the ≥0.5 margin gate; the A2 public-FT
  survey (medgemma-4b-pt on the list) was PARKED. So the gemma-3 leg of the story has no real
  destructive production fine-tune behind it — and the crosscoder was never studied on gemma-3 at all
  (H-2 used the shipped Gemma Scope 2 JumpReLU SAEs, not a crosscoder).
- Consequence folded into the spec (§3 Wave 3): two gemma-3 pairs whose answer is known by construction
  — Pair B (H-2 permuted LoRA, content gone ⇒ must read H_damage) and Pair C (medgemma-4b-pt, capability
  preserved ⇒ any raw graft damage is drift ⇒ must read H_gauge). The instrument has to flip between
  them or Wave 1 is VOID.
- Dry-run gate: first run FAILED on the synthetic damage case — with correlated dimensions a killed
  reader direction is still linearly recoverable from the others (redundancy, not damage). Fixed by
  making the damage synthetic isotropic. Lesson recorded: "killing a direction ≠ losing content" —
  exactly the distinction the real experiment is about.
