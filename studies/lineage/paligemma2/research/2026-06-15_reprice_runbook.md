# REPRICE — runbook (ordered launch recipe + pre-freeze checklist)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Companion to `2026-06-15_reprice_prereg.md` (corrected) and `2026-06-15_reprice_journal.md`.
Engineering is **complete and validated** (see journal "Gates"); what remains is freeze
decisions + the billable GPU launches below. Worktree `../ntm-frozen-gemma-reprice`.

## What was built this pass (file map)

| File | Role | NEW/REUSED |
|---|---|---|
| `infra/pg/text_eval.py::mmlu_cloze` (+ `_q_block_cloze`, `_score_cloze_window`) | content axis (the only NEW measurement) | **NEW** |
| `infra/pg/reprice_stats.py` | degenerate filter, length-norm, `C_x`, `J`, paired bootstrap | **NEW** |
| `infra/pg/w16_probes.py::reinit_lm_layer_` | lobotomy positive control | **NEW** |
| `infra/pg/tests/test_reprice.py` | weight-free dry-run gate (20 tests) | **NEW** |
| `infra/aws_pg/jobs/reprice_preflight.py` | fail-fast GPU gate (+ CPU offline gate 0) | **NEW** |
| `infra/aws_pg/jobs/reprice_cell.py` | one {decoder,arm,rank,n,seed,split} cell, co-measures MCQ+cloze | **NEW** |
| `infra/aws_pg/jobs/reprice_unblind.py` | §8 grid + §3 verdict from banked cells (CPU) | **NEW** |
| `relearn.py` (train/ladder/adapter/dedup), `diff_harvest.build_before_after`, `mmlu_blankimg` | reused verbatim | REUSED |

Subject = `pg_after` (released PaliGemma2, deleted-MMLU). Ceiling = `pg_before` (full
PaliGemma2, LM decoder reset to base Gemma-2-2b; blank-image capable). Floor = random decoder.

## Pre-freeze checklist (lock BEFORE the sealed confirmation half)

- [ ] **Ratify the ladder correction (R1):** primary spine **r=512 × n∈{1000,4000,16000}**;
      secondary probe r=64@16k. (The DRAFT's r∈{2,8,32} could not define `C_MCQ` — see prereg
      §2 correction + journal R1.) This changes compute vs the DRAFT — user sign-off needed.
- [ ] **τ** (recovery threshold) and the **length-norm λ** frozen on the **discovery** half only.
- [ ] **Verdict rules** (§3) frozen: H_know ratio≤1.5 ∧ J−null lo>0; H_head ratio≥3 ∨ cloze
      plateau, ∧ J−null hi≤0. (Already encoded in `reprice_unblind._verdict`.)
- [ ] **Recompute baselines at preflight** (not from prose); record the code SHA in the result.
- [ ] Re-verify the reuse ledger at the freeze SHA (instruments verified @ `3ba3998`).
- [ ] Tag the frozen prereg; predictions logged in the journal before unblind.

## Ordered launch recipe (all GPU on AWS `pg`; no Modal — no credits)

`pg run` auto-appends `--out`; pass everything else via `--args`. Self-terminating, zero idle.

**0. Offline gate (CPU, cheap, before any GPU)** — degenerate-filter size + [:64] collision
audit + boundary invariant on the real tokenizer + dataset:
```
pg run infra.aws_pg.jobs.reprice_preflight --args "--offline-only" \
    --no-weights --type r7i.2xlarge
```

**1. Freeze** (after offline gate is green): recompute `docs/BASELINES.md` provenance, lock
τ/λ/rules on discovery, tag the prereg.

**2. GPU preflight (fail-fast)** — pairing + ceiling/subject baselines + cloze dynamic-range
(lobotomy) + trainer smoke. Smoke first, then full:
```
pg run infra.aws_pg.jobs.reprice_preflight --args "--smoke"   --type p5.4xlarge   # wiring
pg run infra.aws_pg.jobs.reprice_preflight --args ""          --type p5.4xlarge   # banks baselines
```
HALT the program if `PREFLIGHT_OK=false`. The full run banks `preflight.json` →
`baselines_blankimg.ceiling_per_item` (consumed by unblind).

**3. Controls + ladder cells** (`pg map` fans out one instance per arg-string). Cap arm +
null (n=0) + shuffle floor, on the confirmation split:
```
pg map infra.aws_pg.jobs.reprice_cell --type p5.4xlarge --over '[
  "--decoder pg --arm cap --rank 512 --n 0     --seed 1337 --eval-split confirmation --lr 5e-6 --epochs 1 --batch 8 --warmup 0.03",
  "--decoder pg --arm cap --rank 512 --n 1000  --seed 1337 --eval-split confirmation --lr 5e-6 --epochs 1 --batch 8 --warmup 0.03",
  "--decoder pg --arm cap --rank 512 --n 4000  --seed 1337 --eval-split confirmation --lr 5e-6 --epochs 1 --batch 8 --warmup 0.03",
  "--decoder pg --arm cap --rank 512 --n 16000 --seed 1337 --eval-split confirmation --lr 5e-6 --epochs 1 --batch 8 --warmup 0.03",
  "--decoder pg --arm shuffled --rank 512 --n 16000 --seed 1337 --eval-split confirmation --lr 5e-6 --epochs 1 --batch 8 --warmup 0.03",
  "--decoder pg --arm cap --rank 64  --n 16000 --seed 1337 --eval-split confirmation --lr 5e-6 --epochs 1 --batch 8 --warmup 0.03"
]'
```
(Add `--decoder random` rows for the matched-random-decoder floor if the §5 capacity-noise
band is wanted beyond the n=0 untrained-adapter null. Replicate seeds {1337,1338,1339} as the
recipe budget allows — see prereg §6.)

**4. Unblind (CPU, once)** — fill the §8 grid + emit the verdict:
```
pg collect <cells-s3-prefix> ./cells          # pull banked cell_*.json + preflight.json
python -m infra.aws_pg.jobs.reprice_unblind --cells ./cells --baselines ./cells/preflight.json \
    --tau <frozen-τ> --split confirmation --out ./reprice_out
```
Critic-before-belief on the result; regenerate figures after any post-critic verdict change.

## Cost-axis note

Cloze is the cost driver (4 continuations/item, per-item forward). Every cell already restricts
the eval to the split via `item_filter`; keep n_per_subject=0 (full split) for decision cells,
n_per_subject=2 only for smoke. Expect ≈ low-tens GPU-h total (prereg §9).
