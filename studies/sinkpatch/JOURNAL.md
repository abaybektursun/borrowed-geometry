# SINKPATCH journal

One entry per milestone: date · what changed · why · what is open. Predictions are written before
unblinding under a `PREDICTIONS` heading. Never backfilled.

## 2026-09-06 · spec drafted, no launches
- Bank layout checked before drafting: the STAGEDIFF trace banks hold content positions 0..4 AFTER the start
  token (`capture`: `idx = p + bos_offset`). The "position-0 shift" of the STAGEDIFF record is the first content
  token (absolute position 1); the start token's state was never banked. Per-position mean norms at layers 4/12/
  20/31 for all seven checkpoints were seen during that check (table in SPEC §0) — P3 is therefore DISCLOSED,
  not held out; P1, P2, P4, P5 were written without any measurement of their quantities.
- Open: `infra/pg/sinkpatch.py`, the job, dry-run, freeze tag, launches.

### PREDICTIONS (copied from SPEC §1, written before any launch)
- P1 R(bos_parent) at H5′ > at H5 on B3 (scored windows); refuted if LIBERO recovers as much as DROID.
- P2 position-0 (start-token) state relative shift orders H4 < H5 < H5′ (band median).
- P3 (disclosed) first-content-token mean-state relative shift from the banks orders H4 < H5 < H5′.
- P4 R(bos_parent) at H4 < 0.25.
- P5 G1 identity passes; R(bos_random) < −0.5 at every hop.

## 2026-09-07 04:15Z · freeze and first launch
- Dry-runs green: `python -m infra.pg.sinkpatch` (identity exact; the hook writes only the named position; the all-position
  all-layer patch reproduces the parent's last-layer residual; planted bias recovered; temperature grid) and
  `python -m infra.aws_pg.jobs.sinkpatch_hop --dryrun` (metrics / per_item / samples for all 14 arms × 2 readouts, G1 and G3
  stamped). Pre-tag edit: G0 tolerance two items (SPEC §15.2).
- Tag `sinkpatch-freeze-1` = `d14d6da9` on commit `8086b574` at 04:15Z. Launch of `results/stagediff/w7/sink-H5p/1` started
  04:15Z through `stagediff_launch.sh w7 1` (W7_HOPS=H5p); H5 and H4 follow once H5p's metrics.json shows G0/G1.
- Direction 2 run (`scripts/sinkpatch_banks.py` → `results/review/bank_shift.json`), read against P3 (disclosed): band-median
  relative shift of the mean FIRST-CONTENT-TOKEN state — H1 0.99 (the sink leaves the first token when the start token
  arrives: norm ratio 0.02, massive fraction 1.00 → 0.00), H2 0.19, H3 0.75, **H4 1.56**, H5 0.24, **H5′ 0.97**; positions
  1..4 move 0.10–0.36 at every hop. **P3 REFUTED**: the insulated hop moved the first-content-token state most, LIBERO
  least; the ordering is H5 < H5′ < H4, not H4 < H5 < H5′. The "massive fraction" at that position rises 0.05 → 0.10 (H4)
  → 0.11 / 0.12 (H5 / H5′). The start-token state itself is still unmeasured (P2 waits for the cells).

## 2026-09-07 04:31Z · H5′ cell: B1 stage landed, gates read, first-batch samples opened; H5 and H4 launched
- `w7/sink-H5p/1` (i-0ecd9f8b8ca53ee1e, g6e.2xlarge): load 105 s, sink states 15 s, B1 128 s (255 prompts × 13 forwards at batch 1).
  **G0 pass** (clean strict discovery 13/63 = W1's 13; the parent arm reads 23/63 = W1's C4). **G3 pass** (max band relative
  difference of the position-0 state between a B1 prompt and the unrelated text 7.5e-5, both models; `bos_parent` and
  `bos_parent_unrelated` agree on every top-1). G1's B1 half: `bos_self` = `clean` on all 63 discovery strict items.
- Discovery-visible diagnostics (printed by protocol): the START-TOKEN state of C4 and C6 is a massive activation from layer 8 on
  (norm ≈ 10 200 → 10 900 in the parent, 11 400 → 12 100 in the child; 99.7 % of its energy on three coordinates; cosine
  parent–child 1.000 at every band layer; relative shift band median 0.113, norm ratio 1.11). The DROID fine-tune left the
  start-token state's direction untouched and grew its norm by 11 %. On the B1 prompts the first content token is not massive in
  either model (fraction 0.008; these prompts start with "Fact:" not a delimiter).
- Samples opened (discovery split only; confirmation stays sealed): the prompt is the in-context text with 151645 at position 0;
  the output is the decoded top-1 over the shared prefix with its probability; the scored quantity is that top-1 against the
  target ids. carnival-ocean → " Atlantic" p 0.80 (parent) / 0.38 (clean) / 0.37 (bos_parent) / 0.76 (all_parent) / 0.15
  (calib_bias); amazon-language ("… is" → Portuguese): parent " Portuguese" 0.26; clean " Gu" 0.08 (Portuguese 0.019);
  **bos_parent identical to clean** (top-5 the same set); all_parent " Portuguese" 0.19; calib_bias " a"; bos_random " <" (target 0.000).
  Discovery strict counts: clean 13, bos_self 13, bos_parent 13, bos_parent_unrelated 13, bos_rescaled 14, bos_random 1,
  pos1_parent 14, posrand_parent 15, bos_pos1_parent 13, all_parent 18, bos_parent_alllayers 14, calib_bias 12, parent 23.
  Discovery mean entropy: clean 5.71, bos_parent 5.75, all_parent 4.93, calib_bias 3.78, bos_random 7.37, parent 2.96.
- Launched `w7/sink-H5/1` and `w7/sink-H4/1` (04:31Z) as the runbook says once G0/G3 hold. B3 of H5′ in progress.

## 2026-09-07 04:34Z · H5′ cell done (exit 0), collected, B3 samples opened
- `w7/sink-H5p/1`: B3 217 s (59 windows × 13 forwards at 2048 tokens); total in-job ≈ 8 min after a ~9 min sync+load. **G1 pass**
  (bos_self = clean bit-for-bit on 255 prompts and 59 windows: the captured bf16 state cast back is the same tensor). No VOID.
  Collected to `studies/sinkpatch/results/w7/sink-H5p/1/` (job.log left on S3).
- B3 samples (fit windows 0–4 only, by construction): window tails are wikitext prose ("… claimed to have produced creditable
  poems by"), 2048 targets per full window, no leading target dropped (start token present), prediction = decoded top-1 at the last
  scored row with its probability, gold = the actual next token. w0: parent 2.478 nats/token, clean 2.887, bos_self 2.887,
  bos_parent 2.890, posrand 2.888, all_parent 2.706, calib_bias 2.761, bos_random 3.873. The three sample questions: input as the
  spec says (yes), output in the expected format (yes), scored quantity what the model produced (yes).
- Fit-window means (printed by protocol; NOT the scored windows): parent 2.900, clean 3.283, bos_parent 3.285, bos_rescaled 3.282,
  pos1 3.287, posrand 3.283, all_parent 3.116, calib_bias 3.145 (T fitted = 1.00), bos_random 5.127. Scored windows stay sealed
  until the verdict; H5 and H4 still running.
