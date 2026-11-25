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
  (the norm jumps from ≈ 90 at layer 5 to ≈ 10 200 at layer 6 and stays there: ≈ 10 900 in the parent, 12 100 in the child at the band; 99.7 % of its energy on three coordinates; cosine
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

## 2026-09-07 04:48Z · H5 and H4 cells done (exit 0), collected, samples opened; G3 FAILS at H5
- `w7/sink-H5/1` (i-0bb062f9581f5c8f0): load 52 s, B1 132 s, B3 216 s. **G0 pass** (14/63 = W1), **G1 pass** (identity exact),
  **G3 FAIL**: the LIBERO child's position-0 state differs between the B1 prompt and the unrelated text by a relative 1.18 % at
  layers 6–19 (band max 1.18e-2 > 0.01; the parent C4 reads 1e-4 at the same layers, as do C4/C6 in the other cells; layers 0–5
  read 2e-3 to 5e-3 in every model, bf16 kernel noise at small norms). Pre-specified response (SPEC §6 G3, §14.4): H_sink at H5
  is read from `bos_parent_unrelated`, the `bos_parent` reading printed beside it. Discovery counts of the two arms are equal (14/14).
- `w7/sink-H4/1` (i-056fd7fb4e6688062): load 55 s, B1 125 s, B3 213 s. G0 pass (23/63 = W1), G1 pass, G3 pass (8e-5).
- Start-token state (discovery-visible): H5 relative shift 0.054 (norm ratio 1.05, cosine 0.9999); H4 0.034 (1.03, 1.0000);
  H5′ 0.113 (1.11, 1.000). The start token's direction is unchanged by every hop; only its norm grows.
- Samples opened for both cells (discovery items; fit windows): inputs carry 151645 at position 0, outputs are decoded top-1
  tokens with probabilities, the scored quantity is top-1 vs target / per-token NLL vs the window's own next tokens. H5
  carnival-ocean: parent " Atlantic" 0.80; clean "?\n" 0.05 (Atlantic 0.037); bos_parent and bos_parent_unrelated the same;
  all_parent " Atlantic" 0.47; posrand_parent " Atlantic" 0.043 (a marginal flip); bos_random " fit". H4 etym-frigg: parent "5"
  0.27, clean "7" 0.27 (5 at 0.238), bos_parent "7", all_parent "5" 0.30. B3 w0 (H5): parent 2.478, clean 2.722, bos_parent
  2.723, all_parent 2.562, calib 2.735; (H4): parent 2.361, clean 2.478, bos_parent 2.477, all_parent 2.438.
- G5 satisfied for H5p, H5, H4. Discovery B1 strict counts: H5 clean 14, bos_parent 14, posrand 17, all_parent 18, calib 15,
  parent 23; H4 clean 23, bos_parent 23, posrand 23, all_parent 28, calib 24, parent 28. Fit-window NLL: H5 clean 3.156,
  bos_parent 3.156, all_parent 2.994, calib 3.160, parent 2.900; H4 clean 2.900, bos_parent 2.900, all_parent 2.870, calib_temp 2.860, parent 2.763.
- Verdict runs once now (`scripts/sinkpatch_verdict.py`, all three cells, `--g5-journaled H5p,H5,H4`).

## 2026-09-07 05:00Z · checkers
- CK-1 PASS (`checks/reports/w7_CK-1.md`). CK-6 FLAG (`w7_CK-6.md`): 33/10 710 B1 records tie at equal probability between the
  argmax and the first top-k entry; two discovery records (H5′, parens-sub-div, pos1_parent / bos_pos1_parent) have the target
  inside the tie and count as wrong. Verified at the artifacts; no confirmation record affected; rule stated in SPEC §15.6.
  CK-7 pending.
- CK-7 FLAG (`w7_CK-7.md`), five prose-vs-artifact slips, all verified and corrected in S1/CLAIMS (05:05Z). Correction to the
  04:48Z entry above: the LIBERO child's position-0 state is prompt-dependent above the 0.01 threshold at layers 6–33 (1.18 % at
  6–15, 1.12 % at 16–33), not "6–19" — the earlier line printed only the first eight band layers. Compute from `heartbeat.jsonl`
  spans: 15.5 + 13.8 + 13.6 min ≈ 0.72 instance-hours; in-job `timing_s` sums 7.8 / 6.8 / 6.7 min.
