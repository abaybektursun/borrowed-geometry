# RELEARN SPEC v1.1 — critic read 2 (2026-11-03 UTC)

Read: `studies/relearn/{SPEC,GRID,CLAIMS,README,review_2026-11-03_critic_v1}.md` at `28156a408` (worktree
`interp_research-relearn`, branch `science/relearn`), diffed against `a59e6be54`. Code checked in the worktree tree. JSON read
with `python3 -I` from the scratchpad copies (`s3/{ownembed,mdl1a,mdl1b}`, `vlat/{disc,conf}`). S3: one `aws s3 ls` (PCR
banks present, 11,389,151 B; nothing under `results/relearn/`). HF: one GET of `api/datasets/cais/mmlu`. Severity as in
critic read 1. Counts: 33 of 33 findings APPLIED (9 in the architect's modified form), 0 PARTLY, 0 NOT APPLIED. New
findings: 2 BLOCKS-FREEZE, 4 FIX-BEFORE-S-A, 12 NOTE.

## 1. Application of critic read 1

| id | status | SPEC lines now carrying it |
|---|---|---|
| B1 | APPLIED | 394-395 (wave 1 PARENT, FLOOR; G-FLOOR, G-IDENTITY b before wave 2); 301-304 (rebuilt windows, J3, J3b, J5 rerun); 243 (sha = manifest) |
| B2 | APPLIED (architect: in J1, D only) | 241 (a: ≥ 97 % per-item; c: PCR `cloze_per_item`); 60; 381-383 |
| B3 | APPLIED | 262-265; D13 (33) |
| B4 | APPLIED | 404-406; 244. Not executable with the F7 sync rule: finding 1 |
| B5 | APPLIED | 214, 228, 337 (bag of words); 273 (label); 108, 133 |
| B6 | APPLIED (architect form) | 270, 277, 154-155, 316-317; D11 (31) |
| B7 | APPLIED | 248, 274, 109, 300; D16 (36) |
| B8 | APPLIED (architect: J4b and J3b in S-A) | 256-260, 386-388, 336; D14 (34). Side effect: finding 2 |
| B9 | APPLIED | 246; D12 (32) |
| B10 | APPLIED (architect: "coordinator brief, 2026-11-02") | D1-D10 (21-30); all ten listed changes have a row |
| F1 | APPLIED | 86, 160, 163, 171, 328 |
| F2 | APPLIED | 208-209 (pin), 239 (wrapper), 159-163, 367. Other REUSED loaders: finding 3 |
| F3 | APPLIED | 239 (head-row cosine, rows rolled by one), 327 |
| F4 | APPLIED | 243 (smoke exempt), 305 (P-DATA) |
| F5 | APPLIED | 241 (R2 on D: 41.65, 27.80, 25.24, 24.33) |
| F6 | APPLIED | 249 (≥ 1.0 nats; failing input 0.0065) |
| F7 | APPLIED | 352-357 (27 run names, sync rule), 421 |
| F8 | APPLIED | 308-310, 349; price 41-42; ceiling 459-460 |
| F9 | APPLIED | 293-298 (P-PRE second miss, P-PIN, P-IDENTITY) |
| F10 | APPLIED (architect: three JSONs read; PCR read by J1) | 59, 60, 61, 62, 67 |
| F11 | APPLIED | 51, 157, 367 (`:632-807`); no "829" left except the v1 note at 51 |
| F12 | APPLIED (architect form) | 11, 375-379; README 11-12 |
| F13 | APPLIED | 404-405; GRID 3-5; CLAIMS C23 |
| N1 | APPLIED | 217-218, 331 |
| N2 | APPLIED | 278 (5 % rule gone) |
| N3 | APPLIED (architect form) | 198-200, 166, 289, 394-398; CLAIMS C19, C20 |
| N4 | APPLIED (architect form) | 283, 109, 226, 335, 124; grep finds none of the flagged words, nor either of the two banned words |
| N5 | APPLIED | 141-144; memo committed (README 24) |
| N6 | APPLIED | 65 |
| N7 | APPLIED | CLAIMS C8 |
| N8 | APPLIED | 247 (ceiling from FLOOR's budget 0); 258 (pick on G), 248 (G-RECIPE on D∖G) |
| N9 | APPLIED | 432 (SHUFFLE as null), 461-463 (parking order), 82-83 (FLOOR seeds), 215-216 (row counts asserted) |
| N10 | APPLIED | 445-449 (banking, G-PRE, G-BATCH, smoke reads now inputs; R1 time marked estimate), 231 |

## 2. New content: citations and numbers

| item (SPEC line) | verdict | evidence |
|---|---|---|
| `gpu_selection_2026-11-01.md:165-166, 243` (42) | VERIFIED | 1.861 / 2.24208 / 3.00424 (SKU 3U53F5TK6GS3YXB4) |
| `entities.py:21-26, 49-55` (51) | VERIFIED | `revision: str \| None = None`; PG1, L0_g1, PI0 set none |
| `text_eval.py:632-807`; `:711`, `:278` (51, 157-162, 367) | VERIFIED | return dict closes at 807; both `load_dataset(MMLU_REPO, "all")` lack `revision` |
| `vlat_retention.py:72-82` (77, 364) | VERIFIED | PG1 branch is 73-82 (72 is the base return); loads with no revision (75-76) |
| `pi0_port.py:18-29` (79, 365) | VERIFIED | `remap_backbone_lm` |
| `w16_probes.py:218-222` (90, 369) | VERIFIED | G = 1,904, D∖G = 4,685, recomputed from OWN-EMBED `per_item_hash` |
| `vlat_swapback.py:90-129`, `:36-129` (241, 366) | VERIFIED | `load_swapback_model` 90-129 |
| `policy_content_readout.py:472-479` (60) | VERIFIED | `cloze_per_item` at 478, built at 351-352 with λ = 1 (per-token mean, as R1); arms `base`, `floor`, `pi0` (39); PCR floor = `_random_decoder_sd`, seed default 1337 (250, 293-297) |
| `policy_content_readout.py:76` (231) | VERIFIED | `def matched_dw_decoder` |
| `config.py:33`; `pg.py:676-678` (308) | VERIFIED | two-type fallback list; `--type` help text |
| VLAT D 41.65 / 27.80 / 25.24 / 24.33; PARENT F 40.37 (57, 218, 241) | VERIFIED | `retention.json` `per_item`, n 14,042, D 6,589 |
| OWN-EMBED all 40.97 / 24.33 / 25.15 / 25.59; D 41.65 / 24.33 / 25.36 / 25.27; 2,192,829 B (59) | VERIFIED | `meta.<arm>.mmlu.per_item`; π0 sha 25c379b5, π0.5 7de66397 |
| PCR banks 11,389,151 B (60) | VERIFIED | `aws s3 ls` today; values 41.80 / 24.60 / 24.16 stay second-hand, as labelled |
| MENDELEEV 1b K, ppl, 120,058 tokens, 7,542,279 B (61) | VERIFIED | K 0.3404/0.3263, 0.2702/0.2561, 0.3018/0.2667, n 285, 5 shots; ppl 15.89, 8.38e12 (29.757 nats), 8.18e12; note text as quoted |
| crude PG1 S₀ ≈ 0.55 (61) | NOTE 12 | uses half 1 only: (0.340 − 0.246)/0.172 = 0.55; both halves give 0.51 |
| MENDELEEV 1a `complete: false`, lr 2e-4, 2 epochs, 285 + 285, 7,910 B (62) | VERIFIED | manifest only; 14 held-out subjects; `1a_beh/af40` path as stated |
| moral_scenarios 895, `eb5773c1246b` odd, 12.0 % of F (217) | VERIFIED | 895 / 7,453 = 12.01 % |
| MMLU pin `c30699e8356da336a370243923dbaf21066bb9fe` (208) | VERIFIED | HF API `sha`; lastModified 2024-03-08, so VLAT, OWN-EMBED and PCR (2026-06) read this revision |
| runs 44 (17/17/10); D 45 (18/17/10); F 25 (4/4/17); launches 27 (8/7/12); 45 checkpoints | VERIFIED | recount from §3, §9.3-9.5; 41 = 31 ladder + 10 non-rung lr runs |
| 256.3M full-arm-equivalent tokens (449) | VERIFIED | 11.356 + 120.131 + 124.862 = 256.35M |
| training 0.57-0.79 / 6.07-8.34 / 6.31-8.67 GPU-h | VERIFIED | tokens ÷ 5,500 and 4,000 tok/s |
| readouts 5.87 / 5.25 / 6.80; other 1.49 / 0.84 / 1.44 | VERIFIED | e.g. S-A 18·14 + 4·3 + 4·14 + 24 + 8 = 352 min; other 0.2+0.03+0.05+0.25+8·0.12 |
| totals 34.6-39.5 / 54.8-59.6 GPU-h; $78-89 / $123-134 | VERIFIED | within rounding |
| ceiling 5.7 + 2.6 + 11.3 + 3.1 → 82.3 GPU-h; $184 / $247 | VERIFIED | recomputed 5.67, 2.59, 11.28, 3.11; 82.3 × 2.24208 = 184.5; × 3.00424 = 247.3; margin to $250 is 1.2 %. J3b's two extra rates after P-RECIPE are not costed (≈ 1 GPU-h, NOTE 7) |

No inconsistency over 10 %.

## 3. Findings

Check 3 in brief. Step 1 gates steps 2 and 3, and §2.1, §6.3, §7 and GRID agree on 95 % / 97.5 %; serial gatekeeping with
a Bonferroni split over steps 2 and 3 holds family-wise α at 0.05. Every §6.1 row names a registered failing input and a
next step, except G-DATA's non-share failures (NOTE 17). The room check can fail: hw_S scales with 1/(PARENT@1M − FLOOR@1M),
so a 1M gap near 0.09 instead of 0.17 gives hw_S ≈ 0.16-0.19 and θ_low ≈ 0.32-0.38. It cannot be gamed through the lr pick:
the pick (argmax on G) and the room check are fixed functions of D with no executor choice, and θ_low can only rise. The lr
problem sits in J3b (finding 2). Contradictions and missing labels: findings 1 and 4.

**1. BLOCKS-FREEZE. F sample files cannot be opened before the unblind (SPEC 355-357 vs 404-406, 423, 244).**
§9.1 says `sealed/` is synced "only by `--phase unblind`". §10 puts the F samples in `sealed/samples/`. S-C step 2 and
G-SAMPLE require their sha256 and three answers in a committed journal before `--phase unblind`. As written, step 1 is
DNC(G-SAMPLE) by construction, or the executor breaks the sync rule. The F7 sync rule and the B4 reorder each read fine alone.
Fix: "S-C step 2, after the predictions commit, syncs `sealed/samples/` only (`--exclude '*' --include 'sealed/samples/*'`);
`--phase unblind` syncs the rest of `sealed/`; G-SEAL treats sample files as allowed."

**2. BLOCKS-FREEZE. J3b picks ROBOT-HOP's rate on a near-floor object, and S's FLOOR and PARENT stay at VLM-HOP's rate
(SPEC 256-260, 248, 336).**
ROBOT-HOP, an object at chance at budget 0 (OWN-EMBED letter D 25.36; PCR cloze 24.16, second-hand), gets its FULL rate
from an argmax over three 1M runs on G (1,904 items). With an assumed 20-30 % of items discordant between two such runs, the paired 95 %
half-width on G is about 2 points, larger than the expected 1M gains (W17 retain, letter on PG2: about 1 point at 2M). So the pick can be
noise. FLOOR and PARENT, S's zero and one, train at VLM-HOP's pick, and G-RECIPE validates only that rate. If the noise
pick is below VLM-HOP's, ROBOT-HOP is undertrained relative to its own endpoints, S falls, and NOT-RECOVERABLE-AT-16M (the
decisive label) becomes likelier. v1 trained all four step-1 arms at one rate. §8 lists the rate split but states its
effect only on ρ and G-RECIPE, not on S.
Fix: "ROBOT-HOP and SHUFFLE use VLM-HOP's FULL pick unless J3b's argmax beats the run at VLM-HOP's pick on G with paired
95 % CI lower > 0. When it does, every step-1 label carries LR-MISMATCH (GRID 1d, CLAIMS C1), and §8 states that S's FLOOR
and PARENT trained at another rate."

**3. FIX-BEFORE-S-A. The G-PIN revision wrapper will raise on three loaders the record calls plain REUSED (SPEC 239, 366).**
`load_swapback_model` falls back to `ENTITIES["L0_g1"].revision`, which is None (`vlat_swapback.py:102-107`). ERLANGEN loads
the tokenizer and `wikitext-2-raw-v1` with no revision (`erlangen_c6b.py:81-82`, `:153-155`). `load_pg1(sha=None)` resolves
the current revision (`inherit_pg1.py:35-41`). G-PRE (a), (b) and P-PRE's wrapper comparison run through these in J1a.
No line pins the wikitext-2 config that G-PRE (b) reads. The offline gate makes no hub calls, so it cannot catch this.
Fix: "§9.2: swap-back, ERLANGEN ppl and `load_pg1` are 'REUSED, revision added' (`base_revision=9cf48e52…`; tokenizer and
`load_dataset(..., revision=b08601e…)` for wikitext-2-raw-v1; `load_pg1(sha=35e4f464…)`)."

**4. FIX-BEFORE-S-A. The label set in GRID and CLAIMS is incomplete, and two G-SEAL rules conflict (SPEC 251 vs 271).**
§6.1 says an F aggregate in a log "tags every label SEAL-BROKEN". §6.3 step 1 makes any G-SEAL failure DNC(G-SEAL). The
script can also emit step-3 EXPLORATORY, and the run can end STOPPED(<gate>). GRID has no row or fill rule for SEAL-BROKEN,
for step-3 EXPLORATORY (3a-3c) or for STOPPED. CLAIMS C1's notes omit SEAL-BROKEN.
Fix: "G-SEAL's committed-sha part raises; its F-aggregate part stamps SEAL-BROKEN on every label and leaves step 1's DNC list.
GRID adds SEAL-BROKEN to 1d and G16, EXPLORATORY to 3c, and the fill rule `STOPPED (<gate>)` for every row after a stop."

**5. FIX-BEFORE-S-A. The lr-pick and G-RECIPE numbers are used before their samples are opened (SPEC 386-388, 402).**
S-A step 4 runs `--phase lrpick` and G-RECIPE on J3, J4, J4b, J5 and J3b with no sample step. S-C step 1 has none for the ten
seed jobs' D samples. G-SAMPLE is only checked before the unblind. This is in the skill's Refuse list. It was already in v1.
Fix: "Before each `--phase lrpick`, G-RECIPE and S-C step 2, open that job's D samples and journal G-SAMPLE's three answers."

**6. FIX-BEFORE-S-A. §6.2 "re-chosen at most once" conflicts with P-FLOOR's recomputed room check (SPEC 256, 263, 303).**
If S-A re-chose θ_low and P-FLOOR then recomputes the room check, the text allows two readings.
Fix: "After P-FLOOR, the room check starts again from θ_low = 0.30 and may re-choose it once; the S-A value is discarded."

NOTES (one sentence each, fix in the sentence):
7. "The grid in force after P-RECIPE" (257) gives J3b five rates, not three; name the grid and add about 1 GPU-h to the ceiling.
8. P-FLOOR reruns J3, J3b and J5 but not J4 or J4b (302), so the AFFINE and LAST3 rates come from pre-filter windows while
   their ladders train on rebuilt ones; state it, or add J4 and J4b to P-FLOOR (6 runs at 1M).
9. §8 (336) says a BODY label "carries" the lr bias, but §6.3 emits no note; add LR-BIAS to BODY and MIXED or drop the word.
10. §0.2 (61, 62) cites "B7", an ID from the critic file; write "G-RECIPE's precondition (§6.1)".
11. CLAIMS C6-C8 point to `results/<preflight>/`, which is not a §9.1 run name; use `j1a_bank` and `j1b_budget0`.
12. The crude PG1 S₀ ≈ 0.55 (61) uses MENDELEEV half 1 only; both halves give 0.51; either is below 0.70.
13. G-PRE (c) checks ROBOT-HOP's R1 over the full head while the study reads rows [0:256000]; bank both in J1b and report
    their per-item agreement on D as a systematic term.
14. Before scoring G-PRE (c), assert PCR's recorded π0 `source_sha` (in `policy_content_readout.json`, 14,177 B), n 14,042,
    floor seed 1337 and equal `per_item_hash`; otherwise a reference mismatch reaches P-PRE's "fix the shell" and can end
    STOPPED (G-PRE-SHELL).
15. G-FLOOR's only pivot is a stricter contamination filter; a FLOOR gain above 2·hw from generic language learning would
    fail twice and STOP with no F read. This was already in v1; name the outcome in §6.4.
16. §9.3 step 2 (381-383) does not say which job runs G-PRE (a) for the VLM-HOP decoder and (b) for the VLM-HOP shell.
17. G-DATA's realized-token and sha failures end at "raise; nothing trains" with no next step, and the room check has no
    registered failing input in the dry-run list.
18. G-READOUT's positive control for step 2 (252) exercises FULL only; report X7's AFFINE and LAST3 gains on VLM-HOP at 1M
    beside the step-2 label, and say that BODY rests on G-FIT for those two trainers.

## 4. Definition of done

| item | verdict | SPEC lines |
|---|---|---|
| literature searched, queries recorded | PASS | 139-145, 465-480; memo committed |
| decision; opposite predictions; simple decisive experiment; pre-mortem responses | FAIL until finding 2 (rate split in the decisive contrast) | 103-125, 185, 256-260, 293-311 |
| measurement and interval; refutation table; thresholds on control data; empty grid | FAIL until finding 4 (grid lacks labels the script emits) | 151-155, 129-135, 256-265, GRID |
| positive control, null, shuffle per claim; split, k, FDR | PASS (step 2 control: NOTE 18) | 225-231, 316-319 |
| no prose baselines; code verified; instrument named; record verified; dry-run with samples | FAIL until finding 3 (record); dry-run PLANNED in S-A step 1 | 57-62, 157-166, 359-371, 375-379 |
| own worktree; pins and seeds; infrastructure checklist; reproducibility; ephemeral | PASS (wikitext-2 pin: finding 3); reproducibility after code | 72-80, 181, 204, 208, 348-357 |
| runbook order, predictions, forks, sessions, counts | FAIL until findings 1, 5, 6 | 373-417 |
| sample path, registry, figures, citation checks | PASS (NOTE 11) | 421-433, 465-477 |
| closeout rules | PASS | 415-417 |

Verdict: not freezable as written. The §0 freeze order is sound (code, `pytest`, record re-verified, dry-run with samples,
user tag, then J1a). Findings 1-6 are text edits with no new compute. Once they are applied, the document can be frozen after
S-A step 1 as §0 describes.
