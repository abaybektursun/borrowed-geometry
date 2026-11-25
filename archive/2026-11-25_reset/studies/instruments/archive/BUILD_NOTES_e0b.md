# BUILD_NOTES_e0b (builder-E0b, branch research/inst-e0b, 2026-11-03)

## What was built
- `scripts/build_items_e0b.py` → `inputs/e0b_items.json` (sha256 d754977169f5…; every input's sha256 inside). Group i: SPEC3 Stage 1's 30 same-token sets (keys kind `same_token`), passages parsed from SPEC3's request file; the rebuilt user text is byte-identical to SPEC3's, and all 30 sets' passages equal their corpus re-render at 64/16. All 30 are deep band (SPEC3's primary poles; terciles 10/10/10); 3 of 30 are single-document. Group ii: from E0's 1,127 real sets, the most frequent (marked-token string, document) pair with ≥ 6 passages, rank order, cap 12; 87 candidates (67 low, 20 deep) on 52 low and 18 deep poles; drawn with seed 2, one per pole: **15 low + 15 deep** (11 lowlayer, 19 w4); passages per set 6:8, 7:6, 8:5, 9:2, 10:1, 11:2, 12:6.
- `scripts/judge_items_e0b.py` → `results/e0b/explain/requests/inst0b-retest.jsonl` (60 requests), `results/e0b/keys/inst0b-retest.jsonl`, `results/e0b/manifest.json`. Ids `judge:inst0b:NNNNNN` by a numpy default_rng(2) permutation. Group i requests equal SPEC3's (id aside: role, model, temperature, max_tokens, system, user, schema). Model, temperature and effort come from `infra/pg/settings/anthropic_sonnet55_high.json` and are asserted equal to E0's manifest.
- Cost line: `input 79,405 tokens (1323 mean, 2362 max per request, 2.54 chars/token); output 190 expected / 3000 high per request; $0.14 expected, $0.98 high, $2.48 if every reply used max_tokens 8000`. Calibration: billed / estimated input 1.132 (SPEC3), 1.137 (E0); billed output 130 and 148 per request.
- `scripts/verdict_e0b.py` → `verdict_e0b.json`, `samples/e0b.jsonl`. Exits: 0 read, 5 incomplete bank, 1 failing input that does not fail, 3 known number off. `scripts/dryrun_fabricate_e0b.py` writes answers under `dryrun/` only, model `dryrun-fabricated`.

## Dry run, printed lines verbatim (results/e0b/dryrun/; AGAINST lines omitted except the decline)
```
KNOWN SPEC3 Stage 1's labels on the 30 group i sets: 27 of 30 coherent (want 27 of 30) -> reproduces
constructed:  AGAINST group ii judge:inst0b:000000 low L02N5785- w4:L02N5785-:c2 tokens ['VR'] docs 1: declined | dry run, fabricated decline
RULE (i) SPEC3 same-token sets: 30 of 30 coherent (declined 0; line 25; predicted 26 [23, 29] of 30) -> reader stable
RULE (ii) same-token same-document sets: 29 of 30 coherent, share 0.967 (declined 1; low 14/15, deep 15/15; line 0.85; predicted 0.93 [0.83, 1.00]) -> construction adopted
E3 READER STAGE: proceeds; positive control: same token, same document                                  exit 0
--failing-input permuted:
RULE (i) SPEC3 same-token sets: 13 of 30 coherent (declined 0; line 25; predicted 26 [23, 29] of 30) -> reader drifted; E3's reader stage cancelled
RULE (ii) same-token same-document sets: 11 of 30 coherent, share 0.367 (declined 1; low 5/15, deep 6/15; line 0.85; predicted 0.93 [0.83, 1.00]) -> E3's reader stage cancelled
ROOM CHECK labels permuted within this batch only: rule (i) 30 of 30 -> reader stable; rule (ii) 0.967 -> construction adopted
FAILING_INPUT permuted: both rules failed, as they must                                                  exit 0
boundary_pass (5 + 3 mixed, 1 decline): RULE (i) 25 of 30 -> reader stable; RULE (ii) 26 of 30, share 0.867 -> construction adopted   exit 0
boundary_fail (6 + 4 mixed, 1 decline): RULE (i) 24 of 30 -> reader drifted; RULE (ii) 25 of 30, share 0.833 -> E3's reader stage cancelled   exit 0
BANK_INCOMPLETE: 1 of 60 items neither answered nor declined in .../dryrun/incomplete/explain/responses, e.g. ['judge:inst0b:000059']   exit 5
```
Exits 1 and 3 have code paths but no input was built that fires them.

## Deviations from the spec
1. Failing input: every set in this batch is constructed coherent, so permuting this batch's labels alone cannot fail (room check above: 30/30, 0.967). The failing input permutes this batch's labels together with E0's 1,186 collected labels (judge_verdict.permuted, seed 0) and reads this batch's ids.
2. A decline counts as not coherent in rule (i) as well as rule (ii). Reported beside the rules, deciding nothing: SPEC3's own labels on group i (27/30, the known number) and per-set retest agreement.
3. Group ii was not filtered against E0's controls: 4 of 30 sets equal E0 same-token controls (E0 labelled all 5 single-document controls coherent). 2 poles appear in both groups.

## Open questions
1. Overlapping windows: in 24 of 30 group ii sets two marked tokens are closer than 81 tokens (minimum gap 3, median about 38), so passages share text. `w4:L04N3542-:c1` (`.dot`) holds two identical passages (code repeated in one document). A set may read coherent on near-duplicate text rather than on role. Requiring gap ≥ 81 (greedy) leaves 33 low and 12 deep candidate poles, short of 15 deep. Not applied; the coordinator decides before the freeze.
2. Group i is all deep band; rule (i) says nothing about the reader on low-band sets.
