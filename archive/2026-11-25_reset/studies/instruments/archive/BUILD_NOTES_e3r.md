# BUILD_NOTES_e3r (builder-E3r, branch research/inst-e3r, 2026-11-03)

## What was built
- `scripts/build_items_e3r.py` → `inputs/e3r_items.json` (sha256 41790201f0e8…), `inputs/manifest_e3r_dc55672e92ce.json`. 351 included poles (2 excluded: C has one cluster). **738 driver sets** (V masked, clusters ≥ 6 contexts): **273 low (124 poles), 465 deep (227 poles)**; 462 capped at 12; 434 coincide with a C cluster (Jaccard ≥ 0.5; 410 of them with a labelled clusterer set); **92 have read passages identical to a clusterer set's** (sent anyway: an identity pair against the bank's label). Distinct marked-token strings in the read set: 1: 42, 2-3: 98, 4+: 598. 1,160 clusterer sets labelled from the banks (1,010 E0, 150 SPEC3 J), not sent; every pole has sets of both kinds (124 low, 227 deep).
- Controls (seed 3): 30 same_doc (15 low, 15 deep; E0b group ii's rule on the driver sets; 65 candidates on 36 low and 21 deep poles), 30 mixed (15 + 15; E0's construction on the driver sets).
- `scripts/judge_items_e3r.py` → `results/e3r/explain/requests/inst3r-coherence.jsonl` (798 requests), `results/e3r/keys/inst3r-coherence.jsonl`, `results/e3r/manifest.json`. Ids `judge:inst3r:NNNNNN` by default_rng(3); model, temperature, effort from `infra/pg/settings/anthropic_sonnet55_high.json`, asserted equal to E0's manifest with E0's question, system, format line, schema and max_tokens; 8,536 marked tokens equal the items' strings.
- Cost line: `input 1,302,345 tokens (1632 mean, 2433 max per request, 2.54 chars/token); output 190 expected / 3000 high per request; $2.06 expected, $13.27 high, $33.22 if every reply used max_tokens 8000`. Billed / estimated input 1.132 (SPEC3), 1.137 (E0), 1.167 (E0b); at 1.14 × input and E0's billed 148 output tokens per request, about $2.1 ($2.2 at 190).
- `scripts/verdict_e3r.py` (exits 0 / 4 / 5 / 1 / 3), `scripts/dryrun_fabricate_e3r.py` (writes under `dryrun/` only, model `dryrun-fabricated`), `scripts/figures_e3r.py` → `results/e3/figures/fig_e3_panel_c.{png,svg}` after the real run (dry-run figures in `results/e3r/dryrun/figures`, `failing_figures`).

## Dry run, printed lines verbatim (results/e3r/dryrun/)
```
KNOWN E0's gate recounted from E0's bank: {'same_token': [20, 30], 'mixed': [28, 30]} (want {'same_token': [20, 30], 'mixed': [28, 30]}) -> reproduces
delta +0.30: DRYRUN_FABRICATED ... planted R3 difference (mean over 351 poles of q - c) +0.272
GATE coh same_doc: 29 of 30 labelled coherent (0.967, declined 1) -> pass
GATE coh mixed: 30 of 30 labelled mixed (1.000, declined 0) -> pass
RULE R3: driver - clusterer coherent share +0.249 [+0.216, +0.283] over 351 poles (driver 0.612, clusterer 0.363; median +0.250; lines +-0.1) -> driver sets more readable; by band low +0.247 [+0.195, +0.298] over 124; deep +0.250 [+0.207, +0.296] over 227   exit 0
--failing-input permuted: GATE coh same_doc: 14 of 30 labelled coherent (0.467, declined 1) -> FAIL; GATE coh mixed: 15 of 30 labelled mixed (0.500, declined 0) -> FAIL
ROOM CHECK labels permuted within this batch only: same_doc 0.600, mixed 0.333 -> fail
FAILING_INPUT permuted: gate coh failed, as it must; R3 cancelled   exit 4
planted_zero (planted +0.000): RULE R3 -0.016 [-0.045, +0.015] -> not separated   exit 0
planted_minus (planted -0.200): RULE R3 -0.218 [-0.244, -0.192] -> driver sets less readable   exit 0
BANK_INCOMPLETE: 1 of 798 items neither answered nor declined in .../dryrun/incomplete/explain/responses, e.g. ['judge:inst3r:000797']   exit 5
```
Exits 3 and 1 were fired once in scratch by patching the known number (21 of 30) and the permutation (identity); not banked.

## Choices and deviations
1. R3 reads the mean over poles of the paired difference (amendments 2 and 25: a pole's share is a small fraction); the median is reported beside it.
2. The known number also recounts Result 19 from SPEC3's bank (verdict_e0.known_number), because 150 clusterer labels are SPEC3 J labels.
3. Failing input permutes this batch's labels with E0's 1,186, as E0b. Here the within-batch permutation alone already fails (room check).
4. same_doc preference for poles outside E0b's group ii: only 6 deep candidate poles qualify, so 9 deep controls reuse E0b poles, and 8 of those are the same passages E0b sent (E0b read all 15 deep coherent). 24 of 30 have two marked tokens closer than 81 tokens (shared text), as in E0b.

## Open questions
1. The clusterer side comes from E0's batch, whose own gate failed under the old control (E0b later showed the reader stable), and from SPEC3's batch: two other reader passes. The 92 identity pairs measure the cross-batch label drift; a drift near R3's ±0.10 would make R3 unreadable. No rule is attached to it.
2. §5.5's shares (driver 0.25, clusterer 0.18) predate E0 and are in the job unit; E0 put the deep set-unit share at 0.27. A fresh R3 prediction before unblinding is the coordinator's call.
3. `scripts/verdict_e3_r3.py` (the E3 stub, exit 5 / NotImplementedError) is left unchanged; `verdict_e3r.py` replaces it in function.
