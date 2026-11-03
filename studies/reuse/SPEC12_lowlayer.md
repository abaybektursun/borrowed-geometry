# SPEC12 LOWLAYER: do first-layer neurons take on a second cluster as an event? A new low-layer harvest, read with SPEC8's instrument

Status: draft, 2026-11-03 05:10 CST (11:10Z), coordinator (Fable 5.1); to be frozen in two steps before the data: the harvest stage and the capture job (tag `reuse-freeze-12a`) before the launch, the items builder and the verdict (tag `reuse-freeze-12b`) before any case is dated or any rule read. Parents: `SPEC8_birthobject.md` (the instrument, the rules' forms, the strata finding), `results/REVIEW_birthobject.md` F3, `results/birthobject/read/READ_birthobject.md` §4 (the exploratory low-layer stratum and its within-stratum null), `NEXT.md` item 8, the ALREADY-CLEAN harvest (`../../../interp_research-drafts/studies/already-clean/SPEC_D1.md`; code in `../../../interp_research-neurons-harvest/infra/pg/neurons_harvest.py` and `../../../interp_research-neurons-explain/infra/pg/neurons_explain.py`, `neurons_verdict.py`). Queue: `SPEC4_birth.md` row 8.

## 0. What is known

SPEC8 read the birth-as-event question on a third case set (127 cases on 65 neurons) and took the drift branch: the threshold-free break of log J/O* lands within one grid step of UNITE's birth in 0.307 [0.225, 0.395] of cases against a shuffled-dates 95th percentile of 0.283 (not separated); the gain of J/O* into the birth over the case's own gain elsewhere is 1.05 [0.98, 1.27]. The set's two strata are nested: all 59 cases at layers 4 to 30 share a document between J and O*, all 51 separate-document cases are at layers 0 to 3, and the first two sets (SPEC5's 240 cases, layers 4 to 31, separate documents) had no low-layer case. Exploratory, on the 68 low-layer cases (28 neurons): the break lands at the birth in 0.456 [0.333, 0.612] against the stratum's own shuffled null's 95th percentile 0.353 (not separated; the stratum's births are late, 41 of 68 at T_12 or T_13); the gain over elsewhere is 1.14 [0.90, 1.69] under SPEC8's rule and 1.46 [1.05, 2.40] under a stricter entering rule; a calendar-matched null does not tell the stratum from the deeper one (0.59 against 0.56); the per-context jump locking is larger (0.27 against 0.11) and the seed-free E2 difference is positive (0.099 [0.041, 0.161] against −0.011). The harvest holds no further low-layer job with six contexts a side. So the question is open and cannot be read from existing items.

The harvest's contexts and percentiles are banked for every neuron: the ALREADY-CLEAN grid (`../../../interp_research-neurons-harvest/bank/neurons/w3/grid/{1,1b}/out/t<T>_step<S>/`) holds, at each of the 16 checkpoints, the top-50 corpus positions per pole with their activations (`topk/layer_<L>.npz`: tok, a, g, u, shape [11008, 2, 50]) and the per-pole statistics (`stats/layer_<L>.npz`: q999 as the upper edge of the log10|a| histogram bin holding the 99.9th percentile among same-sign tokens over the 20M-token corpus, max_abs, density). What exists only for the 640 harvested poles is `poles/exemplar_a.npz`: the activation at the T_15 top-50 positions at every checkpoint, which UNITE's dating rule reads. A new pole needs that capture at T_0 to T_14 (at T_15 it equals `topk.a`), and its contexts clustered by the W4 clusterer. Checkpoints: T_0 step 0, T_1 1,000, T_2 2,000, T_3 3,000, T_4 5,000, T_5 8,000, T_6 12,000, T_7 20,000, T_8 35,000, T_9 60,000, T_10 100,000, T_11 180,000, T_12 320,000, T_13 560,000, T_14 1,000,000, T_15 1,413,814 (branch `stage1-step<S>` of `allenai/Olmo-3-1025-7B`).

## 1. Question, decision, hypotheses

Question: when a neuron in layers 0 to 3 of Olmo-3-7B takes on a second cluster of contexts (UNITE's birth), does the new cluster's rise against the older cluster lock to the birth checkpoint, as an event, where deeper neurons' clusters drift? Decision: if the low-layer birth is an event, SPEC8's drift conclusion is scoped to layers 4 and up and the acquisition of token-level jobs becomes a successor program's object (a discrete acquisition at a datable step, with the per-context locking as its signature); if not, the drift conclusion covers all layers and the exploratory low-layer lead was the late-birth artifact its within-stratum null suggested.

| hypothesis | prediction on the new low-layer set | refuted by |
|---|---|---|
| H_token-event: the low-layer birth is a locked event | E1's interval above the within-set shuffled null's 95th percentile and the gain into the birth over elsewhere with its interval above 1 | E1's interval at or below the null's 95th percentile, or the gain's interval containing or below 1 |
| H_context-event: the low-layer contexts of J jump together more than the same pole's mixed contexts (a context-level signature without a locked ratio break) | E2's seed-free difference with its interval above 0 while E1 or the gain fails | E2's interval containing or below 0 |
| H_same: low-layer births read as deeper births do (drift) | E1 not above its null, the gain containing 1, E2 at 0 | any of E1, the gain or E2 firing |
| H_artifact: the exploratory lead came from the late births and the nested document factor | with separate documents and a within-set null, E1 and the gain read as H_same | E1 and the gain firing on the new set |

E1 decides between H_token-event and the rest; the gain confirms it; E2 separates H_context-event from H_same. The deeper comparison is SPEC5's 240 cases (layers 4 to 31, separate documents, the same instrument: E1 0.275 [0.197, 0.353] and 0.341 [0.236, 0.444] against shuffled 95th percentiles 0.268 and 0.330; gain over elsewhere 0.97 on the fresh set), reported beside the new set, no rule.

## 2. The measurement

**Harvest stage (new poles).** Draw 64 neurons of layers 0 to 3, 16 per layer, with `numpy.random.default_rng(12)` over the layer's 11,008 neurons, excluding the 40 neurons the ALREADY-CLEAN draw already placed there (37 of S, 3 of S_gate; `../../../interp_research-neurons-explain/bank/w1/o7_split/split.json`, `.../bank/w3/o7/draw/draw.json`) and excluding any neuron RARE by the harvest's W1 rule on the banked T_15 stats (the rule as `neurons_verdict.py` applies it, cited in the items file); both poles of each neuron: 128 poles. Contexts: each pole's banked T_15 top-50 positions (`topk/layer_<L>.npz → tok[n, sign]`), the 50 positions with their a, g, u at T_15. Clustering: the W4 clusterer unchanged (prompt v2, `neurons_prompts/clusterer.md`, sha256 `5d8b55ca…`; model `claude-sonnet-5-5`; two samples per pole, the same seed rule; each answer a partition of ranks 0 to 49; the double-negative echo rule), the requests prepared by `neurons_explain.py prepare-clusters` and answered through the manual backend by Sonnet subagents (the W4 route of 2026-10-21, $0 API), collected by `collect-clusters` with its validity checks and re-asks; the clusterer's answers banked as `clusters.jsonl` with `calls.jsonl`. Dating: UNITE's rule on the captured exemplar activations: a cluster is present at t when the median over its exemplars of max(sign · a_t, 0) is at least q999_t of the pole and above 0; birth = the first t present at t and t + 1 (T_15 alone counts); late_primary as `neurons_verdict.py` (birth after the pole's earliest birth, not T_1, the raw reading agreeing, more than half the exemplars in one cluster of sample 1, t_before = birth − 1). Jobs: UNITE's rule (`build_items.py`: late_primary, |J| ≥ 3, O* = the largest clean older cluster, clean = not echo, present at t_before, at least 3 contexts, no marked-token id shared with J; primary = birth ≤ T_13). Cases: REUSE's filters, |J| ≥ 6, |O*| ≥ 6, no shared marked token, and the document filter, J and O* from separate documents (document ids from the corpus's `doc_offsets.npy`), J and O* capped at 12 by rank. The harvest's own documents, code and seeds are cited in the items file with sha256.

**The capture (one 16-load pipeline, the forward stopped after layer 3).** Per load t, for every new pole and every one of its 50 positions: (i) the harvest's forward condition, bfloat16, the 2,048-token window the position sits in (windows at multiples of 2,048 corpus tokens, BOS first, as `neurons_harvest.py`), a at the position in float32 from the hook on the MLP activation: the exemplar activation that UNITE's dating rule reads (at T_15 it must equal the banked `topk.a`); (ii) SPEC8's instrument, `unite_route.capture` with the 256-token window ending at the position, BOS first, g and u fp32, a_P = sign · silu(g) · u in float64, as `reuse_dating --stage dating` captures J and O* and `--stage scale` captures the 50 scale contexts (here the same 50 positions, so one capture gives both a_P(x, t) for every context and s_P(t) as their median). Known poles: 8 of the existing 74 low-layer grid poles (2 per layer, the first two by `poles.json` order per layer) captured the same way at every load, against their banked `exemplar_a` (i) and against SPEC8's banked dating captures where the pole has a third-set case (ii). The global scale g_l(t), l in 0 to 3, is SPEC8's banked ā pass at every load (`results/birthobject/1/t<T>/scale_stage/background.json`), the same instrument at the same loads, cited by sha256; no new ā pass.

**Readout (SPEC8 §2 unchanged, on the new cases).** J/O*(t), the break of log J/O* (Chen et al. 2024 eq. 2, Δ = 1) on valid t, the jump time of each context under c_x(t) = a_P(x, t) / g_l(t), the log-rate per log-step; validity and liveness as SPEC8 (s_P(t) > 0.01 s_P(T_15); mean a_P over O* > 0 at t_b; the pairs' validity). The gain into t_b over elsewhere with the sign rule stated here: on log J/O* over pairs where both J/O* values are positive, the two-step gain into t_b (t_b − 2 to t_b) over the median of the case's other two-step gains; cases whose J/O*(t_b − 2) ≤ 0 do not enter the gain and are counted (SPEC8's rule ranked them below every fall; the read's strict rule dropped them; this spec drops and counts them). E2 seed-free: the mixed-set concentration averaged over 2,000 draws per case (the read's construction), the difference against J's concentration with a bootstrap over neurons.

**Exact instrument.** NEW `studies/reuse/scripts/build_lowlayer_poles.py` (the draw, the exclusions, the positions, the known poles → `inputs/lowlayer_poles.json` with sha256 and a manifest); NEW `infra/aws_pg/jobs/reuse_lowlayer.py` (one load: known number, capture identity, completeness; the two captures per position; `lowlayer/<pole>.npz` per pole with tok, a_h (the harvest-condition activation), gP, uP, aP (the 256-window instrument); `metrics.json` after every pole; a 16-step pipeline file); NEW `infra/aws_pg/jobs/reuse_dryrun_lowlayer.py`; the clusterer through REUSED `neurons_explain.py prepare-clusters` / `collect-clusters` on the explain study's code with a new output directory under `studies/reuse/results/lowlayer/clusters/` (requests, responses, calls.jsonl, clusters.jsonl); NEW `studies/reuse/scripts/build_items_lowlayer.py` (dating by UNITE's rule from the banked captures and the banked q999; the job rule; the filters; `inputs/lowlayer_items.json`; its known number: re-dating the 74 existing low-layer grid poles' clusters from their banked `exemplar_a` with the same code must reproduce `q2_clusters.jsonl`'s births with 0 mismatches); NEW `studies/reuse/scripts/verdict_lowlayer.py` (gates, E1, gain, E2, E4 and E3 reported, the deeper comparison, `GRID12.md`); REUSED `infra/pg/unite_route.capture`, `reuse_ablate.Job` conventions, `verdict_birthobject.py`'s statistics as functions where importable.

## 3. Design

Discovery and confirmation: the rules' forms are SPEC8's, frozen there; the lines are the within-set null (a procedure, not a level), 1 for the gain, 0 for E2; nothing is tuned on the new set. The capture is launched before the clustering is finished (the capture takes all 50 positions per pole, so it does not depend on the clusters), and the items are built only after the verdict script is frozen (`reuse-freeze-12b`). Sample size: at the existing harvest's yield of 1.38 separate-document qualifying cases per low-layer neuron (51 cases from 37 neurons; 11 neurons give none), 64 neurons give about 88 cases on about 45 neurons (5th percentile about 63). Floor: fewer than 40 live cases or fewer than 20 neurons → every rule "not read" (underpowered), the harvest kept for a successor. Cost: 16 loads with the forward stopped after layer 3, about 6,800 contexts per load in two windows; about 2.5 GPU-h on a g6e.2xlarge, downloads dominating; 256 clusterer requests at $0 API; one builder.

## 4. Data

`inputs/lowlayer_poles.json` (the 128 poles, the 8 known poles, the 50 positions each, the T_15 a, g, u, the draw's seed and exclusions, the sha256 of every bank file read), `inputs/lowlayer_items.json` (the cases, after the freeze 12b), the corpus tokens and `doc_offsets.npy` (sha256 as the harvest manifest), the grid bank's `stats/layer_0<L>.npz` q999 at every checkpoint (sha256 per file), SPEC8's `background.json` per load. S3: `results/reuse/lowlayer/inputs/`, `results/reuse/lowlayer/1/`.

## 5. Gates (each with its failing input and an identity value where one exists; a failed gate stamps every rule "not read")

- Known number (harvest condition), per load: the known poles' a_h against their banked `exemplar_a` at that load, median relative difference over the 400 contexts at most 0.02 (bf16 noise; at T_15 the new poles' a_h against the banked `topk.a`, the same line); failing input: the previous load's bank.
- Known number (SPEC8 instrument), per load where a known pole has a third-set case: a_P on that case's J and O* contexts against SPEC8's banked `dating/<pole>__c<c>.npz`, median relative difference at most 0.05; failing input: the next load's bank.
- Capture identity, per load: the first pole's first 20 positions captured twice, max abs difference 0 in a_h and under 1e-5 in a_P; failing input: the hook on layer L + 1 (layer 0 has no layer below), which must differ by more than 1e-5.
- Completeness, per load: 136 poles × 50 positions present, every a_h and a_P finite.
- Clusterer validity: every collected answer partitions ranks 0 to 49, the echo rule holds, both samples present for every pole; re-asks and refusals counted; failing input: an answer with a duplicated rank, which `collect-clusters` must reject.
- Dating known number: the re-dating of the 74 existing low-layer poles' clusters reproduces `q2_clusters.jsonl`'s births and late_primary flags with 0 mismatches; failing input: q999 read from the next checkpoint, which must change at least one birth.
- Global scale: g_l(t) > 0 at every load for l in 0 to 3, read from SPEC8's bank with its sha256; failing input: a load's file replaced by another load's, which the sha256 check must refuse.
- Scale validity: s_P(T_15) > 0 for every case; the share of valid (case, t) pairs from T_9 on reported, with the line 0.90 from SPEC8 (set on its set; reported, and under it the rules are "not read").
- Null power: the within-set shuffled-dates null of E1 has a 95th percentile below 0.5 and above 0.1 (room on both sides); failing input: the observed dates shuffled, which must land inside the null.
- Case count: at least 40 live cases on at least 20 neurons.

## 6. Frozen rules (forms from SPEC8 §6; bootstraps over neurons, 2,000 draws, seed 0, 95 percent percentile intervals)

- **E1 (decides).** Share of live cases with |break(log J/O*, 1) − t_b| ≤ 1; the null: the same share with each case's t_b replaced by another live case's t_b of this set (2,000 shuffles), its 95th percentile. Interval above the 95th percentile → H_token-event's first clause holds; at or below → H_token-event refuted.
- **Gain (confirms).** The two-step gain into t_b over the case's median gain elsewhere under §2's sign rule, median over cases with the interval: above 1 → the second clause holds; containing or below 1 → H_token-event refuted. H_token-event not refuted only if both clauses hold.
- **E2 (context-event).** J's concentration minus the seed-free mixed-set concentration, paired, cases with at least 6 contexts a side: interval above 0 → H_context-event not refuted; otherwise refuted.
- **Reported, no rule.** E3 (J's and O*'s ratios under the global scale), E4 (the share at the modal checkpoint against its null), the deeper comparison (E1, gain and E2 of SPEC5's cases recomputed by the same code from SPEC5's bank), the per-context locking share, the calendar-matched percentile of the read's construction, the birth distribution of the new set against the third set's low-layer stratum, the aligned J/O* curves, the clusterer's re-ask rate and the harvest's yield per neuron.

## 7. Point predictions, before any forward (the coordinator's, from the exploratory stratum and its null)

| quantity | predicted | refuted if |
|---|---|---|
| qualifying cases; neurons | 85 [60, 115]; 45 [30, 58] | under 40 cases (the floor) |
| births at T_12 or T_13, share | 0.55 [0.40, 0.70] | outside [0.2, 0.9] |
| E1 share; within-set null 95th percentile | 0.40 [0.28, 0.52]; 0.36 | share outside [0.1, 0.7] |
| gain into t_b over elsewhere (sign rule) | 1.10 [0.90, 1.40] | outside [0.6, 2.5] |
| E2 seed-free difference | 0.07 [0.00, 0.14] | outside [−0.1, 0.3] |
| per-context locking share | 0.22 [0.14, 0.32] | outside [0.05, 0.6] |
| clusterer re-asks per request | 0.17 [0.05, 0.35] | over 0.6 |
| GPU hours (16 loads) | 2.5 [1.5, 4.0] | over 6 |

The author expects H_token-event refuted on E1 (not separated from the within-set null) with the gain containing 1, and H_context-event not refuted (E2 above 0): a context-level signature at low layers without a locked ratio break.

## 8. Threats

| threat | effect | mitigation |
|---|---|---|
| Late births at low layers (the birth rule's percentile rises late there) | an E1 share inflated against a whole-set null | the within-set shuffled null; the birth distribution reported |
| The clusterer's coherence (SPEC3: 109 of 129 clusterer jobs not coherent) | J and O* not distinct jobs | the same clusterer as every earlier set, so like for like; the per-context locking does not depend on cluster coherence; stated as a limit |
| The 256-token window at layers 0 to 3 against the harvest's 2,048 | a_P differs from the exemplar activation | both captured; their relative difference per context reported; the dating uses the harvest condition, the readout SPEC8's |
| Selection built into the birth rule | a rise at t_b by construction | the shuffled null and the gain over elsewhere, as SPEC8 |
| The forward stopped after layer 3 | none for layers 0 to 3 (no later layer feeds them) | the known numbers at every load |
| Subagent answers differ from the API answers of the earlier harvest | a different clusterer | the W4 route already mixed both (317 API, 1,088 subagent); the prompt, model and checks are the same; recorded |

## 9. Runbook

1. Builder (own worktree `../interp_research-lowlayer`, branch `research/lowlayer`): the draw and poles file; the capture job and its dry run (a tiny model with 4 layers; the capture identity; the two windows; the known number against a planted bank); the clusterer requests prepared with the explain study's code; `BUILD_NOTES_lowlayer.md`. The coordinator's own dry run, then `reuse-freeze-12a`, upload, launch (`pg run infra.aws_pg.jobs.pipeline --no-weights`, `--type g6e.2xlarge,g6e.4xlarge`, fresh prefix `results/reuse/lowlayer/1`), `pg watch` in a background shell; nothing read before `STATUS`.
2. In parallel with the capture: the clusterer requests answered by Sonnet subagents through the manual backend (at most two at once), collected with the validity checks, re-asked where rejected; `clusters.jsonl` banked.
3. Builder: `build_items_lowlayer.py` with its dating known number, `verdict_lowlayer.py` with every gate's failing input, the dry run on a synthetic bank; the coordinator's dry run; `reuse-freeze-12b` before any case is dated.
4. After `STATUS`: pull; samples first (per load the known poles' contexts with their a_h against the bank; three new poles' 50 contexts with the marked token and a_h at T_15 against `topk.a`); the items built; the yield recorded; the verdict once; failing inputs; the coordinator's recount (seed 1); figure; `RESULTS.md` Results, `REVIEW_lowlayer.md`, `CLAIMS.md`, `NEXT.md`, `SPEC4_birth.md` row 8, the README, the journal; an Opus read; corrections; merge to main.

## 10. Grid, filled once

| rule | reading | outcome |
|---|---|---|
| E1 | | |
| gain | | |
| E2 | | |
| gates | | |
| yield | | |
| GPU hours | | |
