# UNITE: pre-registration of Arm 1 and Arm 2

Status: pre-registered. Freeze 1 is the commit that first adds this file on branch `research/unite`. Freeze 2 is `PREREG_FREEZE2.json`, committed after J1 and before J4.
Written 2026-10-31, before any model run. Amended before J4 was read: §13 decides H_grown and H_own-route. Parents: `GPU_QUEUE_2026-10-31.md` (authoritative where it differs from the proposal, amended in its §8), `PROPOSAL.md` §4, §5, §9, `CRITIC_2026-10-31.md` Findings 11, 25, 36. Inputs: `results/unite/inputs/7076e7e5407b/` in bucket `pg-lineage-769063704696` (file hashes in `inputs/manifest_7076e7e5407b.json`).

## 0. Amendment made before freeze: J3 dropped (2026-10-31)

Queue change from the user. No Arm 1 output existed when it was made. The OLMo verdict rests on O7's own gates, so Pythia is not needed.

- J3 is not written, finished or launched. `Meliwat/recgen-checkpoints` is no longer read or fetched, and no Eliwat input file is built.
- J4 runs when J1 passes and freeze 2 is committed. The J3 T-floor condition is deleted.
- The MLP-share gate's failing input is on O7: the restricted share of §6.2.
- Run order is J0, J1, J2, J4, J5. The cap stays 24 GPU-hours. The estimate is about 12–16.

**Prior work.** Muhammed Eliwat's recgen-checkpoints ran the first input-side test of this question, on Pythia-410m layer 12, and the author reads the result as low-powered. Any write-up credits it.

**Disclosures.** I counted token, document and activation overlap by flag on S before this freeze (`room*.py`, `birthcount.py`, three looks). The critic's Finding 37 computed a later-pole co-firing proxy: flagged 0.0040, unflagged 0.0044. Neither is an upstream readout. No outcome of Arm 1 has been seen. The Pythia results of Eliwat, Xu and Gao et al. were read before this freeze.

## 1. Question, hypotheses, refuting observations

**Arm 1.** When training gives a neuron a new job, does the job arrive through inputs the neuron already uses? O7 = `allenai/Olmo-3-1025-7B`. A pole is one sign of one MLP neuron. A job is one cluster of a pole's top-50 contexts.

| hypothesis | statement | refuted when |
|---|---|---|
| H_grown | A late-born job's inputs at birth overlap the inputs of the pole's older jobs | The median T lies inside the packed band |
| No shared input (`H_packed` in the proposal) | A substantial share of late-born jobs have no such overlap | p's upper bound is under 0.10. It holds if p's lower bound is over 0.20. Otherwise mixed |
| H_context | The overlap is the same under another pole's rows, so the contexts are alike and this neuron's wiring adds nothing | The 95% interval of median T_own − T_foreign excludes 0. Reported as its own outcome. It does not support H_grown |
| H_own-route | Overlap is at the band at birth and is still there at T_15 | Median T at birth or median T at T_15 lies outside the band |
| Instrument artifact (the boring one) | T reflects selection, rounding, or an indexing bug | Any gate in §6.2 fails |

**A low T does not prove packing.** One broad feature built from separate upstream detectors also shows unrelated inputs (Eliwat v23). This sentence stands beside every number. A result on MLP terms does not speak for attention routes.

**Arm 2.** Does MolmoAct2's text loss sit in a few neurons or layers, and on their input or output side?

| cell | prediction or reading | refuted when |
|---|---|---|
| F1, last 4 plus head | R 0.37 at H5, 0.57 at H5′, 0.77 at H4 (Finding 36, if effects add) | Per hop, when its interval excludes the prediction. The H5′ magnitude carries SINKPATCH's G4 caveat |
| F2, sparse repurposing | Top k recovers most | Diffuse erosion: tail ≥ top k at matched mass, per k, only where a ceiling arm shows room |

**Decision.** If Arm 1 reports no shared input, the essay's growth claim has a measured exception on a 7B SwiGLU model. If H_grown survives, packing at top-50 activation is the claim that lost. If the room gate fails, this instrument cannot say either on O7, and that is reported. If F2 reads sparse, a small restore is worth a robot evaluation. If diffuse, it is not.

**Literature.** 55 queries, recorded in `LITERATURE_2026-10-31.md`, with the corrections in `PROPOSAL.md` §8 and `research_notes/`. Already-done audit: `PROPOSAL.md` §7.

## 2. The measurement and the instrument

**Model and forward.** O7 at Hub revision `stage1-step<n>`, grid of `SPEC_D1.md` §4.3, bf16, sdpa, as in the harvest. Arithmetic in fp32. One clean forward with no intervention. BOS prepended as the tokenizer defines (100257). Forward stopped after the unit's layer (`unite_route.upto_layer`).

**Attribution.** For pole P of neuron n at layer L, sign σ, checkpoint t, context x: `a = silu(g)·u`, `c_g = silu′(g)·u`, `c_u = silu(g)`. For neuron k of layer l < L:
`A_k(x) = σ · a_k(x) · [c_g(x) G·d_k + c_u(x) U·d_k] · s_l(x)`, `d_k = γ_l ⊙ W_down[:, k]`, `s_l(x)` = inverse RMS of that layer's `post_feedforward_layernorm` input at x. γ is `neuron_rw_core.norm_gain_exact`. Attention paths are absent from this readout.

**Centring.** Two disjoint sets of 200 random corpus positions, window position ≥ 1, seed 1000 + t (`background_positions`). e1, e2 are the means of A over each set, each position with P's own coefficients there. 100 further positions from the same draw form the noise set.

**Gram.** Per pole and checkpoint `M_ij = (A(x_i) − e1)·(A(x_j) − e2)`, over all 50 ranks, fp32, banked by rank. For job J and job O: `W(J) = mean_{i≠j∈J} M_ij`, `X(J,O) = mean_{i∈J,j∈O} M_ij`, `T = X / sqrt(W(J) W(O))`. X, W(J), W(O) are reported beside T. T is undefined when a W is not positive.

**Pairing, decided here.** A late-born job has one reference: O*, the largest clean older job present at t_before, ties to lower c. T(J, O*) is the job's T. The same reference serves the planted counts and the ceiling. The maximum over older jobs and the pooled older jobs are reported as sensitivity rows, and do not decide.

**Second and third Grams.** `M_foreign`: the same contexts and P's coefficients under another neuron's rows: the neuron of the layer nearest in ‖G‖² + ‖U‖², by rule at each checkpoint, so no seed is needed. `M_fixed`: P's rows with c_g, c_u held at their medians over the pole's contexts, the proposal's gate-state confound.

**Gradient readout.** `A^grad_k(x) = σ · Σ_{t≤x} a_k(t) ∂a_P(x)/∂a_k(t)`, summed over positions in the hook, one backward per batch, same Gram and same centring sets. It includes attention-routed paths. It runs only on the branches in §6.2 (job J1g).

**Banked per context** (`grams/<unit>.npz`): a, g, u, c_g, c_u, s per layer, top 20 upstream neurons by |A_k| with A and a, the rise over background by source (MLP, attention layer, embedding, bias) as `rise`, the MLP rise per layer as `rise_by_layer`, and the completeness errors. OLMo 3's MLP has no bias, and `Rows` asserts it, so the bias term is 0.

**Rise.** For source s: `rise_s(x) = σ [c_g(x)(g_s(x) − mean_bg g_s) + c_u(x)(u_s(x) − mean_bg u_s)]`, background = both centring sets. Share of a job = `Σ_{x∈J} rise_mlp(x) / Σ_{x∈J} Σ_s rise_s(x)`.

**Windows.** The harvest's full window for the known number. For contexts, BOS plus the harvest window's prefix cut to 256 tokens ending at x, or the full prefix, as the window gate decides. Right padding: attention is causal, so padding cannot reach x.

**Items** (`studies/unite/scripts/build_items.py`, which stops unless these match): 1,049 jobs, 108 flagged, 451 poles, 278 neurons, primary set born ≤ T_13 841 with 77 flagged, 35,089 job contexts, births T_4 2, T_5 6, T_6 12, T_7 19, T_8 50, T_9 66, T_10 102, T_11 145, T_12 203, T_13 236, T_14 182, T_15 26. Gate: 40 poles, 81 late-born jobs on 31 poles, t_before equal to `judgments.jsonl`; 58 jobs after the same filters. Because M covers all 50 ranks, J4 forwards 58,050 contexts, not 35,089.

## 3. Reference values

- **Ceiling.** A token-disjoint and document-disjoint split of one older job with at least 6 contexts, at least 3 per side (`ceiling_split`). For room: per gate pole, the largest job with a valid split, at T_15. For f_c in J4: per pole and birth checkpoint, the split of the largest clean older job that has one, each counted once.
- **Planted packed pole.** 20 pairs of random neurons in each of L5, L15, L26, from neurons outside S and the gate set, seed 0, `a_plant = a_A + λ a_B`, λ the ratio of the two neurons' 25th-ranked T_15 top-k values. Rows and attributions add with the same λ. Top 50 from a scan of the sum over the harvest's 20,570,112 windowed tokens at T_15, forward stopped after L26. J = contexts where A's term is larger, O = the rest. Keep a pair only if each side has at least 15 contexts, then drop shared marked tokens. A side under 3 after that drops the pair.
- **Reserve, decided here.** 40 more pairs per layer are drawn and scanned in the same pass. They are used in listed order only for a layer that keeps under 15 of its 20 primary pairs, up to 20 kept. Use is journaled. Without this a scanning accident could cancel the study.
- **Scoring.** Count-matched: subsample to real job counts (`job_counts`, S's |J| and |O*|), 200 draws, median T. Energy-matched: pairs whose two sides' ‖mean A‖ both lie within 25% of the median over half-A real jobs of the tercile, at T_15. ‖mean A‖ of a side is the square root of the mean of M over that side, diagonal included; the real jobs' reference is sqrt(X).
- **Packed band.** Per depth tercile (L 0–10, 11–21, 22–31), 5th to 95th percentile of count-matched planted T at T_15. This band decides. The energy-matched band is reported beside it, with the verdict's reading under it where it exists. Planted T at T_13, T_10, T_7 on the same contexts is exploratory.

## 4. Data and split

Gate poles: half A (setting) and half B (reading) by neuron, seed 0, so both poles of a neuron stay together. Planted pairs alternate A, B in listed order. Pilot checkpoints: T_7, T_10, T_13, T_15. Known-number poles, frozen: L05N4410+, L15N9012+, L25N475+ (50 contexts in J0, 16 at each later load). Corpus: `results/neurons/w1/q4b/1/out/corpus/corpus`, tokenizer olmo3. Inputs named by hash in each job's metrics.

## 5. Arm 2 measurement

R = (NLL_child − NLL_arm) / (NLL_child − NLL_parent), and absolute NLL. Wikitext-2 B3, the 54 scored windows (5–58), `sinkpatch.window_ids`, `window_targets`, `nll_of`, `stagediff_models.load_ckpt`, batch 1. Bootstrap over windows, 10,000 draws, seed 0, 95%. Hops: H4 C3→C4, H5 C4→C5 (LIBERO), H5′ C4→C6 (DROID).

**F1, forward arms per hop.** Child with the parent's: last k, k in 1, 3, 4, 6, 12, 24, 36; first k, k in 1, 3, 6, 12, 24, 36; last 4 plus head; head only; final norm only. 16 arms, 48 evaluations.

**F1, reverse arms per hop, exploratory.** Parent with the child's last k, k in 1, 3, 6, 12, 24, 36, and head only. Top-1 agreement with the child over the shared prefix on the B1 prompts and on 40 LIBERO task instructions. This is text agreement, not robot success. The queue named `ctrliface_gate0b.py` as the list's source; that file holds only one synthetic instruction, so the list comes from `studies/lineage/cross-lineage/results/parallax_pi0_endpoint_artifact_p1b_v1/result.json`, frozen in `j2_items.json`.

**F2.** Rank neurons across all 36 layers by `‖Δ gate row‖² + ‖Δ up row‖² + ‖Δ down column‖²`; `ff_proj` is cat[up; gate], `ff_out` holds down. Before any forward, a mass table: for k in 10, 100, 1,000, 10,000, the smallest set of least-changed neurons with mass within 5% of the top k. A k with no such set is reported and skipped. Arms: top k and tail, each on input rows, output column, both. Singular-value control: the largest singular components of (parent − child) over all `ff_proj` and `ff_out` matrices, on both sides, until their energy reaches 95% of the top-k mass; realized mass banked. All-MLP (`ff_proj`, `ff_out`, `ff_norm`) and all-attention (`self_attn.*`, `attn_norm`) ceilings. Hops H5, H5′ in full; H4 "both" only.

## 6. Metrics and frozen decision rules

### 6.1 J0 and each load

| gate | passes when | failing input, must be shown to fail | on failure |
|---|---|---|---|
| Known number | Per pole, median `|a_ours − a_bank|` over `max|a_bank|`, against that checkpoint's `exemplar_a.npz`; the median over poles ≤ 1e-2 | The previous grid checkpoint's bank | One debug with a fresh prefix, journal entry. A second failure cancels Arm 1 |
| Completeness | `G·Σ terms` reproduces g and `U·Σ terms` reproduces u, median error ≤ 1e-2 of the pole's max | A column from the wrong layer (layer l + 1) | As above |

### 6.2 J1: rules for Arm 1

| gate | passes when | failing input, must be shown to fail | on failure |
|---|---|---|---|
| Identity | One pair: `M_ij / sqrt(M_ii M_jj)`. Median in [0.9, 1.1]. Real pairs: at least 64 identical prior tokens and the same marked token, different documents, window position ≥ 64, from gate poles' `top1000`. **The builder finds 4 pairs, under the rule's 20, so the same context forwarded twice in separate batches decides, and the journal records it.** The 4 real pairs are reported | Pairs from two poles under the first pole's rows: median below 0.5 | One debug, then Arm 1 cancelled |
| W noise | `W_noise` = 95th percentile of |W| over 200 random sets of 7 random noise-set contexts, each draw on one random half-A pole, T_15. A job with W(J) or W(O*) ≤ `W_noise`, or T undefined, is cancelled and counted. Passes when under 40% of half-B jobs are cancelled, read at T_15 | Sets of 7 from no job on half-B poles: over 40% cancelled | Arm 1 cancelled |
| Room | `Δ = median T_ceiling − P95 planted T`. `m` = 2 × bootstrap SD of Δ on half A, 2,000 draws, over neurons for ceilings and pairs for planted. Passes when `Δ_B ≥ max(m, 0.20)` and median T_ceiling ≤ 1.2. The 0.20 is below the 0.32 gap `route_sim.py` shows for 10% shared inputs | Planted job labels shuffled within each pole | Try the gradient readout (J1g). If both fail, Arm 1 is cancelled and J4 does not launch |
| Window | At T_15, against the 2,048-token value: median relative change in a ≤ 0.05 and 90th percentile ≤ 0.25, so 256 tokens. Otherwise full windows | Truncation to 16 tokens | Use full windows and raise J4's budget |
| MLP share | Median per-job share on half B ≥ 0.50: direct readout stays primary. Below 0.50: gradient readout becomes primary and must itself pass room. Above 1.5: decomposition suspect, Arm 1 cancelled. One value per job: at birth when that checkpoint is in the pilot, else at T_15 | **Restricted share:** only the MLP terms from layer L−1 in the numerator, same denominator, median over gate jobs at L ≥ 8. It must come in below 0.50. If it does not, the gate has no working failing input: that is recorded, the direct readout is not cleared, and the gradient readout is primary and must pass room | As stated |

L = 0 poles have no upstream neuron; they are excluded from gate readings and reported apart. Job T at the other pilot checkpoints is read at birth for the sample check only.

**Freeze 2.** After J1, write `m`, `W_noise`, the band edges, the window and the primary readout to `PREREG_FREEZE2.json`, commit it, then launch J4. No rule changes after that.

**J1g, only on the branches above.** Gradient readout at T_15 on gate poles and kept planted pairs, about 1–1.5 GPU-h. It reads W noise and room through its own Grams. MLP share stays read from the direct table.

### 6.3 J4, Arm 1

Readouts on the primary set of 841 jobs, born at or before T_13, using frozen values only. T is read at the job's birth checkpoint. Bootstrap over neurons, 10,000 draws, seed 0, 95% interval.

- `f` = share of live jobs inside the packed band for their depth tercile. `f_c` = the same share for ceiling splits. Estimate `p = (f − f_c) / (1 − f_c)`.
- **H_grown** is refuted if median T lies inside the packed band, scored per job against its own tercile: median(T − lo) ≥ 0 and median(T − hi) ≤ 0. A median below the band does not fire this rule; it is reported as its own outcome and does not support H_grown.
- **No shared input:** refuted if p's upper bound is under 0.10, holds if its lower bound is over 0.20, otherwise mixed.
- **H_context:** the 95% interval of median `T_own − T_foreign` includes 0. Reported as its own outcome. It does not support H_grown.
- **H_own-route:** the median at birth and the median at T_15 of the same pairs are both inside the band.
- **Secondary:** all 1,049 jobs; T at birth and at T_15; flagged against unflagged, corrected by the scale 0.58; repeat on clusterer sample 1 where a Gram exists at that job's birth (741 jobs); depth terciles; fixed coefficients; births at T_7 and T_15 excluded; L under 3 apart.

### 6.4 J2 and J5

- **J2 gates.** Parent and child NLL within 0.002 of the banked values (`sinkpatch/results/verdict/verdict.json → hops.*.B3.nll`: H4 2.5897, 2.7149; H5 2.7149, 3.0020; H5′ 2.7149, 3.1100). k = 0 reproduces the child within 1e-4. All text blocks, embedding, final norm and head reproduce the parent within 1e-3. Failing input: all 36 blocks from `allenai/Molmo2-4B` at pinned sha must not give R ≥ 0.9. A gate failure: one debug with a fresh prefix, then that hop's numbers do not count. An Arm 2 failure does not stop Arm 1, and a cancelled Arm 1 does not stop Arm 2.
- **J5 reading, per k and side, for H5, H5′, H4.** A k whose all-MLP ceiling R is under 0.25 has no room and is not read. Diffuse erosion: R(tail) ≥ R(top k). Sparse repurposing: R(top k) ≥ half the ceiling R and the 95% interval of R(top k) − R(tail) is above 0. Otherwise neither. J5 runs when J2 passes on at least one of its hops.
- **F3 trigger, reported only.** An arm on H5 whose NLL upper bound is at most 2.8585 (R ≥ 0.5) and which changes at most 25% of the text tower's ‖ΔW‖². If one clears it, report and stop. The parent itself is named as the baseline that recovers everything. F3 and Candidate B stay parked.

**Absolute scores are reported everywhere: T with X and W, NLL with R.**

## 7. Statistical plan

Percentile bootstrap, seed 0, 95%: over neurons for Arm 1, over windows for Arm 2. Hypotheses here are per-rule; no discovery screen, so no FDR step. Half A sets, half B reads, S is read once. Nulls: planted band (structured, count and energy matched), T_foreign (crossed rows), shuffled planted labels, noise sets, ceiling (positive control).

## 8. Threats

| threat | effect | mitigation |
|---|---|---|
| Token identity | T high from a shared token | Items and ceiling are token-disjoint |
| Selection on the pole's own row | T inflated | Planted poles are selected the same way |
| Generic similarity of contexts | T high with no wiring | T_foreign |
| Neuron turnover over training | T compares different objects | T within one checkpoint |
| Gate state varies by context | T reads the coefficient | `M_fixed` |
| Birth rule is a low bar, grid has gaps | Birth misdated | Primary ≤ T_13; births at T_7 and T_15 excluded as sensitivity |
| Shallow poles have few earlier layers | Few inputs | Reported by layer; L under 3 apart |
| Clusterer noise | Wrong partition | Repeat on sample 1 |
| Top-50 only | Claim about weak activations | Every claim says top-50 activation |
| Corpus concentration | One document drives a job | Document-disjoint ceiling; documents per job in the samples |
| Attention routes carry the job | Direct readout blind | MLP-share gate, gradient readout |
| O* is one choice among older jobs | A shared input with another older job is missed | Max and pooled sensitivity rows |
| Band read at T_15 applied at earlier checkpoints | Band shifts over training | Exploratory planted T at T_13, T_10, T_7 reported |
| bf16 rounding in the residual stream | Completeness fails or T noisy | Gate at each load; fp32 arithmetic |
| One token count across prefixes | Truncated context changes a | Window gate |

**What this refuses to conclude.** Whether a job matters. Whether a shared input is itself clean. Anything about attention routes from the direct readout. Anything about weak activations. Pre-mortem responses are the "on failure" columns above.

## 9. Runbook

1. Offline gate: `python -m infra.aws_pg.jobs.unite_dryrun --out <dir>` on tiny random configs, green with every failing input and samples written. `build_items.py` prints the §2 counts or stops.
2. **J0**, `unite_route --stage smoke`, T_15, 3 poles, 1 instance, est 0.5 GPU-h, budget 60 min. Prefix `results/unite/j0/<n>`. Open `samples/known_number.json`, journal it.
3. **J1** when J0 passes: pipeline over `steps/unite_j1.json`, T_15 with scan, window gate, noise, identity; then T_13, T_10, T_7. est 3.5–4, budget 360. Prefix `results/unite/j1/<n>`. Open `samples/pairs.jsonl` of T_15 first. Read the gates: `python -m infra.pg.unite_analysis pilot`.
4. **J2**, independent of Arm 1, when the offline gate is green. est 0.75, budget 120. Prefix `results/unite/j2/<n>`. Open arm samples, then `unite_analysis swap`.
5. **J4** when J1 passes and freeze 2 is committed: three pipelines over `steps/unite_j4{a,b,c}.json`, est 6–10, 13.5 if gradient is primary. Budget 2× the rate measured in J1, at most 420 min each. Predictions are journaled first. Open samples of the first output. `unite_analysis verdict` runs once.
6. **J5** when J2 passes. est 1, budget 150. Prefix `results/unite/j5/<n>`.

Launch with `--detach`, fresh prefix per attempt, `pg watch` in a background shell, `metrics.json` only. Default `g6e.2xlarge`, fallback `g6e.4xlarge`, at most four at once. Stop rules: total use reaches 24 GPU-hours, launch nothing more; a job over twice its estimate without output advancing is killed with `pg kill`, journaled, and takes its on-failure branch. A failed gate gets one debug attempt, never a relaxed threshold. A rule found wrong later gets a dated exploratory note and the frozen rule still decides. A session ends only at a job boundary with `handoff/<date>.md`.

**Infrastructure checklist.** Results at `s3://pg-lineage-769063704696/results/unite/`. O7 weights are Hub downloads, `--no-weights`, `hf_online_setup()`, snapshot deleted after each step. Status from `metrics.json`, liveness from `pg ps`, `pg watch`, `heartbeat.jsonl`. Laptop dry runs use the harvest worktree's venv, transformers 5.20.2; the AMI's 5.9.0 meets O7 in J0.

## 10. Artifacts

Each O7 step: `metrics.json`, `grams/<unit>.npz`, `samples/known_number.json`, `samples/pairs.jsonl` (per depth tercile, the job scored most shared and the job scored least shared, with prompts, top input neurons and activations), `planted_contexts.json`, `window.json`, `identity.json`, `background.json`. J2, J5: `metrics.json`, `per_item/`, `samples/`, `events.jsonl`. Local record: `studies/unite/JOURNAL.md`, `results/<job>/`, `results/RESULTS.md`. Figures: none are planned; numbers and samples carry the claims.

**Code.**

| | item | checked at freeze |
|---|---|---|
| NEW | `infra/pg/unite_route.py`, `unite_stats.py`, `unite_analysis.py`, `unite_swap.py` | dry run |
| NEW | `infra/aws_pg/jobs/unite_route.py`, `unite_swap.py`, `unite_topk.py`, `unite_dryrun.py`; `infra/aws_pg/steps/unite_*.json` | dry run |
| NEW | `studies/unite/scripts/build_items.py`, `make_steps.py` | counts printed |
| REUSED | `neurons_harvest.MLPTap`, `TopK`, `forward`, `context`, `load_model`, `text_tower`, `act_name`, `dump`; job `fetch`, `fetch_corpus`, `download` | read; signatures checked by running |
| REUSED | `neuron_rw_core.norm_gain_exact`, `inv_rms`, `norm_eps` | as above |
| REUSED | `neurons_corpus.load_tok` | as above |
| REUSED | `sinkpatch.window_ids`, `window_targets`, `forward_all`, `forward_last`, `encode1`, `nll_of`, `wikitext_text` | as above |
| REUSED | `stagediff_models.load_ckpt`, `HOPS`, `ROSTER`, `V_SHARED`, `snapshot`, `free`; `stagediff_items.beh_items`, `load_sets`; `stagediff_bank.Bank`; `_stagediff_shared.boot`, `Timer` | as above |
| REUSED | `jobs/pipeline.py`; `neurons_verdict.grid_cluster_tables`, read-only from `-neurons-explain` | as above |
| Not used | `unite_pythia`, dropped | §0 |

## 11. Results template and prediction grid. Filled once, whatever the result

| readout | value | interval | artifact |
|---|---|---|---|
| J0 known number, completeness | | | |
| Identity, W noise, room, window, MLP share, restricted share | | | |
| Primary readout, m, W_noise, band edges | | | |
| Median T at birth, X, W(J), W(O) | | | |
| f, f_c, p | | | |
| Median T_own − T_foreign | | | |
| Median T at T_15 | | | |
| F1 per hop: NLL and R, last 4 plus head | | | |
| F2 per hop and k | | | |

| prediction | predicted | observed | verdict |
|---|---|---|---|
| H_grown | not registered as a point | | |
| No shared input | not registered as a point | | |
| H_context | not registered as a point | | |
| H_own-route | not registered as a point | | |
| F1 last 4 plus head, H5 | R 0.37 | | |
| F1 last 4 plus head, H5′ | R 0.57 | | |
| F1 last 4 plus head, H4 | R 0.77 | | |
| F2 | sparse against diffuse, no point | | |

Point guesses for Arm 1 are written in `JOURNAL.md` before unblinding.

## 12. Budget

Hard cap 24 GPU-hours. J0 0.5, J1 3.5–4, J2 0.75, J4 6–10 (13.5 if gradient is primary), J5 1, J1g 1–1.5 only if its branch fires. About 12–16 in total. Each O7 load was estimated at 0.35 GPU-h; J0 measures it. O7 is not in `matrix_repo_facts.json`, so `--no-weights`.

## 13. Amendment, 2026-10-31, after freeze 2 and before any J4 output was read: H_grown and H_own-route compare medians with medians

From the coordinator. J4's instances were already running. No J4 Gram and no J4 `metrics.json` had been read beyond liveness when this was committed. Only control data informs this change.

**Defect.** "Median T inside the packed band" compares a median over jobs with the 5th–95th percentile range of individual planted pairs. Those are different objects. On the gradient readout the band's upper edges are 0.35–0.56 while planted median T is 0.13, so a real median well above the planted median would still have counted as refuting H_grown. The journal entry for J1g recorded this consequence.

1. **H_grown, amended rule, decides the headline.** Compare median T over the primary-set jobs at birth (95% interval, bootstrap over neurons, 10,000 draws, seed 0) with planted median T (95% interval, bootstrap over pairs, same draws and seed). Weight the planted tercile medians by the primary set's job counts per depth tercile, using each readout's own T_15 planted values. H_grown is refuted if the two intervals overlap. If they do not overlap and real T is higher, H_grown is not refuted. The amendment gives no outcome for real T lower with no overlap: it is reported as its own outcome and does not support H_grown.
2. **Reported beside it.** The original band reading of §6.3, labelled "original rule, superseded before unblinding". And `(median T − planted median) / (median ceiling − planted median)` with its interval.
3. **H_own-route.** The same median comparison, at birth and at T_15. It holds only if both overlap planted median T.
4. **Unchanged.** p, `f`, `f_c` and the 0.10 and 0.20 lines, because those compare one job with the band of single pairs; H_context; J4's run; every freeze 2 value. Both readouts are reported. Primary stays gradient. The limits stay stated: the planted reference is from T_15, there is no usable energy-matched control, and a low T does not prove packing.

**How the code reads this** (`unite_analysis.median_comparison`). Planted values are `T_count_matched` in the readout's own pilot file: `results/j1g/pilot_grad.json` for gradient, `results/j1/pilot.json` for direct. Weights are counts of all primary-set jobs, cancelled ones included, as the rule says job counts. The median over jobs is over live jobs, as in §6.3. Pairs are resampled within their tercile, so the weights stay the job counts. The ceiling in the position readout is the median over live ceilings of the primary set at birth. For the ratio's interval, neurons and pairs are resampled independently with seed 0 each and paired by draw number.

## 14. Amendment, 2026-11-01, after unblinding, exploratory: document-disjoint secondary

Written after J4 was unblinded, from the review by a different model (`results/REVIEW_2026-11-01.md`, D1). It is exploratory. It changes no frozen value and no frozen verdict.

**Defect.** §2 pairs a late-born job J with O* on token-disjointness only: `build_items.job_records` drops an older job that shares a marked token id with J, and checks nothing else. The ceiling of §3 (`ceiling_split`) is token-disjoint and document-disjoint. So a real J–O* pair could draw contexts from the same corpus document, and a ceiling split could not. §8 named corpus concentration as a threat and mitigated it only for the ceiling. Of the 841 primary jobs, 209 have a J context and an O* context in the same document. On average 6.9% of a job's J contexts sit in such a document (`results/j4/doc_disjoint.json`).

**The rule as it reads on the document-disjoint set.**

1. The document of a corpus position is `np.searchsorted(doc_offsets, pos, "right")`, with the harvest corpus's `doc_offsets.npy` and positions from S's `positions.npz`. A job is document-disjoint when no J context and no O* context share a document. 632 of the 841 primary jobs are.
2. §6.3 and §13 are read on those 632 jobs as on the 841: T at birth, each readout's frozen `W_noise` and band edges, bootstrap over neurons, 10,000 draws, seed 0.
3. The planted median of §13 is weighted by the tercile job counts of the 632, cancelled jobs included. Planted values are each readout's own `T_count_matched` at T_15, unchanged.
4. Ceilings are the frozen primary ceiling set. They are already document-disjoint, so `f_c` and the median ceiling do not change.
5. H_grown is read with the §13 overlap rule, no shared input with the 0.10 and 0.20 lines on p, and the position `(median T − planted median) / (median ceiling − planted median)` with its interval. The 209 jobs that share a document are read the same way and reported beside them.

**What decides.** The frozen headline in `results/RESULTS.md` §1, read on all 841 primary jobs, still decides. This secondary is reported beside it and cannot change a verdict. Script `scripts/doc_disjoint.py`. Numbers in `results/j4/doc_disjoint.json` and `results/RESULTS.md` §11.
