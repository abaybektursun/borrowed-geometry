# STAGEDIFF — pre-registration, FROZEN (tag `stagediff-freeze-1`)

Post-training stage diff on one open lineage, Qwen3-4B-Instruct → Molmo2 → MolmoAct2: **when a
post-training stage removes plain-text capability, which part of the weight change carries the loss?**
Read with the Jacobian lens, the logit lens, activation-difference traces, and three interventions.

## 0. Status and provenance

| item | value |
|---|---|
| status | FROZEN 2026-09-05 at tag `stagediff-freeze-1` = `8515b32ac4a5a9e9f42123a4e3e75eae8b96e592` after the Phase 2 gate (W0 smokes + preflight §9.1 PASS). Rules §6 as drafted; code as the §15 log says. |
| repo base | `main` @ `9b9dbbc5745040edebb9f674917ef0f59b05e6d5` |
| worktree / branch | `../interp_research-stagediff` / `stagediff` (one writer; checkers are read-only) |
| parent documents | `mats-application/FORM.md`, `mats-application/NEEL_INTERESTS.md`; `PROJECT.md` and `checks/CHECKERS.md` beside this file |
| external sources read in full | J-lens paper (transformer-circuits.pub/2026/workspace); `anthropics/jacobian-lens` @ `581d3986`; Minder et al. 2510.13900 §3–§5; MolmoAct2 paper 2605.02881 §2.2, §4; Nanda's advice doc (tinyurl.com/neel-mats-app) |
| time budget | 20 h task + 2 h write-up; ledger in `PROJECT.md`. |

Terms used below. **Checkpoint**: one released weight set. **Hop**: parent→child pair of consecutive
checkpoints. **Band**: the workspace layer range, fixed a priori in §6. **Shared prefix**: vocabulary ids
0..151,935, identical strings in every tokenizer of the lineage (asserted at load).

## 1. Question, decision, hypotheses

**Question.** For each hop, does plain-text capability fall, and at the losing hop, is the loss carried
by (a) the retuned output head and final norm, (b) an additive trace direction written into the residual
stream, or (c) a rotation or erosion of the workspace itself?

**Decision.** (a) → the next fine-tune freezes or transplants the head and norm, a one-line repair, and
the lens is trusted as a per-stage monitor. (b) → the trace direction is projected out at inference or
regularised in training; Nanda's open question ("just a bias term, or something deeper?") gets a causal
answer. (c) → no cheap repair; the result is the layer profile of where the loss sits, reported as a
well-analysed negative. A null (no hop loses) changes the application's story to the trace arm alone.

**Hypotheses** (mutually exclusive on the primary readout, §2):

| id | claim at the losing hop | refuting observation |
|---|---|---|
| H0 boring | No hop loses plain-text capability beyond the floor. | Any hop with Δacc ≤ −τ_phen and 95 % CI excluding 0 (§6.1). |
| H1a head | Loss is carried by `ln_f` + `lm_head`: transplanting the parent's recovers ≥ 50 % of it. | R_head < 0.25, or R_head − R_rand < 2·SE. |
| H1b trace | Loss is carried by the additive trace: projecting out δ̄ recovers ≥ 25 % above the random-difference control ("something deeper"). | R_trace < 0.25 or R_trace ≤ R_rand + 2·SE. |
| H2 erosion | Intermediates leave the band with the accuracy: L_int ≥ ½·L_beh, lens vectors rotate, no intervention recovers ≥ 25 %. | L_int upper CI < ½·L_beh, or any R_x ≥ 0.25 above control. |
| HB bias-term | A readable trace exists but is inert: relevance above null, R_trace < 0.25. | relevance − relevance_null < 0.2, or R_trace ≥ 0.25. |

H1a and H1b may both hold (two parts each carry a share); the grid in §11 records each separately.
H2 and H1 are exclusive on L_int. HB is the alternative to H1b for the trace arm.

## 2. The measurement

**Roster** (7 checkpoints, 6 hops). All weights bf16 on one L40S.

| id | repo (HF sha pinned at freeze) | stage | transformers | weights |
|---|---|---|---|---|
| C0 | `Qwen/Qwen3-4B-Instruct-2507` | LLM parent; Molmo2-4B model card names it | 5.9.0 (AMI) | S3 |
| C1 | `allenai/Molmo2-4B` | VLM install (SigLIP2 + connector) | 4.57.1 (pin venv) | S3 |
| C2 | `allenai/Molmo2-ER` | embodied specialize 20k steps + rehearse 1.5k | 4.57.1 | S3 |
| C3 | `allenai/MolmoAct2-Pretrain` | discrete-action pretrain, 200K steps, +2,688 vocab rows | 5.9.0 | seed (Hub, ungated, 4 shards) |
| C4 | `allenai/MolmoAct2` | post-train with action expert, VLM mix, insulation on, 100K | 5.9.0 | S3 |
| C5 | `allenai/MolmoAct2-LIBERO` | robot-only, insulation off, head + final norm tuned, 50K (best 40K) | 5.9.0 | seed (Hub, 5 shards) |
| C6 | `allenai/MolmoAct2-DROID` | robot-only, no language annotations, 100K | 5.9.0 | seed (Hub, 5 shards) |

Hops: H1 C0→C1, H2 C1→C2, H3 C2→C3, H4 C3→C4, H5 C4→C5 (primary policy hop), H5′ C4→C6
(replication condition, principle 10).

**Forward condition (all checkpoints).** Plain text, no image, `TextForward` semantics: tokenizer with
specials, left padding, content-relative `position_ids`, `logits_to_keep=1` for next-token readouts.
Logits are sliced to the shared prefix before any argmax or rank. VLM/VLA checkpoints are loaded as
their HF classes and read through their text tower (`model.transformer.blocks`, `ln_f`, `wte`, `lm_head`).

**Readouts** (per checkpoint unless stated). Every readout banks samples at `out/samples/<readout>__<arm>.jsonl`.

| readout | quantity | items | summary | interval |
|---|---|---|---|---|
| B1-beh | top-1 next token ∈ first-token ids of {" "+target, target} at the last prompt token (prompt = `item.prompt.rstrip(" ")`) | lens-eval sets where `target` is the next token: multihop 50, multilingual 54, order-ops 55 (159) | accuracy | item bootstrap, 2000 |
| B2 | MMLU cloze, 5-shot, per-token-mean log-likelihood argmax over the 4 option texts | `matrix_items.mmlu_eval("discovery")` 285, `("confirmation")` 285 | accuracy | item bootstrap |
| B3 | wikitext-2 test perplexity, BOS-prefixed non-overlapping 2048 windows, 120k tokens | fixed | ppl | window bootstrap |
| B1-int | per-layer rank of each intermediate (min over its two surfaces) under a lens; pass@k(band) = fraction of intermediates with min-over-band rank ≤ k | all six sets (357) | pass@10 primary; pass@1, pass@25 reported | item bootstrap |
| ROT | cosine between parent and child J-lens vectors for the same token, per layer, over the 5,000 most frequent fit-corpus tokens | hop | median per layer | token bootstrap |
| TRACE | δ̄_{ℓ,j} = mean over 200 held-out wikitext sequences of (h_child − h_parent) at positions j = 1..5 after BOS; J-lens and logit-lens readout of δ̄; relevance = fraction of top-25 tokens in `ROBOT_VOCAB` | hop | relevance at the best (ℓ, j) | sequence bootstrap |
| I1 | B1-beh, B2 on the child with the parent's `ln_f` and `lm_head[:151936]` | hop | R_head = (acc_I1 − acc_C)/(acc_P − acc_C) | item bootstrap |
| I2 | B1-beh, B2 on the child with u_ℓ = δ̄_ℓ/‖δ̄_ℓ‖ projected out at every band layer and position (δ̄_ℓ pooled over j = 1..5) | hop | R_trace; R_rand over 8 random-difference vectors | item bootstrap |
| I3 | on items the child answers wrong while its J-lens ranks the intermediate ≤ 10 in the band: lens-coordinate swap intermediate → alternative at α = 1, all positions, band layers; Δ = (logit of the alternative's target − logit of the original target), swapped minus clean | hop | live rate = fraction with Δ ≥ τ_live; hallucination rate = 1 − live | Wilson 95 % |

Pairing: by item hash across checkpoints and arms. Same instance through every arm.
Derived: L_beh = (acc_P − acc_C)/acc_P and L_int = (pass_P − pass_C)/pass_P on the confirmation half,
child's own J-lens with the child's own unembedding. A parent-lens reading of child activations
(J_parent, W_U parent) is reported beside it.

## 3. Design and instruments

**The decisive experiment** is the pair job on the losing hop: B1/B2 clean, I1, I2 with its control, and
the band profile. Its four outcomes force different rows of §11. Everything else corroborates.

Order follows Nanda's rule "obvious thing first": prompting (W1) → head transplant (I1, cheapest
intervention) → logit-lens profile → J-lens only where the logit lens is uninterpretable → trace → swaps.

**NEW / REUSED ledger** (every line verified against the tree at freeze; principle 13).

| module | status | role | binds to |
|---|---|---|---|
| `infra/pg/matrix_models.py` `_load_model`, `hf_files`, `shared_prefix`, `_build_pin_venv`, `ensure_transformers_pin` | REUSED | loading, snapshot resolution, vocab prefix, 4.57.1 venv re-exec | `KNOWN` (add C3, C5, C6 rows with Hub shas) |
| `infra/pg/matrix_forward.py` `TextForward`, `lm_anatomy`, `content_position_ids` | REUSED | the forward condition; anatomy table has `molmo2` and `molmoact2` entries | `Forward.next_token_logits`, `continuation_logprobs` |
| `infra/pg/text_eval.py` `clean_text_perplexity`; `format_readouts.K` semantics via `matrix_items.mmlu_eval` | REUSED | B3, B2 | signatures re-read at freeze |
| `jlens` @ `581d3986` (`pip install git+…@sha` in-job) | REUSED (external) | `fit`, `JacobianLens`, `ActivationRecorder` (handles tuple block outputs) | `LensModel` protocol: `n_layers, d_model, layers, encode, forward, unembed` |
| `infra/pg/stagediff_models.py` | NEW | roster table, `REPO_PIN`, `load_ckpt(id) → member dict` (via `_load_model` + `TextForward`), `assert_shared_prefix` | `matrix_models.assert_member` |
| `infra/pg/stagediff_lens.py` | NEW | `AnatomyLensModel` (LensModel over `lm_anatomy`; `unembed = lm_head(ln_f(h))[:, :151936]`), corpus builder (hashed), `fit_lens`, `logit_lens`, `rank_profile`, `pass_at_k`, `lens_vector_cosine`, `parent_lens_readout` | `jlens.fitting.fit`, `jlens.lens.JacobianLens` |
| `infra/pg/stagediff_items.py` | NEW | loads the six `lens-eval-*.json` (sha256 each), surfaces, discovery/confirmation split (`random.Random(1337)`, 50/50 within set), `ROBOT_VOCAB` (hashed), derangement for I3 | `matrix_items.item_hash` recipe |
| `infra/pg/stagediff_interv.py` | NEW | `transplant_head`, `trace_vectors`, `random_diff_vectors`, `project_out_hook`, `coordinate_swap_hook`; sample capture | `lm_anatomy` paths |
| `infra/aws_pg/jobs/stagediff_battery.py` | NEW | one checkpoint: B1-beh, B2, B3, logit-lens B1-int; `--smoke` | `--ckpt C0..C6 --out` |
| `infra/aws_pg/jobs/stagediff_fit.py` | NEW | one checkpoint: J-lens fit, B1-int (J-lens), band stats, TRACE activations bank, `lens.pt` to S3 | `--ckpt --n-seqs 64 --seq-len 128 --dim-batch 8` |
| `infra/aws_pg/jobs/stagediff_pair.py` | NEW | one hop, parent + child resident: ROT, parent-lens readout, TRACE, I1, I2, I3 | `--hop H5 --parent-lens s3://… --child-lens s3://…` |
| `infra/aws_pg/jobs/stagediff_preflight.py` | NEW | known-number gate (§9.1) | `--released neuronpedia/jacobian-lens qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt` |
| `scripts/stagediff_verdict.py` | NEW | offline: frozen rules over banked `metrics.json`, prediction grid, figures, registry | laptop, JSON only |

Every NEW module has `_dryrun()` on stub tensors (a 4-layer stub via `matrix_forward.stub_text_model`)
that writes one right and one wrong sample and runs the intervention hooks.

## 4. Data

| set | source | n | split | hash |
|---|---|---|---|---|
| lens-eval | `anthropics/jacobian-lens` `data/evaluations/*.json` @ `581d3986` | 357 (50/54/55/52/96/50) | 50/50 discovery/confirmation within set, `Random(1337)` | sha256 per file at freeze |
| MMLU | `cais/mmlu` (S3 cache) via `matrix_items.mmlu_eval` | 285 + 285 | as banked by `matrix_items` | manifest hash |
| wikitext fit corpus | `Salesforce/wikitext` `wikitext-103-raw-v1` train (S3 cache), 64 sequences × 128 tokens, seed 0, documents ≥ 200 tokens | 64 | fit only | sha256 of token ids |
| wikitext trace corpus | `wikitext-103-raw-v1` validation, 200 sequences × 32 tokens, seed 0 | 200 | TRACE only; disjoint from fit by split | sha256 |
| wikitext ppl | `wikitext-2-raw-v1` test | 120k tokens | B3 | as `text_eval` |
| ROBOT_VOCAB | hand list written before W2 from MolmoAct2 paper §4 vocabulary (robot, gripper, arm, action, grasp, pick, place, joint, trajectory, camera, wrist, LIBERO, DROID, torque, …), single-token in the shared prefix | ≤ 60 | TRACE relevance | sha256 |

Contamination: lens-eval prompts are checked for substring presence in the fit and trace corpora
(CK-4). Forward-condition parity: identical tokenized ids across checkpoints for every prompt are
asserted (shared tokenizer prefix); the Molmo processor's `insert_bos` is bypassed by using the text
tokenizer, and BOS presence is asserted equal across checkpoints.

## 5. Controls, each tied to a claim

| control | type | claim it guards | pass condition |
|---|---|---|---|
| Neuronpedia `Qwen3-4B_jacobian_lens.pt` vs our fit on `Qwen/Qwen3-4B` | positive (harness) | the fitting harness is right | §9.1 |
| swap on the parent, items it answers right | positive | I3 can move an answer at all | top-1 flip rate ≥ 0.20 else I3 VOID |
| two lens fits on C0 from disjoint 32-sequence halves | seed / instrument floor | pass@k and ROT are stable | sets τ_floor (§6.1) |
| position-shuffled intermediates (rank of item i's intermediate on item π(i)) | shuffle | pass@k above chance | pass@10_shuffle ≤ 0.05 else band VOID |
| random-difference vectors, ADL construction (parent activations at two random positions), norm-matched, 8 draws | null | I2 and TRACE relevance | R_rand and relevance_null reported on every panel |
| random direction swap, norm-matched | null | I3 live rate | τ_live = 95th percentile of Δ on the parent under random swaps |
| child head vs parent head reading of the same activations | confound | rotation is not unembedding drift | reported side by side, never merged |
| k ∈ {1, 10, 25} | width | the verdict is not a k artifact | direction of L_int agrees at all three, else "width-sensitive" flag |
| H5′ (DROID) | replication | H5 verdict generalises across robot-only fine-tunes | same sign of L_int − ½L_beh and same carrying part |
| Molmo2-VideoPoint-4B (sibling of C1 from an unreleased shared pre-train) | exploratory | narrow non-robot fine-tune trace | reported only, no rule |

## 6. Frozen decision rules

Thresholds marked ⟨set at freeze⟩ are computed on control data in W0/W1 and written here with their
artifact before any hop past H1 is unblinded.

6.1 **Floor and phenomenon.** τ_floor(readout) = max(2·SE_boot, |Δ| between the two C0 lens fits) ⟨set
at freeze⟩. τ_phen = 0.05 absolute accuracy. A hop **loses** if Δacc(B1-beh, confirmation) ≤ −τ_phen
with 95 % CI excluding 0, or ΔB2(confirmation) ≤ −τ_phen with CI excluding 0. If no hop loses → H0;
H1/H2 are VOID; the trace arm and ROT still run and report.

6.2 **Primary losing hop** = the hop with the largest |Δacc| among H3, H4, H5, H5′ that loses; ties by
B2. H1 and H2 are pre-registered as install-and-rehearse hops and are reported, not adjudicated.

6.3 **H1 vs H2** on the primary hop, confirmation half, k = 10, child J-lens: H1 if the upper 95 % CI of
L_int < ½·L_beh; H2 if the lower CI of L_int ≥ ½·L_beh; otherwise UNDECIDED, reported as such.

6.4 **Which part carries.** R_x "carries" if R_x ≥ 0.25 and R_x − R_rand ≥ 2·SE (for I1, R_rand is
replaced by the transplant of a same-shape random orthogonal rotation of the parent head, 1 draw).
None carries → "distributed". Reported for B1-beh and B2 separately; the headline is B1-beh.

6.5 **Bias-term verdict.** Trace **present** if relevance − relevance_null ≥ 0.20 at the best (ℓ, j) on
the child lens. Present and R_trace < 0.25 → HB. Present and R_trace carries → H1b.

6.6 **I3.** Positive control ≥ 0.20 flip rate on the parent, else VOID. Hallucination rate reported with
Wilson CI for parent and child; no threshold decides anything.

6.7 **Band** = block outputs 12..31 of 36 (33 %–89 %), motor = 32..35, fixed now from the paper's
L38–L92. If the C0 profile's kurtosis onset differs by more than 4 layers, the a-priori band still
decides; a re-derived band is reported as a labelled exploratory reading.

6.8 **VOID stamps.** A readout is VOID when its positive control did not fire, its samples are missing,
or its instrument floor could not be computed. A VOID readout is reported as VOID, never as a null.

## 7. Statistical plan

- Every number: paired item bootstrap, 2000 resamples, 95 % percentile interval; rates with Wilson.
- Multiplicity: BH at q = 0.10 over the six hop phenomenon tests (6.1). The H1/H2 test is one test on
  one hop. H5′ is a replication, reported as consistent or inconsistent, not pooled.
- Effect size against the null: every R_x and relevance is reported beside its matched control.
- Stability: two lens fits on C0 (disjoint corpora) bound instrument noise; the fit-size sweep
  (16/32/64 sequences) on C0 is reported as convergence.
- Discovery half is used only for sample checks and exploratory profiles. Confirmation numbers are the
  headline. Nobody tunes on confirmation.

## 8. Threats to validity

| threat | effect | mitigation |
|---|---|---|
| Text-only forward on Molmo2/MolmoAct2 classes untested (no green cell found in S3) | everything downstream | Phase 2 load-and-forward gate per class; pivot P2 (§14) |
| Unembedding drift (C5 retunes `ln_f`, `lm_head`; MolmoAct2 vocab 154,624) masquerades as rotation | ROT, B1-int | parent-head reading of the same activations; shared-prefix slicing |
| Lens fit on web text for a robot-shifted model | J-lens band content | logit lens as J = I baseline on every profile; fit-size sweep |
| pass@k is a lens artefact | L_int | shuffle control; both lenses; two surfaces |
| Trace projection removes generic content, not the trace | R_trace | norm-matched random-difference control (8 draws); report R_rand |
| Head transplant helps because the child head is simply worse-calibrated | R_head | random-rotation head control; B1-int under the transplant reported |
| "Suppressed not deleted" is published (2311.12786, 2505.16831, 2501.13453) | novelty | claim is localization by layer and by weight component with interventions on one lineage; cite all three |
| Robot framing reads as a pet interest | reception | headline names the post-training stage; robot named once as the setting |
| n = 159 for B1-beh | power | B2 (285/285) is the second phenomenon readout; τ_phen = 0.05 needs SE ≈ 0.04 at n = 159, so the CI rule can fail to fire on small losses — reported |
| Qwen3-4B-Instruct-2507 as C0 | hop H1 | model card names it; `shared_prefix` and per-layer ‖ΔW‖/‖W‖ vs C1 banked as a bind |

Report every headline as value ± statistical (bootstrap) ± systematic (fit-size sweep, head variant).

## 9. Runbook and blind protocol

9.1 **Preflight (principle 12).** `stagediff_preflight`: fit our lens on `Qwen/Qwen3-4B` (Hub, 8 GB,
in-job download) with 64 × 128 wikitext sequences; load
`neuronpedia/jacobian-lens/qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt` and its
`config.yaml`. Gate: median over layers 8..34 of the per-layer cosine between our `J_ℓ` and theirs
≥ 0.80 AND top-1 readout agreement on 200 held-out wikitext positions ≥ 0.70 at layers ≥ 18. Fail →
stop, fix the harness, re-run. VOID if the released config names a different base model.

9.2 **Waves** (fresh S3 prefix per attempt: `results/stagediff/<wave>/<cell>/<attempt>`).

| wave | cells | instrument | gate to pass |
|---|---|---|---|
| W0 substrate | seed C3, C5, C6 (CPU m7g.medium); dry-runs; `stagediff_battery --smoke` on C0 (24 items); preflight 9.1 | all NEW modules | dry-run green with samples; smoke exit 0; 9.1 passed; samples opened and logged |
| W1 battery | C0..C6, text-only, full B1/B2/B3 + logit-lens B1-int | `stagediff_battery` | every cell STATUS exit=0; first-batch samples checked; τ_floor set; phenomenon rule evaluated on the **discovery** half only for the journal, confirmation sealed |
| W2 fits | C0 (two halves), C1..C6 | `stagediff_fit` | `lens.pt` banked; late-layer `diag(J) ≈ 1`; shuffle control ≤ 0.05; band stats |
| W3 pairs | H5, H5′, primary hop if different, H1 as reference | `stagediff_pair` | positive controls fired; samples per arm and per dose |
| W4 unblind | `stagediff_verdict` on banked JSON | offline | predictions logged in `JOURNAL.md` before the confirmation half is read; grid filled once |

9.3 **Blind protocol.** Confirmation-half numbers are computed by the jobs but not read until W4.
`stagediff_verdict` refuses to run unless `JOURNAL.md` contains a `PREDICTIONS` entry recorded before
any W3 artifact exists.

9.4 **Sessions** (executor context is bounded; a session ends at a wave boundary after writing
`handoff/S<n>.md`: ledger state, open jobs, exact next action, resume steps). S1 = W0. S2 = W1 + gate.
S3 = W2. S4 = W3 + W4. S5 = closeout and write-up. The first line of every status report is
run/unrun/parked over the full cell roster.

9.5 **No questions mid-run.** Every fork is resolved in §14. Anything the run needs and cannot derive is a
spec defect to fix before freeze.

9.6 **Checker subagents.** Non-blocking, read-only, limited-scope sanity checks run in parallel at every
gate and after every wave; briefs, spawn points and report format in `checks/CHECKERS.md`. The executor
reads reports at the next gate; a FLAG on a load-bearing item becomes a journal entry and takes its §14
response.

## 10. Artifacts

- `out/metrics.json` (incremental, temp + `os.replace`), `out/per_item/<readout>_<arm>.json`,
  `out/samples/<readout>__<arm>.jsonl` (prompt as tokenized, top-1 token and p, both surfaces, scored
  candidates, gold, correct flag; ≥ 1 right and 1 wrong per readout × arm; the same item through every
  intervention arm), `out/controls.json`, `out/manifest.json` (repo shas, config sha256, tokenizer
  sha256, item hashes, env pins, git SHA, instance type), `out/events.jsonl`, `out/lens.pt` (fp16).
- Registry `studies/stagediff/registry.json`: every figure and number → script, input hashes,
  DISCOVERY | CONFIRMATORY.
- Figures (PNG + PDF, regenerated after any correction): F1 battery by checkpoint with floors; F2 layer
  profile of intermediate rank, parent vs child, both lenses, band shaded; F3 recovery fractions
  R_head, R_trace, R_rand with intervals; F4 trace readout with null relevance; F5 ROT by layer under both
  heads; F6 I3 live rates with the parent's positive control.
- Journal `JOURNAL.md`: one entry per milestone; predictions before unblinding; never backfilled.

## 11. Prediction grid (filled once, at W4)

| readout | prediction (written before W3) | observed (confirmation half, unblinded 2026-09-05T05:36Z) | verdict |
|---|---|---|---|
| phenomenon per hop (H1..H5′) | H5, H5′ lose; H4 does not (VLM mix + insulation); H3 small | ΔB1-beh: H1 -0.041, H2 -0.041, H3 -0.055, H4 -0.068, H5 -0.096 (p_hop 0.041, BH no), H5′ -0.123 (p_hop 0.012, BH yes); B2 never passes | H5′ as predicted; H5 misses BH by the multiplicity margin; H4, H3 as predicted |
| L_int vs ½·L_beh at the primary hop | H1: L_int < ½·L_beh | J-lens VOID (C4, C6 band read-outs void); logit-lens L_int 0.036 [-0.116, 0.183] vs ½·L_beh 0.205 | VOID on the J-lens; H1 on the secondary lens |
| R_head | ≥ 0.5 (head and norm retuned at C5) | H5: ΔW = 0 (LIBERO head rows unchanged) → R = 0; H5′: +0.56 [+0.00, +1.60], control +0.11 | not carried (rule); point as predicted at H5′ only |
| R_trace vs R_rand | trace present; R_trace < 0.25 (HB) | relevance 0.00 vs null 0.00 (no robot trace); R_trace -1.11 vs R_rand -0.12 | trace absent; projection deepens the loss |
| ROT in band, parent head | median cosine ≥ 0.9 | 0.938 (H5′), 0.923 (H5); 0.67 at H1 | as predicted at the freeze; *corrected 2026-09-06 (§15.20 D4/D5): the prediction has no room — the identity pair (E2) scores 0.984, band 0.951–0.997 — the reading with room is the rotation 1 − median against §6.1's floor 0.0155: measurable at H4, H5, H5′* |
| I3 hallucination, child vs parent | child higher | H5′ child 0.69 (n 13) vs parent 0.875 (n 8); H5 child 1.00 (n 6) | differs at H5′, holds at H5; n single digits |
| H5′ replication | same signs | same ΔB1 sign, same "distributed", same secondary-lens H1, same ROT; head differs (0 vs 1.6 %) | consistent on the adjudicated readouts |

## 12. Compute budget

Primary lane: `./infra/aws_pg/pg`, on-demand `g6e.2xlarge` (1× L40S 48 GB), quota 4 concurrent,
profile `fuelos`, region `us-east-1`, fresh prefix per attempt, `--weights` selective sync, `--budget-min`
on every run, `pg audit` after every launch. Pins: C1, C2 re-exec under `/opt/pg/venv-tf4.57.1`
(built in-job once per instance, ≈ 5 min); C0, C3..C6 on the AMI's 5.9.0. `jlens` is pip-installed
in-job from the pinned commit into whichever venv runs the job.

| stage | cells | GPU-h each (est.) | GPU-h | wall at 4 concurrent |
|---|---|---|---|---|
| W0 seed (CPU) | 1 | 1.0 h m7g.medium | 0 | 1 h |
| W0 smoke + preflight | 2 | 0.3, 1.5 | 1.8 | 1.5 h |
| W1 battery | 7 | 0.3 (+0.1 sync, +0.1 pin) | 3.0 | 1 h |
| W2 fits | 8 | 1.2 (64 seq × 128 tok, d = 2560: ≈ 5 PFLOP per sequence, ≈ 45 s on L40S) | 9.6 | 2.5 h |
| W3 pairs | 4 | 0.6 | 2.4 | 0.6 h |
| contingency 30 % | | | 5.0 | |
| **total** | 22 | | **≈ 22 GPU-h** | ≈ 7 h wall, ≈ 1 h human attention per wave |

The fit estimate is derived, not measured; the smoke on C0 measures it and W2's `--budget-min` is set
from that measurement.

**Lane rule (amended 2026-09-05 by the user, replacing the vast.ai gate).** The lane for every cell is the one
with the shortest expected wall clock for the REMAINING critical path, decided per wave from measured numbers
(per-prompt fit seconds, per-cell overhead, slots available, setup cost of a lane not yet used) and written in
the journal with the numbers. The former gate (vast only on a > 30 min AWS capacity failure or a > 12-cell W2)
is deleted; AWS on-demand and vast.ai (image `shackleton:mdl-v1`, rent-time code tar, `weights_mode: "s3"`
naming only the cell's model dir, H100-class query, `max_billed_h: 2`, `load_backstop_min: 30`, one cell per
rental) are both live options. Duplicating a cell on two lanes to take the first finisher is allowed when the
second lane's cost is minutes; the artifact of record is the first `STATUS exit=0`.

## 13. Literature record (queries and status)

Done: "Jacobian lens" vision-language model / VLA / multimodal (no hits on 2026-09-04; CK-9 on 2026-09-05
found one prior VLM application — the LessWrong post "Reading into VLM hallucinations using the Jacobian
lens", LLaVA-1.5-7B, frozen model, no VLA, no capability-loss claim — so the secondary novelty is narrowed to
"first J-lens reading of a VLA text tower / of a robot-fine-tuned lineage"; §15.10);
"Activation Difference Lens" narrow finetuning traces (2510.13900 read §3–§5, App. E.2 reaches
domain-adapted VLMs with weaker traces); MolmoAct2 initialisation and recipe (2605.02881 §2.2, §4.3
read); depth probes Molmo2-ER → MolmoAct2-LIBERO (2608.08904: floor and cliff, depth only).
Inherited from the prior audit, to be re-read for the specific claim before citing: 2311.12786,
2505.16831, 2501.13453 (suppressed not deleted); 2506.00688 (MCQ vs cloze); 2607.14280 ("linearly
decodable but not linearly steerable" — read in full before W3, it bears on I3).
To run before freeze, under the field's terms: "logit lens vision-language-action"; "tuned lens VLA";
"output head drift fine-tuning"; "unembedding change catastrophic forgetting"; "late-layer suppression
multimodal fine-tuning"; "model diffing vision-language-action"; "language degradation VLA mechanism".

## 14. Pre-mortem and pre-specified responses

| failure | response |
|---|---|
| No hop loses (H0) | Report the null with floors. Run W2/W3 trace arm and ROT anyway; the headline becomes the bias-term question. Drop I1. |
| Text-only forward fails on a Molmo class | P2: read C1..C6 through `Molmo2Forward` with the blank image; C0 stays text; report the shell cost on C0-vs-C1 and never compare across shells. |
| Pin venv build fails for 4.57.1 | Lineage truncated to C0, C3..C6; H1, H2 parked; state it. |
| Fit OOM or NaN | dim_batch 4, seq 64, 32 sequences; if still failing, logit-lens-only study; J-lens arms VOID. |
| Preflight 9.1 fails | Stop. Fix the adapter (anatomy paths, BOS, dtype). No W2 until green. |
| Swap positive control < 0.20 on the parent | I3 VOID; hallucination rate not quoted; "linearly decodable, not steerable" cited. |
| AWS capacity fails > 30 min in W2 | vast rule (§12). |
| A checker FLAGs a load-bearing readout | Journal entry; re-run that cell with a fresh prefix; if the flag stands, the readout is VOID. |
| Time budget hits 16 h before W3 | W3 runs H5 only; H5′ and H1 parked and listed as unrun. |

## 15. Amendment log (dated; entries 1–16 before the freeze tag; 17–19 after the tag and before the unblind, each stamped; entry 20 after the unblind — a review addendum, exploratory, no rule changed)

Each line: what the draft said → what the code does, and why. Rules in §6 are unchanged unless named here.

**2026-09-04 (S1, before any GPU minute)**

1. **Item counts (§2, §4).** The six files at `581d3986` hold 93/107/55/102/98/96 items (551; poetry has one
   exact duplicate prompt, dropped after its first occurrence → 550), not 50/54/55/52/96/50. Frozen rules,
   written before the first forward: *scorable intermediate* = ≥ 1 single-token surface among {" X", "X"}
   (ids < 151 936) over its synonyms; **B1-int item** = ≥ 1 scorable intermediate (538); **B1-beh item** =
   `target` with ≥ 1 single-token surface (167: multihop 85, multilingual 50, order-ops 32), top-1 ∈ those
   ids; the first-token match over all 255 target items is banked as the secondary `correct_first` readout.
   The 50/50 split is by `Random(1337)` over the FILE order of each set, independent of any tokenizer.
   Readout positions follow the upstream README (token before `target`; poetry = last newline token;
   association/typo = final token). Order-ops synonym table and `ROBOT_VOCAB` (73 single-token words; the 11
   multi-token words of the hand list were dropped BEFORE freezing) are in `stagediff_items.py`, hashed.
2. **BOS rule (§2 forward condition).** Every tokenizer of the lineage is a Qwen2Tokenizer that adds no
   special tokens; the Molmo2/MolmoAct2 processors insert `bos_token_id` = 151 645 (`<|im_end|>`) before
   every input. C1..C6 are run with that id prepended, C0 and P0 without (never trained with one). BOS
   presence is therefore equal within every adjudicated hop (H3, H4, H5, H5′) and differs at position 0 for
   H1 only, which is reported, not adjudicated (§6.2). `--bos-ablation` banks B1-beh/B2 under the other
   setting. TRACE positions are content tokens 0..4 (= "j = 1..5 after BOS" when a BOS is present). B3 runs
   through `text_eval.shell_text_perplexity` (the shell's own encoder; on Qwen3 the first target of each
   window is unscorable and dropped, recorded per artifact) rather than `clean_text_perplexity`, which
   asserts a BOS token Qwen3 does not have.
3. **I1 control (§6.4).** "Random orthogonal rotation of the parent head" would install garbage and every
   transplant would beat it. The control is the SAME-NORM random change: W_C + (W_P − W_C) Q and
   γ_C + (γ_P − γ_C) Q, Q a random orthogonal d×d matrix, 1 draw. R_rand for I2 is the mean over the 8
   norm-matched random-difference draws with its SE; each draw is banked.
4. **I3 alternative (§2).** The derangement partner may carry the same intermediate key (order-ops items share
   "5"); the swap walks the derangement cycle to the first partner with a different key and skips (counts)
   an item whose whole cycle shares it. Positive control gains an informativeness clause: flip rate under the
   swap must exceed the flip rate under the norm-matched random-direction swap by 0.05 (else VOID), and
   n ≥ 20. The swapped token is the intermediate's id with the lowest band rank under the model's own lens;
   Δ uses the first single-token surface of each target. The parent's swap loop runs on ALL its strict-target
   items: its correct items give the positive control and τ_live, its wrong-but-seen (rank ≤ 10) items its
   own hallucination rate.
5. **Shuffle control and preflight (§5, §9.1).** Both gain the missing side: shuffle pass@10 ≤ 0.05 AND
   real − shuffle ≥ 0.10 AND n ≥ 20, else the band readout is VOID; the preflight passes only if our lens
   also agrees with the released one MORE than the identity lens does at layers 18..30 (else the comparison is
   void: both near identity). Agreement positions = second half of each of 20 held-out 32-token windows.
6. **NEW/REUSED ledger (§3).** `jlens` is VENDORED verbatim at `581d3986` (`infra/pg/vendor/jlens`, sha256
   per file in `VENDOR.md`): the package pins `transformers>=5.5`, which a pip install would pull into the
   4.57.1 venv. `stagediff_models.py` holds its own pinned roster (shas: C3 `a05effca`, C5 `0d24a92b`,
   C6 `d8c1abd8`, P0 `Qwen/Qwen3-4B@1cfa9a72`) and mirrors `_load_model` instead of adding rows to
   `matrix_models.KNOWN`, whose facts audit spans every other study on the branch; it reuses `HF_ALLOW`,
   `shared_prefix`, `vocab_sha256`, `_build_pin_venv`, `PIN_VENV_PROBE`. `stagediff_stats.py` (bootstrap,
   Wilson, BH) and `stagediff_bank.py` (metrics/per-item/samples/events/manifest) are two more NEW modules.
   The pair job takes `--parent-fit/--child-fit` S3 prefixes (lens + banks); C0's lens is the exact merge of
   its two 32-sequence halves (`JacobianLens.merge`), so `fit-C0` is not a separate cell.
7. **Data (§4).** The S3 dataset cache holds only `wikitext-2-raw-v1`; the fit and trace corpora download
   `wikitext-103-raw-v1` from the Hub in-job (`hf_online_setup`). The parent-lens reading of child
   activations is done by transplanting the parent head into the resident child around the readout
   (exact by construction, no second unembedding formula).
8. **W0 (§9.2).** Besides smoke-C0 and the preflight, W0 runs two pipeline cells that gate the two untested
   classes: smoke-C4 (MolmoAct2 on 5.9.0) and smoke-C1 (Molmo2 under the 4.57.1 venv), each `battery --smoke`
   then `fit --smoke` (2 sequences, dim_batch 32; the per-prompt time sets W2's budget).
9. **Shared prefix = 151 669, not 151 936 (§0 terms, §2).** Measured 2026-09-04 from the three tokenizer files:
   Qwen3-Instruct-2507 defines 151 643 BPE tokens + 26 specials (ids ≤ 151 668); Molmo2-ER appends its 281
   extra tokens at 151 669+ and replaces none; MolmoAct2 appends at 151 669+ (`<setup_start>`). 151 936 is the
   embedding/`lm_head` row count, whose rows 151 669..151 935 are unused in Qwen3. Every argmax, rank,
   top-k and the I1 transplant slice use `V_SHARED = 151 669`; each job banks `prefix_vocab_sha256` over those
   ids and the verdict asserts it equal across checkpoints. The first W0 attempt (`w0/*/1`) died on exactly
   this assertion at load (`vocab lacks 267 ids below 151936`) before any readout; attempt `/2` is the record.
10. **Novelty wording (§1, §13), from CK-9 (`checks/reports/prefreeze_CK-9.md`).** No paper makes the primary
    claim. Adjacent work to position against, all TO READ before citing (rows added to `CLAIMS.md`):
    2601.18699 and 2605.20296 (text-only forgetting localization / spectral repair), 2605.30117 and 2603.19233
    (VLA representation diagnostics without a capability-loss attribution), 2412.03467 (merging remedy for
    post-multimodal language degradation), 2509.22195 (VLM2VLA prevention), and the LLaVA J-lens post above.
**2026-09-05 (S1/S2, W0/2, W0/3 and W1/1 responses; still before the freeze tag)**

11. **Trace corpus windows (§4), from W0/2.** `wikitext-103-raw-v1` validation holds 60 articles (the fit job and
    the preflight died on the ≥ 100-document assertion). The 200 × 32-token trace windows are 4 consecutive
    non-overlapping windows per article (articles ≥ 128 tokens, shuffled with seed 0); the fit corpus stays one
    128-token window per train article (28 k articles). Both hashed; `n_docs_used` banked.
12. **`use_cache=False` on every behaviour forward (§2), from W0/2 smoke-C4.** MolmoAct2's remote code resolves
    `use_cache=None` to `config.use_cache`, absent under transformers 5.9.0. The class otherwise loads and runs
    text-only on 5.9.0 (the load succeeded); Molmo2-4B under the 4.57.1 venv passed the whole battery smoke.
13. **Statistics and seal (§7, §9.3), from CK-10 (`checks/reports/prefreeze_CK-10.md`).** One BH family over the
    six hops: p_hop = min(1, 2·min(p_B1-beh, p_B2)), BH at q = 0.10, m asserted (flagged if < 6); a hop LOSES iff
    BH rejects it AND one of its two readouts has Δ ≤ −τ_phen with the 95 % CI excluding 0. τ_live (I3) is the
    95th percentile of the parent's random-swap Δ on its DISCOVERY-half correct items; I3 rates are banked per
    half (discovery in `readouts`, confirmation in `sealed`). Job events print discovery-half counts only.
14. **W1 before 9.1 (§9.2 order).** The battery does not use a fitted lens, so W1 launches once the three class
    smokes (C0 on 5.9.0, C1 on 4.57.1, C4 on 5.9.0) pass; W2 waits for the preflight gate.
15. **In-context tokenization of the target sets (§2 B1-beh, B1-int readout position), from W1/1 bat-C0.**
    Qwen's tokenizer splits digits and puts the preceding space in its own token, so under the draft rule
    (prompt `rstrip(" ")`, target surfaces {" X", "X"}) every order-ops item scored the bare space token: strict
    0/14, first-token trivially right. Frozen replacement: tokenize `prompt_raw + target` once; the prompt keeps
    its trailing space when `ids(prompt_raw)` is a prefix of the joint encoding (digits; the model must emit
    "2" after the space), else the space merged into the target's first token and the prompt is rstripped
    (" Atlantic"). `correct` = top-1 equals the target's single in-context token (136 strict items: multihop
    85, multilingual 19, order-ops 32; discovery 63); `correct_first` = top-1 equals the target's first
    in-context token (all 255). The B1-int readout position on these sets is the last prompt token so defined.
    W1/1 (bat-C0 only) ran under the draft rule and is superseded by W1/2 for every cell; its B2, B3 and
    logit-lens profiles are unaffected but are re-banked with the rest for one code version.
16. **Contamination control tests every prompt (§4), from CK-4 at W1.** The check had a 24-character floor that
    skipped ~150 short prompts (order-ops, short multilingual) while counting them; now every prompt is tested
    and `n_tested`, `n_short` are banked beside `n_hits`. Re-run on every W2 fit cell.
**2026-09-05, AFTER tag `stagediff-freeze-1` (8515b32a, 02:52:58Z) and BEFORE the unblind (05:34Z)** — instrument and lane changes only; §6 untouched (sha256 of §6 identical at the tag and at HEAD, CK-4 W3).

17. **§12 lane rule replaced (user directive; committed 2026-09-04T22:01:14-05:00).** "Always select the fastest option": the vast.ai
    gate is removed; lane choice is by expected remaining wall clock, with the numbers journaled. Compute
    rules are operations, not decision rules: the freeze (§6) is untouched.
18. **I3 pull-back inverse in fp64 (§2 I3), from W3 pair-H1/1 (died 03:58Z); committed 2026-09-04T22:59:49-05:00.** The fp32 inverse of the real C0 lens left
    |J J⁻¹ − I| = 0.18 at band layer 13 (mid-layer J has diag ≈ 0.2 and a wide spectrum) and the job stopped on
    its own tolerance check. The inverse is now computed and checked in fp64 (tolerance 1e-3) and kept in fp32
    for the hook; a layer that still fails takes a pseudo-inverse (rcond 1e-4) and is listed in
    `swap.pinv_layers` with the per-layer condition numbers banked. The parent stage of pair-H1/1 banked clean
    B1-beh 0.556 / B2 0.561 on C0's discovery half, identical to bat-C0/2 — the pair job reproduces the battery.
19. **I3 swap construction (§2 I3), from W3 pair-H1/2 (parent stage read 04:26Z); committed 2026-09-04T23:48:51-05:00 — an instrument replaced on its own positive control.**
    The pull-back through J_ℓ⁻¹ (§15.18) was numerically valid but physically absurd: cond(J_13) = 2.4×10⁸ on
    the real C0 lens, so a final-basis change of one coordinate pulled back into a residual change orders of
    magnitude larger than ‖h‖, and on C0's discovery-half correct items the real swap AND the norm-matched
    random swap each flipped 100 % of answers (flip-to-alternative 0 %) — the control's ceiling clause fired,
    I3 VOID. The swap now acts in residual space on the token's read-out direction v_t = J_ℓᵀ(γ ⊙ W_U[t]):
    h' = h + α·(h·v̂_old)·(v̂_new − v̂_old) at every position of every band layer, bounded by ‖h‖; the random
    control draws an independent unit direction per layer. The Δ, live-rate and τ_live definitions are
    unchanged. pair-H1/2, pair-H4/1 and pair-H5/1 ran the old swap (their I1/I2/TRACE/ROT arms are unaffected
    and identical under the new code) and are superseded by reruns; the verdict reads the latest attempt.

**2026-09-05 (after the unblind at 05:34Z; written 14:40Z after the executor's review, the research director's review and the different-model critic — exploratory; the rules of §6 and the headline they produced are unchanged and are reported with the statements below beside them)**

20. **Review addendum (plan `PLAN_2026-09-05_REMEDIATION.md`, review `results/REVIEW_2026-09-05.md`).** Findings F1–F14, each with
    its artifact; nothing here edits a rule above.
    - **F1 carry clause had no room (§6.4).** SE(R_head) = 0.480 at H5′ (`pairs.H5p.B1-beh.I1.R_se`), so the clause asked for
      R − R_ctrl ≥ 0.96 while complete recovery yields at most 1 − 0.11 = 0.89; for the trace 2·SE = 3.68. The frozen label
      "distributed" is computed and kept as `which_part_carries(B1-beh)_frozen_label`; the reported label is UNDECIDED.
      Absolute counts now sit beside every R (`counts_of_n`: parent 22, child 13, I1 18, I1rand 14, I2 3 of 73).
    - **F2 phenomenon rule: no room and seed-fragile (§6.1, §7).** Floor 0.117 > τ_phen 0.05 (the verdict flagged it; the prose
      had not printed it). At 2000 draws BH's decision at H5′ (p_hop 0.012 vs cut 0.0167) changes with the seed; at 20 000
      draws p_hop converges to 0.019 and no hop is rejected; the exact McNemar test (12 lost / 3 gained, one-sided 0.0176,
      ×2 = 0.035) rejects no hop. `phenomenon_robustness` and `verdicts.H0_status` carry this; the frozen label stands with it.
      The renderer now prints every verdict flag above R1 (standing rule, plan C4).
    - **F3 start-token dependence (§2 forward condition, §15.2).** w5 probes: confirmation strict B1-beh under none / `<|im_end|>` /
      `<|endoftext|>`: C0 0.507 / 0.521 / 0.438, C4 0.370 / 0.301 / 0.397, C5 0.274 / 0.205 / 0.247, C6 0.301 / 0.178 / 0.247;
      hop deltas H5 −0.096 / −0.096 / −0.151, H5′ −0.068 / −0.123 / −0.151, C0→C4 −0.137 / −0.219 / −0.041. The forward
      condition (the processors' token) stands; the sensitivity is an instrument statement and the E1 cells (w6) complete the grid.
    - **F4 the measured quantity may be output-prior flattening.** Mean top-1 probability on the 73 items 0.562 → 0.480 → 0.374 →
      0.217 (C0, C4, C5, C6); share below 0.2: 0.082 → 0.137 → 0.288 → 0.411; lost items go from p_target 0.93–1.00 at C4 to
      0.01–0.11 at C6 with whitespace on top. E1 (w6 `rank-C*`) scores candidate rank and entropy under three start tokens;
      its expectation and refuting observations are in the JOURNAL entry that precedes its launch.
    - **F5 I2's δ̄ is the mean/massive-coordinate direction; the control was not energy-matched (§2 I2, §5).** From the banks:
      projecting unit δ̄ out removes 0.94 (H5′) / 0.22 (H5) of the child's band activation energy, μ_C 0.88 (H5′) / 0.79 (H5;
      added to the review's P3 on CK-7's flag, 15:00Z), a random direction 0.0005; cos(δ̄, μ_C) 0.75 at H5′; coordinate 4 = 257 of ‖μ_C‖ 266 at layer 20. Probe: projecting μ_C itself out
      → 0.000 / 0.014; every δ̄ variant → 0.00–0.055. S-5 is VOID as a trace test; E3 (w6 `i2m-*`) runs energy-matched controls,
      δ̄ ⊥ μ_C, μ_P, PC1, and banks removed energy per direction. *Outcome (17:15Z, w6 `i2m-*`, `i2mb-*`,
      `results/review/perp_axis_*.json`):* at H5 the mean-family controls matched to δ̄'s energy cost the same and δ̄ ⊥ μ_C
      costs no more than random; at H5′ no mean-family match exists (δ̄ 0.94 > μ_C 0.88) and δ̄ ⊥ μ_C is the stream's
      maximum-energy axis orthogonal to the mean (|cos| 0.74–0.95), so no equal-energy control other than that axis exists
      — VOID as a trace test at both hops (S-13). The E3b top-PC control family could not reach the target energy once the
      mean direction is removed (the job stamped itself VOID as designed) and the reading is by inequality.
    - **F6 J-lens power (§6.8, §15.5).** Fit converged at 16 prompts (pass@10 16/32/64: C0 0.248/0.251/0.252 vs logit 0.304; C4
      0.064/0.070/0.068 vs 0.202; C5 0.063/0.065/0.069 vs 0.197; C6 0.112/0.113/0.104 vs 0.195); the released 479-prompt base
      lens scores 0.197 on C0. The J-lens is 0.83–0.89× the logit lens on C0–C2 and 0.33–0.53× on C3–C6 on the confirmation half
      (0.85–1.01× and 0.28–0.63× on the discovery half; `review.lens_ratio_jlens_over_logitlens`; CK-7 15:00Z: the first print mixed halves). L_int stays VOID on the
      J-lens; the logit-lens reading is secondary, as frozen.
    - **F7 ROT unfloored (§2 ROT).** No identity-pair value existed; E2 (w6 `rot-floor-C0`) computes the frozen statistic between
      fit-C0a and fit-C0b on C0. Until it lands ROT readings are stamped UNFLOORED.
    - **F8 TRACE: no power and prefix-only (§2 TRACE, §5).** Relevance 0 at every cell for δ̄ and for every null draw (flags); the
      readout cannot see the added rows above 151 669. HB is VOID. E3 adds μ_P beside μ_C and full-vocabulary relevance.
    - **F9 I3 naming (§2 I3).** Flip-to-alternative ≤ 0.08 on every side: the swap ablates the old read-out direction and does not
      install the new one. Rates are reported as ablation flip rates; n 6–13 decides nothing (§6.6 unchanged).
    - **F12 prose did not print the verdict's flags** — fixed by the standing rule (plan C4). **F13** full-vocabulary argmax lands on an
      `<action_N>` row for ≤ 3 % of prompts at C6, 0 % at C0/C4 (w5). **F10/F11** (hour ledger, reading) are the user's and the
      write-up's, tracked in the plan.
    - **Item count correction for E1** (14:30Z, before launch): only the three target sets carry a next-token target, so E1 runs
      on 255 items (136 strict), not 674 as the plan's first draft said.
    - **Third review (director, 2026-09-05 20:14 CDT; entries written 2026-09-06 01:30Z).** (D1–D3) The H5′ E3 label "VOID by
      construction" rested on a 0.7 cosine threshold in the verdict script, not on a rule of §6; `results/review/perp_axis_H5p.json`
      shows a mean-removed PC1 with equal band-mean energy (0.0674 vs 0.0668, reaching it at layers 23–31), and the E3b matcher
      interpolated downward from a random base, so it could not reach the target. The label is now "VOID: matched control not run"
      until E3c (`w6/i2mc-H5p/1`, `w6/i2mc-H5/1`: control families = the mean-removed PC1 and the most energetic axis orthogonal to
      both μ̂_C and δ̄ ⊥ μ_C, matched per layer or per band) lands; the cosine branch is removed. The bank analysis also shows that at
      H5′ δ̄ ⊥ μ_C is a first-position shift (position 0 carries a median 0.99 of Σ_j(δ̄_j·v̂)² over the band, on coordinates 0, 3 and
      396); the "max off-mean axis" (uncentred, all positions) and the centred PC1 of positions 1–4 are different objects and are named
      as such. (D4) The "measurable rotation" rule (hop median below the identity band's minimum) was the script's, not §6.1's; the
      verdict now banks three readings and §6.1's floor — max(2·SE, 1 − identity median) = 0.0155 — decides: measurable at H4, H5 and
      H5′; the script's and the band-minimum readings say H5 and H5′ only. (D5) The §11 ROT cell above is corrected with a dated note;
      grid cells render numbers. (D6) A strict-loss clause decided by less than one item in EITHER direction is UNDECIDED (H5′ without
      a start token: −0.074 [−0.154, +0.007]). (D7) The summary's E1 sentence names the clause that decides (one cell of six) and the
      one that does not. (D8) `review.definitions` names the two cosines with μ_C (positions 1..4, probe: +0.75; positions 0..4, E3:
      +0.96) and the removed-energy keys; the prose cites `review.i2_matched.H5p.energy`. (D9) The E1 sample writer kept the strict
      `correct` field but selected on the candidate readout without saying so; the job now names the selection key and banks a strict
      pair; for the landed cells strict pairs are derived offline into `samples_derived/` from per-item vectors and prompts banked
      under the same start token (available for every checkpoint and convention except C1–C3 under `<|endoftext|>`, where no cell
      banked a prompt). (Header) The sentence of this section's header that said "none after the unblind" was rewritten on
      2026-09-05 to admit entry 20; that edit touched frozen text and is recorded here. Reproducibility: the E1 cells reproduce W1
      item for item on C1 and C3 and differ on one order-ops item at C2 (a near tie, top-1 probability 0.31 vs 0.29).
    - **Fourth review (director, 2026-09-06 11:30 CDT; written 18:05Z, E3d cells running).** (D1) The LIBERO E3c reading is a
      measured negative, not a VOID: four structured control families matched δ̄ ⊥ μ_C's energy (0.036), two of them orthogonal to
      δ̄ ⊥ μ_C by construction (as-run |cos| 0.01), and all twelve paired intervals exclude 0 with the controls costing more; the
      residual-direction reading is refuted at LIBERO. (D2/D8) The DROID sentence "no orthogonal control can reach that energy" held
      only because the orth family was also constrained orthogonal to μ̂_C — a design choice now stated with every family; μ̂_C itself
      is orthogonal to δ̄ ⊥ μ_C and reaches any target, so E3d (`w6/i2md-H5p/1`, `w6/i2md-H5/1`; base μ̂_C with r̂ ⊥ μ̂_C and
      ⊥ δ̄ ⊥ μ_C, per-layer matched, three draws; expectation in the JOURNAL before launch) decides between a null and a residual
      direction at DROID; until then DROID reads UNDECIDED, and the orth family's 0.039 / +0.037 [−0.015, +0.088] is printed beside
      the PC1 control. (D3) The clause rule is symmetric and interval-based on both branches. (D4) The probe stamps VOID per family.
      (D5) "Matched at every layer" holds for the layer-matched families only; band-matched ones deviate per layer by up to 0.06
      at LIBERO and 0.07 at DROID — derived in the verdict from the arms' banked per-layer energies (`max_abs_layer_deviation`;
      the E3c cells did not bank it themselves — CK-7 review-4, 18:35Z). (D6) An unmatched family sits at θ = 0 and its draws coincide; the number of distinct draws is banked and printed.
      (D7) The derived strict E1 pairs exist (`results/w6/rank-C*/1/out/samples_derived/`, 21 files, tracked since 731e621a) and are
      now keyed in `review.e1_strict_samples_derived` and named in RESULTS. (D9) The cosine printed for a control is the as-run
      direction's (LIBERO PC1 family 0.22–0.27, not the base's 0.44).
21. 2026-09-06 (after the unblind; wording, no rule changed) — correction of record: the trace banks' "position 0" is the first
    content token after the start token (`capture`: `idx = p + bos_offset`), not the start token; the start-token state was never
    banked. Every "first-position" / "position-0 shift" sentence in RESULTS R3, the REVIEW (D3, P3) and CLAIMS S-13 refers to
    that token; the REVIEW's "(its content position 0 is the sink)" holds for C0 only. Wording corrected in the renderer and the
    verdict's axis note; documents re-rendered. The successor study `studies/sinkpatch/SPEC.md` measures the start-token state.
