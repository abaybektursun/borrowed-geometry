# Direction 1 — does "already clean" hold, and did it grow that way? An independent audit on two 4B models and the first developmental test of recursive generalization on OLMo-3-7B's public checkpoints

## 0. Status and provenance

- Status: **DRAFT pre-registration, not frozen.** Freeze = a tagged commit before the first confirmation
  cell (W1-C, §9) runs; tag, SHA and UTC time go here at that moment. Everything in §6 is frozen on the
  discovery sets named in §4.4 before any confirmation number is read.
- Parents: `DIRECTIONS.md` D1; `IDEAS.md` I0 (instrument), I10 (developmental test), I11 (audit);
  `THEORIES.md` P1, P6, P8, P12; `CHECKS.md` batches 1–4 (literature; queries recorded there). Essay cited
  as `essay.md` by line (plain text of https://already-clean.goodfire.com/essay.md, fetched 2026-10-19).
- Amendments 2026-10-19 (draft, before any code): `DATA_CONTRACT.md` fixes the file layout and amends
  §2.1 (`sparse/` replaced by `exemplar_a` at fixed positions and a top-1000 record; `pass_through.json` and
  `nll.json` merged into `controls.json`; 10M/20M readings taken as band snapshots inside one harvest) and §4.2
  (documents ordered in three bands so 10M ⊂ 20M ⊂ 50M are prefixes of one token stream). Where the two
  documents differ on file layout, `DATA_CONTRACT.md` wins; the measurement rules of §6 are unchanged.
- Spec defects this document must not repeat (`studies/stagediff/CLOSEOUT.md` §4): thresholds without a
  floor, gates with no room, a readout blind by construction, one-sided rules.
- Facts about the substrate below were read on 2026-10-19 from the Hugging Face API and the repos' own
  `config.json`, `README.md` and file trees (saved under the session scratchpad `olmo/`). Nothing is from
  memory. Facts about our infrastructure were read from `.claude/skills/aws-pg/SKILL.md`,
  `infra/aws_pg/jobs/pipeline.py`, `infra/aws_pg/bake_env.sh`, `infra/pg/diff_harvest.py`.

## 1. Question, decision, hypotheses, refuting observations

**The object.** An MLP neuron pole in a gated-MLP transformer. For a neuron `i` in layer `ℓ` with gate
pre-activation `g = W_gate x`, up pre-activation `u = W_up x`, the activation is `a = act(g)·u`
(`act = silu` for Qwen3 and OLMo-3, `gelu_tanh` for Gemma 3). The positive pole is the set of tokens
where `a > 0`, the negative pole where `a < 0`. Each pole is one unit of analysis, as the essay counts
them (essay.md 29).

**The two questions.**
- Q1 (audit, descriptive with controls): on models no one at Goodfire has audited, what fraction of neuron
  poles have one job, two related jobs, unrelated jobs, or are not understood, under explanations that can
  lose? The essay reports roughly 90 / 7 / 2–4 on Qwen3-32B with stated caveats (essay.md 29–31, 369).
- Q2 (developmental, the decisive contrast): when a pole at the end of pretraining has more than one job,
  did the later jobs grow out of the earlier ones? The essay says yes, everywhere it has looked, on
  retrained InceptionV1 and on a few LM neurons, and says the checkpoints to test it on a large LM did not
  exist (essay.md 129–137, 681, 813–817). `allenai/Olmo-3-1025-7B` publishes 1,421 stage-1 checkpoints.

**The decision.** If Q2 lands for recursive generalization, our next five studies (D2–D6) use the
model's own neurons as the unit and the pipeline built here as the instrument. If it lands for packing,
or the instrument cannot tell, D2–D6 keep decomposition methods and the neuron basis is demoted to one
view among several. Q1 alone does not change our next action; it is the field's stated demand and the
calibration step for Q2's instrument, so it costs little beyond Q2.

| hypothesis | claim | the observation that refutes it |
|---|---|---|
| H_RG recursive generalization | every job a pole has at the end of training traces to an earlier job of the same pole: a blind judge given the pole's earlier record identifies the parent against a decoy far above chance. The essay's further expectations for a modern architecture, that the main job is the oldest and offshoots start weak (essay.md 129, 805), are supports, not the claim | the unrelated share `p_u` (§6.3) has lower bound above 0.20. A failed birth-order test (§6.4) is drift, the InceptionV1 pattern of essay.md 131, and is reported as such, not as a refutation |
| H_SP packing (superposition in the essay's sense, essay.md 35, 643) | a substantial fraction of later jobs have no antecedent in the pole: the judge is at chance on them; they appear at full strength; the share grows with training as capacity tightens | `p_u` upper bound below 0.10 |
| H_VEST vestigial mixtures (the question the 2021 paper left open, essay.md 801) | extra jobs are leftovers from early training: born at or before the main job and shrinking over the last half of training | the extra jobs are mostly born after the main job, or mostly growing over the last half |
| H_MIG replacement | the pole's job is replaced wholesale: a new dominant cluster appears while the old one vanishes, with no relation between them | consecutive dominant clusters pass the parent test; this is a sub-case of H_SP under the primary readout and is reported as its own count |
| the boring ones | (B1) the judge separates true from decoy by domain alone; (B2) births are artifacts of corpus size; (B3) early checkpoints' activation scale makes "present" ill-defined; (B4) the clustering agent is unreliable | (B1) the hard-decoy row (§5) stays far above chance; (B2) births are stable between the 10M and 20M token readings; (B3) the percentile and raw-ratio birth rules agree; (B4) two independent clusterings agree on the cluster count within one for most poles |

H_RG and H_SP are not exclusive over a population; the decision rule in §6.3 assigns the label from the
estimated unrelated share and reports mixed outcomes as mixed. The essay itself expects a small
not-understood remainder (essay.md 29), so H_RG is not "zero unrelated jobs"; it is "fewer than one in ten".

**Why the question decides something for the field.** No outsider has reproduced any number in the essay
(CHECKS.md, "already clean" critiques row; coverage of 2026-10-17). The essay names the developmental
observation as the one that makes recursive generalization hard to vary (essay.md 815) and says large-LM
checkpoints were missing (813). OLMo-3 supplies them. A positive result is the first independent,
checkpoint-level evidence for the essay's mechanism on a 2025 open model; a negative result is the first
evidence against it at scale. No neuron-level development study exists on OLMo or Pythia (CHECKS.md I10
rows: 2610.21025 is a crosscoder on the unembedding; 2606.02378 is attention circuits; 2605.13329 is
persona vectors).

## 2. The measurement, exactly

### 2.1 Harvest (GPU)

For one model checkpoint and the corpus `C` (§4.2), run the model forward over non-overlapping windows of
2,048 tokens with a BOS token prepended where the tokenizer defines one, batch of 8 windows, bf16, SDPA
attention, `inference_mode`. A forward hook on every MLP module records `g`, `u` and `a` for every token.
The instrument writes, per checkpoint:

- `topk/`: for every pole of every neuron, the 50 highest `|a|` tokens over `C` with `(doc_id, position,
  a, g, u)`. Raw values, not percentiles (essay.md 323: raw shape is information). The sign pair
  `(sign g, sign u)` of each top-50 entry gives the SwiGLU regime split; the double-negative share of a
  pole is the fraction of its top-50 with `g < 0, u < 0` (essay.md 373, 573–577).
- `stats/`: per pole, `max|a|`, the 99th, 99.9th and 99.99th percentiles of `|a|` over `C`, the count of
  tokens with `|a| ≥ 0.01·max|a|` (the pole's density, "a few times a page" against "a few times a
  book", essay.md 325), and the fraction of the top-50 that are the same token string.
- `sparse/` (only for the sampled poles `S`, §4.4, and only in W3): every `(doc_id, position, a)` with
  `|a| ≥ 0.05·max|a|` at that checkpoint, plus the top 1,000 regardless. This record gives any exemplar
  set's activation at that checkpoint without a second forward.
- `probe/` (W3 and W4): activations of every agent-written text (§2.2) at every pole in `S`, at that
  checkpoint.
- `nll.json`: mean next-token NLL over the first 120k tokens of `C` and over the wikitext-2 windows of
  §5 G1; `pass_through.json`: §5 G0.

A context is the 64 tokens before and 16 after the activating token, the activating token marked, with
the raw `a`, `g`, `u` and the pole's `max|a|` for that checkpoint.

### 2.2 Explain and test (API, no GPU)

Agents are Anthropic API calls with model id `claude-opus-5-5` (from this session's environment list,
2026-10-19; logged per call with temperature, prompt SHA-256 and response). Three roles, strictly
separated by what they see:

- **Agent 1, the explainer.** Sees, for one pole: the 30 strongest contexts, `stats/`, the SwiGLU regime
  split of the top-50, and the top-10 vocabulary items by `W_out[:, i]·W_U` (promoted and suppressed
  tokens, the output-centric view; last-layer suppression is the essay's "say or just think" motif,
  essay.md 305). Writes: a one-sentence explanation; the list of distinct jobs it sees (1, 2, 3 or more),
  with the relation between jobs (related / unrelated) and one line of reasoning; a class label from
  {ONE, TWO-REL, UNREL, UNK}; a confidence in [0, 1]. It is told the essay's caveats: weak activations
  usually matter less, the double-negative regime is an echo of the other pole, a neuron that predicts the
  next token is not polysemantic for doing so (essay.md 31).
- **Agent 2, the blind writer.** Sees only Agent 1's one-sentence explanation. Writes five texts meant to
  drive the pole strongly, five near misses meant not to, five texts on the most distant concept it can
  invent, and one sentence meant to drive the pole maximally (blind maximum, essay.md 389–391). It never
  sees a context or an activation.
- **Agent 3, the second reader.** An independent sample of Agent 1's call (same inputs, temperature 1,
  different seed) for inter-rater agreement on the class label and job count.

Every text Agent 2 writes is scored on the GPU (§2.1 `probe/`) at the pole, with the score defined as
`max over the text's tokens of a` for the positive pole (`min` for the negative) divided by the pole's
corpus `max|a|`. This is the essay's quantity (essay.md 637: "share of the neuron's strongest example in
the corpus").

### 2.3 Classes (Q1 readout)

Per pole, after scoring, the pipeline assigns one of:

- RARE: fewer than 50 tokens in `C` with `|a| ≥ 0.01·max|a|`, or `max|a| = 0`. Not classified; counted.
- ONE: Agent 1 says one job and the explanation passes the legibility rule (§6.1).
- TWO-REL: Agent 1 says two or three related jobs and the explanation passes.
- UNREL: Agent 1 says two or more jobs it judges unrelated, and at least two of them are individually
  supported: for each such job, Agent 2 writes five positives from that job's sentence alone, and at
  least 3 of 5 are strong (§6.1's positive clause only). These extra calls are counted in §12.
- UNK: everything else, including a ONE or TWO-REL whose explanation fails.

Also banked per pole, without a rule: the double-negative share; whether the pole is a single-token
suppressor (last layer only: the strongest `W_out·W_U` entry is negative and at least twice the second).

### 2.4 Clusters, births, parents (Q2 readout)

Only for the sampled poles `S` (400 poles, §4.4) on OLMo-3, over the checkpoint grid `T_0 … T_15` (§4.3).

- **Clusters at the end.** At `T_15`, Agent 1 (clustering role, a fourth prompt) groups the pole's top-50
  contexts from the 20M-token corpus into `m` clusters, names each, and marks each pair related or
  unrelated. Contexts in the double-negative regime (`g < 0, u < 0`) are the other pole's echo (essay.md 373):
  the clusterer puts them in one cluster flagged `echo`, which is reported but excluded from `m`, from the
  parent test and from every count (amended 2026-10-19; matches Agent 1's instruction). `E_c` is the exemplar set of cluster `c` (its contexts' `(doc_id, position)`). A second
  independent sample gives `m'`; agreement `|m − m'| ≤ 1` is the B4 control.
- **Presence and birth.** At checkpoint `t`, cluster `c` is present if the median exemplar in `E_c` has
  `a⁺_t ≥ q_{99.9}(a⁺_t)`, where `a⁺_t = max(±a_t, 0)` is the activation in the pole's own direction (an
  exemplar that fires the other pole does not count; amended 2026-10-19 after review, replacing `|a_t|`)
  and the percentile is the pole's own 99.9th percentile of that quantity at `t` (within-checkpoint normalization,
  so that activation scale drift cannot create or hide presence). `birth(c)` is the first `t` at which `c`
  is present and stays present at the next grid point; a cluster first present at `T_15` has `birth = T_15`
  (no next point exists; it is late-born with `t_before = T_14`; amended 2026-10-19). The raw-ratio reading (median exemplar
  `|a_t| ≥ 0.3·max|a_t|`) is computed too; §6.3 requires the two readings to agree on the late/early
  split for a cluster to enter the primary count (B3).
- **Strength at birth.** `r(c) = median_{E_c}|a_{birth(c)}| / max|a_{birth(c)}|` (weak-first is `r`
  well below 1).
- **Main and late clusters.** `main` is the cluster with the largest `max|a|` at `T_15`. A cluster is
  **late-born** if `birth(c) > min_c' birth(c')` for that pole. Clusters whose `birth(c) = T_1` (the first
  trained checkpoint) have `T_0` (random init) as their only earlier record and are excluded from the
  parent test and counted as "formed before step 1000".
- **Parent test (two-alternative forced choice).** For a late-born cluster `c` with `t_b = birth(c)` and
  `t_before` the grid point before `t_b`: the judge (a fifth prompt, same model id) sees ten exemplars of
  `c` (contexts at `T_15`) and two unlabeled records, each the top-20 contexts of a pole at `t_before`:
  the true pole's and a decoy's. Any context whose activating token lies in the same document within 64 tokens before or 16 after an
  exemplar of `E_c` (the rendered window) is removed from both records (amended 2026-10-19 from exact
  positions only, after review). Contexts are shown as text with the activating token marked and no numbers, so activation
  scale cannot identify the checkpoint or the pole. The judge names the record the cluster grew from. Decoys: **random** (a pole drawn uniformly
  from the same layer, primary) and **hard** (the same-layer pole whose top-50 at `T_15` shares the most
  token strings with the true pole, secondary). Four judgments per cluster per decoy type: two judge
  samples × two decoy draws (the hard decoy is fixed, so two samples × one decoy, two judgments).
- **Positive control for the judge.** For each pole's `main` cluster, the same 2AFC with `c = main`,
  `t_before = T_14`, exemplars removed from both records. This measures the judge's ceiling on a pair that
  is related by construction. Its flag rate is `f_ctrl` (§6.3).
- **Birth order.** Per pole with `m ≥ 2`, whether `main` is the earliest-born cluster. Null: birth ranks
  permuted within the pole.
- **Growth over the last half.** For every non-main cluster, the sign of the change in
  `median_{E_c}|a_t| / max|a_t|` from `T_12` (step 320k) to `T_15`.
- **Center birth curve.** The blind-maximum sentence and the five positives for each pole, scored at every
  grid point: the first `t` at which the blind maximum reaches 0.3 of its `T_15` score.

## 3. Design and instruments

| id | instrument | NEW / REUSED | what it adds |
|---|---|---|---|
| N1 | `infra/pg/neurons_harvest.py`: hooks, top-k, stats, sparse, probe, NLL, pass-through | NEW; model loading through `transformers.AutoModelForCausalLM` with the AMI's pinned transformers (`bake_env.sh` line 29: `transformers>=4.47,<6`; `olmo3` and `gemma3` model types require ≥ 4.57 and ≥ 4.50; the installed version is read at W0 and logged) | the whole Q1 and Q2 data |
| N2 | `infra/pg/neurons_corpus.py`: fixed shard list, document order, token budget, SHA-256 of the token arrays | NEW | the corpus manifest (§4.2) |
| N3 | `infra/pg/neurons_explain.py`: Agents 1–3, clustering and judge prompts, call log | NEW; prompts seeded by the essay's protocol (essay.md 389–395, 637–645); Transluce's 2024 explainer pipeline and NeuronScope 2601.03671 to be read at source before freeze and reused where they are the same step (CHECKS.md I0 row) | explanations that can lose |
| N4 | `infra/pg/neurons_verdict.py`: classes, `p_u`, birth order, grid fill; refuses to run without a `PREDICTIONS` journal entry | NEW | the frozen rules, executable |
| N5 | `infra/aws_pg/jobs/neurons_harvest.py` (one checkpoint, `--repo --revision --corpus-tokens --sample-poles --probe-texts --out`) and `jobs/neurons_pipeline_steps.json` for the W3 loop through `jobs/pipeline.py` | NEW job module; REUSED runner (`pipeline.py`, read 2026-10-19: steps from an S3 JSON, each `python -m module args --out out/<name>/`, fail-loud, `pipeline_status.json`) | ephemeral, server-side sequencing |
| R1 | `diff_harvest.hf_online_setup()` | REUSED (reads the HF token from SSM `/pg-lineage/hf-token`, `diff_harvest.py` lines 30–48) | in-job download of OLMo-3 revisions and the Dolma 3 shards |
| R2 | `text_eval.clean_text_perplexity` (STAGEDIFF B3) | REUSED for G1 | parity with a banked number |

**Decisive experiment.** W3's parent test on late-born clusters against the random decoy (`p_u`, §6.3).
Everything else corroborates or calibrates: Q1 calibrates the explainer and supplies the sample strata;
the hard decoy guards B1; birth order and weak-first are the essay's two further predictions (essay.md
815: "a specific shape in both semantic space and time"); the center birth curve is the cheapest
developmental readout and will exist for every sampled pole whatever the clustering does.

**What each extra piece adds.** Without Q1 we could not stratify Q2's sample toward the messy poles where
packing would hide. Without the sparse record we would need one extra forward per checkpoint per
exemplar set. Without the step-0 checkpoint we could not show that the top-50 of a random network is
noise (the degenerate control for "present"). Without the two 4B models the audit would be one family.

## 4. Data and substrate

### 4.1 Models

| key | repo | revision | hidden | MLP width | layers | act | neurons | role |
|---|---|---|---|---|---|---|---|---|
| Q4B | `Qwen/Qwen3-4B-Base` | `906bfd4b…` (bucket; `matrix_repo_facts.json`) | 2560 | 9,728 | 36 | silu | 350,208 | audit; discovery set |
| Q4 | `Qwen/Qwen3-4B` | `1cfa9a72…` (bucket; STAGEDIFF C0) | 2560 | 9,728 | 36 | silu | 350,208 | preflight only (G1 parity) |
| G4 | `google/gemma-3-4b-pt` | `cc012e0a…` (bucket) | 2560 | 10,240 | 34 | gelu_tanh (the `gemma3` default; the bucket config sets no override; confirmed at W0 from the loaded module) | 348,160 | audit, second family |
| O7 | `allenai/Olmo-3-1025-7B` | `stage1-step<n>` for `n` in §4.3 | 4096 | 11,008 | 32 | silu | 352,256 | audit at `T_15`; development |

G4's text config was read from the bucket snapshot on 2026-10-19 (hidden 2560, intermediate 10,240,
34 layers). OLMo-3 facts read 2026-10-19: `config.json` at `stage1-step0`, `stage1-step500000` and `main` agree on
hidden 4096, intermediate 11008, 32 layers, silu, vocab 100,278, untied embeddings; `main` adds YaRN
rope scaling to 65,536 context, stage-1 checkpoints have `rope_scaling: null` at 8,192. `tokenizer.json`
has the same git object id (`5fe17212…`) at `stage1-step0`, `stage1-step1000` and `stage1-step1413814`;
every checkpoint is 3 safetensors shards totalling 14,596,063,712 bytes. The model card states "7B Model:
No merging" and stage 1 = 5.93T tokens on `dolma3_mix-6T-1025`. Stage-1 checkpoints exist at every
multiple of 1,000 steps from 0 to 1,413,000 plus 1,413,814 (1,421 branches). 5.93T / 1,413,814 steps
≈ 4.19M tokens per step, so one checkpoint interval is ≈ 4.2B tokens ≈ 0.07% of stage 1. We use
stage-1 checkpoints only; `main` (after stage 2 and 3) is out of scope.

Q4B, Q4 and G4 are in the S3 weight cache (`pg run --weights`). O7 revisions are downloaded in-job from the
Hub after `hf_online_setup()`, one at a time, deleted after harvest (14.6 GB each; the instance root is
200 GB). Pivot if Hub throughput is below 50 MB/s at W0: seed the 16 revisions into
`weights/hf/hub/` with `seed_weights.sh` (≈ 234 GB in S3) and switch N5 to `--weights`.

### 4.2 Corpus `C`

Source: `allenai/dolma3_mix-6T-1025-7B` (OLMo-3-7B's own stage-1 mix; not gated; 99,998 shard files
under `data/<source>-<topic>[-<part>]/shard_<n>.jsonl.zst`, read 2026-10-19). Rule, executed by N2 and
recorded as a manifest with SHA-256 of every shard file and of the final token arrays:

1. List the `data/*` directories, sort lexicographically, take every `k`-th so that exactly 50 directories
   remain (`k = floor(n_dirs / 50)`), and from each take the lexicographically first shard file.
2. Read documents in file order. Document selection is fixed once with the OLMo-3 tokenizer: the
   documents that fill the first 1,000,000 tokens of each shard form the 50M corpus (50 sources), and
   those that fill the first 400,000 form the 20M corpus (a prefix under the same order). Every model
   tokenizes the same documents with its own tokenizer, so Q4B's and G4's token counts differ from 50M by
   a few percent; the manifest records each tokenizer's count and token-array hash.
3. Windows of 2,048 tokens, documents concatenated with the tokenizer's EOS between them.

The 50M corpus is used at the final checkpoint of every model (Q1). The 20M corpus is used at every OLMo
grid point including `T_15` (Q2), so every developmental comparison is at equal corpus. The 10M prefix
gives the B2 sensitivity reading. For Q4B and G4 the corpus is in-distribution web, code, PDF and math
text but not their training data; this is stated with the result. The essay used 10B tokens for its
maximum examples (essay.md 389); our corpus is 200× smaller, so RARE is a class we report, not hide.

### 4.3 Checkpoint grid (O7)

| id | step | tokens (≈) | share of stage 1 |
|---|---|---|---|
| T_0 | 0 | 0 | 0 (random init; degenerate control) |
| T_1 | 1,000 | 4.2B | 0.07% |
| T_2 | 2,000 | 8.4B | 0.14% |
| T_3 | 3,000 | 12.6B | 0.21% |
| T_4 | 5,000 | 21B | 0.35% |
| T_5 | 8,000 | 34B | 0.57% |
| T_6 | 12,000 | 50B | 0.85% |
| T_7 | 20,000 | 84B | 1.4% |
| T_8 | 35,000 | 147B | 2.5% |
| T_9 | 60,000 | 252B | 4.2% |
| T_10 | 100,000 | 419B | 7.1% |
| T_11 | 180,000 | 755B | 12.7% |
| T_12 | 320,000 | 1.34T | 22.6% |
| T_13 | 560,000 | 2.35T | 39.6% |
| T_14 | 1,000,000 | 4.19T | 70.7% |
| T_15 | 1,413,814 | 5.93T | 100% |

Every branch named exists (checked against the saved refs listing). Early density is deliberate: persona
vectors were reported to form within 0.22% of OLMo-3 pretraining (CHECKS.md I10 row, 2605.13329), which
is between `T_3` and `T_4`. Pivot (pre-specified): if more than half of all clusters are born at `T_1`,
nothing finer than 1,000 steps exists for OLMo-3; report it as a resolution limit and, as an exploratory
extension, run the same pipeline on `EleutherAI/pythia-2.8b`, whose checkpoints include steps 1, 2, 4,
…, 512 (CHECKS.md I10 row: 154 checkpoints per model; verify at source before launching).

### 4.4 Samples, discovery and confirmation

- **Audit sample.** Per model, 300 neurons drawn uniformly at random with a logged seed, stratified
  uniformly over layers; both poles → 600 poles. The essay's own "could lose" test used 200 random
  neurons (essay.md 637).
- **Discovery set.** 60 further neurons from Q4B (120 poles), disjoint from the audit sample, on which the
  prompts, `θ_s` (§6.1) and the class rules are tuned and frozen. Nothing tuned on it is re-tuned later.
- **Development sample `S`.** 400 OLMo poles at `T_15`, drawn from the audit sample's 600 classified
  poles: every UNREL and UNK pole first (where packing would hide), then every TWO-REL pole, then ONE
  poles at random until 400; RARE poles are excluded. Population-weighted estimates are reported beside
  the stratified ones. A **development discovery set** of 40 further OLMo poles,
  disjoint from `S`, drawn the same way, is used to tune the clustering and judge prompts and to set the
  judge's validity gate (§6.3); the parent test on `S` is computed by N4 but not read until W5.
- **Pairing.** Items are poles; every per-pole quantity is keyed by `(model, revision, layer, neuron,
  pole)`. Clusters are keyed by that plus the cluster index at `T_15`.

## 5. Controls, each tied to a claim

| control | what it checks | claim it protects | gate |
|---|---|---|---|
| G0 pass-through | the MLP output recomputed from the hooked `g`, `u` equals the module's output within bf16 tolerance (`max abs diff ≤ 1e-2` of the output's max abs) on 8 windows at every layer | every harvested activation is the one the model used | hard gate at W0 and at the start of every harvest job |
| G1 NLL parity | Q4's wikitext-2 mean NLL from the harvest forward equals the banked STAGEDIFF B3 value, `studies/stagediff/results/w1/bat-C0/1/out/metrics.json` → `readouts/B3/clean/mean_nll = 2.2444`, within 0.02; the readout reuses `text_eval.clean_text_perplexity`, so the expected gap is bf16 nondeterminism only | the forward condition is the one our earlier studies used | hard gate at W0 |
| G2 random init | at `T_0`, the top-50 of a sampled pole has no cluster with `m ≥ 1` that Agent 1 labels with confidence above 0.5 in more than 10% of poles | "present" is not triggered by an untrained network | reported; failure means the presence rule is too loose and is tightened on the discovery set before freeze |
| shuffle (Q1) | every pole's positives, near misses and distant texts are also scored at a different random pole from the same layer | the strong-response rate is specific to the explained pole | the shuffled strong rate is the null for `θ_s` (§6.1) |
| distant texts (Q1) | the essay's test for packing (essay.md 643) | the explanation is not "anything" | reported as the packing rate |
| judge positive control (Q2) | `main` cluster against the pole's own `T_14` record | the judge can recognize a related pair | validity gate: accuracy ≥ 0.80 on the development discovery set, else the instrument does not run on `S` |
| judge chance (Q2) | 50% by construction | the null for the parent test | drawn on every panel |
| hard decoy (Q2) | the most token-overlapping same-layer pole | B1: separation is not by domain alone | secondary row; if accuracy against the hard decoy on the positive control is below 0.80 the hard row is reported as not measurable |
| seed (Q2) | two judge samples, two clustering samples | agent variance | reported as agreement; both samples enter the four-judgment rule |
| corpus size (Q2) | births recomputed on the 10M prefix | B2 | fraction of clusters whose late/early split changes; reported |
| width (Q1) | classes recomputed with `θ_s ± 0.1` | the audit numbers are not knife-edge | reported as a band |

## 6. Frozen decision rules (set on the discovery sets at W2-D, before any confirmation number is read)

6.1 **Strong response and legibility.** `θ_s` = the 99th percentile of the shuffled-pole scores on the
discovery set (the best achievable null for "fires on an unrelated text"). A text is strong if its score
≥ `θ_s`. An explanation **passes** if at least 3 of 5 positives are strong, at most 2 of 5 near misses
are strong, and at most 1 of 5 distant texts is strong. The essay's comparison reading (strong = 0.30;
win if strong positives outnumber strong near misses, tie if equal) is computed and reported beside ours,
labelled as the essay's rule; it is never used to decide. If `θ_s` on the discovery set exceeds 0.5 the
corpus is too small for the instrument and W1-C does not start.

6.2 **Audit result (Q1).** Per model, the fractions ONE, TWO-REL, UNREL, UNK, RARE over the 600 poles with
Wilson 95% intervals, by depth tercile, and the inter-rater kappa. There is no pass/fail; the result is
the table. The sentence we will write is of the form "on model X, p% of poles (interval) have one job
under explanations that pass §6.1". The essay's 90 / 7 / 2–4 is drawn as a reference line labelled as
its own estimate under its own thresholds, never as our threshold.

6.3 **Unrelated share (Q2 primary).** Model: a late-born cluster is either related to its pole's earlier
record, in which case the judge is correct with the positive-control accuracy `a_ctrl`, or unrelated, in
which case the judge is at chance, 0.5. With `A` the mean per-cluster accuracy over late-born clusters
against the random decoy (four judgments per cluster, §2.4), the estimated unrelated share is

    p_u = (a_ctrl − A) / (a_ctrl − 0.5),   clipped to [0, 1],

with a 95% bootstrap interval over poles (clusters resampled with their pole; `a_ctrl` resampled over its
own poles in the same draw). Rules: **H_RG** if the upper bound of `p_u` < 0.10; **H_SP** if the lower
bound > 0.20; **mixed** otherwise, reported as such with the point estimate. A cluster is **flagged** if
at most one of its four judgments is correct; flags are used for the H_MIG count (§6.6) and the gallery,
not for `p_u`. (The flag-rate estimator was considered and rejected before data: at `n = 400` clusters
its interval on `p_u` is about ±0.13, which cannot separate the two rules; the accuracy estimator's is
about ±0.04 to ±0.07, §7.) A cluster enters the count only if the percentile and raw-ratio birth readings
agree that it is late-born (B3). The 0.10 and 0.20 are judgments written before data; they bracket the
essay's own not-understood estimate (2–4%, essay.md 29) and what we would call "a substantial fraction".
Validity gate: the positive-control accuracy on the development discovery set must be ≥ 0.80, else the
parent test is reported as not valid and only the center birth curve and birth order are read.

6.4 **Birth order (Q2 secondary).** `b` = fraction of poles with `m ≥ 2` whose `main` is earliest-born.
Null: 10,000 permutations of birth ranks within each pole. Supports the "main job is the oldest" form of
H_RG (essay.md 129: the improved architecture "stays on the fields") if `b` exceeds the 97.5th percentile
of the null; otherwise the pole population shows drift, the InceptionV1 pattern (essay.md 131), which is
reported as drift and does not count against H_RG. `1 − b` is the drift share.

6.5 **Vestigial (H_VEST).** `v` = fraction of non-main clusters born at or before `main` **and** shrinking
over the last half. H_VEST is the label only if `v`'s lower bound > 0.5.

6.6 **Replacement (H_MIG).** Count of poles whose `main` at `T_15` is late-born and flagged. Reported as a
count with its share of `S`; no rule beyond §6.3.

6.7 **Mixed outcomes.** Every combination of 6.3–6.6 is reported in the grid (§11). No rule is
reinterpreted after unblinding; a wrong rule is stated as wrong and both readings are given.

## 7. Statistical plan

- Fractions: Wilson 95% intervals; `p_u`, `b`, `v`: bootstrap over poles, 10,000 resamples, seed logged.
- Multiplicity: three decisive statistics (`p_u`, `b`, `v`), reported together. `p_u` is decided by its
  bootstrap interval alone and carries no p-value; Holm correction over the two p-values of `b` and `v`,
  always both, never conditional on an outcome (amended 2026-10-19: a Holm set that shrinks after seeing
  a rule, or a p-value whose direction is picked after the rule, is not a correction). Everything in §2.4's "growth" and "center birth curve" and
  every by-layer or by-class breakdown is exploratory and labelled so.
- Effect size against the null: `p_u` is already a share above the chance-calibrated null; `b` is
  reported as the gap to the permutation mean.
- Stability: Q1 by depth tercile and by SwiGLU regime (poles with double-negative share ≥ 0.8 reported
  separately); Q2 by class stratum, reweighted to the population.
- Power: 400 poles with on average 1.5 non-main clusters give ≈ 600 late-born clusters before exclusions;
  the arithmetic below assumes 400 after exclusions. With `a_ctrl = 0.95`, a true `p_u = 0.05` gives
  `A ≈ 0.928` and a true `p_u = 0.30` gives `A ≈ 0.815`. The per-cluster accuracy is a two-point mixture,
  so its variance over clusters is ≈ 0.024 at `p_u = 0.05` and ≈ 0.07 at `p_u = 0.30`; the 95% half-width
  on `A` at `n = 400` is ≈ 0.015 and ≈ 0.026, which is ≈ 0.034 and ≈ 0.058 on `p_u`. So a true 0.05 has
  upper bound ≈ 0.09 and a true 0.30 has lower bound ≈ 0.24: the two rules of §6.3 are separable at the
  edges and the middle is labelled mixed by design. If exclusions leave fewer than 200 clusters, the
  result is reported with its wider interval and labelled underpowered; no rule changes.

## 8. Threats to validity

| threat | effect on the result | mitigation |
|---|---|---|
| corpus 200× smaller than the essay's | RARE inflated; some clusters missed; births late | report RARE; 10M/20M sensitivity; state the limit |
| first interval is 4.2B tokens | early births unresolved; many clusters at `T_1` | "formed before step 1000" is its own class; Pythia pivot (§4.3) |
| judge wins by domain, not relation (B1) | `p_u` underestimated | hard decoy row |
| the explainer sees top examples and writes an explanation that only re-describes them | Q1 inflated | Agent 2 never sees examples; near misses and distant texts; shuffle null sets `θ_s` |
| double-negative regime read as a second job | UNREL inflated | regime split shown to Agent 1; poles with share ≥ 0.8 reported separately (essay.md 373) |
| activation scale drift across checkpoints (B3) | false births | within-checkpoint percentile rule; raw-ratio agreement required |
| agent clustering variance (B4) | wrong `m`, wrong `E_c` | two samples; agreement reported; a sample-1 cluster enters the primary count only if a sample-2 cluster holds a strict majority of its exemplars (rule written 2026-10-19); the exclusion rate is reported |
| stratified sample over-represents messy poles | `p_u` for the population overstated | report stratified and population-weighted |
| API model drift between sessions | judgments not comparable | all judging for one readout in one session; model id and date per call |
| 2,048-token windows against 8,192 training context | long-range poles under-sampled | stated; no fix in this study |
| transformers version mismatch for `olmo3` | load failure or wrong rope | W0 smoke loads `stage1-step1000` and `T_15`, logs the version, checks G0 and NLL finite |
| gated-MLP activation for Gemma 3 (`gelu_tanh`) differs in its negative range | regime split not comparable to silu models | reported per model; the regime figure is per activation function |

## 9. Runbook and blind protocol

9.1 **Preflight (principle 12).** W0 job on Q4: G0 at every layer, G1 against the banked 2.2444, then
on Q4B a harvest of 2M tokens with samples opened (ten contexts for three poles, printed with their raw
values). Then
the same on O7 `stage1-step1000` and `T_15` (download, G0, NLL finite, 2M tokens). Throughput
(tokens/s) is measured here and sets every later `--budget-min`.

9.2 **Waves** (fresh S3 prefix per attempt: `results/neurons/<wave>/<cell>/<attempt>/`).

| wave | cells | instrument | gate to pass |
|---|---|---|---|
| W0 substrate | dry-run of N1–N4 on a 4-layer stub (`matrix_forward.stub_text_model`) with samples written; `seed`: corpus manifest built on a CPU instance; smoke+preflight on Q4; smoke on O7 two revisions | N1, N2, N5 | dry-run green with samples; G0, G1 passed; throughput logged; first-batch samples in the journal |
| W1-D discovery harvest | Q4B 50M corpus, all neurons top-50 + stats; discovery poles' probe texts come later | N1 | STATUS exit=0; samples opened |
| W2-D discovery explain | Agents 1–3 on the 120 discovery poles; Agent 2 texts; a W1-D rescoring job for the texts and the shuffle; set `θ_s`; freeze §6 | N3, GPU rescoring (one short job) | `θ_s` set and written; freeze tag |
| W1-C audit harvests | G4 50M; O7 `T_15` 50M (Q4B's W1-D harvest is reused; its audit sample is disjoint from the discovery set) | N1 | exit=0; samples opened |
| W2-C audit explain + score | Agents 1–3 on 600 poles × 3 models; one scoring job per model (texts + shuffle) | N3, N1 probe | all texts scored; classes computed by N4 but not read |
| W3 development | pipeline job(s) over `T_0 … T_15` on the 20M corpus with `sparse/` for `S` and `probe/` for `S`'s texts; two jobs of 8 checkpoints each so no job exceeds one budget | N5 + `pipeline.py` | `pipeline_status.json` complete; per-checkpoint G0; samples opened at the first checkpoint |
| W4 clusters and judge | clustering at `T_15` on `S` and on the development discovery set; validity gate on the discovery set; parent tests on `S` (random and hard decoys); positive controls | N3 | validity gate recorded before any `S` judgment is read |
| W5 unblind | `neurons_verdict` on banked JSON; grid filled once | N4 | `PREDICTIONS` entry in `JOURNAL.md` precedes every confirmation read |

9.3 **Blind protocol.** Q1's confirmation classes and Q2's `S` judgments are computed by the jobs and
written to S3 but not read until W5. `neurons_verdict.py` refuses to run unless `JOURNAL.md` contains a
`PREDICTIONS` entry dated before the first W2-C artifact and before the first W4 artifact. The person who
tunes prompts on the discovery sets does not open confirmation samples before W5; sample checks on
confirmation cells are done on the first ten poles only and logged as such.

9.4 **Sessions.** S1 = W0. S2 = W1-D + W2-D + freeze. S3 = W1-C + W2-C. S4 = W3 (launch, then the two
pipeline jobs run on their own; the session ends at launch after writing the handoff). S5 = W4. S6 = W5
and closeout. Each session ends at a wave boundary after writing `handoff/S<n>.md` with the NEW/REUSED
record state, open jobs, exact next action and resume steps. The first line of every status report is the
run/unrun/parked count over the cell roster (W0: 4 cells; W1: 3; W2: 4 scoring jobs; W3: 2; W4–W5: 0 GPU).

9.5 **No questions mid-run.** Every fork is resolved in §14. Anything the run needs and cannot derive is
a spec defect to fix before freeze; §15 lists the ones open today.

9.6 **Checkers.** Read-only, non-blocking sanity checks after every wave, run as Opus agents only, never
more than two at once, each in its own worktree. Briefs in `checks/CHECKERS.md` (to write at W0): did the
samples match the spec; did any gate have room to fail; were any numbers written before samples were
opened.

## 10. Artifacts

- Samples, one file per readout × arm, `out/samples/<readout>_<arm>.jsonl`: for Q1, per pole the 30
  contexts as the explainer saw them, the explanation, every Agent 2 text with its score and the strong
  flag, the shuffled-pole scores, the class; for Q2, per cluster the exemplars, the two records as the
  judge saw them, the judge's answer and the truth, the birth table. At least one passing and one failing
  pole per model and per class in the gallery; PENDING readouts listed, not omitted.
- `out/metrics.json` (every number a figure cites), `out/controls.json`, `out/manifest.json` (corpus
  hashes, revisions, transformers and torch versions, model id of every agent call), `events.jsonl`,
  `run.log`, compute per stage.
- Registry: every figure and number → generating script, input hashes, DISCOVERY or CONFIRMATORY.
- Figures (PNG for review, PDF for the paper; title states the finding; null drawn on the panel):
  F1 audit class fractions per model with intervals, essay reference line labelled; F2 strong rates for
  positives, near misses, distant and shuffled texts per model; F3 double-negative share, dead share and
  density distribution over the OLMo grid; F4 histogram of cluster births over the grid, main and non-main
  separately; F5 parent-test accuracy on late-born clusters, positive control and chance, random and hard
  decoys, with `p_u` and its interval; F6 a gallery of three poles' branching trees over training (one
  ONE, one TWO-REL, one UNREL ∪ UNK), each node a cluster with its exemplars and `r(c)`.
- Code: `infra/pg/neurons_*.py`, `infra/aws_pg/jobs/neurons_*.py`, the corpus manifest, and the prompts
  as files with their SHA-256 in `manifest.json`. These are the open pipeline; release is a separate
  decision after closeout.
- Study files: `SPEC_D1.md` (this, frozen at the tag), `JOURNAL.md` (live), `RESULTS.md`, `figures/`,
  `handoff/`, `checks/`, an index saying what is live.

## 11. Prediction grid (filled once, at W5, whatever the result)

| readout | H_RG predicts | H_SP predicts | H_VEST predicts | observed | label |
|---|---|---|---|---|---|
| `p_u` (§6.3) | upper bound < 0.10 | lower bound > 0.20 | — | | |
| `b` birth order (§6.4) | above the permutation band | inside it | main not earliest in many poles | | |
| `v` vestigial (§6.5) | low | — | lower bound > 0.5 | | |
| H_MIG count (§6.6) | ≈ 0 | some | — | | |
| `r(c)` at birth (exploratory) | median well below 1 | no prediction | — | | |
| hard-decoy accuracy (secondary) | far above 0.5 | near 0.5 on flagged clusters | — | | |
| Q1 fractions (descriptive) | in the essay's regime with stated thresholds | — | — | | |
| center birth curve (exploratory) | monotone, early for ONE poles | — | — | | |

## 12. Compute budget (GPU-hours and run counts; API calls)

Lane: `./infra/aws_pg/pg`, on-demand `g6e.2xlarge` (1× L40S 48 GB), profile `fuelos`, region
`us-east-1`, fresh prefix per attempt, `--budget-min` on every run, `pg audit` after every launch. Weights:
Q4B, Q4 and G4 by `--weights`; O7 by in-job download (`--no-weights`).

Throughput is derived, not measured, until W0: L40S bf16 dense peak 362 TFLOP/s (vendor sheet), assumed
35% utilization → 127 TFLOP/s; 7B at 2 × 7.3e9 FLOP/token → ≈ 8,700 tokens/s; 4B → ≈ 15,900 tokens/s;
hooks and top-k add ≈ 20%. W0 measures it and sets every later `--budget-min`.

| wave | runs | GPU-h each (est.) | GPU-h |
|---|---|---|---|
| W0 CPU corpus manifest (m7g.medium) | 1 | 0 | 0 |
| W0 smoke + preflight Q4 and Q4B; smoke O7 two revisions | 2 | 0.5; 0.8 | 1.3 |
| W1-D Q4B 50M harvest | 1 | 1.1 | 1.1 |
| W2-D rescoring (discovery texts + shuffle) | 1 | 0.2 | 0.2 |
| W1-C G4 50M; O7 `T_15` 50M | 2 | 1.1; 2.0 | 3.1 |
| W2-C scoring, one per model | 3 | 0.2; 0.2; 0.3 | 0.7 |
| W3 O7 16 checkpoints × (download ≈ 5 min + 20M harvest ≈ 0.8 h) in two pipeline jobs | 2 | 7.2 each | 14.4 |
| contingency 30% | | | 6.2 |
| **total** | **12 runs** | | **≈ 27 GPU-h** |

API calls (model id `claude-opus-5-5`): Q1: 1,800 poles × (Agent 1 + Agent 2 + Agent 3) = 5,400, plus
120 × 3 on the discovery set, plus one extra Agent 2 call per job for UNREL candidates (a minority); Q2: clustering 400 × 2 + 40 × 2 = 880; judge ≈ 600 clusters × (4 random +
2 hard) + 400 positive controls × 2 ≈ 4,400. Total ≈ 11,000 calls, each under 4k input tokens. Logged per
call.

## 13. Literature record (queries and status)

Queries and findings are in `CHECKS.md` rows I0, I10, I11, P6, P8 and the "already clean" critiques row
(all ABSTRACT level, 2026-10-19). Before freeze, read at source for the specific claim, with the quote and
its location recorded: Transluce 2024 neuron-description pipeline (reuse decision for Agent 1's input
format); NeuronScope 2601.03671 (polysemantic-case handling); GLUScope 2602.23826 (the four sign regimes,
to match their definition of the regime split); 2610.21025, 2606.02378, 2605.13329 (to state exactly
what has and has not been done on OLMo/Pythia checkpoints); Stolfo et al. 2406.16254 (entropy and
frequency neurons, for the last-layer suppressor definition); the essay's companion paper if it appears
before freeze (its tests replace ours where they are the same test). 2601.18699 stays DO NOT CITE.

## 14. Pre-mortem and pre-specified responses

| failure | likely cause | response |
|---|---|---|
| `θ_s` on the discovery set > 0.5 | corpus too small; shuffled poles fire on generic text | do not start W1-C; raise the corpus to 100M tokens (one more harvest, ≈ 2 GPU-h per model) and re-set `θ_s`; one retry only, then disclose and continue with the 50M reading |
| judge positive-control accuracy < 0.80 on the development discovery set | prompt, record length, or exemplar leakage | one prompt revision on the discovery set; if still < 0.80, the parent test is not valid; report birth order, vestigial and center birth curve only; say so |
| more than half of clusters born at `T_1` | formation faster than 4.2B tokens | report as a resolution limit of OLMo-3; exploratory Pythia extension (§4.3) as a separate dated amendment |
| Hub download < 50 MB/s or throttled | network | seed the 16 revisions to S3 via `seed_weights.sh`; switch to `--weights` |
| `olmo3` not loadable on the AMI's transformers | pin | build the pinned venv in-job with `matrix_models.ensure_transformers_pin` at a version ≥ 4.57 that imports; log it |
| a W3 pipeline job dies mid-grid | capacity or budget | the pipeline's `pipeline_status.json` names the completed steps; relaunch the remaining steps as a new manifest under a fresh prefix; completed checkpoints are not re-run |
| clustering samples disagree on `m` for most poles | prompt | one revision on the development discovery set; clusters present in only one sample are excluded from the primary count; the exclusion rate is reported |
| Q1 fractions far below the essay's on all three models | our thresholds or our corpus; or the regime differs by model size | report both readings (ours and the essay's rule); the result stands as measured; no threshold moves |

## 15. Open before freeze (spec defects today)

1. The Anthropic API key for Agents 1–3 and the judge: N3 runs where the key is. Default: on the laptop
   as a control-plane script (API calls only, no models), reading `ANTHROPIC_API_KEY` from the user's
   environment. Alternative: a CPU instance with a new SSM parameter beside `/pg-lineage/hf-token`. The
   user decides; nothing is printed.
2. Read-at-source list in §13 completed and recorded.
3. W0 throughput measured; §12 re-derived from it.
4. Whether the judge should be a different model family from the explainer (principle 9). Default: same
   model id, different role and prompt; the critic at closeout is a different model.
5. `checks/CHECKERS.md` written.
6. `matrix_repo_facts.json` has no entry for `Qwen/Qwen3-4B` although the bucket holds snapshot
   `1cfa9a72…`; regenerate the facts file (`python -m infra.pg.matrix_models --refresh-facts`, on an
   instance) before W0 so G1 names a pinned revision.
7. Power of §6.3 at `n = 400` (found 2026-10-19 by simulation in `infra/pg/tests/test_neurons_verdict.py`, branch
   `neurons/explain`): with `a_ctrl = 0.95` and a true `p_u = 0.05`, the bootstrap interval's mean upper bound is
   0.090 but it exceeds 0.10 in 61 of 200 simulated datasets, so H_RG fires in only 139 of 200 (70%); at a true
   `p_u = 0.30`, H_SP fires in 185 of 200. §7's "upper bound ≈ 0.09" is the mean, not a guarantee. Before freeze
   either raise `S` (≈ 600 poles brings the rate near 90%; one more W3 pipeline job, ≈ 7 GPU-h) or state the
   70% rate in §7 and keep `n = 400`. Default if nothing is decided: state the rate.
8. Sampling parameters: the Anthropic API reference read 2026-10-19 says `claude-opus-5-5` rejects
   `temperature`; §2.2's "temperature 1, different seed" for Agent 3 becomes "an independent call at the
   model's default sampling", and `neurons_llm.py` refuses any other temperature for that backend. Open-weights
   backends keep temperature 1.0 so the two are comparable in intent, not in parameter.
