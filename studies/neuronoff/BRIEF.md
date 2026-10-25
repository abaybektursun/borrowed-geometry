# NEURONOFF — director's brief (2026-10-25)

Study name: neuronoff. Study dir: studies/neuronoff/. Code: infra/aws_pg/jobs/neuron_off.py + infra/pg/neuron_off_core.py.
Parent study: "already-clean" (D1), on branch drafts/already-clean, worktree ../interp_research-drafts
  (SPEC_D1.md, JOURNAL.md, results/RESULTS.md). Verdict data: ../interp_research-neurons-explain/bank/w5/verdict/metrics.json.
  Harvest code with the MLPTap hook: infra/pg/neurons_harvest.py on branch neurons/harvest (worktree ../interp_research-neurons-harvest).
Models (SPEC_D1 §4.1): Q4B Qwen/Qwen3-4B-Base (36 layers, MLP 9728); G4 google/gemma-3-4b-pt (34 layers, MLP 10240, gelu_tanh);
  O7 allenai/Olmo-3-1025-7B (32 layers, MLP 11008; --no-weights, Hub download). Weight cache authority: infra/pg/matrix_repo_facts.json.
Unit: one pole of a neuron. a = act(gate)·up (the down_proj input). Positive pole a>0, negative pole a<0.
Classes in the parent study: ONE (one job, passed §6.1 blind test), UNREL, UNK, others — read SPEC_D1 for exact names.

## Question
Does being input-clean (class ONE) predict being causally necessary? And what actually happens to code when a code pole is turned off?

## Instrument (shared by both arms)
Pole ablation: forward hook on down_proj input at the pole's layer; set a_i := 0 at every position where sign(a_i) matches the pole's sign
(the other pole is untouched). Everything else unchanged. bf16 weights, hook arithmetic in fp32.
Three mandatory readouts before unblinding (CLAUDE.md Instruments §4):
  - identity pair: hook that rewrites a_i := a_i must reproduce unhooked logits (report max |Δlogit|; must be 0 or fp noise, state the bound).
  - positive control that fires: zeroing the whole MLP output of the pole's layer on the same texts must raise NLL by a stated large amount.
  - floor: ablating a coordinate that never fires on the text (a_i has the wrong sign everywhere) must give ΔNLL exactly 0.
Every gate: floor, ceiling and a cancelled branch (two-sided). Fail loud; no try/except that hides.

## Arm A — population: ONE vs matched non-ONE
Items: for each model, N ONE poles and N matched control poles (non-ONE class from the same verdict file, same model, same layer,
matched on firing rate and mean |a| when firing — spec writer picks the matching rule and N within budget; propose N=100 per model,
fall back to 2 models if budget forces it).
Held-out contexts: each pole's strongest contexts ranked 31–130 in the harvest bank (the explainer saw only the top 30) — confirm the
bank holds them; if not, pick an alternative held-out set and say so.
Measure per pole: (1) own-context ΔNLL = mean over held-out contexts of [NLL(next token | ablated) − NLL(next token | clean)] in nats,
at the positions where the pole fires; (2) collateral ΔNLL on a fixed general text sample (~100k tokens per model, shared by all poles).
Paired summary: per model, median of (ΔNLL_ONE − ΔNLL_matched) with a 95% bootstrap interval over pairs; also report absolute ΔNLL on both sides.
Hypotheses (each with its refuting observation; spec writer finalizes):
  H_cause: ONE poles are more necessary on their own contexts than matched controls. Refuted if the paired interval covers 0 or is negative.
  H_morcos: cleanness does not predict necessity (interval covers 0). Refuted if the interval excludes 0 either way.
  H_readout: ONE poles are LESS necessary (they read the concept, they do not write it). Refuted if interval ≥ 0.
  H_spec: ONE poles do less collateral damage on general text than matched controls. Refuted if the collateral interval covers 0 or reverses.
Thresholds frozen on control data: freeze the "meaningful difference" margin from the spread of control-vs-control pairs (two random non-ONE
poles matched to each other) before unblinding ONE-vs-control. Check the kill condition has room to fire.

## Arm B — code case studies (the fun arm)
Poles: G4 L07N10202- (React useEffect); G4 L06N599+ (Python import … as); Q4B L11N5238+ (SQL FOREIGN KEY); G4 L08N7823+ (SQL REFERENCES);
Q4B L27N2924- (Angular); Q4B L08N3398- (HTML title attribute); Q4B L04N5165+ (TeX). Verify each ID and label against the verdict file.
Each gets one matched control pole (same rule as Arm A).
Prompts: 20 held-out prompts per pole written blind by a writer agent that sees only the label (not the pole's contexts), where the labelled
construct is the natural next thing to write (e.g. a React component whose next line needs an effect; `import numpy` → ` as np`).
Measures: (1) teacher-forced log-prob of the labelled target token(s) at the target position, clean vs ablated vs matched-control-ablated;
(2) 20 sampled continuations (temperature 0.7, 128 new tokens, fixed seeds) per prompt per condition; count occurrences of the construct;
bank every sample (prompt, completion, condition) — the samples are the deliverable of this arm, the counts are the summary.
Pre-registered prediction per pole: write it down before running (e.g. "P(useEffect) drops by at least X nats; substitutes appear").
Refutation: if the ablated log-prob drop is within the matched-control's drop, the pole is not causally special for its label.

## Budget and launch
≤ 12 GPU-hours total. Launcher ./infra/aws_pg/pg, profile fuelos, region us-east-1 explicit, type g6e.2xlarge (O7 may need g6e.4xlarge;
check memory). S3 prefix results/neurons/off/<cell>/<attempt>/ in s3://pg-lineage-769063704696, fresh prefix per attempt.
Save metrics.json inside the loop (after every pole), never only at the end. Poll metrics.json, never job.log.
Offline gate first: the full pipeline with a tiny random model (weight-free, local) runs green and reproduces the identity-pair and floor checks.
First GPU run reproduces one known number from the parent study (e.g. a pole's max |a| on one of its banked contexts) before any new number is trusted.

## Process
Spec writer: worktree ../interp_research-neuronoff, branch neurons/off, writes studies/neuronoff/SPEC.md (+ LIT.md, AUDIT.md).
Code writer: worktree ../interp_research-neuronoff-code, branch neurons/off-code, writes infra/pg/neuron_off_core.py, infra/aws_pg/jobs/neuron_off.py, tests.
Both branch from neurons/explain (it holds the bank); if that branch lacks ./infra/aws_pg/pg or the harvest hook code, say so and pick the branch that has both.
Banned words in all prose: "void", "ledger" (write "cancelled"/"does not count" and "record"/"log"). Code identifiers are exempt.
Never edit CLAUDE.md, .claude/, or the main worktree. Commit named files only. Never run a model locally.
