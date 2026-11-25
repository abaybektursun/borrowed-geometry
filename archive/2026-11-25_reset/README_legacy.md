# interp_research

Mechanistic-interpretability research on open models. Rules: [`CLAUDE.md`](CLAUDE.md).

## Live

Nothing. The next study starts from a fresh brief.

## Archived

- **NEURONRW** — [`studies/neuronrw/`](studies/neuronrw/), closed 2026-10-26: do MLP neuron poles write what their input labels say, and does steering them produce the label? No frozen headline; the amended readings sit mostly in poles whose label names their own output token; the held-out test on O7 did not confirm the literal-pole reading; of 37 predictions, 6 missed, 7 landed and 24 could not be scored under the frozen rules. Read [`studies/neuronrw/RESULTS.md`](studies/neuronrw/RESULTS.md).
- **DEPTHOFF** — [`studies/depthoff/`](studies/depthoff/), 2026-09-10/11. **The released
  `MolmoAct2-Think-LIBERO` completes just as many standard LIBERO tasks with its depth block not generated at
  all — 195 of 200 against 194 of 200 — and that saves 54.5 % of per-call inference time.** DEPTHANCHOR and
  POSTCHECK had both shown the action expert does not *read* the depth grid in action-delta terms; neither
  measured whether the policy still *succeeds* without it, and DEPTHANCHOR's 40-episode closed loop could
  only refuse a collapse. Five conditions paired on the same task, initial state and seed across 200
  episodes: as released, an identical re-run (the measured noise floor), the 36 per-layer scalars forced to 0,
  no depth block generated, and another task's image as a positive control. The frozen rule returns
  `no_loss` for not generating the block, and **no single one of the 200 episodes, flipped, would change
  that**. The result is not an empty no-result: swapping the camera image takes the same policy from 194/200 to
  **0/10**, so the image is load-bearing and the depth block built from it is not. Two further findings —
  silencing the pathway saves **no** compute because the block is still generated, and it is worse on every
  axis (`inconclusive`, +8 median steps, 13 flips against the floor's 6); and the depth pathway measurably
  changes *how* the policy moves while not changing *whether* it finishes. Also measured: the depth block's
  real inference cost is **2.20×**, against the **4.4×** DEPTHOPEN's spec asserted with no artifact behind it
  anywhere in this lineage. Read
  [`studies/depthoff/CLOSEOUT.md`](studies/depthoff/CLOSEOUT.md).

- **DEPTHOPEN** — [`studies/depthopen/`](studies/depthopen/), 2026-09-09/10. DEPTHANCHOR found the released
  MolmoAct2 fine-tune's depth grid causally inert and POSTCHECK found its per-layer gate still at
  initialization. This study trained arms that differ only in how much of the depth prefix reaches the action
  expert and asked whether the channel then opens. Closed with two findings. **The gate is placed by a flag,
  not learned**: after 2,600 steps the control's bias sits at −4.0 within 0.0012 and the treatment's at 0.0
  within 3.4e-05, and doubling the budget moves the worst of 36 layers from 0.0012 to 0.0018. **And the gate
  is not the bottleneck**: across a 55× range in how much depth arrives — 0.018, 0.5, no gate at all —
  shuffling the 100 depth cells moves the action 0.000963, 0.001122, 0.001037, and the largest paired
  difference on the same 40 frames is 8 % of a quantity that is itself 0.6 % of the sampler's own noise. The
  behavioural half is cancelled with its reason: at 10,400 samples per arm no arm can do LIBERO (0/200 for
  both), so the edit battery has no room and H_better is not evaluable. Along the way it measured the first
  MolmoAct numbers on LIBERO-plus — **67.5 %** camera viewpoint, **86.5 %** object layout — and corrected a
  hand-typed file count that had cost both parents a false claim. Read
  [`studies/depthopen/CLOSEOUT.md`](studies/depthopen/CLOSEOUT.md).
- **POSTCHECK** — [`studies/postcheck/`](studies/postcheck/), 2026-09-09. DEPTHANCHOR's follow-up: before any
  of it is said in public, does every claim reproduce from a fresh download at a pinned revision, with new
  code where the claim allows? All five do. The gate's 36 biases sit within **0.00027** of sigmoid(-4) in the
  safetensors and within 0.0026 when the model computes them on 40 unseen frames; **1 of 17** released policy
  checkpoints has the gate and **0 of 7** depth command blocks in the published recipe set it; **372 of 1,693**
  listed episodes name a `data/file_index` exactly one too low; the dataset's images are the 180 degree
  rotation of the render buffer (argmax in **20 of 20** episodes at 0.864, and 10/10 against 1, 2 and 0 in
  closed loop); and shuffling the grid moves the action **0.15%** of an image swap. It also corrects its
  parent on one point and finds the mechanism: the prefix is attended (~10% of cross-attention mass) and
  empty. Read [`studies/postcheck/README.md`](studies/postcheck/README.md); the drafted message is
  [`studies/postcheck/MESSAGE.md`](studies/postcheck/MESSAGE.md) and has not been sent.
- **DEPTHANCHOR** — [`studies/depthanchor/`](studies/depthanchor/), 2026-09-08/09. Is the depth map
  MolmoAct2-Think emits before every action load-bearing, or decoration? Closed as **H_epi**: the action
  expert does not read its own depth grid as a map and barely reads it at all — shuffling all 100 depth
  cells moves the action by 0.00087 of what swapping the image does, against a frozen margin of 0.11, and
  all four LIBERO suites agree. The paired intervals resolve a difference 2,000× smaller than the whole
  depth channel, so the no-effect reading is a result rather than an absence. Read
  [`studies/depthanchor/CLOSEOUT.md`](studies/depthanchor/CLOSEOUT.md).
- **VLA-trace → STAGEDIFF and SINKPATCH** — [`studies/vla-trace/`](studies/vla-trace/) (brief),
  [`studies/stagediff/`](studies/stagediff/) and [`studies/sinkpatch/`](studies/sinkpatch/) (two pre-registered
  studies on Qwen3-4B-Instruct → Molmo2 → MolmoAct2 → per-embodiment policies). Does a post-training stage remove
  plain-text capability, and which part of the weight change carries it? Closed as a controlled negative with one
  positive finding (the two robot fine-tunes lose text in different places) and two instrument limits. Read
  [`studies/stagediff/CLOSEOUT.md`](studies/stagediff/CLOSEOUT.md).
- **Borrowed geometry** — [`archive/borrowed-geometry/`](archive/borrowed-geometry/), spring 2026. Whether frozen mid-depth LLM layers can serve as
  a substrate for differentiable memory and algorithmic learning (a Neural Turing Machine on frozen
  Gemma 4 31B). Closed. Holds the program (`ntm/`), its code (`src/`), results, research notes and docs.
- **Lineage** — [`studies/lineage/`](studies/lineage/), May–Sept 2026. What a fine-tune preserves and
  rewrites, across public lineages (Gemma → PaliGemma → π0; Qwen3 → Molmo2 → MolmoAct2), about fifty
  sub-programs, with their figures and reports. Archived 2026-09-04 with no surviving claim: every axis was already published, circular,
  or refuted by its own artifacts. Read only
  [`2026-09-04_DIRECTION_CLOSEOUT.md`](studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md) and
  [`STATE_2026-09-04.md`](studies/lineage/STATE_2026-09-04.md).
- [`archive/2026-09-04/`](archive/2026-09-04/) — the pre-reset rules, auto-memory and skills.
- `research-evaluation/` (2026-07-27) and `research-evaluation-fable/` (2026-11-01) — scored evaluations of
  the repository's past results, kept out of git. They are records of how the work was judged, not
  research inputs; a study does not read them.

## Skills

`research-spec`, `result-review` and `paper-evaluation` live in `~/.claude/skills/` (outside git);
[`aws-pg`](.claude/skills/aws-pg/SKILL.md) is in this repo.

| skill | does |
|---|---|
| `research-spec` | writes a pre-registration: hypotheses with their refuting observations, the exact measurement, frozen thresholds, controls against the best achievable null, a fixed path for saved input/output samples, an autonomous runbook |
| `result-review` | recomputes the numbers that matter from their artifacts, tests whether each gate could have failed, opens the samples, checks for prior publication |
| `paper-evaluation` | tiers papers by what survives adversarial re-analysis and what later work depends on |
| `aws-pg` | operates the launcher below |

## Infrastructure

- **Launcher** — [`infra/aws_pg/`](infra/aws_pg/): `./infra/aws_pg/pg run|watch|ps|kill|audit|reconcile`.
  One ephemeral EC2 instance per job (g6e, L40S), weights synced from S3, results to a versioned bucket,
  an EventBridge reaper, a per-process heartbeat. Profile `fuelos`, region `us-east-1`.
- **Science core** — [`infra/pg/`](infra/pg/): model loading for Qwen3, Molmo2 and MolmoAct2
  (`matrix_models.py`), forward shells (`matrix_forward.py`), cross-family weight names
  (`family_resolvers.py`), one-resident-model activation patching (`cached_donor.py`), statistics and
  validity gates (`matrix_core.py`), the weight-free dry-run audit (`matrix_audit.py`).
- **Storage** — `s3://pg-lineage-769063704696/`: `weights/hf/hub/` (list of record
  `infra/pg/matrix_repo_facts.json`), `datasets/hf/hub/` (mmlu, wikitext, wmdp, trivia_qa, VQAv2),
  `results/`, `registry/`.
- **Environment** — AMI `pg-env-v1` (torch 2.12; pins in `bake/pip-freeze.txt`). `.pgvenv` at the repo
  root runs the launcher from the laptop, which is a control plane only.
- **Frozen** — `infra/vast/`, `infra/modal_*`, `infra/experiments_tier1/`.
- **Context gate** — [`infra/tools/context_gate.py`](infra/tools/context_gate.py), installed as a hook:
  persistent context (`CLAUDE.md`, `.claude/`, skills, hooks, auto-memory) is read-only for agents; a
  blocked change may be written to the same path under `~/.claude/context-staging/` for the user's review.
