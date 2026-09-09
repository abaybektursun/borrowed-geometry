# interp_research

Mechanistic-interpretability research on open models. Rules: [`CLAUDE.md`](CLAUDE.md).

## Live

Nothing. The next study starts from a fresh brief.

## Archived

- **DEPTHANCHOR** — [`studies/depthanchor/`](studies/depthanchor/), 2026-09-08/09. Is the depth map
  MolmoAct2-Think emits before every action load-bearing, or decoration? Closed as **H_epi**: the action
  expert does not read its own depth grid as a map and barely reads it at all — shuffling all 100 depth
  cells moves the action by 0.00087 of what swapping the image does, against a frozen margin of 0.11, and
  all four LIBERO suites agree. The paired intervals resolve a difference 2,000× smaller than the whole
  depth channel, so the null is a result rather than an absence. Read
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
- **Storage** — `s3://pg-lineage-769063704696/`: `weights/hf/hub/` (18 models; list of record
  `infra/pg/matrix_repo_facts.json`), `datasets/hf/hub/` (mmlu, wikitext, wmdp, trivia_qa, VQAv2),
  `results/`, `registry/`.
- **Environment** — AMI `pg-env-v1` (torch 2.12; pins in `bake/pip-freeze.txt`). `.pgvenv` at the repo
  root runs the launcher from the laptop, which is a control plane only.
- **Frozen** — `infra/vast/`, `infra/modal_*`, `infra/experiments_tier1/`.
- **Context gate** — [`infra/tools/context_gate.py`](infra/tools/context_gate.py), installed as a hook:
  persistent context (`CLAUDE.md`, `.claude/`, skills, hooks, auto-memory) is read-only for agents; a
  blocked change may be written to the same path under `~/.claude/context-staging/` for the user's review.
