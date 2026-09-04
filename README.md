# interp_research

Mechanistic-interpretability research on open models. Rules for working here: [`CLAUDE.md`](CLAUDE.md).

## Live — `studies/vla-trace/`

Does fine-tuning a vision-language model into a robot policy leave readable traces in its language
tower on plain-text prompts? Lineage: Qwen3-4B-Instruct → Molmo2-ER → MolmoAct2 → per-embodiment
policies, all open and all cached. Instruments: the Activation Difference Lens
([2510.13900](https://arxiv.org/abs/2510.13900)) and the Jacobian lens
([2607.15495](https://arxiv.org/abs/2607.15495)). Question, verified lineage, priors, nulls and rules:
[`studies/vla-trace/README.md`](studies/vla-trace/README.md).

## Archived

- **Borrowed geometry — [`ntm/`](ntm/), spring 2026.** Tested whether frozen mid-depth LLM layers form
  a reusable geometric substrate for differentiable memory and algorithmic learning (a Neural Turing
  Machine on frozen Gemma 4 31B). Closed; kept for the record.
- **Lineage — [`studies/lineage/`](studies/lineage/), May–Sept 2026.** What a fine-tune preserves and
  what it rewrites, measured across public model lineages (Gemma → PaliGemma → π0; Qwen3 → Molmo2 →
  MolmoAct2) in about fifty sub-programs. Archived 2026-09-04 with no surviving claim: every axis was
  already published, circular, or refuted by its own artifacts. Read only
  [`2026-09-04_DIRECTION_CLOSEOUT.md`](studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md) and
  [`STATE_2026-09-04.md`](studies/lineage/STATE_2026-09-04.md).
- **[`archive/2026-09-04/`](archive/2026-09-04/)** — the pre-reset rules, auto-memory and skills, frozen.

## Skills

Live copies are in `~/.claude/skills/` (outside git); `aws-pg` is in this repo.

| skill | what it does |
|---|---|
| `research-spec` | writes a pre-registration: hypotheses with the observation that refutes each, the exact measurement, thresholds frozen on control data, controls against the best achievable null, a fixed path for saved input/output samples, a runbook an agent can execute without asking |
| `result-review` | recomputes every number that matters from its artifact, tests whether each gate could have failed, opens the samples, checks whether the result is already published, lands every finding in one place |
| `paper-evaluation` | tiers papers by what survives adversarial re-analysis and what later work depends on |
| `aws-pg` ([`.claude/skills/aws-pg/`](.claude/skills/aws-pg/SKILL.md)) | operates the launcher below |

## MLOps infrastructure

- **Launcher — [`infra/aws_pg/`](infra/aws_pg/).** `./infra/aws_pg/pg run|watch|ps|kill|audit|reconcile`.
  One ephemeral EC2 instance per job (g6e, L40S), weights synced from S3, results to a versioned
  bucket, an EventBridge reaper, a per-process heartbeat. Profile `fuelos`, region `us-east-1`.
- **Science core — [`infra/pg/`](infra/pg/).** Model loading for Qwen3, Molmo2 and MolmoAct2
  (`matrix_models.py`), forward shells (`matrix_forward.py`), cross-family weight names
  (`family_resolvers.py`), one-resident-model activation patching (`cached_donor.py`), statistics and
  validity gates (`matrix_core.py`), the weight-free dry-run audit (`matrix_audit.py`).
- **Storage — `s3://pg-lineage-769063704696/`.** `weights/hf/hub/` (18 models; the list of record is
  `infra/pg/matrix_repo_facts.json`), `datasets/hf/hub/` (mmlu, wikitext, wmdp, trivia_qa, VQAv2),
  `results/`, `registry/`.
- **Environment.** AMI `pg-env-v1` (torch 2.12; pins in `bake/pip-freeze.txt`). `.pgvenv` at the repo
  root runs the launcher from the laptop, which is a control plane only — no models, downloads or
  training run locally.
- **Frozen.** `infra/vast/` (the Vast.ai lane), `infra/modal_*` (no credits), `infra/experiments_tier1/`
  (NTM era).
- **Context gate.** `~/.claude/hooks/context_gate.py` makes standing context — every `CLAUDE.md`, `.claude/`
  directories, skills, hooks, auto-memory — read-only for agents: a write is staged in
  `~/.claude/context-staging/` and blocked; a human review promotes proposals (`context_gate.py list|unlock|lock`).
  Memory proposals carry a quality verdict; the index stays under 250 words and holds pointers only.
