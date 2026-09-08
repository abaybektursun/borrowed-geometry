# VLA-TRACE — what robot fine-tuning writes into the language tower

**CLOSED.** This brief was executed as two pre-registered studies, `studies/stagediff/` and `studies/sinkpatch/`;
their record is [`../stagediff/CLOSEOUT.md`](../stagediff/CLOSEOUT.md). The text below is the original brief.

**Started 2026-09-04 in a clean context.** This file is the whole brief. Do not read the archived lineage
program except the two documents named in §7; its context contaminated a full session.

## 1. The question

Narrow fine-tuning leaves readable traces in a model's activations on prompts unrelated to the fine-tuning
data — Minder, Dumas, Slocum, Casademunt, Holmes, West, **Nanda**, *Narrow Finetuning Leaves Clearly Readable
Traces in Activation Differences*, [arXiv 2510.13900](https://arxiv.org/abs/2510.13900) (Activation Difference
Lens, ADL). Their stated gap: *"the underlying mechanisms that produce these detectable biases remain
unclear."* Their one hypothesis: the trace is overfitting to a constant bias shared by every fine-tuning
sample (mixing C4 back in reduces it).

Robot-trajectory fine-tuning is the most constant-format fine-tune that exists. **If the overfitting account
is right, it should leave the strongest trace of any fine-tune.** We measure, on plain-text prompts fed to the
language tower at each stage of an open lineage:

1. **Trace** — does the activation difference (child − parent) decode to robot / manipulation / action
   vocabulary on unrelated text? (ADL, and the Jacobian lens on the difference vector.)
2. **Stage** — how does the trace change across VLM → embodied VLM → insulated VLA post-train → robot-only
   fine-tune?
3. **Boundary** (secondary) — where along the chain, and at which token positions (text / image / action),
   does the vocabulary-indexed readout stop carrying meaning?

## 2. The lineage — verified from HF cards and configs, 2026-09-04

```
Qwen3-4B-Instruct-2507 ─→ [Molmo2 mid-training ckpt, UNRELEASED] ─→ Molmo2-ER ─→ MolmoAct2-Pretrain ─→ MolmoAct2 ─→ MolmoAct2-{DROID,LIBERO,SO100,BimanualYAM}
                                            └→ Molmo2-4B  (SIBLING of the VLA, not its parent → the no-robot control)
```

- Molmo2-4B initialises from **Qwen3-4B-Instruct-2507** (HF card), not the base model.
- MolmoAct2 §2.2: *"Starting from the Molmo2-4B mid-training checkpoint"* — unreleased. Molmo2-4B and
  Molmo2-ER are siblings off it. **The VLA's parent VLM is Molmo2-ER.**
- MolmoAct2 ([2605.02881](https://arxiv.org/abs/2605.02881)) uses knowledge insulation (VLM keys/values
  detached before the action expert) in pre/post-training and **switches it off** for the released
  per-embodiment fine-tunes, which are robot-only, no text rehearsal (§4.3.1). Post-training mix: 46% ER /
  46% Molmo2 / **8% Tulu-3 text**.
- Configs (cached S3 copies): all three text towers are 36-layer, hidden 2560, 32 heads / 8 KV heads.
  MolmoAct2 keeps `lm_head.weight`; vocab **154624 vs 151936** (2688 added action/depth tokens) — restrict any
  vocabulary-indexed readout to the shared prefix and verify row order against the tokenizer. The action
  expert is a separate 36-block DiT (`model.action_expert.*`) cross-attending via `context_k_proj/v_proj`.
- Cached in `s3://pg-lineage-769063704696/weights/hf/hub/`: Qwen3-4B-Base, Qwen3-4B-Instruct-2507, Molmo2-4B,
  Molmo2-ER, MolmoAct2 (= the post-trained multi-embodiment model). **Not cached:** MolmoAct2-Pretrain and
  any per-embodiment fine-tune — seed one of each before the stage measurement.

## 3. Priors — what is taken, verified in full text where marked (ft)

| item | status |
|---|---|
| ADL traces after narrow FT on text LMs; App. D.5 "partially detectable" on domain-adapted VLMs (ft) | published — our object is modality/action-adding, and plain-text readout after robot FT is **not** in the 29 citing papers, GitHub forks or LW/AF |
| mechanism for the trace | open; only overfitting (lightly tested) and prefix-piggyback ([2606.06667](https://arxiv.org/abs/2606.06667), locates, does not explain) |
| Jacobian lens ([2607.15495](https://arxiv.org/abs/2607.15495), ft; code `github.com/anthropics/jacobian-lens`, Apache) | base-vs-post-trained done on Claude (§6, closed weights); **no J-lens on any VLA**; image-token J-lens exists (LW Hawrani; `neil0306/JLensVL`); audio emergence band [2608.24958](https://arxiv.org/abs/2608.24958); trajectory-space logit lens on a driving VLA [2608.07361](https://arxiv.org/abs/2608.07361). The *stage-wise* readability contrast is unclaimed; each piece alone is not |
| Molmo2-ER → MolmoAct2-LIBERO internals | **taken for depth probing**: [2608.08904](https://arxiv.org/abs/2608.08904) (Aug 2026) — late-layer cliff L28–35, localized to late MLP writes; final model only, names the insulation stages in its §3.1 |
| VLM→VLA drift / probes | [2605.30117](https://arxiv.org/abs/2605.30117) VLA-Trace (CKA, π0.5/OpenVLA), [2608.13474](https://arxiv.org/abs/2608.13474) (task-progress probe present in the backbone before robot training), [2510.25616](https://arxiv.org/abs/2510.25616), [2606.31382](https://arxiv.org/abs/2606.31382) (ΔW norm maps) |
| LM→VLM internals | SAE diffing (MMDiff [2608.09928](https://arxiv.org/abs/2608.09928), [2602.08713](https://arxiv.org/abs/2602.08713)); circuit reuse (Venhoff…Nanda [2512.03276](https://arxiv.org/abs/2512.03276)) |
| any instrument spanning LM→VLM→VLA on one lineage | **none** |
| lens/SAE diffing of a VLA against its parent | **none** |
| measured internal mechanism for VLA language loss | **none** (five hypotheses in print, none measured) |
| insulation on/off natural experiment | confounded with data mix (ChatVLA; [2606.19297](https://arxiv.org/abs/2606.19297)); needs our own KI-on robot-only run — MolmoAct2 ran one, unreleased. Secondary at best |
| refusal-direction survival across the VLA hop | LLM→VLM done on Molmo2-8B ([2606.31876](https://arxiv.org/abs/2606.31876)); ~1% of MolmoAct2 training is refusal text by recipe → persistence is the expected null. Not this wave |

Field speed: **23 VLA-internals papers in the 60 days to 2026-09-04.** The open Ai2 chain is being mined
because it is open. Window: weeks.

## 4. Pre-registration — write and freeze BEFORE the first GPU-hour

- **Nulls.** (a) Shuffled-Jacobian null for J-lens (the paper ships none). (b) Random-direction null for the
  decoded difference. (c) **Sibling floor**: Molmo2-4B vs Molmo2-ER — same unreleased parent, no robot data —
  is the trace magnitude that "two siblings" produce; a robot trace must exceed it. (d) Position control:
  text vs image vs action token positions; J-lens semantics are validated only at text positions.
- **Killing observation.** No decoded difference above the sibling floor at any stage → no robot trace;
  report as the paper's result (it falsifies the maximal-constant-bias prediction).
- **Estimand.** Per layer, per stage: rank of robot-vocabulary tokens in the J-lens readout of the mean
  activation difference on N≥100 pretraining-like text prompts (their corpus recipe; quality saturates ~100).
  Paired by prompt. Bootstrap CI over prompts. Report absolute ranks, not fractions of a margin.
- **Confounds to state up front.** Insulation-off and robot-only data change together in the released pair
  (§3). Molmo2's processor inserts BOS and left-pads while the Qwen3 tokenizer adds no BOS (asserted from the
  `Molmo2Forward` docstring — verify on the first forward): a position-0/1 confound for any activation diff.
- **Engineering budget.** `anthropics/jacobian-lens` targets HF decoders; Molmo2/MolmoAct2 are custom
  architectures — budget one day for the adapter before any GPU-hour. Compute per endpoint ≈ 1 GPU-hour
  (4B, all layers), on `g6e.2xlarge`.

## 5. Rules (earned in the archived program; verbatim)

1. Literature search before compute and before a spec. A hole in three specific papers is not a hole in
   the literature.
2. Every pass condition needs both bounds — floor, ceiling, and a VOID branch. One-sided thresholds were
   four of eight unfailable rules.
3. State units and object on both sides before any comparison.
4. A gate must have a registered failing input, and a verdict must read its gates.
5. Bank the instrument's real prompt, top token and probability beside every score; a readout without
   samples is not quotable.
6. A prose summary of an artifact is not the artifact. Never score a running job.
7. Liveness from counters before any status claim; silence is not evidence.
8. Order work by which cell decides the question; write the result doc after the adversarial audit.
9. One writer per file. Every agent that writes code gets its own worktree (`../interp_research-<name>`).
10. The laptop is a control plane. Never run models, downloads, builds or training locally.

## 6. Infrastructure that carries (all on `main` as of 2026-09-04)

- Launcher: `./infra/aws_pg/pg run|watch|ps|kill|audit`, profile `fuelos`, region `us-east-1`, types
  `g6e.2xlarge,g6e.4xlarge`; `.pgvenv` at the repo root (symlink into new worktrees). Skill: `aws-pg`
  (architecture and gotchas current; its 3B/g6e.8xlarge/p5 defaults are stale).
- Weight cache: 18 repos (listing banked in `infra/pg/matrix_repo_facts.json:_meta.bucket_dirs` — never a hand
  list). Datasets cache: mmlu, wikitext, wmdp, trivia_qa, VQAv2 shards.
- Model loading, production-validated for Qwen3 / Molmo2-4B / Molmo2-ER: `infra/pg/matrix_models.py`
  (`KNOWN`, `ROWS["3a","3b","3c-ER","3c-Act"]`, `load_pair`, `_load_model`, `ensure_transformers_pin` —
  Molmo2 needs transformers **4.57.1**, MolmoAct2 runs on **5.9.0**; MolmoAct2 loading is NOT validated, its
  row was parked ×17). Forward shells: `infra/pg/matrix_forward.py` (`TextForward`, `Molmo2Forward`,
  `lm_anatomy` incl. `molmo2`). Cross-family weight names: `infra/pg/family_resolvers.py:qwen3_to_molmo2`
  (att_proj = cat[q;k;v], ff_proj = cat[up;gate], embed → `wte.embedding`). One-resident-model patching:
  `infra/pg/cached_donor.py` (`cache_layer`, `CachedPatchedLM`, `equivalence_check`) — the substrate for an
  activation-difference lens across a pair.
- Statistics and gates: `infra/pg/matrix_core.py` (`bootstrap_fraction`, `bh_reject`, `validity_triple`,
  `null_spread`/`threshold_T` — a dead null raises, `tokenizer_gate`, `preflight_match`); dry-run gates
  `infra/pg/matrix_audit.py:run_gates` (every gate clause needs a registered failing input).
- Code traps that carry: content-relative `position_ids` under left-pad; bank both `' A'`/`'A'` surfaces and
  the actual argmax; pos-0 `o_proj_in` is GQA-repeated V on Qwen3 — no pos-0 coordinate claims from a diff
  lens; fp32 for residual arithmetic, bf16 not bit-stable across instance types; `hf_online_setup()` before
  importing transformers + `HF_HUB_DISABLE_XET=1`; `pg run --args " ..."` leading space; fresh S3 prefix per
  attempt; Qwen3 tied embeddings vs Molmo2 untied; compare embed/head on shared vocab rows only.
- Reconciler `com.pglineage.reconcile` is **unloaded** (2026-09-04). If reloaded: re-point the plist, set
  `PG_RECONCILE_AUTONOMOUS=0` until a job is in flight. Vast lane frozen (4–5B fits an L40S).

## 7. From the archive, read only these

- `studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md` — what closed and why, §8 the tier list this wave came
  from, §9 the value audit.
- `studies/lineage/STATE_2026-09-04.md` — the Adam/subspace closure, if the word "conserved subspace" ever
  comes up.
Everything else there is historical and was found to contain claims its own artifacts refute.

## 8. Layout as work starts

`SPEC.md` (the frozen pre-registration, §4 expanded) · `JOURNAL.md` (starts at the first launch; date · what
changed · why · what is open) · `CLAIMS_LEDGER.md` (fresh IDs, T1…) · `results/` (metrics.json per run, S3
prefix `results/vlatrace_*`). The MATS form answers (`mats-application/FORM.md`) are written from the first
result, not before it.
