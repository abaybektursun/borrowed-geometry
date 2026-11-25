# PARALLAX π0 endpoint gate — two instruments, no borrowed success

**Status:** frozen instrument design `parallax-pi0-endpoint-gate-v1`; no endpoint arm freeze, paid
authorization, model/data read, LIBERO rollout, science claim, or promotion.

**Parent spec:** `2026-07-15_parallax_spec.md`, Q6/Q7 and section 9.4.

**Priority boundary:** the clean primary PG1 interface cell remains the next paid scientific fact.
This gate is weight-free preparation while its live Vast H100 price gate is red. It cannot displace,
reinterpret, or borrow range from that cell.

## 1. The question and the two ways to be fooled

The later primary-lineage endpoint is:

```
SigLIP + Gemma 1 -> PaliGemma 1 -> π0
```

The endpoint study eventually asks which fusion-era text/VQA capabilities and structures survive
robot specialization, and whether language interventions affect robot control. Before asking that,
two independent instruments must work:

1. a **text/VQA readout** from π0's internal PaliGemma that does not accidentally read the action
   expert; and
2. a **robot-native readout** whose LIBERO environment and known task-adapted control have range.

The strongest text rival is an attractive but invalid shortcut: the inherited class exposes an
`lm_head`, yet its inherited conditional-generation forward may not remain numerically equivalent
after LeRobot replaces the decoder. The strongest robot rival is equally dangerous: zero success
from the studied `pi0_base` could mean either specialization loss or simply that an unfine-tuned base
policy was evaluated on a foreign task distribution. Each rival has its own positive control and
VOID branch.

The two instruments are adjudicated separately. One green instrument cannot rescue the other.

## 2. Frozen identities and source evidence

| Object | Frozen identity | Role |
|---|---|---|
| fused reference | `google/paligemma-3b-pt-224@35e4f46485b4d07967e7e9935bc3786aad50687c` | intact PG1 text/VQA reference |
| studied endpoint | `lerobot/pi0_base@25c379b52ba2ff8788cab921758a3cc3fe3f77f2` | primary later endpoint |
| optional later endpoint | `lerobot/pi05_base@7de663972b7817d2c4cf2d84c821153dfea772e9` | not licensed by this gate |
| π runtime | LeRobot commit `3f2179f3b69708b6ad009b2e7685dd9d05269ee1` | exact implementation |
| tokenizer | exact PG1 tokenizer snapshot above | common within-lineage text coordinate |
| robot positive control | unresolved exact immutable revision of the official LIBERO-finetuned π0 checkpoint | instrument control only; blocks rollout until resolved |
| LIBERO runtime/tasks | unresolved exact source/environment revision and task IDs | blocks rollout until frozen after cloud-only metadata enumeration |

The pinned LeRobot source constructs `PaliGemmaForConditionalGenerationWithPiGemma`, which inherits
the Transformers conditional-generation class and replaces its model with a PiGemma-decoder-backed
PaliGemma. The policy then stores it at
`policy.model.paligemma_with_expert.paligemma`; the robot action expert is the sibling
`gemma_expert`, and the action projection is another sibling. This is source-level evidence for a
**candidate route**, not evidence that the route emits valid text logits.

Authoritative source anchors:

- exact π0 construction and prefix route:
  `https://github.com/huggingface/lerobot/blob/3f2179f3b69708b6ad009b2e7685dd9d05269ee1/src/lerobot/policies/pi0/modeling_pi0.py`
- exact custom PaliGemma inheritance:
  `https://github.com/huggingface/lerobot/blob/3f2179f3b69708b6ad009b2e7685dd9d05269ee1/src/lerobot/policies/pi_gemma.py`
- official LIBERO-finetuned model card and evaluation example:
  `https://huggingface.co/lerobot/pi0_libero_finetuned`

Aliases and default branches never count as checkpoint identity. Exact revision and content hashes
must be resolved before any robot-native model read.

## 3. Staged minimum-decisive gate

### P0 — weight-free contract, now

`infra/vast/parallax/pi_endpoint_instrument.py` must pass planted fixtures for:

- exact internal VLM resolution;
- 257,152 x 2,048 embedding/head shape and action-component non-aliasing;
- VLM-only hook traces;
- inherited-versus-manual logit identity;
- causal candidate-suffix scoring with additive-logit invariance;
- paired action contrasts;
- Wilson robot-success intervals; and
- every GREEN, RED, PENDING, and VOID adjudication branch.

P0 runs locally only because it is tiny pure-Python source/fixtures. It imports no Torch,
Transformers, LeRobot, model, dataset, simulator, container, or dependency resolver.

### P1 — cloud metadata freeze, no GPU science

Use an isolated AWS CPU control job, with every AWS CLI invocation carrying literal
`--profile fuelos --region us-east-1`, to resolve only small metadata:

1. the canonical immutable repo/revision and file manifest behind the official
   `pi0_libero_finetuned` alias;
2. the exact LIBERO/LeRobot source revisions compatible with the pinned π runtime;
3. enumerated task suite names, ordered deterministically as `object`, `spatial`, `goal`, then
   `long` where the pinned runtime exposes them;
4. observation keys, camera order, state/action dimensions, normalization statistics, episode
   horizon, success predicate, and reset/step API; and
5. immutable S3 source keys for already-owned π0/PG1 inputs, without downloading any object to the
   laptop.

P1 may not create a Vast instance, read model weights, install a simulator on the laptop, select
tasks by observed endpoint behavior, or emit a green endpoint gate. The output is a content-hashed
metadata freeze plus an explicit list of unresolved fields. Any unresolved field keeps P2 off.

### P2 — one real-model mechanical rehearsal

P2 requires a separate no-create receipt, planted-test receipt, one-shot execution freeze, current
literal-cheapest eligible all-region H100 under its pre-frozen ceiling, immutable AWS S3 inputs,
80 GB disposable scratch, no Vast persistent volume, no automatic retry, and the existing terminal
archive/destroy/account-zero lifecycle.

One H100 loads one model at a time and runs only:

- one intact PG1 text/VQA positive-control minibatch;
- one π0 internal-text route on the same discovery-only items;
- one LIBERO environment reset/step smoke;
- two discovery episodes from the first frozen task for the immutable LIBERO-finetuned instrument
  control; and
- paired `pi0_base` action inference on identical image/state/noise with correct versus shuffled
  instructions.

P2 is mechanical discovery only. Two episodes cannot support a success claim. No confirmation item,
endpoint arm, recovery surface, localization, or π0.5 row is licensed.

### P3 — endpoint arm freeze, only after P2 range

Only a green P2 can freeze:

- the exact text/VQA interface-cube discovery and confirmation hashes;
- the LIBERO task subset and episode seeds;
- enough episodes for a predeclared interval width or MDE;
- action-distribution metrics and instruction interventions;
- robot success and language-intervention collateral;
- multiplicity, exclusion, stop, and promotion rules; and
- the one-cell runtime/cost/storage projection.

The P3 launch packet is a separate decision. P2 success never silently authorizes it.

## 4. Text/VQA contract

The real runner must prove all of the following on the exact π0 revision:

1. native strict load after the frozen LeRobot key fixer, with zero missing and unexpected keys;
2. exact PG1 tokenizer file hashes and token-ID replay;
3. exact resolver path `model.paligemma_with_expert.paligemma`;
4. `lm_head` and input-embedding shapes `[257152, 2048]`;
5. inherited conditional-generation forward returns finite logits with vocabulary 257,152;
6. those logits match `lm_head(last_hidden_state)` on the same inputs within frozen dtype-specific
   tolerances;
7. observational hooks fire on vision tower, language model, and `lm_head`, while hooks on
   `gemma_expert`, `action_in_proj`, and `action_out_proj` fire exactly zero times;
8. candidate suffix scores reproduce the existing PG1 scorer on planted logits and a real intact
   PG1 replay; and
9. the intact PG1 positive control moves before π0 range is interpreted.

Discovery items are chosen without endpoint outputs: take the lowest deterministic item hashes from
the already-frozen PG1 discovery split after stratifying by the existing task labels. Their hashes,
prompts, targets, correct images, and within-stratum shuffled-image donors must be frozen at P1.
Confirmation items remain unreadable.

Text outcomes:

| Evidence | Verdict | Meaning |
|---|---|---|
| any identity, logit, scorer, or action-isolation failure | `VOID_TEXT_ROUTE_CONTRACT` | no π text claim |
| intact PG1 positive control fails | `VOID_TEXT_REFERENCE_POSITIVE_CONTROL` | task/readout has no range |
| PG1 control green and π correct-vs-shuffled image range green | `GREEN_PI_TEXT_VQA_MECHANICAL_RANGE` | P3 text arm may be designed |
| valid route but π has no discovery range | `RED_PI_TEXT_VQA_NO_RANGE` | endpoint boundary at this view; no larger text grid by default |

No text result is compared numerically to PG2-mix. Later endpoint rows are analogous readouts, not
replications or a PG1-to-PG2 chain.

## 5. Robot-native contract

The official LIBERO-finetuned checkpoint is an **instrument control**, not part of the primary
lineage and not a substitute for `pi0_base`. It proves that the exact environment, preprocessing,
normalization, action postprocessing, horizon, and success predicate can produce range.

Every paired action intervention holds image frames, camera masks/order, state, normalization,
initial diffusion noise, inference steps, environment seed, and action postprocessing fixed. Only
the language instruction changes to a frozen within-task shuffled donor. Report per-step/chunk:

- action mean, standard deviation, extrema, and finite count;
- L2 and normalized-L2 correct-versus-shuffled shift;
- cosine agreement;
- saturation and clipping fractions; and
- environment success with Wilson intervals at the later P3 episode count.

Robot outcomes:

| Evidence | Verdict | Meaning |
|---|---|---|
| environment/revision/task/reset/action contract fails | `VOID_ROBOT_ENVIRONMENT_CONTRACT` | no robot claim |
| immutable LIBERO-finetuned control has no P2 range | `VOID_ROBOT_NATIVE_POSITIVE_CONTROL` | simulator/instrument not certified |
| control green and `pi0_base` actions change under instruction intervention | `GREEN_PI0_BASE_ROBOT_MECHANICAL_RANGE` | P3 robot arm may be designed |
| control green but `pi0_base` has no paired action range | `RED_PI0_BASE_ROBOT_NO_INSTRUCTION_RANGE` | valid endpoint boundary for this intervention; not evidence of general robot failure |

P2 robot success from `pi0_base` is descriptive only. A base-policy zero is never interpreted as
loss of skill without a valid within-endpoint reachable ceiling.

## 6. Confounds and kill conditions

| Confound | Binding control |
|---|---|
| inherited class mistaken for valid logits | inherited/manual logit identity plus real PG1 scorer replay |
| action expert accidentally supplies text signal | exact path and zero forbidden-module hook counts |
| tokenizer drift | exact tokenizer files and token-ID replay |
| image effect is prompt/token-length effect | same prompt/tokens, correct-vs-shuffled image only |
| three repeated π cameras inflate image evidence | camera count/order reported; text gate uses a separately frozen single-image internal VLM route |
| shuffled instruction changes state/noise | paired identity hashes for every nonlanguage input |
| base π0 is not LIBERO-adapted | separate immutable task-adapted instrument control; base success descriptive |
| model alias moves | exact revision and content manifest required before read |
| task cherry-picking | deterministic pre-output task/item order and all rejections retained |
| tiny rehearsal overclaimed | P2 explicitly mechanical; P3 uncertainty/episodes freeze later |
| laptop receives heavy artifacts | cloud-only model/env/dependency work; S3 durable bank; laptop text/code only |

Immediate kill conditions are revision drift, non-strict load, nonfinite logits/actions, logit-route
identity failure, any forbidden action hook during text scoring, failed PG1 text control, failed
LIBERO native control, archive/read-back failure, or any lifecycle inability to destroy and prove
account zero.

## 7. Authorization and claim boundary

This document authorizes only P0 source and planted fixtures. It explicitly does **not** authorize:

- a Vast instance or volume;
- an H100, model load, data read, simulator install, or rollout;
- an AWS GPU or any AWS profile other than `fuelos`;
- local dependency resolution, container work, model/data download, or simulator work;
- confirmation access, endpoint science, promotion, recovery/localization, π0.5, or a broad run;
- automatic retry; or
- a direct replication claim between π and PG2-mix.

The next legal boundary is a separate P1 cloud-metadata packet with no paid GPU authority.
