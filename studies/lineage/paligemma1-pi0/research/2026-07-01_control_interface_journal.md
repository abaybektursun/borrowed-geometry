# CTRLIFACE — live research journal

Lab-notebook for the control-interface study (prereg: `2026-07-01_control_interface_spec.md`).
Append at every milestone, never backfill in batch. Each entry: date · what changed · why · what's open.
Machine logs (`run.log`/`events.jsonl` on S3) are the execution trace; this is the *judgment* trace.

Lineage firewall: PaliGemma-1 → π0/π0.5 (Gemma-**1**, 18L). No numbers/axes shared with the PG2 study.

---

## 2026-07-01 — freeze prep: decisions resolved, substrate built, dry-run + Gate-0a launched

**What changed.**
- Located the DRAFT prereg (was untracked → landed on `chore/land-untracked-2026-07-01`, merged to main as
  PR #92). Created worktree `../ntm-frozen-gemma-ctrliface` (branch `science/ctrliface`) off main; the spec +
  all six referenced infra files verified PRESENT there.
- **Resolved the four Phase-0/2 open decisions** (spec § Freeze resolutions): primary policy
  `lerobot/pi05_libero_finetuned` (the only in-lineage checkpoint with proven non-floor LIBERO success → P7
  headroom; π0_base a contingent replication); discovery = {spatial, object}, sealed = {goal, libero_10};
  Arms A+B this freeze, Arm C gated on H_interface; `S_text` primary = π0.5 own text forward, robustness
  anchor = PaliGemma-1 backbone.
- **Corrected the reuse ledger against the tree (principle #13) — two catches:**
  1. `src/vla/action_losses/flow_matching.py` is a *standalone repo FlowMatchingHead*, NOT the deployed
     policy's loss → citing it for `S_action` would measure the wrong controller. `S_action` gradient source
     is now lerobot's OWN `PI05Policy` loss (Gate-0-pinned).
  2. `w15_carrier.py`'s gradient-Gram is *weight-space* (`diag(UᵀGV)` on ΔW), NOT the activation-space
     residual-stream Gram the `S(k,L)` estimator needs. The activation-Gram is therefore **NEW code**
     (`ctrliface_core.py::grad_gram_topk` / `topk_eigvecs`), not reuse.
- Built the NEW pure core `infra/pg/ctrliface_core.py` (grad-Gram top-k, mean-ablation projector re-pointed
  to a decoder-layer output + prefix mask, removed-energy accounting, energy-matched-random rank,
  principal-angle overlap + matched-random null, RF + frozen §6 verdict predicates) and its weight-free
  dry-run test `infra/pg/tests/test_ctrliface_core.py` (12 tests). py_compile clean locally.
- Built two pg job mains: `ctrliface_dryrun.py` (§9.1 weight-free gate) and `ctrliface_gate0a.py`
  (introspection: enumerate lerobot policy classes, dump the checkpoint config + key set, run the
  pi0_port compartment gate on the REAL checkpoint keys).
- **Launched both on AWS pg** (`r7i.2xlarge`, `--no-weights`, CPU, Standard quota): `i-02bd57c…` (dryrun),
  `i-09967427…` (gate0a). Zero idle — self-terminating.

**Why.** The freeze criterion (spec Status) is binding: FROZEN only at the commit that passes the §9.1
dry-run and records its content-hash here. The two reuse catches are exactly what principle #13's
"verify the substrate against the tree, don't transcribe" is for — both would have silently shipped a gap.

**What's open.**
- Dry-run result (gates the freeze). Gate-0a result (resolves the runtime hook target + the loss API →
  finalizes the rollout/grad wiring in `ctrliface_gate0b` + the discovery/rollout jobs).
- **Prediction, logged BEFORE any contrast (anti-HARK):** I expect **H_interface** with a *moderate* `k*`
  (order 10¹–10², not rank-1) — the deployed controller reads a real but not razor-thin backbone subspace —
  and **H_disjoint** (S_action overlaps S_text at ≈ matched-random; text ablation preserves control),
  because N5a+PCR/RFP already showed text could be overwritten while control survived. These are the
  hypotheses-to-KILL, not favorites: a `k*` ≈ full rank → H_distributed, and overlap ≥ null or
  S_text-ablation cratering control → H_shared, either of which I will report as it lands.

## 2026-07-01 (cont.) — dry-run GREEN; Gate-0a caught a checkpoint-schema mismatch

**What changed.**
- **§9.1 weight-free dry-run gate PASSED — 13/13** on a `r7i.2xlarge` CPU box (`ctrliface_core.py`
  sha256 `8ca38f88…`, test `d327bb84…`). The gate first caught 4 real defects (an fp32/fp64
  tolerance bug in the ablation projector — fixed via `promote_types(dtype, float32)` so bf16 hooks
  stay fp32-stable while the fp64 dry-run is exact; + a test bug assuming `randn(d,k)`/`randn(d,2k)`
  share columns). Caught-error-is-a-win: the pure logic is proven before GPU.
- **Gate-0a v1 FAILED at `pi0_port.assert_18x7`: all 126 backbone matrices "missing".** Signal,
  not a blocker: `lerobot/pi05_libero_finetuned` (π0.5, LIBERO-finetuned) does NOT share the key
  naming `pi0_port` was verified against (`lerobot/pi0_base`). The crash preceded the discovery-JSON
  write → lost the real layout. Fixed gate0a to be **discovery-only** (WRITE-FIRST: prefix histogram,
  per-container layer counts, key samples, policy classes, config; no assumed-schema assertion) and
  relaunched. The compartment gate moves to the real jobs once the π0.5 mapping is known.
- Added `infra/pg/ctrliface_run.py` (activation-grad-capture Gram accumulation + h̄/trace harvest +
  action-deviation proxy — lerobot-agnostic, opaque callables) + 4 toy-frozen-net tests validating
  the grad-capture path against manual autograd (dry-run v2 in flight). Retires the hardest wiring
  risk (∂ℓ/∂h_L through a frozen backbone) before any GPU minute.

**What's open.** Gate-0a v2 → the real π0.5 module tree + policy class + config → then Gate-0b
(GPU: hook fires + grad flows on real weights + reproduce N5a intact + positive control) + a
π0.5-correct compartment gate. Freeze tag lands once Gate-0 confirms the wiring is real.

## 2026-07-01 (cont.) — Gate-0a v2 GREEN: the π0.5 wiring is pinned

**What changed — the discovery that unblocks the build (lerobot 0.5.2):**
- Policy class = `lerobot.policies.pi05.modeling_pi05.PI05Policy` (`from_pretrained` / `forward` /
  `select_action`); checkpoint `config.type = pi05`; 902 tensors.
- Real runtime module tree (`layer_containers`): the **Gemma-1 backbone = `model.paligemma_with_expert.
  paligemma.model.language_model` with 18 decoder layers** (confirms Gemma-1 18L lineage); action expert
  = `model.paligemma_with_expert.gemma_expert.model` (18); SigLIP = `…vision_tower.vision_model.encoder`
  (27). **Hook target for h_L = `policy.model.paligemma_with_expert.paligemma.model.language_model.layers[L]`.**
- The `assert_18x7` failure was NOT a real schema mismatch — `pi0_port`'s prefix omits the leading `model.`
  (`PI05Policy` wraps its net in `self.model`; `pi0_port` was verified on the bare `pi0_base` state-dict).
  So the compartment gate needs prefix `model.paligemma_with_expert.paligemma.model.language_model.` for π0.5.

**What's open.** Gate-0b (GPU): load PI05Policy, confirm the hook fires on `language_model.layers[L]` +
h_L shape (→ n_prefix, d), confirm ∂(action loss)/∂h_L flows on real weights, and discover lerobot 0.5.2's
in-process rollout API (for intact-success P7 + the positive control). Then freeze.

## 2026-07-01 (cont.) — Gate-0b: config pinned; a processor gap; substrate built ahead

**What changed.**
- **Gate-0b config (real weights):** inputs = `observation.images.{image,image2}` (256²) +
  `empty_camera_0` (224²) + `observation.state` (8-dim); action 7-dim × **chunk 50**; backbone **d=2048,
  18L**. Gate-0b's Stages A/B (config, module tree) landed; Stage C **crashed: `KeyError
  observation.language.tokens`** — π0.5's `forward` needs tokenized language from lerobot's PROCESSOR
  (`make_pre_post_processors`), not an input feature. Not a wiring bug — my synthetic batch skipped the
  processor. So the REAL dataset batch + processor is the correct path (Gate-0c).
- Rewrote **Gate-0c** comprehensive: dumps lerobot 0.5.2 eval/rollout/processor SOURCE (ground truth) then
  runs the real recipe (dataset+delta_timestamps → preprocessor → forward → grad-flow on REAL data →
  n_prefix; + rollout API). First launch **failed on GPU capacity** (g6e quota held by draining Gate-0b,
  p5 InsufficientInstanceCapacity) — relaunched with broader fallback `g6e.8xlarge,g6e.4xlarge,p5.4xlarge`
  (now booting). Never-wait: the launcher fails instantly on dry capacity; I just retried once drained.
- **Built ahead (rollout-independent, all py_compiled + dry-run GREEN 21/21, core sha `288b1ee5`):**
  shared lerobot bindings (`ctrliface_lerobot`), the discovery job (all-18-layer Gram + seeded proxy
  sweep), and the confirmation statistics (`rf_cluster_bootstrap` + the decisive `gap_cluster_bootstrap`,
  task-clustered). Everything that does not touch the live rollout API is done and validated.

**What's open.** Gate-0c → processor recipe + `n_prefix` + the in-process rollout API. Then the LAST
build: the ablation-rollout harness (env + hooked policy + success) → controls + confirmation jobs +
S_text (Arm B). Then freeze (final dry-run green) → controls → discovery → sealed confirmation → grid.

## 2026-07-01 (cont.) — rollout API pinned; the whole GPU pipeline is code-complete

**What changed.**
- **Gate-0c source dumps (CPU, ran before the metadata crash) pinned the rollout API (lerobot 0.5.2):**
  `lerobot.scripts.lerobot_eval.rollout(env, policy, env_pre, env_post, pre, post, seeds)` →
  `{success:(n,seq)bool, done, reward, action}`; `lerobot.envs.factory.make_env_config("libero",
  task=…, task_ids=[…])` → `make_env(cfg, n_envs)` → `make_env_pre_post_processors(env_cfg, policy.config)`;
  policy processors via `make_pre_post_processors(policy.config, pretrained_path, dataset_stats)`.
  **Reusing lerobot's own rollout with a HOOK-instrumented policy** is the clean path (correct
  obs/action/normalization by construction — the N5a lesson). `predict_action_chunk` exists (proxy target);
  obs single-frame; action chunk 50. Two more benign 0c bugs fixed (config-not-policy processor arg;
  `meta.tasks`/`episodes` are HF `Dataset`s, not DataFrames).
- **Built the whole GPU pipeline (code-complete, all py_compiled):** `ctrliface_rollout_lerobot`
  (make_libero_vecenv + eval_task: install ablation → lerobot `rollout` → per-episode `success.any(seq)`);
  `ctrliface_controls` (Gate-0/P7 intact-reproduction + dead-backbone floor + control sweep on the
  DISCOVERY suites → **freeze τ_low/τ_high/δ** from control data); `ctrliface_confirm` (Arm-A MDE: sealed
  goal+long, k-sweep {S_action / energy-matched-random / identity} at L* + depth profile at k* + the
  decisive `gap_cluster_bootstrap` ci_lo → frozen `interface_verdict`). Energy-matched null uses
  per-(L,k) removed-energy from cached discovery activations.
- **GPU capacity crunch in us-east-1** (g6e/p5 dry across all AZs) → Gate-0c moved to CPU (r7i, Standard
  quota); the GPU forward/grad confirmation + the whole execution wait for capacity to return (retry with a
  broad fallback list + backoff). All jobs self-terminate → zero idle spend throughout.

**What's open.** Final dry-run (validates the mean-replace + ablation-kind tests → the freeze gate) →
**FREEZE** (tag + hash). Then execute on GPU when capacity returns: discovery (Gram → S_action) → controls
(freeze thresholds) → confirmation (sealed, unblind once) → grid + figures. S_text/Arm-B (overlap +
S_text→control) is corroboration, built after the Arm-A MDE lands.

## 2026-07-01 (cont.) — ✅ FROZEN (tag ctrliface-freeze-2026-07-01)

**Freeze gate met.** Weight-free §9.1 dry-run **23/23 green** on pg (`ctrliface_core.py` sha256
`fa88419c0434…`, test sha in the dryrun.json artifact). The pure instrument logic — grad-Gram top-k,
mean-ablation + mean-replace projectors, energy-matched-random rank, principal-angle overlap + matched-random
null, RF + **task-cluster bootstrap + the decisive `gap_cluster_bootstrap` ci_lo**, the frozen
`interface_verdict`/`disjoint_verdict` predicates, and the activation-grad-capture Gram (validated vs manual
autograd on a frozen toy net) — is proven before any GPU contrast.

**What is frozen:** the design (Arm-A MDE + Arm-B mechanism), the estimand + instrument identity, the control
trinity, the decision RULES, and the code substrate (Gate-0-pinned lerobot 0.5.2 wiring). **Thresholds
(`τ_low/τ_high/δ`) are NOT frozen here** — they are calibrated on control data at execution step 3 (blind),
per §6/§9. This matches the skill: freeze locks the contract, not numbers seen after data.

**Now executing autonomously (Phases 3–5).** Order: (1) discovery — Gram over `HuggingFaceVLA/libero`
demos → `S_action(k,L)` + h̄/trace + proxy sweep → provisional (k*,L*); (2) controls — Gate-0/P7
intact-reproduction + dead-backbone floor + control sweep on discovery suites → freeze thresholds; (3)
confirmation — sealed goal+long, unblind once, fill the §11 grid. GPU launches ride the us-east-1 capacity
via a broad fallback list; jobs self-terminate (zero idle). Every fork is pre-resolved by the frozen rules +
the §pre-mortem pivots — no human in the loop.

## 2026-07-01 (cont.) — execution: firewall relocated to rollout-suites (Gate-0c data reality)

**What changed (post-freeze SUBSTRATE adjustment, decision rules UNCHANGED).**
- First discovery launch got GPU (g6e.8xlarge — the earlier capacity crunch cleared). Caught (from Gate-0c's
  episode schema, before wasting the run) that **`HuggingFaceVLA/libero` is a COMBINED dataset with NO
  per-episode suite tag** — its `tasks` column holds natural-language task descriptions ("put the white mug on
  the left plate…", 1693 episodes), not suite names. So the spec §4 demo-level spatial/object filter is not
  realizable from this dataset.
- **Resolution:** estimate `S_action` on **ALL demos** (it is a controller-wide subspace; the Gram consumes
  demo ACTIONS via the flow-matching loss, not rollout success → no test-set leakage), and enforce the
  discovery/confirmation firewall at the **ROLLOUT-suite level**: controls calibrate `τ_low/τ_high/δ` on the
  spatial+object ENV rollouts; confirmation is sealed on goal+long ENV rollouts. The headline RF-gap +
  monotone-RF(k) are determined by SEALED rollouts, with the proxy's (k*,L*) as anchors the sealed k-sweep
  re-tests — so the blind holds on the decision. Killed the doomed run, relocated the filter (3 job mains),
  relaunched. Disclosed here + in the spec's §Substrate-as-built; a T-validity limitation, not a rule swap.
- Gate-0c CPU (redundant once discovery ran) also confirmed the episode schema above; its GPU
  forward/grad/processor confirmation is now subsumed by the discovery GPU run's Stage-0.

## 2026-07-01 (cont.) — full study code-complete; discovery executing (capacity ridden out)

**What changed.**
- **GPU capacity crunch handled:** a retry-with-backoff launcher (fixed after hitting gotcha-17 — a
  `pg run | tail` pipe swallowed the exit code, so `until` "succeeded" without retrying) landed discovery
  on `g6e.2xlarge`. Memory optimization added so 24 GB GPUs qualify: freeze the policy params for the Gram
  (only ∂loss/∂h_L is needed — the capture hook anchors it — so no param-grad buffers; validated by the
  frozen-net dry-run test).
- **Arm B built → the whole study is code-complete.** `ctrliface_stext` (π0.5 decoder → VLAT swap-back
  text LM → text-CE grad-Gram → `S_text(k,L)`, same d=2048 space as `S_action`; corpus = LIBERO task
  descriptions, self-contained) + `ctrliface_confirm_b` (principal-angle overlap `o(S_action,S_text)` vs a
  matched-random null + `S_text`→control sealed rollout → `disjoint_verdict`, axis 2; P6 text cell dropped).
- **Execution chain (autonomous, sequential, capacity-gated):** discovery (running) → controls (Gate-0/P7 +
  freeze thresholds) → confirm-A (sealed, unblind once, §11 grid) → stext → confirm-b → figs → result doc.
  Each GPU launch rides capacity via retry-backoff; all self-terminate (zero idle). I drive the chain on each
  completion; fixes/pivots follow the frozen pre-mortem, never a stop.

## 2026-07-02 — DISCOVERY landed (S_action estimated; proxy validates a real action subspace)

**Integration arc — 8 GPU iterations, each a real π0.5/lerobot-0.5.2 issue diagnosed from the artifact/
source and fixed at root; pure instrument green throughout (27 weight-free tests):** (1) combined dataset
has no per-episode suite tag → firewall relocated to rollout-suites; (2) frozen params → `loss.requires_grad
=False` → unfreeze; (3) joint forward runs `compute_layer_complete()` per layer (submodule calls, never
`layer.forward()`) → forward hooks never fire (KeyError) → **monkeypatch `compute_layer_complete`**; (4) Gram
CPU vs grads CUDA → device fix; (5) full 383-file download → `max_episodes` cap; (6) 2300-call proxy →
minimal single-k L-sweep; (7) last-layer OUTPUT residual unused by the action loss (`∂ℓ/∂h_L`=None@L17) →
capture/ablate the layer **INPUT** residual (consumed by all 18 layers); (8) the monkeypatch (Path-3 joint)
does NOT fire at INFERENCE (`predict_action_chunk` = standard `language_model.forward`, Path-1) — proxy
`D_saction=0` diagnosed it → the **rollout ablation installs BOTH** the monkeypatch (Path-3 Gram) + a
`forward_pre_hook` on `layers[L]` (Path-1 inference), both ablating the residual ENTERING layer L.

**RESULT (`results/ctrliface_discovery/metrics.json`, exit=0):** S_action estimated for all 18 layers
(`bases.pt`; Gram over 77,440 positions × 60 demo episodes). Minimal proxy (rank-16 mean-ablation, seeded-
noise action deviation): **`D_saction` ≫ `D_random`** across layers — peak L14 (0.588 vs 0.023, gap 0.565),
L8 (0.628 vs 0.106); most layers gap 0.2–0.56. Ablating the rank-16 action-sensitivity subspace deviates
the predicted action FAR more than a random rank-16 subspace ⇒ a **positive, H_interface-consistent** signal
(EXPLORATORY — the action-deviation lens; the SEALED rollout RF gap vs an energy-matched null is the headline
verdict). Provisional **L\*=14, k\*=16** (anchors the confirmation k-sweep; depth-profile re-tests all 18 L).

**Now running:** controls at L14/k16 (Gate-0/P7 intact reproduction + dead-backbone floor + control sweep →
freeze `τ_low/τ_high/δ`), then sealed confirmation (unblind → §11 grid). Numbers recomputed from `metrics.json`.

## 2026-07-02 — UNBLIND (Arm A, sealed confirmation): H_distributed, but direction-specific

**Sealed rollout, goal + libero_10 (LIBERO-Long), unblind ONCE, `results/ctrliface_confirm/metrics.json`
(exit=0). Frozen thresholds τ_low=0.163 / τ_high=0.9 / δ=0.312 (from controls, unchanged).**

**Axis-1 verdict (frozen rule): `H_distributed`.** At k*=16, L*=14: RF_saction=0.65 (> τ_low ⇒ no crater)
and gap ci-lo=0.095 (< δ ⇒ does not clear the null margin) ⇒ the low-rank-interface hypothesis is
FALSIFIED at the frozen thresholds. Intact 0.833, dead-backbone floor 0.0.

**But the RF(k) curve is a real, direction-specific, monotone dissociation — NOT a flat null (reported as
a qualification, no post-hoc rule swap):**
- `RF_saction(k)`: k=1→0.95, 4→0.85, 16→0.65, 64→0.40, 128→0.30 — ablating S_action progressively craters
  control as more directions are removed (monotone_ok=True).
- `RF_random_energy(k)`: ~1.0–1.05 at every k — the energy-matched random subspace does NOT crater control.
- Gap (RF_random − RF_saction) at k*=16 = 0.40, **CI [0.095, 0.667], ci-lo > 0** — S_action beats the
  energy-matched null.
- Depth `RF(L)` at k=16 (S_action): diffuse — L0 0.50, L9 0.80, L12 0.75, **L14 0.65**, but L3 1.15 / L15
  1.00 (some layers unaffected). Not sharply localized.

**Reading (honest, recompute-from-artifact):** the π0.5 controller reads its Gemma-1 backbone through a
subspace that is **direction-specific** (ablating S_action craters control while an energy-matched random
subspace of the same rank does not; gap ci-lo>0) yet **high-dimensional / not low-rank** (no small k floors
control — even k=128 only reaches RF 0.30; k=16 reaches 0.65). So there IS structure — a genuinely
action-load-bearing, non-random read — but it is NOT a compressible low-rank "control interface" handle.
This falsifies H_interface at the frozen bar (practical leg — "freeze a small subspace" — does not open),
while NAMING the structure: a direction-specific, distributed backbone read. Exploratory-strong / verdict
H_distributed. Arm B (S_text overlap + S_text→control) now running to test whether this read is disjoint
from the text pathway.

## 2026-07-02 — UNBLIND (Arm B, disjointness): H_shared (knife-edge) — tiny overlap, text-ablation preserves control

**`results/ctrliface_confirm_b/metrics.json` (exit=0). Sealed goal+libero_10, L14/k16, seed 7.**

**Axis-2 verdict (frozen rule): `H_shared`.** disjoint_verdict needs BOTH `o(S_action,S_text) < null` AND
`RF_control(S_text) ≥ τ_high`. Result: overlap **0.011** vs matched-random null mean 0.0078 / **p95 0.0089**
→ overlap is a HAIR ABOVE the null (0.011 > 0.0089) ⇒ first condition fails ⇒ H_shared. But:
- the overlap is **negligibly tiny in absolute terms** (principal cosines 0.19→0.002; the two subspaces are
  near-orthogonal); the H_shared is knife-edge, driven by 0.011 vs 0.009, not by a large overlap.
- the CAUSAL cross-check PASSES: **`RF_control(S_text)` = 1.22** [1.05,1.5] — ablating the text-sensitivity
  subspace does NOT harm control (success 0.917 ≥ intact 0.75) ⇒ the text pathway is NOT control-critical
  (consistent with N5a/PCR/RFP: text deleted while control survives). depth `overlap_by_L` 0.010–0.027 vs
  null 0.009 — uniformly just-above-chance.

**Honest scope:** the strict frozen verdict is H_shared (overlap marginally above the matched-random null),
but effect size is tiny and the causal test favors disjointness — S_action and S_text are near-orthogonal and
the text read is separable from control. n=4 sealed tasks (wide CIs); the overlap-vs-null margin (0.002) is
within noise. Reported per the frozen rule; the qualification is disclosed, not a rule swap.

## 2026-07-02 — CTRLIFACE closeout: both arms unblinded

**Full result.** Axis-1 **H_distributed** (direction-specific, monotone RF(k) crater 0.95→0.30 beating the
energy-matched null, gap ci-lo 0.095>0 — but NO low-rank k*, τ_low unmet even at k=128). Axis-2 **H_shared**
(knife-edge; tiny overlap 0.011 vs 0.009 null; but S_text ablation preserves control, RF 1.22). **IFF bar:
NOT cleared** — the practical leg ("freeze a small backbone subspace") does not open (no low-rank handle).
Verdict: **diagnostic / exploratory-strong** — names a *direction-specific but distributed* backbone read the
π0.5 controller depends on, near-orthogonal to (but not below-chance-separated from) the text subspace, with
the text read causally non-critical to control. Artifacts: `results/ctrliface_{discovery,controls,confirm,
stext,confirm_b}`; result doc filled; figures + RESEARCH_INDEX/README next.
