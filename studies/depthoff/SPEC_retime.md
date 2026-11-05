# DEPTHOFF retime: the policy call alone, depth on against depth off

**The measurement.** This spec times one `predict_action` call of `allenai/MolmoAct2-Think-LIBERO` on one
L40S at fp32 with CUDA graphs on, with the depth block generated (ON) and not generated (NOGEN), on the same
recorded LIBERO frames. **The practical claim is refuted if the 95 % upper bound of the model-only saving
falls below 71.6 %.** That line is the saving the paper's 4.39× ratio would still give if a quarter of each
depth-off call were spent outside the model, which is the share estimated from DEPTHOFF's records (§6.4).

## 0. Status and provenance

- **Pre-registration draft, 2026-11-04. Not frozen.** No number in this file was measured by this spec.
  Every number is read from banked artifacts on branch `depthoff` at commit
  `93a22b1861d0939e251f805b9df0b245dba4bc8c` (tag `depthoff-closed`), or is arithmetic on those numbers,
  shown where it is used. The two exceptions are the paper's numbers, which come from the 2026-11-04 audit
  brief (§0.1 item 1).
- Written in worktree `../interp_research-walkthrough-slider` (branch `walkthrough-slider`). That branch does
  not contain the DEPTHOFF code, and `depthoff` is not merged into `main`. The freeze happens on a new branch
  `retime` cut from `depthoff` at `93a22b18` (§9, R0). Freeze record: tag `depthoff-retime-freeze-1`, SHA
  PENDING, UTC PENDING.
- Parent documents on `depthoff`: `studies/depthoff/SPEC.md` (frozen at `depthoff-freeze-1`, `a4f09ad6`),
  `CLOSEOUT.md`, `CLAIMS.md` (claim C-1), `results/verdict.json` (`latency._depth_cost`). Companion file:
  `studies/depthoff/ERRATA_2026-11-04.md` (this worktree).
- Why this exists. Claim C-1 says not generating the depth block saves 54.55 % per policy call (2.1571 s
  against 0.9803 s). The 2026-11-04 audit found two defects. (1) Both numbers are medians over episodes of
  episode wall clock divided by policy calls. They include environment reset, 10 settle steps, simulator
  steps and the success check (`infra/pg/depthanchor_libero.py` lines 604–658). (2) They were measured with
  CUDA graphs off (`infra/aws_pg/jobs/depthoff_loop.py` line 173), chosen after the DEPTHANCHOR CUDA
  illegal-memory-access incident (`studies/depthanchor/SPEC.md` A17, lines 522–544).

### 0.1 Open before the freeze

Each item closes with a recorded artifact. The tag is not made while any item is open.

1. **Read arXiv 2605.02881 §6.8 and Table 8 in full text.** Record each quote with its page and section in
   `studies/depthoff/retime_citations.md`. This spec uses, from the audit brief, without having read the
   paper: 55.79 Hz (non-think) and 12.71 Hz (think) on an H100 with CUDA graphs; Table 8 Think row 98.8 /
   99.8 / 98.5 / 95.4. Also record the dtype, the batch size, whether "think" means adaptive depth or full
   regeneration, and what the Hz counts (the model call alone or a loop). **Pivot:** if 55.79 or 12.71 differ
   in the full text, recompute L from the frozen formula in §6.4 before the tag. If the paper cannot be
   read, L stays 0.7160 and the verdict file carries the stamp `paper_unverified`.
2. **Literature queries** (§1.4), with what each returned, in the same file.
3. **Code facts** in §2.4 verified line by line against the `retime` tree. A mismatch is fixed in this spec
   before the tag.
4. **Offline gate green** (§9, R0 step 7).

## 1. Question, decision, hypotheses

### 1.1 Question

On the released checkpoint at revision `593d25fcd3150e38eb05812fc3f9adb02927ec83`, how much of the model's
own per-call wall clock does the depth block cost at fp32 with CUDA graphs on, on one L40S?

### 1.2 Decision named

| verdict | what is done |
|---|---|
| `paper_scale` | C-1 is reworded to the model-only, graphs-on saving. CLOSEOUT's sentence "the real figure is 2.20×, about half the asserted 4.4×" is withdrawn. The paper's factor is reported as reproduced on an L40S. |
| `between` | C-1 is reworded to the model-only number. The paper's factor is reported as not reproduced on this hardware at fp32. The optional H100 run (§12) becomes the next measurement. |
| `below_branch` | C-1's 54.55 % is retracted as an overstatement of what the model saves. CLOSEOUT's "halve the per-call cost" is withdrawn. |
| `straddles_*`, `underpowered` | C-1 keeps the errata qualifier. The model-only reading is tagged NOT ESTABLISHED, with the interval quoted. |
| any `cancelled_*` | C-1 keeps the errata qualifier. The model-only reading is tagged NOT ESTABLISHED and the failing gate is named. |

Each verdict leads to a different edit of C-1, so the run is worth making.

### 1.3 Definitions and hypotheses

- `M_x,t`: wall clock in seconds of call `t` under setting `x`, measured by the instrument in §2.3.
- `m_x,e = (Σ_t M_x,t) / n_e`: model seconds per call in episode `e`, which has `n_e` recorded frames. This
  is the model-only counterpart of DEPTHOFF's per-episode "seconds per call".
- `σ = 1 − median_e(m_NOGEN,e) / median_e(m_ON,e)`: the saving. `r = 1 / (1 − σ)`: the ratio. DEPTHOFF's
  54.55 % is the same formula applied to episode wall clock.
- `σ_on`: σ with CUDA graphs on (process B-on). `σ_off`: σ with graphs off (process B-off).
- `s`: the share of a depth-off call's episode wall clock spent outside `predict_action`. "Simulator share"
  below means all of it: reset, settle steps, simulator steps, observation building, success check,
  `env.close()`.

| id | statement | predicts | refuted by |
|---|---|---|---|
| **H-paper** | At fp32 with graphs on, the model's depth-on / depth-off ratio on an L40S is of the paper's size | σ_on ≥ 0.716 | upper bound of σ_on < 0.716 |
| **H-sim** | The simulator share alone explains the gap between 2.20× and the model; graphs scale both settings by the same fraction | σ_off in [0.59, 0.62] and σ_on − σ_off < 0.05 | σ_on − σ_off ≥ 0.05 with its interval above 0 |
| **H-graph** | Graphs remove a near-constant time from both settings, because they replay the flow loop only (`studies/depthanchor/JOURNAL.md` line 21; A17 at `studies/depthanchor/SPEC.md` line 534 also names a depth-decode graph cache, and preflight/11's near-equal cuts on generating and injected calls, 0.427 and 0.413 s, favor the first reading) | NOGEN graph cut in [0.30, 0.55] s; ON's cut within 0.15 s of NOGEN's; σ_on in [0.748, 0.788] | NOGEN cut outside [0.30, 0.55] s, or ON's cut differing from NOGEN's by more than 0.15 s |
| **H-instr** (the boring one) | The timer measures something other than the call: early asynchronous return, graph capture inside the clock, the recorders' host syncs, instance or software drift | one of G-A-known, G-B-identity, G-B-cross, G-B-graphs fails | all four pass |
| **H-skip** | NOGEN skips work the released path does, beyond the depth block | hi(σ_on) ≥ σ_full (§6.5 step 2) | hi(σ_on) < σ_full, and NOGEN returns a (10, 7) action chunk on every call |

H-paper and H-sim predict opposite sides of L on the one primary readout, σ_on.

**The practical claim (PC).** At fp32 with CUDA graphs on, on one L40S, not generating the depth block cuts
the model's per-call wall clock by at least the share that the paper's 4.39× would leave after the estimated
simulator share (§6.4) is added back to both settings. **PC is refuted if and only if hi(σ_on) < 0.716.**

### 1.4 Literature status

The decisive source is the MolmoAct2 paper's own speed section, §6.8, and Table 8. Neither was read for this
draft, because the brief forbade downloads (§0.1 item 1). Queries to run before the freeze, with results
recorded: "MolmoAct2 inference speed think non-think"; "MolmoAct2 Hz H100 CUDA graph"; "depth perception
tokens inference latency vision-language-action"; "adaptive depth reasoning cache MolmoAct2"; "CUDA graphs
flow matching action expert latency"; "reasoning VLA inference latency chain-of-thought ablation"; "VLA
action chunk inference frequency H100 L40S".

### 1.5 Already-done audit

Every prior timing measurement on these cells. All paths are on `depthoff` at `93a22b18`. "Model-only"
means the `predict_action` call timed by `ActResult.seconds` (`infra/pg/depthanchor_model.py` lines
252–268). All are fp32 on one L40S.

| source | object | graphs | numbers |
|---|---|---|---|
| `studies/depthoff/results/loop/*/1/out/rollouts.json` (`seconds`, `meta.calls`); `results/verdict.json` `latency` | episode clock ÷ calls, median over 200 episodes | off | ON 2.1763, ON2 2.1571, ZERO 2.1392, NOGEN 0.9803 s; BROKEN 1.2147 s (10 episodes, 22 calls each) |
| same rows, recomputed here | per-episode NOGEN ÷ ON2 | off | median 0.4609, 2.5–97.5 % [0.4031, 0.5106], range 0.3826–0.5790 |
| same rows, recomputed here | per-episode ON ÷ ON2 (identity) | off | median 0.9996, IQR [0.9942, 1.0068], 2.5–97.5 % [0.8989, 1.0924] |
| same rows, least squares | NOGEN episode seconds on calls | off | 1.42 s + 0.8970 s × calls |
| `studies/depthanchor/results/preflight/11/out/metrics.json` `stages.latency` | model-only, 3 frames | on | generating call 4.316 / 4.343 / 4.270 s; injected call median 0.485 s |
| same | model-only, 3 frames | off | generating call 4.755 / 4.698 / 4.743 s; injected call median 0.898 s; graph against eager max abs Δ action 0.0 |
| `preflight/12`, `/13`, `/14` `stages.latency` | model-only | off | generating 4.52–4.59 s; injected 0.866–0.868 s |
| `preflight/14` `stages.loop` | C-normal (= ON) episode clock, 5 libero_object episodes | off | 24.9–32.4 s per episode; regenerated cells median 13.5 |
| `studies/depthanchor/results/loop/{spatial/1,object/1,goal/2,10/2}/out/rollouts.json` | C-normal episode clock, matched to DEPTHOFF ON2 on 40 pair ids | off | per-episode ratio median 0.9960, 2.5 % 0.9550 (other instances, two days earlier) |
| `studies/depthopen/results/arm/A4/1/out/r2_records_A4.json` | model-only, `enable_depth_reasoning=False`, 40 frames, our ungated arm | off | **0.7292 s** (IQR 0.7259–0.7347); generating 4.6619; injected 0.8713 |
| `studies/postcheck/results/n1/2/out/records_libero_both.json` | model-only, `enable_depth_reasoning=False`, 160 frames, base `MolmoAct2-Think` | off | **0.7497 s**; generating 4.6767; injected 0.8737 |
| `studies/depthopen/results/arm/A0/1/`, `A3/1/` r2 records; `studies/postcheck/results/p3/1/` | model-only, generating and injected | off | generating 4.44–4.69 s; injected 0.862–0.896 s |
| `infra/aws_pg/operations/2026-09-09_depthanchor_lane.md` lines 51–53 | model-only summary | off | injected 0.87–0.90 s; generating 4.7 s |
| `studies/depthoff/results/loop/*/1/out/dmon.log` | GPU utilization samples | — | 204 lines per job against jobs of 1.4–2.9 h; not usable for a share |

What the branch does **not** hold: the per-call model time of any DEPTHOFF episode. `Actor._call` and
`call_no_depth` time every call, and `rollout()` drops the value; it appends bins, tail tokens and the gate
only (`infra/pg/depthanchor_libero.py` lines 622–626). No graphs-on measurement of a depth-off call exists.

### 1.6 Options considered and set aside

- **Time the closed loop with graphs on.** Set aside: ON and NOGEN would see different frames, and the brief
  requires the same inputs under both settings.
- **The first K frames of each of the 200 episodes.** Set aside for the primary: ON's adaptive cache must
  start at call 0 of a sequence, and a truncated sequence over-weights the full regeneration at call 0.
- **Synthetic frames.** Set aside by the brief, and because ON's regeneration count depends on real changes
  between consecutive frames.
- **Stage A on 40 episodes only** (about 0.8 GPU-hours). Set aside: the banked medians of that subset (ON2
  2.1741, NOGEN 0.9872) are not the quoted 2.1571 and 0.9803, and the brief asks for those.

## 2. The measurement and the instrument

### 2.1 Both quantities, in words

- **Old (C-1).** The median over 200 closed-loop episodes of (episode wall clock ÷ policy calls), in seconds.
  The clock starts after `make_env` and stops after `env.close()` (`depthanchor_libero.py` lines 604, 658).
  Recorders installed, graphs off, fp32, one L40S on `g6e.2xlarge`.
- **New primary (R-B-on).** The median over 40 recorded episodes of (Σ wall clock of `predict_action` ÷
  calls), in seconds, for ON and for NOGEN. Same frames, same order, seed 0 on every call. Graphs on, fp32,
  no recorders, one L40S on `g6e.2xlarge`. Summary: σ_on, with a 95 % paired bootstrap interval over
  episodes. Beside it: both absolute medians with intervals, and the distribution of the per-call ratio
  `ρ_t = M_NOGEN,t / M_ON,t`.
- **Same units, different objects.** Both are seconds per policy call. The old one includes non-model time
  and covers 200 episodes. The new one is the model call on the 40 episodes with initial state 0. Stage A
  measures the old object and the hooked model-only object on the same 200 episodes, so the two can be set
  side by side.

### 2.2 Settings

| setting | `predict_action` arguments that differ | depth cache |
|---|---|---|
| **ON** | `enable_depth_reasoning=True`, `enable_adaptive_depth=True`, `depth_cache=<previous call's out.depth_cache>` | none at t = 0, then threaded from call to call |
| **NOGEN** | `enable_depth_reasoning=False`, `enable_adaptive_depth=False`, `depth_cache=None` | none |
| **ON_rep** | identical to ON, run again after NOGEN on the same sequence | none at t = 0, then threaded |

Common arguments, exactly those of `Actor._call` (`depthanchor_model.py` lines 253–267) and `call_no_depth`
(`infra/pg/postcheck_battery.py` lines 52–64): `processor`, `images=[agentview, wrist]` as PIL images,
`task`, `state` as float32 (8,), `norm_tag="libero"`, `inference_action_mode="continuous"`,
`num_steps=None`, a fresh `torch.Generator(device).manual_seed(0)` per call, `normalize_language=True`, and
`enable_cuda_graph` fixed per process.

Call 0 of ON regenerates the whole grid, because the cache is empty (`depthanchor_model.py` lines 216–219).
It is the full-regeneration sample (FRESH), at no extra cost.

**What the card says, from the branch record.** The record quotes the card on dtype: "performs best at
float32 inference, requiring approximately 26GB with CUDA graphs" (`infra/pg/depthanchor_model.py` lines
67–68). DEPTHOFF's journal says the card's recipe loads the checkpoint in fp32 (`studies/depthoff/JOURNAL.md`
line 107). DEPTHANCHOR says the card's loading recipe mentions CUDA graphs (`studies/depthanchor/SPEC.md`
lines 522–523). The record does not quote the card's value of `enable_cuda_graph`. So the job reads
`inspect.signature(model.predict_action).parameters["enable_cuda_graph"].default` from the released code at
`593d25fc` and banks it as `stages.model.enable_cuda_graph_default`. The primary runs with graphs on in any
case. The banked default says whether graphs on is also the released default. dtype: fp32.

### 2.3 The instrument, named

Stage B (NEW): `infra/pg/retime.py::timed_predict(model, processor, frame, *, depth, cache, graphs, sync,
seed=0) -> (out, seconds)`.

```
images, _ = depthanchor_model._frame_images(frame)            # outside the clock
gen = torch.Generator(device=model.device).manual_seed(seed)    # outside the clock
sync(); t0 = time.perf_counter()
out = model.predict_action(<arguments of §2.2>)
actions = out.actions.detach().cpu()                           # host copy of the action chunk
sync(); seconds = time.perf_counter() - t0
```

`sync` is `torch.cuda.synchronize` on the instance and a no-op in the offline gate. The clock runs from "PIL
images, task string and state array ready" to "action chunk on the host". The processor (resize, tokenize)
runs inside `predict_action`, so it is inside the clock, as it is for any user of the released call. No
`Actor` is built in Stage B, so neither recorder is installed on the model.

Stage A (REUSED): `ActResult.seconds`, set by `Actor._call` (`depthanchor_model.py` lines 252–268) and by
`call_no_depth` (`postcheck_battery.py` lines 51–65). A NEW wrapper banks it per call (§2.4).

**Positive control, per call** (`retime.check_depth_emission`). ON: `out.depth_bins` is present and
1 ≤ numel ≤ 100. NOGEN: `out.depth_bins` is absent or has numel 0. This is the field DEPTHOFF used for claim
N-1 (`meta.n_short_grid_calls == meta.calls` on all 200 NOGEN rows; 0 short grids on all 200 ON2 rows). The
count of depth-code tokens in `out.generated_token_ids` (ids 153985–154112) is banked beside it and not
gated, because what that field holds on an adaptive call has not been checked against the released code.

### 2.4 NEW / REUSED code record

Verify each line against the `retime` tree at the freeze. Line numbers are at `93a22b18`.

| item | status | location | what is checked |
|---|---|---|---|
| `load_model` (fp32, `trust_remote_code`) | REUSED | `infra/pg/depthanchor_model.py` 66–75 | dtype argument default `torch.float32` |
| `Actor` with `enable_cuda_graph=False` | REUSED, Stage A only | same file 102–292; `infra/aws_pg/jobs/depthoff_loop.py` 173 | recorders installed on the model (125–179) |
| `_frame_images`, `NORM_TAG` | REUSED | `depthanchor_model.py` 295–304, 51 | agentview first, wrist second |
| `call_no_depth` | REUSED, Stage A only | `infra/pg/postcheck_battery.py` 37–83 | `enable_depth_reasoning=False`, `depth_cache=None` |
| `rollout`, `obs_to_frame`, `make_env`, `install`, `HORIZON`, `SETTLE_STEPS` | REUSED | `infra/pg/depthanchor_libero.py` 595–659, 260–283, 187–200, 131–173, 47, 46 | clock at 604 and 658 |
| `build_condition` (ON, NOGEN) | REUSED | `depthoff_loop.py` 46–90 | ON is `ArmNormal`; NOGEN calls `call_no_depth(seed=0)` |
| orientation artifact `orientation.json` | REUSED | `depthoff_loop.py` 153–158 | `render_flip`, `render_hflip` read, never defaulted |
| `Bank`, `pull_json`, `S3_CAMERA` | REUSED | `infra/aws_pg/jobs/_depthanchor_shared.py` 37–68, 149, 20 | rows banked inside the loop |
| `TimedArm` wrapper: banks `res.seconds`, `res.bins.size` and, when asked, the frame | NEW | `infra/aws_pg/jobs/retime_record.py` | delegates every other attribute to the wrapped arm |
| Stage A job (ON then NOGEN, 200 episodes, frames of init states 0 and 1) | NEW | `infra/aws_pg/jobs/retime_record.py` | same setup as `depthoff_loop.main` lines 126–175 |
| `timed_predict`, `check_depth_emission`, `replay_sequence` | NEW | `infra/pg/retime.py` | §2.3 |
| Stage B job (`--plan off,on`, one subprocess per graphs value; `--split-settings` for one subprocess per setting) | NEW | `infra/aws_pg/jobs/retime_bench.py` | graph and eager calls never share a process |
| frozen rules and planted cases | NEW | `infra/pg/retime_rules.py` | §6 |
| offline gate | NEW | `infra/aws_pg/jobs/retime_dryrun.py` | §9, R0 step 7 |
| report and figures | NEW | `scripts/retime_report.py` | reads banked rows only |

## 3. Design

Two stages. Both run on `g6e.2xlarge` (one L40S, 8 vCPU), the type DEPTHOFF used
(`studies/depthoff/JOURNAL.md` lines 117–126).

**Stage A: the known number, the frames, the simulator share.** Four runs, one per suite, in parallel, graphs
off, DEPTHOFF's loop. ON then NOGEN on each of the 200 paired episodes (4 suites × 10 tasks × initial states
0–4), with DEPTHOFF's orientation artifact, horizons, settle steps and seed. Per call, the wrapper banks
`ActResult.seconds` and the grid size. Per episode, the episode clock is banked as before. The frames of the
ON episodes with initial states 0 and 1 are saved as they were passed to the model (agentview, wrist, state,
task string, step index) to `out/frames/<suite>_t<task>_ep<e>.npz`, with a manifest.

**Stage B: the retime.** One run, no simulator. It pulls the 40 sequences with initial state 0 and runs two
processes on the same instance, in order: B-off (graphs off), then B-on (graphs on). Graph and eager calls
never share a process (A17). Each process loads the model, builds no `Actor`, banks the `enable_cuda_graph`
default, and makes 10 untimed warm-up calls per setting on the first 10 frames of sequence 0. It then walks
the 40 sequences in a fixed order (suites spatial, object, goal, 10; tasks 0–9). For each sequence it runs
ON over all frames, then NOGEN over all frames, then ON_rep over all frames. Rows are banked after every
sequence.

**Call counts.** Stage A: about 3,140 ON and 3,100 NOGEN closed-loop calls (DEPTHOFF banked 3,138 and 3,105).
Stage B: about 620 frames (DEPTHOFF's ON made 620 calls on initial state 0) × 3 settings × 2 processes =
about 3,720 timed calls, plus 60 warm-up calls.

**What each piece adds.**

- Stage A episode clock, ON and NOGEN: G-A-known, the old numbers on a new instance.
- Stage A per-call model seconds: `s_A`, the simulator share measured directly, and the hooked model-only
  saving in the closed loop.
- B-off: σ_off, the saving with the simulator removed and graphs still off; G-B-cross against Stage A.
- B-on: σ_on, the primary.
- B-off minus B-on on the same frame: the graph cut per setting (H-graph, G-B-graphs).
- ON_rep: the identity pair.
- ON call 0: FRESH; the ceiling σ_full; the comparable ratio if the paper's "think" is full regeneration.

## 4. Data

- **Inputs.** Real LIBERO observations rendered by DEPTHOFF's loop: the frames the ON policy saw, after the
  banked render transform. Manifest `out/frames/manifest.json` in each Stage A run: file name, pair id, frame
  count, sha256, bytes. Stage B checks every sha256 before its first call and raises on a mismatch.
- **Primary set:** initial state 0 of each of the 40 tasks. **Extension set**, used once and only on
  `underpowered` (§6.5): initial state 1 of each task.
- **No discovery/confirmation split.** No threshold is tuned on Stage B data. Every threshold is frozen from
  branch data before Stage A runs.
- **Forward-condition parity.** B-off and B-on read the same frames, in the same order, with the same seeds.
  Graphs on and off gave bit-identical actions on injected calls of this checkpoint (`preflight/11`
  `graph_vs_eager_max_abs_delta_norm` = 0.0, three frames). If that holds for adaptive calls too, the
  recorded ON frames are also the frames a graphs-on ON loop would have produced. NOGEN's work per call
  barely depends on frame content: the image size is fixed and the prompt differs only in the task string.
- **Contamination.** Not applicable; nothing is trained.

## 5. Controls

| control | claim it guards | readout | pass band |
|---|---|---|---|
| depth emission, per call | ON ran with the depth block and NOGEN without it | §2.3 | every call passes |
| identity pair ON / ON_rep | the clock is stable inside one process | median over episodes of m_ON_rep,e / m_ON,e | [0.97, 1.03] |
| known number (Stage A) | this harness and instance reproduce C-1's two numbers | pooled medians of episode clock per call | ±5 % of 2.1571 and 0.9803 |
| cross-instrument (B-off against Stage A) | the hook-free clock measures the same call as the REUSED one | per-episode ON ratio; NOGEN median ratio | [0.90, 1.05] |
| realized graph effect | graphs were engaged in B-on | median per-frame NOGEN cut, B-off minus B-on | [0.20, 0.70] s |
| structured ceiling (FRESH) | NOGEN skips nothing but the depth block | hi(σ_on) against σ_full | hi(σ_on) < σ_full |
| loop check (Stage A) | the loop is DEPTHOFF's loop | ON pooled success | ≥ 0.90, DEPTHOFF's own G-instrument floor |

There is no random control: no claim here is about a subspace or a set. The identity pair is the baseline
that every timing difference is read against.

## 6. Metrics and frozen decision rules

All rules are code in `infra/pg/retime_rules.py`. Every constant comes from branch data, with the
derivation given here. The paper's 55.79 and 12.71 enter only through L.

### 6.1 Stage A gates

- **G-A-known.** Pooled over 200 episodes, the median episode clock per call must fall in ON
  [2.0492, 2.2650] and NOGEN [0.9313, 1.0293]: ±5 % of 2.1571 and 0.9803. Why 5 %: the bootstrap 95 %
  half-widths of the banked pooled medians are 2.08 % (ON2), 2.68 % (ON) and 1.05 % (NOGEN). ON against ON2
  in one process differ by 0.89 %. DEPTHANCHOR's C-normal against DEPTHOFF's ON2 on 40 matched episodes, run
  two days apart on other instances, has a per-episode ratio median of 0.9960. A harness running graphs on by
  mistake would put NOGEN near 0.98 − 0.41 = 0.57 s and fail. Failure → `cancelled_known_number`, and Stage B
  does not run. New ON is also reported against 2.1763 (DEPTHOFF's ON, which also ran first in each episode);
  that comparison does not gate.
- **G-A-loop.** ON pooled success ≥ 0.90. Below → `cancelled_loop`.
- **G-A-control.** Every NOGEN call has grid size 0 and every ON call has grid size 1–100. Else
  `cancelled_control`.
- Fewer than 200 paired episodes after the pivots of §9 → the `known_number_subset` rule: the same ±5 % band
  against the banked medians on the same pair ids, recomputed from the branch rows, stamped in the verdict.

### 6.2 Stage B gates

Read in this order. The first failure decides; later gates are reported, not read.

- **G-B-prov.** Snapshot `593d25fcd3150e38eb05812fc3f9adb02927ec83`; GPU name contains "L40S"; instance type
  `g6e.2xlarge` (or the pivot type of §9, stamped); every parameter fp32. A mismatch →
  `cancelled_provenance`. torch and transformers versions are banked. A difference from DEPTHOFF's
  `2.12.0+cu130` and `5.9.0` is stamped `software_drift`; G-B-cross decides whether it matters.
- **G-B-control.** Every call passes §2.3. Else `cancelled_control`.
- **G-B-identity**, in each process. median_e(m_ON_rep,e / m_ON,e) in [0.97, 1.03]. Else `cancelled_identity`
  for that process. Why: repeat model-only calls on this instance type agree within 1 % (`preflight/14`
  injected first / median / last 0.8675 / 0.8682 / 0.8682 s; DEPTHOPEN A4 injected IQR 0.8676–0.8744 s). The
  branch's episode-clock identity has IQR [0.9942, 1.0068].
- **G-B-cross**, B-off only. median_e(m_ON,e in B-off ÷ m_ON,e in Stage A) over the 40 shared episodes in
  [0.90, 1.05], and median_t M_NOGEN in B-off ÷ median_t M_NOGEN in Stage A (all its calls) in [0.90, 1.05].
  Else `cancelled_cross`. Why asymmetric: B-off runs the same eager computation without the recorders. The
  gate recorder makes up to 73 host synchronizations per call (36 `.item()` calls for the trained gate, 36
  for the applied gate and one for the mask, `depthanchor_model.py` lines 165–173). So the hook-free call can
  be faster, not slower.
- **G-B-graphs.** median_t(M_NOGEN in B-off − M_NOGEN in B-on) in [0.20, 0.70] s. Else
  `cancelled_graphs_not_engaged` for the B-on readout. Why: `preflight/11` measured the graph cut at 0.413 s
  on injected calls and 0.427 s on generating calls. Below 0.20 s, graphs did not engage. Above 0.70 s,
  NOGEN with graphs would take under 0.03 s, and the clock cannot be trusted there.

### 6.3 Three numbers stamped before unblinding

Each readout carries, in `verdict.json`: fit on both sides (G-A-known for ON and NOGEN; G-B-cross for ON and
NOGEN), a positive control that fired (G-B-control and G-B-graphs), and the identity-pair value
(G-B-identity). If any is missing, the readout is `cancelled_missing_<name>`, stamped in the artifact.

### 6.4 The line L, frozen

- The branch's simulator share. DEPTHOFF's rows hold no per-call model time, so s is estimated from two
  other branch artifacts. The depth-off episode clock per call is 0.9803 s. The model-only depth-off call is
  0.7292 s (DEPTHOPEN A4, 40 frames, same `call_no_depth`, fp32, graphs off). So the non-model time is
  S = 0.9803 − 0.7292 = **0.2511 s per call**, and **s = 0.2562** of a depth-off call (0.1164 of a depth-on
  call). The least-squares fit agrees: 1.42 s per episode plus 0.168 s per call (0.8970 − 0.7292) gives
  0.277 s at the median 13 calls. Two other estimates: s = 0.2352 (POSTCHECK N1, base model, 0.7497 s) and
  s = 0.1736 (BROKEN, whose constant image makes every call after the first a replay).
- The paper's ratio: r_p = 55.79 / 12.71 = **4.3895** (saving 0.7722).
- If the model ratio were r_p, a depth-off call costs 1 unit and a fraction s of it is non-model time, then
  the depth-on call costs r_p(1 − s) + s units. Hence

  **L = 1 − 1 / (r_p (1 − s) + s) = 1 − 1 / (4.3895 × 0.7438 + 0.2562) = 0.7160.**

- **Meaning.** L is the saving the paper's ratio would still give with a quarter of each depth-off call spent
  outside the model, as on DEPTHOFF's clock. σ_on has no simulator time in it and runs with graphs on. If
  σ_on falls below L, the model alone saves less than the paper's ratio would save even after that
  dilution. Then the paper's factor does not hold for this checkpoint at fp32 on an L40S, by more than the
  simulator share can account for. The two other estimates of s give L = 0.7216 and 0.7369. The frozen rule uses the
  largest s, which gives the lowest L, so a refutation does not rest on the choice of estimate.
- `s_A`, measured in Stage A, gives an exploratory `L_A`, reported beside the frozen L. It does not decide.
- Second line: **L_branch = 0.5455**, the old episode-clock saving.
- **Room check.** Branch data predict both sides of L. H-sim gives σ_on near 0.59–0.62, 9.9 to 12.4 points
  below L. H-graph (S removed, then a constant 0.413 s graph cut from both settings) gives σ_on of 0.748
  (BROKEN-based s) to 0.788 (A4-based s), 3.2 to 7.2 points above L. The predicted ceiling is σ_full ≈ 0.927.
  The paper's own ratio, if the simulator were the whole gap, would need S = 0.633 s per call, 64.6 % of a
  depth-off call; the branch estimates 17–26 %.

### 6.5 The primary verdict

Read on B-on, only after every gate in §6.2 passes. Let [lo, hi] be the 95 % interval on σ_on and
h = (hi − lo) / 2.

1. h > 0.03 → `underpowered`. The extension runs once (initial state 1, fresh Stage B run). The 80 episodes
   are pooled and read once. If h is still > 0.03, the verdict is `underpowered` and final. Why 0.03: the
   smallest gap between L and a registered prediction is 3.2 points (0.748 against 0.716).
2. σ_full = 1 − median(M_NOGEN,0) / median(M_ON,0), over the 40 call-0 frames, where ON regenerates the
   whole grid. If hi ≥ σ_full → `cancelled_ceiling`.
3. lo ≥ L → **`paper_scale`**.
4. hi < L_branch → **`below_branch`**.
5. lo ≥ L_branch and hi < L → **`between`**.
6. Otherwise → `straddles_L` (lo < L ≤ hi) or `straddles_L_branch` (lo < L_branch ≤ hi).

**PC is refuted if and only if the verdict is `between` or `below_branch`.**

### 6.6 Secondary readouts

Reported with intervals; they decide nothing. σ_off; the hooked closed-loop model-only saving from Stage A;
s_A; the graph cut per setting (ON and NOGEN); FRESH / NOGEN on call-0 frames, graphs off and on; the
distribution of ρ_t, split into t = 0 and t ≥ 1 (quantiles 0, 2.5, 25, 50, 75, 97.5, 100); the count of
calls above 3× their setting's median; the fraction of calls where ON and ON_rep return identical bins and
identical action chunks.

## 7. Statistical plan

- **Unit and pairing.** The episode is the unit. ON, NOGEN and ON_rep run on the same frames of the same
  episode.
- **Interval.** Percentile bootstrap: 10,000 resamples of the episodes with replacement,
  `numpy.random.default_rng(20261104)`. Each resample recomputes the statistic from the resampled episodes:
  the medians over episodes of m_ON,e and m_NOGEN,e, then σ. The same procedure gives intervals for σ_off,
  the identity ratio, the cross ratios, the graph cuts (median over frames, resampled by episode) and s_A
  (over Stage A's 200 episodes).
- **Absolute scores.** Every median in seconds is reported with its own interval, beside every ratio.
- **Multiplicity.** One primary readout. Secondaries are labelled as such, so no FDR correction is applied.
- **Seed.** One flow-matching seed (0) per call. Timing does not depend on it at the resolution that matters
  (DEPTHOPEN A0 injected calls: medians 0.876, 0.878 and 0.877 s at seeds 1, 2 and 3; 0.876 s at seed 0).

## 8. Threats to validity

| threat | effect on σ_on | mitigation |
|---|---|---|
| `predict_action` returns before the GPU finishes | both settings under-measured, more for the short call | `torch.cuda.synchronize()` before both clock reads; host copy of the actions inside the clock; G-B-cross against the REUSED clock |
| graph capture on early calls, or recapture at new adaptive span lengths | ON slowed, σ_on raised | 10 warm-up calls per setting; medians; outlier count; if outliers exceed 5 % of B-on calls, σ_on is also reported on t ≥ 1 without them (exploratory) |
| graph and eager calls in one process (A17 illegal memory access) | lost process | B-off and B-on are separate processes; no `Actor` is built in Stage B |
| ON and NOGEN alternation with graphs on, untested | lost process | pivot in §9: one process per setting |
| recorders add host syncs | ON slowed in Stage A | Stage B is hook-free; Stage A keeps them for parity with C-1 |
| the simulator share is a cross-checkpoint estimate | L too high or too low | the frozen L uses the largest of three estimates (lowest L); s_A is measured and L_A reported beside it |
| instance or CPU differences | episode clock moves | `g6e.2xlarge` only; instance type, GPU name, driver, torch and transformers banked; G-A-known |
| AMI drift since September | graph behavior differs | AMI `ami-0cee78ee4b1c24614` (`infra/aws_pg/config.py` line 39); versions banked; `software_drift` stamp; G-B-cross |
| open-loop replay differs from the closed loop | ON does different work | the adaptive mask depends only on consecutive frames, and the frames are ON's own; graphs did not change actions on injected calls (preflight/11) |
| the 30 s S3 upload loop runs during timing | noise in both settings | ABA order (ON, NOGEN, ON_rep); identity gate |
| short grids (99 codes) on ON | ON slightly cheaper | counted; the control allows 1–100 |
| the paper's setting differs in more than graphs (dtype, batch, depth mode) | L compares unlike settings | §0.1 item 1 records the paper's settings. The paper's per-call times, 78.7 ms (think) and 17.9 ms (non-think), are about 18 times shorter than the predicted L40S fp32 graphs-on times (1.49 s and 0.32 s), so more than graphs differs. Stated as a limit. The H100 run is the follow-up |
| an elegant match: σ_on landing on the paper's 77.2 % | false confidence | the critic checks s_A, σ_off and the graph cut individually; a match of σ_on while P3, P5 or P6 misses is recorded as a coincidence, not a confirmation |

## 9. Runbook and blind protocol

All AWS calls use profile `fuelos`, region `us-east-1`. The launcher sets both; any direct `aws` call passes
`--profile fuelos --region us-east-1`. Poll `out/metrics.json`, never `job.log`. Every attempt gets a fresh
S3 prefix (`/1`, `/2`, ...). Weights come from `infra/pg/matrix_repo_facts.json` on `depthoff`, which lists
`models--allenai--MolmoAct2-Think-LIBERO`; `main`'s copy does not.

**R0. Freeze (laptop, no GPU).**
1. `git -C /Users/abaybektursun/projects/interp_research worktree add /Users/abaybektursun/projects/interp_research-retime -b retime depthoff`,
   then `ln -s /Users/abaybektursun/projects/interp_research/.pgvenv /Users/abaybektursun/projects/interp_research-retime/.pgvenv`
   (the `pg` wrapper runs `<worktree>/.pgvenv/bin/python`; other worktrees link it the same way). Run
   every later command from the new worktree's root.
2. Copy `studies/depthoff/SPEC_retime.md` and `studies/depthoff/ERRATA_2026-11-04.md` from
   `../interp_research-walkthrough-slider` to the same paths in the new worktree.
3. Close §0.1 items 1 and 2. Write `studies/depthoff/retime_citations.md`.
4. Verify §2.4 against the tree.
5. Write the NEW files of §2.4.
6. Create `studies/depthoff/JOURNAL_retime.md` with a first entry: date, the freeze plan, what is open.
   Write the critic brief `studies/depthoff/handoff/retime_critic_prompt.md`: the gates, the line L and its
   derivation, the predictions, and the two checks of §8's last row.
7. Offline gate: `.pgvenv/bin/python -m infra.aws_pg.jobs.retime_dryrun`. It must print PASS and exit 0. It
   runs, with a fake model whose `predict_action` sleeps a fixed time and returns fake outputs:
   - every branch of every rule in `retime_rules.py`, each forced in both directions;
   - the replay loop: ABA order; the ON cache is None at t = 0 and is the previous call's cache after that;
     rows banked after each sequence; samples written to a temporary directory and read back;
   - the Stage A wrapper on the DEPTHOFF dry-run's synthetic rows, the frames npz written and read back
     through Stage B's loader with shape and sha256 checks;
   - registered inputs that must fail: a NOGEN result with 100 bins and an ON result with 0 bins
     (`cancelled_control`); ON_rep slowed by 6 % (`cancelled_identity`); B-on NOGEN equal to B-off
     (`cancelled_graphs_not_engaged`); B-off 10 % slower than Stage A (`cancelled_cross`); Stage A NOGEN
     episode clock × 0.58 (`cancelled_known_number`); a wrong snapshot sha (`cancelled_provenance`); σ_on above
     σ_full (`cancelled_ceiling`); planted σ_on intervals at [0.79, 0.81], [0.65, 0.68], [0.45, 0.50],
     [0.70, 0.73] and [0.70, 0.78] returning `paper_scale`, `between`, `below_branch`, `straddles_L` and
     `underpowered`.
8. Commit the named files only (never `git add -A`). Tag `depthoff-retime-freeze-1`. Record the SHA and UTC
   time in §0 and in the journal.

**R1. Stage A (4 runs in parallel).** For `<suite>` in libero_spatial, libero_object, libero_goal (budget
80) and libero_10 (budget 135):

```
./infra/aws_pg/pg run infra.aws_pg.jobs.retime_record --type g6e.2xlarge \
  --weights models--allenai--MolmoAct2-Think-LIBERO --budget-min <budget> \
  --s3-prefix results/depthoff/retime/record/<suite>/1 \
  --args " --suite <suite> --episodes-per-task 5 --conditions ON,NOGEN --record-episodes 0,1" --json --detach
```

Then `./infra/aws_pg/pg watch results/depthoff/retime/record/<suite>/1` for each. Liveness: `./infra/aws_pg/pg
liveness <prefix>` or the `updated_utc` of `out/metrics.json`. Four `g6e.2xlarge` use the whole 32-vCPU G
quota (`studies/depthoff/JOURNAL.md` line 126), so nothing else runs meanwhile.

**R2. Read Stage A.** Pull each run without its frames:
`aws s3 sync s3://pg-lineage-769063704696/results/depthoff/retime/record/<suite>/<n>/out
studies/depthoff/results/retime/record/<suite>/<n>/out --exclude "frames/*" --profile fuelos --region us-east-1`.
Open the samples (§10) and answer in the journal: is the input what §2 says; is the output in the expected
format; is the clocked quantity the call. Then `.pgvenv/bin/python scripts/retime_report.py --stage A`. Read
G-A-control, G-A-loop, G-A-known in that order. On failure, stop: write the verdict and the handoff (§9
sessions); Stage B does not run.

**R3. Stage B (1 run).** Before launching, copy the prediction grid (§11) into the journal with the UTC time.

```
./infra/aws_pg/pg run infra.aws_pg.jobs.retime_bench --type g6e.2xlarge \
  --weights models--allenai--MolmoAct2-Think-LIBERO --budget-min 155 \
  --s3-prefix results/depthoff/retime/bench/l40s/1 \
  --args " --frames <the four Stage A prefixes, comma-separated> --episodes 0 --plan off,on" --json --detach
```

When `out/metrics.json` shows `stages.Boff.progress.sequences_done ≥ 1`, pull `out/Boff/samples/` and run the
same sample check. If a sample is wrong, `./infra/aws_pg/pg kill --job <job>`, fix the code, and file a dated
amendment to this spec before relaunching on a fresh prefix.

**R4. Read Stage B, unblind once.** Pull `out/` (no frames). Run
`.pgvenv/bin/python scripts/retime_report.py --stage B`. It
reads the gates in the order of §6.2, then h, then the ceiling, then the verdict, and writes
`studies/depthoff/results/retime/verdict.json` and `RESULTS_retime.md`. The report is run once on the full
data. A rule found wrong afterwards gets a dated exploratory deviation; the frozen rule still gives the
headline.

**R5. Extension, only on `underpowered`.** Rerun R3 with `--episodes 1` on prefix
`results/depthoff/retime/bench/l40s-ext/1`. Pool 80 episodes; read once.

**R6. Close.** A critic on a different model from the executor (under the user's standing model rules) reads
the artifacts using `studies/depthoff/handoff/retime_critic_prompt.md`, written at the freeze. Then: figures;
the C-1 line in `CLAIMS.md` retagged per §1.2; the errata applied (`ERRATA_2026-11-04.md`); every figure
regenerated after any correction.

**R7. Optional H100, only with the user's go-ahead** (§12). `--type p5.4xlarge`, `--plan on`, prefix
`results/depthoff/retime/bench/h100/1`, budget 75.

**Pre-mortem: failures and the response to each.**

| failure | response |
|---|---|
| launch refused for capacity | relaunch with `--type g6e.2xlarge` every 10 minutes on the next prefix, up to 18 tries (3 hours). Stage A never runs on another type. Stage B may move to `g6e.4xlarge` (same L40S) after 3 hours; the type is stamped and G-B-cross decides |
| a Stage A run exits non-zero | relaunch that suite once on a fresh prefix. If it fails twice, read G-A-known by the `known_number_subset` rule on the pairs that exist |
| G-A-known fails | stop. Verdict `cancelled_known_number`. No new number is trusted |
| CUDA illegal memory access in B-on | B-off rows stand. Relaunch B-on alone with `--plan on --split-settings` (one process per setting, in the order ON, NOGEN, ON_rep), fresh prefix |
| G-B-graphs fails | the B-on readout is cancelled. σ_off and the banked `enable_cuda_graph` default are reported |
| G-B-identity fails | relaunch that stage once on a fresh prefix. A second failure → `cancelled_identity` |
| G-B-control fails | `cancelled_control`. The samples are read and the defect is filed as a dated amendment |
| `underpowered` | R5, once |
| the paper cannot be read before the freeze | L = 0.7160 stays; stamp `paper_unverified` |

**Blind protocol.** Progress stages report counts and elapsed time only. No per-setting median is computed
before `retime_report.py` runs on complete data with the gates read first. Predictions go into the journal,
with a UTC time, before R3.

**Sessions.** One session of four waves: W0 (R0), W1 (R1–R2), W2 (R3–R4, and R5 if triggered), W3 (R6). A
session may stop only between waves, after writing `studies/depthoff/handoff/retime_<YYYY-MM-DD>.md`: the
state of every run, open jobs with instance ids, the exact next command, and how to resume. Every status
report starts with run / unrun / parked counts over the roster: A-spatial, A-object, A-goal, A-10, B-l40s;
B-l40s-ext (conditional); B-h100 (optional).

## 10. Artifacts

- **S3:** `s3://pg-lineage-769063704696/results/depthoff/retime/{record/<suite>,bench/l40s,bench/l40s-ext,bench/h100}/<n>/`.
- **Local mirror (no frames):** `studies/depthoff/results/retime/...` on branch `retime`.
- **Rows.** Stage A `out/rollouts.json`: DEPTHOFF's fields plus `model_seconds_per_call`,
  `bins_size_per_call`, `model_seconds_total`, `non_model_seconds`. Stage B `out/B<off|on>/calls.json`: one
  row per call with pair id, t, setting, seconds, depth-bin count, depth-code token count, generated-token
  count, cells changed against the previous grid, the action chunk, and an outlier flag.
- **Samples, at fixed paths.** `out/samples/<stage>/<setting>/`. For each setting: calls 0 and 1 of
  `libero_object/t0/ep0`, plus the fastest and the slowest call of the run. Each sample holds the task string
  as passed, the state, `agentview.png` and `wrist.png`, the depth bins (or empty), the depth-code token
  count, the 10 × 7 action chunk and the seconds. The released call returns no probabilities for actions or
  depth codes, so none are banked. Stage A also banks one success and one failure episode per condition, if
  a failure exists: per-call model seconds, episode seconds, the first frame. `out/samples/COVERAGE.md`
  lists every readout and setting, marked present or PENDING.
- **Registry.** `studies/depthoff/results/retime/registry.json` maps every number to its script, input
  sha256 values, and CONFIRMATORY (σ_on and the gates) or EXPLORATORY (everything else).
- **Figures** (PNG and PDF, generated from `verdict.json` only; each has a number, an interval and its
  reference line on the panel; a title that states the finding; a provenance footer with commit, prefix and
  input sha256):
  - F1: per-call model seconds, ON / NOGEN / ON_rep, B-off and B-on, log y axis, call 0 marked.
  - F2: the saving at each step: episode clock (banked 54.55 % and the Stage A reproduction), σ_off, σ_on,
    with intervals; lines at L = 71.6 % and L_branch = 54.55 %; the paper's 77.2 % marked as a reference.
  - F3: the per-call ratio ρ_t, B-off and B-on, split into t = 0 and t ≥ 1.
  - F4: the graph cut per frame for ON and NOGEN, with preflight/11's 0.413 s drawn.
  - F5: Stage A non-model seconds per call per episode, ON and NOGEN, with the branch estimate 0.2511 s drawn.

## 11. Prediction grid and results template

Filled at unblinding, one to one, whatever lands.

| id | readout | registered prediction (from branch data) | observed | lands? |
|---|---|---|---|---|
| P1 | Stage A ON median episode clock per call | 2.1571 s, inside [2.0492, 2.2650] | PENDING | PENDING |
| P2 | Stage A NOGEN median episode clock per call | 0.9803 s, inside [0.9313, 1.0293] | PENDING | PENDING |
| P3 | s_A, non-model share of a depth-off call | [0.17, 0.26] | PENDING | PENDING |
| P4 | Stage A NOGEN hooked model seconds per call | [0.70, 0.78] s | PENDING | PENDING |
| P5 | σ_off | [0.59, 0.62] (ratio 2.45–2.61×) | PENDING | PENDING |
| P6 | graph cut, NOGEN; ON minus NOGEN cut | [0.30, 0.55] s; within ±0.15 s | PENDING | PENDING |
| P7 | σ_on and verdict | [0.748, 0.788] (ratio 3.96–4.72×); `paper_scale` | PENDING | PENDING |
| P8 | identity ratio, each process | [0.99, 1.01] | PENDING | PENDING |
| P9 | FRESH / NOGEN on call-0 frames | graphs off 6.0–7.0×; graphs on 10–15× | PENDING | PENDING |
| P10 | calls above 3× their median | < 2 % per setting | PENDING | PENDING |

**Stage A (empty).**

| suite | pairs | ON s/call, episode clock | NOGEN s/call, episode clock | ON model s/call | NOGEN model s/call | NOGEN non-model share | ON success | NOGEN success |
|---|---|---|---|---|---|---|---|---|
| pooled | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

**Stage B (empty).**

| process | setting | median m_x,e, s [95 %] | median M_x,t, s | calls | control failures | outliers |
|---|---|---|---|---|---|---|
| B-off | ON / NOGEN / ON_rep | PENDING | PENDING | PENDING | PENDING | PENDING |
| B-on | ON / NOGEN / ON_rep | PENDING | PENDING | PENDING | PENDING | PENDING |

| readout | value [95 %] |
|---|---|
| σ_off; r_off | PENDING |
| **σ_on; r_on** | PENDING |
| identity, B-off / B-on | PENDING |
| cross, ON / NOGEN | PENDING |
| graph cut, ON / NOGEN | PENDING |
| σ_full | PENDING |
| L (frozen) / L_A (exploratory) | 0.7160 / PENDING |
| `enable_cuda_graph` default in the released code | PENDING |
| **verdict** | PENDING |

## 12. Compute budget and references

Estimates come from the observed rates in DEPTHOFF's rows and job records, not from engineering time.

| run | type | runs | expected GPU-hours | `--budget-min` (ceiling) |
|---|---|---|---|---|
| A libero_spatial | g6e.2xlarge | 1 | 0.76 | 80 |
| A libero_object | g6e.2xlarge | 1 | 0.81 | 80 |
| A libero_goal | g6e.2xlarge | 1 | 0.77 | 80 |
| A libero_10 | g6e.2xlarge | 1 | 1.37 | 135 |
| B l40s | g6e.2xlarge | 1 | 1.59 | 155 |
| **total, L40S** | | **5** | **5.3** | 530 min = 8.8 GPU-hours |
| B l40s-ext (only on `underpowered`) | g6e.2xlarge | 1 | 1.6 | 155 |
| B h100 (optional) | p5.4xlarge | 1 | ≤ 0.75 H100-hours | 75 |

- **Stage A.** Rollout hours are the sums of DEPTHOFF's banked episode seconds for ON2 plus NOGEN per suite:
  0.35 + 0.16, 0.38 + 0.18, 0.35 + 0.17 and 0.78 + 0.34 hours. Each run adds 0.25 hours for boot, weight
  sync, simulator install and model load. Cross-check: DEPTHOFF's four-condition jobs span 1.37, 1.56, 1.37
  and 2.89 hours in their `metrics.json` (`started_utc` to `updated_utc`), and Stage A runs two conditions
  of the four.
- **Stage B.** 620 frames × (1.906 + 0.729 + 1.906) s eager = 0.78 hours. 620 × (1.493 + 0.316 + 1.493) s
  with graphs = 0.57 hours. Plus 0.24 hours for boot, sync, two model loads and warm-up. The per-call times
  are the branch-based predictions of §6.4.
- **Budgets** are 1.6× the projection, the lane's rule (`infra/aws_pg/operations/2026-09-09_depthanchor_lane.md`
  line 53).
- **H100, separately.** One run of B-on only (graphs on, the 40 sequences, ON / NOGEN / ON_rep), on
  `p5.4xlarge` (one H100). The upper bound is the L40S B-on time, 0.57 hours, plus 0.17 hours for boot and
  sync. `infra/aws_pg/config.py` line 31 records that a `p5.4xlarge` launch once "hit a banned type", and
  `infra/aws_pg/operations/mendel/OPERATIONS.md` line 13 sets "never p5/p4de" for that lane. So the run needs the
  user's go-ahead and a launch check. If the type is refused, the run is reported as not run, and an A100
  type is not substituted. There is no simulator known number on an H100. Its known number would be the
  paper's 12.71 and 55.79 Hz, if §6.8 names settings this harness can match; otherwise the H100 readout is
  exploratory.

**References.** Branch `depthoff` at `93a22b18`: every file cited above. arXiv 2605.02881 (MolmoAct2) §6.8 and
Table 8: quoted from the 2026-11-04 audit brief, full text not read (§0.1 item 1). The model card of
`allenai/MolmoAct2-Think-LIBERO`: not read for this spec; quoted only through the docstring at
`infra/pg/depthanchor_model.py` lines 67–68.
