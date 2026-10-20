# D1 journal — live record

Entries are dated UTC-less local time (CDT) with the session they belong to. Numbers quoted here point to an
artifact path; a number without one is a note, not a result.

## 2026-10-19 S1 (W0) — build and verification

- Spec `SPEC_D1.md` drafted; `DATA_CONTRACT.md` written before any code and recorded as an amendment in §0.
- Two implementation agents started in their own worktrees: `../interp_research-neurons-harvest`
  (branch `neurons/harvest`: N1, N2, N5, offline tests, the W0 verification pipeline on one g6e.2xlarge,
  budget 90 min, prefix `results/neurons/w0/verify/<attempt>/`) and `../interp_research-neurons-explain`
  (branch `neurons/explain`: N3, N4, prompts, three LLM backends, synthetic tests). Their notes:
  `verify/HARVEST.md`, `verify/EXPLAIN.md`.
- API keys are not available this session. Every LLM role in today's verification is answered by a Claude
  Code subagent through the `manual` backend (requests and responses as files), one agent per role so the
  writer never sees a context. Model string logged as the subagent's model.
- Scale today (DATA_CONTRACT §5): 3M-token corpus, 2M tokens per 4B checkpoint, 1M per OLMo revision, ten
  sampled neurons per model. Nothing read today is a confirmation number; every number is verification of
  the instrument.

## PREDICTIONS 2026-10-19T22:00:00Z — verification run only (written before any explain or probe artifact existed)

Readout lines required by the gate (SPEC §11 names), stated for today's ten-pole verification only:

- `p_u`: not computable today (no T_14 positive control, two OLMo checkpoints only); the CLI must report it as not valid, not as a number.
- `b`: with two checkpoints every cluster is born at step 1000 or at the final checkpoint; b is reported but carries no claim.
- `v`: undefined today (no T_12); must be reported as not computable, not as 0.
- `H_MIG`: count reported, expected 0 or 1 on ten poles; no claim.
- `hard-decoy`: row reported as not measurable (positive control absent).


Scope: the W0 verification artifacts under `results/neurons/w0/verify/` and the ten-pole manual explain
loop that follows. These are instrument predictions, not the study's confirmation predictions (§11 stays
empty until W5).

1. G0 passes at every layer on all four models with ratio below 1e-3; the registered wrong-activation
   input fails it in the offline test.
2. G1 on Qwen3-4B lands within 0.02 of 2.2444.
3. Throughput on the L40S is between 6,000 and 20,000 tokens/s for the 4B models and between 3,000 and
   10,000 for the 7B; the §12 estimate (15,900 and 8,700) is re-derived from the measured value.
4. At 2M tokens most sampled Qwen3-4B-Base poles will be RARE or UNK under §2.3 and θ_s on ten poles will
   be above 0.3: the corpus is 25× smaller than the planned 50M, so the classes are not readable today;
   the point is that the pipeline produces them and the samples match the spec.
5. The step-1000 top contexts of the sampled OLMo poles will mostly not drive the final-checkpoint pole:
   median |a_final| / max_abs_final over those positions below 0.3 for more than half of the 20 poles.
6. The judge positive control cannot be computed today (no T_14); the judge path is exercised on
   step-1000 vs final records only to prove the code runs, and its accuracy is not read as a result.

### 16:20 — explain side done (agent report; artifacts are the branch and its tests)
- Branch `neurons/explain` commits `7c103fdf`, `9be37095`; 45 tests green (`verify/EXPLAIN.md` has the command).
- Simulation finding recorded as SPEC §15 items 7–8: H_RG fires in 139/200 simulated datasets at true p_u = 0.05,
  n = 400; the Opus 5.5 API rejects `temperature`, so Agent 3 is an independent default-sampling call.
- Manual-backend hazard: a judge batch answered by one agent exposes the true record by repetition; today's
  verification answers judge requests one agent per line (`infra/pg/neurons_prompts/MANUAL_BACKEND.md`).
- Open with the harvest side: whether `poles.json` lives at `out/poles.json` or `out/poles/poles.json`
  (`HARVEST_FILES` in `neurons_verdict.py` is the single place to change).

## 2026-10-20T02:25:00Z — W0 verification day closed

Everything N1–N5 ran end to end once at small scale (verify/VERIFY.md). Against the six instrument
predictions above: G0 ratio < 1e-3 missed (measured 0.0034–0.0065, inside the 1e-2 tolerance); G1 within
0.02 of 2.2444 held only for Qwen3-4B-Instruct-2507, the model the number was banked for, and Qwen/Qwen3-4B
reads 2.549; throughput missed by 4× for 4B (≈4,000 tok/s) and 2.6× for 7B (≈3,300 tok/s), so §12 is about
55 GPU-h with contingency; the Q4B class and θ_s predictions were not tested (no Q4B `poles/`); on O7 at 1M
tokens θ_s was 0.2989, just under the 0.3 predicted for Q4B; the step-1000 exemplar check held (median
|a_final|/max_abs at step-1000 positions 0.0104 over 20 poles, all below 0.3); the judge positive control was
computable after all, on a 16-point mini grid: a_ctrl 1.00 on 4 poles. The p_u, b, v, H_MIG and hard-decoy
rows of the grid filled on 4 poles and are not readouts.
