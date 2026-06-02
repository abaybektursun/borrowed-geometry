# GraftLM — Capability Readout (E4 follow-up) — PRE-REGISTRATION

**Does the no-retrain rank-k edit's behavioral KL-closure (E4 `R_KL`) correspond to recovery of
zero-shot TASK CAPABILITY — or does capability lag (cliff) or lead?**

---

## 0. Status & provenance

- **Type:** PRE-REGISTRATION. **Confirmatory** for the primary readout (the `R_cap` vs `R_KL`
  relationship); exploratory for the per-task curve shapes.
- **Freeze:** tagged `graftlm-capreadout-prereg` at THIS commit (UTC stamped in the tag), after the
  preflight PASS (post-preflight amendment, above) and **before** the rank-k contrast is computed.
  Frozen sweep code = `infra/aws-pg` `6ab75bb` (`e4_capability.py --mode sweep`); the n=64
  code-validation smoke is exploratory-only and carries no confirmatory weight. δ, k-grid, tasks,
  N=2000, decision rules, and the seed-1337 manifest are locked at freeze.
- **Parents:** `2026-05-29_graftlm_journal.md` (E4 result + adversarial verification); E4 code
  `infra/aws_pg/jobs/e4_compress_curve.py` @ `ff67c2c`; E4 artifacts `s3://pg-lineage-769063704696/
  results/e4_basept_v2` (install) and `results/e4_ptmix` (task).
- **Provenance rule (CLAUDE.md):** every baseline/anchor below is a **recompute-pointer**, never a
  transcribed value. `R_KL(k)`, `CEILING_edit`, the rank-k edits, and PG2-pt's zero-shot accuracy are
  all recomputed from their artifacts at analysis time; this doc cites *where*, not *what*.
- **Why this experiment (mission tie-in):** E4 measured behavioral recovery in **KL nats** — a
  divergence-closure fraction, explicitly **NOT capability**. The adversarial verification flagged
  this as the #1 unbounded caveat: "a low-rank head closes 58% of the average KL gap" does not entail
  "58% of a working VLM." Until KL-closure is connected to capability, every GraftLM leverage claim
  is un-sayable. This experiment closes that gap — and is the measurement spine the decisive
  trained-adapter ceiling test must be read through.
- **Base-init confound:** resolved MOOT (foundation audit `wqf5toh4o`): `gemma-2-2b` weights are
  byte-identical across all revisions; G0-pinned `c5ebcd40` is the only-ever checkpoint. Not a threat.

### Post-preflight amendment (2026-05-30, pre-freeze) — three parameters set by the preflight
The runbook §9 step-1 preflight ran (`e4_capability.py --mode preflight` @ `ff355d0`,
`results/e4_capreadout_preflight`) BEFORE this freeze. It informs three frozen parameters; nothing
below has seen the rank-k contrast (the n=64 code-validation smoke is exploratory-only and excluded):
1. **GATE PASS.** RefCOCO acc@0.5: CEILING(PG2-pt)=**0.28** [0.19,0.37], FLOOR(base decoder)=**0.00**,
   dynamic range 0.28 ≥ 0.15. A batch=1 rerun (0.27) == batch=8 (0.28) → 0.28 is the genuine pt-224
   zero-shot acc, not a padding artifact → batched greedy generation is valid (keep batch=8).
2. **N bumped 500 → 2000/task.** FLOOR=0 ⇒ `R_cap=m/m(CEILING)`; the modest CEILING≈0.28 denominator
   dominates the CI. R_cap 95% CI half-width ≈ 1.96·√(2.18/N): N=500→~0.13 (> δ), N=2000→~0.065 (< δ).
   N=2000 makes the **single-task** R_cap verdict decisive at δ=0.10.
3. **Task set = {RefCOCO, TextVQA}; COCO-Captions DEFERRED.** `pycocoevalcap` (+java for PTBTokenizer)
   is not on the AMI (smoke ModuleNotFoundError). Both remaining tasks have dynamic range
   (CEILING−FLOOR = 0.31 / 0.20 ≥ 0.15 gate, verified in the code smoke). COCO's CIDEr path is
   implemented (tokenize-once bootstrap) and runs once the dep is baked — a pre-registered extension,
   disclosed not dropped. Stay on pt-224 (NOT 448/896): a higher-res checkpoint would lift CEILING but
   break R_cap-vs-R_KL comparability with E4 (computed on pt-224).

---

## 1. Question, competing hypotheses, falsification table

**Q.** For the no-retrain rank-k SVD edit family of E4 (identical construction), does the
capability-recovery curve `R_cap(k)` track the behavioral-recovery curve `R_KL(k)`?

Concretely, at the **low-rank head** (rank-8, which closes ~58% of the average KL gap — recompute
from `results/e4_basept_v2`): does it recover ~58% of zero-shot task capability, far less, or more?

| Hypothesis | Meaning | Killed by (primary readout: sign of `R_cap−R_KL` at the head rank, CI-resolved) |
|---|---|---|
| **H_prop** (KL is a faithful capability proxy) | `R_cap(k) ≈ R_KL(k)` at every k | the head-rank `|R_cap−R_KL|` CI **excludes 0** (either direction) |
| **H_cliff** (capability lags — "cheap talk") | `R_cap(k) ≪ R_KL(k)` at low k: the head closes *average* next-token KL but not the task-determining behavior; capability needs the tail | head-rank `(R_cap−R_KL)` CI lies **at or above −δ** (no deficit) |
| **H_lead** (capability leads) | `R_cap(k) > R_KL(k)` at low k: a few directions restore task behavior; KL is inflated by task-irrelevant high-entropy positions | head-rank `(R_cap−R_KL)` CI lies **at or below +δ** (no excess) |

These make **opposite predictions on the sign of `(R_cap − R_KL)` at the head rank** — a crucial
experiment that excludes at least one. δ is a frozen margin (§6). **All three outcomes are
publishable and each rewrites a different leverage sentence** (proxy-valid / cheap-talk / capability-
dense).

---

## 2. Estimand (ICH E9 — five attributes)

1. **Population.** Held eval examples from the **same task families as E4's probe**: RefCOCO
   (`lmms-lab/RefCOCO`, testA), TextVQA (`lmms-lab/textvqa`, val), COCO-Captions (val). A **frozen,
   pre-registered eval manifest** of N=2000 examples/task (preflight-set; indices content-hashed, §4;
   COCO-Captions DEFERRED — see post-preflight amendment). RefCOCO is the
   primary axis (max dynamic range; see §3).
2. **Treatment / contrast.** The rank-k no-retrain SVD edit `E_k` of the **base→pt** install delta,
   applied to base-Gemma's decoder with the **original PG2 connector + lm_head + embed_tokens frozen
   and per-layer norms at base** — *bit-identical construction to E4* (`_rankk_decoder`,
   `e4_compress_curve.py`). Contrast: each config vs **FLOOR** (base, no install) and **CEILING**
   (full edit = `pg_full` = PG2-pt's vision/projector + full PG2-pt LM).
3. **Variable.** The **standard zero-shot generation metric per task**, reused verbatim from
   `infra/pg/battery_tasks.py` score_fns (RefCOCO **acc@0.5 IoU**; TextVQA **ANLS**; COCO **CIDEr-D**),
   on **greedy** decoding with frozen decode params. NO transfer/fine-tuning (that is the
   `transfer_a1.RECIPE` path — deliberately NOT used; it would re-introduce the retrained-bridge S_B
   estimand collision E4's native R_KL was designed to avoid).
4. **Intercurrent events.** A degenerate / non-parsing generation is scored **worst-case (0)**, never
   dropped (battery_tasks convention; preserves the denominator).
5. **Summary measure.** Capability-recovery fraction, paralleling R_KL:
   `R_cap(k) = (m(base+E_k) − m(FLOOR)) / (m(CEILING) − m(FLOOR))`, per task and as a pre-specified
   aggregate (unweighted mean of per-task `R_cap`), each with a **bootstrap CI over eval examples**.
   **Primary readout:** the paired curve `R_cap(k)` vs `R_KL(k)` on the shared k-grid, and the
   head-rank contrast `(R_cap − R_KL)` with CI.

---

## 3. Design — instrument, MDE, what each piece adds

- **Instrument.** A new job `infra/aws_pg/jobs/e4_capability.py` = **native zero-shot
  generate-and-score** on the edited models. It reuses, verbatim: (a) E4's edit construction
  (`_rankk_decoder`, `_set_decoder`, the `pg_full` reference, `build_pair`); (b) battery_tasks'
  **prompts + score_fns + CIDEr/IoU/ANLS scorers** — *but not* its transfer-train recipe. No
  try/except in science code; fail-loud.
- **Minimum Decisive Experiment (a time-pressured analyst could run alone).** **RefCOCO acc@0.5 at
  three configs — {FLOOR=base, rank-8 head, CEILING=full}.** RefCOCO is the cleanest capability axis:
  PG2-pt localizes zero-shot (it is a core pretraining task → CEILING well above floor), and a
  base-Gemma decoder with no install **cannot** localize at all (FLOOR≈0) → maximal dynamic range.
  The single contrast — *does the rank-8 head's 58% KL-closure buy ~58% of the RefCOCO accuracy gap,
  ~0 (cliff), or more (lead)?* — decisively separates H_prop/H_cliff/H_lead. Everything else
  corroborates.
- **What each added piece buys.** Full k-grid {8,32,128,512,1024} → the capability *curve shape* vs
  the KL curve. TextVQA (ANLS) + COCO (CIDEr) → generality across task types (localization / OCR-VQA
  / open generation). Nulls (§5) → capability recovery is *real structure*, not norm/chance.
  Secondary readout (cheap, same forward): **answer-token R_KL** — teacher-forced KL on the
  ground-truth answer tokens — bridges KL→capability on the *same* tokens and directly addresses the
  verification's "E4 measured prompt tokens, not answer tokens" caveat.

---

## 4. Data

- **Manifest** (`capreadout_manifest.json`, committed pre-freeze): per task = {dataset repo+revision,
  split, the N=2000 selected example indices, a content-hash of the serialized (image_bytes ⊕ gt)
  tuples}. Selection = first 2000 of a **fixed-seed shuffle** (seed 1337) of the eval split —
  deterministic, recorded, not tuned.
- **Forward-condition parity.** Identical processor, image 224², `detect {expr}\n` / `answer en {q}`
  prompts (battery_tasks, verbatim), greedy decode, per-task `max_new_tokens` frozen at the
  battery_tasks values (refcoco 24, textvqa 16). Every config sees the identical inputs.
- **Discovery/confirmation split.** **Not applicable** — this is a *fixed* config × task sweep with a
  *pre-registered* k-grid and *pre-registered* tasks. There is **no candidate selection**, so no
  winner's-curse / no held-out gate is needed. (Contrast with the systemic split-bug found in
  W3/W4/W5: those *select* on the probe; this does not. Documented so a reviewer can confirm the
  distinction.) The eval manifest is nonetheless frozen pre-run to bar HARKing on example choice.
- **Contamination control.** RefCOCO/TextVQA/COCO are public benchmarks PG2 likely trained on. We
  measure **recovery** (config vs FLOOR vs CEILING), so contamination inflates FLOOR, CEILING, and
  every config **equally** → `R_cap` is contamination-robust (same logic as S and R_KL). Disclosed,
  not eliminated.

---

## 5. Controls (each gates a specific claim)

| Control | Construction | Gates | Pass condition |
|---|---|---|---|
| **Positive / CEILING** | full edit `pg_full` = PG2-pt | harness validity + R_cap(full)=1 by construction | CEILING reproduces PG2-pt's **independently-recomputed** zero-shot accuracy (preflight) |
| **Null / FLOOR** | base (gemma decoder, no install) | the metric has dynamic range; R_cap(0)=0 | FLOOR ≈ 0 on RefCOCO (a no-install model cannot localize) |
| **Norm-only null** | `E_scale` (base matrices scaled to PG2 Frobenius norm) | capability isn't magnitude restoration | `R_cap(E_scale)` ≈ FLOOR (≪ real rank-8) |
| **Random-structure null** | `N3` random rank-k matched to ‖dW‖_F, at the **head rank** AND a mid rank | capability recovery is *real* low-rank structure | `R_cap(N3@k)` ≈ FLOOR (≪ real rank-k) |

(The "shuffle" slot of the trinity is served by `N3` random-rank, which destroys the learned
structure while matching rank + norm — the relevant permutation for a weight-edit experiment.)

---

## 6. Metrics & frozen decision rules

- **Frozen on the anchors (FLOOR, CEILING) BEFORE any intermediate-k config is generated:**
  - **Margin δ = 0.10** (in recovery-fraction units).
  - **Dynamic-range gate:** require `m(CEILING) − m(FLOOR) ≥ 0.15` on a task for it to count as a
    valid capability axis; tasks failing this are reported as "no dynamic range," not forced.
  - **Primary verdict (per task + aggregate), at the head rank (k=8):**
    - **H_cliff** if the bootstrap CI of `(R_cap − R_KL)` lies entirely **below −δ**.
    - **H_lead** if it lies entirely **above +δ**.
    - **H_prop** if the CI is contained in **[−δ, +δ]**.
    - Otherwise **inconclusive** (CI straddles a boundary) — reported as such, not rounded.
  - `R_KL(k)` is recomputed from `results/e4_basept_v2` (install) at analysis time, never transcribed.
- **Curve-shape readout (exploratory):** sign and magnitude of `(R_cap(k) − R_KL(k))` across the full
  k-grid; whether capability plateaus earlier/later than KL.

---

## 7. Statistical analysis plan

- **Bootstrap CIs over eval examples** (B=2000, seed 1337) for every `m(config)` and every `R_cap(k)`;
  R_cap CIs propagate FLOOR/CEILING uncertainty (resample the same example indices across config,
  FLOOR, CEILING — **paired** — so `R_cap` ratios use consistent draws).
- **Paired bootstrap** for `(R_cap(k) − R_KL(k))`: since R_KL and R_cap are measured on the same task
  families, resample examples jointly where alignment exists; where R_KL is per-token and R_cap is
  per-example, report the contrast at the aggregate level with both CIs shown (and flag the
  population difference explicitly — §8).
- **Multiplicity.** Fixed k-grid × fixed tasks ⇒ no selection ⇒ no FDR needed for the primary verdict.
  The per-task verdicts are reported individually + the pre-specified aggregate; we do **not** cherry-
  pick the task that "works."
- **Determinism / seeds.** Greedy decode ⇒ generation is deterministic (no decode-seed variance). The
  only RNG is the `N3` null (report seed 1337; a second seed if the null is near the FLOOR boundary).
- **Report** `value ± stat(bootstrap) ± syst(disclosed)`.

---

## 8. Threats-to-validity budget

| Threat | Effect on result | Mitigation / disclosure |
|---|---|---|
| PG2-pt weak zero-shot on a task | no dynamic range → R_cap undefined/noisy | **preflight dynamic-range gate** (§6); HALT/pivot a task that fails; RefCOCO is the high-range primary |
| Generation-parse brittleness (loc tokens / ANLS) | spurious 0s | worst-case-0 scoring applied **identically** to all configs → cancels in `R_cap`; spot-audit 20 generations/config in run.log |
| R_KL (prompt tokens) vs R_cap (generated answer) **population mismatch** | the cross-link compares different token populations | this is *intended* (capability is the right population); the **secondary answer-token R_KL** bridges them on identical tokens; the mismatch is stated wherever `R_cap` vs `R_KL` is compared |
| Small N/task | wide CIs | N=**2000** (preflight-set: CEILING≈0.28 ⇒ R_cap CI half-width ~0.065 < δ); B=2000 paired bootstrap; the modest CEILING (0.28/0.20) is the binding constraint, not FLOOR |
| No-retrain edit family only | scopes the claim to the E4 family | stated: this bounds the *no-retrain SVD floor*, not trained adapters (the trained-ceiling test is separate) |
| Decoder-weight-only edit (projector/embeddings/norms frozen) | "capability" = LM-edit capability | inherited E4 scope; CEILING=pg_full holds projector/embeddings = PG2-pt's, so the contrast is clean |
| Contamination (public benchmarks) | inflates absolute accuracy | recovery-relative → robust; disclosed |
| Greedy vs sampled decode | metric sensitivity | greedy fixed (standard, deterministic); disclosed |
| bf16 forward / fp32 randomized SVD | edits are approximate | identical numerics to E4 (comparability); the answer-token R_KL is computed on the same forward |

---

## 9. Blind protocol & execution runbook (strict order)

1. **Fail-fast preflight (gates everything).** Generate-and-score **CEILING (PG2-pt)** and **FLOOR
   (base)** on RefCOCO at small N (e.g. 100). PASS iff (a) CEILING reproduces PG2-pt's independently-
   recomputed zero-shot RefCOCO acc within tolerance, **and** (b) FLOOR ≈ 0, **and** (c)
   CEILING−FLOOR ≥ 0.15 (dynamic-range gate). **HALT** and report if any fails (e.g., if PG2-pt has no
   zero-shot localization, the native-capability axis is invalid → pivot to the transfer-S framework,
   disclosed as a different estimand).
2. **FREEZE** the prereg (tag + SHA + UTC). δ, k-grid, tasks, N, decision rules, manifest all locked.
3. **Run the config sweep** {FLOOR, rank-8, 32, 128, 512, 1024, full=CEILING, E_scale, N3@8, N3@128}
   × {RefCOCO, TextVQA, COCO} at N=500, recording per-example scores + answer-token R_KL.
4. **Compute** R_cap(k), the `(R_cap−R_KL)` contrasts + CIs; **fill the prediction grid once**;
   render figures.
5. **Critic-before-belief.** An adversarial reviewer (separate agent) audits the result — esp. the
   parsing, the FLOOR/CEILING anchors, and whether the verdict survives the population-mismatch
   caveat — before it enters any synthesis.

---

## 10. Artifacts & figure suite

- **Artifacts:** `capreadout_manifest.json` (frozen indices + hashes); `metrics.json` (every `m`,
  `R_cap`, `R_KL`, CI, per task + aggregate); `controls.json` (FLOOR/CEILING/E_scale/N3); per-example
  score table (parquet: task, config, idx, pred, gt, score); `run.log` + sampled generations; realised
  compute; an artifact registry mapping each figure/number → `e4_capability.py` + input hashes +
  DISCOVERY/CONFIRMATORY tag.
- **Figures** (each backed by a number + CI + null):
  1. **`fig_kl_vs_capability`** — *headline.* `R_cap(k)` vs `R_KL(k)`, both curves overlaid per task +
     aggregate, with the **y=x proportional line**, FLOOR/CEILING at 0/1, and the `N3`/`E_scale` null
     band. Title states the verdict (proxy-valid / cliff / lead).
  2. **`fig_head_bar`** — rank-8 head: `R_KL` vs `R_cap` side-by-side per task, CIs + δ band. *Does
     58% KL = 58% capability?*
  3. **`fig_capability_curves`** — per-task `R_cap(k)` with FLOOR/CEILING/null bands; where capability
     plateaus vs where KL plateaus.
  4. **`fig_answertoken_kl`** — secondary: answer-token R_KL(k) vs prompt-token R_KL(k) vs R_cap(k) —
     the same-token bridge.
  - Colourblind-safe; PNG (review) + PDF (paper); provenance footer (run id · SHA · input hash · tag).

---

## 11. Pre-registered prediction grid (fill once, at unblinding)

| Signal | H_prop | H_cliff | H_lead |
|---|---|---|---|
| RefCOCO `R_cap(8)` vs `R_KL(8)`≈0.58 | ≈0.58 (within δ) | ≪0.58 (e.g. <0.3) | >0.58 |
| sign of `(R_cap−R_KL)` at head, aggregate | ∈[−δ,+δ] | < −δ | > +δ |
| capability curve vs KL curve shape | track | capability rises later | capability rises earlier |
| `R_cap(E_scale)`, `R_cap(N3@8)` | ≈FLOOR | ≈FLOOR | ≈FLOOR |
| CEILING reproduces PG2-pt zero-shot acc | yes (preflight) | yes | yes |

Pre-commit: report **all** per-task verdicts and the aggregate, whichever way they land —
including "inconclusive" and any "no-dynamic-range" task.

---

## 12. Compute budget & references

- **Compute.** GPU generation. ~10 configs × 2 tasks × 2000 examples ≈ 40k greedy generations (short
  outputs). One g6e.8xlarge (1×L40S-48GB, cheap ~$2.5/h, reliably self-terminates) when the G bucket
  is free, else p4d.24xlarge fallback (P-bucket; does NOT self-terminate → `pg kill` on STATUS,
  reaper backstop); est. ~1.5–2 GPU-h incl. weight sync. Preflight ran on p4d (~few min each).
  *No training.*
- **Reuses (not reinvented):** E4 edit construction `e4_compress_curve.py` (`_rankk_decoder`,
  `_set_decoder`, `pg_full`, `build_pair`); battery_tasks prompts + `_refcoco_score`/`_iou`/
  `_decode_loc_box`, TextVQA ANLS, COCO CIDEr scorers; `diff_metrics.mean_kl`/`r_kl_bootstrap_ci` for
  the answer-token R_KL.
- **Reference numbers (recompute-pointers):** `R_KL(k)` install — `results/e4_basept_v2`; PG2-pt
  zero-shot accuracy — recompute in the preflight (do not transcribe from any PaliGemma paper).

---

### Definition-of-done check (this spec)
- [x] Competing hypotheses make opposite predictions on one readout (sign of `R_cap−R_KL` at head) + falsification table.
- [x] All thresholds (δ, dynamic-range gate, k-grid, N, manifest) frozen on anchors before intermediate configs; outcome-blind prediction grid present.
- [x] Positive (CEILING), null (FLOOR + E_scale), random/shuffle (N3) controls, each gating a claim.
- [x] Estimand's 5 attributes explicit; summary measure has a CI.
- [x] Discovery/confirmation: justified N/A (no selection) + manifest frozen to bar HARKing.
- [x] No baseline transcribed — R_KL + PG2-pt acc are recompute-pointers.
- [x] Threats table maps each failure mode to a mitigation/disclosure.
- [x] Fail-fast preflight (dynamic-range gate) is runbook step 1.
- [x] Artifact registry + figure suite; each figure tied to number+CI+null.
- [x] MDE named and simple: RefCOCO acc@0.5 at {base, rank-8, full}.
