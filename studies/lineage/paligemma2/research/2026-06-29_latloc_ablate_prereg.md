

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.
Intended path: `studies/lineage/paligemma2/research/2026-06-29_latloc_ablate_prereg.md`
(sibling live journal: `2026-06-29_latloc_ablate_journal.md`; figures `figs/latablate_*`; workstream slug
`latablate`. Follow-up to LATLOC — `2026-06-28_latent_locus_{prereg,result}.md`.)

---

# LATLOC-ABLATE — Is the mid-stack deletion a LOW-RANK removable direction? (Gemma-2)

## §0 Status + provenance

- **Status:** FROZEN pre-registration (frozen 2026-06-29 for execution; freeze commit SHA recorded in the
  journal). No real-contrast data seen at freeze. The disabling-subspace estimator, the k-grid, all thresholds
  (τ_restore, K_small, δ_rand, cloze_retain_delta), and all seeds are fixed numerically here before the
  confirmation ablation is scored. Substrate implemented + weight-free dry-run + torch §13 gate green +
  adversarially audited (B1/B2 + S1–S3 folded) pre-freeze. Discovery/confirmation split per LATLOC.
- **Workstream:** `latablate` (Gemma-2 / PG2 lineage). Direct follow-up to **LATLOC**
  (`2026-06-28_latent_locus_result.md`), which established a CONFIRMED, novel, mid-stack (L16/26)
  item-specific *restoration* locus whose corruption is **generic + saturating** (corrupt-patch floor: any
  deleted residual at L16 → intact MCQ collapses to chance) and is **NOT** undone by a localized weight-restore
  (Arm-2 null). This study asks whether that generic corruption is a **low-rank, removable direction**.
- **Generation firewall:** Gemma-2 ONLY (intact = PG2 with the decoder reset to base `google/gemma-2-2b`;
  deleted = released `google/paligemma2-3b-pt-224`; shared bitwise-identical embed+head, decoder differs —
  `diff_harvest.build_before_after`). No Gemma-1 / π0 number, layer index, or residual enters. The latloc
  job's `assert_generation_layers(...) == 26` gate is reused.
- **Provenance rule:** every number in the result cites run id + S3 path + SHA + pinned item bucket. Baselines
  (deleted floor, intact ceiling, the latloc intact-patch RF(correct-donor, L16)) are **recomputed** from the
  banked latloc JSONs / a fresh preflight on the pinned bucket at analysis time — NEVER quoted from the latloc
  prose. No local GPU; all compute via `pg` (`infra/aws_pg/pg.py`). `scripts/compute_baselines.py` cannot emit
  the MMLU axis (NTM/Dyck only); the lineage convention (latloc/REPRICE) is the authorized source, banked to
  `results/latablate/metrics.json @ <SHA>`.

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### 1.1 Mission tie-in
Program mission: understand what fine-tuning preserves vs changes, and the **mechanism**, to reuse pretrained
models. LATLOC localized the Gemma-2 blank-image MMLU-MCQ deletion to a mid-stack functional site (L16) and
showed the corruption there is generic/saturating and content-preserving — but cleared only **predictive ∧
novel**, not **practical** (the weight-restore was null; the activation patch needs the intact model). This
study tests the one hypothesis that would close the practical leg AND sharpen the mechanism: **the deletion is
a low-rank "MCQ-disabling" direction at L16 that can be projected out — input-independent, no intact model, no
retraining.**

### 1.2 The decision this informs
- If a **small-k** projector restores MCQ (beats the random-direction null) → there is a **deployable**
  surgical fix (a fixed rank-k projector at one layer), the deletion **is** a steerable direction, and the
  latloc result clears predictive ∧ novel ∧ **practical**. Next action: characterize the direction's content
  and test whether it gates other damaged text capabilities (the unification follow-up).
- If **no small k** restores, or the real-direction sweep is indistinguishable from random directions → the
  corruption is genuinely **distributed** (high-rank) even at the locus; no cheap projector fix exists. Next
  action: the practical leg stays open; report the distributed verdict and stop the "single direction" line.
- A null is a full result. No favorite hypothesis.

### 1.3 Question
Estimate the disabling subspace at L16 from the (deleted − intact) residual differences; ablate (project out)
the top-k directions from the **deleted** forward at L16; as k sweeps, does MCQ recovery RF(k) rise to
**substantial restoration at a SMALL k** (beating an equal-k random-direction null), or only at near-full-rank
k (≈ random)?

### 1.4 Competing hypotheses
- **H_lowrank:** the disabling corruption is low-rank — ∃ small k* (≤ K_small) at which the top-k
  (deleted−intact) projector ablation gives confirmation RF(k*) CI-lower > τ_restore AND exceeds the equal-k
  random-direction null by ≥ δ_rand; RF(k) is monotone-rising and saturates by small k. The singular spectrum
  of (deleted−intact) at L16 is steep (a few dominant directions).
- **H_distributed:** RF(k) stays ≤ τ_restore for all k ≤ K_small and only approaches the ceiling at large k
  (≈ ablating most of the residual), OR the real-direction RF(k) ≈ the random-direction RF(k) at every k (not
  subspace-specific). The disabling corruption is high-rank/distributed even at the locus.
- **H_artifact (boring):** ablation "restores" only by generically degrading toward a different fixed point
  that happens to raise letter-accuracy — excluded by the **RANDOM-direction null** (ablate the SAME k random
  orthonormal directions): the real subspace must beat it by δ_rand. The shuffle null is NOT part of this gate
  (see §5 / the §13 dry-run finding): a GENERIC item-independent disabling shift — exactly the latloc finding —
  survives the item-shuffle, so the shuffle subspace recovers as much as the real one. Shuffle is therefore a
  generic-vs-item-specific CHARACTERIZATION, not an artifact gate; the random-direction null carries the
  artifact exclusion alone.

### 1.5 Falsification table

| # | Hypothesis | Prediction on RF(k) (primary readout) | Killer observation (named in advance) |
|---|------------|----------------------------------------|----------------------------------------|
| H_lowrank | low-rank removable | ∃ k* ≤ K_small: confirmation RF(k*) CI-lower > τ_restore AND RF(k*) − rand_RF(k*) > δ_rand; steep SV spectrum | RF(k) ≤ τ_restore for all k ≤ K_small, OR real ≈ random at small k |
| H_distributed | high-rank / distributed | RF(k) only crosses τ at large k, or real ≈ random everywhere | a small k* with RF(k*) CI-lower > τ_restore beating random by δ_rand |
| H_artifact | generic ablation effect | the equal-k RANDOM-direction ablation restores as much as the real subspace | real subspace beats the equal-k random-direction null by δ_rand (shuffle is a characterization, not part of this gate) |

Crucial experiment excluding ≥1: the **real-vs-random-direction RF(k) sweep** (same k, same eval) excludes
H_artifact and adjudicates H_lowrank vs H_distributed on one readout. (The §13 weight-free dry-run confirms the
load-bearing null is the RANDOM-direction one — on a planted GENERIC shift the real direction restores RF≈1, an
equal-k random direction restores RF≈0, while the shuffle subspace ALSO restores because a generic shift
survives item-shuffling; so shuffle≈real ⟺ generic, shuffle≪real ⟺ item-specific — informative, not a gate.)

---

## §2 Estimand (ICH E9) + exact instrument

**Population.** Blank-image MMLU items (gray=128, 224², 5-shot), Gemma-2 PG2 deleted model, position-aligned to
the intact model. Split into DISCOVERY (`w16_probes.is_grid_subset`) and sealed CONFIRMATION
(`w16_probes.is_confirmation`) — the SAME split as LATLOC (disjoint; §4).

**Contrast (primary).** MCQ **RF(k) = (acc_ablate(k) − floor)/(intact − floor)** where `acc_ablate(k)` =
blank-image MMLU-MCQ accuracy of the **deleted** model run with a fixed rank-k projector `P_k = V_k V_kᵀ`
ablated at L16 (`h ← h − P_k h`, applied at ALL positions of `output[0]`; left-pad slots are attention-masked
downstream so ablating them is harmless). `V_k` = top-k right singular vectors of the
**UNCENTERED** (deleted − intact) **LAST-TOKEN** residual-difference matrix at L16 (n_discovery × d), estimated
ONCE on discovery items (frozen). UNcentered because the disabling corruption may be a near-CONSTANT shift
across items (the latloc "generic" finding) — centering D would remove exactly that shift; the rank-1
mean-difference direction is reported alongside as the "common shift" candidate. LAST-TOKEN (the readout
position the MCQ argmax reads, position −1 under left-pad); the projector is then applied at ALL attended
positions (matching latloc's all-position intact patch). Secondary contrast: the **random-direction null**
RF_rand(k) (same k, V_k = k random orthonormal directions). Floor = deleted MCQ (k=0); intact = intact MCQ;
both recomputed on the SAME item set, paired per item.

**Variable.** `mmlu_blankimg` accuracy (single-token choice-letter argmax, `logits_to_keep=1`) with a live
forward hook at decoder layer 16. RF(k) over the frozen k-grid; the minimal restoring k*; the (deleted−intact)
singular-value spectrum at L16.

**Intercurrent events & handling.**
- *Generic ablation degradation* → equal-k random-direction null (the projector removes k dims regardless).
- *Subspace = noise* → shuffle null (V_k from item-shuffled deleted−intact pairs).
- *Discovery→confirmation leakage* → V_k and k* frozen on discovery; applied unchanged to sealed confirmation.
- *Forward OOD under projection* → the projector is a small rank-k subtraction; the random null bounds any
  generic OOD effect.

**Summary measure (with CI).** Confirmation RF(k*) with bootstrap 95% CI (item resample); the full RF(k) curve
(real + random-band + shuffle) with CIs; k* = minimal k with discovery RF ≥ τ_restore; the top singular values
(fraction of (deleted−intact) energy in the top-k).

**Exact instrument (NEW vs REUSED tagged).**
- **REUSED — loader:** `diff_harvest.build_before_after(device, attn_impl="eager")` → (pg_after=deleted,
  pg_before=intact, proc, paths, …); eager for the prefix-LM read-out.
- **REUSED — firewall:** `latloc_cell.assert_generation_layers(pg_after.model.language_model, 26)`.
- **REUSED — paired residual harvest:** `latloc_cell._capture(model, layers, [16], ids, am, pv)` on BOTH
  models over the discovery batch → intact + deleted residuals at L16 (row-aligned by identical input_ids);
  `_chunks` to cap memory.
- **REUSED — eval:** `text_eval.mmlu_blankimg(model, proc, device, item_filter=split_pred)` (the deleted model
  carries the live ablation hook during its forwards). `mmlu_cloze` for the content-side sanity (does the
  projector harm cloze content?).
- **REUSED — RF + bootstrap:** `infra.pg.latloc.rf` / `rf_from_items` / `bootstrap_delta_rf` arithmetic.
- **REUSED — split:** `w16_probes.is_grid_subset` / `is_confirmation`.
- **NEW — `AblateHook`:** a post-`forward_hook` at one decoder layer that subtracts the projection onto a frozen
  orthonormal `V_k` from the layer's OUTPUT residual `output[0]` (`h ← h − (h @ V_k) @ V_kᵀ`, all positions),
  shape-checked, fail-loud. The projection ALGEBRA is shared with
  `infra/aws_pg/jobs/invariant_core_func.py:_InputProject` / `infra/aws_pg/jobs/conserved_core.py:_InputProjectSided`
  (verified against the tree 2026-06-29) — but those are `forward_PRE_hook`s
  on `q_proj`/`k_proj` INPUT (a different locus, what attention reads within a layer); `AblateHook` acts on the
  decoder-layer OUTPUT residual stream — the latloc deletion locus where the intact patch restored. No
  output-residual projection hook exists today (grepped `lm_patching`/`head_patching`/`*_cell` — none).
- **NEW — disabling-subspace estimator:** UNCENTERED top-k SVD of the (deleted − intact) LAST-TOKEN residual
  matrix at L16 on discovery (the mean-difference direction reported separately as the rank-1 "common shift"
  candidate; UNcentered preserves a constant disabling shift — §2 contrast).
- **NEW — k-sweep ablation driver** (`infra/aws_pg/jobs/latablate_cell.py`) + the random-direction and
  shuffle nulls.
- **NEW — complete-sweep figure** (§10, the mandated full-sweep visualization).

---

## §3 Design (MDE; what each piece adds)

**MDE (one person; REUSED latloc infra + NEW AblateHook/estimator/driver; via `pg`).**
1. Harvest intact + deleted residuals at L16 on discovery items (`_capture`, both models, same batch).
2. Estimate `V_K` = top-K right singular vectors of (deleted − intact) at L16 (K = max k in the grid). Freeze.
3. **k-sweep on discovery:** for k ∈ {0,1,2,4,8,16,32}, run the deleted model with `AblateHook(L16, V_k)` and
   score `mmlu_blankimg` → RF(k). Same for the random-direction null (5 seeds) and the shuffle null. Pick the
   minimal k* with discovery RF ≥ τ_restore AND RF(k) − rand_RF(k) > δ_rand (the §6 nomination rule; or "none").
   Freeze V, k*.
4. **Confirmation (once):** apply the FROZEN `V_k*` projector, score `mmlu_blankimg` on the sealed half →
   RF(k*) CI = headline. Compare to the equal-k random null on confirmation.
5. Content sanity: `mmlu_cloze` under the same projector (does ablating the disabling direction harm content?).

What each piece adds: the real-direction RF(k) curve tests low-rank-removability; the random-direction null
excludes generic-ablation (the artifact gate); the shuffle null characterizes generic-vs-item-specific (and
would catch a pure pairing-noise subspace); the SV spectrum quantifies rank;
cloze-under-projector checks the fix is readout-specific (doesn't destroy content). Opposite predictions on one
readout: small-k restoration beating random (H_lowrank) vs no-small-k / real≈random (H_distributed).

---

## §4 Data — split, parity, contamination
- **Manifest.** MMLU 5-shot blank-image (gray=128, 224²) MCQ axis (`mmlu_blankimg`), cloze axis sanity. Item
  universe = LATLOC's (`is_grid_subset` ≈ 1904 discovery; `is_confirmation` ≈ 7453 confirmation; reproduced at
  preflight, not banked). Full-manifest `sha256` seal banked to `results/latablate/metrics.json` at preflight.
- **Split.** V_k and k* estimated/frozen on DISCOVERY (`is_grid_subset`); tested ONCE on sealed CONFIRMATION
  (`is_confirmation`). Disjoint by construction (`is_grid_subset ⊂ is_discovery`, `% 2 == 0`; confirmation
  `% 2 == 1`). The projector is a fixed operator learned on discovery → no confirmation leakage.
- **Forward parity.** Both models PaliGemma2, bf16, **eager**, `.eval()`, blank-image, identical 5-shot order;
  decoder-only difference (the latloc leak gates apply). The ablation hook is on the deleted model only.
- **Contamination.** RF measured on held-out confirmation; random/shuffle seeds disjoint from any split seed.

---

## §5 Controls (each gating a specific claim)

| Control | Gates which claim | Construction |
|---------|-------------------|--------------|
| **Random-direction ablation null (LOAD-BEARING; the artifact gate)** | "the disabling subspace is specific, not generic k-dim removal" | ablate k random orthonormal directions at L16, 5 seeds; real RF(k) must beat it by δ_rand |
| Shuffle-subspace null (CHARACTERIZATION, not a pass/fail gate) | "is the direction GENERIC or item-specific?" | V_k from item-shuffled (deleted−intact) pairs, 5 seeds. shuffle≈real ⟹ a generic item-independent shift (latloc-consistent — a constant shift survives the shuffle); shuffle≪real ⟹ item-specific. Does NOT gate H_artifact (§1.4, §13 dry-run) |
| Energy-matched null (SECONDARY characterization; audit S3) | "is the real direction special because it is DIFFERENCE-specific, or only because it is high-ENERGY?" | V_k = top-k SVD of the DELETED last-token residual itself (deterministic; the highest-energy directions incl. Gemma-2 massive-activation dims, NOT difference-specific). **energy ≪ real** ⟹ the disabling direction is difference-specific (needs deleted−intact). **energy ≈ real** ⟹ removing the deleted stream's dominant-energy direction already restores — even MORE deployable (no intact model needed); inspect the real-vs-energy subspace overlap at analysis. Closes the "remove ANY high-energy direction restores" alternative the random null (which removes LOW-energy directions) leaves open |
| Deleted floor (k=0) | RF anchor 0 | unpatched deleted MCQ |
| Intact ceiling | RF anchor 1 + headroom | intact MCQ on the same items |
| latloc intact-patch RF(correct-donor, L16) | "how much an injected intact residual recovers" (recoverable ceiling) | recomputed from latloc confirmation banked arrays @ SHA |
| Cloze-under-projector | "the projector restores readout without destroying content" | `mmlu_cloze` under V_k* at L16 (cloze should not collapse) |
| Monotone dose-response (k) | causal-claim bar (#7) | RF(k) rises monotonically toward saturation; not a single lucky k |
| Full-manifest seal + sealed confirmation | restoration is generalization, not fit | sealed half only |
| Preflight anchor reproduction | the wiring measures the known deletion | reproduce deleted/intact MCQ floor/ceiling before any ablation |

---

## §6 Metrics + frozen decision rules (numeric, fixed here)
- **Primary:** RF(k) = (acc_ablate(k) − floor)/(intact − floor) on sealed confirmation, blank-image MCQ; floor,
  intact recomputed on the SAME items @ SHA.
- **Frozen thresholds:**
  - **τ_restore = 0.50** — "substantial restoration" (recover ≥ half the deleted→intact gap).
  - **K_small = 8** — the practical (low-rank) claim requires k* ≤ 8 (≪ d=2304).
  - **δ_rand = 0.20** — real RF(k*) must exceed the equal-k random-direction null by ≥ 0.20.
  - **k-grid (frozen):** {0,1,2,4,8,16,32}. **n_seeds = 5** random-null seeds {301,302,303,304,305}; shuffle
    seeds {401..405}; the energy-matched null is deterministic (no seed); bootstrap_seed 7; 10⁴ item bootstraps.
  - **cloze retention (frozen):** content is "retained" iff `cloze_acc_ablated ≥ cloze_acc_floor − 0.05` (no
    collapse); a banked `cloze_retained` boolean decides the §11 cloze cell (audit S2 — no eyeball threshold).
  - **Subspace estimator:** UNCENTERED top-k right singular vectors of the (deleted − intact) LAST-TOKEN matrix
    at L16 on discovery (the SVD is deterministic; the mean-difference rank-1 direction reported alongside).
  - **k\* nomination rule (frozen):** k\* = the **minimal** k in the grid with discovery RF(k) ≥ τ_restore **AND**
    RF(k) − rand_RF(k) > δ_rand (i.e. the minimal genuinely low-rank-removable k, not a k that reaches τ by
    generic degradation). If no k ≤ K_small satisfies both → "none" (H_distributed branch). Nominated on
    discovery, tested ONCE on confirmation. (The τ-only minimal k is also banked, for transparency.)
- **Discovery vs confirmation:** V_k, k*, the SV spectrum, the random/shuffle curves are DISCOVERY descriptors;
  the headline is the single confirmation RF(k*) CI and its margin over the equal-k random null.
- **Verdicts:**
  - **H_lowrank:** confirmation RF(k*) CI-lower > 0.50 AND RF(k*) − rand_RF(k*) > 0.20 with k* ≤ 8.
    (RF(k) monotone-rising to k* is a DISCOVERY descriptor banked + shown in the §11 grid, NOT a hard verdict
    conjunct — a single dip is a flag, not a result, §7; the computed `verdict_H_lowrank` uses the three hard
    conjuncts only.) → deployable projector fix; the deletion IS a low-rank steerable direction.
  - **H_distributed:** no k ≤ 8 reaches RF 0.50 (CI-lower), OR real RF(k) − rand_RF(k) ≤ 0.20 at every k. →
    distributed even at the locus; the practical leg stays open.
  - **Null/uninterpretable** reported as a full result if neither holds within the k-grid.
- **Headline = confirmation RF(k*) CI on sealed items + its margin over the equal-k random-direction null.**

---

## §7 Statistical analysis plan
- **Bootstrap CIs:** item-level (10⁴, seed 7) for RF(k) at every k, and for the real−random margin.
- **Effect-vs-null:** every restoration claim reported as RF(k) − rand_RF(k) at matched k, never RF vs zero.
- **Dose-response:** RF(k) monotonicity across the k-grid (a single non-monotone k is a flag, not a result).
- **Stability:** random/shuffle nulls over 5 seeds (mean ± sd); RF(k*) stability across discovery subsamples.
- **Multiplicity:** one promoted k* tested once on confirmation (no per-k confirmation peeking).
- **Report format:** value ± stat (bootstrap CI) ± syst (seed sd of the null).

---

## §8 Threats-to-validity budget

| # | Threat | Effect | Mitigation |
|---|--------|--------|------------|
| 1 | Generic ablation raises letter-acc (any k-dim removal) | false H_lowrank | equal-k random-direction null + δ_rand margin |
| 2 | Top-k SVD captures fine-tuning drift, not the disabling dir | k* large / null | report SV spectrum + the rank-1 mean-difference (corrupt-patch-shared) direction; if rank-1 restores, decisive |
| 3 | Projector destroys content while raising MCQ | misread "fix" | cloze-under-projector must NOT collapse |
| 4 | Discovery→confirmation leakage / V drift across the two pg runs (different GPU → different bf16 residuals → different V) | inflated or freeze-broken RF | **V_k estimated on discovery is BANKED to S3 (`V_full.npy`) and LOADED unchanged in confirmation (`--frozen-v-prefix`), NEVER re-derived** (audit B1); k* frozen on discovery; both applied to the sealed half |
| 5 | Ablating removes intact content in span(V) | RF ceiling < 1 even if low-rank | report the latloc intact-patch RF(correct,L16) as the recoverable ceiling; RF(k*) judged vs τ + random, not vs 1 |
| 6 | Length/position handling | mis-scored MCQ | reuse `mmlu_blankimg` exactly (left-pad, logits_to_keep=1); projector at all positions of `output[0]` (pads attention-masked → harmless) |
| 7 | Baked baselines / bucket drift | floor/ceiling flip RF | recompute floor/intact on the SAME items @ SHA; structural preflight gate |
| 8 | Subspace = sampling noise | spurious low-rank | the RANDOM-direction null (itself a noise subspace) must NOT restore, and the real RF(k) CI must be tight + stable across discovery subsamples; shuffle then characterizes generic-vs-item-specific |
| 9 | **bf16 projection bias** (Gemma-2 massive-activation dims → DIRECTION-dependent catastrophic cancellation in `h−(hV)Vᵀ`, worse when V aligns with a massive dim) | biases the exact real−random headline | **compute the projection in fp32, cast back to bf16** (`AblateHook`, audit B2) — same fp32 lesson as `reference_w12_weightspace_infra` / `modal_b200_ogbench_gotchas` |
| 10 | "restoration" = removing ANY high-energy direction | false H_lowrank | the **energy-matched null** (top-k of the deleted residual) must not restore more than real (audit S3, §5) |

---

## §9 Blind protocol + execution runbook
Outcome-blind: the §11 grid is filled BEFORE confirmation; all thresholds frozen here; confirmation unblinded
ONCE; no post-unblind rule swap (`feedback_no_post_unblind_rule_swap`).

Runbook (own worktree `../ntm-frozen-gemma-latablate`; preflight first):
1. **Fail-fast preflight:** `build_before_after` (eager) gates pass; firewall 26==26; reproduce deleted/intact
   blank-image MCQ floor/ceiling on the pinned bucket; bank the manifest `sha256`; ABORT unless deleted ≈ chance
   and (intact − deleted) ≥ 0.15.
2. **Weight-free dry-run (§13)** green (projector algebra on tiny tensors).
3. **Discovery:** harvest L16 LAST-TOKEN residuals (both models); UNcentered SVD → V_K; **bank `V_full.npy`
   to S3** (the frozen subspace); k-sweep real + random(5) + shuffle(5) + energy-null → RF(k); pick k* (minimal
   discovery RF ≥ τ_restore AND beats random by δ_rand, §6). Freeze V, k*, the curves in the journal.
4. **Confirmation (once):** **LOAD the discovery `V_full.npy`** (`--frozen-v-prefix`, never re-derive — audit
   B1), slice V_k*; → `mmlu_blankimg` on sealed half → RF(k*) CI = headline; equal-k random null on
   confirmation; cloze-under-projector sanity (frozen retention rule §6).
5. Unblind, fill the grid, regenerate figures from final JSONs.

Launch (two SEQUENTIAL single-GPU pg runs; G-quota forces serial — `aws ec2 wait instance-terminated`
between). The two runs MUST use DISTINCT `--s3-prefix` (else confirmation overwrites the discovery
`V_full.npy` it loads):
(run_job.sh appends `--out /work/out` automatically — do NOT pass it in `--args`):
- discovery: `pg run infra.aws_pg.jobs.latablate_cell --s3-prefix results/latablate_disc
  --args="--eval-split discovery" --type p5.4xlarge,g6e.8xlarge`
- confirmation: `pg run ... --s3-prefix results/latablate_confirm --args="--eval-split
  confirmation --headline-k <k*> --frozen-v-prefix results/latablate_disc" --type p5.4xlarge,g6e.8xlarge`

Fail-loud; `AblateHook` shape-mismatch RAISES; fp32 projection (B2); confirmation LOADS the frozen V (B1).

---

## §10 Artifacts, logs, figure suite

All under `studies/lineage/paligemma2/research/`; figs `figs/latablate_*`; live journal
`2026-06-29_latloc_ablate_journal.md`; results JSON `results/latablate/`.

| Figure | Backs | Number + CI + null |
|--------|-------|--------------------|
| **F1 — COMPLETE k-SWEEP (mandated full-sweep viz)** | low-rank-removability | **every k** on the grid, ALL component curves overlaid: deleted-floor (RF=0) line, intact ceiling (RF=1) line, the latloc intact-patch RF(correct,L16) recoverable-ceiling line, **real-direction RF(k) + bootstrap CI**, **random-direction null RF(k) band (5-seed mean±sd)**, **shuffle-null RF(k)**, **energy-matched null RF(k)**, with the k* marker and the δ_rand margin shaded. No k hidden, no component dropped (`feedback_complete_sweep_visualization`). |
| F2 — singular-value spectrum of (deleted−intact) at L16 | "is it low-rank?" | top singular values + cumulative-energy fraction; steep ⇒ low-rank |
| F3 — confirmation headline bar | the verdict | confirmation RF(k*) CI vs τ_restore and vs the equal-k random null |
| F4 — cloze-under-projector | readout-vs-content | cloze acc with/without V_k* at L16 + CI |

Each caption: run id · S3 path · SHA · pinned bucket · DISCOVERY/CONFIRMATORY tag. PNG (review) + PDF (paper),
colourblind-safe, `bbox_inches="tight"`.

---

## §11 Pre-registered prediction grid (fill before unblinding)

| Cell | H_lowrank predicts | H_distributed predicts | Observed (confirmation) | Verdict |
|------|--------------------|------------------------|-------------------------|---------|
| minimal k* (discovery RF ≥ τ) | ≤ 8 (small) | > 8 / none | _____ | _____ |
| confirmation RF(k*) CI-lower vs τ=0.50 | > 0.50 | ≤ 0.50 | _____ | _____ |
| RF(k*) − random_RF(k*) vs δ_rand=0.20 | > 0.20 | ≤ 0.20 | _____ | _____ |
| RF(k) dose-response | monotone, saturates small-k | flat until large k / ≈ random | _____ | _____ |
| SV spectrum (top-k energy) | steep (few dominant) | flat (distributed) | _____ | _____ |
| shuffle-subspace ablation (CHARACTERIZATION, not a hypothesis gate) | generic shift ⟹ ≈ real; item-specific ⟹ ≪ real | (same — orthogonal to low-rank vs distributed) | _____ | generic / item-specific |
| energy-matched ablation (CHARACTERIZATION) | ≪ real (difference-specific) OR ≈ real (the dominant deleted direction — even more deployable) | (same — orthogonal) | _____ | difference-specific / dominant-direction |
| RF(k) monotone-to-k* (DISCOVERY descriptor; S1) | monotone-rising, saturates at small k | flat until large k / non-monotone | _____ | monotone? |
| cloze under V_k* (frozen: cloze_acc_ablated ≥ floor − 0.05) | content retained (no collapse) | (n/a) | _____ | retained? |

---

## §12 Compute budget + references
- **Compute:** one residual harvest at L16 (both models, discovery) + a k-grid (7 points) × (real + 5 random +
  5 shuffle) `mmlu_blankimg` evals on discovery, then a single confirmation eval at k* + the random null +
  cloze. Single-GPU (`g6e.8xlarge` L40S; `p5.4xlarge` H100 fallback). Far cheaper than LATLOC (no per-layer ×
  per-item bucketed sweep). GPU-h only (no engineering-time estimates). Curiosity-slice already affordable.
- **References (claim-level):** LATLOC `2026-06-28_latent_locus_result.md` (the mid-stack locus, corrupt-patch
  saturation, weight-restore null — the motivation; numbers recomputed, not quoted). Infra:
  `infra/pg/latloc.py`, `infra/aws_pg/jobs/latloc_cell.py` (`_capture`/`_chunks`/`assert_generation_layers`),
  `infra/pg/diff_harvest.py` (`build_before_after`, `attn_impl`), `infra/pg/text_eval.py`
  (`mmlu_blankimg`/`mmlu_cloze`), `infra/pg/w16_probes.py` (`is_grid_subset`/`is_confirmation`),
  `infra/pg/lm_patching.py` (the hook pattern AblateHook extends).

---

## §13 Reuse ledger (NEW vs REUSED) + weight-free dry-run

**REUSED (verified against the tree 2026-06-29):**
- `build_before_after(attn_impl="eager")` (`diff_harvest.py`).
- `assert_generation_layers` + `_capture` + `_chunks` (`latloc_cell.py`).
- `mmlu_blankimg` / `mmlu_cloze` (`text_eval.py`).
- `rf` / `rf_from_items` (`latloc.py`); `bootstrap_rf` (single-RF item bootstrap) is NEW in `latablate.py`.
- `is_grid_subset` / `is_confirmation` (`w16_probes.py`).
- `lm_patching` forward-hook pattern (`output[0]` read/replace) — extended, not modified.

**NEW (BUILT + weight-free dry-run green; torch gate on CPU pg):**
- **`AblateHook`** (`latablate_cell.py`) — post-`forward_hook` at one decoder layer projecting span(V) out of the
  OUTPUT residual `output[0]`: `h ← h − (h @ V) @ Vᵀ` for frozen orthonormal `V` (d×k), **computed in fp32 then
  cast to bf16** (audit B2 — direction-dependent bf16 cancellation on massive-activation dims), shape-checked,
  RAISES on mismatch; never `try/except`-swallows. The projection ALGEBRA matches
  `infra/aws_pg/jobs/invariant_core_func.py:_InputProject` / `infra/aws_pg/jobs/conserved_core.py:_InputProjectSided`
  (verified 2026-06-29), but those are `forward_PRE_hook`s on q/k-proj INPUT (different locus); no OUTPUT-residual
  projection hook exists (grepped `lm_patching`/`head_patching`/`*_cell`).
- **`infra/pg/latablate.py`** (pure core) — `estimate_disabling_subspace` (UNcentered top-k SVD of
  deleted−intact), `project_out`, `random_subspace` / `shuffle_subspace` / `energy_subspace` (the three nulls),
  `mean_difference_direction`, `singular_spectrum`, `bootstrap_rf`, `minimal_k`, `is_monotone_nondecreasing`,
  `SyntheticAblateStack` + `dry_run`. Single source of truth for the frozen thresholds.
- **`infra/aws_pg/jobs/latablate_cell.py`** — k-sweep driver (real + random(5) + shuffle(5) + energy nulls),
  RF(k), bank; **discovery banks `V_full.npy` to S3, confirmation LOADS it** (`--frozen-v-prefix`, audit B1);
  `harvest_pair` (last-token L16, both models, row-aligned); `dry_run_torch` (real AblateHook gate).
- **Complete-sweep figure** (F1, all components incl. energy null) + SV-spectrum (F2) + headline (F3) + cloze (F4).

**Weight-free dry-run (no model/GPU; before freeze):**
1. **Projector algebra:** for synthetic intact `H_i` and deleted `H_d = H_i + Δ` (Δ in a known rank-r subspace
   `U`), the top-k SVD of (H_d − H_i) recovers `U` for k ≥ r; projecting span(U) out of `H_d` equals projecting
   it out of `H_i` (`‖(H_d − UUᵀH_d) − (H_i − UUᵀH_i)‖ ≈ 0` — Δ removed; NOT `proj(H_d) ≈ H_i`, since the
   projector also removes intact's in-span component); orthonormality of V asserted; shape-mismatch RAISES; the
   projection is idempotent (`P² = P`) and never zeros the whole residual; an under-rank k<r leaves part of Δ.
2. **RF separation on a planted synthetic:** where Δ is a rank-1 GENERIC shift that disables a linear readout
   (the disabling axis orthogonal to the answer signal), RF(k) jumps to ≈1 at k=1 for the real direction and
   stays ≈0 for a random direction — calibrating that the design separates H_lowrank from H_distributed; a
   distributed (entangled) Δ gives no clean small-k recovery (real ≲ τ ≈ random).
3. **Nulls:** the RANDOM-direction null does NOT remove Δ (RF ≈ 0 — the artifact gate). The SHUFFLE null DOES
   recover on a generic constant shift (RF ≈ real), confirming it is a generic-vs-item-specific characterization,
   not an artifact gate (§1.4, §5). Both null generators return orthonormal (d,k) subspaces.
4. **RF math** (`rf`) returns 0 at floor, 1 at intact; the item-level `bootstrap_rf` CI brackets the point.

**(All four passed — run `python -m infra.pg.latablate`; the torch `AblateHook` dry-run is
`python -m infra.aws_pg.jobs.latablate_cell --dry-run` on a CPU `pg --no-weights` instance.)**

---

## Definition of done (self-check)
Decision named with distinct next actions (§1.2); hypotheses make OPPOSITE predictions on ONE readout — RF(k)
real vs random (§1.4–1.5); the boring H_artifact named and closed by the RANDOM-direction null (§5; shuffle is a
characterization, not the artifact gate — §13 dry-run); simple
MDE named (the k-sweep ablation, §3) with NEW glue honestly tagged (§2, §13); pre-mortem folded (§8); estimand
5 attrs + CI (§2); falsification table (§1.5); ALL thresholds numeric and frozen — τ_restore=0.50, K_small=8,
δ_rand=0.20, k-grid, seeds (§6); discovery/confirmation split explicit, V_k & k* frozen on discovery (§4, §6);
outcome-blind grid (§11); each claim has its null (random + shuffle) + ceiling (§5); full-manifest seal + sealed
confirmation (§4); no baked baselines — floor/intact/recoverable-ceiling recomputed @ SHA (§0, §5); novelty/
practical framing honest (a low-rank fix clears the practical leg; a null keeps it open, §1.2); causal claim
gated by the monotone dose-response + matched-random null (#7; §5, §7); code surface verified, AblateHook NEW,
reuse ledger line-verified (§2, §13); **weight-free dry-run proves the projector algebra before freeze (§13)**;
**the COMPLETE k-sweep visualization is a first-class mandated figure (§10 F1, `feedback_complete_sweep_visualization`)**;
own worktree + preflight-first runbook (§9); figures tied to number+CI+null, DISCOVERY/CONFIRMATORY tagged
(§10); generation firewall Gemma-2-only (§0); recompute-don't-snapshot (§0).
