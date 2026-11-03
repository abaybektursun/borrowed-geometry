# REALIZEDNULL — pre-registration (frozen at `realizednull-freeze-v1.0`)

Does a random same-rank subspace matched on the realized query perturbation E‖W_q P h‖² cost as much
wikitext NLL to delete as the GUTENBERG band, and does the band's advantage over its energy-matched
twin survive mean-ablation? This document fixes the measurement, the arms, the thresholds and the
runbook before any data exists.

---

## 0. Status and provenance

| field | value |
|---|---|
| status | **Frozen** at tag `realizednull-freeze-v1.0`, commit `0f0384c8210afa56bae8c3eaf2d0063bfdb4869a`, 2026-11-02T01:37:28Z, made by the user. Later changes are dated amendments in §0.4 only. |
| freeze tag / SHA / UTC | `realizednull-freeze-v1.0` / `0f0384c8210afa56bae8c3eaf2d0063bfdb4869a` / 2026-11-02T01:37:28Z |
| code tag | `realizednull-code-v1.0`, set by the executor at the commit that launches run R2 (§9.4) |
| written | 2026-11-01, on `main` at `f818d849`; nothing outside this folder was modified |
| method | `~/.claude/skills/research-spec/SKILL.md` Phase 0 and Phase 1; repo `CLAUDE.md` |
| parents | `research-evaluation-fable/salvage_2026-11-01/README.md` §2, §8, §10; `research-evaluation-fable/salvage_2026-11-01/round2_adversarial.md` Target 1; `studies/lineage/paligemma1-pi0/research/2026-08-19_gutenberg_program_spec.md`, `…_gutenberg_result.md`, `…_gutenberg_journal.md`; `papers/highenergy-lowgain/DRAFT.md` §6 and Appendix D; `studies/lineage/paligemma1-pi0/research/2026-07-09_regrain_result.md:89` |
| GPU report | `gpu_selection_2026-11-01.md` in this folder, copied unchanged; source of every dollar figure |
| amendments | 2026-11-01, pre-freeze: the critic's AMEND (12 findings, `realizednull_critic.md` in the coordinator's scratchpad) applied with the coordinator's six decisions; list by finding in §0.4 |
| live files (created by the executor) | `JOURNAL.md` (from the first launch), `HANDOFF.md`, `CLAIMS.md` (claims record, IDs R1…), `results/`, `RESULT.md` (after the critic) — all in this folder |

Every baseline number below is read from a banked JSON with its key path. Paths under `research/` are
relative to `studies/lineage/paligemma1-pi0/research/`.

### 0.1 Corrections to the brief, from the artifacts

1. **Window length.** GB-1 scored 98 windows of 512 tokens, not 2048-token windows
   (`infra/aws_pg/jobs/gutenberg_gb1.py:64-65`; `research/gutenberg_gb1_verdict.json → gates.corpus` =
   `"wikitext-103-raw-v1:test@b08601e04326c79dfdd32d625aee71d232d685c3 98x512 (prepare_corpus recipe)"`).
   2048 is gemma-2b's hidden width (`gutenberg_gb1.py:35`, `N_IN = 2048`). The coordinator confirmed this
   correction on 2026-11-01.
2. **Direction of the GB-1 contrast.** The band is 2.902× *cheaper* to delete than its energy-matched twin,
   not 2.9× costlier. `research/gutenberg_gb1_verdict.json → sites.q.dnll.core32[0]` = 0.15221 nats/token,
   `→ sites.q.dnll.energymatched32[0]` = 0.44175, `→ sites.q.E_over_C[0]` = 2.9023 (twin cost / band cost).
   Against the Haar null the band is 23.1× costlier (`→ sites.q.dnll.haar32[0]` = 0.006578; 0.15221/0.006578
   = 23.14). This spec is written for the artifact's direction: the residual question is whether the band
   stays *cheaper* than a twin matched on realized perturbation.
3. **Reader gain values.** 0.897 and 2.003 are absolute weight-only gains ‖W_q U‖²_F/k, not fractions of Haar
   gain. The Haar gain is 1.253 (`research/gutenberg_gb2c_o1twin.json → gain_medians_q_proj.{core32,
   energymatched32, haar32}` = 0.8974, 2.0027, 1.2529). As fractions of Haar: band 0.716, twin 1.598.
   The ratio twin/band is 2.2317 (`→ gain_ratio_energymatched_over_core`), and ln 2.2317 / ln 2.9023 = 0.753
   of the log cost gap. This gain uses weights only; no activation statistic enters it
   (`→ estimand`). The realized perturbation in this study uses both.
4. **Second family.** Qwen2.5-14B is not in the weight cache (`infra/pg/matrix_repo_facts.json → _meta.bucket_dirs`
   has no `models--Qwen--Qwen2.5-14B`; listed 2026-09-04). GB-3 ran on vast.ai in the image
   `shackleton:v1-14b` (`infra/vast/manifests/gb3_am1b_harden.json`), not through `pg`. The 14B replication is
   therefore a conditional second session with its own staging (§3.8, §9.6, §12). The PaliGemma verdict
   stands alone if that session is not run.

### 0.2 Already-done audit — every prior measurement on these cells

| measurement | object, site | result (artifact key) | file |
|---|---|---|---|
| FUNC (2026-06) | O1 core, q+k inputs, wikitext-2 blank-image ppl, Haar null | +49.138 / +2.063 / +1.106 ppl at k=128 (as re-derived in the GUTENBERG journal, GB-B) | `research/2026-06-18_invariant_core_func_result.md`; S3 `results/invcore_func/out/invariant_core_func.json` |
| AM-1 / AM-1b (2026-08) | O3 (Qwen2.5-14B census core), q input | E/C 4.965 (`amundsen_am1_verdict.json → E_over_C.ratio`), S/C 5.029 (`amundsen_am1b_verdict.json → S_over_C.ratio`), both in Δppl; AM-1's `verdict` is `VOID-INSTRUMENT` (a planted clause) | `research/amundsen_am1_verdict.json`, `research/amundsen_am1b_verdict.json` |
| GB-1 (2026-08-19) | O1, q input, 98×512 wikitext-103, zero-ablation | `INVERSION-HOLDS`; E/C 2.902 [2.738, 3.084]; band cheaper in 98/98 windows | `research/gutenberg_gb1_verdict.json`, `research/gutenberg_gb1_arm_shares.json`, `research/gutenberg_gb1_act_gate.json`; S3 `results/gutenberg_gb1_v2/out/{gb1_window_nll.json, gb1_banks.npz}` |
| GB-1 qk rider | O1, q+k inputs | E/C 2.025 (`sites.qk.E_over_C[0]`) | same |
| GB-2 / GB-2b / GB-2c | weight-only reader gain, O1/O2/O3 | `MECHANISM-DIRECTIONAL` on O1: gain ratio 2.232 vs cost ratio 2.902 | `research/gutenberg_gb2_reader_gain.json`, `…_v3.json`, `research/gutenberg_gb2b_o1gain.json`, `research/gutenberg_gb2c_o1twin.json` |
| GB-3 (vast) | O3, q input, fresh draws s3–s5 | `AM1B-CONFIRMED`; S/C 5.172 [4.382, 6.068]; E/C 5.516 | `research/gutenberg_gb3_verdict.json`; S3 `results/gutenberg_gb3_am1b_harden/cells/gb3_full/` |
| GB-4 | two-factor surface, O3 | `CURVE` via the auto-CURVE branch; forward-registered repair: pre-exclude any arm whose cost interval includes 0 | `research/gutenberg_gb4_surface.json`; DRAFT App. D |
| GB-5 | per-coordinate gain vs energy, O2 | ρ(gain, energy) −0.396; band leverage coordinates overlap position-0 energy coordinates 15/32 | `research/gutenberg_gb5_rmsnorm.json` |
| REGRAIN R1 (2026-07-09) | energy-matched random span at rank 512 | RF 0.0000, Δppl +18,578.6: the energy-matched null saturated | `research/2026-07-09_regrain_result.md:84-112` |
| STAGEDIFF i2 | Molmo2 H5 hop, matched null | erases, does not invert (as-run 0.176 vs matched 0.176–0.206) | `studies/stagediff/results/verdict/verdict.json → review.i2_matched.H5` |
| salvage round 2 | per-draw ratios recomputed from `sites.q.ppl` | EM/band 2.98, 2.16, 3.57; spec/band 2.92, 1.77, 2.62 | `round2_adversarial.md` row c3 |
| HUMBOLDT leverage | band leverage-max 0.891 vs Haar 0.033 (as quoted by the salvage README; not re-read here) | — | `research/2026-08-09_humboldt_result.md:40` |

Nothing in this audit measures a twin matched on realized perturbation, mean-ablation of any arm, centered
or text-position shares, or the top-1 eigenvector weight of any arm. Those are this run's new numbers.

### 0.3 Objects, defined once

- **PG1.** `google/paligemma-3b-pt-224` at revision `35e4f46485b4d07967e7e9935bc3786aad50687c`
  (`research/gutenberg_gb1_verdict.json → provenance.base_sha`). Its language model is gemma-2b: 18 decoder
  layers, hidden width 2048, 8 query heads × 256 = 2048 query dimensions, no q_proj bias.
- **h.** The input of `self_attn.q_proj` at a decoder layer: the residual stream after `input_layernorm`,
  one vector in R^2048 per position.
- **W_q.** The q_proj weight at that layer, shape (2048 out, 2048 in).
- **U, P.** An orthonormal basis U ∈ R^{2048×32} of a k = 32 subspace, and its projector P = U Uᵀ.
- **The band (core32).** O1, the 24-fine-tune invariant core: per layer, the bottom-32 eigenspace of the
  q_proj consensus Gram of 24 fine-tunes of PG1, banked as `a1_banks.npz → core/32/L`
  (S3 `results/copernicus_a1_banks/out/a1_banks.npz`, manifest sha256 `ca2aa04b…`, per-bank sha256 asserted).
- **Zero-ablation of U.** At every layer, replace h by h − P h before q_proj.
- **Mean-ablation of U.** At every layer, replace h by h − P (h − μ_c), where μ_c is the mean of h over
  position class c on the construction windows (§2.3).
- **T.** The scored text positions of a window: `pos … pos+n_text−2`, whose logits are scored (§2.1).
- **Input energy share** e(U) = Σ_t ‖Uᵀ h_t‖² / Σ_t ‖h_t‖² (uncentered; GB-1's convention, all positions).
- **Realized query perturbation** of U at a position: δq = W_q P h. RoPE is applied after q_proj and is a
  rotation per position, so ‖RoPE(δq)‖ = ‖δq‖.
- **Realized perturbation** at layer L on a position set S: N_L(U) = Σ_{t∈S} ‖W_q^L P_L h_t‖², in squared
  query-vector units, on clean (unablated) activations. **Summed realized perturbation** N(U) = Σ_L N_L(U).
  **Realized share** ρ_L(U) = N_L(U) / Σ_{t∈S} ‖W_q^L h_t‖² (descriptive).
- **Text input energy** E_L(U) = Σ_{t∈T} ‖U_Lᵀ h_t‖², summed E(U) = Σ_L E_L(U): N with W_q replaced by the
  identity.
- **Haar null.** U drawn uniformly (QR of a Gaussian 2048×32 matrix).
- **Energy-matched twin (EM).** GB-1's construction: per layer, a Haar 32-frame inside the span of the top-m
  eigenvectors of the all-position activation Gram, m and the frame chosen so e(U) matches the band's at that
  layer (`infra/pg/conserved_core_probes.py:237`).
- **Spectrum-matched twin (spec).** QR(V (A ∘ S)) with A = Vᵀ U_band and S a random sign matrix: the band's
  per-eigendirection weight profile with random signs (`gutenberg_gb1.py:247-250`).
- **Realized-matched twin (RT).** New. Per layer, a Haar 32-frame inside the span of the top-m or bottom-m
  eigenvectors of the same all-position Gram. Frames are drawn so that N(U) on T matches the band's within 0.5%,
  and every layer that carries at least 1% of the band's N matches within 5%; lighter layers are free (§2.2).
- **Text-energy-matched twin (EM_T).** New. The same family and the same matching scheme as RT, with W_q
  replaced by the identity, so E(U) matches the band's. RT and EM_T differ in the matched quantity and in what
  it moves: the chosen m*_L per layer and which layers count as heavy, since each quantity has its own band
  profile.
- **Top-energy positive control (topenergy32).** The 32 coordinates with the largest activation energy at
  each layer, as an axis-aligned basis (`gutenberg_gb1.py:226-232`).

### 0.4 Amendments, 2026-11-01 (pre-freeze, by critic finding)

Source: the critic's AMEND report (12 findings) and the coordinator's six decisions, applied in place while
the spec is DRAFT.

- **F1 (power).** D = 40 draws for EM zero, EM mean, RT and the new EM_T; top-up to 60 when the D-window spread
  exceeds 0.22. Bonferroni replaced by fixed-sequence testing at α = 0.05 per step (t_{0.975, D−1}; 2.023 at
  D = 40), with the validity argument in §7. Power table recomputed (§3.2). Power figures and
  `h2_reachable_at_1.30` written into `thresholds.json` (§6.2); registered `UNDERPOWERED-*`, `T-UNDERPOWERED`
  and `LOW-POWER` (§6.4). §6.3's room-to-fire sentence corrected.
- **F2 (θ_M).** Gate G-MDENOM and the per-draw difference rule Δ_M when the band's mean-ablation cost interval
  contains 0 or lies below Haar_mean. Every step-M outcome other than `H0-MEAN` is a note; θ_R is always read.
- **F3 (mask and preflight forks).** K1 runs directly after `none`; P1-smoke compares per-window NLL with
  `gb1_window_nll.json`; R3's G-PRE1 is against R2's own `none_causal`; G-PRE2–4 tolerance scales with each
  arm's ΔNLL (explicit bands); a G-PRE2–4 miss with G-PRE1 passing is `RUN-DOES-NOT-COUNT` naming the arm.
- **F4 (labels and gates).** One label scheme used identically in §1.1, §3.8, §6.1 and §6.4:
  `<STAT>-DOES-NOT-COUNT` for an instrument failure, `INCONCLUSIVE-*` for a straddle, `UNDERPOWERED-*` for a
  straddle at low power. G-BRACKET flags never drop a draw; a family failure has its own line. G-EMATCH replaces
  GB-1's raising 10% assert. G-READOUT maps a missing readout-validity number to a label.
- **F5 (RT construction).** Constructions right after G-PRE1; a 64-point grid scan over m replaces bisection;
  the summed realized perturbation is matched within 0.5%, heavy layers (≥ 1% of N*) within 5%, light layers
  free; G-REACH (no raise; follow-up F-REACH); G-PIVOT caps φ-pivot draws at 25%; signature fixed; t_con in the
  R2 budget and §12.
- **F6 (confound).** §3.3 lists the three differences between EM and RT; m*, family and pivot banked per draw
  and layer; EM_T added as the fourth fixed-sequence step (θ_T); RT_zt X-rows; a scope sentence in §1.2.
- **F7 (rules that could not fail).** G-RULE replaced by G-H1POS (itself dropped in RC5); δ_floor dropped (δ = δ0); G-MEANPOS absolute
  floor 0.1 nats/token; G-DOSE ratio ceiling 16.
- **F8 (mask).** The AMI's transformers 5.9.0 cited from the repo; forced `prefixlm` mask; image-internal
  probe; R3 runs whenever the native mode is not `causal`.
- **F9 (host RAM).** Host OOM at load relaunches the same step on `g6.2xlarge` automatically.
- **F10 (sealing and order).** Samples opened before preflight numbers are recorded; G-ID1/3 split by window
  range; the thresholds hash committed in `JOURNAL.md`; G-NOLEAK.
- **F11 (literature).** The novelty sentence names arXiv 2605.16600; arXiv 2605.00333 v2 read (§5.4, App. F.4)
  and characterized from that read; the ACDC claim restricted to its §2.3.
- **F12 (numbers and wording).** 14B EM gain 2.8147 and residual 1.080; δ0 kept at 1.1404 with its reason and
  the geometric alternative 1.1285 stated; §3.7 aggregates N summed over layers; `gpu_ram>=48` attributed to
  the manifest; N1 signatures and percentile bootstrap stated.
- **Consequences.** The session-2 manifest's `max_billed_h` rises from 3 to 4; §12 recomputed for D = 40.

**Re-check amendments, 2026-11-01 (pre-freeze).** The critic's re-check closed 7 of the 12 findings and
listed residual items, here RC1–RC12 (the critic's R1–R12, renamed so they are not confused with runs R1–R5).
Applied with the coordinator's decisions:

- **RC1 (image-block probe).** Redefined at the hook level in the space the ablation acts in: a perturbation at
  layer 0's k_proj and v_proj inputs at image positions 200–255, read as the relative Frobenius change of the
  layer-0 attention output at positions 0–199 (≥ 1e-3 bidirectional, ≤ 1e-6 causal, between
  `MASK-DOES-NOT-COUNT`), with r_self ≥ 1e-3 as the positive control. A G-MASK failure never stops the study:
  R3 becomes the headline run. (The coordinator's wording put the perturbation at the q_proj input; §2.4 says
  why a q-side perturbation cannot reach another position's output.)
- **RC2 (construction end states).** A heavy layer still outside 5%, or a φ pivot that cannot bracket, discards
  the attempt; up to three redraws with fresh seeds per draw index; gate G-EXHAUST at 25%. No raise, no loop.
- **RC3 (forced mask rejected).** First version: the job caught the library's error and stamped it. Replaced by
  RC13 (no catch; crash, recognise, relaunch).
- **RC4 (G-DOSE).** Each 2× step oriented higher dose over lower, in [1.41, 4]; fewer than two reachable dose
  families gave the note `DOSE-DOES-NOT-COUNT` (revised in RC15).
- **RC5 (G-H1POS).** Dropped, together with its fraction and its stamp; the straddle label reads
  `p_control_rule_at_1` alone.
- **RC6 (G-BRACKET for step M).** Mean-ablation references (Haar_mean, topsigma32_mean); only the ceiling applies
  when G-MDENOM fires.
- **RC7 (Δ_M margin).** ε_M = max(0.002, 2 × the identity pairs' |ΔNLL| on D); `H0-MEAN` iff hi(I_Δ) ≤ ε_M.
- **RC8 (EM_T).** New note `T-CHEAPER` and grid rows; `T-POSITIONS` renamed `T-POSITIONS-OR-SCHEME`; the two
  overclaims corrected (RT and EM_T also differ in m* and the heavy-layer set; EM vs EM_T differ in position
  set and scheme).
- **RC9 (host-OOM recognition).** `events.jsonl` markers `model_load` / `model_loaded` and the start-plus-budget
  time separate an OOM from the budget timeout, both exit 137.
- **RC10 (precedence and mapping).** §1.1 precedence sentence; `SEAL-BROKEN` and `MASK-UNKNOWN` rows; G-NOLEAK
  defined as a script check on window ranges; R3's trigger is the decision run's mode.
- **RC11 (seeds).** `reach_grid` moved to 190_000 + L; all construction seed ranges written out (§3.2).
- **RC12 (ceiling).** Ceilings at the top of every range (session 1: 8.8 GPU-h, $7.1–8.6; 9.1 GPU-h after
  RC13 adds a possible smoke relaunch); planned figures stated as midpoints; samples kept in memory, so no
  extra forwards.

**Final re-check amendments, 2026-11-01 (pre-freeze).** The last re-check closed 8 items and left 4 partial:

- **RC13 (forced mask, no catch).** The error handler around the forced-mask forward is removed; nothing in the job catches an error. The forced-mask
  self-test is its own first step of the smoke, one window per forced mode, between the markers
  `forced_mask_selftest` and `forced_mask_selftest_done`. A rejected 4-D mask crashes the job with its
  traceback in `job.log`. The runbook recognises the crash from the markers, copies the traceback into
  `JOURNAL.md`, and relaunches the smoke with `--forced-masks off`, the same shape as the host-OOM rule.
  `MASK-UNKNOWN` now covers every case where a required forced-causal run cannot exist (§2.4, cases a–d),
  including a non-causal mode with forced masks unavailable and a G-MASK failure whose forced-causal mode fails
  its own self-test. §2.4 adds the out-of-place condition for the probe hooks.
- **RC14 (φ pivot).** No frame above **or** no frame below ends the attempt with `matched = False`; the
  bisection is capped at 60 halvings, then `matched = False`; both feed the redraws and G-EXHAUST.
- **RC15 (G-DOSE).** With one reachable dose family its one computable step is checked against [1.41, 4];
  only zero computable steps give the note `DOSE-DOES-NOT-COUNT`.
- **RC16 (Δ_M rule everywhere).** §1.2, §7 and grid row 2 now state `H0-MEAN` iff hi(I_Δ) ≤ ε_M with
  ε_M = max(0.002, 2·|c_D(ident_mean)|, 2·|c_D(band_dup) − c_D(band)|); §7 notes ε_M is 0.002 nats/token in
  practice when both identity pairs read zero.

**Phase 2 amendments, 2026-11-01 (post-freeze, S1a).** §9.2 checked against the tree at the tag
`realizednull-freeze-v1.0` (`0f0384c8`). Between `f818d849`, where §9.2 was verified, and the tag, 166 files under
`infra/` and `scripts/` changed. Of the files §9.2 cites, only `infra/vast/controller.py` changed. Every other REUSED
file:line holds as described. Nothing here changes §1 or §6.

- **P1 (session-2 line numbers).** `infra/vast/controller.py` changed after `f818d849` (commits `56b7efa01`,
  `90563e76e`, `1bb2712ef`, `33851a231`, all inside the tag). §9.2's row "session 2: rent gate and shipping" cites
  `controller.py:39-41, 145-180, 296-302`, and §3.8 cites `:145-180`. At the tag, `BASE_QUERY` is still at 39-41.
  `ship()` is at 180-220, with `configs` and `scripts` added to the archive at 208 and `git archive … HEAD infra` at
  215-217. The preflight-stamp `BLOCKED` assert is at 196-198, and the `plan`/`rent` CLI parsers are at 337-338.
  Lines 296-302 now fall inside `cmd_respawn`. The behaviour cited is unchanged; N7 and N8 use the new line numbers.
- **P2 (the trailing-token trim catches an error).** §9.2 lists "window units and the trailing-token trim,
  `gutenberg_gb1.py:110-127`" as REUSED, imported or copied unchanged. Lines 117-120 catch the `AssertionError` that
  `_locate_text_block` raises. Copied unchanged, that catch would put error handling into N3, against RC13 ("nothing in
  the job catches an error"). N3 keeps GB-1's result without the catch:
  1. Search for the token block with a search that reports a missing block instead of raising.
  2. If the block is missing, drop the window's final token once and locate the block again. This second locate must
     succeed, and it raises if it does not.
  3. Count the trims.

  Same windows, same trim count (GB-1 trimmed 0, `gates.n_windows_trimmed`).
- **P3 (N1 signatures as built).** All changes add to the §9.2 table. No argument order changes.
  - `reach_grid(Mp, Sp, k=32, n_grid=64, n_probe=16, *, seed)`: `seed` is keyword-only, because Python cannot put
    a required positional after defaulted ones. §2.2 already passes it as `seed=`.
  - `realized_matched_subspace(…, grids=None)`: takes optional precomputed per-layer `reach_grid` results.
    `None` computes them with seed 190_000 + L, so the result is identical. Passing them skips repeating the
    18-layer scan on every attempt. The function also returns `fail_reason`.
  - `construct_draw`: `seconds` is the total over the attempts of one draw index, so t_con includes redraws.
  - `decision_interval` also returns `n_boot` and `D`.
  - `power_figures` also returns `t` and `smallest_theta_pi_clause` (§3.2's last column).
  - `pseudo_band_calibration` also returns `beyond_draws` and `D`.
  - Every `gates` entry also carries `gating`. It is False for records the verdict does not stop on: G-MASK,
    per-draw exclusions, exploratory families, and G-PRE2–4 in R3. G-MDENOM carries `fires`, G-DOSE carries
    `n_steps`, and G-MASK carries `r3_required` and `mask_unknown`.
  - `thresholds_from_controls` also returns `families`, `power_by_family`, `theta_gb1`, `theta_h2` and `topup`.

  §9.2 says every N1 function raises on non-finite input. §6.1 registers a NaN `topenergy32` cost as a failing input
  of G-POS, and its rule needs `topsigma32_mean` finite too. So `gates()` reads those two costs as given: a NaN or inf
  fails the gate with its label. Every other input is checked finite.

**Phase 2 amendments, 2026-11-01 (post-freeze, S1c).** Code decisions before data. §1 and §6 are unchanged.

- **P4 (N1's resolutions of spec silence, as built in `infra/pg/realizednull_core.py` and tested in N2).** Each is a
  code decision before data; §1 and §6 unchanged.
  1. §2.2: a light layer with no bracketing grid point draws at the grid point whose median is closest to its target.
  2. §2.2: the heaviest layer's residual target is N* − Σ_{L≠hl} N_L (the text's N*_L − (ΣN − N*) with the sums over
     the other layers).
  3. §2.2: each grid neighbour gets max_resample draws, tried in the order −1, +1, −2, +2 grid steps.
  4. §2.2: a closing round draws up to max_resample frames and keeps the first within 0.002·N* of its goal that also
     keeps the layer within 5%; own-target redraws use the same tolerance; a round with no candidate layer ends closing.
  5. §2.2: φ-pivot candidates are every frame drawn at the heaviest layer in the attempt, the closest above and below
     the residual target, regenerated from the saved generator state.
  6. §2.2: acceptance re-checks every heavy layer at 5% after the pivot (§0.3's definition).
  7. §2.2: `construct_draw` retries an unreachable target too; the grid is seed-independent, so it ends exhausted with
     `reachable = False`.
  8. §2.4: a BIDIRECTIONAL text label maps to `bidir` whatever the image label says.
  9. §6.1 G-MDENOM: "lies below" means the whole 95% interval is below max_s c_D(`haar_mean_s`).
  10. §6.1 G-BRACKET: the share is taken over valid draws, the reference interval is open, and exactly 10% passes.
  11. §6.1 G-DOSE: a dose family counts when it passes G-REACH, G-PIVOT and G-EXHAUST and has a valid draw; the
      geometric means are over valid draws.
  12. §6.1 G-BOOT:M: when G-MDENOM fires, θ_M is not formed and the gate is recorded as a pass with value None (Δ_M
      is a t-interval).
  13. §6.4: `MASK-UNKNOWN` is added after the run gates; `SEAL-BROKEN` is added on every return.
- **P5 (G-PSEUDO's registered failing input).** At the registered D = 40 the failing input is the contaminated sample
  (a tight core and 15% of draws at ±1 in log cost, f_H2 = 0.15). Cauchy log-costs fail the gate only at D ≤ 10
  (f_H2 = 0.20 at D = 10; 0.05 at D = 40, mean 0.049 over 60 seeds) and are kept as the D = 10 example
  (`test_pseudo_heavy_tails`). The §6.1 text is unchanged.
- **P6 (N5's resolutions of spec silence, as built in `scripts/realizednull_analyze.py`).** Each is a code decision
  before data; §1 and §6 unchanged.
  1. Input: N5 reads N3's `metrics.json → job_metrics` and adds `run` (R2, or R3 with `--r2-run-dir`, whose G-PRE1
     reference is R2's `none_causal` ppl on 0–97; R5 is read as R2). It refuses the smoke, a stopped job and a top-up
     directory given alone, and checks every per-arm summary in `metrics.json → arms` against the per-window NLL.
  2. G-BOOT at unblind reads the decision intervals on F (the intervals the verdict reads); at discovery it reads D's,
     recorded in `discovery.json`.
  3. G-ID1/3: a failure on windows 0–97 at discovery stands at unblind (its record replaces the F record).
  4. A gate input that cannot be formed because a family has fewer than 2 counted draws (G-BOOT) or fewer than 3
     (f_H2) enters at its passing value (0 degenerate replicates; f_H2 = 0.0) and is recorded as not formed; G-DRAWS
     fails in every such case, so no label rests on it.
  5. x_rt is left empty when a counted RT draw's F cost is not positive (no draw is dropped by cost); G-BOOT:R fails
     first in that case.
  6. Top-up pooling (§6.5, `--topup-run-dir`, repeatable): each top-up's draws for its `topup_families` (`em` and
     `em_mean` together) are appended at its `slot_offset` in the per-window Y, each arm against its own run's `none`,
     and in `job_metrics`; the decision run keeps its preflight arms, positive controls and readout-validity numbers.
     **Changed in S1e (2026-11-01), before any run:** a pooled draw's ratio is taken against its own run's comparator
     (`band`, or `band_mean` for `em_mean`) on the same windows, as §6.5 states. N1's decision interval takes one
     comparator, so a pooled draw enters it scaled by c(decision run's comparator) / c(own comparator); θ and the
     log-t interval then use the within-run ratios, and only the percentile bootstrap resamples the decision run's
     comparator. x_rt, Δ_M and the cost tables still use costs. G-CROSSJOB still compares the two runs' band costs
     on D; a top-up beyond 0.005 in ln is not pooled; with several top-ups the largest |ln ratio| enters G-CROSSJOB.
  7. G-NOLEAK's script reads `job.log` copied beside `out/`; its statistic keys are every key of `metrics.json → arms`
     and every non-bookkeeping key of `progress.json`; any key, `window`, `windows` or `index` field outside `sealed/`
     reaching window 98 is a leak.
  8. The GB-2c rule with realized perturbation (§3.7) pools N(EM)/N(band) by the median over counted EM draws, as
     GB-2c pooled gain.
  9. The §7 exploratory table compares every other arm with `band` (zero-ablation band), mean and text-only rows
     included; draw families are compared with their own operation's band in the family tables.
  10. `registry.json` labels numbers DISCOVERY, CONFIRMATORY or EXPLORATORY: §10.4 names two, and an F-window number
      of a non-confirmatory arm is neither.

**Phase 2 amendments, 2026-11-01 (post-freeze, S2; UTC 2026-11-02, before R2 is launched).** §1 and §6 unchanged.

- **P7 (construction and discovery windows).** C = windows 0–63 (`--n-construct 64`) and D = windows 64–97
  (34 windows), replacing §4.2's C = 0–31 and D = 32–97. Decided by the coordinator from the Phase-2 G-GEN
  calibration `results/pg1_gencal_a1/gencal.json` (`--gram-only`: Grams only, no ablation cost, no window ≥ 98).
  With the frozen 32 construction windows, 9 of 40 rt draws and 2 of 40 emt draws pass G-GEN on windows 32–97,
  so G-DRAWS:R and G-DRAWS:T (≥ 32 of 40) would fail on construction overfit alone. With 64 construction windows,
  39 of 40 rt draws and 39 of 40 emt draws pass G-GEN on windows 64–97. No ablation cost on any window ≥ 6 has
  been read in this study.
  1. Unchanged: G-GEN's 5% bound, G-DRAWS (≥ 32 of 40; ≥ 48 of 60 after R4) and every other §6 rule;
     F = windows 98–195 and its sealing; R = windows 0–97; G-ID1/3 at discovery on 0–97.
  2. Moves with C and D: every gate, threshold, power figure, the top-up decision and every DISCOVERY statistic
     read D = 64–97; Grams, means, constructions and G-MATCH use C = 0–63; the common open sample window (§10.1)
     is 64, the first D window (the job's `splits()` sets it to `n_construct`).
  3. Every launch of R2–R5 carries `--n-construct 64`; the job's default stays 32. N5 derives C and D from
     `env.json → args.n_construct` (it refused any value but 32 before) and refuses a top-up run built on a
     different C. Test `test_windows_follow_n_construct`.
- **P8 (pooled top-up draws in x_rt and Δ_M).** Since commit `78ce2cb86` (2026-11-01, before any R2 data), a
  pooled top-up draw enters x_rt as ln(c_d · c(band) / c_own(band)) = x_band + ln r_d, and its Δ_M term as
  c_d − c_own(band_mean): both within the draw's own run, as its ratio already was (§6.5). c_own is the draw's own
  run's comparator cost on the same windows. This replaces P6 item 6's sentence "x_rt, Δ_M and the cost tables
  still use costs": x_rt and Δ_M are within-run, and only the cost tables still use costs. The decision run's own
  draws enter unchanged. Test `test_pooled_x_rt_and_delta_m_are_within_run`.

**Post-unblinding amendments, 2026-11-02 (UTC). Found after unblinding; the frozen rule decided the verdict;
filed for the successor.** Source: the critic's result review (`critic_result_review_2026-11-02.md`, findings F-1,
F-2, F-4, F-5) and the coordinator's closeout decisions. None of these changes §1, §6 or the verdict on run R2
(`BEYOND-COSTLIER`, note `LOW-POWER`). Numbers are from `results/pg1_full_a1/closeout_2026-11-02.json → results`
(written by `scripts/realizednull_closeout.py`) unless another key is named.

- **U1 (G-MDENOM's condition).** §6.1, with P4 item 9, fires G-MDENOM only when the 95% interval of c_D(`band_mean`)
  contains 0 or lies wholly below max_s c_D(`haar_mean_s`). On R2 the D point, 0.005255 nats/token, was below all
  three Haar_mean draws (0.006492–0.007720; ratios 0.68–0.81), but the interval [0.001545, 0.009017] reached above
  the largest, so the gate did not fire and θ_M was formed over a denominator that a random 32-dim subspace's
  mean-ablation cost matches (`band_mean_floor_D`; on F the ratios are 1.03–2.06, `band_mean_floor_F`). The
  successor's rule fires when band_mean cannot be told apart from the Haar_mean floor, for example when its
  interval overlaps the Haar_mean range; Δ_M then decides step M. On R2 step M passes under either rule: Δ_M
  is 0.1303 [0.1263, 0.1343] on D and 0.1151 [0.1115, 0.1186] on F, against ε_M 0.002 (`delta_M_D`, `delta_M_F`).
  The value θ_M = 14.16 depends on the rule; the step-M outcome does not.
- **U2 (LOW-POWER had no registered effect size for the costlier direction).** §6.2 defines p_beyond_at_1.30 and
  h2_reachable_at_1.30 at θ_R = 1.30, the cheaper side (H2a). §11 row 3 gives H2b only "hi < 0.877", with no
  effect size. §6.4 attached `LOW-POWER` to `BEYOND-COSTLIER` with the cheaper-side figure, 0.000113. The formula
  is symmetric in ln θ, so the figure at θ_R = 1/1.30 is the same 0.000113 and the note stands. The successor
  registers an effect size for each H2 side, defines p_beyond and reachability by |ln θ|, and prints the
  registered size and the observed |ln θ| beside the power figure. On R2 the observed |ln θ_R| is 0.809, the
  prediction-interval clause needs 0.369, and the frozen formula at the observed effect gives 1.000000
  (`power_at_observed`).
- **U3 (RT's spectral placement was an unmatched variable).** Every RT-family frame lies in a top-m* eigenspace of
  the layer's all-position Gram at layers 1–17 (bottom-m* at layer 0). Median m* is 178–624 at layers 1–16 and 71
  at layer 17. At layers 1–13 RT frames carry 0.05–0.10 of their weight on the top Gram eigenvector, against
  0.17–0.53 for the band, EM, EM_T and spec (`spectral`; source `arm_stats.json → per_basis.C_w0_63.<arm>.w_top1`).
  Per unit of realized perturbation the three RT families cost 0.42–0.45 of the band and EM, EM_T and spec
  0.97–1.18 (`per_unit`). §1.2's scope note named the family restriction, but no rule matched or varied the
  placement, so it differs between RT and every other family. A successor matches it (top-eigenvector weight
  per layer, and m) or varies it alone at fixed N.
- **U4 (session 2 stopped under §6.6 by analogy), dated 2026-11-02.** Source: `JOURNAL.md`, the S4c and S4d
  entries, and the coordinator's closeout decision. §6.6's row "smoke timing projects R2 above 4 GPU-h" is written
  for session 1's R2. It was applied to session 2 by analogy on the smoke's timing (`results/q14_smoke_a1/`:
  0.266 s per window forward uncontended against §12.1's 0.168 s; `construct_all` on the CPU unfinished after
  1.863 h against §12.1's about 5 min on the GPU), and the box was destroyed before `q14_full` started. The spec
  registers no label for this case: the stop is not `RUN-DOES-NOT-COUNT` or any other §6.4 label. §11 row 15 is
  left unfilled. §12.1's one full re-rental is unspent. The scope decision is the user's. A relaunch needs a dated
  amendment for the construction-step code change, with §1 and §6 unchanged, a new preflight stamp and a new
  smoke. Its result is registered under the frozen G-SCALE floor of 5; on GB-3's banked per-window NLL G-SCALE
  reads 4.129 on D = 64–97 (`results/q14_gscale_prediction/gscale.json`), so a completed run is predicted
  `RUN-DOES-NOT-COUNT (G-SCALE)`. None of this changes §1, §6 or the verdict on run R2.

- **U5 (session-2 relaunch: construction placement, smoke windows, billing bound), dated 2026-11-02.** Source:
  `JOURNAL.md`, the S5a entry, and the coordinator's relaunch decisions. Code and budget decisions before any
  `q14_full` data; §1 and §6 unchanged.
  1. Construction. N7 runs `construct_all` (the grid scan and every RT-family and EM_T draw, N1's numpy code) in
     the main process, after the Gram on C, the eigen-coordinates and the fresh EM and spec draws, and before any
     arm forward, so no forward pass contends with it (the S4c smoke ran it in a thread beside the arm loop).
     `t_con` and `t_grid_per_layer` are written to `compute.json` at once, before `none` runs. `none`, the
     G14-PRE arms and G14-PRE follow; a G14-PRE miss still stops `q14_full` before any other arm. The construction
     stays numpy on the CPU: the coordinator's rule (CPU if one synthetic layer at width 5120, full-rank Gram and
     the full cell's 86 draws projects to at most 60 min for 48 layers on the laptop, else torch on the GPU)
     measured 13.56 s per layer, 10.8 min for 48 layers (`results/q14_construct_timing/time_5120_full.json`). Test
     `test_construction_runs_in_the_main_process_before_any_arm_record`.
  2. Smoke. `q14_smoke` scores windows 0–7 (C = 0–3, D = 4–7) in GB-3's batches [0–3], [4–7], so its G14-PRE
     reading on 0–7 compares like-for-like with GB-3's per-window NLL; its C and draw counts are unchanged.
     Test `test_smoke_scores_windows_0_to_7_in_gb3s_batches`.
  3. Billing. `infra/vast/manifests/realizednull_q14.json → watch.max_billed_h` is 7 (was 4; §9.2's N8 row), and
     `expected_gpu` is `RTX A6000`, so an auto-respawn rents only an RTX A6000. §12.1 ceiling raised to $42: the
     vast program ceiling `infra/vast/budget.json → program_ceiling_usd` rises from 36.0 to 42.0 ($33.29 spent to
     date). Test `test_manifest_matches_registered_fields`.
  4. The result is registered under the frozen gates, G-SCALE's floor of 5 included. On GB-3's banked rows it is
     predicted `RUN-DOES-NOT-COUNT (G-SCALE)` (U4), and θ_R on O3 is then reported only as an exploratory number
     beside that label. None of this changes §1, §6 or the verdict on run R2.

---

## 1. Question, hypotheses, refutation table

### 1.1 The decision this run makes

Every label below is defined once, in §6.4, and used with the same meaning in §3.8, §6.1 and §11.
**Precedence:** when two rows apply, a `SEAL-BROKEN` row or an M-note row wins over any claim row.

| verdict label (with notes) | what is done next |
|---|---|
| `CONTROL-RULE` (H1) with note `T-QUANTITY` | Write a short methods note: "energy-matched nulls are mis-specified at linear read sites; match the realized perturbation at the read weight". Headline numbers θ_E, θ_R, θ_T. Run session 2 (§3.8) first. |
| `CONTROL-RULE` with note `T-CHEAPER` | The same note, with one more sentence: matching text-position energy with RT's scheme makes the twin cheaper than the band, so the matched quantity matters, and the move from EM's all-position per-layer energy match to EM_T's text-position summed match also matters (position set or scheme; this design cannot separate them). Run session 2 first. |
| `CONTROL-RULE` with note `T-POSITIONS-OR-SCHEME` | The note is narrowed: "with the matching restricted to the scored positions and summed over layers, energy matching and realized matching both price the band; the position set or the matching scheme, not the read weight, separates them from GB-1's energy twin". Run session 2 first. |
| `CONTROL-RULE` with note `T-INCONCLUSIVE`, `T-UNDERPOWERED` or `T-DOES-NOT-COUNT` | The note is narrowed to "a null matched on the text-position realized perturbation prices the band". Run session 2 first. |
| `BEYOND-CHEAPER` or `BEYOND-COSTLIER` (H2) | Write the result as a finding about fine-tuning geometry. The band differs from its realized-matched null beyond the null's own spread. Run session 2 first. |
| `H0-WINDOWS` or `H0-MEAN` (H0) | The GB-1 sign is a measurement artifact. Nothing is published on it. The DRAFT's R2 sentence is withdrawn. |
| `INCONCLUSIVE-E`, `UNDERPOWERED-E`, `E-DOES-NOT-COUNT`, `INCONCLUSIVE-R`, `UNDERPOWERED-R`, `BEYOND-WITHIN-SPREAD`, `RT-DOES-NOT-COUNT`, `RUN-DOES-NOT-COUNT` | Report the full map. Nothing is published as a decision. Session 2 is not run. No extra draws after unblinding; a successor is a new pre-registration (for `RT-DOES-NOT-COUNT` with `G-REACH` or `G-EXHAUST`, the follow-up named in §6.6). `UNDERPOWERED-R` with note `H2-UNREACHABLE` is read as "H2 not testable at its expected size", never as evidence against H2. |
| any label carrying `INCONCLUSIVE-M`, `UNDERPOWERED-M` or `M-DOES-NOT-COUNT` (M-note rows) | The label is reported. Publication is blocked because the zero-ablation question is open; session 2 is not run. |
| any label carrying `SEAL-BROKEN` | The label is reported with the leak described. Publication is blocked: a statistic over the confirmation windows was visible before unblinding. Session 2 is not run. A successor needs fresh confirmation windows. |
| any label carrying `MASK-UNKNOWN` | A forced-causal run was required (non-causal mode, or G-MASK did not count) and cannot exist, because the forced masks are unavailable or the forced-causal mode failed its self-test (§2.4, cases a–d). The label is reported; publication is blocked; session 2 is not run. |
| a label read on R3 because G-MASK did not count (§2.4) | The forced-causal run is the headline; the native-mask run is reported beside it as secondary. The rows above apply to the R3 label. |
| a decisive label carrying `LOW-POWER` or `DOSE-DOES-NOT-COUNT` | The label stands; the note states the power figure or the missing dose check beside it. |

### 1.2 Hypotheses

All hypotheses are read on one primary readout: the per-window per-token wikitext NLL change Y(arm, w)
(§2.1), summarized as cost ratios over twin draws on the sealed confirmation windows F, tested in a fixed
sequence (§7):

- θ_E — energy-matched twin cost / band cost, zero-ablation (the GB-1 contrast on fresh windows);
- θ_M — energy-matched twin cost / band cost, mean-ablation; replaced by the per-draw difference
  Δ_M = c(em_mean_d) − c(band_mean) when the band's mean-ablation cost is indistinguishable from 0 (§6.4);
- θ_R — realized-matched twin cost / band cost, zero-ablation;
- θ_T — text-energy-matched twin cost / band cost, zero-ablation; read only after `CONTROL-RULE`.

The margin δ = δ0 = 1.1404 (§6.2) is the smallest ratio of interest.

- **H0 — the boring hypothesis: the GB-1 sign is an artifact of the measurement.** Zeroing a high-energy
  band takes the model off its activation distribution, and a mean-preserving deletion removes the sign
  (H0-MEAN); or the sign belonged to GB-1's 98 windows and 3 draws (H0-WINDOWS).
  *Predicts* hi(I_E) < δ, or hi(I_M) < δ (hi(I_Δ) ≤ ε_M under the difference rule).
  *Refuted by* lo(I_E) > δ **and** lo(I_M) > δ (lo(I_Δ) > ε_M), with
  ε_M = max(0.002, 2·|c_D(ident_mean)|, 2·|c_D(band_dup) − c_D(band)|) nats/token (§6.2).
- **H1 — control rule: cost at a linear read site tracks the realized perturbation.** The band is cheap
  because W_q reads its directions at low gain. A random twin of the RT family with the same summed realized
  query perturbation N costs the same.
  *Predicts* lo(I_E) > δ, lo(I_M) > δ, and I_R ⊂ [1/δ, δ].
  *Refuted by* I_R lying entirely outside [1/δ, δ] (or by H0's observation).
- **H2 — something beyond gain is in the band.** At matched N, deleting the band still costs a different
  amount than deleting a random member of the RT family, by more than the family's own spread. The GB-2c
  residual (1.30× in cost after weight-only gain, §6.2) is the expected size if it transfers.
  *Predicts* lo(I_E) > δ, lo(I_M) > δ, I_R entirely outside [1/δ, δ], and the band's own cost outside the
  prediction interval of the RT draws (§6.4). H2a: band cheaper (lo(I_R) > δ). H2b: band costlier
  (hi(I_R) < 1/δ).
  *Refuted by* I_R ⊂ [1/δ, δ].

The three are mutually exclusive on the readout: H0 needs an interval for θ_E or θ_M entirely below δ; H1 and
H2 need both entirely above δ; H1 needs I_R inside [1/δ, δ]; H2 needs it entirely outside. An interval that
straddles a boundary returns `INCONCLUSIVE-*` or, when the registered power is below 0.8, `UNDERPOWERED-*`;
neither is a hypothesis.

**Scope of H1.** Every RT draw lies inside one top-m* or bottom-m* eigenspace of the all-position Gram per
layer. A `CONTROL-RULE` verdict therefore says "this family, at matched N, costs what the band costs"; it does
not say "N alone sets cost". RT_all, EM_T and the dose arms bound how far the statement extends (§3.3).

### 1.3 Refutation table — the observation that separates each pair

| pair | separating observation | arm that carries it |
|---|---|---|
| H0 vs H1, H0 vs H2 | θ_M (or Δ_M) on F under mean-ablation, and θ_E on F under zero-ablation | EM ×40 and band, both operations |
| H1 vs H2 | θ_R against [1/δ, δ], and the band's cost against the RT prediction interval | RT ×40 and band |
| H1 by matched quantity vs H1 by position set | θ_T after `CONTROL-RULE` | EM_T ×40 and band |
| H0-MEAN vs "prefix positions did it" (exploratory) | zero-ablation restricted to text positions (X-rows) | band_zt, EM_zt ×5, RT_zt ×5 |
| instrument artifact (attention mask) vs any H | the text and image causality probes, the three forced masks, and the forced-causal replication (§2.4, run R3) | none_causal, none_bidir, none_prefixlm |

### 1.4 Literature — what is and is not new

Searched 2026-11-01 under the field's terms (queries and read depths in §12.3). Findings, plainly:

- **Input-side matched nulls are in print.** Energy-matched ablation controls (arXiv 2607.20469, DecodeShare,
  §2.4 read by the round-2 review), variance-matched random directions (arXiv 2606.00926), covariance-weighted
  random subspaces (Elsayed et al. 2016), covariance-matched random directions at matched L2 distance
  (Lee & Heimersheim 2024, arXiv 2410.12555, §2–3), covariance-matched random controls for output-sensitive
  subspaces (Gao et al. 2026, arXiv 2608.22985, §3.4).
- **An output-matched random control exists for additive perturbations.** Ferrara 2026 (arXiv 2608.20569,
  §3.4, §7.3) calibrates the strength of a random direction so that its mean Jensen–Shannon divergence on the
  next-token distribution equals the treatment's ("impact-matched random perturbations"). It is a single
  injected direction at the layer-16 residual stream, not a subspace deletion, and it matches the end-to-end
  output. Matching the end-to-end output cannot be used to compare deletion costs: it sets the cost ratio to 1
  by construction. The control proposed here matches the perturbation at the first read site (W_q) and leaves
  the readout free.
- **The read-side geometry of a deleted direction is in print as a diagnostic.** Makelov, Lange & Nanda 2023
  (arXiv 2311.17030, §3.2–3.5, §5.1) split a patched direction into components in the kernel and row space of
  downstream weights, including W_Q, and show the effect rides on the row-space component. They do not build a
  matched random null from it.
- **Mean versus zero ablation is in print, without matched random subspaces.** Wang et al. 2022 (IOI, §2.1)
  mean-ablate per template position because "0 is an arbitrary value"; Conmy et al. 2023 (ACDC, §2.3) prefer
  interchange interventions, citing Chan et al.'s argument that zero and mean activations take the model away
  from possible activation distributions, and state that they also compare all experiments with zero
  replacement (those results, §4.2 and App. E.2, were not read); the causal scrubbing appendix (§3)
  says zero and mean ablation take the model off distribution and force a component "to only act as a fixed
  bias term"; Li & Janson 2024 (arXiv 2409.09951, §2.1–2.3) attribute most of the zero/mean ablation loss to
  "spoofing"; Miller et al. 2024 (arXiv 2407.08734, §4.1, §5) show the ablation value changes circuit
  conclusions; Sun et al. 2024 (arXiv 2402.17762, §3, Table 3) set massive activations to their empirical
  mean (computed on 100 RedPajama sequences) and wikitext perplexity stays at 5.47 while zeroing gives inf.
- **LEACE** (Belrose et al. 2023, arXiv 2306.03819, abstract and §1) minimizes the expected squared change of
  the representation in every norm induced by an inner product. The W_q-induced norm ‖W_q x‖ is one such norm
  when W_q has full rank. LEACE is an erasure method, not a null.
- **The two-null disagreement itself is in print for weight updates.** Ruscio et al. (arXiv 2605.16600, read in
  full by the round-2 review) find, on W_Q/W_K alignment deltas, a statistic above its dimension-count null and
  below its variance-share null: a published disagreement in direction between a dimension null and an
  energy null on one q/k object, measured on update allocation rather than ablation cost.
- **Not found:** a random same-rank subspace deletion matched on the realized perturbation at the reading
  weight, E‖W P h‖². Of the three closest works (Ferrara 2026; Lee & Heimersheim 2024; Makelov et al. 2023),
  none does this. The novelty sentence is therefore: "dimension-matched and energy-matched nulls disagree in
  sign about one subspace's deletion cost, as they disagree in direction for weight-update allocation on q/k
  (arXiv 2605.16600); GB-1 is the first such disagreement measured in ablation cost that we found, and a null
  matched on the realized perturbation at the read weight [does / does not] remove it". The search result
  does not change the run.
- **The repo's own preprint, arXiv 2605.00333 v2** (§5.4 and App. F.4, WebFetch extraction of the HTML), compares
  one head's ablation drop with the three heads of the same layer closest to it on each of several attributes:
  against activation-norm and activation-CV matches the drop ratio is 2.8×, against output-projection-norm
  matches it narrows to 1.2×. That is a selection of other heads matched on a write-weight norm, not a random
  same-rank deletion matched on realized perturbation; it is the same lesson on the write side and is cited
  in the note.

---

## 2. The measurement and the exact instrument

### 2.1 The primary readout, in plain words

For each arm and each wikitext window, run PG1 once with the arm's deletion applied at the q_proj input of all
18 decoder layers, and once with nothing applied. Sum the next-token cross-entropy over the window's scored
text tokens in each run. Subtract, and divide by the number of scored tokens.

Y(arm, w) = [ NLL_sum(after-model, w) − NLL_sum(before-model, w) ] / ntok(w), in nats per token.

- **Items:** windows w of the wikitext-103-raw-v1 test split at revision `b08601e04326c79dfdd32d625aee71d232d685c3`,
  joined with "\n", tokenized with PG1's tokenizer without special tokens, cut into consecutive non-overlapping
  blocks of 512 tokens (`gutenberg_gb1.py:46-57`, `:34`, `:64-65`). Windows 0–97 are GB-1's 98 windows;
  windows 98–195 are new (§4).
- **Before-model (every arm):** PG1 at `35e4f464…`, `PaliGemmaForConditionalGeneration`, bf16 weights,
  `attn_implementation="eager"` (`invariant_core_func.py:149-157`; asserted at `gutenberg_gb1.py:103`), the
  attention mask the installed transformers version builds when the model receives `input_ids`,
  `attention_mask` and `pixel_values` only (no `token_type_ids`, no `labels`), called "native" (§2.4).
  Input = `PaliGemmaProcessor(text=[window_text], images=[gray 128 224×224 image])` = 256 image tokens, BOS,
  the window's text tokens, a trailing "\n" (`invariant_core_func.py:247-251, 281-293`). Batch 1,
  `torch.inference_mode()`. No hooks.
- **After-model:** the before-model plus one `forward_pre_hook` on `self_attn.q_proj` of each of the 18
  layers. The hook casts its input h to fp32 (`h32`) and returns, cast back to bf16,
  for zero-ablation `h32 − (h32 @ U_L) @ U_Lᵀ` (`gutenberg_gb1.py:167-169`), and
  for mean-ablation `h32 − ((h32 − μ_{L,c(t)}) @ U_L) @ U_Lᵀ`.
  U_L is the arm's fp32 basis at layer L. Every other module sees unmodified inputs.
- **Scored tokens:** `logits[pos : pos+n_text−1]` (cast to fp32) against `win_ids[1:]`, where `pos` is the
  start of the text block located by `_locate_text_block` and n_text is the re-tokenized window length
  (`gutenberg_gb1.py:185-194`). ntok(w) = n_text − 1 (511 when no trailing-token trim fired).
- **Pairing:** by window index in the frozen corpus order; all arms share one `none` pass per window.
- **Summary per arm:** c(arm) = mean over the windows of a split of Y(arm, w). For a twin draw d,
  r_d = c(twin_d) / c(band). θ = exp(mean_d ln r_d).
- **Intervals:** per draw, a 10,000-replicate window bootstrap 95% interval for r_d (descriptive). Across
  draws, the decision interval I = the hull of (i) a log-t interval exp(mean ln r ± t_{0.975, D−1} · sd(ln r)/√D)
  and (ii) a percentile two-way bootstrap (10,000 replicates, draws and windows resampled independently,
  windows shared across arms), both at two-sided level 95%: each confirmatory step is tested at α = 0.05 in a
  fixed sequence (§7). t_{0.975, D−1} = 2.023 at D = 40 and 2.001 at D = 60. Seed 20261101.

### 2.2 The new instrument — realized share and the realized-matched twin

Per layer L, on the construction windows C (windows 0–31, GB-1's activation windows, `gutenberg_gb1.py:63, 212`):

- Σ_all = Σ_{t ∈ all positions} h_t h_tᵀ (fp32 accumulation on device, GB-1's Gram, `gutenberg_gb1.py:164-165`).
- Σ_T = the same sum over the scored text positions T. New.
- M = W_qᵀ W_q in fp64 from the bf16 weight.
- V, μ = eigenvectors and eigenvalues of Σ_all, descending, clamped ≥ 0 (`gutenberg_gb1.py:238-240`).
- In eigen-coordinates: M′ = Vᵀ M V and S′_T = Vᵀ Σ_T V, computed once per layer as fp32 matrix products on
  the GPU and then cast to fp64 (at d = 5120 in session 2 an fp64 product would take minutes per layer).
- For a basis U with eigen-coordinates Ue = Vᵀ U: N_L(U) = tr((Ueᵀ M′ Ue)(Ueᵀ S′_T Ue)). This equals
  Σ_{t∈T} ‖W_q U Uᵀ h_t‖² exactly. With M′ replaced by the identity it is E_L(U), the EM_T quantity.

**Targets.** For RT: N*_L = N_L(band) per layer and N* = Σ_L N*_L. Heavy layers H = {L : N*_L ≥ 0.01 · N*}.
For RT_half and RT2x: 0.5 × and 2 × every target. For RT_all: the same with T replaced by all positions.
For EM_T: E*_L = E_L(band), with the identity in place of M′. Layer 0 (band energy 1.2e-5 of the layer's
total, `research/gutenberg_gb1_arm_shares.json → energy_match_per_layer[0].e_target`) is expected to be light,
so it is free.

**Grid scan, once per layer (shared by every family).** `reach_grid(Mp, Sp, k=32, n_grid=64, n_probe=16, seed=190_000 + L)`:
for each of 64 log-spaced integers m in [32, 2048] and each family ("top": Haar 32-frames on the top-m
eigenvectors, "bottom": on the bottom-m), the median of N_L over 16 probe frames. The grid replaces bisection:
nothing assumes the median is monotone in m.

**Construction of one draw.** `realized_matched_subspace(Mp, Sp, targets, seed, k=32, tol_sum=0.005, tol_layer=0.05, heavy_frac=0.01, n_grid=64, n_probe=16, max_resample=20000, max_closing=50)`
(Mp, Sp: lists of 18 (n, n) fp64 arrays; targets: (18,) array; seed: int):
1. Per layer, choose the family and the grid point m*_L whose probe median is closest to the layer's target,
   among grid points whose two neighbours' medians bracket the target. If no grid point brackets a heavy
   layer's target, or the summed target lies outside [Σ_L min median, Σ_L max median], the draw returns
   `reachable = False` with the failing layers (gate G-REACH, §6.1). It does not raise.
2. Heavy layers: draw Haar frames at m*_L until |N_L / target_L − 1| ≤ 0.05; after 20,000 draws, try the grid
   neighbours m*_L ± 1, ± 2 grid steps. A heavy layer still outside 5% after those neighbours ends the attempt
   with `matched = False` (step 6). Light layers: one draw at m*_L, no constraint.
3. Closing the sum: if |Σ_L N_L / N* − 1| ≤ 0.005, accept. Otherwise, up to 50 rounds: redraw the heaviest
   layer at the residual target N*_L − (Σ N − N*) when that lies within 5% of N*_L, else redraw the heavy layer
   whose deviation has the same sign as the summed error and is largest, to its own target; tolerance
   0.002 · N* on the sum.
4. **φ pivot** (registered, bounded): if the sum is still off after 50 rounds, take on the heaviest layer one
   frame above and one below its residual target, form U(φ) = orth(cos φ U0 + sin φ U1), and bisect φ ∈ [0, π/2]
   to close the sum within 0.5%. The draw is marked `pivot = True`. φ-pivot frames are interpolations, not
   Haar draws conditioned on N, so their share is bounded by gate G-PIVOT (≤ 25% of a family's draws). If no
   frame above **or** no frame below the residual target exists among the attempt's draws, the pivot cannot
   bracket and the attempt ends with `matched = False`. The bisection on φ is capped at 60 halvings; if the
   sum is not within 0.5% by then, the attempt ends with `matched = False`. Both feed the redraw path of
   step 6 and gate G-EXHAUST.
5. Return a dict: `Ue` (18 frames, (n, 32) fp64, orthonormal to 1e-10), `N` (18,), `N_sum`, `family` (18,),
   `m` (18,), `draws` (18,), `pivot` (bool), `matched` (bool), `reachable` (bool), `unreachable_layers` (list),
   `redraw` (int), `seconds`.
6. **End states, no raise, no loop.** An attempt with `matched = False` is discarded and the draw index is
   redrawn with a fresh seed, `seed + 10_000_000 · r` for redraw r = 1, 2, 3. After three failed redraws the
   draw index is `exhausted` and does not count. Gate G-EXHAUST: more than 25% exhausted draw indices in a
   family gives that family's does-not-count result, as G-PIVOT does (§6.1). Per-layer random streams inside an
   attempt are `np.random.default_rng([seed, L])`, so layers never share a stream.

Every draw's m*, family, draw count and pivot flag per layer are banked in `arm_stats.json` (§3.6).

**Verification is independent of the Gram.** A second pass over C accumulates Σ_t ‖W_q (U (Uᵀ h_t))‖² per layer
through the hooks for the band and every RT-family and EM_T draw, in fp32. Gate G-MATCH (§6.1): the summed
quantity within 1% of target, heavy layers within 5.5%. Gate G-GEN: the same summed ratio on windows 32–97,
within 5%. Construction time per layer-draw, t_con, is measured in the smoke and enters the R2 budget (§9.3).

### 2.3 Mean-ablation means

μ_{L,c} is the mean of h on the construction windows C, per layer L and position class c:
- each of the 257 prefix positions (256 image tokens and the BOS; positions 0 … pos−1, and the job asserts
  pos = 257 in every window) is its own class, because its token is the same in every window (the IOI convention of a mean per template position, Wang et al. 2022 §2.1);
- all text-block positions (the window text and the trailing "\n") form one class.

Under a causal mask the prefix positions never see the text, so their h is the same in every window and
mean-ablation leaves them exactly unchanged. The job measures whether that holds (`image_sees_text`, §2.4).

### 2.4 Attention-mask identification (the transformers-version ambiguity)

The GB-1 run did not stamp its transformers version (salvage README §8; `infra/aws_pg/bake_env.sh:29` pins
`transformers>=4.47,<6`). The repo does record the AMI freeze: transformers 5.9.0, torch 2.12.0
(`infra/pg/MATRIX_CONTRACT.md:14`; `infra/vast/operations/2026-09-03_mendeleev_infra.md:88`). GB-1 ran on the
`pg-env-v1` AMI (`infra/aws_pg/config.py:39`, unchanged since commit `0f44f825`, 2026-05-29), so GB-1 most
likely ran transformers 5.9.0. S1 step 2 confirms it from `s3://pg-lineage-769063704696/bake/pip-freeze.txt`,
and the job stamps the running version. What mask that version builds for PaliGemma without `token_type_ids`
is measured, not assumed. Three native modes are plausible: fully causal (`causal`), fully bidirectional
(`bidir`), and bidirectional over the 257 prefix positions with causal text (`prefixlm`).

**Text causality probe** (window 0, before any arm): forward the unedited input; forward again with the last 64
text tokens replaced by the token id of "▁the" (or "▁a" where the original already is "▁the"). Compare fp32 logits.
- d_before = max |Δlogit| over text positions before the edit; d_after = max |Δlogit| at and after the edit.
- Text label `CAUSAL` iff d_before ≤ 1e-3; `BIDIRECTIONAL` iff d_before ≥ 0.05; otherwise `MASK-DOES-NOT-COUNT`.
- Positive control of the probe: d_after ≥ 0.05, else `MASK-DOES-NOT-COUNT`.
- `image_sees_text` iff max |Δh| at layer 17's q_proj input over the 257 prefix positions ≥ 1e-3 (descriptive).

**Image-block probe** (window 0), defined at the hook level, in the space the ablation acts in (the
post-`input_layernorm` h of layer 0):
- Perturb: forward pre-hooks on layer 0's `k_proj` and `v_proj` add g_i = ‖h_i‖ · u to their input at image
  positions i ∈ 200–255, where u is a fixed unit vector drawn with `np.random.default_rng(7)`.
- Read: the layer-0 attention output (the input of `o_proj`), with and without the perturbation.
- r_prior = ‖Δ out_{j ∈ 0–199}‖_F / ‖out_{j ∈ 0–199}‖_F (earlier image positions);
  r_self = ‖Δ out_{i ∈ 200–255}‖_F / ‖out_{i ∈ 200–255}‖_F (the perturbed positions).
- Image label `IMAGE-BIDIR` iff r_prior ≥ 1e-3; `IMAGE-CAUSAL` iff r_prior ≤ 1e-6; otherwise `MASK-DOES-NOT-COUNT`.
- Positive control: r_self ≥ 1e-3 (every position attends to itself under every mode), else `MASK-DOES-NOT-COUNT`.
- Why the k/v inputs and not the q_proj input: a perturbation at the q_proj input of position i changes only
  position i's query, which never enters the attention output at any j ≠ i, so a q-side probe would read
  causal under every mask. Perturbing the keys and values at i asks directly whether j < i attends to i.
- Implementation condition: both hooks add the perturbation out of place (each returns a new tensor,
  `h + g`, never `h.add_(g)`), because q_proj, k_proj and v_proj receive one shared input tensor at layer 0; an
  in-place add in one hook would also change the other projections' input, including the query. N2 tests that
  the q_proj input is bitwise unchanged while the probe hooks are active (`test_probe_hooks_out_of_place`).
- The perturbation is applied inside the language model, because altering pixel values would pass through the
  SigLIP tower, which attends bidirectionally on its own.

**Native mode** = `causal` if (`CAUSAL`, `IMAGE-CAUSAL`); `prefixlm` if (`CAUSAL`, `IMAGE-BIDIR`); `bidir` if
`BIDIRECTIONAL`; any other combination, or either probe returning `MASK-DOES-NOT-COUNT`, is `MASK-DOES-NOT-COUNT`.

**Forced masks.** Both probes run again under an explicit 4-D float mask (0 allowed, `torch.finfo(bf16).min`
blocked; shape 1×1×S×S): `causal` (lower triangular over all positions), `bidir` (all positions see all), and
`prefixlm` (full attention among positions 0 … pos−1, causal over the text). Self-test: each forced mode must
read as its own name under the mapping above. A forced mode that fails its self-test has its rows marked "does
not count"; the native identification stands without it. Right after `none`, the job scores `none` on windows
0–97 under each forced mode that passed (`none_causal`, `none_bidir`, `none_prefixlm`), before G-PRE1 is
evaluated, so every available perplexity is on record whatever G-PRE1 returns.

**Forced-mask self-test, its own step, fail loud.** The first step of the smoke R1, before any arm, runs the two
probes on one window under each forced mode. The job appends `{"stage": "forced_mask_selftest"}` to
`events.jsonl` before it and `{"stage": "forced_mask_selftest_done"}` after it. Nothing catches an error: if
transformers rejects the 4-D mask, the job crashes and the traceback is in `job.log`. The runbook recognises
the crash from the markers (`forced_mask_selftest` present, `forced_mask_selftest_done` absent), copies the
traceback into `JOURNAL.md`, and relaunches the smoke with `--forced-masks off` (§9.3 step 6), the same shape as
the host-OOM rule. With `--forced-masks off` every later run skips the forced masks and K1, records
`forced_masks: off` in `env.json`, and the mode is identified by the probes alone; the journal carries the stamp
`FORCED-MASK-UNAVAILABLE`.

**Registered consequences of G-MASK.** A G-MASK result never makes the study not count.
- The **decision run** is R2 when its mode is identified; its mode is the native mode, or the forced mode R2
  was relaunched with under P1 (§6.6).
- If the decision run's mode is not `causal`, R3 (= R2 with `--mask causal`) runs, and the note may publish only
  if R3's verdict equals R2's; otherwise it reports the mode dependence.
- If G-MASK returns `MASK-DOES-NOT-COUNT`, R3 runs and becomes the headline (decision) run; R2's label is
  reported beside it as secondary.
- **`MASK-UNKNOWN`.** Whenever R3 is required (the decision run's mode is not `causal`, or G-MASK returned
  `MASK-DOES-NOT-COUNT`) and no valid forced-causal run can exist, R2's label is returned with the note
  `MASK-UNKNOWN`, which blocks publication (§1.1). The cases: (a) the probes identify a non-causal mode but the
  forced masks are unavailable; (b) G-MASK does not count and the forced-causal mode fails its own self-test;
  (c) G-MASK does not count and the forced masks are unavailable; (d) the probes identify a non-causal mode and
  the forced-causal mode fails its self-test.

---

## 3. Design

### 3.1 The decisive experiment

One `pg` job on PG1 runs every arm below over 196 windows, in one environment, and banks per-window NLL. The
confirmatory statistics θ_E, θ_M (or Δ_M), θ_R and θ_T are computed offline on windows 98–195 once, in a fixed
sequence, after the thresholds and power figures are frozen on windows 32–97. Everything else is corroboration
and is labelled exploratory.

### 3.2 Arms (site: q_proj input, all 18 layers, k = 32)

Before-model for every arm: the `none` pass of §2.1. After-model: §2.1 with the basis and operation below.

| id | arm | operation | draws | basis source and seed | role |
|---|---|---|---|---|---|
| A0 | `none` | none | 1 | — | before-model; preflight anchor |
| A1 | `ident_zero` | zero, U with 0 columns | 1 | — | identity pair (hook path) |
| A2 | `band` | zero | 1 | `a1_banks.npz → core/32/L`, sha256 per bank | object |
| A3 | `band_dup` | zero | 1 | same as A2, second pass | identity pair (pass-to-pass) |
| A4 | `haar_s0..s4` | zero | 5 | s0–s2: `default_rng(1337)`, 3 frames per layer in layer order (`gutenberg_gb1.py:89-97`); s3–s4: `default_rng(1_000_000 + 1000·s + L)` | dimension null (floor) |
| A5 | `em_s0..s39` | zero | 40 | s0–s2: banked GB-1 bases `gb1_banks.npz → energymatched32_s{s}/{L}`; s3–s39: `energy_matched_subspace(V, μ, e_target, 32, seed=70_000+1000·s+L, tol=max(0.02·e_target,1e-6), max_resample=200)` (`gutenberg_gb1.py:243-246`); the 10% check is G-EMATCH, not GB-1's raising assert | θ_E, θ_M |
| A6 | `spec_s0..s4` | zero | 5 | s0–s2: banked `specmatched32_s{s}/{L}`; s3–s4: `QR(V (A∘S))`, `default_rng(60_000+1000·s+L)` (`:247-250`) | second input-side twin |
| A7 | `rt_s0..s39` | zero | 40 | `realized_matched_subspace`, targets N*_L on T, seed 200_000+1000·s | θ_R (new) |
| A8 | `rtall_s0..s4` | zero | 5 | same constructor, targets on all positions, seed 300_000+1000·s | position-set check (new) |
| A9 | `rthalf_s0..s2` | zero | 3 | targets 0.5 × N*_L, seed 400_000+1000·s | dose (new) |
| A10 | `rt2x_s0..s2` | zero | 3 | targets 2 × N*_L, seed 500_000+1000·s | dose (new) |
| A15 | `emt_s0..s39` | zero | 40 | same constructor with the identity in place of M′ (targets E*_L), seed 600_000+1000·s | θ_T (new) |
| A11 | `topenergy32` | zero | 1 | banked `gb1_banks.npz → topenergy32_idx/{L}` via `coordinate_bank` (`gutenberg_core.py:112`) | positive control (ceiling) |
| A12 | `topsigma32` | zero | 1 | top-32 right singular vectors of W_q (`gutenberg_gb1.py:129-136`) | anchor |
| A13 | `bottomsigma32` | zero | 1 | bottom-32 right singular vectors of W_q | anchor (cost ≈ 0) |
| A14 | `anti32` | zero | 1 | `a1_banks.npz → anti/32/L` | anchor |
| X1 | `band_zt` | zero, text-block positions only | 1 | as A2 | exploratory: prefix vs text |
| X2 | `em_zt_s0..s4` | zero, text-block positions only | 5 | as A5 s0–s4 | exploratory |
| X3 | `rt_zt_s0..s4` | zero, text-block positions only | 5 | as A7 s0–s4 | exploratory |
| M0 | `ident_mean` | mean, U with 0 columns | 1 | — | identity pair (mean hook) |
| M1 | `band_mean` | mean | 1 | as A2 | object |
| M2 | `em_mean_s0..s39` | mean | 40 | as A5 | θ_M |
| M3 | `rt_mean_s0..s4` | mean | 5 | as A7 s0–s4 | exploratory |
| M4 | `spec_mean_s0..s2` | mean | 3 | as A6 s0–s2 | exploratory |
| M5 | `haar_mean_s0..s2` | mean | 3 | as A4 s0–s2 | mean-ablation floor |
| M6 | `topenergy32_mean` | mean | 1 | as A11 | exploratory: Sun et al.'s zero-vs-mean contrast |
| M7 | `topsigma32_mean` | mean | 1 | as A12 | positive control for mean rows |
| K1 | `none_causal`, `none_bidir`, `none_prefixlm` | none, forced mask | 1 each | — | mask identification, windows 0–97 only |

214 ablation passes and 1 `none` pass over 196 windows, 3 forced-mask passes over 98 windows, three activation
passes (Gram on C, verification on C, Gram on D windows 32–97) and the probe forwards: about 42,600 window
forwards. RT-family and EM_T constructions: 91 draws × 18 layers = 1,638 layer-draws.

**Construction seed ranges** (slots s ≤ 59 after a top-up; L ≤ 17; redraw r ≤ 3), pairwise disjoint:

| use | formula | range |
|---|---|---|
| spec fresh draws | 60_000 + 1000·s + L | 63,000 – 64,017 |
| EM fresh draws | 70_000 + 1000·s + L | 73,000 – 129,017 |
| `reach_grid`, one per layer | 190_000 + L | 190,000 – 190,017 |
| RT | 200_000 + 1000·s | 200,000 – 259,000 |
| RT_all | 300_000 + 1000·s | 300,000 – 304,000 |
| RT_half | 400_000 + 1000·s | 400,000 – 402,000 |
| RT2x | 500_000 + 1000·s | 500,000 – 502,000 |
| EM_T | 600_000 + 1000·s | 600,000 – 659,000 |
| Haar fresh draws | 1_000_000 + 1000·s + L | 1,003,000 – 1,004,017 |
| redraws of RT-family and EM_T draws (§2.2 step 6) | base seed + 10_000_000·r | 10,200,000 – 30,659,000, disjoint per family because the base ranges are |

Inside an RT-family or EM_T attempt, layer L draws from `np.random.default_rng([seed, L])`. The image probe's
`default_rng(7)` and the bootstrap seed 20261101 drive separate generators and are not construction seeds.

**Why 40 draws, and what power that buys.** The decision intervals are read over draws. GB-1's three EM draws
give sd(ln r) = 0.255 (from `sites.q.ppl`, §0.1); the RT spread is unknown. Power below is for the log-t interval
with s treated as known (the decision interval is a hull and slightly wider, so these are upper bounds),
α = 0.05 per step, δ = 1.1404, computed with `scipy.stats`:

| D | t | s | P(`CONTROL-RULE` \| θ_R = 1) | P(lo(I_R) > δ \| θ_R = 1.30) | P(`BEYOND-CHEAPER` \| θ_R = 1.30) | smallest θ_R the PI clause admits |
|---|---|---|---|---|---|---|
| 20 | 2.093 | 0.15 | 0.93 | 0.97 | 0.04 | 1.38 |
| 20 | 2.093 | 0.22 | 0.44 | 0.72 | 0.00 | 1.60 |
| 40 | 2.023 | 0.10 | 1.00 | 1.00 | 1.00 | 1.23 |
| 40 | 2.023 | 0.15 | 1.00 | 1.00 | 0.03 | 1.36 |
| 40 | 2.023 | 0.22 | 0.92 | 0.96 | 0.00 | 1.57 |
| 40 | 2.023 | 0.255 | 0.78 | 0.89 | 0.00 | 1.69 |
| 60 | 2.001 | 0.22 | 0.99 | 1.00 | 0.00 | 1.56 |
| 60 | 2.001 | 0.255 | 0.95 | 0.98 | 0.00 | 1.67 |
| 60 | 2.001 | 0.30 | 0.84 | 0.92 | 0.00 | 1.83 |

At D = 40, `CONTROL-RULE` has 80% power at θ_R = 1 for s ≤ 0.251 (s ≤ 0.31 at D = 60). `BEYOND-*` at the
GB-2c size θ_R = 1.30 needs s < 0.128 at D = 40 (0.130 at D = 60), whatever D is: the prediction-interval
clause compares one subspace with single random members, so draws do not help it. When the D-window spread
exceeds that, `h2_reachable_at_1.30` is false and a non-decisive R result is labelled `UNDERPOWERED-R`
(`H2-UNREACHABLE`), not `BEYOND-WITHIN-SPREAD` (§6.4). If the D-window spread exceeds 0.22, the top-up run R4
adds 20 draws (§6.5).

### 3.3 Why the realized-matched twin is built this way

- **What moves between EM and RT.** Three things, not one: (1) the matched quantity, input energy vs realized
  perturbation; (2) the position set, all positions (EM) vs scored text positions (RT); (3) m, and with it the
  input energy, the top-eigenvector weight (about k/m) and, at some layers or doses, the family (top vs bottom).
  EM also matches per layer while RT matches the sum over layers with heavy layers within 5%. A difference
  between θ_E and θ_R is therefore not attributable to the matched quantity alone.
- **What isolates the matched quantity.** EM_T (A15) uses RT's family, RT's position set and RT's matching
  scheme, and matches text-position input energy instead of the realized perturbation. θ_T is the fourth step
  of the fixed sequence, read only after `CONTROL-RULE`. RT and EM_T still differ in what the matched quantity
  moves (m*_L per layer and the heavy-layer set), so `T-QUANTITY` reads "the matched quantity, together with the
  m and heavy-layer shifts it implies". If EM_T misprices the band upward (`T-QUANTITY`) or downward
  (`T-CHEAPER`), the read weight matters. If EM_T prices the band too (`T-POSITIONS-OR-SCHEME`), the difference
  from GB-1's EM lies in the position set **or** the matching scheme: EM and EM_T differ in both (and EM is
  top-family only), so this design cannot single out the position set. EM vs EM_T, and RT vs RT_all, are
  exploratory comparisons.
- **Why the sum.** All 18 layers are ablated at once, so the quantity that sets cost is the summed realized
  perturbation. Matching every layer to 0.5% is not needed and would block layer 0, whose band energy is
  1.2e-5 of the layer's total. Heavy layers (≥ 1% of N*) are held within 5% so no single layer carries the
  match.
- **Tolerance.** Construct to 0.5% on the sum, verify to 1% (the brief's bound) by an independent hook pass.
- **Rank fixed at 32.** REGRAIN R1 showed that widening an energy-matched span to rank 512 saturates the null
  (+18,578.6 ppl, `research/2026-07-09_regrain_result.md:89`). Every twin here keeps rank 32 and the band's
  operation.

### 3.4 What each extra piece adds

| piece | adds | decision it can change |
|---|---|---|
| fresh windows 98–195 | the GB-1 sign tested on text GB-1 never scored | H0-WINDOWS |
| EM s3–s39 | draw-to-draw variance of θ_E and θ_M at D = 40 | H0, power |
| mean rows M0–M7 | the zero-ablation question | H0-MEAN |
| EM_T ×40 | the matched quantity with family, positions and scheme held fixed | the note's headline (T-step) |
| X1–X3 (text-only zero) | splits a zero-vs-mean difference into "prefix positions" and "mean value", for band, EM and RT | none (exploratory) |
| RT_all | whether matching on all positions instead of text positions changes θ_R | none (exploratory) |
| RT_half, RT2x | the cost of the RT family as a function of N: the instrument responds to the matched quantity (gate G-DOSE), and the band is placed on that curve | gates RT |
| per-arm statistics (§3.6) | centered and uncentered shares, text-position shares, top-1 and top-5 eigenvector weight, leverage, weight-only gain, and per draw and layer m*, family and pivot flag | none (descriptive) |
| N under ablation | the realized perturbation at each layer when all 18 layers are ablated at once, on D windows | none (descriptive; threat T4) |

### 3.5 Not in this run, and why

- The q+k site (GB-1's rider): its realized quantity is a sum over two read weights; it is a separate question.
- A leverage-matched twin (salvage README §2 item 3): it answers a different confound; leverage-max is banked
  per arm as a column instead.
- Resample ablation (causal scrubbing's preference): one ablation change at a time; it is the named successor
  if the mean rows do not count (§6.6).
- k/v-site deletion of the band: the band is defined from q_proj's updates, so q_proj gain is partly selected
  (DRAFT §6). This is a stated limitation (threat T11), not tested here.

### 3.6 Banked per arm and per layer (`arm_stats.json`)

On C: e_all, e_T, e_all centered, N_L and ρ_L on T, N_L and ρ_L on all positions, N_L on T centered (with μ_c),
E_L; w_top1 = ‖Uᵀ v1‖², w_top5 = ‖Uᵀ V[:, :5]‖²_F; leverage-max = max_i ‖Uᵀ e_i‖²; weight-only gain
‖W_q U‖²_F / 32 (GB-2's convention, `gutenberg_core.py:99-104`); and for every RT-family and EM_T draw, m*,
family, draw count, pivot flag and construction seconds per layer. On D (Gram over windows 32–97): N_L and
ρ_L on T and on all positions, e_all. Under ablation on D: N_L(U; ablated h) / Σ_t ‖W_q h_t^{ablated}‖² at each
layer, for every arm.

### 3.7 Exploratory analyses registered now

Layers are aggregated by summing N_L over the 18 layers (the matched quantity, N = Σ_L N_L) unless a row
says otherwise; per-layer values are descriptive.

- **Dose curve.** Fit ln c vs ln N over the RT, RT_half and RT2x draws on F; report the slope b with a draw
  bootstrap interval, and the band's equivalent realized perturbation N_eq / N(band). Arms whose cost interval
  includes 0 are excluded before any fit (DRAFT Appendix D's forward repair).
- **GB-2c's rule with realized perturbation.** Recompute GB-2c's frozen three-branch rule
  (`gutenberg_gb2c_o1twin.py:149-154`) with N(EM)/N(band) (summed over layers, on T, on C) in place of
  weight-only gain: `MECHANISM-EXPLAINS` iff it lies inside θ_E's interval; `MECHANISM-DIRECTIONAL` iff > 1
  but outside; `MECHANISM-FAILS` iff ≤ 1.
- **Zero vs mean decomposition** from A2, X1, M1; A5, X2, M2; A7, X3, M3 (s0–s4).
- **Position sets.** θ for RT_all vs θ_R; θ for EM vs θ_T.

### 3.8 Session 2 (conditional): the Qwen2.5-14B census core

**Condition.** Session 2 runs only if session 1's verdict is `CONTROL-RULE`, `BEYOND-CHEAPER` or
`BEYOND-COSTLIER` and carries none of the notes `INCONCLUSIVE-M`, `UNDERPOWERED-M`, `M-DOES-NOT-COUNT`. Those
are the outcomes that lead to publication, and the note would then claim two families. After `H0-WINDOWS`,
`H0-MEAN`, `INCONCLUSIVE-E`, `UNDERPOWERED-E`, `E-DOES-NOT-COUNT`, `INCONCLUSIVE-R`, `UNDERPOWERED-R`,
`BEYOND-WITHIN-SPREAD`, `RT-DOES-NOT-COUNT` or `RUN-DOES-NOT-COUNT`, session 2 is not run.

**Standing rule.** Session 1's verdict stands alone if session 2 is not run; the note then states one family.
If session 2 runs, its verdict is reported beside session 1's, never pooled. A disagreement narrows the claim
to "on PG1; on Qwen2.5-14B, <verdict>".

**Object and instrument.** O3, the Qwen2.5-14B census core: `results/shackleton_census14b_banks/out/banks/q_proj__L{L}__core32.npy`
(48 layers, d = 5120; Qwen2.5-14B q_proj is 5120×5120 with a bias, which cancels in W_q(h − Ph) + b − (W_q h + b)).
Forward and windows exactly as GB-3: `infra/vast/cells/v1_ablation.py` (`AutoModelForCausalLM`, bf16,
`attn_implementation="sdpa"` `:96`, batches of 4 windows `:175`, Haar `default_rng(1337)` `:103`, EM seed
70_000+1000·slot+L `:232`, spec seed 60_000+1000·slot+L `:243`); windows from `infra/vast/prepare_corpus.py`
(no BOS for this tokenizer, so `ids[:need]`, `:38-42`), extended to 196 windows. Text-only model: no prefix,
so RT_all is dropped and T is taken as all 512 positions (the query at position 511 feeds only the unscored last
logit, 1/512 of positions); this keeps one set of 48 Grams of 5120² on the GPU at a time, the GPU report's
38.5 GB peak. Mean classes: position 0 (the first token of every window) and
positions 1–511. X-rows become "zero-ablation excluding position 0".

**Environment (chosen path): vast.ai, GB-3's own.** Image `769063704696.dkr.ecr.us-east-1.amazonaws.com/shackleton:v1-14b`
(digest `sha256:1c7a0993…`, per `infra/vast/operations/gutenberg_gb3/ops_log.md:12`; 27.59 GB, weights baked in
from the Hugging Face hub at image build), one RTX A6000 48 GB (GB-3's GPU type), rented through
`infra/vast/controller.py rent` from offers that pass the controller's base filter — no bandwidth charge,
`reliability>0.98` (strict) (`controller.py:39-41`) — and the manifest's `gpu_query` term `gpu_ram>=48`
(`infra/vast/manifests/gb3_am1b_harden.json`, copied into N8). Code ships at rent time as `git archive HEAD infra configs scripts`
(`controller.py:145-180`), so a new cell module needs no image rebuild. The 14B weights come from the image
(originally from the hub), never from the bucket.

**Prerequisites, each with its check (runbook §9.6):**
1. **The one user decision before session 2: box credentials.** The box ships the keys of IAM user
   `mendeleev-box` (`infra/vast/program.json:5`), whose policy allows GetObject only on `results/mdl/*` and
   `weights/hf/*` (`infra/vast/iam/mendeleev_box_policy.json:12, :31`). The cell reads
   `results/shackleton_census14b_banks/`, `results/shackleton_r_v1_14b/`, `results/shackleton_r_v1a_14b/` and
   `results/gutenberg_gb3_am1b_harden/`. The user either (a) grants that role read on those four prefixes, or
   (b) approves copying the inputs under `results/mdl/realizednull_q14_inputs/`. Check: a dry `aws s3 cp` of
   one bank file under the `mendeleev-box` profile succeeds.
2. **Preflight stamp.** `infra/vast/.preflight_pass` stamped by `preflight.sh` at HEAD of the session-2
   commit (`bash infra/vast/launch_preflight.sh`). Check: `controller.py rent` does not print `BLOCKED`.
3. **Weights from the hub, not the bucket.** The 14B weights are not in the bucket. They are the hub weights
   baked into `shackleton:v1-14b` at its build (`infra/vast/build_image.sh:30-41`); GB-3's manifest declares no
   `weights_mode`, so the default `baked` applies (`infra/vast/README.md`, "Weights: bake vs download vs s3").
   N8 keeps it that way, with `model_dir` `/models/Qwen_Qwen2.5-14B`. Check: the smoke cell asserts the model
   directory exists and its `config.json` has `hidden_size` 5120 and 48 layers. If the image cannot be pulled,
   the manifest switches to `weights_mode: "download"` with `weights_hf_repo: "Qwen/Qwen2.5-14B"` (the hub,
   inside the box), still never the bucket.
4. **Corpus for windows 98–195.** The image bakes only 98×512 (`prepare_corpus.py:19`). The 196-window corpus
   is built off-box by a short `pg` job (R6a, N9) and written under `results/mdl/realizednull_q14_inputs/`,
   which the box can read; under option 1(b) the same job copies the GB-3 inputs there. Check: shape (196, 512)
   and the file's sha256 in the journal; its first 98 windows are validated on the box by G14-PRE, which
   reproduces GB-3's banked rows on them.

**AWS fallback (only if no qualifying A6000 offer exists for 48 h or the box fails twice at start).** `g6e.xlarge`
(L40S 48 GB) through `pg`, which needs (i) a `pg` port of the cell (`infra/aws_pg/jobs/realizednull_q14.py`) and
(ii) the 29.54 GB checkpoint seeded to `s3://pg-lineage-769063704696/weights/hf/hub/models--Qwen--Qwen2.5-14B/`
with `SEED_REPOS=Qwen/Qwen2.5-14B SEED_TAG=realizednull_q14 bash infra/aws_pg/seed_launch_cpu.sh`, plus a
`KNOWN` entry in `infra/pg/matrix_models.py:114` and `python -m infra.pg.matrix_models --refresh-facts` so the
weight-cache record lists it. On this path the reproduction tolerance widens (§6.1 G14-PRE).

**Arms.** Session 1's roster minus A8 (RT_all) and K1, with X-rows redefined as above. The model has no image
block, so G-MASK reduces to the text causality probe; EM_T keeps its
meaning (summed text-position energy, same family and scheme as RT). Draw counts, decision rules, δ, α and the
fixed sequence are session 1's, unchanged (δ is the smallest effect of interest, fixed on the primary object).
Prediction from banked data: weight-only gain explains 0.955 of the 14B log gap. Gains are the median over the
48 layers of the per-layer mean over seeds s3–s5 of `research/gutenberg_gb2_reader_gain_v3.json →
qwen14b_rows[*].q_proj.energymatched32_s{3,4,5}` = 2.8147, and of `…core32` = 0.5513; `research/gutenberg_gb3_verdict.json →
E_over_C[0]` = 5.516. The residual is 1.080 < δ, so H1 is the expected 14B verdict if weight-only gain transfers.

---

## 4. Data

### 4.1 Manifest

| item | value | check |
|---|---|---|
| model | `google/paligemma-3b-pt-224` @ `35e4f46485b4d07967e7e9935bc3786aad50687c`, fp32 checkpoint, 11,693,865,920 bytes (`infra/pg/matrix_repo_facts.json → google/paligemma-3b-pt-224.config.total_size`), synced from `s3://pg-lineage-769063704696/weights/hf/hub/models--google--paligemma-3b-pt-224/` | job records the snapshot path and `config_sha256` = `e00c72cd…` (same file, `config_sha256`) |
| tokenizer / processor | `PaliGemmaProcessor.from_pretrained("google/paligemma-3b-pt-224", revision=base_sha)` (`gutenberg_gb1.py:104-106`) | vocab 257,216 asserted |
| corpus | `Salesforce/wikitext`, `wikitext-103-raw-v1`, split `test`, revision `b08601e04326c79dfdd32d625aee71d232d685c3` (`gutenberg_gb1.py:34, 51-52`) | job writes the sha256 of the 196 window strings (UTF-8, joined by `\x00`) for windows 0–97 and 98–195 separately |
| windows | `build_windows(tok, 196, 512)` (`gutenberg_gb1.py:46-57`); windows 0–97 are identical to GB-1's because the function cuts consecutive blocks from the start | `assert len(ids) >= 196*512` (the function's own assert, `:56`); trailing-token trims counted (`:111-127`); GB-1 trimmed 0 (`gates.n_windows_trimmed`) |
| band | `s3://…/results/copernicus_a1_banks/out/a1_banks.npz`, keys `core/32/{L}`, `anti/32/{L}`; manifest `a1_banks_manifest.json`, `manifest_sha256` `ca2aa04b0c47531d5d9d2d708512ecf1305acda990d60aaf5151cb80a224040c` | per-bank sha256 asserted (`gutenberg_gb1.py:84-95`) |
| GB-1 twin bases | `s3://…/results/gutenberg_gb1_v2/out/gb1_banks.npz`, keys `energymatched32_s{0,1,2}/{L}`, `specmatched32_s{0,1,2}/{L}`, `topenergy32_idx/{L}` (fp32; `gutenberg_gb1.py:323-329`) | orthonormal to 1e-5 (`gutenberg_gb2c_o1twin.py:100`); file sha256 recorded |
| GB-1 per-window NLL | `s3://…/results/gutenberg_gb1_v2/out/gb1_window_nll.json → per_window_by_site.q.{arm}.{nll,ntok}` | used by the smoke's known-number check; file sha256 recorded in the journal at Phase 2 (it is in S3 only) |

### 4.2 Splits

| split | windows | used for | who sees it when |
|---|---|---|---|
| C — construction | 0–31 | Gram, Σ_T, means μ, every new basis, match verification | job only |
| R — reproduction | 0–97 | preflight known numbers; the GB-1 arm table | job and executor, at once |
| D — discovery | 32–97 (66) | every gate, the thresholds, the top-up decision, exploratory statistics labelled DISCOVERY, the first-batch sample check | executor, before unblinding |
| F — confirmation | 98–195 (98) | the confirmatory statistics (θ_E, θ_M or Δ_M, θ_R, θ_T) and the verdict | sealed until `--phase unblind` |

C overlaps R by design (GB-1 scored its activation windows too, review row c2); no contrast is read on C. D and
F are disjoint from C and from each other. F is a contiguous block of text no program in this repo has scored
on PG1 (GB-1 and AM-1 used the first 98×512 tokens; FUNC and REGRAIN used wikitext-2). Pivot if the assert
fails: F = windows 98 … ⌊len(ids)/512⌋ − 1 if that is ≥ 49 windows, else stop.

**Sealing.** The job writes F's per-window NLL to `out/sealed/window_nll_confirm.jsonl` and F's samples to
`out/sealed/samples/`. It prints no statistic over F. The executor copies `out/` locally with
`--exclude "sealed/*"` until the unblind step.

### 4.3 Forward-condition parity

Every arm, the `none` pass and the forced-mask passes run in one process, one model load, one GPU, batch 1, the
same processor outputs (built once per window and reused, `gutenberg_gb1.py:110-127`). The before-model and
after-model differ only by the hook. Runs R2–R4 use one instance type (the type R2 lands on).

### 4.4 Contamination

The band was built from fine-tune weight deltas, not from wikitext; the twins from activations on C only.
No arm is tuned on D or F. The margin δ0 comes from banked GB-1/GB-2c numbers measured on windows 0–97, which
overlap C and D but not F.

---

## 5. Controls — each tied to a claim

| claim | positive control | null / floor | shuffle | identity | width / dose | seeds |
|---|---|---|---|---|---|---|
| the instrument measures deletion cost at this site | `topenergy32` (zero) ≥ 10× Haar max (GB-1's rule `gutenberg_gb1.py:37`) | Haar ×5 | — | `ident_zero`, `band_dup` | RT_half / RT / RT2x | Haar seeds fixed |
| the GB-1 sign holds on fresh windows (θ_E) | EM vs band on R must reproduce GB-1 (G-PRE3/4) | Haar | twin-vs-twin spread of EM draws | `band_dup` | — | 40 EM draws |
| the sign survives mean-ablation (θ_M or Δ_M) | `topsigma32_mean` ≥ max(0.1 nats/token, 10× `haar_mean` max) | `haar_mean` ×3 | — | `ident_mean` | `topenergy32_mean` vs `topenergy32` shows mean-ablation can move a cost (Sun et al.) | 40 EM draws |
| realized matching prices the band (θ_R) | planted ratios 1.0, 1.3 and 2.9 return the registered labels in the dry run (`test_verdict_branches`); `p_control_rule_at_1` ≥ 0.8 from the registered power computation | Haar | pseudo-band: each RT draw against the other draws (G-PSEUDO, false `BEYOND-*` rate) | `band_dup` vs `band` (G-ID2) | dose curve must rise and stay bounded (G-DOSE) | 40 RT draws |
| the matched quantity, not the position set (θ_T) | EM vs band (θ_E) is the known mispricing of an energy match | Haar | pseudo-band calibration as for RT, on EM_T draws (reported) | `band_dup` | — | 40 EM_T draws |

Every control is compared with the best available null for its claim, not with zero: the band's cost is read
against Haar and against each twin family's own draw spread; θ_R's H2 branch requires the band outside the RT
draws' prediction interval, which is the twin-vs-twin null.

---

## 6. Metrics and frozen decision rules

### 6.1 Gates

Each gate has a floor, a ceiling where one applies, one does-not-count label, the windows it reads, and a
registered failing input that the dry-run tests feed it (test names in `infra/pg/test_realizednull_core.py`).
Labels: `RUN-DOES-NOT-COUNT`; `E-DOES-NOT-COUNT` and `RT-DOES-NOT-COUNT` (verdicts); `M-DOES-NOT-COUNT` and
`T-DOES-NOT-COUNT` (notes: a does-not-count result at step M or T never stops the tree). `<STAT>-DOES-NOT-COUNT`
below stands for whichever of these four belongs to the statistic. Every does-not-count label names its gate.

No draw is ever dropped because of its cost. A draw is excluded only by a criterion that does not read cost
(G-EMATCH, G-MATCH, G-GEN on the matched quantity); a cost flag (G-BRACKET) is reported and the draw stays in θ.

| id | quantity (windows) | pass | does-not-count label | registered failing input |
|---|---|---|---|---|
| G-ENV | env stamp (job start) | `env.json` has transformers, torch, numpy, CUDA, GPU name, instance type, `_attn_implementation == "eager"` | `RUN-DOES-NOT-COUNT` | `test_env_gate_rejects_sdpa`, `test_env_gate_rejects_missing_version` |
| G-MASK | text and image-block probes (window 0), §2.4 | native mode `causal`, `bidir` or `prefixlm`, with both probes' positive controls fired | `MASK-DOES-NOT-COUNT`, which never stops the study: R3 becomes the headline run (or R2's label carries `MASK-UNKNOWN` in the cases of §2.4); a forced mode failing its self-test only marks its own rows | `test_mask_probe_unresolved`, `test_mask_probe_dead_edit`, `test_image_probe_units` (relative Frobenius ratios, r_self < 1e-3 and 1e-6 < r_prior < 1e-3), `test_mask_unknown_cases` (cases a–d of §2.4) |
| G-PRE0 (smoke only) | per-window NLL, windows 0–5: `none`, `band`, `em_s0` (banked basis) | each within rel 2e-3 of `gb1_window_nll.json → per_window_by_site.q.{none,core32,energymatched32_s0}.nll[w]` | pivot P1-smoke (§6.6) | `test_pre0_rejects_shifted_window` |
| G-PRE1 | ppl(`none`), windows 0–97 | inside GB-1's frozen band [18, 28] (`gutenberg_gb1.py:36`; `gates.ppl_none_band`) **and** within rel 2e-3 of 22.02970644601963 (`gates.ppl_none`), i.e. [21.9856, 22.0738]. For R3 instead: within rel 2e-3 of R2's own `none_causal` ppl on 0–97 | pivot P1 (§6.6) | `test_pre1_rejects_sdpa_value_36_8` (the sdpa failure mode, GB spec AM-0.5.8) |
| G-PRE2 | ΔNLL(`band`) on 0–97 = ln(ppl(band)/ppl(none)) | \|ΔNLL − 0.152205\| ≤ 0.003044, i.e. [0.149161, 0.155250]; the rule for G-PRE2–4 is \|ΔNLL_run − ΔNLL_GB1\| ≤ max(0.002, 0.02 · ΔNLL_GB1), ΔNLL_GB1 = ln(`sites.q.ppl.<arm>` / `sites.q.ppl.none`) | `RUN-DOES-NOT-COUNT` naming the arm; no relaunch. Recorded, not gating, in R3 | `test_pre2_rejects_off_band` |
| G-PRE3 | ΔNLL(`em_s0`), banked basis | [0.444819, 0.462975] (ΔNLL_GB1 0.453897, tol 0.009078) | as G-PRE2 | `test_pre3_rejects` |
| G-PRE4 | ΔNLL of the other banked-basis arms | `em_s1` [0.321908, 0.335048]; `em_s2` [0.532018, 0.553733]; `spec_s0` [0.435909, 0.453702]; `spec_s1` [0.263437, 0.274189]; `spec_s2` [0.390815, 0.406767]; `topenergy32` [6.076418, 6.324435]; `topsigma32` [4.015479, 4.179377]; `anti32` [3.997623, 4.160791]. Haar s0–s2 and `bottomsigma32` are recorded against the same rule, not gating | as G-PRE2 | `test_pre4_one_arm_off` |
| G-ID1 / G-ID3 | max_w \|Y(`ident_zero`)\|, max_w \|Y(`ident_mean`)\|: windows 0–97 at discovery, 98–195 at unblind | ≤ 1e-3 nats/token | `RUN-DOES-NOT-COUNT` (the hook is not an identity) | `test_identity_gate_rejects_leaky_hook` |
| G-ID2 | s_id = \|ln(c_D(`band_dup`)/c_D(`band`))\| | ≤ 0.02 | `RUN-DOES-NOT-COUNT` | `test_id2_nondeterministic` |
| G-SCALE | c_D(`band`) / max_s c_D(`haar_s`) | in [5, 500] (GB-1 per-draw value 16.4 from `sites.q.ppl`) | `RUN-DOES-NOT-COUNT` | `test_scale_band_equals_haar`, `test_scale_haar_zero` |
| G-POS | c_D(`topenergy32`) | ≥ 10 × max_s c_D(`haar_s`), finite, ≤ 20 nats/token (GB-1: 6.20 vs 0.0093) | `RUN-DOES-NOT-COUNT` | `test_pos_control_dead`, `test_pos_control_nan` |
| G-BRACKET | each twin draw, D | flag a draw with c_D outside its own operation's references: zero-ablation draws outside (max_s c_D(`haar_s`), c_D(`topenergy32`)); mean-ablation draws outside (max_s c_D(`haar_mean_s`), c_D(`topsigma32_mean`)), with only the ceiling applied when G-MDENOM fires; flagged draws stay in θ | more than 10% of a confirmatory family flagged → `<STAT>-DOES-NOT-COUNT` (G-BRACKET); exploratory families are marked | `test_bracket_family_fails`, `test_bracket_flag_keeps_draw`, `test_bracket_mean_uses_mean_refs` |
| G-EMATCH | fresh EM draws s3–s39, C | realized energy within 10% of target at every layer not below k/d; replaces GB-1's raising assert (`gutenberg_gb1.py:263-266`) for this job | the draw does not count | `test_ematch_draw_rejected_not_raised` |
| G-REACH | each RT-family and EM_T family: every heavy layer's target bracketed by its grid medians, and the summed target inside the summed range (§2.2) | reachable | RT (A7) → `RT-DOES-NOT-COUNT` (G-REACH), follow-up F-REACH written to `HANDOFF.md`; a dose family → excluded from G-DOSE; EM_T → `T-DOES-NOT-COUNT`; RT_all → marked. The job continues | `test_reach_target_outside_range`, `test_reach_nonmonotone_medians` |
| G-MATCH | every RT-family and EM_T draw, hook-verified on C | summed quantity within 1% of target; heavy layers within 5.5% | the draw does not count | `test_match_rejects_2pct` |
| G-GEN | every RT-family and EM_T draw, Gram on D | summed ratio draw/band within 5% | the draw does not count | `test_gen_rejects_overfit_match` |
| G-PIVOT | share of a family's draws with `pivot = True` | ≤ 25% | RT → `RT-DOES-NOT-COUNT` (G-PIVOT); EM_T → `T-DOES-NOT-COUNT`; dose family → excluded from G-DOSE | `test_pivot_share_cap` |
| G-EXHAUST | share of a family's draw indices `exhausted` after three redraws (§2.2 step 6) | ≤ 25% | as G-PIVOT (RT → `RT-DOES-NOT-COUNT` (G-EXHAUST)); an exhausted index never raises | `test_construction_exhausts_without_raise` |
| G-DRAWS | valid draws per confirmatory family (EM zero, EM mean, RT zero, EM_T) | ≥ 32 of 40 (≥ 48 of 60 after R4) | `<STAT>-DOES-NOT-COUNT` (G-DRAWS) | `test_draw_count_gate` |
| G-DOSE | each computable 2× dose step, higher dose over lower: c_D(rt)/c_D(rthalf) (needs RT_half reachable) and c_D(rt2x)/c_D(rt) (needs RT2x reachable), geometric means over draws; and max c_D(rt2x) when RT2x is reachable | every computable step in [1.41, 4], and max c_D(rt2x) < c_D(`topenergy32`); with exactly one reachable dose family its one step is checked | a computable step outside → `RT-DOES-NOT-COUNT` (G-DOSE); zero computable steps (no dose family reachable) → note `DOSE-DOES-NOT-COUNT`, never a stop | `test_dose_flat`, `test_dose_runaway`, `test_dose_single_family_checked`, `test_dose_none_reachable_is_note` |
| G-MEANPOS | c_D(`topsigma32_mean`) | ≥ max(0.1, 10 × max_s c_D(`haar_mean_s`)) nats/token, finite, ≤ 20 | `M-DOES-NOT-COUNT` (G-MEANPOS) | `test_meanpos_dead`, `test_meanpos_haar_negative` |
| G-MDENOM | 95% window-bootstrap interval of c_D(`band_mean`) | fires iff it contains 0 or lies below max_s c_D(`haar_mean_s`); then θ_M is not formed and Δ_M decides step M with the margin ε_M (§6.2, §6.4) | not a failure | `test_meanrow_zero_denominator` (c(band_mean) = 0 exactly), `test_delta_m_equivalence_margin` |
| G-PSEUDO | f_H2 = share of RT draws that, treated as the band against the other draws on D, return `BEYOND-*` | ≤ 0.10 | no `BEYOND-*` can be returned: `INCONCLUSIVE-R` (RULE-MISCALIBRATED) | `test_pseudo_heavy_tails` (Cauchy log-costs) |
| G-BOOT | share of two-way bootstrap replicates with a non-positive mean cost in band or any draw | ≤ 0.01 | `<STAT>-DOES-NOT-COUNT` (G-BOOT) | `test_boot_degenerate_denominator` |
| G-READOUT | `metrics.json → readout_validity` per statistic: fit on both sides (G-MATCH and G-GEN values for RT and EM_T, G-EMATCH for EM), the positive control (G-POS; G-MEANPOS for M), the identity pair (G-ID1–3) | all three present | `<STAT>-DOES-NOT-COUNT` (G-READOUT) | `test_readout_missing_identity` |
| G-SEAL | `thresholds.json` sha256 in a committed `JOURNAL.md` before unblinding | `scripts/realizednull_analyze.py --phase unblind --thresholds-sha256 <sha>` finds the hash in `git log -p JOURNAL.md` | the script raises before reading any F file | `test_unblind_refuses_without_committed_sha` |
| G-NOLEAK | `job.log`, `metrics.json`, `progress.json` | every statistic key in `metrics.json` and `progress.json` carries its window range, and none includes windows ≥ 98; `job.log` carries no aggregate over windows ≥ 98. `--phase discovery` checks this as a script | a leak found is recorded in the journal and every label carries `SEAL-BROKEN` (§1.1) | `test_no_confirm_stat_in_job_outputs`, `test_noleak_script_flags_range` |
| G-CROSSJOB (R4 only) | \|ln(c_D(band, R4)/c_D(band, R2))\| | ≤ 0.005 | R4 draws do not count; decision on R2 draws | `test_crossjob_drift` |

**Session 2 preflight (G14-PRE).** On the vast path: the GB-3 reproduction gate as run in GB-3 — the banked
arms `none, core32, anti32, haar32_s0..2, bottomsigma32, topsigma32, topenergy32, topenergy128` within rel 1e-3
(`research/gutenberg_gb3_verdict.json → reproduction_gate.tol` = 0.001) of `results/shackleton_r_v1a_14b/cells/v1a_full/v1abl_rows.json`,
plus `band` ΔNLL on windows 0–97 within max(0.002, 2%) of `dnll.core32[0]` = 0.02413 and E/C with GB-3's banked
EM s3–s5 bases within 5% of `E_over_C[0]` = 5.516. On the AWS fallback path the first tolerance widens to rel 2e-3.

### 6.2 Thresholds and power, frozen

- **δ = δ0 = 1.14039** = √(2.9023283157273467 / 2.2317194866907966) =
  √(`research/gutenberg_gb2c_o1twin.json → cost_ratio_energymatched_over_core[0]` /
  `→ gain_ratio_energymatched_over_core`): the geometric midpoint between "weight-only gain explains the whole
  gap" (residual 1.0) and "the GB-2c residual 1.3005 transfers". It uses the pooled ratio that GB-2c's own
  frozen rule compared against, from this program's own control arm. θ is a geometric mean of per-draw
  ratios; on GB-1's three draws that gives 2.842 and would give δ0 = 1.1285. The pooled value is kept because
  it is the registered GB-2c comparison; the two differ by 0.0105 in log. No number from this run enters δ.
  (The earlier δ_floor is dropped: G-ID2 now stops the run before it could bind.)
- **α = 0.05 per step, two-sided,** in the fixed sequence E → M → R → T (§7); t = t_{0.975, D−1}.
- **Top-up trigger s* = 0.22** in sd(ln r_d) on D (§6.5).
- **ε_M = max(0.002, 2 · |c_D(`ident_mean`)|, 2 · |c_D(`band_dup`) − c_D(`band`)|)** nats/token: the equivalence
  margin of the Δ_M rule, set from the two identity pairs on the discovery windows. Both are control data;
  neither reads the contrast.
- **Power figures**, written by `--phase discovery` into `thresholds.json` from each family's D-window spread s
  and its draw count D after any top-up, with s treated as known and ε ~ N(0, s²/D) for the log ratio estimate:
  - `power_E` = min(P(hi(I_E) < δ | θ_E = 1), P(lo(I_E) > δ | θ_E = 2.842)); 2.842 is the geometric mean of
    GB-1's per-draw EM/band ratios (`sites.q.ppl`). `power_M` the same on the EM_mean draws.
  - `p_control_rule_at_1` = P(I_R ⊂ [1/δ, δ] | θ_R = 1).
  - `p_lo_at_1.30` = P(lo(I_R) > δ | θ_R = 1.30).
  - `p_beyond_at_1.30` = P(lo(I_R) > δ and the band below the PI | θ_R = 1.30).
  - `h2_reachable_at_1.30` = (ln 1.30 > t · s · √(1 + 1/D)).
  - `power_T` = min(P(lo(I_T) > δ | θ_T = 2.842), P(I_T ⊂ [1/δ, δ] | θ_T = 1)).
  - `f_H2` (G-PSEUDO) and `ε_M`.
- `scripts/realizednull_analyze.py --phase discovery` writes these, every gate value and the D-window statistics
  to `thresholds.json` and `discovery.json`. The executor commits `JOURNAL.md` with `sha256(thresholds.json)`
  before anything reads F (G-SEAL).

### 6.3 Room to fire

- H0-MEAN can fire: mean versus zero replacement moved LLaMA2-7B wikitext perplexity from inf to 5.47 (Sun et al.
  2024 Table 3), and M6 measures the same contrast here. If the band's mean-ablation cost collapses to 0, the
  difference rule still decides step M (G-MDENOM).
- H1 can fire: weight-only gain already covers 0.753 of the log gap (GB-2c), and at D = 40 `CONTROL-RULE` has
  ≥ 80% power at θ_R = 1 for any RT spread up to 0.251 (§3.2); `p_control_rule_at_1` is recomputed from the
  real D-window spread before unblinding, and a straddle at power below 0.8 is labelled `UNDERPOWERED-R`.
- H2 can fire only if the RT spread is below about 0.13: the residual 1.3005 exceeds δ, but the prediction
  interval admits 1.30 only when ln 1.30 > t · s · √(1 + 1/D). This limit is structural (one subspace against
  single random members) and is written into `thresholds.json` as `h2_reachable_at_1.30`. When it is false, a
  non-decisive R result is `UNDERPOWERED-R` (H2-UNREACHABLE).
- The interval machinery is tested in the dry run on planted per-window costs with true ratios 1.0, 1.3 and
  2.9 and draw spreads 0.10 and 0.25 (`test_verdict_branches`); θ_E on D is the real-data case.

### 6.4 The verdict, as a script runs it (on F, after the gates)

```
# decision run (§2.4): R2 if its mode is identified; R3 if G-MASK returned MASK-DOES-NOT-COUNT (R3 is then the
# headline, R2 secondary); R2 with note MASK-UNKNOWN whenever a required forced-causal run cannot exist (§2.4, a–d).
# The same tree runs on every run; the decision run's label is the verdict, the others are reported beside it.
# fixed sequence E → M → R → T, α = 0.05 per step (§7); every statistic is computed and reported whatever the stop
if any of G-ENV, G-PRE1..4, G-ID1..3, G-ID2, G-SCALE, G-POS fails:       RUN-DOES-NOT-COUNT (gate); stop
notes = [MASK-UNKNOWN] if applicable else []

# step E
if E fails G-DRAWS, G-BRACKET, G-BOOT or G-READOUT:                      E-DOES-NOT-COUNT (gate); stop
I_E = interval(θ_E)
if   hi(I_E) < δ:    H0-WINDOWS; stop
elif lo(I_E) > δ:    pass
else:                (UNDERPOWERED-E if power_E < 0.8 else INCONCLUSIVE-E); stop

# step M: H0-MEAN stops; every other outcome is a note and the tree continues
if G-MEANPOS fails or M fails G-DRAWS, G-BRACKET (mean references), G-BOOT or G-READOUT:
                     notes += [M-DOES-NOT-COUNT (gate)]
elif G-MDENOM fires:                       # band_mean cost interval contains 0 or sits below haar_mean
    I_Δ = t-interval over draws of Δ_d = c_F(em_mean_d) − c_F(band_mean), t_{0.975, D−1}
    if   hi(I_Δ) <= ε_M:  H0-MEAN; stop    # erased within ε_M, or reversed
    elif lo(I_Δ) > ε_M:   pass
    else:                 notes += [INCONCLUSIVE-M]
else:
    I_M = interval(θ_M)
    if   hi(I_M) < δ:    H0-MEAN; stop
    elif lo(I_M) > δ:    pass
    else:                notes += [UNDERPOWERED-M if power_M < 0.8 else INCONCLUSIVE-M]

# step R
if R fails G-REACH, G-PIVOT, G-EXHAUST, G-DRAWS, G-DOSE, G-BRACKET, G-BOOT or G-READOUT:
                     RT-DOES-NOT-COUNT (gate); stop
if no dose family is reachable (zero computable steps):   notes += [DOSE-DOES-NOT-COUNT]
I_R = interval(θ_R)
x_b = ln c_F(band);  x_d = ln c_F(rt_d);  m, s = mean, sd of x_d;  D = number of valid RT draws
PI = [m − t·s·√(1+1/D), m + t·s·√(1+1/D)],  t = t_{0.975, D−1}
if 1/δ <= lo(I_R) and hi(I_R) <= δ:
    verdict = CONTROL-RULE;  if p_control_rule_at_1 < 0.8: notes += [LOW-POWER]
elif lo(I_R) > δ or hi(I_R) < 1/δ:
    if G-PSEUDO fails:                                      INCONCLUSIVE-R (RULE-MISCALIBRATED); stop
    side = CHEAPER if lo(I_R) > δ else COSTLIER
    if (side == CHEAPER and x_b < PI.lo) or (side == COSTLIER and x_b > PI.hi):
        verdict = BEYOND-<side>;  if p_beyond_at_1.30 < 0.8: notes += [LOW-POWER]
    elif not h2_reachable_at_1.30 or p_beyond_at_1.30 < 0.8:  UNDERPOWERED-R (H2-UNREACHABLE); stop
    else:                                                  BEYOND-WITHIN-SPREAD; stop
else:
    if p_control_rule_at_1 < 0.8:                           UNDERPOWERED-R (H1-POWER); stop
    else:                                                  INCONCLUSIVE-R; stop

# step T: only after CONTROL-RULE; always a note
if verdict == CONTROL-RULE:
    if T fails G-REACH, G-PIVOT, G-EXHAUST, G-DRAWS, G-BRACKET, G-BOOT or G-READOUT:
                     notes += [T-DOES-NOT-COUNT (gate)]
    else:
        I_T = interval(θ_T)
        if   lo(I_T) > δ:                         notes += [T-QUANTITY]
        elif hi(I_T) < 1/δ:                       notes += [T-CHEAPER]
        elif 1/δ <= lo(I_T) and hi(I_T) <= δ:     notes += [T-POSITIONS-OR-SCHEME]
        else:                                     notes += [T-UNDERPOWERED if power_T < 0.8 else T-INCONCLUSIVE]
return verdict with notes (and SEAL-BROKEN if G-NOLEAK recorded a leak); §1.1's precedence decides the action
```

Why H2 needs the prediction interval: θ_R's interval measures the RT family's *mean* cost relative to the band.
A single random member of the family also differs from the family mean, by the draw spread. "The band is
special" needs the band outside what a random member would cost; "the matched null prices the band on average"
(H1) does not.

### 6.5 Top-up rule (decided on D, before unblinding)

If sd(ln r_d) on D exceeds 0.22 for any of the four confirmatory families, run R4 with 20 more draws of each
family that exceeded it (seed slots 40–59 with the same seed formulas; a new EM basis runs under both zero and
mean ablation when either EM family triggers), plus `none`, `band`, `band_dup`, `band_mean`, `ident_zero`,
`ident_mean`, on all 196 windows, on R2's instance type, with a fresh Gram on C. Ratios are computed within each
run and pooled as ln r_d (G-CROSSJOB guards the pooling). The power figures are then recomputed at D = 60 and
written to `thresholds.json` before unblinding. If no family exceeds 0.22, R4 is not run. No draws are added
after unblinding.

### 6.6 Pre-mortem: failures and the response fixed now

| failure | likely cause | response |
|---|---|---|
| P1-smoke: G-PRE0 misses | the native mask differs from GB-1's; GPU bf16 numerics; dataset revision | Compare the smoke's per-window NLL under `none_causal`, `none_bidir` and `none_prefixlm` on windows 0–5 with `gb1_window_nll.json → per_window_by_site.q.none.nll[0..5]` at rel 2e-3. If exactly one mode matches, R2 launches with `--mask` set to it. If none or more than one matches, R2 is not launched: `RUN-DOES-NOT-COUNT`, handoff names the per-window values. |
| P1: G-PRE1 misses in R2 | as above | K1 has already run (it follows `none`). If exactly one of `none_causal`, `none_bidir`, `none_prefixlm` is within rel 2e-3 of 22.0297, relaunch R2 on a fresh prefix with `--mask` set to it; that mode is GB-1's. If none or more than one is, `RUN-DOES-NOT-COUNT`; no improvisation. |
| G-PRE1 passes but G-PRE2–4 misses | not the mask: numerics, a basis-loading error, or a changed hook | `RUN-DOES-NOT-COUNT` naming the arm; no relaunch; incident note under `infra/aws_pg/operations/realizednull/` |
| G-MASK returns `MASK-DOES-NOT-COUNT` | a probe between its two thresholds, or a probe's positive control did not fire | never a study-level stop: R3 (forced causal) runs and becomes the headline run; R2 is reported as secondary (§2.4) |
| the forced 4-D mask is rejected by transformers 5.9.0 | the library does not accept a custom float mask for PaliGemma | the forced-mask self-test step crashes and the traceback is in `job.log` (no error is caught). Recognition: `forced_mask_selftest` in `out/events.jsonl` without `forced_mask_selftest_done`. Response, automatic: copy the traceback into `JOURNAL.md`, stamp `FORCED-MASK-UNAVAILABLE`, relaunch the smoke on a fresh prefix with `--forced-masks off`; every later run carries the flag; K1 is skipped and the probes alone identify the mode. Cases a–d of §2.4 then give `MASK-UNKNOWN`. If G-PRE1 misses with no forced mode available, there is no mode to switch to: `RUN-DOES-NOT-COUNT` |
| the decision run's mode is not `causal` | the AMI's transformers builds `bidir` or `prefixlm` without `token_type_ids`, or P1 relaunched R2 with a non-causal forced mask | The decision is read on R2 (GB-1's condition). Run R3 = R2 with `--mask causal`; R3's G-PRE1 compares against R2's own `none_causal` ppl, and its G-PRE2–4 are recorded only. The note may publish only if R3's verdict equals R2's; otherwise it reports the mode dependence. |
| G-REACH fails for RT | the family's range in N does not contain the band's target at a heavy layer or in sum | `RT-DOES-NOT-COUNT` (G-REACH). Follow-up F-REACH, written into `HANDOFF.md`: a successor pre-registration with a two-parameter family (a Haar frame on top-m1 ⊕ bottom-m2 eigenvectors) whose reachable range is checked offline on this run's banked Grams before any GPU time. |
| φ pivot used on > 25% of RT draws | the conditional N distribution at m* is too narrow or too skewed | `RT-DOES-NOT-COUNT` (G-PIVOT); same follow-up as F-REACH |
| a heavy layer stays outside 5%, or the φ pivot cannot bracket | the conditional N distribution at m* is too narrow at that layer | the attempt is discarded and redrawn with a fresh seed, up to three redraws per draw index (§2.2 step 6); no raise, no loop. More than 25% exhausted indices → `RT-DOES-NOT-COUNT` (G-EXHAUST), same follow-up as F-REACH |
| RT draws spread too wide | cost depends on more than N within the family | top-up R4 (§6.5); then the label the tree returns, including `UNDERPOWERED-R` |
| band's mean-ablation cost ≈ 0 | the band's text-position energy is mostly its mean | G-MDENOM: Δ_M decides step M |
| mean rows have no range (G-MEANPOS) | mean-ablation of top-σ costs nothing | note `M-DOES-NOT-COUNT`; publication blocked; successor = resample ablation |
| host memory exhausted while loading on `g6.xlarge` (16 GiB) | fp32 checkpoint load | **Recognition:** the job appends `{"stage": "start", "budget_s": …, "utc": …}`, then `{"stage": "model_load"}` before `from_pretrained` and `{"stage": "model_loaded"}` after it, to `out/events.jsonl`. A run whose STATUS is `exit=137` with `model_load` present and `model_loaded` absent, and whose STATUS time is earlier than start + budget − 60 s, is a host OOM; exit 137 at or after start + budget − 60 s is the budget timeout (`run_job.sh:275` kills with SIGKILL, which also gives 137). A death after `model_loaded` is not an OOM. **Response, automatic:** relaunch the same step on `g6.2xlarge` (same L4 GPU, 32 GiB host) on a fresh prefix; every later session-1 run uses `g6.2xlarge`. No user decision. `g6e.xlarge` stays the capacity-error fallback only. |
| instance lost mid-run | infrastructure | per-arm outputs are saved inside the loop; rerun the whole job on a fresh prefix (R5) |
| smoke timing projects R2 above 4 GPU-h | slower forward or construction than estimated | stop at the code-tag step; handoff with the measured s_fwd and t_con; the user decides scope |
| verdict `INCONCLUSIVE-*` or `UNDERPOWERED-*` after R4 | not enough power, or a true effect near δ | report the full map; no more draws; a successor is a new pre-registration |

---

## 7. Statistical plan

- **Confirmatory family, fixed now:** θ_E, θ_M (or Δ_M), θ_R, θ_T on F, in that order. No promotion step: all
  four are named here.
- **Multiplicity: fixed-sequence testing at α = 0.05 per step,** two-sided 95% intervals, t = t_{0.975, D−1}
  (2.023 at D = 40, 2.001 at D = 60; 2.093 would apply at D = 20). Why this controls the family-wise error at
  0.05: a step is entered as a confirmatory test only when every earlier step has made its continuing claim
  (E: lo(I_E) > δ; M: lo(I_M) > δ or lo(I_Δ) > ε_M; R: `CONTROL-RULE` before T). Under the difference rule
  `H0-MEAN` is returned iff hi(I_Δ) ≤ ε_M, with ε_M = max(0.002, 2·|c_D(ident_mean)|,
  2·|c_D(band_dup) − c_D(band)|); in practice ε_M is 0.002 nats/token when both identity pairs read zero, as
  they do for a deterministic forward. For any set of true nulls, the
  first false claim the procedure can make is at the first step whose null is true; reaching that step
  requires only claims about steps whose nulls are false, so the probability of any false claim is at most the
  error rate of that single step, α. Each step's interval yields at most one claim, because its possible
  claims (above the margin, inside it, below it) are mutually exclusive, so one α per step suffices.
  Two departures are labelled, not hidden: (a) when step M ends in a note (`INCONCLUSIVE-M`, `UNDERPOWERED-M`,
  `M-DOES-NOT-COUNT`), the R and T results are still computed and the R label returned, but they are outside
  the fixed-sequence guarantee (by the union bound the family-wise error is then at most 0.10), and the note
  blocks publication because §1.1's precedence makes the M-note row win over any claim row; (b) the top-up (§6.5) changes D after
  looking at the D-window spread, a nuisance parameter; it is decided by a fixed rule before F is read, and the
  F-window ratios are not used in that decision.
- **Exploratory table:** every other arm against `band` (spec, RT_all, RT_half, RT2x, Haar, the M-rows, the
  X-rows, the anchors), on D and on F separately, labelled EXPLORATORY, with Benjamini–Hochberg at q = 0.10
  (`infra/pg/conserved_core_probes.py:288 bh_adjust`). p-values: one-sample t on ln r_d for multi-draw arms;
  10,000-permutation paired sign-flip on Y(arm, w) − Y(band, w) for single arms.
- **Per-draw reporting:** every r_d with its 95% window-bootstrap interval (percentile), in a table and on F1.
  No pooled interval is shown without the per-draw values beside it.
- **Power:** reported beside every confirmatory label (§6.2); a non-decisive step with power below 0.8 is
  labelled `UNDERPOWERED-*`, a decisive one carries `LOW-POWER`.
- **Effect size against the null:** each θ is reported beside the Haar ratio and beside the twin-vs-twin
  spread (pseudo-band distribution) of its own family.
- **Stability across seeds:** leave-one-draw-out range of each θ; the D vs F difference of each θ.
- **Absolute scores:** every c(arm) in nats per token and as perplexity, never only as a ratio.
- **Value ± statistical ± systematic:** the statistical term is the decision interval; the systematic term is
  |ln θ_F − ln θ_D|.
- **Bootstrap seeds:** 20261101 for everything; B = 10,000; percentile intervals.

---

## 8. Threats to validity

| # | threat | effect on the result | mitigation |
|---|---|---|---|
| T1 | **transformers-version attention-mask ambiguity** (salvage README §8): GB-1 did not stamp its version; with no `token_type_ids` some versions give the text tokens, or the image block, bidirectional attention | "wikitext NLL" would mean a different quantity; a reproduced number could still hide a changed condition | the AMI freeze is on record as transformers 5.9.0 (`infra/pg/MATRIX_CONTRACT.md:14`; `infra/vast/operations/2026-09-03_mendeleev_infra.md:88`) and is confirmed at S1 step 2; a text probe and a hook-level image-block probe (relative Frobenius ratios) identify the mode among `causal`, `bidir`, `prefixlm`; three forced masks with a fail-loud self-test step and a crash-and-relaunch rule with `--forced-masks off`; K1 runs before G-PRE1; R3 forced-causal replication when the decision run's mode is not `causal`, and R3 as the headline when G-MASK does not count; `MASK-UNKNOWN` blocks publication when a required forced-causal run cannot exist; version stamped in `env.json` |
| T2 | **matching tolerance of the new twin:** N matched to 0.5% (construct) and 1% (verify) on the sum; heavy layers only within 5%; light layers free | per-layer realized perturbation can differ by up to 5% at heavy layers and without bound at light ones; a match fitted on C may not hold on F | the sum is the quantity that sets cost when all layers are ablated together; light layers carry < 1% of N each; G-GEN checks the sum on D at 5%; the dose slope b measures how much a given mismatch moves cost; per-layer N banked |
| T3 | the position set: EM matches all positions, RT text positions; ~33% of Gram positions are image (review e3) | θ_R vs θ_E could reflect the position set rather than the read weight | EM_T step (θ_T) with RT's positions, family and scheme; RT_all; X-rows for band, EM and RT |
| T4 | ablating 18 layers at once compounds: inputs to layer L are already perturbed | N matched on clean activations is not the realized perturbation under ablation | N under ablation banked per arm and layer on D (§3.6); stated as a limitation |
| T5 | layer 0: the band holds 1.2e-5 of the layer's energy (`research/gutenberg_gb1_arm_shares.json → energy_match_per_layer[0]`) | EM removes ~1000× the band's energy at L0 | under the summed rule layer 0 is light and free, so it cannot block RT; per-layer N and e banked; disclosed |
| T6 | adjacent windows share articles | the window bootstrap is anti-conservative | the decision interval is dominated by draw variance; F is one contiguous block, reported as such |
| T7 | GPU type differs from GB-1's (not recorded; the GPU report infers L40S) | bf16 numerics move absolute NLL slightly | G-PRE1 rel 2e-3; G-PRE2–4 scaled to each arm's ΔNLL; all contrasts are within-run on one GPU type |
| T8 | numpy RNG stream for Haar s0–s2 | Haar frames may not equal GB-1's | Haar reproduction recorded, not gating; Haar's role is the floor only |
| T9 | mean-ablation class definition | a different mean (pooled over all positions) would also zero the prefix | per-position prefix classes follow IOI §2.1; X-rows separate prefix from text effects; other definitions not run |
| T10 | the margin δ0 is built from weight-only gain and the pooled cost ratio | a realized residual near δ lands in `INCONCLUSIVE-R` or `UNDERPOWERED-R`; the geometric version would be 1.1285 | intended: δ is a smallest effect of interest frozen before data; both values stated (§6.2) |
| T11 | the band is defined from q_proj updates, so its low q_proj gain is partly selected (DRAFT §6) | an H2 result could reflect the selection site | stated limitation; k/v deletion is out of scope |
| T12 | the executor sees F before the thresholds | the rules could drift | sealed files, `--exclude "sealed/*"`, G-SEAL on a committed hash, G-NOLEAK, G-ID1/3 split by window range |
| T13 | power depends on the unknown RT spread s | `UNDERPOWERED-R` or `INCONCLUSIVE-R`; H2 is reachable at 1.30 only for s < 0.13 | D = 40, top-up to 60 decided on D; power and `h2_reachable_at_1.30` written to `thresholds.json` before unblinding; registered `UNDERPOWERED-*` labels |
| T14 | session 2 environment: vast box with code shipped at rent | no effect on the within-run contrast; could shift absolute NLL | same image as GB-3, reproduction gate at rel 1e-3 (G14-PRE) |
| T15 | Qwen2.5-14B revision is not pinned in the image build (`infra/vast/build_image.sh:30-41`) | weights may differ from GB-3's if the image is rebuilt | the existing image digest is used, not a rebuild; G14-PRE reproduces GB-3's banked rows |
| T16 | RT is one family (Haar inside a top-m* or bottom-m* eigenspace per layer) | `CONTROL-RULE` says "this family at matched N costs what the band costs", not "N alone sets cost" | scope sentence in §1.2; RT_all, EM_T and the dose curve bound it; m*, family and pivot flags banked per draw and layer |
| T17 | φ-pivot frames are interpolations, not conditional Haar draws; some draw indices may need redraws | a pivoted or redrawn draw is not a first-attempt draw from the registered family distribution | pivot share capped at 25% (G-PIVOT); at most three redraws per index, exhausted indices capped at 25% (G-EXHAUST); pivoted, redrawn and exhausted draws flagged in every table |

---

## 9. Runbook and blind protocol

Strict order. Each step names its gate. A step that fails takes the response in §6.6; nothing else is improvised.
Every status report's first line is the roster count: "roster 12: run x · unrun y · parked z" over
{R1, R2, R3c, R4c, R5c, A-DISC, A-UNBLIND, CRIT, S2-R6a, S2-R6, S2-R7, S2-A}.

### 9.1 Infrastructure checklist (read before the first launch)

- **Launcher.** `./infra/aws_pg/pg` (wrapper, runs `infra.aws_pg.pg` from `.pgvenv`), profile `fuelos`, region
  `us-east-1`, AMI `ami-0cee78ee4b1c24614` (`infra/aws_pg/config.py:39`). One ephemeral on-demand instance per
  job; the EXIT trap shuts it down, `timeout --signal=KILL ${BUDGET}s` bounds it (`run_job.sh:275`), and an
  EventBridge one-shot terminates it at budget + 600 s.
- **Instance type, session 1:** `g6.xlarge` (one L4, 24 GB; 22,888 MiB usable; 16 GiB host), on-demand.
  Fallback on a capacity error only: `g6e.xlarge` (L40S 48 GB). **Automatic pivot, no user decision:** host
  memory exhausted at model load → relaunch the same step on `g6.2xlarge` (same L4 GPU, 32 GiB host) on a fresh
  prefix, and run every later session-1 run there. Never Spot: both Spot quotas are 0 and `pg` requests
  on-demand only (`pg.py:114-131`). Source: `gpu_selection_2026-11-01.md`. Unlike GB-1, which wrote its
  outputs after the last arm (`gutenberg_gb1.py:317-329`), this job saves after every arm, but a lost instance
  still means a rerun on a fresh prefix (R5). Memory need: about 10 GB of GPU memory (5.9 GB bf16 weights,
  three sets of 18 Grams of 2048² fp32 at 0.3 GB each, an fp32 logit slice of 511 × 257,216 at 0.5 GB). On the
  host, N1's fp64 matrices are built and freed one layer at a time. R2, R3, R4 and R5 run on the type R2 lands
  on, passed alone to `--type`.
- **Where artifacts land:** `s3://pg-lineage-769063704696/<prefix>/out/` (synced every 30 s, `run_job.sh`),
  `STATUS`, `job.log`, `heartbeat.jsonl`. A fresh prefix per attempt: `results/realizednull_pg1_<run>_a<n>`.
- **How the job is watched:** `./infra/aws_pg/pg watch <prefix>` (exits on STATUS or on an instance anomaly);
  liveness from `./infra/aws_pg/pg liveness <prefix>` (supervisor counters) and from `out/progress.json`, which
  the job rewrites after every arm. Poll `out/progress.json` and `out/metrics.json`; never poll `job.log`.
  Never score a running job.
- **How a job is killed:** `./infra/aws_pg/pg kill <instance-id>`; `./infra/aws_pg/pg ps` and
  `./infra/aws_pg/pg audit` at every session end must show no `realizednull` instance.
- **Budget:** §12. Science and infrastructure are separate: incidents go to `infra/aws_pg/operations/realizednull/`.
- **Laptop:** control plane only. Local work is git, the stamp, the unit tests on tiny tensors, and analysis of
  banked JSON.

### 9.2 NEW / REUSED list (verified against the tree on `main` at `f818d849`, 2026-11-01)

REUSED — imported or copied unchanged; the executor re-verifies each line at the code tag:

| item | file:line | used for |
|---|---|---|
| `build_windows(tok, n_windows, window)` | `infra/aws_pg/jobs/gutenberg_gb1.py:46-57` | corpus; called with 196, 512 |
| `WIKITEXT_REV`, `N_LAYERS, K, N_IN = 18, 32, 2048`, `PPL_NONE_BAND = (18.0, 28.0)`, `TOPE_MIN_RATIO = 10.0` | `gutenberg_gb1.py:34-37` | constants |
| `--n-act-windows 32`, `--n-abl-windows 98`, `--window 512`, `--seed 20260819` defaults | `gutenberg_gb1.py:63-67` | GB-1's settings (C = 0–31) |
| a1 banks fetch + sha256 assert, Haar `default_rng(1337)` loop | `gutenberg_gb1.py:84-97` | band, anti, Haar s0–s2 |
| model, processor, eager assert, blank image | `gutenberg_gb1.py:100-108` | before-model |
| window units and the trailing-token trim | `gutenberg_gb1.py:110-127` | inputs |
| top/bottom-σ from `torch.linalg.svd(W_q)` | `gutenberg_gb1.py:129-136` | A12, A13 |
| `run_pass` hook and NLL scoring | `gutenberg_gb1.py:147-199` | the readout (extended, see NEW) |
| ACT pass, uncentered shares, fp32 Gram | `gutenberg_gb1.py:207-224` | Σ_all on C (extended) |
| topenergy from the Gram diagonal | `gutenberg_gb1.py:226-232` | recompute-and-compare only; A11 uses the banked indices |
| eigh, EM and spec constructors | `gutenberg_gb1.py:237-262` | A5, A6 fresh draws; GB-1's raising 10% assert (`:263-266`) is **not** reused — G-EMATCH tests and marks instead |
| two-directional share verification | `gutenberg_gb1.py:268-282` | extended to ρ |
| `energy_matched_subspace` | `infra/pg/conserved_core_probes.py:237-265` | EM fresh draws |
| `bh_adjust` | `infra/pg/conserved_core_probes.py:288-298` | exploratory table |
| `reader_gain`, `coordinate_bank`, `haar_frame` | `infra/pg/gutenberg_core.py:99-104, 112-117, 120-122` | gain column, A11, A4 s3–s4 |
| `dnll_per_window`, `boot_mean_ci`, `paired_ratio_ci`, `inversion_verdict`, `build_gb1_metrics` | `infra/pg/gutenberg_core.py:169-214, 317-362` | recompute GB-1's verdict on R as a reproduction row |
| `bank_hash`, `orthonormal_or_die`, `utc_now` | `infra/pg/copernicus_core.py:632, 626, 221` | provenance and asserts |
| `_load_full_pg1`, `_decoder_layers`, `_blank_image`, `_locate_text_block` | `infra/aws_pg/jobs/invariant_core_func.py:149-157, 160-166, 247-251, 281-293` | before-model |
| `hf_setup` → `hf_online_setup` | `infra/pg/humboldt_core.py:429-441`; `infra/pg/diff_harvest.py:30-51` | HF token, online mode, Xet off |
| banked twin-basis loading convention (`{arm}/{L}`, fp32, orthonormal to 1e-5) | `infra/aws_pg/jobs/gutenberg_gb2c_o1twin.py:43, 82-101` | A5/A6 s0–s2 |
| stamp script pattern | `scripts/gutenberg_stamp.py:1-89` | copied to NEW `scripts/realizednull_stamp.py` |
| launcher, run, watch, audit, ps, kill, liveness, logs | `infra/aws_pg/pg:1-5`; `infra/aws_pg/pg.py:670-687, 689-696, 698, 708, 710, 717, 721` | jobs |
| job runner: args, weight sync, wikitext cache restore, env, invocation | `infra/aws_pg/run_job.sh:16, 143-150, 190-194, 230-232, 275` | jobs |
| session 2: cell contract and GB-3 conventions | `infra/vast/cells/v1_ablation.py:64, 96, 103, 175, 232, 243, 303-304, 326-329` | Q14 cell |
| session 2: corpus recipe | `infra/vast/prepare_corpus.py:19, 38-42` | Q14 windows |
| session 2: rent gate and shipping | `infra/vast/controller.py:39-41, 145-180, 296-302`; `infra/vast/launch_preflight.sh:8-9`; `infra/vast/manifests/gb3_am1b_harden.json` | rental |

NEW — written by the executor in the worktree, each with a unit test:

| item | file | contents | tensor shapes |
|---|---|---|---|
| N1 pure core | `infra/pg/realizednull_core.py` | the functions in the signature table below; `verdict` implements §6.4 verbatim | Σ, M, M′, S′: (2048, 2048) fp64; U: (2048, 32); μ: (257 + 1, 2048) per layer; per-window NLL: (n_arms, 196) |
| N2 tests | `infra/pg/test_realizednull_core.py` | one test per behaviour and every registered failing input in §6.1, every verdict branch in §6.4 reached on synthetic per-window NLL, RT construction on a planted 64-dim problem reaching 0.5% | tiny tensors |
| N3 job | `infra/aws_pg/jobs/realizednull_pg1.py` | §2–3: env stamp, `events.jsonl` stage markers (`start` with the budget, `model_load`, `model_loaded`, one per arm), text and image-block probes, the forced-mask self-test step with its `forced_mask_selftest` / `forced_mask_selftest_done` markers (no error is caught, §2.4), forced masks, corpus, banks, Grams (C all, C text, D), means, constructions, verification, all arms in the order of §9.4, per-arm saves, samples, sealed F outputs. Flags: `--out` (required), `--smoke`, `--mask {native,causal,bidir,prefixlm}` (default `native`), `--forced-masks {on,off}` (default `on`), `--n-windows 196`, `--n-construct 32`, `--draws-em 40`, `--draws-rt 40`, `--draws-emt 40`, `--draws-spec 5`, `--draws-haar 5`, `--draws-rtall 5`, `--draws-dose 3`, `--draws-zt 5`, `--draws-mean-rt 5`, `--draws-mean-spec 3`, `--draws-mean-haar 3`, `--topup-families ""`, `--slot-offset 0`, `--seed 20261101`. Prints and writes no statistic over windows ≥ 98 (G-NOLEAK) | logits (1, ~770, 257216) bf16 → text slice (511, 257216) fp32 |
| N4 stamp | `scripts/realizednull_stamp.py` | copy of `scripts/gutenberg_stamp.py` with `program: "realizednull"`, output `infra/pg/realizednull_provenance.json` | — |
| N5 analysis | `scripts/realizednull_analyze.py` | `--run-dir`, `--phase {discovery,unblind}`, `--thresholds-sha256`, `--synthetic {case|all}`; writes `thresholds.json`, `discovery.json`, `verdict.json`, `registry.json`, the exploratory table | reads per-window JSONL |
| N6 figures | `scripts/realizednull_figures.py` | F1–F5 (§10.3) from `verdict.json` only | — |
| N7 session 2 cell | `infra/vast/cells/realizednull_q14.py` | `run(cell, out_dir)` contract; N1 core; GB-3 forward conventions | U (5120, 32); Σ (5120, 5120) fp32 per layer, one set on the GPU at a time |
| N8 session 2 manifest | `infra/vast/manifests/realizednull_q14.json` | as `gb3_am1b_harden.json`: image `shackleton:v1-14b`, disk 70, `gpu_query` "gpu_ram>=48 num_gpus=1 cuda_vers>=12.8 compute_cap>=800", cells `q14_smoke` then `q14_full`, `watch` {`load_backstop_min`: 90, `max_billed_h`: 4} (the full cell is planned at 2.3 GPU-h, §12) | — |
| N9 session 2 corpus job | `infra/aws_pg/jobs/realizednull_q14_corpus.py` | prepare_corpus recipe with 196 windows on the Qwen2.5-14B tokenizer; writes `corpus196.npy` and its sha256 | (196, 512) int64 |

N1 signatures (numpy in, plain Python or numpy out; every function raises on bad shapes or non-finite input):

| function | signature → return |
|---|---|
| `eigencoords` | `(sigma_all: ndarray[n,n], M: ndarray[n,n], sigma_S: ndarray[n,n]) -> dict(V, mu, Mp, Sp, denom)` |
| `realized_quantity` | `(Ue: ndarray[n,k], Mp: ndarray[n,n], Sp: ndarray[n,n]) -> float` (N_L, or E_L when Mp is the identity) |
| `reach_grid` | `(Mp, Sp, k=32, n_grid=64, n_probe=16, seed: int) -> dict(m: ndarray[64], median_top: ndarray[64], median_bottom: ndarray[64])` |
| `realized_matched_subspace` | `(Mp: list, Sp: list, targets: ndarray[18], seed: int, k=32, tol_sum=0.005, tol_layer=0.05, heavy_frac=0.01, n_grid=64, n_probe=16, max_resample=20000, max_closing=50) -> dict` (one attempt; keys in §2.2 step 5; never raises on a failed match) |
| `construct_draw` | `(Mp, Sp, targets, base_seed: int, max_redraws=3, **kw) -> dict` (calls `realized_matched_subspace` with `base_seed + 10_000_000·r`, r = 0…3, until `matched`; returns the result with `redraw` and `exhausted`) |
| `class_means` | `(sums: dict, counts: dict) -> dict[class -> ndarray[n]]` |
| `centered_gram` | `(sigma: ndarray[n,n], class_sums: dict, class_counts: dict) -> ndarray[n,n]` |
| `arm_stats` | `(U_by_layer: list, grams: dict, W_by_layer: list, means: dict) -> dict` (the §3.6 columns) |
| `mask_probe_verdict` | `(d_before: float, d_after: float, r_prior: float, r_self: float) -> str` (`causal`, `bidir`, `prefixlm`, `MASK-DOES-NOT-COUNT`) |
| `per_draw_ratios` | `(Y: ndarray[n_draws, n_win], Y_band: ndarray[n_win]) -> ndarray[n_draws]` |
| `decision_interval` | `(Y: ndarray[n_draws, n_win], Y_band: ndarray[n_win], alpha=0.05, n_boot=10000, seed=20261101) -> dict(theta, lo, hi, logt, boot, n_degenerate)`; percentile bootstrap |
| `difference_interval` | `(c_draws: ndarray[n_draws], c_band: float, alpha=0.05) -> tuple(mean, lo, hi)` (Δ_M) |
| `prediction_interval` | `(x_draws: ndarray[n_draws], alpha=0.05) -> tuple(lo, hi)` (log scale) |
| `power_figures` | `(s: float, D: int, delta: float, alpha=0.05) -> dict` (the §6.2 keys) |
| `pseudo_band_calibration` | `(Y_draws: ndarray[n_draws, n_win], delta: float, alpha=0.05) -> dict(f_H2)` |
| `thresholds_from_controls` | `(discovery: dict) -> dict` (written to `thresholds.json`) |
| `gates` | `(job_metrics: dict, discovery: dict) -> dict[gate -> dict(value, pass, label)]` |
| `verdict` | `(stats: dict, gates: dict, thresholds: dict) -> dict(label, notes, numbers)` |
| `sample_record` | `(window: dict, logp_none: ndarray, logp_arm: ndarray, top_none: tuple, top_arm: tuple) -> dict` |
| `provenance` | `() -> dict` (refuses a stamp whose `program` ≠ `"realizednull"`) |

Any discrepancy between this list and the tree found in Phase 2 is written as a dated amendment in §0 before R2
launches; no amendment may change §1 or §6.

### 9.3 Session S1 — Phase 2 (no confirmatory data)

Precondition: the tag `realizednull-freeze-v1.0` exists (`git tag -l realizednull-freeze-v1.0`). If not, stop.

1. Worktree: `cd /Users/abaybektursun/projects/interp_research && git worktree add ../interp_research-realizednull -b science/realizednull realizednull-freeze-v1.0 && ln -s /Users/abaybektursun/projects/interp_research/.pgvenv ../interp_research-realizednull/.pgvenv`. All later commands run in `/Users/abaybektursun/projects/interp_research-realizednull`.
2. Read `s3://pg-lineage-769063704696/bake/pip-freeze.txt` (`aws s3 cp … - --profile fuelos --region us-east-1`) and record the AMI's transformers version in `JOURNAL.md`; the repo records 5.9.0 (`infra/pg/MATRIX_CONTRACT.md:14`), and a different value is written down as found.
3. Record the sha256 of `results/gutenberg_gb1_v2/out/gb1_window_nll.json` and `gb1_banks.npz` (fetched to the scratchpad, never to the repo) in the journal, and check that `gb1_window_nll.json` has the keys `per_window_by_site.q.{none,core32,energymatched32_s0}.{nll,ntok}` with 98 entries each.
4. Write N1, N2, N4, N5, N6, N3 in that order. Commit named files only.
5. Dry run, laptop, no model: `python3 -m pytest infra/pg/test_realizednull_core.py -q`, `python3 -m pytest infra/pg/test_gutenberg_core.py -q` (the reused functions are unchanged; 23 tests), `python3 scripts/realizednull_analyze.py --synthetic all`. Gate: all green; every §6.4 branch reached; every §6.1 failing input fails; synthetic samples written for a right and a wrong token; `test_no_confirm_stat_in_job_outputs` passes on a synthetic job run.
6. Stamp and launch the smoke R1. `--smoke` sets windows 0–5, construction windows 0–3, and one fresh draw
   per family beside the banked s0–s2 bases (EM s0–s3, spec s0–s3, Haar s0–s3, RT s0–s1, EM_T s0–s1, one each
   of RT_all, RT_half, RT2x, RT_mean, spec_mean, Haar_mean, EM_zt, RT_zt), every single arm, and K1 on windows
   0–5. It never touches D or F:
   ```
   python3 scripts/realizednull_stamp.py
   ./infra/aws_pg/pg run infra.aws_pg.jobs.realizednull_pg1 --args " --smoke" \
       --type g6.xlarge,g6e.xlarge --weights models--google--paligemma-3b-pt-224 \
       --s3-prefix results/realizednull_pg1_smoke_a1 --budget-min 40 --detach
   ./infra/aws_pg/pg watch results/realizednull_pg1_smoke_a1
   ```
   (`--args " --smoke"` keeps the leading space; the house trap.) If the run meets §6.6's host-OOM rule (STATUS
   `exit=137`, `model_load` in `out/events.jsonl` without `model_loaded`, STATUS earlier than start + budget −
   60 s), relaunch the same command with `--type g6.2xlarge` and `--s3-prefix results/realizednull_pg1_smoke_a2`
   (automatic); every later session-1 run then uses `--type g6.2xlarge`. The same rule applies to R2–R5.
   If instead `forced_mask_selftest` is in `out/events.jsonl` without `forced_mask_selftest_done`, the forced
   4-D mask was rejected: copy the traceback from `job.log` (the job has ended; this is not polling) into
   `JOURNAL.md`, stamp `FORCED-MASK-UNAVAILABLE` there, and relaunch the smoke with
   `--args " --smoke --forced-masks off"` on `--s3-prefix results/realizednull_pg1_smoke_a3` (automatic); every
   later session-1 run then carries `--forced-masks off`.
7. Smoke gates: G-ENV, G-MASK (native mode, r_prior and r_self, and the three forced self-tests, or
   `forced_masks: off` in `env.json` after a relaunch), G-PRE0 (else pivot P1-smoke),
   G-ID1/3, G-REACH, G-MATCH and G-EXHAUST on the smoke Grams, the `events.jsonl` stage markers present, every
   arm writes per-window NLL and a sample file.
   `compute.json` reports s_fwd (seconds per window forward), t_con (construction seconds per layer-draw), peak
   host RSS and peak GPU memory.
8. **First-batch sample check** (skill principle 14), written into the journal as answers before any smoke
   number is: open `out/samples/smoke/none.json`, `band.json`, `em_s0.json`, `rt_s0.json`, `emt_s0.json`,
   `band_mean.json`. Is the input 256 `<image>` tokens, then `<bos>`, then the window text, then "\n"? Are the
   scored positions n_text − 1 and the targets the next text tokens? Is the logged log-probability the model's
   log-softmax at the target? Is there at least one target the model got right and one it got wrong per file?
9. Budget for R2: `budget_min = ceil(1.5 × (s_fwd × 42,600 + t_con × 1,638 + 900) / 60)`. If it exceeds 360
   minutes (R2 above 4 GPU-h), stop (§6.6) and hand off.
10. Tag the launching commit `realizednull-code-v1.0`. Write `HANDOFF.md`. End of S1.

### 9.4 Session S2 — the run, controls, thresholds

1. Stamp and launch R2 (with `--mask` set by P1-smoke if it fired; with `--type g6.2xlarge` if the OOM pivot fired):
   ```
   python3 scripts/realizednull_stamp.py
   ./infra/aws_pg/pg run infra.aws_pg.jobs.realizednull_pg1 --args " --mask native" \
       --type g6.xlarge,g6e.xlarge --weights models--google--paligemma-3b-pt-224 \
       --s3-prefix results/realizednull_pg1_full_a1 --budget-min <from S1 step 9> --detach
   ./infra/aws_pg/pg watch results/realizednull_pg1_full_a1
   ```
   Job order inside R2: env → text and image probes, forced-mask self-tests → corpus → `none` on all windows →
   K1 (`none_causal`, `none_bidir`, `none_prefixlm` on 0–97) → G-PRE1 (stop here on a miss; pivot P1) → Grams
   on C (all, text), means → grid scan and every construction (EM s3–s39, spec s3–s4, Haar s3–s4, RT, RT_all,
   RT_half, RT2x, EM_T) → verification pass on C → G-REACH, G-MATCH, G-PIVOT recorded (a failing family is
   marked; the job continues) → Gram on D → `band` on all windows → G-PRE2 → `em_s0..s2`, `spec_s0..s2`,
   `topenergy32`, `topsigma32`, `bottomsigma32`, `anti32`, `haar_s0..s2` with banked bases → G-PRE3/4 (stop on
   a miss) → every remaining arm of §3.2 → `out/metrics.json`. Each arm appends its per-window NLL to
   `out/window_nll_rd.jsonl` (windows 0–97) and `out/sealed/window_nll_confirm.jsonl` (98–195) and rewrites
   `out/progress.json` before the next arm starts. Nothing over windows ≥ 98 is printed or summarized.
2. Collect without F: `aws s3 sync s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/out/ studies/realizednull/results/pg1_full_a1/ --exclude "sealed/*" --profile fuelos --region us-east-1` (in the worktree).
3. Sample check first (skill principle 14), on D samples (`out/samples/discovery/*.json`): the same four
   questions as S1 step 8 for `none`, `band`, `em_s3`, `rt_s0`, `emt_s0`, `rthalf_s0`, `band_mean`,
   `em_mean_s0`, `topenergy32`, `topenergy32_mean`. Answers into the journal.
4. Then the preflight result into the journal: G-PRE1..4 values against their bands, the native mode, d_before,
   d_after, r_prior, r_self, `image_sees_text`, whether forced masks are on, the available perplexities (native,
   forced causal, forced bidir, forced prefixlm), the transformers version, G-REACH / G-MATCH / G-PIVOT /
   G-EXHAUST per family. If a preflight gate failed: §6.6.
5. `python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/pg1_full_a1 --phase discovery`.
   It evaluates every gate on D (G-ID1/3 on windows 0–97), writes `thresholds.json` (δ, power figures,
   `h2_reachable_at_1.30`, `f_H2`, `ε_M`; the G-NOLEAK script check) and `discovery.json`. Record every gate
   value and the D-window θ_E, θ_M (or Δ_M), θ_R, θ_T (labelled DISCOVERY) in the journal.
6. Restate the §11 predictions in the journal under the heading "predictions before unblinding", unchanged.
7. Conditional runs, decided now: R3 (`--mask causal`, same type, fresh prefix) iff the decision run's mode is
   not `causal` or G-MASK returned `MASK-DOES-NOT-COUNT` (then R3 is the headline run, §2.4); R4 (`--topup-families <list> --slot-offset 40`, same type, fresh prefix) iff §6.5 fires. Each is
   collected and passed through `--phase discovery` the same way; after R4 the power figures are rewritten at
   the pooled D.
8. Write `sha256(thresholds.json)` (final, after any R4) into `JOURNAL.md` and commit `JOURNAL.md` by name
   (`git add studies/realizednull/JOURNAL.md && git commit -m "realizednull: thresholds sha256 before unblinding"`).
   This commit is the timestamp G-SEAL reads.
9. Write `HANDOFF.md`. End of S2.

### 9.5 Session S3 — unblind once, close

1. Precondition: `git log -p studies/realizednull/JOURNAL.md` shows the commit of §9.4 step 8 with the
   thresholds sha256. Then `aws s3 sync … --exclude "*" --include "sealed/*"` for R2 (and R3, R4 if run).
2. `python3 scripts/realizednull_analyze.py --run-dir … --phase unblind --thresholds-sha256 <committed value>`.
   This is the one unblinding. It evaluates G-ID1/3 on windows 98–195, then the §6.4 tree, and writes
   `verdict.json` and `registry.json`.
3. Open `out/sealed/samples/*` for the band, one EM draw, one RT draw, one EM_T draw and the mean rows before
   writing any number down; answer the four questions in the journal.
4. Fill §11's grid one to one in `RESULT.md`'s draft table; write each load-bearing claim as one line in
   `CLAIMS.md` with a status tag and its artifact key.
5. `python3 scripts/realizednull_figures.py` → F1–F5.
6. Critic: a different model from the executor reads the artifacts before the result is believed. Per the user's
   rule, workers are Opus and the coordinating session (Fable) reviews; the handoff asks the coordinator to run
   the `result-review` skill on `studies/realizednull/results/`. `RESULT.md` is written after its findings land.
7. If the verdict meets §3.8's condition (`CONTROL-RULE`, `BEYOND-CHEAPER` or `BEYOND-COSTLIER`, with no
   M note): session 2 becomes due.
8. `./infra/aws_pg/pg ps`, `./infra/aws_pg/pg audit`; write `HANDOFF.md`.

### 9.6 Session S4 — session 2, conditional (Qwen2.5-14B on vast.ai)

1. **User decision (the only one):** grant `mendeleev-box` GetObject on `results/shackleton_census14b_banks/*`,
   `results/shackleton_r_v1_14b/*`, `results/shackleton_r_v1a_14b/*`, `results/gutenberg_gb3_am1b_harden/*`,
   or approve copying those inputs under `results/mdl/realizednull_q14_inputs/`. Check:
   `aws s3 cp s3://pg-lineage-769063704696/<one bank key> - --profile mendeleev-box --region us-east-1 > /dev/null`
   succeeds for one key per prefix (or per copied key).
2. Write N7, N8, N9 and their tests; dry-run as in S1 step 5.
3. Corpus job R6a (no GPU work; on `pg`): `./infra/aws_pg/pg run infra.aws_pg.jobs.realizednull_q14_corpus --type g6.xlarge --no-weights --s3-prefix results/mdl/realizednull_q14_inputs --budget-min 20`.
   Check: `corpus196.npy` shape (196, 512) and its sha256 in the journal.
4. Preflight stamp: `bash infra/vast/launch_preflight.sh`. Check: `infra/vast/.preflight_pass` exists and
   `python3 infra/vast/controller.py rent …` does not print `BLOCKED`.
5. Start the watchdog in a session Monitor: `cd infra/vast && python3 -u watchdog.py`.
6. `python3 infra/vast/controller.py plan infra/vast/manifests/realizednull_q14.json`; pick an RTX A6000 offer
   from the plan output (the controller's base filter excludes bandwidth-charging hosts and reliability ≤ 0.98,
   `controller.py:39-41`; the manifest's `gpu_query` excludes < 48 GB);
   `python3 infra/vast/controller.py rent infra/vast/manifests/realizednull_q14.json <offer_id>`.
   The smoke cell runs first on the box (windows 0–5) and the full cell follows.
7. Results land at `results/mdl/mendeleev_realizednull_q14/` (`program.json` namespacing). Run G14-PRE, then
   §9.4 steps 2–8 and §9.5 steps 1–5 with the session-2 run directory. Spend record: `python3 infra/vast/controller.py ledger`.
8. AWS fallback only as stated in §3.8.

### 9.7 Blind protocol, in one place

Thresholds frozen in §6 before any data; `thresholds.json` computed on D by a script whose code is tagged;
its sha256 committed in `JOURNAL.md` before F is read (G-SEAL); F files sealed by path and excluded from every sync until §9.5;
one unblinding; no rule changes after it. A rule found wrong after unblinding is reported beside the frozen one
as a dated exploratory deviation; the frozen rule decides the verdict.

### 9.8 Journal and handoff

`JOURNAL.md` starts at the first launch. One entry per milestone: date · what changed · why · what is open.
Required entries: R1 launch; R1 result and sample answers; code tag; R2 launch; preflight; D sample answers;
gate values; thresholds sha256 (committed); predictions before unblinding; R3/R4 decisions; unblinding; critic.
Never backfilled.

`HANDOFF.md` is rewritten at every session end: the roster count line, open jobs with instance ids and
prefixes (from `pg ps`), the exact next command, and the resume steps. A session ends only at a step
boundary in §9.3–9.6.

### 9.9 Closeout rules, committed now

- Fill §11's grid one to one, whatever lands; report nulls in the same register as positives.
- State findings as numbered results, one declarative sentence each, each carrying its counts (draws, windows)
  and its artifact key; caveats follow in their own sentences.
- No threshold is imported from a comparison system; δ0 comes from this program's own banked control arm.
- No frozen rule is reinterpreted after unblinding; a rule found wrong is reported beside it as a dated deviation.
- After the critic changes anything, regenerate every figure and table from `verdict.json`.
- Conclusions live in `verdict.json`, `registry.json` and `RESULT.md`, never in memory or chat.

---

## 10. Artifacts

### 10.1 Samples — fixed path, beside `metrics.json`

- Discovery and reproduction windows: `s3://pg-lineage-769063704696/results/realizednull_pg1_<run>_a<n>/out/samples/discovery/<arm>.json`,
  beside `out/metrics.json`; the smoke writes `out/samples/smoke/<arm>.json`. Confirmation windows: `out/sealed/samples/<arm>.json`. Local copies under
  `studies/realizednull/results/<run>/samples/` (same layout). Session 2: the same layout under
  `results/mdl/mendeleev_realizednull_q14/`.
- One file per arm (each draw is an arm). Each file holds: arm id, operation (zero, mean, zero-text-only), the
  before-model and after-model descriptions of §2.1, the basis source, seed and bank sha256; and three windows —
  the window with the largest Y(arm, w) in the split, the window with the smallest, and the common window
  (32 for D, 98 for F) that every arm reports. Per window: index; the text as the model saw it (the decoded
  processor input with the 256 `<image>` tokens shown as a count, the `<bos>`, the window text, the "\n");
  n_text; ntok; NLL_sum under `none` and under the arm; Y; and per scored position the target token id and
  string, log p(target) under `none` and under the arm, the top-1 token string and its probability under each,
  and whether the top-1 token is the target under each (a right and a wrong example are therefore always
  present).
- Per-window NLL for every arm: `out/window_nll_rd.jsonl` (windows 0–97), `out/sealed/window_nll_confirm.jsonl`
  (98–195); one JSON line per arm `{arm, op, windows, nll_sum, ntok}`.
- `out/samples/coverage.json` lists every arm of §3.2 with its sample files; an arm without samples is listed
  `PENDING`, never omitted.

### 10.2 Other artifacts (per run, under `out/`)

`env.json` (versions, GPU, instance type, `_attn_implementation`, mask label); `mask_probe.json`; `compute.json`
(seconds per stage, seconds per window forward, peak host RSS, peak GPU memory); `progress.json`;
`metrics.json` (job-side gates, preflight values, `readout_validity`, D-window costs; nothing over F);
`arm_stats.json` (§3.6); `banks.npz` (every constructed basis in fp32 and every μ, with a sha256 per entry in
`banks_manifest.json`); `events.jsonl` (append-only; the stage markers of §6.6); `job.log`. Samples need no
extra forwards: during each arm's pass the job keeps the per-position target log-probability and top-1 token
for every window in memory (196 × 511 values per field) and writes the max-Y, min-Y and common windows when the
pass ends. Local, from the analysis: `thresholds.json`,
`discovery.json`, `controls.json` (every gate value), `verdict.json`, `registry.json`, the exploratory table.

### 10.3 Figures (PNG for review, PDF for the note)

Each figure shows one claim with its number, its interval and its null drawn on the panel; the title states the
finding; the caption gives the raw costs in nats per token; the footer gives the run prefix, code tag and
`thresholds.json` sha256.

- F1 — per-draw ratios r_d on F for EM, spec, RT, RT_all, EM_T and Haar against the band (zero-ablation), with
  the band at 1, [1/δ, δ] shaded, each family's decision interval, the RT prediction interval, and pivoted or
  bracket-flagged draws marked.
- F2 — zero vs mean: EM and RT draws against the band under each operation, and the X-rows.
- F3 — dose: ln c vs ln N (summed over layers) for RT_half, RT, RT2x draws, with the band, the EM and EM_T
  draws and Haar placed by their N.
- F4 — realized-perturbation match, band vs RT and EM_T draws: the summed N on C and on D, and per-layer N with
  heavy and light layers marked.
- F5 — preflight: native and forced (causal, bidir, prefixlm) ppl(`none`) against GB-1's 22.0297 and the
  [18, 28] band, with the probe labels.

Regenerate all of them after any correction.

### 10.4 Registry, claims, citations

`registry.json` maps every figure and every number in `RESULT.md` to its generating script, its input files'
sha256 and its label (DISCOVERY or CONFIRMATORY). `CLAIMS.md` holds one line per load-bearing claim with a
status tag and the artifact key; a claim contradicted by its artifact is retagged the day it is found. No
citation enters `RESULT.md` unless its full text was read for the claim; §12.3 records the read depth of each.

---

## 11. Prediction grid (filled at unblinding, one to one, whatever lands)

Predicted cells per hypothesis; "—" means the hypothesis makes no prediction. Observed and verdict columns
stay empty until §9.5.

| row | quantity (F unless noted) | H0-WINDOWS | H0-MEAN | H1 CONTROL-RULE | H2a BEYOND-CHEAPER | H2b BEYOND-COSTLIER | observed | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | θ_E (EM/band, zero) | hi < δ | lo > δ (GB-1 per-draw 2.16–3.57) | lo > δ | lo > δ | lo > δ | | |
| 2 | θ_M (EM/band, mean), or Δ_M if G-MDENOM fires | — | hi < δ (Δ_M: hi ≤ ε_M) | lo > δ (Δ_M: lo > ε_M) | lo > δ (Δ_M: lo > ε_M) | lo > δ (Δ_M: lo > ε_M) | | |
| 3 | θ_R (RT/band, zero) | — | — | inside [0.877, 1.140] | lo > 1.140 (≈ 1.30 if the GB-2c residual transfers) | hi < 0.877 | | |
| 4 | band vs RT prediction interval | — | — | inside or outside | below | above | | |
| 5 | θ_T (EM_T/band, zero), read after CONTROL-RULE: EM_T costlier | — | — | lo > δ (`T-QUANTITY`) if the read weight is what matters and EM_T inherits EM's mispricing | — | — | | |
| 5b | θ_T, EM_T cheaper than the band | — | — | hi < 1/δ (`T-CHEAPER`) if the read weight matters and the move to text-position, summed matching over-corrects | — | — | | |
| 5c | θ_T, EM_T prices the band | — | — | inside [0.877, 1.140] (`T-POSITIONS-OR-SCHEME`) if the position set or scheme, not the read weight, separates RT from GB-1's EM | — | — | | |
| 6 | power on D: `p_control_rule_at_1`, `h2_reachable_at_1.30` | — | — | ≥ 0.8 | `h2_reachable_at_1.30` true needs s < 0.13 | same | | |
| 7 | N(EM)/N(band) on C (summed over layers) | — | — | ≈ θ_E (realized perturbation explains the EM gap) | < θ_E | > θ_E | | |
| 8 | dose slope b of ln c on ln N | — | — | > 0 | > 0 | > 0 | | |
| 9 | band's N_eq / N(band) (F3) | — | — | ≈ 1 | < 1 | > 1 | | |
| 10 | θ for RT_all (exploratory) | — | — | ≈ θ_R | ≈ θ_R | ≈ θ_R | | |
| 11 | θ for spec (exploratory) | — | — | > 1 | > 1 | > 1 | | |
| 12 | Haar/band (D) | 0.01–0.07 (GB-1 per-draw 0.012–0.061) | same | same | same | same | | |
| 13 | topenergy32_mean vs topenergy32 (exploratory) | — | mean ≪ zero | — | — | — | | |
| 14 | native mask mode (text label, image label, r_prior, r_self) and which run is the decision run | — | — | — | — | — | | |
| 15 | session 2: θ_R on O3 | — | — | inside [0.877, 1.140] (weight-only residual 1.080) | — | — | | |

The executor restates this grid unchanged in the journal before unblinding (§9.4 step 6).

**Empty results template** (`RESULT.md` table 1; every cell from `verdict.json`):

| arm | draws valid / run | c_D (nats/token) | c_F (nats/token) | ppl_F | per-draw r_d on F with 95% window CI | θ_F and decision interval | power (D) | label / note |
|---|---|---|---|---|---|---|---|---|
| none | — | 0 | 0 | | — | — | — | |
| band | | | | | — | — | — | |
| em (zero) | / 40 | | | | | | | |
| em (mean) | / 40 | | | | | | | |
| rt (zero) | / 40 | | | | | | | |
| emt (zero) | / 40 | | | | | | | |
| rtall, rthalf, rt2x, spec, haar, anchors, X- and M-rows | | | | | | | — | EXPLORATORY |

---

## 12. Compute budget and references

### 12.1 GPU-hours and run counts (first), then dollars

Throughput comes from the banked runs as analysed in `gpu_selection_2026-11-01.md` (this folder): GB-1 ran
32–61 ms per 512-token window forward on an inferred L40S; dense BF16 L40S/L4 = 2.99, so an L4 takes
96–182 ms (midpoint 139 ms); fixed overhead 6.3–7.3 min per launch. GB-3 ran 0.168 s per 512-token
Qwen2.5-14B window at batch 4 on an RTX A6000. With D = 40 this study's roster is about 19 times GB-1's: about
42,600 window forwards against GB-1's 2,220. Samples add no forwards (§10.2). Construction adds
t_con × 1,638 layer-draws (§2.2), measured in the smoke; on the estimate t_con ≤ 0.3 s it is at most
8 minutes. If GB-1 in fact ran on an L4, every session-1 forward figure below is about three times smaller.

**Planned figures are midpoints of each run's range; ceilings are the top of every range, summed over every
run that could fire.**

**Session 1 — PG1 on AWS `g6.xlarge` (L4), on-demand.**

| run | when | window forwards | GPU-h (range) | planned GPU-h (midpoint) |
|---|---|---|---|---|
| R1 smoke | always | ~300 | 0.15–0.3 | 0.25 |
| R1′ smoke on `g6.2xlarge` | iff the host-OOM rule fires (automatic pivot) | ~300 | 0.15–0.3 | — |
| R1″ smoke with `--forced-masks off` | iff the forced-mask self-test step crashes (automatic relaunch) | ~300 | 0.15–0.3 | — |
| R2 full | always | ~42,600 | 1.3–2.4 | 1.8 |
| R3 forced-causal replication | iff the decision run's mode is not `causal`, or G-MASK did not count | ~42,600 | 1.3–2.4 | 1.8 |
| R4 top-up to D = 60 | iff §6.5 fires | ≤ ~16,900 | 0.6–1.0 | 0.8 |
| R5 rerun | iff an instance is lost | as R2 | 1.3–2.4 | 1.8 |
| **planned** | | | | **2 runs, 2.05 GPU-h** |
| **ceiling** | | | **7 runs, 9.1 GPU-h** (0.3 + 0.3 + 0.3 + 2.4 + 2.4 + 1.0 + 2.4) | |

Dollars (prices from `gpu_selection_2026-11-01.md`): `g6.xlarge` $0.8048/h → planned about $1.65, cash; the
ceiling of 9.1 GPU-h is about $7.3 on `g6.xlarge` and about $8.9 if the OOM pivot moves every run to
`g6.2xlarge` ($0.9776/h). On the capacity fallback `g6e.xlarge` ($1.861/h) the forwards run about 2.99× faster,
so R2 is about 0.6–1.0 GPU-h, about $1.2–1.8.

**Session 2 — O3 on vast.ai, one RTX A6000, image `shackleton:v1-14b` (conditional, §3.8).**

| run | provider | GPU-h (range) | planned (midpoint) |
|---|---|---|---|
| S2-R6a corpus job (no GPU work) | AWS `g6.xlarge` | 0.2–0.33 instance-h | 0.3 |
| vast preflight (`launch_preflight.sh`, tier 3) | AWS EC2 | ~0.1 | 0.1 |
| S2-R6 + S2-R7: one rental, smoke cell then full cell; ~41,300 window forwards at 0.168 s, plus GB-3's fixed 8.7 + 8.2 min, plus construction (grid scan and rejection as batched fp32 products on the GPU, about 5 min) | vast A6000 | 2.0–2.8 | 2.3 |
| top-up rental to D = 60 | vast A6000 | 0.9–1.3 | — |
| respawn after a host dies at start (≤ 9 min each, ≤ 2) | vast A6000 | 0–0.3 | — |
| one full re-rental | vast A6000 | 2.0–2.8 | — |
| **planned** | | | **1 rental + 2 AWS runs; 2.3 vast GPU-h + 0.4 AWS instance-h** |
| **ceiling** | | **3 rentals + 2 AWS runs; 7.2 vast GPU-h (2.8 + 1.3 + 0.3 + 2.8) + 0.43 AWS instance-h** | |

The GPU report's "about 0.4 GPU-h, about $0.17" is GB-3's own roster repeated; this roster has about 16 times
GB-3's forwards, so the planned figure is 2.3 GPU-h. Dollars: offer 21004760 at $0.4194/h (ephemeral,
2026-11-02T00:00:46Z, `gpu_selection_2026-11-01.md`) → planned about $0.96, ceiling about $3.0, paid from the
$30.56 vast.ai credit; AWS support runs about $0.24 (R6a, 0.3 h × $0.8048) + $0.19 (preflight, the report's
figure) cash. The AWS fallback (`g6e.xlarge`, $1.861/h) needs the pg port and 29.54 GB seeded to S3 (§3.8).

**Totals.**

| | planned (midpoints) | ceiling (top of every range) |
|---|---|---|
| session 1 | 2 runs, 2.05 GPU-h, ≈ $1.65 cash | 7 runs, 9.1 GPU-h, ≈ $7.3–8.9 cash |
| session 2 (conditional) | 1 vast rental, 2.3 GPU-h (≈ $0.96 credit) + 2 AWS runs, 0.4 instance-h (≈ $0.43 cash) | 3 rentals, 7.2 GPU-h (≈ $3.0 credit) + 2 AWS runs, 0.43 instance-h |
| both | 4.35 GPU-h + 0.4 AWS instance-h | 16.3 GPU-h + 0.43 AWS instance-h |

### 12.2 Seeds and environment, logged

Seeds: §3.2 table; analysis 20261101. Environment: `env.json` per run; AMI `ami-0cee78ee4b1c24614`; the AMI's
`pip-freeze.txt` recorded at S1 step 2; session 2 image digest `sha256:1c7a0993…` recorded at rent.

### 12.3 References — searches and read depths

**Queries run 2026-11-01** (WebSearch, standard mode; each returned a search summary with links; nothing here is
cited from a summary alone):

1. `"effect-matched" random ablation control interpretability` — no exact phrase; pointed to Li & Janson 2024, causal scrubbing, 2602.17532, 2511.07002 (structure-matched controls).
2. `resample ablation versus zero ablation versus mean ablation comparison language model` — Hydra effect, Successor Heads, Heimersheim & Nanda, Li & Janson, Miller et al.
3. `random direction control matched on KL divergence activation perturbation language model` — Ferrara 2608.20569 (divergence-matched control), Lee & Heimersheim 2410.12555, ActAdd 2308.10248, 2605.25891, 2608.22985.
4. `norm-matched random subspace projection ablation baseline "output change" matched control transformer` — Makelov et al. 2311.17030, 2606.14388, 2604.22128, 2606.00926, 2605.30695.
5. `"mean ablation" artifact zero ablation off-distribution interpretability subspace` — causal scrubbing appendix, Li & Janson, a LessWrong post on zero vs mean disagreeing on Gemma-2-2B.
6. `random subspace ablation null calibrated to match downstream effect "weight-aware" OR "readout-weighted" perturbation control` — 2607.21356 (usage-matched control not run), 2606.14388, 2605.29126; no calibrated control.
7. `random subspace control matched on downstream projection norm "W_Q" OR "query projection" ablation null interpretability` — 2605.00333 (the repo's own; W_O-norm-matched control), 2607.21356, 2606.14388; no W_Q-matched control.
8. `amnesic probing random directions control removed same number of directions` — Elazar et al.; 2304.10346; 2506.11673 (random baselines matched on number of directions).
9. `"impact-matched" OR "damage-matched" OR "disruption-matched" random control ablation language model` — Ferrara 2608.20569; sparsity-matched lesions 2605.16222; activation-matched latents 2602.06941; Huang 2026 (NeurIPS).
10. `"When Do Attention-Head Ablations Support Causal Claims" projection-level confounds floor effects matched controls arxiv` — the NeurIPS 2026 page; no arXiv ID found.
11. `concept erasure LEACE random projection baseline matched rank erasure control` — 2604.17177 (energy-matched random erasure vs LEACE), 2608.10566 (variance-matched random subspaces), 2507.01234.
12. `subspace ablation cost "reader gain" OR "read weight" random null matched realized perturbation attention query` — 2606.14388, 2604.22128, 2311.17030, 2605.30695, 2605.29126; no realized-perturbation-matched null.

**Papers read for a specific claim.** "WebFetch extraction" means the fetch tool converted the page and a small
model answered a directed question over it; it is not a verbatim full-text read.

| id | first author, year, title | read depth | claim it supports here | realized/effect-matched random control? |
|---|---|---|---|---|
| arXiv 2608.20569 | Ferrara 2026, Open-Weight Masked Introspection | WebFetch extraction of the HTML, characters 0–100,000 of 192,282: §1, §2, §3.4, §5, §6, §7.3 | random direction strength calibrated to the treatment's mean JS divergence ("impact-matched"); norm matching "systematically understates the control" (§3.4); calibrated on 2 of 8 models (§7.3) | partial: matched on end-to-end output, additive direction, not deletion |
| arXiv 2410.12555 v2 | Lee & Heimersheim 2024, Investigating Sensitive Directions in GPT-2 | WebFetch extraction: §2, §3, §3.2 | isotropic and covariance-matched random directions at matched L2 distance; output KL measured; no KL calibration | no |
| arXiv 2608.22985 | Gao et al. 2026, What Does Activation Steering Control? | WebFetch extraction, characters 0–100,000 of 147,097: §3.1, §3.2, §3.4, §3.5, App. A.6 | L2-matched random vectors; ten covariance-matched random controls per output-sensitive subspace | no |
| arXiv 2311.17030 | Makelov, Lange, Nanda 2023, Is This the Subspace You Are Looking For? | WebFetch extraction, characters 0–100,000 of 230,299: §3.2, §3.4, §3.5, §4.4 (Table 1), §5.1, App. B.5 | a patched direction's effect rides on its row-space component of downstream weights (W_out, W_Q); kernel components are causally disconnected | no (diagnostic, not a null) |
| arXiv 2607.21356 | Nadaf 2026, Emergent Misalignment Recruits a Pre-existing Persona Subspace | WebFetch extraction, characters 0–100,000 of 338,781: §3.1, §3.3, §5.1, §5.2, §9 | rank-matched random projection; "a usage-matched control was not run" (§5.1) | no |
| arXiv 2409.09951 | Li & Janson 2024, Optimal Ablation for Interpretability | WebFetch extraction, characters 0–100,000 of 221,596: §2.1–2.4, §3.2, App. B; App. F.13 not read | zero/mean/resample/optimal definitions; "spoofing"; rank correlations with counterfactual ablation (Table 1) | no |
| arXiv 2402.17762 v2 | Sun et al. 2024, Massive Activations | WebFetch extraction: §3 and Table 3 (round 2 read Table 3) | means "computed on 100 sequences from RedPajama"; set once where massive activations first appear; ppl 5.47 / inf / 5.47 | no |
| arXiv 2211.00593 | Wang et al. 2022, Interpretability in the Wild (IOI) | PDF pages 3–4 read directly: §2, §2.1 | zero ablation: "0 is an arbitrary value"; mean over pABC, per template | no |
| arXiv 2304.14997 | Conmy et al. 2023, ACDC | PDF pages 3–4 read directly: §2.1–2.4 | prefers interchange interventions, citing Chan et al.; states in §2.3 that all experiments are also compared with zero replacement (those results, §4.2 and App. E.2, not read) | no |
| arXiv 2605.00333 v2 | Bektursun 2026, Borrowed Geometry (the repo's own preprint) | WebFetch extraction of the v2 HTML: §5.4, App. F.4; abstract page | one head's drop vs the three nearest heads on activation norm, activation CV (2.8× each) and output-projection norm (1.2×) | no (matched selection of other heads on a write-weight norm) |
| Alignment Forum post | Chan et al. 2022, Causal scrubbing: Appendix | WebFetch extraction of §3 "Further discussion of zero and mean ablation" | zero and mean ablation take the model off distribution; force a component "to only act as a fixed bias term" | no |
| arXiv 2301.04213 v2 | Hase et al. 2023, Does Localization Inform Editing? | WebFetch extraction, characters 0–100,000 of 115,634: §3.1, §3.2, §4.1 | Gaussian noise σ = 0.094 on subject embeddings; no random baseline in the read part | no |
| arXiv 2309.16042 v2 | Zhang & Nanda 2024, Towards Best Practices of Activation Patching | WebFetch extraction, characters 0–100,000 of 117,689: §1, §2.1, §3, §3.2, §6, App. B | GN noise 3× the token-embedding std (from Meng et al.); GN may be out of distribution | no |
| arXiv 2404.15255 | Heimersheim & Nanda 2024, How to use and interpret activation patching | WebFetch extraction: §1.1, §1.2, §2.3, §2.5, §5 | mean ablation "slightly more principled than zero ablating"; no random baseline recommended | no |
| arXiv 2407.08734 | Miller, Chughtai, Saunders 2024, Transformer circuit faithfulness metrics are not robust | WebFetch extraction: §3.1.5, §4.1, §5, App. D.1–D.2 | ablation value and positions change faithfulness and the recovered circuit | no |
| arXiv 2306.03819 | Belrose et al. 2023, LEACE | WebFetch extraction: abstract and §1 only | minimal change "with respect to all norms induced by inner products" | no |
| OpenReview 8BsHErkY3f | Huang 2026, When Do Attention-Head Ablations Support Causal Claims? | NeurIPS virtual page abstract via WebFetch | random-head and layer-matched controls, 1,000 draws, discovery/held-out split | no |
| arXiv 2006.00995 | Elazar et al. 2021, Amnesic Probing | abstract page only | not cited for its control | — |
| arXiv 2202.05262 | Meng et al. 2022, ROME | not read | the 3σ convention is cited only through Zhang & Nanda §2.1 | — |

Search summaries only, not cited for any claim: arXiv 2604.17177, 2608.10566, 2606.14388, 2604.22128,
2605.30695, 2605.29126, 2602.06941, 2605.16222, 2605.25891, 2308.10248, 2304.10346, 2506.11673.

Carried from `round2_adversarial.md` with its recorded depth, not re-read: arXiv 2605.16600 (v2 HTML both
halves; v1 quote banked at `research/2026-08-19_gutenberg_gb7_priorart_verify.md:54-80`); Elsayed et al. 2016
(PMC full text, Methods); arXiv 2402.17762 (HTML Table 3); arXiv 2607.20469 (HTML §2.4, §3.2 summary);
arXiv 2606.00926 (search summary; lane A read §6, App. B); Grant & Wang (PDF §5.3, App. B.6–B.7); arXiv
2604.20682 (abstract; banked grep).

**The three closest to the new control:** Ferrara 2026 (2608.20569; WebFetch extraction §1–§7.3), Lee &
Heimersheim 2024 (2410.12555; WebFetch extraction §2–§3), Makelov, Lange & Nanda 2023 (2311.17030; WebFetch
extraction §3–§5, first 100,000 characters). None matches a random same-rank deletion on the realized
perturbation at the reading weight.
