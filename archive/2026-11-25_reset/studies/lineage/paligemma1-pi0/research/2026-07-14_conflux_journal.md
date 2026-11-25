# CONFLUX — execution journal

Live dispositional journal (append at every milestone; `feedback_dispositional_journals`).
Spec: `2026-07-14_conflux_spec.md`. Branch `science/conflux` off `science/handle` @ `0fe4684`.
Executor: autonomous (`/goal`). Base worktree: `../ntm-frozen-gemma-conflux`.

---

## M0 — orientation, artifact map, and the confound audit (2026-07-14)

**Question (spec §1).** Does the shared fine-tune backbone `U_bb` (HANDLE) coincide with the base
model's sensitive subspace `U_sus` (SPECTER), beyond what shared energy alone would produce?

### M0.1 Verified artifact map (all banked; CONFLUX is CPU-only, no GPU, no forward)

| Object | Source (S3 `pg-lineage-769063704696`) | Loader | Shape/keys |
|---|---|---|---|
| Q eigenbasis (base PG1, L0/dc/ppl) | `results/carry_scope/out/carry_q_bank.pt` | `_carry_shared.load_q_bank` | `evecs` (2048,2048) fp32 desc, `evals` (2048,) fp64, `k_stiff=679`, `metric_key="L0/dc/ppl"` |
| 24 raw ΔW at (o_proj, L) | `results/comwrite_a_anatomy2/out/scratch/o_proj__L{L}__{ridx}.npy` | `np.load` | fp16 (2048,2048) = `wf−wb` (already the diff) |
| roster ridx→repo/slug | `results/comwrite_a_anatomy2/out/metrics.json` | `_carry_shared.load_roster` | `roster`(24), `shas`, `base_sha` |
| U_wr / U_unt | `results/specter_o/out/library_bank.pt` | `torch.load` | `U_wr_o_proj` (2048,k), `U_unt_residual` (2048,k) |
| carrier (top-8 spikes) | `results/specter_o/out/operator_bank.pt` + `results/specter_s/out/metrics.json` | `_carry_shared.load_promoted_spikes` | 8 eigvecs `evecs_A1[:,idx]` |
| HANDLE census (preflight target) | `results/handle_t/out/metrics.json` `["census"]` | `fetch`+json | `cross_overlap_med`, `haar_p95`, `core_uwr_overlap_med`, `core_uunt_overlap_med` |
| per-FT behavioural gains (Arm B) | `results/carry_c_assign/out/metrics.json`, `carry_c_sealed/out/metrics.json` | `fetch`+json | per-FT `gain`,`gain_frac`,`stiff_energy_fraction`,`range_ok` |

Primary site is **L0 residual stream** (Q is materialized only at L0/dc/ppl; the census is at
`(0,o_proj)`). Everything lives in ℝ²⁰⁴⁸ at L0 → overlaps are well-posed.

Motivating pointers (per parent-doc prose; **recomputed from artifacts at analysis time, never a
threshold** — spec §0): `cross_overlap_med≈0.831`, `core_uwr≈0.037`, `core_uunt≈0.035`,
`haar_p95≈0.027`, `k_stiff=679`.

### M0.2 THE CONFOUND (the reason this is a real experiment, and where the spec needs fixing)

HANDLE's backbone census (which produced the motivating `0.831 / 0.037 / 0.035`) builds each FT's
"core directions" by **projecting ΔW onto Q's top-20 eigenvectors** (`Ucore=evecs[:,:20]`) *then*
taking the top-16 left singular vectors (`handle_t.py:181-185`). HANDLE R8 discloses this itself:
*"the 0.831 cross-overlap is partly construction-driven — every K\*=20 core is projected onto the
SAME top-20 Q eigvectors, so the cores share that 20-dim subspace by definition."*

Consequence for CONFLUX (confirmed by two independent surveys + HANDLE R8 + CARRY critic #16):

- **If `U_bb` were the Q-projected census object**, then `U_bb ⊂ span(top-20 Q eigvecs)` by
  construction and `U_sus = top-r Q eigvecs`, so `o(U_bb,U_sus)` is **circular** — trivially ≈1,
  a wiring tautology, not a finding.
- **If `U_bb` is the raw-ΔW SVD** (spec §2's cited `gauge_rmt.outlier_subspaces`, no Q-projection),
  it is non-circular with `U_sus` — but it is then a close cousin of `U_wr` (both are raw-write
  consensus), so the reference-partner premise "`U_bb`⟂`U_wr`/`U_unt` at ~0.037" (which held only
  *because* of the Q-projection) is no longer guaranteed, and the raw overlap re-expresses CARRY R11
  ("writes sit in the stiff shell", `U_wr` q̄=0.80).
- **CARRY's load-bearing fact** (`carry_c_sealed`): the shared stiff shell holds only **chance-level
  ΔW energy** (`stiff_energy_fraction≈0.352` vs `679/2048=0.332` floor). The shell is a **curvature**
  phenomenon, not an **energy** one. And SPECTER's spikes are **anti-**aligned with massive-activation
  coords (τ=−0.389). Therefore the spec §5 **activation-energy null controls the WRONG axis** — it is
  trivially beatable and would spuriously report H_identity for what is merely "writes are stiff."

### M0.3 Pre-freeze amendments (decided + documented + executed; `feedback_autonomous_research_specs`)

The spec's structure (null ladder, c_sat + VOID, excess statistics, discovery/confirmation split,
verdict branch order) is kept. Three corrections make it executable and de-confounded:

- **A1 — `U_bb` estimator made executable and non-circular.** Spec §2's
  `U_i = core_basis(outlier_subspaces(ΔW_i, r))` is not literally executable (`core_basis(evecs,k)`
  needs two args; `outlier_subspaces` returns a `(left,right)` tuple). **Resolved:**
  `U_i(r) := outlier_subspaces(ΔW_i^{o_proj,L0}, r)[0]` — the top-r **left** singular vectors of the
  **raw** o_proj ΔW at L0 (residual-facing/output side, ℝ²⁰⁴⁸), **no Q-projection**;
  `U_bb(r) := top-r eigvecs of M=(1/N)Σ_i U_iU_iᵀ` (`gauge_rmt` SVD + a mean-projector eig). This is
  the object §2 and the §12 reuse-ledger cite, and the one that avoids the circularity above.

- **A2 — decisive null = within-stiff curvature shell, not activation-energy.** The **decisive**
  control becomes `handle_core.band_basis(Q_evecs, r, seed, within_stiff=k_stiff=679)` — a matched-rank
  random frame **inside the top-679 stiff shell** (HANDLE's own null shell). Beating it means `U_bb`
  aligns with the **top-r (most sensitive)** slice of the stiff shell specifically, not merely with the
  stiff shell. Rationale: M0.2 (the shell is curvature, not energy). The spec's **activation-energy
  null** (an explicit energy-matched subspace draw) **and** the **Haar-2048 floor** are retained as
  **secondary** nulls (the energy null still addresses the massive-activation threat T4); the verdict
  is gated on the within-stiff null. All nulls reported at every rung (`feedback_one_sided_thresholds`,
  `feedback_complete_sweep_visualization`).

  Re-labelled hypotheses under A2: **H_identity** = `o(U_bb,U_sus)` beats within-stiff (excess CI-lo>0)
  **and** beats the `U_wr`/`U_unt` reference partners → the backbone is specifically the sensitive
  *top*; **H_shell** (the "boring/energy" middle) = beats Haar-2048 but **not** within-stiff → in the
  stiff shell but not its top; **H_independent** = does not beat Haar-2048.

- **A3 — roster fact fix + frozen 12/12 split.** Spec §4's "12 discovery / 12 confirmation, the HANDLE
  partition" is factually wrong: HANDLE's partition is **6 discovery / 18 sealed (12 scored + 6 VOID)**.
  `U_bb` here is a pure weight-space object (SVD of banked ΔW; no behavioural range gate), so **all 24
  FTs have usable ΔW**. **Resolved:** a frozen, unbiased **12/12** split of all 24 FTs by
  `sha1("conflux_split|"+slug)` rank (first 12 = discovery, last 12 = confirmation), recorded in the
  discovery artifact. Blind-safe because `U_sus` is base-model-only and independent of the FT set.

- **A4 — preflight adapted to the CPU/fp16 path.** The fp16 scratch ΔW cannot reproduce
  `core_uwr_overlap_med` to 1e-6 (HANDLE used fp32 live weights). **Resolved:** the **hard 1e-6 wiring
  gate** reproduces **`haar_p95`** bit-exact (it depends only on the banked Q-evecs + fixed seeds
  `1000+2n+t`, no ΔW); `core_uwr_overlap_med` is reproduced to **fp16-storage tolerance (≤5e-3)** from
  the scratch ΔW via the exact census recipe as a secondary cross-check of the ΔW-loading path.

### M0.4 Execution plan (CPU-only, firewalled)

1. `conflux_disc` (r7i CPU): weight-free dry-run logic gate → preflight (A4) → controls → discovery
   ladder on the 12 discovery FTs → freeze `c_sat`, calibrate nulls, pick `r*`. Writes
   `results/conflux_disc/out/metrics.json`.
2. **[log predictions in this journal — §11 grid — before touching confirmation]**
3. `conflux_conf` (r7i CPU): load frozen `r*`+nulls, compute the single confirmation headline
   `o(U_bb^conf,U_sus)` at `r*`, + Arms D/C/N/B. Writes `results/conflux_conf/out/metrics.json`.
4. `conflux_figures` (r7i CPU): the 6-panel suite from the JSONs (weight-free).

Arm scope notes: **Arm D** per-layer uses per-layer o_proj ΔW (all 18 banked) vs the **single L0**
`U_sus` (only L0 Q is banked) — a "where does each layer's backbone align with the L0 sensitive
subspace" readout; the L0-Q limitation is disclosed. **Arm B** predicts the available banked
behavioural quantity (per-FT `gain_frac`/`stiff_energy_fraction`), not a forgetting battery (none
banked); if no target has range it is reported INSTRUMENT-NULL, not forced.

`c_sat` ceiling (frozen): a rung is **VOID** if the within-stiff null's median `o(null,U_sus) ≥ 0.90`
(a random stiff frame already looks ≥90% like `U_sus` → the rung cannot discriminate identity from
chance). The null's own `o(null,U_sus)` is reported at every rung; a deliberately-saturated null
(r=k_stiff, the whole shell → overlap 1.0) must trip VOID in the dry-run.

### M0.5 Pre-DISCOVERY predictions (locked before ANY data — the strongest pre-registration)

Recorded before the discovery scan runs (`feedback_truth_is_the_win`: whatever lands is a win; the
elegant H_identity is a hypothesis-to-kill). My model, with reasoning:

| Readout | Prediction | Reasoning |
|---|---|---|
| `excess_haar` CI-lo > 0 (beats random floor)? | **YES** (high conf) | CARRY established raw writes sit in the stiff shell (U_wr q̄=0.80); raw U_bb ⊂ that shell → beats r/d. H_independent falsified. |
| `excess_within` CI-lo > 0 (beats within-stiff null)? | **weak YES** (~60%) | Writes likely concentrate in *higher*-curvature directions, not uniformly across the shell — but genuinely uncertain; could be shell-spread. |
| `excess_partner` CI-lo > 0 (U_sus a better partner than U_wr/U_unt)? | **NO** (~65%) | Raw U_bb is a close cousin of U_wr (both raw-write consensus) → o(U_bb,U_wr) likely HIGH → U_wr is a strong partner → U_sus not distinctly better. |
| r* (primary rank) | **20 or 50** | The low rungs are where the within-stiff null is most discriminating (r/679 small). |
| VOID rungs | **r=679 certain; r=350 possible** | The within-stiff null saturates as r→k_stiff (overlap→1). |
| **Verdict** | **H_shell_top_ambiguous** (or H_shell) | Most likely: U_bb aligns with the sensitive top *somewhat* but is not distinct from the write consensus — "the backbone is the write, the write is stiff, but not *specifically* the sensitive-top beyond the write." The clean H_identity lands elsewhere. |
| Arm C: is U_bb the carrier? | **NO** (bb_carrier low) | SPECTER census: the spikes identify with nothing (incl. U_wr); U_bb≈U_wr should not be the top-8-spike carrier. |
| Arm B: backbone-membership predicts behaviour ≥ susceptibility? | **comparable / weak** | No strong prior; off-U_bb and off-U_sus energy are correlated (both stiff-shell). |

If H_identity *does* land (U_bb beats within-stiff AND beats U_wr/U_unt), that is the surprising
unification — and it will have survived the null built to kill it, so it earns the claim.

---

## M1 — discovery scan (conflux_disc @ i-08f3f75c, 2026-07-14; results/conflux_disc)

Gates all green: DRY-RUN 19/19; **PREFLIGHT haar_p95 Δ=3.5e-18 (bit-exact) + core_uwr Δ=1.5e-5
(fp16)** — the overlap wiring reproduces HANDLE exactly and the scratch ΔW equals HANDLE's data.
Controls: wiring `o(U_sus,U_sus)=1.0000000026` ✓; split-half raw-U_bb stability 0.158 (r20) / 0.243
(r50) — a real shared object (≫ 0.010 Haar floor) but **far more diffuse than HANDLE's Q-projected
census (0.83)**, exactly as the raw non-circular estimator predicts.

Frozen split (12/12, sha1): disc=[ai2d,coco35l,infovqa,nlvr2,okvqa,rsvqa-hr,rsvqa-lr,science-qa,
stvqa,textcaps,vizwizvqa,vqav2]; conf=[aokvqa-da,aokvqa-mc,cococap,docvqa,gqa,ocrvqa,refcoco-seg,
scicap,screen2words,tallyqa,textvqa,widgetcap].

**Discovery ladder** `o(U_bb,U_sus)` vs within-stiff null (both o(U_bb,·)); excess_within = diff:

| r | o(U_bb,U_sus) | within-null | excess_within | void |
|---|---|---|---|---|
| 5 | 0.052 | 0.0026 | +0.050 | no |
| 10 | 0.042 | 0.0058 | +0.036 | no |
| 20 | 0.033 | 0.0123 | +0.021 | no |
| 50 | 0.040 | 0.0308 | +0.009 | no |
| 150 | 0.092 | 0.0887 | +0.003 | no |
| 350 | 0.202 | 0.1954 | +0.006 | no |
| 679 | 0.356 | 0.356 | 0 | **VOID** (whole shell) |

**r\* = 5** (smallest rung clearing within-stiff excess CI-lo > 0; CI [+0.0078, +0.0478]).
excess_haar CI [+0.0084, +0.0476] (beats the random floor). So U_bb *does* lean toward the sensitive
TOP beyond a random stiff frame — strongest at low rank, decaying to ~0 by r=150.

**The decider — reference partners at r=5:** `o(U_bb, U_wr)` = **0.501**, `o(U_bb, U_unt)` = 0.0035.
So **excess_partner = 0.052 − 0.501 = −0.449** (U_wr is a ~10× better partner than U_sus). The energy
null (0.0027) and Haar floor (0.0025) are both beaten too, so the top-lean is not an energy artifact.

**Discovery landscape verdict: H_shell_top_ambiguous** — the shared backbone is the **consensus
write** (o=0.50 with U_wr), not the sensitive subspace (o=0.05 with U_sus). It leans slightly toward
high-curvature directions (excess_within>0, consistent with CARRY "writes are stiff") but is
emphatically **not** U_sus. The elegant H_identity is disconfirmed by the very null built to kill it.
This matches the pre-registered prediction (M0.5). The sealed confirmation now re-tests at r*=5.

---

## M2 — sealed confirmation + arms (conflux_conf @ i-0ea65151; results/conflux_conf)

**Headline (single sealed test at r*=5): `o(U_bb^conf,U_sus)` = 0.0574, verdict H_shell_top_ambiguous,
seed-stable.** excess_within CI **[+0.0105, +0.0523]** (beats the decisive null), excess_haar CI
**[+0.0111, +0.0526]**. Partners: U_wr=**0.4439**, U_unt=0.0454 → excess_partner=**−0.387**. Energy
null 0.0076 (excess_energy +0.050). Cross-half 12/12 U_bb stability 0.264. The confirmation ladder
reproduces discovery rung-for-rung. No winner's curse (o_real 0.057 ≥ discovery 0.052).

Arms: **C** bb_carrier=0.065 (not the carrier), sus_carrier=0.404 (U_sus partly is), triple=0.055.
**N** off-U_sus energy 0.943, sink-mass 0.093 (residual is write, not sink). **B** ρ(off-U_bb,gain)=
−0.42 vs ρ(off-U_sus,gain)=−0.245 (backbone predicts ≥ susceptibility; n=12, suggestive). **D** L0
excess +0.054 (max), L7 +0.004 (min), L16 +0.030 — early+late, bounded by L0-only Q. **T4 sink
quotient**: excess_within +0.056 after removing massive-activation coords → not a gauge artifact.

**Bootstrap-bias note (caught + reported):** the full-sample point excess (0.054) sits just above the
FT-resampled bootstrap CI upper (0.052) — the mean-projector overlap is downward-biased under FT
resampling; the CI is the conservative interval (CI-lo +0.011 > 0 regardless). Fixed the fig-2
errorbar to center on the bootstrap median (a negative-yerr crash on the first figures run).

### Prediction grid (filled at unblinding) — 7/8 exact, r* landed lower

| Readout | Predicted | Landed (sealed) |
|---|---|---|
| excess_haar CI-lo > 0? | YES | **YES** [+0.011,+0.053] |
| excess_within CI-lo > 0? | weak YES | **YES** [+0.011,+0.052] |
| excess_partner CI-lo > 0? | NO | **NO** (−0.387) |
| r* | 20 or 50 | **5** (near miss) |
| VOID rungs | 679 (maybe 350) | **679 only** |
| Verdict | H_shell_top_ambiguous | **H_shell_top_ambiguous** ✓ |
| Arm C: U_bb the carrier? | NO | **NO** (0.065) |
| Arm B: backbone predicts ≥ susceptibility? | comparable/weak | **backbone slightly better** |

**CONFLUX closeout.** The shared fine-tune backbone is the consensus **write**, not the sensitive
subspace; it leans weakly toward the top-few sensitive directions but is a write-shaped object. The
H_identity unification is disconfirmed. The result clarifies HANDLE's "distinct backbone" as a
Q-projection artifact (see result R9). Boundary/diagnostic — does not clear the IFF bar; reported as a
boundary. Full writeup: `2026-07-14_conflux_result.md`.
