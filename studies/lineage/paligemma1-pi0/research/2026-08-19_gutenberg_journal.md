# GUTENBERG — execution journal

Live from 2026-08-19. Prereg: `2026-08-19_gutenberg_program_spec.md` (freeze tag pending
`gutenberg-freeze-v1.0`). Worktree `../ntm-frozen-gemma-gutenberg`, branch `science/gutenberg`.
Every number cites its artifact; none is carried from prose.

## 2026-08-19 — S1 open: ledger re-verification (pre-freeze)

What changed: the §8 reuse ledger was re-verified at the artifact, and the findings forced
twelve pre-freeze amendments (spec §0.5). The load-bearing ones:

- `energy_matched_subspace` surface verified at `infra/pg/conserved_core_probes.py:237`
  (tol/max_resample as specified; the silent closest-attempt fallback is real — the caller-side
  realized-energy assert in `v1_ablation.py:239-242` is the standing mitigation and is kept in
  every GUTENBERG use).
- The 24-FT invariant-core banks EXIST banked: `results/copernicus_a1_banks/out/a1_banks.npz`
  (n_ft=24, k_grid incl. 32, core=bottom-k of q_proj consensus Gram, per-bank sha256;
  manifest_sha256 ca2aa04b…). GB-A/GB-1 consume them; no 24×12GB Gram rebuild.
- The `amundsen_reader_gain.json` generator was NEVER COMMITTED (commit 1589038a holds only
  artifact + journal). GB-2 is NEW code behind a g2b reproduction gate (AM-0.5.4).
- Instrument-identity confound FOUND in the draft's chain: FUNC (§2) ablates q+k inputs
  (`invariant_core_func.py:227-233`); AM-1/1b/3 (§3–4) ablate q-in only (`v1_ablation.py:134`).
  Recorded as AM-0.5.6; GB-1 gains a q+k bridge rider; GB-6 must site-tag every cost.
- 14B energies for anti32/bottomsigma32/topsigma32/topenergy128 exist NOWHERE (checked
  `amundsen_am1_arm_shares.json`, act gate, S3) — GB-3's payload extended to measure + bank them
  (AM-0.5.5), which is what makes GB-4 possible.
- Census banks verified on S3: g2b (36 files, 18L × core/anti) and 14B prefix present.
- `am1b_spectral.json` manifest + `shackleton:v1-14b` ECR image are GB-3's environment-identity
  substrate; image availability check delegated to the infra agent (BLOCKED-WITH-UNLOCK if gone).

Why: reuse-ledger row "REUSED | verified" means exists, not works (MENDEL lesson); every row was
re-opened.

Open: implement gutenberg_core + jobs, dry-run gates, freeze tag, dispatch (GB-3 rental first).

Director predictions already registered in spec §7 pre-freeze; executor adds none.

## 2026-08-19 — freeze + S1 dispatch + first verdicts

FROZEN: `gutenberg-freeze-v1.0` @ 8e0abed2 (dry-run gate 19/19, policy tests 24/24, ledger table
updated in-spec). Dispatch: GB-3 infra agent (vast; ECR image verified, reaper redeployed with
gutenberg_ prefix, EC2 preflight in flight), pg jobs GB-A/GB-2/GB-1.

**Process defects caught and fixed (wins of the process, reported in full):**
1. Three concurrent `pg run` launchers race on /tmp/pg_code.tgz (IncompleteBody on code upload) —
   the "one launcher at a time" memory rule violated; relaunched serially with --detach.
2. First-launch jobs died at the END on `copernicus_core.provenance()` (git absent on instances —
   the MENDEL aggregation-block lesson recurring in the job shell, which the weight-free dry run
   does not execute). Fixed: launch-time stamp file `infra/pg/gutenberg_provenance.json`,
   fail-loud reader in gutenberg_core. GB-1's first instance killed before wasting its run.
   Fresh prefixes used (stale-STATUS gotcha). Cost of both defects: ~$0.15 of CPU time.

**GB-2 instrument VALIDATED before the crash: the g2b reproduction gate PASSED (153 checks)** —
the NEW reader-gain code reproduces the banked `amundsen_reader_gain.json` table (deterministic
rows rel<=1e-3; fresh haar within ±10%). AM-0.5.4's gate is discharged; 14B table in flight (v2).

**GB-A [THE MDE] BANKED: DISTINCT.** median Jaccard = 0.0586 (frozen bar: >=0.5 SAME-OBJECT,
<0.3 DISTINCT), rotation-null median p95 = 0.0080; ALL 18/18 layers above the per-layer null p95
(0.0085); depth trend 0.03 (L1-L5) -> 0.145 (L17). Reading: the 24-FT invariant core and the g2b
census core are DISTINCT objects sharing structure ~7x beyond chance. The paper takes the
MULTI-SUBSTRATE structure; every number gets substrate-tagged in GB-6. Director prediction
(DISTINCT, p=0.6) LANDED. Artifact: `results/gutenberg_gba_v2/out/gutenberg_gba_overlap.json`
(a1 bank hashes verified in-job against manifest ca2aa04b).

**GB-B re-derivations (artifacts, not prose):**
- A1 existence row: draft's "75/75, z≈−412" is WRONG — the artifact
  (`2026-06-13_invariant_core_full2_partial.json`, recomputed from verdict_by_k) gives
  **79/79 BEYOND_NULL_below at every k** (mean z: −385.6 @k8, −535.1 @k32, −758.9 @k128);
  "−412" is row0's single-matrix z (q_proj L0 k8 = −411.8). GB-6 fixes §1 + A1.
- A2 "114× mid-σ" row: 114 is `q_vs_k_same_layer_overlap_x_random_k8` (triv artifact) — a
  q/k-SHARED-band statistic, not a mid-σ one. Mid-σ evidence = σ-ratio 0.651/0.824/0.911
  (k8/32/128) + top-overlap below random 27/36 @k32. GB-6 relabels.
- A3 FUNC row: +49.138 / +2.063 / +1.106, ratios 23.82×/44.43×, base ppl 22.4258, BH p=0 all
  VERIFIED at `results/invcore_func/out/invariant_core_func.json`. BUT "17/18 layers" is the
  ENERGY-CARRIER count (L0 the lone inert; ratios 2.5–7.0× at k=128) — the cost was measured
  whole-decoder, not per-layer. GB-6 rewords §2.
- λ32/λ31 knob row: NO column-side artifact exists (only row-side λ33/λ32 = 1.001–1.023,
  b1_rowside doc). `gutenberg_gbb_spectrum` job written to bank the true consensus-Gram spectrum;
  dispatch when Standard quota frees; fallback = scope the §E sentence to the row-side artifact.
- ERLANGEN delivery pair 16.25×/0.201×: lives in the post-critic ERLANGEN result doc with CIs;
  measured on the FRESH 5-FT core (erlangen_basis scope field is explicit: "NOT the 24-child
  invariant core"). Pre-specified response taken: GB-6 scopes the §C sentence to same-class
  consensus cores and cites the 5-FT provenance.

**GB-C BANKED** (`2026-08-19_gutenberg_gbc_priorart.md`): NO-SCOOP on the inversion (4 query
families, 3 nearest works distinguished); Chen et al. Thm 2 quote captured (naming note stands);
2608.05136 + OrthoAdam both NO-SCOOP; "HOPE (Mobahi & Bartlett)" EXISTS (arXiv:2607.21366) but is
deletion-instrument prior art, not optimizer geometry — re-scope or drop; Puccetti title
corrected; structural-origin cluster = arXiv:2605.06611 (+survey 2604.10098, anatomy 2603.05498).

**GB-D findings so far (g1_metrics verified):** G1 HAS RUN (MIXED; AM-1 target critic CONFIRM;
"VOID token must travel") — draft gate §F.1 is satisfied, drop its †; estimator declaration
verified (per-window 4.97 vs corpus 5.95 — draft §3 quotes per-window, and A5's positive-control
number 103.58 is CORPUS-aggregate while the contrast is per-window: GB-6 states both); MN-6
verdict LORA-RESPECTS-CORE at artifact (40 adapters, 4320 cells; sink-below-energy-control delta
−0.0128, CI clear of zero) — the exact "39/40" per-adapter count needs the mn6 atlas recompute at
GB-6 write time.

Open: GB-1/GB-2 v2 in flight; GB-3 preflight on EC2; GB-D full-sentence sweep in GB-6's pass.
