# SPECTER — execution journal (live)

Spec: `2026-07-11_specter_spec.md` (authored 2026-07-11; freeze pending §0.5 executor items).
Branch `science/specter`, worktree `../ntm-frozen-gemma-specter`. All GPU/CPU compute via `pg`
(AWS us-east-1, fuelos); nothing runs on the laptop but py_compile + docs + git.

Format: E<N> — dated entry at every milestone (dispositional-journals rule: append at every
milestone, never in batch).

---

## E1 — 2026-07-11 — worktree + base-commit note (pre-freeze)

- Created `science/specter` from `science/atlas` tip **40883fc** (recomputed per §0's own rule:
  "`git rev-parse science/atlas`; expected c176cfb, never transcribed into a rule"). The tip
  moved past the spec's expectation by exactly one commit (40883fc, the ATLAS result-doc
  teaching edition — docs only, no code/artifact change). Verified `git log c176cfb..40883fc`
  touches `studies/` only. Proceeding on 40883fc; this entry is the §0.5-dated record.
- §0.5 code-surface re-verification at the new tip: `inherit_pg1`, `bispec_core`, `atlas_core`,
  `atlas_fit`, `atlas_bingham` all present; line counts drifted (bispec_core 1193, atlas_core
  839 — growth is ATLAS-closeout additions), every named function re-located. Details in E2
  after implementation binds to them.
- Execution plan (spec §9 order): offline D-suite + manifests (r7i CPU via pg) → freeze tags →
  Gate-0 → Arm O(L0) → C-1 (MDE) → offline C/K → S, H, O(L8/L14), B → M fit/freeze → M sealed
  (once) → unblind → critic → registries.

## E2 — 2026-07-11 — implementation complete; §0.5 amendments A1–A6 (pre-freeze, dated)

Code: `infra/pg/specter_core.py` (GGN-vp torch.func + manual double-backprop fallback, streaming
Fisher product, envelope maps E_ω, fp32 full-reorth Lanczos, eigengap-cluster spike stability,
spectral-completion q̂, K-FAC pullback, all §6 adjudicators each with ceiling/VOID + failure
branch); `jobs/_specter_shared.py` (freeze-assert, `specter|` salt, StageTimer gpu_seconds +
pre-green assert, operator-batch builders mirroring `_ppl_blankimg` + PaliGemma suffix
teacher-forcing); drivers `specter_{dryrun,gate0,o,c,k,s,h,m_fit,m_sealed,b}.py`;
`scripts/specter_check_freeze.py`. All py_compile-clean; nothing has run yet.

Schema recon against the tree + S3 layout produced six **pre-freeze amendments** (each is an
executor resolution of a spec assumption that the artifacts contradict or under-specify —
decided now, before any tag exists):

- **A1 (Σ_y not banked).** Spec §3.1/§8 says Arm K's Σ_y are "the banked Grams
  (`results/bispec_w`)" — bispec_w banked only per-band METADATA (ranks/energy), no tensors
  (verified: `bispec_w.py` writes metrics.json only). Arm K re-harvests the Grams with the
  bispec_w hook recipe (uncentered x.T@x/n fp64, q_proj-input = attn space, gate_proj-input =
  mlp space) on its own operator batch; harvest conventions disclosed in its artifact.
- **A2 (Arm K estimator made concrete).** "Stiffness-quantile overlaps" left the form of the
  per-object stiffness under-specified. Frozen: residual-space objects (U_unt_residual, U_wr
  o/down, task footprint, v₁) score q̂(u) = uᵀF̂_dc(L0,ppl)u via the spectral completion, gated
  by a 32-probe direct-quadform fidelity ρ; input-space objects (U_unt_qk) score yᵀΣ_y y.
  R-K1 headline = U_unt_residual's F̄-quantile. K-FAC gate as specified (32 direct weight-GGN
  products, 2 layers, q_proj).
- **A3 (banked-cell realized directions are irreproducible).** `_atlas_shared.grammar_cell_ctx`
  seeds via `abs(hash(cell_key))` — PYTHONHASHSEED-dependent, so ATLAS corpus cells' realized
  draws cannot be regenerated post-hoc. M4's q(cell) for banked/enumerated cells therefore uses
  the EXPECTED functional over the construction's draw distribution (tr(H_ω P_b)/k_b per
  sub-band — exactly the spec's own white-cell example); SPECTER's realized-direction cells
  (Arm S spikes) use the realized completion. No SPECTER code seeds via hash().
- **A4 (C-1 legs + C-3 recomputation frozen).** ppl leg = the 6 unique coherent vectors
  (3 benign-disc + 3 mid-disc, discovery measurements; sealed-mid re-measures the same three
  vectors — ATLAS R5); vqa leg = all 9. C-3 comparison ratios recomputed from parent cells on
  log(1+Δppl) means at BOTH sites (program damage scale; atlas_t's banked L14 ratio is already
  log1p, its L0 import was raw-dppl — recomputing both on one scale is the firewall-consistent
  choice, and they are comparison points, never pass/fail cuts).
- **A5 (gpu_seconds is new).** grep over the whole repo: NO job logs gpu_seconds — the ATLAS
  "spec promise" was never implemented. SPECTER's StageTimer + pre-green assert introduces it.
- **A6 (base tip).** science/specter branched at 40883fc (= c176cfb + one docs-only commit);
  §0's own recompute rule followed.

Frozen protocol details bound in code (E3 will carry Arm O's realized numbers): operator
batches A=24/loss (A1/A2 = 12+12), B=12, wikitext windows T=512 (invcore construction) + VQA
teacher-forced majority answers, discovery half only; Lanczos m=72 (restart m=144 once),
convergence = top-8 residuals ≤ 0.1·λ₁; held-out Rayleigh on stable clusters within top-16;
white = sign-sets (211, 212), agreement row = top-8 cluster-span overlap; traces 16 sub-bands ×
8 probes; R(site) = tr(H_dc)/tr(H_white); radial census bulk = the AM-6 coherence-matched
tangential twin (construction-matched reference); key-coherent census bulk = Haar-dc at k_proj;
Arm S promotion = stable spikes pooled over (mode, loss) at L0, dedup |⟨u,u'⟩|>0.9, top-8 by
λ; Arm H adjudicated on the max-G row; Arm B rungs r·E_max(25), r ∈ {.05,.1,.2,.3,.5,.7},
5 draws.
