# XGEN install-carrier f_perp on PG1 — lab journal (live; RESEARCH_INDEX §5.2)

Does the W15 install-carrier **out-of-span** (f_perp = 0.81 on PG2 / Gemma-2) replicate
cross-generation on **PG1 / Gemma-1**? The XGEN result flagged this explicitly: V2 measured the
**raw-ΔW** out-of-span (W12 object, at-null, replicates) but **NOT** the install-gradient carrier
(W15 object) — "the deferred install-gradient Phase-2."

## ⚠️ FIREWALL (memory `reference_fperp_two_objects` — the two-f_perp trap)

There are TWO f_perp objects; conflating them is the documented XGEN error:
- **W12 raw-ΔW** `gain_routing.decompose` out-of-span (PG1: 0.867 ≈ null 0.875 → at-null). **Already
  measured** by XGEN V2; replicates.
- **W15 install-gradient** f_perp = `grad_out_of_span_frac(∂RefCOCO-CE/∂W, U, V, R_eff)` against
  W_before's span. The cotangent/gradient object. **This is what §5.2 measures.** NEVER numerically
  transport the W15 PG2 0.81 to PG1 — compare the **verdict** (out-of-span-enriched vs at-null) only.

## 2026-06-17 — build + smoke

**Recipe (mirrors `w15_retention`):** `G_install = decoder_weight_grad(pg_before, refcoco_ce)` at
W_before (base gemma-2b decoder); per rectangular decoder matrix, `svd_fp64(W_before) → U,V`,
`R_eff = effective_rank_energy(s)`, `f_perp = grad_out_of_span_frac(G, U, V, R_eff)`; pool over
rectangular matrices vs a **dim-counting null** (f_perp of a random Gaussian gradient at matched
shape/R_eff — isotropic, so out-of-span = pure dimension count).

**NEW** `infra/aws_pg/jobs/xgen_install_fperp.py` + `build_before_after_pg1` (the one new piece: a
PG1 analog of `diff_harvest.build_before_after` — PaliGemma-1 + base gemma-2b decoder swap via
`contrast_a1._lm_swap_state_dict`, keeping vision/projector/embed, with the same fail-loud leak
gates). All cross-module refs resolve at import. Smoke `i-092c27738f69f7a6a` (L40S, grad_n=16)
launched to validate the PG1 build + RefCOCO gradient + f_perp on real weights — the build is the
risk (PaliGemma-1 LM ↔ gemma-2b key alignment, like the own-embed namespace fix). **Result: PENDING.**

**Verdict rule (pre-stated):** f_perp(install) rect-mean vs PG1's own dim-counting null —
`> null + 0.02` ⇒ OUT-OF-SPAN-ENRICHED (W15-like carrier, generation-invariant); `≈ null` ⇒ AT-NULL
(install gradient out-of-span is just dimension-counting, not an enriched carrier on Gemma-1).

### Smoke-1 (`i-092c2773…`): build + gradient VALIDATED, timed out in my null

PG1 before/after built clean (decoder Δ=0.268 — `_lm_swap_state_dict` aligned PaliGemma-1↔gemma-2b,
no namespace issue); install gradient computed on all 126 Gemma-1 decoder matrices (refcoco_ce=17.28).
Timed out (exit=137, 53min) in the per-matrix loop — my dim-counting null did a `QR(16384²)` per MLP
matrix. **Fix: analytic null** `E[f_perp] = 1 − R²/(out·in)` (isotropic random gradient; UᵀGV
rotation-invariant → top-R×R block holds R²/(out·in) of the energy). Removes the bottleneck.

### Smoke-2 (`i-0606a5d3…`, exit=0, grad_n=16): PRELIMINARY → AT-NULL

f_perp(install) rect-mean = **0.9056**, dim-counting null = **0.8885**, enrichment **+0.0171** (< the
0.02 edge) → **AT-NULL** (90 rectangular / 126 matrices). The install gradient's ~91% out-of-span is
**dimension-counting** (the top-R_eff span is a small fraction of the rectangular MLP matrices), NOT a
specially-enriched carrier on Gemma-1.

**Caveats before any cross-gen claim:** (1) smoke gradient is noisy (grad_n=16) → full run grad_n=256
for the robust number. (2) **Firewall — must check W15's OWN null:** was PG2's install f_perp 0.81
*enriched vs PG2's dim-counting null*, or also at-null? If PG2 was at-null too → PG1 AGREES (install
gradient at-null both gens; "out-of-span carrier" was dimension-counting). If PG2 was enriched → PG1
DIFFERS (carrier not generation-invariant). **Checking W15's null + running full.**
