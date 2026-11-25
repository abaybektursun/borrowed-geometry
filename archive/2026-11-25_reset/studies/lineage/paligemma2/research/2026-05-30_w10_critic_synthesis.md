# W10 vision-mechanism — adversarial critic synthesis

Run **before** writing the result verdict (project discipline; W6/W9 pattern). Four skeptic
lenses on a **different base model** (Sonnet) + a synthesis pass, over the real frozen numbers.
Raw output: [`2026-05-30_w10_critic.json`](2026-05-30_w10_critic.json).

The critic **prevented overreach** and reshaped the verdict. Headline corrections it forced:

1. **Repudiate the "bridge-installs" label.** `w10_locus.py` coded `jump>0 → bridge-installs`; that
   is a one-sided coding artifact. The Λ jump (0.0055) sits inside heavily **overlapping CIs**
   (pre 0.0564–0.0748, post 0.0613–0.0806) with no permutation/paired-bootstrap test → **no
   detectable jump**. Λ is **inconclusive on the decisive cut**, not confirmatory.

2. **Λ anchor is misspecified → underpowered.** The mean-PG2-`embed_tokens` phrase anchor is a
   context-free bag-of-tokens rep, not the in-context geometry the projector was trained against;
   it floors both lifts (matched cosine ~0.28 ≈ weak) and destroys the power to separate
   H_already-readable from H_bridge-installs.

3. **τ is confounded — supports neither sense.** The −0.0379 differential is produced by ≥3
   confounds all deflating SigLIP: ambient-dim SNR dilution (1152 vs 768 ≈ 0.04 by geometry
   alone — comparable to the whole effect), divergent image processors (C1), and DINOv2 being a
   **non-neutral** floor (Platonic over-alignment, not a text-blind null). τ<0 is consistent with
   "SigLIP at least as text-aligned as DINOv2"; it is **not** evidence SigLIP is/ isn't born
   text-special. The code's "sense" label is premature and dropped.

4. **ρ_novel^vis ≈ 0 licenses only "no new *sparse-codeable* directions."** FVU 0.18–0.22 (2–4×
   worse than W9's 0.04–0.11) leaves 18–22% of Δa_vis — any dense spectral re-weighting —
   unobserved, with **no R_KL behavioural bound**; the N3 floor (0.39) is ~half W9's; the
   cross-check survivors (1–5/256) are **indistinguishable from the BH-FDR null ceiling (~0–5)**,
   not "confirmed zero." So: "no new sparse directions," **not** "vision tower unchanged."

## Adjudicated verdict

**Controlled NULL on mechanism; positive only on preservation.** Exactly one positive structural
finding (sparse preservation, ρ_novel^vis at floor — the instrument trinity passed cleanly so this
null is trustworthy) and two null/anti-null findings (Λ jump non-significant; τ confounded). The
"preserved + already-readable" narrative requires both legs positive and is **NOT licensed**.

| hypothesis | status |
|---|---|
| H_vision-repurposed (PG installs new vision features) | **REJECTED** (ρ_novel^vis at floor, width+seed-stable) |
| H_bridge-installs (alignment jumps at the projector) | **REJECTED** (no detectable jump) |
| H_already-readable (SigLIP born text-aligned) | **UNRESOLVED** (Λ underpowered; τ<0 inconsistent with its premise but confounded) |
| mechanism of "translation" / why vision is reusable | **H_null** — not identified; preservation ≠ reuse mechanism |

**Enrichment standing:** no confirmatory weight; cannot overturn or anchor A1/A2. The S̄_A=0.93
reuse figure is *consistent with* preservation but **not established** by this experiment — the
unbounded dense-reweighting gap sits exactly where S̄_A could be driven.
