# The measured facts every invention must stand on (from HUMBOLDT + the 5-program arc)

F1. core32: per-layer 32-dim residual-stream subspace; ALL gradient fine-tunes avoid it
    (house 24 strongly; 8 external weakly 0.6–0.9x chance). Mechanism: Adam second-moment
    suppression (TENANT). SGD moves it 16–22x.
F2. core32 ≈ ~100 specific coordinates (max e_i projection 0.72–0.95). Probably = the
    literature's outlier dimensions (UNTESTED, cheap).
F3. core32 is load-bearing: removal +49 ppl. But ADDITIVE noise inside it is harmless
    (B4: at max tested ε, disturbance ≤ random twin). Content critical, channel robust.
F4. core32 carries 14–21% of activation energy (10x chance) in every lineage model.
F5. anti32 highway: rank-≈8 in write energy, generic position, ALL gradient training from
    any org concentrates there (2–6x), MOST noise-fragile subspace (3–4x random damage).
F6. Highway explanation exists (AGA / activation-covariance spiking, arXiv 2605.16600):
    input-side update structure inherits residual covariance, objective-agnostic.
F7. ICL activation shifts land in core32 at 3–5x chance, grow with shots; highway gets none.
F8. π0 packs up to 54% of image-token energy into core32 (layer 7); PG1 family has the
    opposite sign. π0 = the model that lost multimodal readouts.
F9. Projection-profile correlation = lineage fingerprint (r=1.000 shared checkpoint;
    0.79–0.89 same recipe class; ~0 for weight-surgery model).
F10. Low DOSES of the suppressed core motion IMPROVE task accuracy (+0.02, REFEREE);
     large doses destroy (ppl 25→2014); collateral ~ motion^1.4.
F11. Core learned in pretraining (chance alignment to init structure). Inherited through
     PG1 lineage (CORE-PROVENANCE C6b).
F12. Basis bank is tiny: 18 layers x 2048x32 fp32 ≈ 4.7 MB/type. Exact split
     W = (WU)Uᵀ + (WU⊥)U⊥ᵀ.

Design axes to force diversity of ideas:
 A. WHO acts: optimizer / architecture / serving system / auditor / robot lab.
 B. WHEN: pretraining / fine-tuning / inference / post-hoc.
 C. WHAT is exploited: avoidance (F1), coordinate identity (F2), noise robustness (F3),
    highway universality (F5), ICL–core link (F7), fingerprint (F9), low-dose gain (F10).
