# Synthesis — ranked by (evidence in hand) x (upside) / (first-test cost)

TIER 1 — the measurements already did half the work:
  3.3 Context burning (576-param adapters)     — F7 + F1; ~1 GPU-h; also causally tests F7
  3.1 Geometric replay (anchor, no data)       — F8 + mission-central; few GPU-h
  4.2 FT-proof watermark                       — F1 + F3 are exactly the two needed props
  2.1 Universal-basis delta compression        — F5; CPU-only first estimate from A4 data
  4.1 Paternity scan at HF scale               — F9 already caught one in the wild

TIER 2 — strong story, one unknown each:
  1.1 Frozen-GaLore                            — unknown: per-step vs accumulated geometry
  2.3 Highway-aware merging                    — unknown: collisions really sign-conflicts?
  3.4 Adapter stacking non-interference        — depends on 3.3 working
  2.2 Conservedness quantization + shared codebook — unknown: list identity across FTs
  1.2 Let-it-breathe Adam                      — REFEREE dose transfer to optimizer form

TIER 3 — wild, cheap enough to try for joy:
  4.4 Intercom side channel
  4.7 ICL amplifier
  1.3 Skeleton-first curriculum (checkpoint analysis first)
  1.4 Core transplant at init
  2.5 32-number distillation
  4.6 Core-relative reference frame
  4.5 Basis cards standard

Cross-cutting note: 3.3 + 3.4 + 2.1 compose into ONE serving story:
base (quantized, 2.2) + per-task highway coefficients (2.1) + per-user burned core vector
(3.3), all provably non-colliding (F1) — a complete multi-tenant stack from one 5MB basis.

Confounder to carry into every test: core coords ≈ outlier dims (F2 open). If yes, some
effects may be "outlier channel" effects wearing our name — run the list comparison FIRST
(it is free) so every later result can be scoped correctly.
