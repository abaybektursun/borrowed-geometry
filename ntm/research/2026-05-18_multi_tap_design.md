# Multi-tap substrate architecture — response to [R2] L42 finding

**Date:** 2026-05-18
**Status:** Design only, depends on [R3] P1.1b confirmation
**Parent decision**: [D1.1] (now two-track after [R2])

---

## Why multi-tap now

[R1] P0.1: L24-L29 hosts copy-primitive named heads. Token-level mechanism preserved on robot text. **L26.28 climbed to rank 1.**

[R2] P1.1: L42 has 50% higher cross-sentence variance than L24. Scene/goal-level separability peak. **L24-L29 ranks only 6th.**

Two findings, two axes. Question: are they **independent** (different primitives) or **redundant** (deeper is just better)?

If independent → multi-tap architecture captures both. If redundant → use whichever wins on actual VLA task.

P1.1b will inform: if L42-L47 contiguous slice retains its lead, single-band shift is justified. If L24-L29 catches up, single-band L24-L29 still works.

This doc designs the multi-tap option in case it's needed.

---

## Architecture sketch

```
INPUTS:
  vision tokens [B, T_vis, 5376]   ← from native Gemma 4 vision tower
  state tokens [B, T_state, 5376]  ← from linear projection of proprio
  action tokens [B, T_act, 5376]   ← from FAST+ + linear embed (autoregressive)
  ─ concat → x [B, T, 5376] where T = T_vis + T_state + T_act

MULTI-TAP SUBSTRATE:
  ┌─────────────────────────────────┐
  │ Frozen Gemma 4 31B  (layers L0-L23 not used) │
  │                                                │
  │   Embed × scale                                │
  │       ↓                                        │
  │   Skip layers L0-L23 (no compute)              │
  │       ↓                                        │
  │   Run L24-L29 ──► tap_24 [B, T, 5376]          │
  │       ↓                                        │
  │   Skip L30-L41 (no compute)                    │
  │       ↓                                        │
  │   Embed × scale (re-injection)                 │
  │       ↓                                        │
  │   Run L42-L47 ──► tap_42 [B, T, 5376]          │
  └────────────────────────────────────────────────┘

CONCAT:
  combined [B, T, 10752]  ← tap_24 ⊕ tap_42

PROJECT:
  Linear(10752 → 5376) [B, T, 5376]  ← trainable

ACTION HEAD:
  Linear(5376 → fast_vocab) ── action token logits
```

### Key engineering challenges

1. **Re-injection for L42 tap.** Naive: pass embeddings to L42 directly (skip 0-41). This is what paper does for L24 (skip 0-23). Same pattern, same justification (paper §3.2: "single-layer L24 488M frozen works").
2. **Independent or sequential?** Two options:
   - **Parallel taps**: both L24 and L42 see raw embeddings independently → 2× forward pass through embedding scale
   - **Sequential taps**: L24 output → fed back to embedding-equivalent → into L42 → tap L42 too
   - Parallel cleaner, matches paper's slice-isolation pattern
3. **Linear projection 10752→5376** adds ~58M trainable parameters. Still tiny vs 2.93B frozen.
4. **Memory cost**: 2× forward through 6L slices = 2× the activation memory of single slice. Fits comfortably on H200 (141GB).

---

## Alternative: cherry-picked head selection

Instead of two contiguous bands, pick best heads from each layer.

- L24-L29 top-10 robot heads from P0.1: L24.17, L24.9, L25.29, L26.28, L25.26, L25.14, L24.19, L24.25, L26.8, L27.21
- L42 layer: would need P1.2 head-level probe to know which heads matter

Architecture: per-head routing (paper's `src/per_head_extractor.py` already implements this for L24-L29).

**Pros**: extremely sparse, maybe 50-100M trainable + frozen heads × ~488M each
**Cons**: requires per-head probing in MULTIPLE layer bands ($5-20 more probe spend)

---

## Decision matrix

| Architecture | Trainable | Frozen | Forward FLOPs | Complexity | Risk |
|---|---:|---:|---:|---|---|
| Canonical L24-L29 (paper default) | ~500K | 2.93B | 1× | Lowest | Known to work (paper) |
| L42-L47 single-band | ~500K | 2.93B | 1× | Lowest | Untested but P1.1 suggests stronger |
| Multi-tap L24+L42 (parallel) | ~58M | 5.86B | 2× | Medium | Captures both axes, double cost |
| Cherry-picked heads (per-head router) | ~50-100M | varies | 1× | Highest | Sparse + powerful but more probing first |

---

## Recommendation by P1.1b result

| P1.1b outcome | Action |
|---|---|
| L42-L47 contiguous > L24-L29 contiguous | Shift single band to L42-L47, test on P-Baseline |
| L24-L29 contiguous catches up | Keep L24-L29, document P1.1 single-layer artifact |
| Both bands roughly equal | **Run multi-tap P-Baseline experiment** — if multi-tap > both single bands, win on architecture |
| Both bands underwhelming | Try broader L30-L47 band (10L slice) |

---

## P-Baseline modification if multi-tap is chosen

P-Baseline design doc currently assumes single-slice. Multi-tap variant:
- 2x forward pass per training step → ~2x training time per epoch
- Linear projection 10752→5376 ≈ 58M params (trainable)
- Same FAST+ output head
- Same LIBERO data pipeline

Compute estimate: ~$60-80 for multi-tap P-Baseline (vs $30-40 for single-slice).

---

## Next steps (conditional on P1.1b)

- If single-band shift to L42-L47: update [D1.1] → "L42-L47", proceed with original P-Baseline design
- If multi-tap: extend `src/vla/models/vla_thin.py` skeleton with `MultiTapGemmaSlice` (paper has `MultiTapGemmaSlice` already at `src/backbone.py:579` — extend, don't reinvent)
- If unclear: run cheap P-Head42 ($0.50, in flight) to see if L42-L47 hosts copy heads too

---

## Existing infrastructure to reuse

- `src/backbone.py:579 MultiTapGemmaSlice` — already implements multi-tap across tap_positions within a single contiguous slice (e.g., tap [1,3,5] in L24-L29 = tap L25, L27, L29)
- BUT — current MultiTapGemmaSlice taps WITHIN one slice. Need new class to tap across NON-CONTIGUOUS slices (L24-L29 + L42-L47).
- Would extend to `CrossBandMultiTap` or similar

---

## Open question for [Q1]

The L42 separability finding raises a deeper question: **does the paper's single-band assumption hide a richer multi-substrate architecture?** Paper limited itself to L24-L29 because that's where named heads appeared on supervised tasks. Robot domain may recruit additional bands. This is a non-trivial mechanism extension worth its own paper if confirmed.
