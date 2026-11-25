# CEQ dry-run results (2026-08-12, local weight-free suite; float64, seed 0)

Run: `python3 ceq_dryrun.py` → **8/8 PASS**. Pure logic on random tensors; no model, no
GPU. Proves the mathematics of core-exact quantization; real-model value is W1-N4's job.

## The two claims the suite KILLED before any GPU was spent (the headline)

1. **"Writer-row protection preserves core content as it flows" — FALSE as stated.**
   End-to-end core-lane purity is impossible under any partial quantization: bulk
   corruption re-enters the lane one layer later through exact readers reading corrupted
   bulk content (T4b measured: protection helps only 1.48x across two layers). The TRUE
   guarantee is per-layer: with protected writer rows, the core lane after one layer is
   EXACT (T4a: 0.0 error vs 1.33 unprotected). CEQ sells per-matrix action exactness +
   no direct injection — never end-to-end lane purity.
2. **First T4 draft asserted a 3x end-to-end ratio — the toy refuted it (1.5x).** Kept
   as the honest measured number. In deeper networks this ratio should shrink toward 1;
   the per-layer guarantee is scale-independent.

Both corrections were found by the dry-run, which is the point of dry-runs.

## What PASSED (the surviving mathematics)

| Test | Claim proven | Key number |
|---|---|---|
| T1 | Projector routing makes ŴU = WU exact under brutal 3-bit bulk; naive reconstruction leaks | err 5e-15 vs leak 1.2e0 |
| T2 | γ-fold + orthogonal rotation preserve the function exactly (toy RMSNorm net) | 1.7e-15 |
| T3 | Rotated block layout ≡ projector routing, bit-level (bulk stored in complement coords) | 8.9e-15 |
| T4 | Per-layer core-lane exactness with protected writer rows; end-to-end is first-order in bulk noise | 0.0 vs 1.33; e2e 1.48x |
| T5 | Union-rotation covers all per-layer cores; rank = shared + Σprivate; disjoint worst case = Σranks | 12 and 24, residual 6e-16 |
| T6 | Vault reuse exact under perfect avoidance; core-action error = leak norm EXACTLY (linear law over 4 decades) | deviation 1.4e-12 |
| T7 | Routed bulk never sees spiky core content; ambient-quantized bulk picks up the 10x activations | 3.9x error ratio |
| T8 | Adam's update is basis-dependent (SGD's is not) — the W1-Q premise | SGD 8e-16, Adam 0.98 |

## Consequences for the scheme's claims (corrected register)

- SELL: exact per-matrix core action; exact single-layer lane writes; family-wide vault
  (T6's linear leak law makes the real-world approximation PREDICTABLE from measured
  ‖ΔW·U‖); routed/rotated bulk blind to spiky content (T7 — the activation/KV win).
- DO NOT SELL: end-to-end core-content purity. Total ppl impact remains an empirical
  question exactly as W1-N4 frames it.

Suite file: `ceq_dryrun.py` (this folder). This suite IS the dry-run gate for addendum
arm W1-N4; executor re-runs it in the worktree before implementing the real harness.
