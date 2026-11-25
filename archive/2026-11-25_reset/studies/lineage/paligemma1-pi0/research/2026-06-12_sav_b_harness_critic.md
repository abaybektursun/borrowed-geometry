# SAV-B harness critic — single-pass (DISCOVERY-grade scope, disclosed)

> SAV-A/W16–W18 ran four-pass adversarial critics; SAV-B is pre-committed DISCOVERY
> (n = 13 units, lenient p < 0.10), so a single structured pass was run pre-freeze.
> Findings folded before the freeze tag. 2026-06-12.

## Findings (all folded or verified-clean)

1. **[folded] adapter masters device** — `attach_adapters` on a cuda shell needs the
   explicit `model.to(device)` after attach (sav_cell pattern); present in the loop.
2. **[verified] chain outcome availability** — all 3 ckpts × {1k, 16k} × 3 seeds
   confirmation cells exist in the SAV-A frozen artifact (48 conf cell files listed).
3. **[verified] decoder-sd reuse safety** — `load_swapback_model` builds a NEW
   on-device dict (`{k: v.to(device)}`); the CPU `dec_u` is not mutated, so the fresh
   shell per n is bit-identical input.
4. **[verified] LMC base-arm consistency** — controls BASE per-item is the direct
   gemma-2b instrument; a swap-back shell of the base decoder is weight-identical to
   it (same embed/decoder/head, eager both), so mixing direct-base acc with shell
   mid/unit accs introduces no construction bias.
5. **[verified] overlap attributability** — both hidden passes share the base
   embedding (shell keeps base embed_tokens), so layer-9 subspace differences are
   attributable to decoder weights only; same forward for all 13 units.
6. **[noted, disclosed] L2 at bf16 cast** — both sds loaded bf16; internally
   consistent across units (the cached fp32 `frob_dW_total` is a separate descriptive
   column, never mixed).
7. **[noted, disclosed] cached-pair imputation** — PG1/π0.5 lack ΔW₂ cached metrics;
   column-median imputation, descriptive family only (never in the verdict rule).
8. **[verified] no post-hoc leakage in LOO** — standardization is per-fold
   (train-fold mean/std); permutation p is +1-smoothed; rule frozen pre-outcome.
9. **[noted] saturation risk** — if overlap is near-constant across N5C units the
   Spearman den>0 assert fires (fail-loud) or the predictor honestly adds nothing;
   either way no silent pass.
10. **[verified] eval identity asserts** — every eval asserts `per_item_hash` equality
    against the frozen controls-derived split lists (conf + grid); drift = HALT.

## Verdict: FREEZE. Tag `sav-b-pred-prereg`.
