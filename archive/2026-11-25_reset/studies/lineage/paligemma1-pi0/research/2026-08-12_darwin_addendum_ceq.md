# DARWIN post-freeze ADDENDUM — W1-N4: core-exact quantization (CEQ)

> Dated exploratory addendum to `2026-08-12_darwin_program_spec.md` per the addendum
> rule: DISCOVERY/GRAD register rows tagged ADDENDUM; the frozen spec is not edited.
> Origin: director–principal exchange 2026-08-12 (principal's rebasing idea + CEQ);
> ideation record `2026-08-12_darwin_ideation_record/06,09`.

## Arm W1-N4 (joins W1-N's cluster; cap +6 L40S-h; claimed_by: darwin-executor)

**Method under test.** Core-exact quantization: store A = W·U and U in fp16 (the vault),
quantize the complement branch, route by projection at inference:
y = A(Uᵀx) + Q(W·U⊥)(U⊥ᵀx). Equivalent rotated-block form when W0-2 licenses a global
rotation (γ-fold first; protect readers' first-k columns AND writers' first-k rows).

**Dry-run gate (ALREADY WRITTEN AND PASSING — re-run in your worktree before any
implementation):** `2026-08-12_darwin_ideation_record/09_ceq_dryruns/ceq_dryrun.py`,
8/8 PASS with `RESULTS.md` recording two corrected overclaims. The corrected claim
register is binding on this arm's rows:
- exact per-matrix core action + exact single-layer lane writes: YES (T1/T3/T4a)
- end-to-end core-lane purity: NO — first-order in bulk noise (T4b); never assert it.
- vault-reuse error is PREDICTED by the linear leak law err = ‖ΔW·U‖ (T6): record
  predicted vs realized per fine-tune.

**Arms (gemma-2b, wikitext ppl + battery; Register GRAD):**
  a. uniform INT4 (incumbent floor)
  b. INT4 + fp16 outlier-column list (the standard trick — the honest incumbent)
  c. INT4 + fp16 core-columns (approximate, no routing; W1-N's existing arm)
  d. CEQ projector-routed (this addendum)
  e. CEQ rotated-block IFF W0-2's frozen threshold licenses the global rotation
     (mean shared-coordinate fraction ≥ 0.5), with union-k per T5's construction
  f. one fine-tune (ft-vqav2) served by REUSING the base vault unchanged + its own
     re-quantized bulk — record predicted (leak-law) vs realized degradation.
Bulk quantizer identical across arms (GPTQ default recipe, pinned). Bit-budget matched:
arms b–e get identical total fp16 parameter counts (list size = k). Activation/KV
variant: one KV-cache run, first-k dims fp16 vs uniform, equal memory.

**Graduation formula (frozen now):** CEQ graduates iff arm d or e beats arm b (the
standard trick) on ppl at matched bits by > bootstrap CI half-width, OR ties within CI
while arm f's realized degradation matches the leak-law prediction within 2x (the
family-vault claim then carries the graduation on reuse value). VOID-underpowered branch
per spec §3. REFUTER: arm b ≥ CEQ everywhere AND leak-law prediction misses by >2x.

**Expected-pattern rows (log before running, per spec §11):** direction — d/e ≤ b on
ppl-at-matched-bits is EXPECTED to be close; the decisive novelty rides on f (vault
reuse) and the KV variant (T7 mechanism). REFUTER as above.

**Threats inherited:** outlier-overlap scope flag from W0-1 applies to every row;
fp32 gate before bf16 on the rotation arm (spec §8 numerics row).
