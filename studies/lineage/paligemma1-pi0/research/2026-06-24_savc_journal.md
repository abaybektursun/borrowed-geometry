# SAV-C — live research journal

Append-only judgment trace. Each entry: date · what changed · why · what's now open. **Predictions logged
BEFORE measuring the new units** (anti-HARKing / blind-analysis provenance).

---

## 2026-06-24 — freeze + pre-unblind predictions

**What.** Froze `2026-06-24_savc_prereg.md` (branch `science/redemption-gauge`, worktree
`../ntm-frozen-gemma-redeem`, off `main @ 31333b9`). The experiment: does SAV-B's representation-overlap
gauge predict relearnability S(16k) **WITHIN** a fine-tune family, or only **BETWEEN** the 3 coarse regimes
its critic scoped it to? Add ~6 new PG1 fine-tunes (selected by ΔW-Frobenius spread: scicap, vqav2, docvqa,
screen2words, infovqa, ai2d) measured identically (`savb_unit`, r512, `sav_controls_a2`), pool with the 13
frozen baseline, test within-`F` (overlap>0.62) ρ + ΔLOO-R² vs the permutation null + weight-space baselines.

**Why this is the program-level pick.** SAV-B is the program's ONLY predictive discovery and ONLY plausible
path to the practical leg (predictive∧novel∧**practical**) — but it rests on a 3-point between-regime
ordering with an empty overlap gap (0.62–0.82) and no within-family resolution. Resolving it is the
redemption hypothesis's decisive test. CONSUME (factorial re-FT) is not autonomy-robust; the rank-floor
finder can't cheapen this (new units must stay r512 for comparability). This reuses the built harness on
cached weights, every unit an independent self-terminating job (graceful degradation), ~14 GPU-h.

**Pre-unblind predictions (honest priors, logged before measuring any new unit).**
- **Gap-fill:** I expect PARTIAL gap-filling. scicap (frob 192.8, forget +1429) likely a 2nd LOW-overlap
  point (~0.55–0.65, near refcoco-seg) — an outlier, maybe not a gap-filler. vqav2/docvqa/screen2words
  (frob 12–38, moderate) might land 0.70–0.82 (filling the gap). infovqa/ai2d (frob ~6, small) likely
  cluster (0.82–0.84). So min new overlap < 0.78 is likely → NOT fully H_saturated.
- **Within-family resolution — my lean: H_between-regime-only (weak), ~modest prior on H_within-resolution.**
  Reasoning: the program's finding is that near-task FT barely moves the L9 representation (overlap
  saturated) and the general-ppl FORGETTING lives in v/o/mlp/embeddings (forgetting-locus), NOT in the
  q/k-ish L9 representation the overlap reads. So L9 overlap may stay ~0.82 even for moderate forgetters,
  and within the cluster S16 (0.74–0.90) may not track the (tiny) overlap variation. Rough split:
  **~30% H_within-resolution, ~40% H_between-regime-only, ~25% H_saturated, ~5% H_no-gauge.** A
  within-resolution positive would be the program's first practical-leg clear — a big result, modest prior,
  exactly the high-leverage-might-return-nothing bet the epistemics endorse spending on (cheap, cached).
- **Sensitivity:** if scicap is a 2nd deep outlier, the full-pool ΔLOO-R² likely REPLICATES (more between-
  regime spread) even if within-`F` is null — i.e. H_between-regime-only is my modal outcome.

**What's open.** Write `savc_analyze.py` (pooled within-family analysis, reusing `savb.py`) + weight-free
tests; dry-run gate; run the 6 new units (`savb_unit`, g6e.2xlarge fanout); unblind; result + critic.
