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

---

## 2026-06-24 — scicap canary CLEAN; fanout underway (infra: g6e.2xlarge dry → serial on g6e.8xlarge)

**Canary (scicap) validated the harness on a new ft** (i-09d5c9a2f3f30daad, g6e.8xlarge, ~1.2h, clean
exit, unit JSON on S3): **overlap=0.6488, S(16k)=0.5204** [0.446,0.593], S(1k)=-0.0068, L2-base=388.3,
LMC barrier=-4.02. A useful **gap-filler / low-end** point: overlap 0.649 sits just above the 0.62
within-`F` cut, between refcoco-seg (0.615/S16 0.59) and the cluster (0.82-0.84/S16 0.74-0.90); its S16
0.52 is below the cluster — consistent with a continuous overlap→S16 gradient (promising for
within-family resolution; not unblinded until pooled).

**Infra reality.** g6e.2xlarge is capacity-dry (the canary fell back to g6e.8xlarge), so the planned
4-concurrent fanout on g6e.2xlarge isn't available — the fanout runs **serial on g6e.8xlarge** (32 vCPU =
whole G-quota → 1 instance at a time), chained on completion. Recurring drain-friction: a finished
g6e.8xlarge holds the quota ~5+ min while terminating, so each next launch waits for the drain. Graceful:
every unit's `unit_*.json` lands independently on its own S3 prefix. Running vqav2, docvqa, screen2words,
ai2d next (4 more; +scicap = 5 new), then the pooled within-family analysis.

---

## 2026-06-24 — all 5 units done → UNBLIND = H_between-regime-only (modal prediction)

**5 new units** (scicap canary + vqav2 serial + docvqa/screen2words/ai2d pipeline, all g6e.8xlarge,
clean): overlap/S16 = scicap 0.649/0.520, screen2words 0.738/0.733, vqav2 0.796/0.810, docvqa 0.831/0.883,
ai2d 0.839/0.884. The empty 0.62–0.82 gap is **filled** (3 gap-fillers + 2 cluster).

**UNBLIND (frozen §6, pooled n=18):** verdict **`H_between-regime-only`** — my MODAL pre-unblind prediction.
- **Full-pool replicates SAV-B:** ρ=+0.711 [0.257,0.942], ΔLOO-R²=+0.857 (base −0.168→aug +0.689), perm
  p=0.003. The gauge robustly separates regimes.
- **Within-family (n=15) NO resolution:** ρ=+0.504 CI[−0.072,+0.893] (brackets 0), ΔLOO-R²=−1.973, p=0.90.
- **Fragility (the load-bearing caveat):** scicap-leave-out FLIPS within-`F` ΔLOO-R² to +0.221 (p=0.032).
  So a weak within-family gradient exists but is single-unit-dependent → not a robust triage tool. Frozen
  primary (within-`F` all units) = H_between-regime-only; no rule swap (no-scicap was a pre-reg sensitivity).

**Net:** the gauge triages REGIMES, not siblings — a coarse predictive∧novel instrument, but the practical
fine-triage that would clear the bar is FALSIFIED. DIAGNOSTIC/BOUNDING. What's open: figures + critic +
RESEARCH_INDEX/README + commit/PR.

---

## 2026-06-24 — critic (SOUND-WITH-CAVEATS) → result narrowed; verdict label unchanged

Independent critic confirmed the verdict is mechanically faithful to the frozen §6 rule (all numbers
reproduce; cut 0.62 + analyzer frozen in fb91949 before any unit existed → no rule swap). Three fixes
(over-claimed null), all folded into the result + a robustness block in savc_metrics.json: (1) the frozen
within-F ΔLOO-R²=−1.973 is a COLLINEARITY artifact (corr(overlap,l2)=−0.87, 88% scicap fold), NOT
anti-signal → load-bearing read is overlap-only LOO=**+0.614** + Spearman ρ=0.504 **p=0.054**; (2)
"falsified"/"confirmed null" → "not robustly resolvable at this power" (p=0.054 hint); (3) the within-family
test is largely absence-of-evidence — 12/15 are the still-saturated cluster (ρ=0.12), the signal rides on 3
single-seed gap-fillers. Verdict label **H_between-regime-only UNCHANGED** (fails the bootstrap-CI gate); F2
regenerated with the overlap-only bar + collinearity note. Net: the gauge triages REGIMES robustly, a usable
WITHIN-family triage is not demonstrated at this power — does NOT clear the practical bar. DIAGNOSTIC/BOUNDING.
Closeout: RESEARCH_INDEX + README + commit/PR.
