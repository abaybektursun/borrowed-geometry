# SAV-C — result: the relearnability gauge is a coarse BETWEEN-REGIME separator, NOT a robust within-family triage tool (H_between-regime-only)

**Result doc for the frozen prereg** `2026-06-24_savc_prereg.md` @ `fb91949`. Fills the §11 grid at unblind,
whatever the result. Every number resolves to `results/savc/savc_metrics.json` (recompute from the artifact,
never from this prose — baseline discipline). The 13 SAV-B baseline rows are reused verbatim from
`results/savb/savb_metrics.json`; the 5 new units measured by the **identical** instrument (`savb_unit`,
r512, frozen `sav_controls_a2` recipe, seed 1337) so the pool is comparable by construction.

Provenance: 5 new units on AWS `pg` — scicap (canary, g6e.8xlarge ~1.2h) + vqav2 (g6e.8xlarge) + a
3-unit server-side pipeline (docvqa, screen2words, ai2d on one g6e.8xlarge, exit-0); analysis CPU
(`savc_analyze.py`, reuses `infra/pg/savb.py` verbatim). **Generation firewall:** Gemma-1 only.

---

## Verdict (frozen §6 rule): **`H_between-regime-only`** — representation-overlap predicts relearnability robustly BETWEEN coarse regimes (full-pool replicates SAV-B at n=18), but a usable WITHIN-family resolution is **not robustly demonstrated at this power**: there is a weak, underpowered within-family gradient (overlap-only LOO-R²=+0.614; Spearman ρ=+0.504, perm p=0.054) that **fails the frozen bootstrap-CI gate** (CI [−0.072,+0.893] brackets 0) and **rides entirely on 3 single-seed intermediate points** (the 12-unit near-task cluster is still saturated, ρ=0.12). So the cheap gauge is a **coarse regime screen (recoverable vs consumed), not a robust fine within-family triage tool** — the redemption hypothesis holds at the regime level; the practically-useful fine-triage reading is **not supported** (not "falsified": a p=0.054 hint, not a clean null). DIAGNOSTIC/BOUNDING — does not clear the program's `predictive ∧ novel ∧ practical` bar.
>
> **Note on the frozen primary statistic (post-critic, no rule swap).** The frozen within-`F` ΔLOO-R²(overlap | l2,lmc) = **−1.973** is **uninformative by construction**, NOT evidence that overlap hurts: within the family overlap and l2 are collinear outliers (corr **−0.87**, driven by scicap; −0.30 without it), so the 3-regressor LOO is near-degenerate and **88% of its error is the single scicap fold**. The load-bearing within-family reads are therefore the **overlap-only LOO-R²=+0.614** (positive) and the Spearman (ρ=+0.504, p=0.054, CI brackets 0). Both agree with the verdict — a real-but-not-CI-significant gradient — but the −1.973 must not be read as anti-signal. The frozen **label** `H_between-regime-only` stands (the bootstrap-CI gate fails); only the *interpretation* of the −1.973 is corrected here.

### The 5 new units (measured identically to the 13 baseline)
| new unit | frob | **overlap** | **S(16k)** | S(1k) | region |
|---|---|---|---|---|---|
| scicap | 192.8 | **0.649** | **0.520** [0.446,0.593] | −0.007 | gap-filler (low) |
| screen2words | 11.9 | **0.738** | **0.733** [0.655,0.817] | −0.020 | gap-filler (mid) |
| vqav2 | 38.3 | **0.796** | **0.810** [0.732,0.896] | +0.355 | gap-filler (high) |
| docvqa | 15.2 | **0.831** | **0.883** [0.801,0.970] | +0.464 | cluster |
| ai2d | 6.4 | **0.839** | **0.884** [0.805,0.973] | +0.444 | cluster |

The new units **filled the empty 0.62–0.82 overlap gap** (3 gap-fillers at 0.649/0.738/0.796 + 2 cluster
points) — H_saturated is excluded (min new overlap 0.649 < 0.78). Pooled n = 18 (13 baseline + 5 new;
ai2d/docvqa join the cluster, scicap/screen2words/vqav2 populate the gap).

### §11 grid (filled at unblind)
| quantity | value |
|---|---|
| new-unit overlaps (scicap, screen2words, vqav2, docvqa, ai2d) | 0.649, 0.738, 0.796, 0.831, 0.839 |
| new-unit S16 | 0.520, 0.733, 0.810, 0.883, 0.884 |
| overlap gap filled? (min new overlap < 0.78) | **YES** (0.649) |
| **full-pool** (n=18) Spearman ρ(overlap, S16) [CI] | **+0.711 [+0.257, +0.942]** |
| **full-pool** ΔLOO-R²(overlap\|l2,lmc) [perm p] | **+0.857 [p=0.0030]** (base −0.168 → aug +0.689) — **replicates SAV-B** |
| **within-`F`** (n=15, overlap>0.62) Spearman ρ [CI] | **+0.504 [−0.072, +0.893]** (CI brackets 0) |
| **within-`F`** ΔLOO-R² [perm p] | **−1.973 [p=0.9035]** (overlap adds NO out-of-sample power within the family) |
| within-`F` S1 (secondary) ρ / ΔLOO-R² [p] | +0.443 / −3.285 [p=0.812] |
| **scicap-leave-out** within-`F` (n=14) ρ / ΔLOO-R² [p] | **+0.389 / +0.221 [p=0.0320]** — *sign-flips* (see fragility below) |
| **named verdict** | **`H_between-regime-only`** |

---

## Reading (what is established)

**1. The gauge robustly REPLICATES as a between-regime separator (the SAV-B discovery survives n=18).**
On the full pool, overlap predicts S(16k) — ρ=+0.711 [+0.257,+0.942], and adds large out-of-sample power
over the weight-space baselines (ΔLOO-R²=+0.857, perm p=0.003; the [l2,lmc] base is useless, R²=−0.168).
So the cheap one-forward-pass representation read genuinely tracks the expensive relearning probe **across
the coarse regimes** (deep-consumed π0/π0.5 at overlap ≈0.5 / S16 ≈0.1; the lone-distant refcoco-seg + the
new gap-fillers in between; the near-task cluster at overlap ≈0.83 / S16 ≈0.8). The redemption hypothesis —
the "blind" representational instrument certifies *latent relearnability* — holds **at the regime level**.

**2. Within-family resolution is NOT robustly demonstrated (a weak, underpowered, fragile gradient — not a
clean null).** Restricting to the family (overlap>0.62, dropping the 3 deep-consumed outliers), a within-
family overlap→S16 gradient *is* visible (the gap-fillers rise: 0.649→0.52, 0.738→0.73, 0.796→0.81) — the
**overlap-only LOO-R²=+0.614** (positive, out-of-sample) and **Spearman ρ=+0.504, perm p=0.054** — but it
**fails the frozen rule's bootstrap-CI gate** (CI [−0.072,+0.893] brackets 0). So the verdict is
H_between-regime-only — but the honest statement is **"no robustly-resolvable within-family signal at this
power,"** *not* "overlap predicts nothing." (The frozen primary ΔLOO-R²=−1.973 is a collinearity artifact,
§Verdict note — not anti-signal.) This is the cell SAV-B's critic flagged as unresolved: tested with
gap-fillers, the signal is a **p=0.054 hint that does not survive the CI gate** — suggestive, underpowered.

**3. The within-family test is carried by 3 single-seed points; the near-task cluster is still saturated.**
Of the 15 within-`F` units, **12 sit in the 0.821–0.841 cluster** (overlap spread 0.02) where overlap has
**zero resolution** (cluster-only ρ=+0.119) — exactly SAV-B's saturation, unchanged. The *entire*
within-family signal rides on the **3 new gap-fillers** (scicap/screen2words/vqav2), each a **single adapter
seed**. So the within-family question is **underpowered by design** (3 intermediate points added to a
saturated cluster); the verdict is "not a robust triage tool," substantially **absence-of-evidence**, not a
demonstrated absence of effect. The scicap-leave-out sensitivity (§7) underscores the fragility: dropping
scicap flips the *collinear-augmented* ΔLOO-R² from −1.973 to **+0.221 (p=0.032)** — a gauge whose
augmented-LOO sign depends on one unit is not usable for triage. (No post-unblind rule swap — the no-scicap
arm was a pre-registered *sensitivity*, not the primary; the frozen label stands.)

**Net for the mission.** SAV-C **bounds** the program's only predictive discovery: representation-overlap is
a **real but COARSE** reuse instrument — it robustly separates "recoverable vs consumed" regimes (a genuine
predictive∧novel result) but **does not resolve within a family**, so it cannot serve as the cheap
fine-grained reuse-triage screen that would clear the practical leg. The practical win the redemption
hypothesis offered (read overlap instead of paying the ~2.4-GPU-h relearning probe to rank *similar*
fine-tunes) is **not supported**. The honest program status is unchanged: a rich predictive/mechanistic
picture, no robust practical triage tool — the gauge triages regimes, not siblings.

## Honest scope / threats
- **DISCOVERY-grade, small n.** Pooled n=18; within-`F` n=15; single adapter seed for the new units (chain
  units 3-seed). Lenient p<0.10 (pre-committed). The within-family null is therefore "no signal detected at
  this power," and the fragility (scicap flip) shows the n is too small to pin a weak within-family effect —
  but that *is* the practical verdict: a gauge needing >18 units + robustness to single points is not a
  cheap triage tool.
- **The within-family LOO is unstable at small n** (the −1.973 is one wild LOO fold, scicap's, where overlap
  and l2 are collinear outliers). Reported as-is; the Spearman ρ (+0.50, CI bracketing 0) is the more
  stable read and also fails significance. Both frozen readings agree: no robust within-family resolution.
- **Selection by frob (cached predictor), frozen before measuring overlap/S16** — no outcome-dependent
  selection. The new units did span the gap as intended (the frob axis worked: frob 192.8/38.3/11.9 → low
  overlap 0.649/0.738; frob 15.2/6.4 → cluster 0.831/0.839 — frob is a loose overlap proxy, confirmed).
- **Comparability:** identical recipe (`sav_controls_a2`), rank (r512, α=r), overlap method, eval — the new
  units' baseline anchors reproduce (base MMLU 40.97 across all units). The pool is one comparable sample.
- **One dropped pre-registered unit (graceful degradation):** infovqa (frob 5.8, a redundant cluster point;
  ai2d covers the cluster) was not run — within the prereg's "~6" + §2(iii) reduced-power allowance. 5 new
  units (≥3) → the verdict is not INSTRUMENT_BROKEN.
- **DIAGNOSTIC/BOUNDING:** no transfer/intervention win; per the prereg this does NOT clear
  `predictive ∧ novel ∧ practical` (the within-family triage that would have cleared the practical leg is
  **not robustly demonstrated** — a p=0.054 underpowered hint, not a usable instrument).
  `memory/project_success_criteria.md`.

## Robustness recomputes (post-critic, from the frozen pool — verdict unchanged)
| recompute | value |
|---|---|
| in-family corr(overlap, l2_base) | **−0.870** (drives the collinear LOO; −0.304 without scicap) |
| scicap fold share of the within-`F` LOO error | **88%** (the −1.973 is one degenerate fold) |
| **overlap-only within-`F` LOO-R²** | **+0.614** (positive — overlap alone DOES predict S16 OOS in-family) |
| within-`F` Spearman ρ perm-p (2-sided) | **0.054** (below the pre-committed 0.10; bootstrap CI still brackets 0) |
| cluster-only (overlap≥0.80, n=12) Spearman | **+0.119** (the near-task cluster is still saturated) |

## Independent adversarial critic (critic-before-belief, §9.5) — SOUND-WITH-CAVEATS
A critic audited against the artifact (all numbers reproduced bit-exactly; verdict mechanically faithful to
the frozen §6 rule; cut 0.62 + analyzer constants frozen in the same commit `fb91949` before any unit
existed → no rule swap). It flagged that the earlier draft **over-claimed the null**: (1) the frozen
ΔLOO-R²=−1.973 is a multicollinearity blow-up (88% scicap fold, corr −0.87), not substantive anti-signal →
the load-bearing read is the **overlap-only LOO +0.614** + Spearman p=0.054; (2) "falsified"/"confirmed
null" overstated a **p=0.054, underpowered** result → reworded to "not robustly resolvable at this power";
(3) the within-family test is largely **absence-of-evidence** — 12/15 units are the still-saturated cluster,
the signal rides on **3 single-seed gap-fillers**, and S(1k) inverts vs S(16k) for two of them (16k-specific,
seed-fragile). All folded in above. The verdict **label H_between-regime-only is unchanged** (the bootstrap-
CI gate fails); the practical leg genuinely does not clear the bar.

## Pre-registered predictions vs outcome (anti-HARKing)
- **My pre-unblind lean (logged before measuring):** ~30% H_within-resolution, **~40% H_between-regime-only**
  (modal), ~25% H_saturated, ~5% H_no-gauge; "H_between-regime-only is my modal outcome." **Outcome:
  H_between-regime-only — the modal prediction.** Reasoning held: near-task FT barely moves the L9
  representation while relearnability varies, so overlap can't resolve within the cluster. The new twist I
  did not predict: the within-family signal is *fragile-not-absent* (a scicap-dependent hint) — recorded.

## Figures (each = a number + CI + null)
- **F1** the overlap→S(16k) scatter — 18 units colored by {deep-consumed outlier / gap-filler-new /
  cluster}, the within-`F` region shaded, full-pool ρ + within-`F` ρ in the title (the resolution chart:
  a clean between-regime trend, a flat/noisy within-family scatter).
- **F2** ΔLOO-R²(overlap|l2,lmc) — full-pool (+0.857, p=0.003) vs within-`F` (−1.973) vs scicap-leave-out
  (+0.221, p=0.032), with the permutation-null band (the fragility chart).
- **F3** the frob→overlap relationship (did the frob selection axis populate the gap? — yes) + the new
  units' overlap distribution against the previously-empty 0.62–0.82 gap.
