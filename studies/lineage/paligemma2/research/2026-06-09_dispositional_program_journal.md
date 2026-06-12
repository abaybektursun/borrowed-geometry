
### 2026-06-12 — SAV-B opened (the last §1 grid row)

H_repr-predicts-latent, pre-committed DISCOVERY. 13 units = chain (SAV-A frozen
confirmation outcomes) + 10 stratified N5C ft-task checkpoints; predictors = L2/LMC
baselines vs layer-9 subspace overlap (+ cached a64/rhoL descriptive); frozen rule
ΔLOO-R² > 0 ∧ perm p < 0.10 on S(16k). Freeze `sav-b-pred-prereg` @ 2aa27a3 (sav
worktree). Two g6e pipelines in flight (~25 GPU-h; program will land ≈ 97 of 75–110).
Then: §11 closeout.

### 2026-06-12 — SAV-B SEALED → §11 DEFINITION OF DONE MET: the §1 grid is fully verdicted

SAV-B unblind (frozen rule): **H_repr-predicts-latent SUPPORTED (DISCOVERY, scope cut
to between-regime)** — ΔLOO-R²(+overlap over L2+LMC) = +0.808, perm p = 0.012 on
S(16k); secondary agrees. Critic fold pre-belief: all gain in the 3 low-overlap units
(π0, π0.5, refcoco-seg); within-family resolution not demonstrated; L2 saturates
within one generation (340.0–341.2 across 11 Gemma-1 one-step units) while overlap
orders the three regimes with zero inversions. 12.8 GPU-h. PR #72 (with SAV-A).

**The §1 falsification grid — final state:**

| hypothesis | verdict | where |
|---|---|---|
| H_zero-real | **KILLED** — metric-induced (graded, dispersion-dominated) | W16 (PR #67) |
| H_deletion (W14) | **STANDS** — no probe condition restores | W16 (PR #67) |
| H_savings | **SUPPORTED** — +0.642 @ 16k vs random-decoder ladder | W17 (PR #69) |
| H_displacement | **KILLED** — retain-only ≈ shuffled floor | W17 (PR #69) |
| H_deeper-than-engineered | **SUPPORTED** — RMU restores @ n=375/r=64; incidental n_half > 1k, r ≥ 512 | W18 (PR #71) |
| H_conserved/consumed/collapsed | **COLLAPSED (consumed-to-floor)** — PG1 +0.399 sig; π0/π0.5 ns | SAV-A (PR #72) |
| H_repr-predicts-latent | **SUPPORTED (DISCOVERY, between-regime)** — ΔLOO-R² +0.808 p .012 | SAV-B (PR #72) |

**Program synthesis (one paragraph, unchanged from the W18 entry + SAV-B's addendum):**
fine-tuning "deletion" of text capability is manifest removal with latent preservation —
behaviorally complete (W16: no suppression term), gradient-readable only (W17: savings
without displacement), deeper than engineered unlearning on the gradient axis (W18),
terminal after robot-policy co-training (SAV-A: consumed at hop 2 within a 16k-example
radius), and the latent/consumed boundary is READABLE CHEAPLY from representation
overlap (SAV-B, DISCOVERY: one forward pass tracks what 4 GPU-h gradient probes
measure, between regimes if not within them).

Compute realized ≈ 85 GPU-h of the 75–110 envelope. §11 boxes: every workstream ran
frozen-prereg → critic → controls → unblind-once → result + critic fold → figures →
journals → PR; grid filled whichever way it landed (2 KILLED, 1 STANDS, 3 SUPPORTED,
1 COLLAPSED). **PROGRAM CLOSED.**
