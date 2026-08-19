# MENDEL — science journal (append-only)

Questions, pre-registered contrasts, confounds, observations, verdicts, implications. Nothing
else: infrastructure chronology, lifecycle state and cost live in
`infra/aws_pg/operations/mendel/`, never here.

Every number cites its artifact. Per-arm expectations are committed BEFORE that arm's scoring
(§9 blind protocol); unblinding happens once per arm and the §11 prediction grid is filled 1:1
whatever lands.

Roster contract: 23 rows (19 arms + 4 gates). Every status line counts all 23.

---

## 2026-08-19 — freeze

### What the artifacts changed about the program, before any number was produced

**The traffic null is the incumbent that already won.** (Freeze A5/A6.) From
`results/mercator_w0gpu4/out/M-8/M-8_result.json` — the run MERCATOR's completion report names
`decided_by`, superseding `w0gpu3` — over 72 cells at k=32, scored against PG1's measured `core32`
banks:

| scorer | mean Jaccard |
|---|---|
| activation magnitude (the traffic address) | **0.4160** |
| M-8 predictor `mag·(1−cons)` | 0.3068 |
| gradient magnitude | 0.2790 |
| random | 0.0071 |

M-8's refuter FIRED: the mechanism-derived predictor lost to the activation-magnitude incumbent,
beating it on 12/72 cells.

Two consequences. First, the spec's G4 target — "Jaccard 0.416-class" — names the **incumbent's**
number, not the predictor's; the preflight is written against 0.4160. Second, and this is the one
that matters for the flagship: roughly 42% of PG1's sink address is already predicted by nothing
but where the parent's activations are large. Any transport signal MN-1 finds has to sit on top of
that. §8's elegant-unification threat is therefore live rather than hypothetical — a raw
parent↔child sink overlap in the 0.4s would read as powerful inheritance evidence and would be
almost entirely activation energy. This is the reason the traffic subtraction is inside the
statistic rather than beside it.

**A circularity confound in the MDE, found and removed.** (Freeze A2.) PG1's `core32` is the
bottom-32 eigenspace of the consensus Gram over exactly the 24 descendants. Measuring transport
from that bank into hop `pg1→ft_i` asks whether ΔW_i agrees with an object ΔW_i helped define; the
overlap would be inflated arithmetically, the traffic null would not absorb it, and the arm would
report INHERITED-BEYOND-TRAFFIC for no scientific reason at all. Fix: the parent bank for those
hops is rebuilt leave-one-out, `G_loo(i) = G_all − ΔW_iᵀΔW_i/‖ΔW_i‖²_F`. The Gram is a sum, so
this is a subtraction plus one eigendecomposition per (cell, i).

Checked from artifacts, not assumed — the other three hops are clean:
* `g2b→pg1` — gemma-2b's census roster is 12 community fine-tunes
  (`shackleton_census_g2b/out/atlas.jsonl`, row `census_preflight_passed`). PaliGemma-1 is not
  among them.
* `pg1→pi0`, `pg1→pi05` — neither π0 nor π0.5 is in PG1's 24.

**An instrument-validity gate the spec did not carry.** (Freeze A7.) A bottom-32 eigenbasis is
only as determined as the eigenvalue gap at index 32; where the Gram's low end is near-degenerate
the eigenvectors rotate freely and a Jaccard against them measures nothing. Every hop cell now
reports the Jaccard between the addresses of its two row-parity halves. Cells at or below the haar
band are excluded and counted; a hop losing more than half its cells is VOID-INSTRUMENT. Without
this, an unstable cell contributes a near-zero observed overlap and drags `delta` negative for
purely instrumental reasons — i.e. it would manufacture TRAFFIC-ONLY.

**A kill rule pointing at the wrong control.** (Freeze A9.) MN-3 listed highway-projection,
haar-32 and full-stream as its controls and then wrote its kill condition against **haar**. §5's
standing rule is never-haar-alone, and keying a kill on the weakest control in the table is the
direction that manufactures effects. Frozen: MN-3 kills against highway-projection.

**A missing input.** (Freeze A8.) PG1's per-coordinate activation RMS is not banked anywhere —
`mercator_w0gpu4` saved `predicted_score__*.npy` only and discarded `act_rms`. G4 recomputes it on
the same frozen batch and banks it, which also supplies MN-4's gradient magnitude and
sign-consistency vectors.

### MN-1's estimand, as frozen

A **hop** is an ordered pair (parent P, child C) with key-aligned ΔW on the Gemma-1-2B decoder.
Per (type, layer) cell:

```
A_hop      = bottom-k coords by column write energy ‖ΔW[:,j]‖²/‖ΔW‖²_F   this hop declined to write
A_parent   = top-k    coords by leverage of the parent's own consensus core32
A_traffic  = top-k    coords of the parent's activation RMS on the frozen wikitext batch
observed   = Jaccard(A_parent,  A_hop)
traffic    = Jaccard(A_traffic, A_hop)
delta      = observed − traffic
```

The hop side is column write energy rather than a single-hop `core32` (amendment **A11**, added
after this section was first written). A single hop has no fine-tune cloud, and the consensus
recipe applied to one ΔW breaks on the MQA matrices: `k_proj`/`v_proj` are 256×2048, so ΔWᵀΔW has
rank ≤ 256 and a 1792-dimensional null space, and its bottom-32 eigenvectors come essentially
arbitrarily out of it. Measured on a ΔW with a planted quiet coordinate set (n=2048, k=32, chance
0.008): the eigenbasis recovers it at 0.03–0.10, column energy at 1.000. On the shapes where the
eigenbasis IS well posed — q/o_proj square, gate/up_proj wide — the two are both exactly 1.000, so
nothing is given up. Column energy is also a plain sum over output rows, which is what makes the A7
split-half gate meaningful at all: a row-subsampled eigenbasis of a square ΔW is rank-deficient and
cannot check itself.

Summary per hop: paired bootstrap CI on `delta` over that hop's cells, paired because cells differ
enormously in how predictable their address is. Primary k=32; k=8 reported in the same table as
the kernel-resolved secondary, never as a separate claim.

Hop roster: `g2b→pg1` (q_proj × 18 — gemma-2b banked no other type), `pg1→pi0` (6 residual types
× 18 = 108), `pg1→pi05` (108), and the 24 `pg1→ft_i` counted as ONE hop with a reported spread.
`down_proj` is dropped-and-disclosed (freeze A3: the leave-one-out PARENT bank needs one
eigendecomposition per (cell, held-out FT), which at 16384² is 432 draws and does not fit §12's
CPU budget). Four independent hops, so the ≥2 rule is attainable in both
directions.

### Pre-registered expectation — G4

Committed before scoring. The reproduction is of a run on the same base sha, the same frozen
corpus and the same window count, so the only drift sources are library version and bf16 forward
nondeterminism. I expect all four scorer means within 0.02, and I expect M-8's refuter to fire
again in the reproduction (predictor below activation magnitude, beating it on fewer than half the
cells). A reproduction that does NOT fire the refuter would mean the banked M-8 verdict is
stack-dependent, which is a finding about MERCATOR, not about MENDEL, and would be banked as one.

**Status (23 rows):** 0 run · 20 planned · 3 blocked-with-unlock (MN-15, MN-18, MN-19 — freeze
A10: external gates on queue items 96/97 and the CURIOSITY append).

---

## 2026-08-19 — G3 (PLENUM verification) — CONFIRMED

Verified from the artifacts, never from the evaluation doc's prose, exactly as the gate specifies.
Artifacts + sha256 in `mendel/g3_manifest.json`; gate table in `mendel/g3_gates.json`.

**The frozen cell count.** `n_cells_total = 1054` in `plenum/map_impossible.json`, whose own header
records that it was frozen BEFORE measurement. 100 cells are declared impossible there.

**pending = 0.** Recounted over all 737 records in `plenum_agg_final2/out/cells.json`: 582 measured
(carrying `verdict`) + 155 gated (carrying `state` + `gate`). No record in any state containing
"pending". The remaining 317 of the 1054 are the impossible (100) and rule-selected-out (217) cells,
terminal by construction. The counter refuses a record carrying neither field rather than bucketing
it as not-pending.

**The sealed negative — and a stronger reading of it than PLENUM's own.** Each sealed predictor's
hit rate recomputed from its own `rows` (all four agree with their banked summaries to 1e-9):

| sealed predictor | hit rate | hits / adjudicated |
|---|---|---|
| H_fragility | 0.4821 | 54 / 112 |
| H_recipe | 0.3661 | 41 / 112 |
| PROGRAM | 0.3661 | 41 / 112 |
| H_similarity | 0.2500 | 28 / 112 |

The observed outcome mix over those same 112 cells is **retained 94 · consumed 11 · partial 7**, so
a constant "always retained" predictor scores **0.8393**. Every sealed predictor is far BELOW the
trivial baseline, and the mechanism is visible in their predictions: they call "consumed" 56–91
times out of 112 when only 11 cells were consumed.

This does not weaken PLENUM's nothing-predicts-survival negative — it strengthens it. The sealed
predictors are not at chance; they are systematically anti-predictive, over-forecasting
consumption. But it changes what MN-5 has to clear, so it is frozen as amendment **A12**: the
ladder's floor is the majority-class rate 0.8393, not the sealed predictors' 0.4821. Comparing a
tier only against the sealed predictors would let a tier scoring 0.6 read as a win while being much
worse than a constant. That is precisely a cannot-fail statistic, and it is now closed before MN-5
runs.

**The matrix MN-5/MN-14 consume** (`mendel/g3_plenum_matrix_manifest.json`): 362 cells over 50
checkpoint units and 5 faculties (caption/grounding/ocr/vqa 82 each, reading 34). Labels: retained
250 · consumed 42 · partial 21 · **unlabelled 49**. The 49 unlabelled cells are measured but not
adjudicated; they are counted separately rather than coerced, because MN-5 fits on labels and a
null silently stringified would become a phantom class.

**Gate outcome:** CONFIRMED. MN-5 and MN-14 are UNBLOCKED; no re-scope to the lineage faculty
tables is needed.

**Status (23 rows):** 1 run (G3) · 19 planned · 3 blocked-with-unlock.

---

## 2026-08-19 — G1 (AMUNDSEN different-model critic pass) — MIXED

Five priority targets, each re-derived from the raw banked rows by code written from the
statistic's definition rather than adapted from AMUNDSEN's. Artifacts + sha256 in
`mendel/g1_manifest.json`; full table in `mendel/g1_metrics.json`.

**Outcome: 3 CONFIRM · 2 CONFIRM-WITH-QUALIFIER · 0 DEMOTE.** No AM verdict is withdrawn. Two
carry a qualifier that must travel with every downstream use.

### What reproduced exactly

| target | quantity | this pass | banked |
|---|---|---|---|
| AM-1 | core32 ppl cost | +0.1525 | +0.1525 |
| AM-1 | energy-matched twin | +0.7570 | +0.7570 |
| AM-1 | planted (magnitude-matched) | +2.3102 | +2.3102 |
| AM-1 | E/C ratio | 4.965 [4.13, 5.94] | 4.96 [4.11, 5.94] |
| AM-2 | R/U ratio of means | 1.1035 | 1.1035 |
| AM-3 | signed Spearman ρ | 0.0000 | 0.000 |
| AM-3 | magnitude ρ (\|log s\|), exact p | 0.9370, 0.0048 | 0.937, 0.0048 |
| AM-3 | positive control signed ρ | −0.5000 | −0.50 |

**AM-3 corrected the critic, not the other way round.** My first pass ranked `|log s|` with
`argsort(argsort(·))` and got ρ = 0.9643. `|log 0.5| = |log 2|` is an exact tie; averaging it gives
0.9370, which is what AMUNDSEN banked. AMUNDSEN's Spearman was right and mine was wrong until the
artifact said so.

**AM-1's handling is correct.** The magnitude-matched planted arm costs 15× what core32 costs, so
the §6.1 validity clause fires and VOID-INSTRUMENT is the right token — magnitude matching is not a
valid control here. Reporting the substantive inversion beside the void token is the house rule.
Two estimator notes for downstream use: the headline contrast is per-window paired while the
positive control is quoted on the corpus aggregate (+103.58; the per-window mean is +115.62). Both
legitimate, different numbers. The E/C inversion is robust to that choice (4.97 per-window, 5.95
corpus).

**AM-6 confirms cleanly.** The skip-gate WAS evaluated: the config declares the batch ladder
[2, 8, 32] and all three rungs produced delivery rows. Both new seeds reproduce a negative core32
delivery trend (−0.156 at seed 3001, −0.204 at 3002) with the haar band flat. Also confirmed
present for MN-8: the L0 dead-elementwise count is **370,688**.

### Qualifier 1 — AM-2's verdict is seed-fragile, its finding is not

R/U = 1.1035 reproduces to four decimals and clears the frozen 1.10 bar by **0.0035**. A bootstrap
over the three seeds fails to clear that bar with probability **0.295**, and with n = 3 there are
only **10 distinct resample means** — the interval is [1.0936, 1.1232]. So the INTRINSIC-COST
*token* rests on a crossing a third of seed draws would not reproduce.

The *finding* does not. The ppl ratio by learning rate is 1.104 / 1.343 / 2.002 / 7.528 across
3e-6 → 1e-4: monotone in lr, and the gap never closes at any rung tested. Coverage clause satisfied
(4 lrs spanning 33.3×). The qualifier attaches to the token, not to the substance.

### Qualifier 2 — AM-5's plateau statistic is window-sensitive and the window is unstated

The tracker's shape reproduces: AM-5 falls 8.801 → 1.350 (banked 1.341); AM-5b plateaus at 1.325
(banked 1.323) with its windowed tracker back at 0.967–1.055, which is re-formation.

What does not reproduce is the deciding statistic. The |log-log slope| depends on the checkpoint
window, and no artifact states which window was used. Measured over AM-5's own series against the
0.15 plateau bar:

| window | last 3 | last 5 | last 8 | last 10 |
|---|---|---|---|---|
| slope | 0.047 | 0.096 | 0.162 | 0.191 |
| exceeds bar | no | no | **yes** | **yes** |

AM-5's AMBIGUOUS-EXTEND token is therefore not reproducible from the banked rows alone: at short
windows the same data read RE-FORMATION. The consequence is small because AM-5b settles it with
more data — there the slope is below the bar at *every* window (0.008–0.046) — but the window must
be fixed before any plateau statistic is reused in this program.

### Consequence for MENDEL

MN-15's gate is "G1-confirms-AM-3", and AM-3 is CONFIRM, so that condition is met (MN-15 remains
blocked on queue item 96 per freeze A10). AM-1's inversion and AM-3's magnitude reading may be
consumed downstream, each carrying its qualifier.

**Status (23 rows):** 2 run (G1, G3) · 18 planned · 3 blocked-with-unlock.

---

## 2026-08-19 — G4 (M-8 preflight through the MN-1 instrument path) — REPRODUCED

`results/mendel_g4_v1`, base sha `35e4f464`, 24 frozen wikitext windows, 7 types x 18 layers =
126 cells banked, 72 compared against the banked M-8 run. Gates in `mendel/g4_gates.json`.

| scorer | this run | banked (`mercator_w0gpu4`) | abs diff |
|---|---|---|---|
| activation magnitude (the G4 target) | 0.41597866552692153 | 0.41597866552692153 | **0.0** |
| M-8 predictor | 0.30682528035793794 | 0.30682528035793794 | **0.0** |
| gradient magnitude | 0.27899202802871786 | 0.27899202802871786 | **0.0** |
| random | 0.0066279797462593 | 0.0070902315525971 | 0.00046 |

The refuter direction reproduces too: the predictor beats the activation baseline on **12 of 72**
cells in both runs.

**Why three of four are exactly zero, and why that is not a bit-determinism claim.** The statistic
is a Jaccard between two 32-element coordinate SETS — a ratio of small integers. Numerical
differences between two runs move the statistic only if some coordinate crosses the rank-32
boundary. So the agreement says the ADDRESS LISTS are identical, which is the thing MN-1 depends
on, and it does not require the underlying floats to have matched. The `random` baseline differs
precisely because it is a fresh seeded draw under a different cell-seed namespace — it *should*
differ, and its agreeing would have been the suspicious result.

The pre-registered expectation (all four scorer means within 0.02; refuter fires again) is met on
both clauses. My G4 row in the grid: **hit**.

Banked for the arms downstream, which `mercator_w0gpu4` had discarded (freeze A8): `act_rms`,
`grad_mag`, `grad_cons` for all 126 cells. MN-1 consumes `act_rms` as its traffic null; MN-4
consumes `grad_mag`/`grad_cons` as the raw material of the T*-map.

**Gate outcome:** REPRODUCED. MN-1 is unblocked.

---

## 2026-08-19 — G2 (SINKFORM adversarial audit) — MIXED, no step broken

SINKFORM's spec records this audit as OUTSTANDING and gates the T* interpretation in
MN-4/5/14/16 on it. Three targets, each audited by independent simulation and CAS — never by
re-reading the proof — and each shipping a mutant it must reject plus a resolution gate proving it
could tell the two apart (SINKFORM's own two house rules, applied to SINKFORM).

### T1 — the dominated-convergence step (Result 5): CONFIRMED

Claim: as beta2 -> 1 with beta1 fixed, E[m/sqrt(v)] -> mu/sqrt(mu^2+sigma^2).

Measured across beta1 in {0, 0.9, 0.99} x beta2 in {0.99, 0.999, 0.9999}: agreement with the
theorem within **0.97 sigma** everywhere, and the mutant (the same expression with the square root
dropped) rejected at **>= 7.5 sigma** in every cell.

The adversarial point lands. m-hat never converges — with beta1 fixed its window stays finite — so
if the theorem secretly needed m-hat -> mu it would drift as beta1 grows. It does not: the total
spread of the measured limit across the whole beta1 sweep is **0.00155**, even though at
beta1 = 0.99 the momentum window is ~200 steps and m-hat's integrated autocorrelation time is ~100.
The theorem needs only v-hat to become deterministic, exactly as claimed.

One instrument note that changed the answer's honesty: X_t is heavily autocorrelated, and at
beta2 = 0.9999 the naive std/sqrt(n) understates the uncertainty by up to **14x**. All figures
above use an autocorrelation-corrected SEM via Sokal-windowed tau_int; on the naive SEM the same
data would have shown "4-sigma deviations" that are artifacts of the error bar, not the theory.

### T2 — the beta1 cancellation (Result 6): CONFIRMED-WITH-REGIME

The load-bearing half confirms twice over. Symbolically, sympy simplifies tau * VarX to
sigma^2/s^2 with **zero derivative in beta1**, while the mutant's derivative is nonzero and its
value swings **199x** across the same beta1 range — so the check has teeth. In simulation the
measured long-run variance Var(sum X_t)/T is beta1-free at every r tested (per-r spread across
beta1 = 0, 0.9, 0.99 is 0.006-0.029).

**The constant is not exact, and the deviation is structured.** Writing c = measured / closed form:

| r = mu/sigma | 0.1 | 0.3 | 1.0 | 3.0 |
|---|---|---|---|---|
| c | **0.983** | 0.892 | 0.421 | 0.130 |

Mechanism, diagnosed rather than guessed: per-step Var(X) and the lag-1 autocorrelation both match
the closed form exactly; only the SUM does not. Result 6 assumes corr(X_t, X_t+h) = beta1^|h|,
which ignores coupling through v-hat — a large |g| raises v-hat for ~1/(1-beta2) steps and damps
subsequent X. That negative feedback is a long-range, individually-invisible correlation the model
does not carry, and summing it over the v-hat window is where the missing 1-c goes.

Why this does not void the riders: **the sink is the low-r set by construction**, and at r = 0.1
the correction is 1.7%. So T* = c(r)/r^2 with c -> 1 as r -> 0 — the 1/r^2 SCALING and the
membership rule {r_j < T^-1/2} stand where they are actually used. What now needs a caveat is any
use of T* at r near or above 1, where the closed form overstates the jitter term by up to ~7x.
This rides on MN-4/5/14/16 as a stated regime of validity, which is SINKFORM's own lesson
("register the regime of validity, not just the sweep") applied to itself.

### T3 — the V3 retrodiction: GATE-HONEST, with a correction and an open question

The AM-6 pre-gate returned NO-FIT and its own resolution gate returned `resolves: false`, stating
that in this regime the closed form's prediction (-0.95%) is nearly identical to a no-trend null
and to its mutant. That is the correct handling: NO-FIT here means "no power to discriminate", not
"theory refuted", and the artifact says so plainly. The branch it took (RUN AM-6) is unaffected.

**Correction to a sibling program's prose.** The AMUNDSEN journal states that rho_bank/rho_pop is
"0.99-1.01 for EVERY bank at EVERY rung". Recomputed from `v3_rows.jsonl` the range is
**0.899-1.066** — a 6.6% maximum deviation, not 1%. The point survives comfortably and is
recorded with the wider number.

The pre-gate's registered QUESTION is confirmed and is the sharper object. The only bank-specific
quantity the closed form consumes is rho_bank/rho_pop, which spans 0.899-1.066, while the delivery
LEVEL separates the haar mean from core32 by **8.40x** on average. A model whose sole
bank-specific input varies by 7% cannot produce an 8x output difference. So either the
per-coordinate median-of-sigma^2/mu^2 estimator destroys the signature, or the sink at this scale
is not consistency-selected — which sits uneasily beside Result 7 ("Adam's sink is the
low-consistency set").

**Registered as a QUESTION for MN-4, not as a refutation** — one substrate, one seed, one
estimator. The discriminating test is named now, before MN-4 runs: compute consistency IN THE
BANK'S OWN BASIS rather than per coordinate, and see whether the signature reappears. If it does,
the estimator was the problem; if it does not, Result 7 does not describe this substrate.

**Gate outcome:** MIXED — no audited step is BROKEN, so the T* riders in MN-4/5/14/16 are
unblocked, carrying two riders: (a) T* = c(r)/r^2, exact only as r -> 0; (b) the consistency-
signature question, with its bank-basis test.

**Status (23 rows):** 4 run (G1, G2, G3, G4) · 16 planned · 3 blocked-with-unlock. **All four
Wave-0 gates are closed and none blocks a downstream arm.**


---

## 2026-08-19 — MN-4 pre-registration (committed BEFORE the arm is scored)

MN-4 builds the T*-map from G4's banked gradient statistics and asks whether SINKFORM's membership
law has measurement reach. §9's blind protocol requires the expectations to be in the journal
before scoring, so they are here, with the instrument stated first because one property of it
changes what the arm can even see.

### The instrument, and its censoring floor

The banked statistic is `cons_j = ‖Σ_t G_t[:,j]‖ / Σ_t ‖G_t[:,j]‖` over T = 24 frozen windows.
SINKFORM's r = μ/σ is recovered from it, but NOT by the naive `r = cons/√(1−cons²)`: with μ = 0
the numerator is a random walk of length ~σ√(Td) while the denominator grows like Tσ√d, so **cons
floors at 1/√T = 0.204 at T = 24**. The naive inversion therefore reports r ≈ 0.207 for a
coordinate whose true r is 0 — and the sink is the low-r set, so the floor sits exactly where the
measurement matters.

The corrected inversion, verified against simulation at T = 24 and T = 200 across r ∈ [0, 3]:

```
cons² ≈ (T r² + 1) / (T (1 + r²))      =>      r² = (T cons² − 1) / (T (1 − cons²))
```

Coordinates at or below the floor are reported as **censored** (T* = ∞), not as r = 0 — the
measurement says only "T* is longer than this batch can see". The censored fraction per cell is a
headline number of the arm, because a map that is mostly censored is not a map.

### The frozen contrast

All four scorers predict the measured `core32` address at k = 32, through the identical scoring
path G4 just validated:

| scorer | rule |
|---|---|
| `t_star_membership` | rank ascending by r (equivalently descending by T*) — SINKFORM's law |
| `activation_energy` | rank descending by activation RMS — **the named incumbent the KILL is written against** |
| `refined` | take the top-2k by activation, then keep the k of those with smallest r; ties in r broken by higher activation |
| `random` | the chance floor |

`refined` is the literal test of the KILL condition ("membership adds nothing over an
activation-energy-only baseline"). Its tie-break matters and is frozen here: where r is censored
it degenerates gracefully to plain activation order, so a fully uninformative r makes
`refined ≡ activation_energy` and the test correctly reports "adds nothing" rather than noise.

**Frozen rule.** LAW-HOLDS iff `refined` beats `activation_energy` on the paired per-cell contrast
with CI clear of 0 AND ≥ 1 registered retrodiction hits. NO-REACH iff `refined` does not beat
`activation_energy`. AMBIGUOUS otherwise.

### Registered predictions (mine, before looking)

| # | prediction | conf |
|---|---|---|
| BR1 | the censored fraction exceeds 0.5 in a majority of the 126 cells — T = 24 is a short batch and the sink is the low-r set | 0.70 |
| BR2 | mean r over the core32 address is LOWER than over its complement (a per-coordinate consistency signature exists on THIS substrate), ratio in [0.5, 1.0) | 0.55 |
| BR3 | `t_star_membership` alone scores BELOW `activation_energy`'s 0.4160 | 0.70 |
| BR4 | `refined` does NOT beat `activation_energy` → **NO-REACH** | 0.60 |

BR2 is the sharp one and I am close to a coin flip on it deliberately: G2's T3 found the V3
consistency signature flat (ρ_bank/ρ_pop spanning 0.899–1.066) beside an 8.4× delivery separation,
which is evidence against per-coordinate consistency selection — but that was a different
substrate, a different seed and a different estimator, and MN-4 is the first test of the question
on PG1's own gradients in the bank's own coordinates. Either answer is a result: BR2 confirmed
localises G2's puzzle to the estimator; BR2 refuted says the sink is not consistency-selected here
either, and SINKFORM Result 7 does not describe this substrate.


---

## 2026-08-19 — MN-5 pre-registration (committed BEFORE the arm is scored)

### The stratum, and why it is not the whole matrix

PLENUM's 50 units are heterogeneous: 16 film checkpoints (U3/U3c x 8 steps), the 24 official
`ft-*` fine-tunes, and 10 others (gemma-2b, pg1, pi0, pi05, u3, u3c, u4, stitch0, rand_dec,
matched_dw). MN-5 runs on the **24 `ft-*` fine-tunes only**. Pooling the rest is exactly the
"extrapolation outside the intervention family" risk §2 names for this arm, and it would also make
tier 0 incomparable — a film checkpoint's ΔW is measured from a different base than a fine-tune's.

**A systematic gap, disclosed:** all **49** unlabelled cells in the matrix are the **grounding**
faculty — every single grounding cell is unadjudicated. That is not scattered missingness, it is
one faculty missing entirely, so MN-5 runs on caption / ocr / reading / vqa and says so.

The split is **by unit**, sha1 content-hash of the unit id. A fine-tune contributes up to four
faculty cells sharing one ΔW; a cell-level split would put the same weight-delta on both sides of
the firewall and every tier would leak.

The outcome is binary — retained vs not-retained (consumed ∪ partial) — matching the two-class
convention the sealed predictors were scored on, so the floor and the tiers are commensurable.

### The ladder, and which rungs exist

| rung | feature | status |
|---|---|---|
| tier −1 | majority class from the train half | the FLOOR (freeze A12) |
| tier 0 | total ‖ΔW‖_F per fine-tune, from `dW_fro2_by_ft` | RUNNABLE — banked in `humboldt/humboldt_a1` |
| tier 0.5 | QUORUM curvature footprint | **BLOCKED-WITH-UNLOCK** |
| tier 1 | realized-motion / v̂ statistics | **BLOCKED-WITH-UNLOCK** |

Both blocks are on FEATURES, not compute, and both unlocks are named now rather than discovered
later. `quorum_verdict` banks capability-level quantities (`rho_break`, `per_capability`,
`redundancy_ratio_median`) and no per-fine-tune footprint. No realized-motion series exists for the
official fine-tunes — they are published endpoints, not trajectories. The natural unlock for
tier 1 is MN-1's FT-family stage, which produces per-fine-tune column write-energy profiles on
exactly these 24 units.

Beside the coarse threshold, the arm also reports the Spearman correlation of ‖ΔW‖ with each
unit's faculty-survival rate. A threshold fit on ~12 units is a blunt use of a continuous feature;
a null on the rank correlation is a much stronger statement than a null on the threshold alone.

### Registered predictions (mine, before looking)

| # | prediction | conf |
|---|---|---|
| MN5-a | tier 0 (‖ΔW‖) does NOT beat the majority-class floor out of sample → **NO-TIER-BEATS-DW** | 0.70 |
| MN5-b | \|Spearman(‖ΔW‖, survival rate)\| < 0.4 and its permutation p > 0.10 | 0.65 |

The reasoning behind both, stated so a hit cannot be claimed as insight after the fact: PLENUM's
four sealed predictors encode far richer priors than a single weight norm and all four scored
*below* a constant predictor, and the outcome is ~80% "retained" — there is very little variance
for any feature to explain. If ‖ΔW‖ nonetheless beats the floor, that is a genuine surprise and
the forecasting direction gains its first working feature.


---

## 2026-08-19 — MN-5 (the survival-predictor ladder) — NO-TIER-BEATS-DW

Artifacts: `mendel/mn5_metrics.json`, `mendel/mn5_gates.json`, `mendel/mn5_manifest.json`.

**Population as frozen.** 168 labelled cells over the 24 official `ft-*` fine-tunes and 4
faculties. Unit-level split: 14 units / 98 cells train, 10 units / 70 cells test.

### The result

| rung | test accuracy |
|---|---|
| tier −1, majority class ("retained") | **0.9429** |
| tier 0, ‖ΔW‖ threshold | **0.9429** |

Tier 0 does not beat its floor. **Verdict: NO-TIER-BEATS-DW.**

And the failure is specifically an OUT-OF-SAMPLE failure, not a failure to learn. The threshold
rule found a real, non-degenerate boundary on the training half — ‖ΔW‖ ≥ 60.05 ⇒ not-retained —
scoring **0.959 on train against a train majority of 0.878**, an 8-point gain. On the held-out
units that gain is exactly **zero**. This is what the unit-level firewall is for: had the split
been by cell, each fine-tune's four faculty cells would have straddled it and the same ΔW would
have appeared on both sides.

### The accuracy metric has no headroom here, and that is the more useful finding

Of 168 labelled cells only **16** are not-retained (12 train, 4 test). With four positive cases in
the held-out half, classification accuracy cannot discriminate between a good predictor and a
constant — the ceiling and the floor are 4/70 apart. Reporting "tier 0 scores 0.94" as a success
would be a cannot-fail statistic, and reporting "tier 0 fails to beat the floor" as strong evidence
of no relationship would be a cannot-win one.

The rank statistic is the one with power, and it is the reason my second prediction missed:

**Spearman(‖ΔW‖, per-unit faculty-survival rate) = −0.473, permutation p = 0.084 (n = 24 units).**

Negative, i.e. *larger total weight change → lower survival* — the intuitive direction. Not
significant at 0.05, but well outside what I registered. So the honest reading is: ‖ΔW‖ carries
directional information about survival that a classifier cannot exploit against a 94%-majority
outcome. This is a measurement-design finding for the whole forecasting direction — survival
prediction must be scored on a continuous or rank statistic, not on accuracy, until a stratum with
a balanced outcome exists.

### Prediction grid, filled 1:1

| # | prediction | conf | actual | outcome |
|---|---|---|---|---|
| MN5-a | tier 0 does NOT beat the majority floor → NO-TIER-BEATS-DW | 0.70 | 0.9429 vs 0.9429 | **HIT** |
| MN5-b | \|ρ\| < 0.4 and permutation p > 0.10 | 0.65 | ρ = −0.473, p = 0.084 | **MISS on both clauses** |

MN5-b missed in the direction of *more* signal than I expected, which is the more interesting way
to be wrong: I under-predicted the feature and over-trusted the accuracy metric.

### What is blocked, and the unlock that just got cheaper

Tiers 0.5 and 1 remain BLOCKED-WITH-UNLOCK on features (no per-fine-tune QUORUM footprint is
banked; the official fine-tunes are published endpoints with no motion trajectory). Given the
finding above, the tier-1 unlock via MN-1's FT-family stage is now more valuable than it looked at
freeze: it produces per-fine-tune column write-energy profiles on exactly these 24 units, which is
a *richer continuous* feature to correlate against survival rate — the readout that actually has
power here.

**Status (23 rows):** 5 run (G1, G2, G3, G4, MN-5) · 15 planned · 3 blocked-with-unlock.


---

## 2026-08-19 — MN-4 (the T*-map and the membership law) — NO-REACH

`results/mendel_mn4_v1`, 126 cells, k = 32. Artifacts: `mendel/mn4_metrics.json`,
`mendel/mn4_gates.json`, `mendel/mn4_manifest.json`.

**Provenance cross-check first.** MN-4's `activation_energy` scorer restricted to M-8's four types
gives **0.41597866552692** against G4's banked **0.41597866552692153** — agreement to 14
significant figures on an independently recomputed 72-cell subset. The banks and vectors are the
objects they claim to be. (The arm ran in 91 s; that is genuine, because after amendment A11 MN-4
performs no eigendecomposition at all — only top-k selections and set overlaps.)

### The result

| scorer | mean Jaccard vs the measured core32 address |
|---|---|
| `activation_energy` (the incumbent) | **0.3941** |
| `refined` (energy pool, re-ranked by r) | 0.2760 |
| `t_star_membership` (rank by r alone) | 0.0459 |
| `random` | 0.0073 |

`refined` − `activation_energy` = **−0.118 [−0.143, −0.097]**, CI clear of zero *on the wrong
side*. **Verdict: NO-REACH** — membership does not add to an activation-energy-only baseline; it
subtracts from it.

The failure is informative rather than blank. `t_star_membership` scores 0.046 against a chance
floor of 0.007 — barely above random, so ranking coordinates by consistency is nearly useless for
locating the sink. And because `refined` re-orders the activation pool by that nearly-useless
signal, it actively destroys ordering that activation energy had right. Consistency carries a
little information about the sink and far less than energy does, so letting it override energy
costs 0.118 Jaccard.

### The censoring worry was unfounded — my BR1 was badly wrong

I predicted the T = 24 batch would censor most coordinates at the 1/√T = 0.204 consistency floor.
Measured censored fraction: **mean 0.0023, max 0.091**. Essentially nothing is censored — PG1's
gradient columns are far more consistent than I assumed, so the T*-map is well resolved and the
floor correction, while still necessary for correctness, turned out not to be load-bearing on this
substrate. Good to have built it; wrong about why.

### The consistency signature — the pooled number hid the structure

This is the question G2/T3 registered, and the pooled answer is misleading.

Pooled: mean r inside the sink / outside = **0.9591**, paired CI **[−0.109, +0.038]** on the
difference — includes zero. That reads as "no signature". But a sign test over the 126 cells gives
**80/126 cells with r_in < r_out, exact two-sided p = 0.0031** — a real directional effect. The
two disagree because the types are heterogeneous and pooling averages them away:

| type | r_in / r_out | activation_energy | membership |
|---|---|---|---|
| `k_proj` | **0.580** | 0.486 | 0.079 |
| `o_proj` | **0.809** | 0.235 | 0.033 |
| `q_proj` | 0.936 | 0.470 | 0.051 |
| `v_proj` | 0.959 | 0.473 | 0.059 |
| `up_proj` | 0.974 | 0.525 | 0.049 |
| `gate_proj` | 0.995 | 0.511 | 0.049 |
| `down_proj` | **1.460** | 0.059 | 0.002 |

So the signature is **real, concentrated in the attention input types — strongest at `k_proj`
(sink coordinates ~42% less consistent than the rest) — and REVERSED at `down_proj`**, whose sink
coordinates are ~46% *more* consistent. `down_proj` is also where activation energy collapses
(0.059 vs ~0.5 elsewhere); it reads on the 16384-dim MLP-intermediate axis rather than the
residual stream, and it behaves like a different object throughout.

Relative to G2/T3: the V3 substrate showed a flat consistency signature (ρ_bank/ρ_pop 0.899–1.066)
beside an 8.4× delivery separation. MN-4 on PG1's own gradients finds the signature is present but
**far too weak to locate the sink** — 0.046 Jaccard against 0.394 for energy. Both substrates agree
that consistency is not what makes the sink findable. SINKFORM Result 7 ("Adam's sink is the
low-consistency set") is directionally supported at `k_proj`/`o_proj` and contradicted at
`down_proj`, and in no case does it have the measurement reach the membership law needs.

### Prediction grid, filled 1:1

| # | prediction | conf | actual | outcome |
|---|---|---|---|---|
| BR1 | censored fraction > 0.5 in a majority of cells | 0.70 | 0.0 of cells | **MISS** |
| BR2 | mean r inside the sink LOWER than outside, ratio ∈ [0.5, 1.0) | 0.55 | 0.959 | **see below** |
| BR3 | `t_star_membership` alone scores below `activation_energy` | 0.70 | 0.046 vs 0.394 | **HIT** |
| BR4 | `refined` does NOT beat `activation_energy` → NO-REACH | 0.60 | −0.118 | **HIT** |

**BR2 is scored MISS by the frozen rule and the dual reading is banked** (§6/b). The hit condition
I committed required both the point estimate in [0.5, 1.0) *and* the CI to exclude zero, because
the claim asserted a signature *exists*. The point estimate 0.959 does lie in the registered
interval (literal reading: hit); the CI [−0.109, +0.038] includes zero (substantive reading:
miss); and the sign test is significant at p = 0.0031 (a third reading the registration did not
anticipate, favouring the claim's direction). Frozen scoring stands at MISS; all three readings
are reported rather than the one that flatters the registration.

2 of 4 retrodictions hit. Under the frozen rule LAW-HOLDS required `refined` to beat energy, which
it does not, so no retrodiction count could have rescued the arm.

**Status (23 rows):** 6 run (G1, G2, G3, G4, MN-4, MN-5) · 14 planned · 3 blocked-with-unlock.


---

## 2026-08-19 — MN-9 (the "what is L9" charter) — UNEXCEPTIONAL

Artifacts: `mendel/mn9_metrics.json`, `mendel/mn9_gates.json`, `mendel/mn9_manifest.json`.

The charter's object is "the lone L9 ultra-avoided direction — the single bottom eigenvector
separated 4.4× from the rest of the spectrum, never individually examined", upgraded because five
instruments converge at L9. Its KILL: the direction's properties are unexceptional against
matched-magnitude draws from the same spectrum tail.

**The 4.4× is exactly right and it is not the point.** Recomputed from the banked `gram_spectrum`
vectors, q_proj/L9 has λ₂/λ₁ = **4.435**. Verified. But the charter never asked whether 4.4× is a
*large* separation for a bottom eigenvalue in this bank library, and that comparison was free —
126 spectra are banked.

| comparison | result |
|---|---|
| rank across all 126 (type, layer) cells | **26th** |
| rank within q_proj's own 18 layers | **4th** |
| q_proj layers above it | L11 = 4.96, L12 = 4.87, L10 = 4.48 (L8 = 4.41, tied) |
| library maximum | v_proj/L2 = **18.34**, k_proj/L7 = 16.34 |

L9 sits inside a broad mid-depth plateau — q_proj L8–L13 all lie between 4.2 and 5.0 — and ten
cells elsewhere separate more, some four times more. (Caveat carried: `k_proj`/`v_proj` are MQA, so
each ΔW contributes rank ≤ 256 and their bottom eigenvalues are the noisiest in the library; the
within-q_proj rank of 4/18 does not depend on them.)

**The direction IS unusual against its own tail — and so is every other layer's.** Against 500
matched-magnitude draws from the same bottom-32 tail (the direction itself excluded from its own
null), 3 of 5 properties fall outside the 95% band:

| property | L9 | tail null band | outside |
|---|---|---|---|
| leverage max | 0.649 | [0.051, 0.195] | **yes** |
| participation ratio | 1.88 | [18.9, 78.1] | **yes** |
| activation-energy share | 0.206 | [0.003, 0.040] | **yes** |
| overlap with sink address | 0.641 | [0.333, 0.641] | no |
| mean r on top coords | 32.5 | [26.5, 35.6] | no |

So the L9 bottom direction is a near-spike: one coordinate carries 65% of it, and it carries 21% of
the layer's activation energy while a random tail direction carries 0.3–4%.

That looked like a finding until the null the charter also did not ask for. Repeating the whole
characterisation for **all 18 q_proj layers**, each against its own tail null:

```
L0 2 | L1 3 | L2 3 | L3 3 | L4 3 | L5 3 | L6 3 | L7 4 | L8 3
L9 3 | L10 3 | L11 3 | L12 3 | L13 4 | L14 4 | L15 3 | L16 3 | L17 4
```

Every layer's bottom-1 direction is outside its own tail null on 2–4 properties; the median is 3;
**L9 scores 3 and four layers (L7, L13, L14, L17) score higher.** Being a concentrated,
energy-carrying near-spike is what a bottom eigenvector *is* in this model, at every depth. It is
not a fact about L9.

**Verdict: UNEXCEPTIONAL. The KILL fires.**

### Scope, stated precisely

MN-9 tests ONE of the five instruments said to converge at L9 — the spectral direction. The other
four (GESTALT shape content, the position-decodability peak, read-column arrival, the 7.6×
position-0 spike) are untested here and are not touched by this verdict. What this arm establishes
is that the *spectral* leg contributes nothing: the direction was selected by a statistic that is
ordinary for that statistic, and its properties are shared by all seventeen of its neighbours. The
convergence argument should be re-examined with one fewer leg, and any future "N instruments
converge" claim in this program should carry the per-instrument null that MN-9's NULL B and NULL C
supply — otherwise convergence counts instruments that had no discriminating power.

**Status (23 rows):** 7 run (G1, G2, G3, G4, MN-4, MN-5, MN-9) · 13 planned · 3 blocked-with-unlock.


---

## 2026-08-19 — MN-7 (the SGD span signature) — BLOCKED-WITH-UNLOCK, both halves located

MN-7 asks whether an SGD-trained ΔW stays inside the activation span, as the theorem requires
(Adam puts ~36% outside). Its KILL: an SGD checkpoint showing substantial out-of-span motion breaks
either the theorem's premise or our span estimator.

The queue calls this "CPU on banked deltas" and it is not, because the arm needs TWO objects and
only one of them is banked. Both are now located precisely, which the queue entry did not do:

**1. An SGD-trained trajectory — FOUND.** `results/copernicus_m4c/out/_lag/` carries
`sgd_s0/lag_bank.npz` and `sgd_s1/lag_bank.npz` (393 MB each, two seeds) beside `adamw_s0/` as the
paired Adam arm. Verified present, and the atlas confirms the optimizer labels (6 `sgd` rows, 3
`adamw`). This is the only banked SGD training run in the bucket — `mercator_w2`/`w2c` ran the
optimizer grid as adam / block_adam / scalar_adam with **no sgd leg**, and `mercator_a3b` is
ExactAdam + ScalarDenomAdam. So the arm's SGD half exists but not where the queue implies.

**2. The activation SPAN — NOT banked anywhere, and the reason is specific.** The span test needs
the activation second-moment matrix E[x xᵀ] per site. Every activation artifact in this program
banks only its DIAGONAL: G4's `act_rms` is √(Σx²/n) per coordinate, and SHACKLETON's anchor
`actstats.npz` likewise stores `sum_sq` per coordinate. A diagonal cannot give a span — the
off-diagonal is exactly the part that says which directions the activations occupy.

**The unlock is cheap and specific**: G4's activation hook already accumulates `x.pow(2).sum(0)`
per site; accumulating `x.T @ x` instead gives the Gram, at ~1 GPU-h and ~4 GB fp32 for the six
residual types. That single change makes MN-7 runnable and would also give MN-2/MN-13 a proper
(non-diagonal) energy-matched control, which is a second reason to want it.

**Pairing worth noting:** MN-18 (blocked on the CURIOSITY append) runs the TENANT optimizer swap
over Adam / ScalarDenomAdam / SGD. If that arm ever launches it produces a *second*, lineage-native
SGD leg, so MN-7 and MN-18 should be run as one job rather than two.

Recorded as BLOCKED-WITH-UNLOCK rather than attempted on a diagonal proxy: a span statistic
computed from a diagonal is not a weaker version of the test, it is a different test that cannot
fail in the direction the KILL names.

**Status (23 rows):** 7 run · 12 planned · 4 blocked-with-unlock (MN-7, MN-15, MN-18, MN-19).


---

## 2026-08-19 — MN-1, THE MDE — frozen token INHERITED-BEYOND-TRAFFIC, and why that is not the reading

`results/mendel_mn1_backbone_v1`, 35 min on r7i. Artifacts: `mendel/mn1_metrics.json`,
`mendel/mn1_gates.json`, `mendel/mn1_manifest.json`. The G4 cross-reference block inside the run
reproduces the banked G4 values at `abs_diff = 0.0`.

### What was measured

| hop | k | observed | traffic null | haar | **delta** | CI | clears |
|---|---|---|---|---|---|---|---|
| `g2b→pg1` | 32 | 0.2648 | 0.3999 | 0.0075 | **−0.1351** | [−0.197, −0.077] | no (negative) |
| `pg1→pi0` | 32 | 0.3867 | 0.3341 | 0.0078 | **+0.0527** | [+0.031, +0.073] | **yes** |
| `pg1→pi05` | 32 | 0.3571 | 0.3329 | 0.0077 | **+0.0242** | [+0.006, +0.043] | **yes** |

Two hops clear at the primary k, so the frozen rule returns **INHERITED-BEYOND-TRAFFIC**. The
instrument was healthy: 0 / 4 / 2 cells excluded of 18 / 108 / 108 by the A7 split-half gate, no
VOID hop, and the full control trinity present on every statistic.

Note the scale first. Haar sits at 0.008; BOTH the parent's sink bank and the parent's activation
traffic land near 0.33–0.40. The sink address and the traffic address are each hugely better than
chance at saying where a hop declines to write, and MN-1 measures only the gap between them — a gap
of +0.05 on a 0.33 baseline.

### The rule's precondition fails, and it is the word "independent"

§2's rule reads "with CI clear of 0 at **≥2 independent hops**". The two hops that cleared share
PG1 as parent, and π0.5 descends from π0's line. Measured across the 103 cells both hops keep:

* Pearson(observed_π0, observed_π0.5) = **+0.863**
* Spearman(delta_π0, delta_π0.5) = **+0.550**, Pearson **+0.567**

They are largely one measurement, not two. Meanwhile the one genuinely independent hop —
`g2b→pg1`, a different parent, a different consensus cloud — goes **the other way**, and not
marginally: −0.135 [−0.197, −0.077]. There, gemma-2b's activation traffic predicts where the
gemma-2b→PG1 hop declined to write *better than gemma-2b's own sink bank does*.

So: **one lineage direction shows a small transport signal beyond traffic; the other independent
direction shows the reverse; and the two-hop requirement was met by two non-independent hops.** On
the rule's own independence condition the evidence is AMBIGUOUS, not INHERITED-BEYOND-TRAFFIC.

Per §6/e the frozen rule is not swapped after unblinding. Both readings are banked (§6/b): the
**frozen token is INHERITED-BEYOND-TRAFFIC**, and the **substantive reading is AMBIGUOUS with one
direction for and one against**. Every downstream use must carry the second.

This is the elegant-unification alarm in §8 firing exactly where it was aimed. "The sink is
inherited along the lineage" is the attractive sentence, the frozen rule produces it, and the
independence check is what stops it.

### Three more things that qualify it

**k-sensitivity.** At the secondary k=8, π0.5 does not clear ([−0.013, +0.056]) and only π0 does —
one hop, which the rule reads as AMBIGUOUS. A verdict that changes with the address width is a
marginal verdict.

**The hops' instruments are not identical, which weakens the cross-hop comparison.** gemma-2b's
bank covers `q_proj` only (18 cells vs 108), its consensus is over 12 *community* fine-tunes rather
than 24 *official* ones, and its traffic comes from SHACKLETON's anchor (98 windows, sdpa) while
PG1's comes from G4 (24 windows, eager). The negative sign at `g2b→pg1` is therefore not cleanly
comparable to the positive signs at the π hops. This does not rescue the positive result — it means
the one contradicting hop is also the one measured differently, and the program cannot currently
tell those apart.

**The signal has a consistent type structure.** Per type at k=32, both clearing hops are positive
on the residual-stream-reading types and **negative on `o_proj`**:

| type | π0 | π0.5 |
|---|---|---|
| v_proj | +0.125 | +0.022 |
| q_proj | +0.093 | +0.033 |
| up_proj | +0.056 | +0.036 |
| k_proj | +0.045 | +0.028 |
| gate_proj | +0.040 | +0.038 |
| **o_proj** | **−0.056** | **−0.014** |

`o_proj` reads the attention output rather than the residual stream. MN-4 found `down_proj` — the
other non-residual-axis type — behaving oppositely to the rest on the consistency signature. Two
arms, two instruments, the same split: whatever transport exists lives on the residual stream and
not on the types that read something else.

### Prediction grid, filled 1:1

| row | prediction | conf | actual | outcome |
|---|---|---|---|---|
| director §11 | "INHERITED-BEYOND-TRAFFIC at the family hops, TRAFFIC-ONLY toward π0" | 0.5 | the reverse: the π hops clear, the family-lineage hop is negative | **token right, direction MISS** |

The director's token is the one the rule returned, but for the opposite hops. The 24-fine-tune
family hop — the "family hops" half of that prediction — did NOT run in stage 1 and is untested;
it is the natural next measurement and would supply a genuinely independent third hop.

### What would settle it

The FT-family hop (24 children of PG1, each scored against a leave-one-out parent bank per freeze
A2) is the missing independent evidence, and it is the one hop whose 24 members are independent of
each other in a way π0 and π0.5 are not. `mendel_ft_family.py` is written and streams the family
once for MN-1's hop, MN-2 and MN-5's tier 1 together.

**Status (23 rows):** 8 run · 11 planned · 4 blocked-with-unlock.


---

## 2026-08-19 — MN-10 (the Bures repair) — NO-VARIANT-PASSES, but the instrument is not dead

Artifacts: `mendel/mn10_metrics.json`, `mendel/mn10_gates.json`, `mendel/mn10_manifest.json`.
Re-scored the banked GESTALT atlases (`gestalt_arm_d`, `gestalt_arm_d2`; pg1 / pi0 / ftmax / ftmin
× site9 / site14, K=32, d=2048, rank 2) under four cost variants.

**The frozen gate fails in all 32 cells. Verdict: NO-VARIANT-PASSES.** The clause that fails is
always the same one, and it is not the tail: `tau_move < tau_chance` (ORDERING) fails everywhere,
under every variant.

**But the medians separate in all 32 cells.** An atlas half matches its own other half better than
chance everywhere — median identity cost is 3.2×–11.3× cheaper than median chance cost under the
original cost, up to **15.7×** for whitened at pi0/site9. So the instrument carries real identity
signal. What it cannot do is put a THRESHOLD between identity and chance, because the two
distributions overlap in the tails that the frozen rule's p97.5-vs-p2.5 thresholds read.

That distinction matters and it changes the consequence. What is dead is the **per-component label
class** — GESTALT's survived / moved / died assignment, which needs a threshold. What survives is a
**distributional readout**: comparing whole cost distributions against the split-half band. MN-13
and MN-18 should be re-scoped to that readout rather than abandoned.

### The repairs trade against each other, which is why none wins

| variant | width ratio (tail) | median separation (signal) |
|---|---|---|
| original | 3.3 – 11 570 | 3.2 – 11.3 |
| whitened | 2.6 – 321 | 3.2 – **15.7** |
| **log1p** | **1.16 – 2.99** | 1.14 – 1.58 |
| relative | (same cost as original) | 3.2 – 11.3 |

`log1p` completely fixes the heavy tail — width ratio falls from 11 570 to 2.99 at pi0/site9 — and
in doing so squashes the signal with it, from 11.3× to 1.58×. `whitened` keeps the signal and keeps
a fat tail. Squashing the tail and preserving the separation are the same operation pulling in
opposite directions, which is why no variant clears both clauses.

### An error of mine that the artifacts caught

This module shipped claiming that `log1p`, being strictly increasing, "leaves the assignment
EXACTLY unchanged" and was therefore the free repair. **That is false.** The Hungarian assignment
minimises a SUM, and a monotone map on individual entries does not preserve the order of sums.
The counterexample is now a test:

```
C = [[1, 5], [5, 10]]        anti-diagonal wins: 5 + 5 = 10  <  1 + 10 = 11
log1p(C)                     diagonal wins:  0.693 + 2.398 = 3.091  <  3.584
```

My synthetic dry-run had "confirmed" the invariance — it passed because on that construction the
assignment happened to be the identity under both costs. A test that passes for the wrong reason is
exactly the cannot-fail failure this program is written against, and it took the real atlases
(`mn10_log1p_preserves_the_assignment` = false on pg1/site9) to expose it. Docstring corrected, the
gate demoted from "a failure here would be a bug" to RECORDED, and the counterexample pinned.

### site14, checked rather than inherited

The queue excludes L14 as having "no readout range". Scored anyway: site14's medians separate at
3.2–8.8×, comparable to site9's, and its tails are *narrower* (width 1.16–33.9 vs 1.30–11 570). So
the exclusion is not obviously right on this statistic. It stays excluded from the verdict because
the rider is frozen, but the ground for it should be re-examined — it is not "no range" by the
measure MN-10 reads.

**Status (23 rows):** 9 run · 10 planned · 4 blocked-with-unlock.


---

## 2026-08-19 — MN-11 (the flow-field mining pass, curiosity reserve) — DISCOVERY-REGISTERED

Artifacts: `mendel/mn11_metrics.json`, `mendel/mn11_gates.json`, `mendel/mn11_manifest.json`.
17 banked field tensors, ~72 MB, no GPU. Discovery register only — no confirmatory verdict.

**Named question, registered before any number was read:** where does the U3/U3c co-training
difference localise — across flow-matching time t, across the 50-step action-chunk horizon, and
across the action dimensions — and does that localisation develop across the film?

GESTALT had established *that* the contrast is real and never asked *where* it lives.

### Provenance and a null I got wrong first

The contrast trajectory reproduces GESTALT: **0.6178 → 0.4920 → 0.3677 → 0.3247 → 0.3156 →
0.3316 → 0.3019 → 0.3014** across steps 512→4096, and the endpoint 0.3014 matches GESTALT's banked
0.3025 to 0.4%.

My first null was wrong and the arm reported NOTHING-CLEARS because of it. I took the within-model
drift band as the **maximum over all 14 adjacent-checkpoint pairs** — which includes the 512→1024
gaps, early-training transients of **1.73 (U3)** and **2.24 (U3c)**, six to eight times the late
drift. No endpoint contrast could ever clear that, and a null that cannot be beaten is not a null.
The horizon-matched null is one checkpoint interval at the SAME point in the film: U3 3584→4096 =
**0.2517**, U3c 3584→4096 = **0.2608**. GESTALT's banked 0.2614 is that second number. Against the
matched band, 0.3014 > 0.2608 and the contrast **clears**. Both bands are banked so the effect of
the choice is visible.

**adim_valid = 7 of 32.** The tensors carry 32 action dimensions and 25 are padding, read from the
banks' own metrics. Averaging over all 32 would have diluted every profile ~4.6× with zeros.

### The answer: dimension-selective, and not stable

| axis | contrast dynamic range | drift-null range |
|---|---|---|
| **action dimension** | **2.17×** (0.2165 – 0.4694) | 1.26× (0.4643 – 0.5862) |
| flow-matching time t | 1.38× (peak at t = 0.3) | 1.48× |
| action-chunk horizon | 1.04× | 1.03× |

The co-training difference **localises on the action-dimension axis and nowhere else**. Its range
there is 2.17× and it is concentrated on **dim 0** (0.4694, more than twice the smallest dim),
while the drift null is nearly flat on the same axis (1.26×). Along flow-time the contrast is no
more selective than drift is; along the 50-step horizon both are flat to 4%, so whatever
co-training changes, it does not change it more at one point in the action chunk than another.

**But the pattern does not develop — it is not even stable.** Spearman between the per-dimension
profile at step 512 and at step 4096 is **0.179**. The dimensions carrying the difference at the
end of the film are not the ones carrying it at the start, so this is an endpoint property rather
than a converging structure, and the overall contrast's smooth decay (0.62 → 0.30) hides a
per-dimension pattern that is still moving.

### What this is and is not

One pair of units, 64 observations, 7 valid dimensions, one substrate. Registered as a discovery,
not a claim: the honest statement is "co-training's effect on π0's flow field is dimension-selective
at the endpoint, on an axis where training drift is flat, and the selected set is not stable across
training". The obvious follow-up is naming dim 0 physically — in a 7-DoF action space it is a
specific joint or the gripper — which would turn a geometric observation into a mechanical one, and
costs nothing but reading the LeRobot action spec.

**Status (23 rows):** 10 run · 9 planned · 4 blocked-with-unlock.


---

## 2026-08-19 — MN-6 (the LoRA column) — LORA-RESPECTS-CORE

`results/mendel_mn6_v1`, 27 min on r7i. Artifacts: `mendel/mn6_metrics.json`, `mendel/mn6_gates.json`.

**The corpus had to be built, because the one the queue names is not one.** Queue item 18 calls
this "one CPU pass over cached adapter deltas (banked LoRA corpora; X1a survivors post-dedup)".
`copernicus_x1a2/out/copernicus_x1a.json` is a census of **full** fine-tunes of
`lerobot/smolvla_base` and its `reject_reasons` explicitly contains *"adapter/LoRA repo (delta would
measure the adapter's rank)": 2* — it threw LoRA out on purpose. No S3 prefix in the bucket holds a
LoRA/PEFT/adapter corpus. So the arm censused HuggingFace for adapters declaring PG1 as base:
**256 found across 145 owners**, one per owner (111 rejected by the cap — the SmolVLA census's
41-repos-from-one-owner is why that cap exists), **40 used**, 1 skipped for carrying no LM-decoder
LoRA pair on our coordinate axis. Rank 8–16, α 8–32, one adapter using rsLoRA — the α/r (or
α/√r) scaling is read per repo, since a delta computed without it is wrong by a repo-dependent
constant.

**Positive control first:** the planted co-location is recovered at 0.899999999999999 against an
expected 0.9 (abs error 1e-15). The instrument is not VOID.

### The result

| | sink `core32` | energy-matched control |
|---|---|---|
| mean write fraction | **0.1193** | 0.1321 |

**LoRA writes 9.7% LESS of its energy into the sink than into an equally energetic subspace.**

| unit of analysis | delta | 95% CI |
|---|---|---|
| per cell (n = 4320) | −0.01283 | [−0.01342, −0.01219] |
| **per adapter (n = 40)** | **−0.01283** | **[−0.01659, −0.00967]** |

The banked CI is over cells, and 4320 cells come from only 40 adapters (108 each), so cells within
an adapter are not independent and a cell-level interval over-counts. Recomputed at the adapter
level the interval widens as it should and still excludes zero comfortably. Two more readings at
that level: **39 of 40 adapters** have sink < energy (sign test exact p = **3.7e-11**), and a
repo-label permutation on the sink fraction gives **p = 0.785**, so no small set of repos is
driving it.

Consistent across every type, strongest where the MLP reads the residual stream:

| type | gate_proj | up_proj | q_proj | o_proj | v_proj | k_proj |
|---|---|---|---|---|---|---|
| sink − energy | −0.0192 | −0.0166 | −0.0135 | −0.0106 | −0.0100 | −0.0071 |

### Why this matters, and the prediction it breaks

The arm's KILL was "LoRA deltas deliver into the core at matched-null rates → the storage threat
model re-scopes to full-FT attackers only, and every 'all fine-tunes avoid it' sentence takes a
full-FT qualifier." **The KILL does not fire.** The sink-avoidance property extends to PEFT, so no
full-FT qualifier is needed and item 14's realistic attacker — who runs PEFT — faces the same
avoided subspace.

The director's §11 row predicted the opposite at 0.6: *"LoRA does NOT respect the core (factor-space
divisor)"*. The mechanistic reasoning behind that prediction is sound — Adam's divisor acts on the
A/B factor coordinates, not on W's — and it is nonetheless wrong here. **MISS.** That the product
BA still lands away from the sink, without the optimizer ever seeing W's coordinates, is the
interesting part and is not explained by anything currently in the program.

### Caveats carried

The energy-matched control is built in the COORDINATE basis from G4's per-coordinate (diagonal)
activation energy. That is a legitimate energy-matched control and a coordinate-aligned one; G4b
banks the true activation eigenbasis and this contrast should be rebuilt on it. 233 of 4320 cells
sit ABOVE the band, so the avoidance is not uniform. And the effect is modest in absolute terms —
9.7% relative, not an order of magnitude.

**Status (23 rows):** 11 run · 8 planned · 4 blocked-with-unlock.


---

## 2026-08-19 — MN-13 and MN-14: their gates have resolved, and the two resolve differently

### MN-13 (arrangement/feature co-location) — RE-SCOPED, not blocked

MN-13 is gated on MN-10, which returned NO-VARIANT-PASSES. Read carelessly that blocks MN-13.
Read at the artifact it does not, for two reasons.

**First, MN-10's failure is specific.** The per-component survived/moved/died label class is dead
because no cost variant can put a threshold between identity and chance. But the medians separate
in 32/32 cells (1.1×–15.7×), so a DISTRIBUTIONAL readout — comparing whole cost distributions
against the split-half band — is intact. MN-13's arrangement leg should use that readout.

**Second, only ONE of MN-13's three legs depends on MN-10 at all.** The arm is "repaired-Bures
arrangement deltas + TESSERA feature turnover + the LATLOC L16/26 locus, each asked the same
question as MN-2". TESSERA feature turnover (`results/tessera_agg`) and the LATLOC locus
(`results/latloc_confirm2`) are independent of the Bures instrument entirely. Gating the whole arm
on MN-10 would have been an error of composition — one leg's instrument failing does not block the
other two.

Recorded state: **BLOCKED** in the ledger with the re-scope named, because the arrangement leg
needs the distributional readout built and the other two legs need their own artifact archaeology
that this session did not reach. The unlock is concrete and does not need new compute.

### MN-14 (T* at PLENUM grain) — BLOCKED-WITH-UNLOCK, and its prior is now low

MN-14 is gated on G2 **and** MN-4. G2 passed with riders. MN-4 returned **NO-REACH**.

MN-14 asks whether the theory tier beats **tier 1** out of sample at PLENUM grain. Two things stop
it, and only the first is a block:

1. **Tier 1 does not exist as a measured object.** MN-5 established that tiers 0.5 and 1 are
   BLOCKED-WITH-UNLOCK on FEATURES — `quorum_verdict` banks no per-unit curvature footprint, and
   the official fine-tunes are published endpoints with no motion trajectory. An arm whose task is
   "beat tier 1" cannot run without tier 1.
2. **Its foundation returned NO-REACH.** MN-4 showed the membership law ranks coordinates barely
   above chance (0.046 against a 0.007 floor) and that adding it to activation energy *subtracts*
   0.118 Jaccard. That is a result at the LINEAGE grain, not the PLENUM grain, so it does not
   settle MN-14 — but it lowers the prior sharply, and saying so is the honest way to carry it.

Recorded as BLOCKED-WITH-UNLOCK. The unlock is the same one MN-5 named: MN-1's FT-family stage
produces per-fine-tune continuous features on exactly the 24 units PLENUM labels, which is the
cheapest route to a real tier 1.

**Status (23 rows):** 11 run · 6 planned · 6 blocked-with-unlock (MN-7, MN-13, MN-14, MN-15,
MN-18, MN-19).


---

## 2026-08-19 — G4b (the activation span) — BANKED, and it unblocks MN-7

`results/mendel_g4b_v1`. 108 sites (6 residual types × 18 layers), top-512 eigenvectors of the
activation second-moment matrix plus the full spectrum, on the same frozen batch as G4 (base sha
and window count asserted equal before anything was computed).

**A fact worth having on its own.** The top-512 of 2048 directions carry a median **94.3%** of the
activation energy (min 86.0%, max 98.9%), and the spectrum's participation ratio is **2.6 – 7.2**.
Out of 2048 coordinates, effectively fewer than about seven directions carry the activation energy
at these sites. That is the massive-activation phenomenon stated as a number on this substrate, and
it is why a diagonal was never going to substitute for the span.

Consumers: MN-7 (the SGD out-of-span test) and MN-2/MN-13 (a non-diagonal energy-matched control).

---

## 2026-08-19 — MN-8 (magnitude structure as the object) — AMBIGUOUS, and the pooled number hides two clusters

`results/mendel_mn8_v1`, 126 cells. Artifacts: `mendel/mn8_metrics.json`, `mendel/mn8_gates.json`.

Ran on **five** per-coordinate statistics, not six: `topsigma_leverage` is a MERCATOR row-side bank
and is absent from the input-side library. Recorded, not silently dropped.

Overall median pairwise |Spearman| = **0.2297**, between the frozen CATALOG bar (0.2) and the
ONE-OBJECT bar (0.5), so the frozen token is **AMBIGUOUS**. Permutation null: median 0.0147,
p95 0.046 — so every pair below is above chance, but most only modestly.

The pooled median is the wrong summary, and the pair table says why:

| pair | median \|ρ\| |
|---|---|
| consistency_r ↔ gradient_magnitude | **0.865** |
| activation_rms ↔ gradient_magnitude | **0.656** |
| activation_rms ↔ consistency_r | 0.342 |
| activation_rms ↔ bottomsigma_leverage | 0.318 |
| activation_rms ↔ core32_leverage | 0.240 |
| bottomsigma_leverage ↔ core32_leverage | 0.219 |
| bottomsigma_leverage ↔ gradient_magnitude | 0.152 |
| core32_leverage ↔ gradient_magnitude | 0.143 |
| bottomsigma_leverage ↔ consistency_r | 0.092 |
| consistency_r ↔ core32_leverage | **0.063** |

**There are two clusters, not one anatomy.** A gradient/activation cluster — activation RMS,
gradient magnitude, consistency — coheres at 0.34–0.87. A weight-geometry cluster — `core32`
leverage and `bottomsigma` leverage — coheres weakly at 0.22. Across the two the coupling is
0.06–0.32, and the weakest pair in the whole table is consistency against `core32` leverage at
**0.063**, essentially unrelated.

So the arm's Q2 — "are coordinate-magnitude and activation-magnitude structure ONE anatomy or
TWO?" — has an answer, and it is **two**. What a coordinate's activations and gradients do is
nearly one object; where a coordinate sits in the consensus weight geometry is a different one, and
knowing the first tells you very little about the second. The frozen AMBIGUOUS token is the pooled
median splitting the difference between those two regimes; the substantive reading is the table.

This also bears on MN-4, independently. MN-4 found consistency ranking almost useless for locating
the sink (0.046 Jaccard against a 0.394 activation incumbent). MN-8 says why in a different
currency: consistency and `core32` leverage share almost no ordering at all (0.063). Two arms, two
instruments, the same conclusion — the sink's location is not a consistency fact.

**Q1 not attempted.** Whether one statistic unifies ≥3 of the six sightings needs each sighting's
per-coordinate data from six different programs' artifacts; adjudicating from headline numbers
would be the prose-quoting the provenance rule forbids. The six are named with their programs in
the metrics so the residual is a list.

**L0 mining (item 95) confirmed at the artifact:** 370,688 dead elementwise entries at L0 and
**exactly 0 at every one of L1–L17**. Layer-unique, as the queue recorded.

**Status (23 rows):** 12 run · 5 planned · 6 blocked-with-unlock. (G4b shares G4's roster row — it is the same gate's second half, not a 24th arm.)


---

## 2026-08-19 — MN-7 revisited after G4b: half the block is gone, half is not

G4b banks the activation span, which was one of MN-7's two missing inputs. The other half was
recorded earlier as "SGD deltas FOUND at `copernicus_m4c/out/_lag/sgd_s0|s1`". **That was too
optimistic and is corrected here.**

Read at the source (`infra/aws_pg/jobs/tenant_x.py:283`), `lag_bank.npz` stores `lag_V` — the
per-step motion **already projected into the core32 basis** — not ΔW. `copernicus_m4` consumes it
exactly that way, computing a diffusivity from the projected series. The companion
`core_basis.npz` holds the basis it was projected onto. So what is banked for the SGD arm is a
32-dimensional shadow of the trajectory, and the span test needs the full 2048-dimensional delta:
the whole question is how much of ΔW lies OUTSIDE a subspace, and a core-projected series has that
information removed by construction.

Corrected status:

| MN-7 needs | status |
|---|---|
| the activation span E[x xᵀ] | **RESOLVED** — `results/mendel_g4b_v1`, 108 sites, top-512 basis + full spectrum |
| an SGD-trained ΔW | **STILL BLOCKED** — `tenant_x4/out/sgd_s0\|s1` and `copernicus_m4c/_lag` bank the core-PROJECTED trajectory only |

The unlock is now small and specific: one short SGD fine-tune on pg that keeps ΔW (or a
`tenant_x`-style run with the delta added to what it saves). The TENANT harness already runs the
SGD leg — it simply discards the object MN-7 needs. Roughly half a GPU-hour.

Recording the earlier over-claim plainly: I wrote "SGD deltas FOUND" on the strength of a filename
and a directory listing, without reading what the file contains. The provenance rule says verify at
the artifact, and a listing is not the artifact.

**Status (23 rows):** 12 run · 5 planned · 6 blocked-with-unlock.


---

## 2026-08-19 — MN-17 (the REFEREE low-dose retest) — GENERIC-MOTION, at $0 GPU

The charter budgets "one GPU dose-cell job on pg" to re-run REFEREE's doses with controls matched
on realized motion. It did not need one. Every REFEREE cell banks a `motion_audit` (per-layer
`tot` / `in_sub` / `in_core` displacement at 20 checkpoints) and per-item eval scores, and the
question is answerable from those. Artifacts: `mendel/mn17_metrics.json`, `mendel/mn17_gates.json`.

**First, the reproduction.** Gains against the SAME-SEED baseline, paired at the item level over
400 items × 3 seeds:

| arm | gain | 95% CI |
|---|---|---|
| incore @ λ=1 | **+0.0225** | [+0.0100, +0.0350] |
| incore @ λ=4 | **+0.0208** | [+0.0042, +0.0375] |
| haar @ λ=16 | **+0.0208** | [+0.0100, +0.0325] |

REFEREE banked +0.023 / +0.021 for the two in-core doses. Reproduced.

**The premise is inverted.** The queue records the Haar control as having "under-dosed 0.28–0.31×
and VOIDed". Recomputed from the motion audits, that ratio is the Haar arm's motion measured **in
the core** — 0.362× the in-core arm's. That is not under-dosing; it is a Haar control correctly not
moving the core, which is the entire point of it. On the quantity a matched control must match —
**total realized motion** — the Haar arm moved **more**:

| channel | haar@16 / incore@1 | haar@16 / incore@4 |
|---|---|---|
| in_core | 0.363 | 0.029 |
| in_sub | 19.16 | 1.55 |
| **total** | **10.76** | **1.50** |

So the control was over-dosed by 1.5×–10.8×, not under-dosed. That inverts the correction the
charter anticipated, and it makes the banked comparison an **a fortiori** one: a control moving
1.5–10.8× more, in a random subspace, produces the same gain (+0.0208 against +0.0225 and +0.0208;
paired contrasts +0.0017 [−0.0100, +0.0133] and 0.0000 [−0.0150, +0.0158], both spanning zero).

**KILL fires. Verdict: GENERIC-MOTION.** The low-dose gain is not core-specific and the anomaly
closes.

**And there is a prior reason, which the arm's own framing had not reached.** Two BASELINE seeds —
nothing done differently — differ from each other by **−0.015, +0.025 and +0.040** in task accuracy.
The largest baseline-to-baseline difference (0.040) is **larger than any arm's gain** (0.021–0.023).
So before the core-specificity question arises at all, no arm here has cleared its own seed noise.
The item-level CIs exclude zero because 1200 paired items is a lot of items; the seed is the unit
that could have come out differently, and at n = 3 seeds it did, by more than the effect.

Recorded as a separate gate (`mn17_gains_exceed_baseline_seed_noise`, FAIL) rather than folded into
the verdict, because the frozen rule adjudicates control-matching and this is a different and
earlier objection.

**Residual, named rather than pretended away:** an exactly motion-matched Haar cell (η-scale ≈ 0.67
to match incore@4, ≈ 0.09 to match incore@1) would confirm directly. It is not required — an
over-dosed control showing the same gain already rules out core-specificity, and a lower-dosed one
could only show less under any monotone reading of dose.

**Status (23 rows):** 13 run · 4 planned · 6 blocked-with-unlock.


---

## 2026-08-19 — MN-16 (v-seeding with the computable dose) — offline half done, and it corrects the charter

Artifacts: `mendel/mn16_metrics.json`, `mendel/mn16_gates.json`. Pure math, control plane, $0.

### The charter's mechanism is wrong

Queue item 22: *"seeding v̂ … raises the coordinate's effective denominator, pushing its
drift-vs-jitter crossover out by a calculable number of steps."*

The crossover does not move. Under SINKFORM Result 6, T\* = τ·VarX / ρ², and seeding v̂ to v_s
scales the drift ρ by 1/√v_s and the jitter VARIANCE by 1/v_s, so

```
T*  =  (σ²/v_s) / (μ²/v_s)  =  σ²/μ²  =  1/r²        INVARIANT in v_s
```

Computed at five dose rungs: the ratio T\*(seeded)/T\*(unseeded) is **1.0 at every one**. A uniform
seed scales drift and jitter equally and buys exactly nothing at the crossover.

So whatever protection v-seeding gives is not a shifted crossover. It is a **transient** — v̂ decays
back to E[g²] — and the quantity to pre-register is that transient's length.

### The correct dose→horizon law

With v̂ seeded to v₀ and stationary second moment s² = E[g²], writing D = v₀/s² for the dose:

```
v̂_t = β₂ᵗ v₀ + (1 − β₂ᵗ) s²        suppression(t) = 1/√(1 + β₂ᵗ (D − 1))
half-power point (suppression = 1/√2):   T_p = ln(D − 1) / (−ln β₂)
```

Verified against direct recursion at 15 cells (D ∈ {4, 10, 10², 10³, 10⁴} × β₂ ∈ {0.99, 0.999,
0.9999}): **worst relative error 0.0063**.

**The pre-registerable prediction: the horizon grows only LOGARITHMICALLY in the dose.** At
β₂ = 0.999, each 10× of seed buys 2.09×, then 1.50×, then 1.33× more horizon — four orders of
magnitude of dose buy under 5× of horizon. You cannot buy protection by seeding harder.

But the method is not useless, and the range matters: **D = 100 already gives ≈ 4600 steps** at
β₂ = 0.999, which covers a realistic fine-tune. The honest characterisation is *range-limited in a
specific, checkable way*, not *ineffective*.

Pre-registered horizons, per rung (β₂ = 0.999): D=4 → 1098, D=10 → 2196, D=100 → 4593,
D=1000 → 6903, D=10⁴ → 9206.

### A design requirement the resolution gate produced

The mutant here is the error someone would actually make: fit the protection at one dose and assume
it scales proportionally. Calibrated to agree with the law at D = 10, it is **identical there** —
separation 0.0 — and diverges by 10× at D = 100.

That is not a broken check, it is the finding: **a single dose rung cannot distinguish a logarithmic
horizon from a linear one**, because any one-point calibration fits both. Separability is judged on
the off-anchor rungs (minimum separation 10.0σ) and the anchor's non-separability is recorded as a
requirement for the GPU half — it needs a dose **ladder** spanning at least a decade, not a dose.

### What remains, declared not skipped

The charter's incumbents are **EWC-lite AND replay at matched cost**, and its second KILL clause is
"realized horizons miss predicted ones". Both need training runs — three methods × dose rungs ×
seeds — and a protection benchmark that does not exist in this repo. That is the largest single
unbuilt item in the program. The offline gate above is what the house requires before that spend,
and it changes what those runs should measure: a decaying suppression window of length
ln(D−1)/(−ln β₂), not a moved crossover.

Recorded **BLOCKED-WITH-UNLOCK** with the offline half banked.

**Status (23 rows):** 13 run · 3 planned · 7 blocked-with-unlock.


---

## 2026-08-19 — MN-6 correction: 39.7% of its energy-matched controls were not matched

Found by auditing my own arm against an analytic value, and it changes MN-6's numbers slightly
without changing its verdict. Recorded here rather than folded silently into the entry above.

**The check that found it.** For a random 32-dim subspace of ℝ²⁰⁴⁸ the expected write fraction is
√(32/2048) = 0.12500. MN-6's measured haar band mean is **0.12453** — 0.4% agreement, which
validates the `write_fraction` instrument independently. The sink sits at 0.11930 (−4.6% vs chance)
and the energy-matched control at 0.13212 (+5.7%), exactly the ordering the design predicts. Then
the same audit checked whether the energy-matched control had actually matched, and 1716 of 4320
cells had not.

**The mechanism.** `conserved_core_probes.energy_matched_subspace` takes a `tol` that reads like a
guarantee and silently returns its closest attempt instead. Two failure modes, both present:

* **Structurally unreachable targets.** At `q_proj` L0 the sink captures **4.5e-5** of the
  activation energy. No 32-dim subspace of a 2048-dim space can capture that little, so the closest
  reachable one captures 1.6e-2 — **350× the target**.
* **Reachable targets it simply misses.** The routine picks an INTEGER m and draws Haar frames in
  span(top-m), so achievable energies form a discrete ladder whose rungs exceed 3% at small
  targets. Measured hit rate on a lognormal profile: 0% at target 0.05, 40% at 0.15, 45% at 0.30.

**The bias runs toward my own conclusion**, which is why it needed recomputing rather than a
footnote: a control capturing MORE energy than the sink shows a higher write fraction, inflating
apparent sink-avoidance.

**Recomputed. The verdict survives.**

| contrast | delta | 95% CI | adapters below |
|---|---|---|---|
| all cells, the frozen rule as scored | −0.01283 | [−0.01346, −0.01220] | 39/40 |
| **matched cells only (2604, 60.3%)** | −0.01325 | [−0.01402, −0.01244] | 39/40 |
| **vs the HAAR band** (no energy dependency at all) | −0.00523 | [−0.00571, −0.00478] | 29/40 |
| adapter-level, matched cells | −0.01318 | [−0.01697, −0.00994] | 39/40, sign p = 7.46e-11 |

All four recomputed from the banked atlas by `scripts/mendel_energy_match_recompute.py`, output at
`mendel/mn6_energy_match_recompute.json` — not from this page's prose. Two numbers I first wrote
here were wrong and are corrected above: the sign-test p was the ONE-sided value (the two-sided
test is 7.46e-11), and the CI bounds move in the last digit under the script's bootstrap seed.

The matched-subset contrast is slightly LARGER than the all-cells one, so the unmatched cells were
diluting the effect rather than creating it. And the haar comparison, which has no energy-matching
dependency whatsoever, is independently significant. **LORA-RESPECTS-CORE stands on both controls.**

**Scope beyond this arm.** The §13 ledger row for that surface reads "REUSED | verified :237" — it
was verified to EXIST, not to WORK. Every program that called it without checking the returned
energy has the same exposure. MENDEL's fix is `mendel_core.energy_matched_control`, which returns
the match quality and a `matched` flag; `conserved_core_probes` itself is left alone because
changing its behaviour would silently move other programs' banked comparisons.

**Consequence for MN-2, which is running now.** `mendel_ft_family` uses the same unchecked helper,
so its energy-matched control will have the same exposure and its result must be read on the
matched subset and against the haar band, exactly as above. Noted before its numbers land, so the
restriction is not a post-hoc choice.


---

## 2026-08-19 — MN-2: the faculty write avoids the sink, and the frozen rule cannot say so

Ten full fine-tunes of PG1, 108 cells each, 1080 cells. Write fraction of each fine-tune's ΔW
into the banked `core32` sink, against an energy-matched control subspace and a haar band.

**The measurement.** Sink 0.03770, energy-matched control 0.11812, haar band 0.12496. Every one of
the 1080 cells sits BELOW the band; none sits above.

| contrast | delta | 95% CI | fine-tunes below |
|---|---|---|---|
| all cells | −0.08043 | [−0.08115, −0.07974] | 10/10 |
| matched cells only (690, 63.9%) | −0.08085 | [−0.08171, −0.08002] | 10/10 |
| vs the HAAR band | −0.08727 | [−0.08789, −0.08666] | 10/10, sign p = 0.00195 |

Recomputed from the banked atlas by `scripts/mendel_energy_match_recompute.py` into
`mendel/mn2_v2_energy_match_recompute.json`. The same energy-match defect MN-6 carried is present
here — 36.1% of cells had an unmatched control, worst 349× — and again the
matched-subset contrast is slightly LARGER than the pooled one, so the unmatched cells diluted
rather than created the effect. The haar contrast, which has no energy-matching dependency at all,
is larger still.

**Instrument validated a second time, independently.** The measured haar band is
0.124963 against the analytic √(32/2048) = 0.125 — 0.03% agreement. Whatever the sink number
means, the write-fraction instrument is reading the right chance level.

**The verdict is ENERGY-ONLY, and that token is wrong about the data.** The frozen rule is
one-sided: *SINK-COUPLED iff the sink fraction EXCEEDS the energy-matched band.* The sink fraction
never exceeds it — it is about a third of it — so the rule as written returns ENERGY-ONLY.

I first implemented that rule two-sided and it reported SINK-COUPLED. No freeze amendment (A1–A12)
licenses a two-sided reading, so the code was wrong and has been corrected; the verdict moves to
the less interesting token. But ENERGY-ONLY is supposed to mean *the placement is explained by
activation energy alone, the sink is not special*, and that is flatly contradicted by the
measurement: an equally-energetic subspace catches three times as much write. **The
pre-registration anticipated the wrong sign.** Both facts are recorded — the rule's verdict, and
the description of what was actually measured — and the token is not repaired by relabelling it
after seeing the data.

**The functional half.** Spearman between per-fine-tune sink fraction and PLENUM faculty survival
is 0.3027, against a total-‖ΔW‖ incumbent of −0.1470 on the same ten units, so the sink statistic
beats total write within this run. It does NOT beat MN-5's banked incumbent of −0.4734 in
magnitude; the sink-MINUS-energy statistic (0.5882) does. The gate as coded tests only the
within-run incumbent, which is what its name says, while the module's comment called MN-5's number
"a bar to clear" — it was never wired as one. Recorded, not quietly promoted.

**What this does not say.** Ten fine-tunes, one base, one activation corpus. The 24-fine-tune run
is still in flight and supersedes this one for the arm's headline.


---

## 2026-08-19 — MN-3: the frozen probe does not transfer through the core

**Correction to this entry's first version, which was wrong in two ways.** I described the four
arms as ABLATIONS of a subspace and reported the contrast as "retention". Both are wrong. The arms
are PROJECTIONS — the same frozen probe read THROUGH each 32-dimensional subspace — and the frozen
rule is on R², not on the secondary `retention` column. The verdict was right; the description of
what produced it was not. Recomputed below from `mendel/mn3` metrics rows, not from prose.

**The design.** A linear probe for the 32 most frequent token ids is fitted on PG1 inside a
subspace and frozen. Both the projection and the probe weights stay PG1's; a descendant's
activations are read through PG1's directions with PG1's probe. Four arms: `core` (the banked
core32 sink) is the treatment, `highway` (top-32 activation-energy directions from G4b) is the
structured control the kill is written against, `haar32` is the chance floor, `full` (unprojected
2048) is the ceiling. Eight units, three layers (4, 9, 14), site `q_proj`.

**The result, pooled over all eight units — the frozen rule.**

| arm | mean R² | paired contrast vs core | 95% CI |
|---|---|---|---|
| core32 (treatment) | +0.0890 | — | — |
| highway (structured) | +0.2009 | −0.1119 | [−0.1463, −0.0806] |
| haar-32 (chance) | +0.0803 | +0.0087 | [−0.0307, +0.0402] |
| full stream (ceiling) | +0.4021 | — | — |

The core subspace carries the frozen probe **worse** than the activation-energy directions, by a
margin whose CI excludes zero, and is **indistinguishable from a random subspace**. **NO-TRANSFER**,
with the kill firing on the structured control exactly as freeze amendment A9 requires. Scored on
haar instead — as the spec's original text had it — the contrast straddles zero and the verdict
would have been AMBIGUOUS. A9 turned a blurred read into a clean negative.

**The substructure, which the pooled number hides.** The eight units are not one population.

| stratum | core | highway | haar | full (ceiling) | core − haar |
|---|---|---|---|---|---|
| six `ft-*` fine-tunes | +0.1631 | +0.2506 | +0.1157 | +0.5638 | **+0.0474 [+0.0342, +0.0593]** |
| pi0 and pi05 | −0.1332 | +0.0519 | −0.0259 | **−0.0830** | −0.1073 [−0.1782, −0.0245] |

On the fine-tunes the core **does** beat chance, clearly and with a CI excluding zero — it is only
against the activation highway that it loses (−0.0876 [−0.1104, −0.0634]). The pooled
"indistinguishable from random" is produced by the two lineage models, where **the ceiling itself
is negative**: the frozen probe decodes nothing in pi0/pi05 through the full 2048-dimensional
stream, so no 32-dimensional slice of it can carry anything either. Those six rows are not
evidence that the core fails to transport; they are evidence that this probe does not reach the
robot models at all.

Under the ceiling-ladder discipline a unit whose ceiling is at or below zero cannot support a
transfer claim in either direction. The frozen rule pools all eight units and it is **not** being
re-scored on the six — that would be the post-unblind rule swap corrected in MN-2. Both readings
are on this page; the verdict is the rule's.

**What survives either way.** Against the structured control the core loses on every stratum: all
units −0.1119, fine-tunes −0.0876, lineage −0.1851. NO-TRANSFER does not depend on the pooling
choice. What the pooling choice changes is only whether the core also fails to beat chance.


---

## 2026-08-19 — MN-2 on the full 24 fine-tunes: ENERGY-ONLY, and the incumbent wins

The 10-fine-tune run journalled earlier was a companion; this is the arm. **24 fine-tunes,
2592 cells.** It supersedes the earlier entry, and it changes one of its conclusions.

**The co-location half — unchanged and larger.** Sink 0.04126 against an energy-matched control at
0.12099 and a haar band at 0.12498. **All 2592 cells sit below the band; none above.**

| contrast | delta | 95% CI | fine-tunes below |
|---|---|---|---|
| all cells | −0.07973 | [−0.08035, −0.07911] | 24/24 |
| matched cells only (1656, 63.9%) | −0.07989 | [−0.08065, −0.07918] | 24/24 |
| vs the HAAR band | −0.08371 | [−0.08426, −0.08317] | 24/24 |
| per-fine-tune, matched cells | −0.07989 | [−0.08340, −0.07616] | 24/24, sign p = 1.19e-07 |

Recomputed from the banked atlas into `mendel/mn2_v1_energy_match_recompute.json`. Instrument
validated a third time: measured haar band 0.124975 against the analytic √(32/2048) = 0.125.

**Verdict ENERGY-ONLY** under the frozen rule as written, which requires the sink to EXCEED the
band. It does the opposite, on every cell. The token still misdescribes the measurement — an
equally-energetic subspace catches three times the write — and the pre-registration's sign error is
recorded above, not repaired here.

**The functional half FAILS, and this reverses the companion run.** The gate asks whether the sink
statistic beats the total-‖ΔW‖ incumbent as a predictor of PLENUM faculty survival:

| statistic | Spearman vs survival | n units |
|---|---|---|
| sink fraction | +0.2640 | 24 |
| sink minus energy-matched | +0.1420 | 24 |
| **total ‖ΔW‖ (the incumbent)** | **−0.4741** | 24 |

`mn2_beats_the_total_write_incumbent`: **FAIL**. On the 10-unit companion I wrote that the sink
statistic beat total write within that run — it did, because on those ten units the incumbent was
only −0.1470. On all 24 the incumbent is −0.4741, which is also, to three decimals, MN-5's banked
−0.4734 computed independently on the same stratum. **The ten-unit subsample understated the
incumbent by a factor of three, and my earlier sentence was an artifact of it.** Corrected here.

The gate's own note states the consequence: *a sink statistic that does not beat total ‖ΔW‖ is the
same finding in new coordinates, not a co-location finding.* The write avoids the sink — that is
solid, on 2592 cells against two independent controls. But as a *predictor of what a fine-tune
costs a faculty*, knowing how far the weights moved beats knowing where they moved.


---

## 2026-08-19 — MN-13: RETRACTED pending a re-run (a key collision pooled the k ladder)

**The numbers first published in this entry were wrong and are withdrawn.** The run exited 0, every
gate recorded, and the metrics were internally consistent — and the headline contrast silently
pooled all three k rungs instead of scoring the pre-registered k = 32.

**The bug.** `MT.colocation_cell` returns its own `"k"` — the width of the sink bank, always 32.
MN-13 built each row as `{"hop": …, "k": <ladder rung>, **hop_cell(...)}`, and a dict spread that
lands *after* a same-named literal overwrites it. So every one of the 810 rows was stamped k = 32.
The primary filter `[c for c in cells if c["k"] == 32]` then selected **all 810 cells instead of
270**, and `k_ladder_contrasts` collapsed to a single entry. Nothing failed; the job reported a
number for a rung it had not isolated.

**Caught** by an infrastructure agent noticing that `k_ladder_contrasts` held only one key when the
log showed all three rungs completing, and confirmed at the artifact: `Counter(c["k"] for c in
cells)` is `{32: 810}` where 3 hops × 18 layers × 5 types = 270 per rung.

**What the atlas can still say.** The atlas rows were gated on the LOOP variable, not the corrupted
row label, so it holds exactly the 270 true k = 32 cells. Recomputed from it:

| contrast | published (pooled, WRONG) | true k = 32 |
|---|---|---|
| sink vs energy-matched | −0.00687 [−0.00921, −0.00442] | **−0.01201 [−0.01597, −0.00838]** |
| sink vs haar | +0.03153 [+0.02850, +0.03463] | **+0.02674 [+0.02316, +0.03034]** |
| sink mean | 0.15651 | **0.15174** |

The qualitative reading survives — arrangement change lands in the sink above chance but below an
equally-energetic subspace — but the effect against the energy control is nearly **twice** what was
published, and the band counts (254 above / 154 below) were pooled over three rungs and are
unusable. The hop-shuffle p and the AMBIGUOUS verdict both derive from the pooled set and are
withdrawn with the rest.

**Fixed and re-running.** The ladder rung is now `k_stiff`, a name that cannot collide, the spread
goes first, and `aggregate` refuses a run in which every cell sits at the primary rung — the
signature of exactly this collision. A dict-level test reproduces the overwrite. The corrected
numbers will be banked from the re-run, not from this recomputation.

## 2026-08-19 — MN-12: the width-8 kernel does not replicate across consensus re-draws

The second of MN-12's two kill clauses — *kernel coordinates unstable across consensus re-draws* —
answered from banked artifacts on all **24** fine-tunes (108 cells, 200 bootstrap pairs per cell).
A re-draw bootstraps the fine-tune cloud and rebuilds a coordinate-level consensus; the statistic
is the Jaccard agreement between the width-8 kernels of **two independent resamples**, not between
a resample and the full cloud, because a subsample necessarily overlaps its own superset.

**Median re-draw agreement 0.4545 against a 0.5 bar, with 38 of 108 cells stable. Verdict
AMBIGUOUS.** The kernel is neither reproducible nor noise: two independent draws from the same
cloud agree on roughly four or five of eight coordinates.

**By type**, and the spread is the interesting part:

| type | agreement | | type | agreement |
|---|---|---|---|---|
| up_proj | 0.6889 | | q_proj | 0.3333 |
| v_proj | 0.6000 | | gate_proj | 0.3333 |
| o_proj | 0.4545 | | **k_proj** | **0.1048** |

`k_proj` is the least stable by a factor of six. It is also the narrowest matrix on this
architecture — MQA gives it 256 output rows against `up_proj`'s 16384 — so its per-coordinate
column energy is a sum over 64× fewer numbers and is correspondingly noisier. That is the same
architectural fact that forced amendment A11 (a single hop's Gram on `k_proj`/`v_proj` has a
1792-dimensional null space), showing up again in a different statistic.

**A disclosed construction gap.** The banked kernel is an EIGENBASIS of the consensus Gram; the
re-draw is over COLUMN ENERGY, because per-fine-tune Grams are not banked (43 GB) and column
energies are. Median agreement between the two constructions is **0.3333**, recorded before asking
whether either is stable. So this arm bounds coordinate-level consensus stability, not eigenvector
stability, and the two are only a third in agreement to begin with.

### A dead branch in my own frozen rule

The rule reads: KERNEL-REPLICATES iff agreement ≥ 0.5 on ≥ half the cells; **FLUKE iff median
agreement is at or below the haar floor**; else AMBIGUOUS.

The measured haar floor is exactly **0.0**, so the FLUKE branch fires only on exactly zero
agreement. Measured directly: over 400 draws of two independent random 8-subsets of 2048
coordinates, mean Jaccard is 0.00283, **median 0.0, 95th percentile 0.0**, and **95.75% of draws
are exactly zero**. With k = 8 out of n = 2048 a random pair almost never shares a coordinate, so
*any* non-trivial agreement is astronomically above chance and FLUKE was unreachable no matter what
the data said.

That is a defect in the pre-registration, not a result. The three-branch rule had two reachable
branches, and the verdict was decided entirely by the 0.5 bar. It is the same failure mode recorded
for MN-16's offline half — *a single dose rung cannot distinguish the logarithmic law from a linear
one* — and for MN-2's sign error: a rule written without checking that each branch can actually
fire. **The floor a rule compares against must be measured before the rule is frozen, not after.**
The verdict stands as scored; the rule is not re-written after unblinding.

**Not attempted:** the arm's first kill clause, the k-profile re-score on a third split, needs the
A1r v0.9 kernel instrument and up to two inference jobs. Named, not dropped.


---

## 2026-08-19 — MN-16b: the v-seeding horizon law is real, and systematically optimistic

MN-16's second kill clause — *realized horizons miss predicted ones* — answered on a real
fine-tune. This does **not** adjudicate MN-16: all three of its frozen verdicts (BEATS-BOTH,
BEATS-EWC-ONLY, NO-BETTER-THAN-REPLAY) name EWC-lite or replay, neither of which exists here, so no
token is claimable and none is claimed. The first clause is untouched.

**The design.** Warm Adam's v̂ to equilibrium (120 steps, β₂ = 0.99), then multiply the second
moment of a random **half** of each tracked matrix's input columns by the dose D. The other half is
the control: the same matrix, the same step, the same gradients — the seed is the only difference
between them. The suppression of the per-step update is then predicted, not fitted:

    ρ(t) = 1 / √(1 + (D−1)·β₂ᵗ)   and   T_p = ln(D−1) / (−ln β₂), exactly where ρ = 1/√2

so predicted and realized are the same quantity read two ways. Six sites (q_proj and v_proj at
L0/L8/L17), three doses spanning a decade and a half, 600 measured steps.

**The measurement is valid before it is interpreted.** Adam's update is m̂/(√v̂ + ε), so if √v_eq is
not large against ε the experiment measures ε rather than seeding. Measured margin **11618×**,
against the 100× I required. And ρ at step 1 lands where the law says: 0.5304 measured vs 0.5019
predicted at D=4, 0.3401 vs 0.3177 at D=10, 0.1092 vs 0.1005 at D=100.

**The result.**

| dose | predicted T_p | realized (6 sites) | mean rel. error |
|---|---|---|---|
| 4 | 109.3 | 77.9 · 93.3 · 78.8 · 94.8 · 98.3 · 78.9 | **0.212** |
| 10 | 218.6 | 198.6 · 198.5 · 169.5 · 203.3 · 206.1 · 180.3 | **0.092** |
| 100 | 457.2 | 431.4 · 440.1 · 399.8 · 451.0 · 453.6 · 430.1 | **0.047** |

Nothing was censored; every cell crossed its threshold inside 600 steps.

**Two structures, both clean.** The realized horizon is shorter than predicted in **18 of 18
cells** — the law never underpredicts — and the error **falls monotonically with dose**, 0.212 →
0.092 → 0.047. A one-sided bias that shrinks as the dose grows is not noise around the law; it is
the law being systematically optimistic, most where the seed is weakest.

**The gate as frozen FAILS.** I pre-registered |T_realized − T_p|/T_p ≤ 0.25 at *every* cell. Three
cells miss, all at D = 4 (0.278, 0.279, 0.288). So `mn16b_realized_horizons_match_predicted` is
false and, under the arm's kill clause, the second disjunct fires.

**What that is worth, stated carefully.** The failure rests on a tolerance and a strictness I chose,
and 15 of 18 cells sit inside it. The defensible reading is not "the law is wrong" but: *the closed
form is accurate to within 5% at the dose that matters (D = 100 covers ~460 steps at β₂ = 0.99),
degrades to ~21% at D = 4, and is biased optimistic everywhere.* Anyone using it to size a
protection budget should treat it as an upper bound on the horizon, not an estimate of it.

**Why the offline half could not have found this.** It verified the same law against a *simulation*
of Adam, to a worst relative error of 0.6%. On a real fine-tune g² is non-stationary, the β₂
equilibrium drifts as the loss falls, and every other parameter is moving at once — and against
that the same law is off by 5–21% in one direction. The gap between 0.6% and 21% is the entire
value of having run it.


---

## 2026-08-19 — MN-7: SPAN-CLEAN. SGD's update stays in the activation span; Adam's leaves it

The arm was blocked because no banked SGD delta exists — `tenant_x4`/`copernicus_m4c` bank the
core-PROJECTED trajectory, not ΔW — and the recorded unlock was *one short SGD run keeping the
delta*. Rather than pair a new SGD run against banked Adam fine-tunes, which share neither corpus
nor steps nor learning rate, this job runs **both optimizers from one snapshot of the initial
weights, on the same wikitext windows in the same order, for the same 200 steps**. The optimizer is
the only difference between the two arms. q/k/v/o_proj across all 18 decoder layers, fp32 (bf16's
8 mantissa bits would quantise the very direction being measured), 72 sites.

**Both optimizers moved.** SGD loss 3.094 → 2.850, Adam 3.003 → 2.734. Median ‖ΔW‖ 0.0186 for SGD
against 0.220 for Adam — Adam travelled about twelve times further, which is why the statistic is
deliberately a *ratio* of norms and cannot be moved by distance travelled.

**The result, at the pre-registered r = 512.**

| | out-of-span fraction |
|---|---|
| SGD (treatment) | **0.2194** |
| Adam (structured control) | **0.6381** |
| SGD with its input coordinates permuted (shuffle) | 0.8679 |
| a random subspace of the same rank (analytic) | 0.8660 |

`sgd − adam` = **−0.41867 [−0.44180, −0.39422]**, and `sgd − its own shuffle` = **−0.64845
[−0.66502, −0.63054]**. All **72 of 72** cells sit below the matched-random band, spanning all four
trained types and all 18 layers. **Verdict SPAN-CLEAN.**

**The shuffle control is the check that makes the rest believable.** Permuting ΔW's input
coordinates keeps every entry and the entire spectrum and destroys only the alignment between the
update and the activation basis. It lands at 0.8679 against an analytic chance level of
√(1 − 512/2048) = 0.8660 — **0.2% agreement**. So the instrument reads exactly chance when the
alignment is removed, and the SGD number is alignment, not arithmetic.

**The ladder, which shows this is not a threshold artifact.**

| r | analytic random | SGD | Adam |
|---|---|---|---|
| 8 | 0.9980 | 0.6714 | 0.9607 |
| 32 | 0.9922 | 0.5365 | 0.9088 |
| 128 | 0.9682 | 0.3488 | 0.8203 |
| 512 | 0.8660 | 0.2157 | 0.6675 |

The gap is present at every rank and widens as the span grows. At r = 8 — eight directions out of
2048 — SGD already captures a third of its update's energy while a random subspace captures
essentially none.

**One number disagrees with the program's own prior.** The banked claim carried into this program
was *Adam ~36% outside*. Measured here Adam is **66.8%** outside at r = 512. The setups differ —
this is a 512-of-2048 span estimated on wikitext from a 200-step run, against whatever corpus and
rank the banked figure used — so it is not a contradiction so much as a warning that the "36%" is
not a portable constant. The **ordering** is what the mechanism predicts and the ordering is what
replicated, hugely.

**Scope, stated not glossed.** Only q/k/v/o_proj are trained and measured; gate/up/down_proj are
frozen, because training all seven means ~1.8 B trainable parameters plus Adam states beside an
fp32 3 B model, which does not fit on one L40S. The restriction is **identical for both
optimizers**, which is what the contrast requires. The claim is therefore about attention
projections, and the mechanism — SGD's update is a sum of outer products with the layer inputs and
so inherits their spectrum, while Adam's coordinate-wise m̂/√v̂ normalisation flattens it — is not
specific to them.


---

## 2026-08-19 — MN-13 v5: the corrected run, and a sign flip the collision was hiding

The re-run after the key-collision retraction. It reproduces the recomputation from v4's atlas
**to five decimals** — sink vs energy-matched −0.01201 [−0.01592, −0.00837] against the predicted
−0.01201 [−0.01597, −0.00838]; sink vs haar +0.02674 [+0.02316, +0.03035] against +0.02674
[+0.02316, +0.03034]. The retraction analysis was right, and the corrected numbers are now banked
from a run rather than from an arithmetic patch.

**The frozen rule, at the pre-registered k = 32** (270 cells, not the 810 the collision produced):

| contrast | delta | 95% CI |
|---|---|---|
| sink vs energy-matched | −0.01201 | [−0.01592, −0.00837] |
| sink vs energy-matched, matched cells only (66) | −0.02157 | [−0.03067, −0.01318] |
| sink vs haar | +0.02674 | [+0.02316, +0.03035] |

Sink mean 0.15174, energy-matched 0.16375, haar 0.12500. **92 cells above the band, 34 below.**
**Verdict AMBIGUOUS** — the sink does not exceed the energy band (so not SINK-COUPLED) but does
exceed it somewhere (so not ENERGY-ONLY). Hop shuffle p = 0.310; still no per-hop structure.

### The ladder, which the pooled number could not show

Across the ladder the sink, the energy control and the haar band are **identical** — only the
object changes, because k sets the rank of the stiff subspace whose motion is being measured.

| k (stiff rank) | sink | energy-matched | delta | 95% CI |
|---|---|---|---|---|
| **8** | 0.19190 | 0.18251 | **+0.00940** | **[+0.00459, +0.01434]** |
| 32 | 0.15174 | 0.16375 | −0.01201 | [−0.01592, −0.00837] |
| 128 | 0.12587 | 0.14386 | −0.01799 | [−0.02097, −0.01504] |

The sign **flips**, monotonically, and the k = 8 interval clears zero. Arrangement change measured
on the eight stiffest curvature directions lands in the sink *more* than an equally-energetic
subspace predicts; measured on the top 128 it lands *less*. Averaged over the three rungs — which
is what the collision silently did — the flip cancels into a single muddy negative.

**This is registered as an observation, not promoted to a result.** The frozen rule scores k = 32
and the verdict stays AMBIGUOUS. Reading the k = 8 rung as the headline because it is the one that
clears zero would be choosing the rung after seeing the data, which is the same move the MN-2 sign
correction refused. What can be said: **the relationship between arrangement change and the sink
depends on which part of the curvature spectrum you look at, and that dependence was invisible
until the ladder was actually separated.**

**Unchanged caveat.** The energy-matched control still only holds on 71 of 270 cells (26.3%, worst
miss 4116×), for the reason recorded before: this arm builds its control on the real activation
eigenbasis, where the sink's energy share is often below anything a 32-dimensional subspace can
reach. Restricted to the 66 matched cells at k = 32 the direction is unchanged and larger
(−0.02157). The haar contrast has no energy-matching dependency at all.
