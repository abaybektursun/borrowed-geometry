# CONFLUX — result: the shared fine-tune backbone is the consensus write, not the sensitive subspace

**One-line answer.** On PG1, the rank-normalised overlap of the shared fine-tune backbone `U_bb`
with the base model's sensitive subspace `U_sus` is **0.057** at the primary rank r*=5, while its
overlap with the consensus write `U_wr` is **0.44** — so `U_bb` **is the write, not the sensitive
subspace**. `U_bb` does lean toward the sensitive *top* beyond a random stiff-shell direction (sealed
excess CI **[+0.011, +0.053]**, surviving the sink quotient), but that lean is weak, low-rank, and far
smaller than its identity with the write. **Verdict: H_shell_top_ambiguous** — the elegant identity
`U_bb = U_sus` is disconfirmed by the null built to test it. Pre-registered, seed-stable, confirmed on
a sealed half.

Eval-only, cached-weights, CPU. Spec `2026-07-14_conflux_spec.md`; amendments A1–A4 in
`2026-07-14_conflux_journal.md`. Code @ `science/conflux a549a2a`. Artifacts:
`s3://pg-lineage-769063704696/results/conflux_{disc,conf,figures}`.

---

## 0. Setup (what was measured, on what)

Two rank-r subspaces of the d=2048 residual stream at L0, both cached, discovered independently:
- **`U_bb`** — the shared fine-tune backbone: `top-r eigvecs of (1/N)Σ_i U_iU_iᵀ`, `U_i` = top-r
  **left** singular vectors of the **raw** o_proj ΔW at L0 for each of N fine-tunes (no Q-projection —
  the non-circular estimator, amendment A1). Banked ΔW: `comwrite_a_anatomy2/scratch/o_proj__L0__*`.
- **`U_sus`** — the sensitive subspace: top-r eigvecs of the SPECTER/CARRY susceptibility operator Q
  (L0/dc/ppl), banked `carry_scope/carry_q_bank.pt` (k_stiff=679).

**Contrast.** `o(U_bb, U_sus) = ‖U_bbᵀU_sus‖²_F/r` against, in decisiveness order: (a) the **within-
stiff null** (a matched-rank random frame inside the top-679 stiff shell — the decisive control that
asks whether `U_bb` aligns with the *top* of the shell, amendment A2), (b) the Haar-2048 floor,
(c) the reference partners `U_wr` (consensus write) and `U_unt` (conserved core), (d) an activation-
energy-matched null. 24 PG1 fine-tunes split **12 discovery / 12 confirmation** (frozen sha1, A3);
r* promoted on discovery, tested **once** on the sealed half. FT-level pair-bootstrap CIs.

---

## 1. Results (numbered, quotable)

**R1 — the instrument reproduces HANDLE bit-exact.** Preflight recomputed HANDLE's `haar_p95` from the
banked Q eigenbasis to **Δ = 3.5e-18** (≤1e-6 gate) and `core_uwr_overlap_med` from the fp16-banked ΔW
to **Δ = 1.5e-5**. The overlap wiring and the ΔW-loading path are HANDLE's, exactly. Dry-run logic gate
19/19; wiring control `o(U_sus,U_sus)=1.0000000026`.

**R2 — headline (sealed, r*=5): `H_shell_top_ambiguous`.** `o(U_bb^conf, U_sus)` = **0.0574**,
seed-stable (two independent null seeds agree). It clears the Haar floor (excess CI **[+0.011,
+0.053]**) and the within-stiff null (excess CI **[+0.011, +0.052]**), so the alignment with the
sensitive top is real. But `o(U_bb, U_wr)` = **0.444** ≫ `o(U_bb, U_sus)` = 0.057, so
**excess_partner = −0.387**: the write is a far better partner than the sensitive subspace. H_identity
is disconfirmed at its named killer (the partner test). (The full-sample point excess is 0.054,
slightly above the bootstrap CI upper 0.052 — the mean-projector overlap is downward-biased under FT
resampling, so the reported CI is the conservative interval; CI-lo = +0.011 > 0 either way.)

**R3 — the backbone is the write.** `o(U_bb, U_wr) = 0.444` (discovery 0.501), `o(U_bb, U_unt) = 0.045`
(discovery 0.004). `U_bb` and `U_wr` are two estimators of the same object — the shared direction
fine-tunes write into — and they agree at ~0.5, while `U_bb` is orthogonal-to-floor with the conserved
core. The "universal skill route" is the consensus **write**.

**R4 — the top-lean is real but weak and low-rank, and not a gauge artifact.** The confirmation ladder
`o(U_bb,U_sus)` vs the within-stiff null: r5 0.057/0.003, r10 0.045/0.006, r20 0.034/0.013, r50
0.040/0.032, r150 0.091/0.090, r350 0.202/0.199, r679 0.362/VOID. The excess over the null is largest
at r=5 (**+0.054**) and decays to ~0 by r=150 — the write leans toward only the **top few** sensitive
directions, and is otherwise diffusely in the stiff shell. The **activation-energy null** (0.008) is
beaten too, and the **sink quotient** (projecting out the massive-activation coords 738/674/604/2015)
*strengthens* the excess to **+0.056** — the lean is not an artifact of the dominant residual direction.

**R5 — `U_bb` is not the coherent-damage carrier; `U_sus` partly is (Arm C).** Three-way at r=5:
`o(U_bb, carrier)` = **0.065** (the backbone is not HANDLE's top-8-spike carrier), while
`o(U_sus, carrier)` = **0.404** (the sensitive subspace shares 40% with the carrier — both are top
Q-eigenstructure). The triple overlap 0.055 is bounded by the backbone leg: the write sits outside the
sensitive∩carrier intersection.

**R6 — what is left of `U_bb` outside `U_sus` is the write, not the sink (Arm N).** 94.3% of `U_bb`'s
energy lies outside `span(U_sus)`; of that residual only **9.3%** sits on the massive-activation coords.
The backbone is a write-shaped object, not a sink-shaped one.

**R7 — a suggestive predictive edge for the backbone (Arm B, curiosity).** Across the 12 held-out
fine-tunes, the off-`U_bb` ΔW-energy fraction correlates with the banked assigned-task gain at
**ρ = −0.42**, versus off-`U_sus` at **ρ = −0.25** — backbone-membership tracks behaviour at least as
well as susceptibility-membership. Suggestive only (n=12, no significance claimed; the banked target is
a transfer gain, not a forgetting battery).

**R8 — the alignment concentrates at the input and late layers (Arm D).** Per-layer excess of
`o(U_bb^{(L)}, U_sus^{L0})` over the within-stiff null: **L0 +0.054** (strongest), decaying to a
mid-stack minimum **L7 +0.004**, then rising again to **L16 +0.030**. The write's lean toward the L0
sensitive top is a property of the early and late layers. (Bounded: only L0 Q is banked, so this reads
per-layer writes against the single L0 `U_sus`.)

**R9 — this clarifies HANDLE's "distinct backbone."** HANDLE reported its backbone overlaps `U_wr` only
0.037. That backbone was the **Q-projected** census (ΔW projected onto Q's top-20, then SVD): the
projection strips the write-aligned energy, leaving a residual that is (a) circular with `U_sus` by
construction (HANDLE R8's own disclosure) and (b) artificially orthogonal to `U_wr`. CONFLUX's
non-circular raw backbone shows the shared write direction is simply `U_wr`, which is moderately in the
stiff shell (o=0.36 at r=679) and weakly top-leaning, but is not a new third structure.

---

## 2. What this means

The question "is the subspace every fine-tune routes its skill through the same subspace the frozen
model is most sensitive in?" answers **no**. The route is the **consensus write**; the write leans
toward the top-few sensitive directions (consistent with CARRY's "writes are stiff") but is not the
sensitive subspace and is not a distinct third structure. The elegant unification that would have
snapped HANDLE + SPECTER + CARRY into one object is disconfirmed — cleanly, by the within-stiff and
partner controls, on a sealed half, seed-stable. The measurement drew the boundary it was built to draw.

**Against the IFF bar (predictive ∧ novel ∧ practical).** This is a **boundary / diagnostic** result.
It is *novel* (it corrects the interpretation of the HANDLE backbone and separates write from
sensitivity), and it carries a *suggestive* predictive hook (R7), but it makes no practical
faster/cheaper/higher-score claim and the predictive edge is not significance-tested. It does **not**
clear the IFF bar, and is reported as a boundary, not a claimed unification.

---

## 3. What we do not know

- **Single site / model / readout.** L0 residual stream, PG1 only, the ppl-mode Q. The vqa-mode
  operator is item-conditional (SPECTER `H_field`); no cross-layer Q is banked, so Arm D reads all
  layers against the L0 `U_sus`.
- **r*=5 is a low-rank statement.** The top-lean is a top-few-directions phenomenon; by r≥150 the write
  is indistinguishable from a random stiff frame. Whether a different site or a per-layer Q would move
  the lean deeper is untested.
- **Arm B is under-powered** (n=12, transfer gain not forgetting). The backbone's predictive edge is a
  lead, not a result.
- **The write's partial stiffness** (o(U_bb, top-679)=0.36) restates CARRY at the subspace level; the
  mechanism by which writes acquire their weak top-lean is not addressed here.

---

## 4. Pre-registered prediction grid (filled at unblinding)

Predictions were locked **before the discovery scan** (journal M0.5). All landed.

| Readout | Predicted | Landed (sealed) |
|---|---|---|
| `excess_haar` CI-lo > 0? | YES | **YES** [+0.011, +0.053] |
| `excess_within` CI-lo > 0? | weak YES | **YES** [+0.011, +0.052] |
| `excess_partner` CI-lo > 0? | NO | **NO** (−0.387; U_wr=0.44 ≫ U_sus=0.057) |
| r* | 20 or 50 | **5** (near miss — lower) |
| VOID rungs | 679 (maybe 350) | **679 only** |
| Verdict | H_shell_top_ambiguous | **H_shell_top_ambiguous** ✓ |
| Arm C: U_bb the carrier? | NO | **NO** (0.065) |
| Arm B: backbone predicts ≥ susceptibility? | comparable/weak | **backbone slightly better** (−0.42 vs −0.25) |

Seven of eight exact; r* landed lower (5, not 20/50) — the top-lean is even more concentrated at the
very top than predicted. The elegant `H_identity`, registered as a hypothesis-to-kill, was killed.
