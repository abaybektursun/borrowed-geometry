# MENDEL — freeze record (v1.0)

> **Status:** FREEZE. Executor: worktree `../ntm-frozen-gemma-mendel`, branch `science/mendel`.
> This document expands every attribute the program spec left underspecified (§2's standing
> instruction: "the executor expands any underspecified attribute AT FREEZE in this doc, never
> mid-run"), records the confounds found during preflight and how they are removed, and states
> the re-scopes forced by what is actually banked. Nothing here may change after the freeze SHA
> is stamped (§6/e).
>
> **Parent:** `2026-08-19_mendel_program_spec.md` (v0.1 DRAFT).
> **Ledger:** `mendel_ledger.json` — 49 surfaces, verified mechanically by
> `scripts/mendel_inventory.py`, not transcribed from the spec's §13 table.

---

## 0. What preflight changed, in one table

Every row is a decision made BEFORE any number was produced, with the artifact that forced it.

| # | Decision | Forced by (artifact) |
|---|---|---|
| A1 | MN-1's estimand fully specified: hop sink vs parent sink vs parent traffic | §2 leaves "sink-address overlap" ambiguous between three readings |
| A2 | **`pg1→ft_i` hops use a LEAVE-ONE-OUT parent bank** | PG1's `core32` is the consensus over exactly those 24 ΔW — measuring transport into one of its own constituents is circular |
| A3 | MN-1 restricted to the 6 residual types (n=2048); `down_proj` dropped-and-disclosed | the LOO parent bank (A2) needs one eigendecomposition per (cell, held-out FT); at `down_proj`'s 16384² that is 432 draws and does not fit §12's CPU budget |
| A4 | `g2b→pg1` hop restricted to `q_proj` (18 cells) | `shackleton_census_g2b` banked `q_proj` only (36 files: core32+anti32 × 18 layers) |
| A5 | The traffic null is the **incumbent that already won**, not a straw man | `mercator_w0gpu4`: M-8's REFUTER FIRED — predictor 0.3068 vs activation-magnitude **0.4160** Jaccard, beating it on only 12/72 cells |
| A6 | G4's "Jaccard 0.416-class" target identified as the **activation-magnitude baseline mean**, not the predictor's | same artifact; the completion report's M-8 note states both numbers |
| A7 | Per-cell **split-half address stability** added as a VOID-INSTRUMENT gate on MN-1 | a bottom-32 eigenbasis of a near-degenerate Gram has an arbitrary address; a cell whose own address is unstable cannot support a transport claim |
| A8 | PG1 activation-RMS is **not banked** → G4 recomputes it and banks the vectors | `mercator_w0gpu4` saved `predicted_score__*.npy` only; `act_rms` was consumed and discarded |
| A9 | MN-3's KILL rule re-pointed from the haar control to the **structured** control | §5's standing rule is "never haar alone"; the spec's MN-3 row named haar as the kill bar while listing highway-projection among its controls — an internal inconsistency |
| A10 | Arms whose external gate cannot land in this program are declared BLOCKED-WITH-UNLOCK up front, not discovered late | MN-15/MN-19 are gated on queue items 96/97 which belong to the executor relay, not to MENDEL |
| A11 | MN-1's HOP side is per-coordinate **column write energy**, not a bottom-32 eigenbasis | on MQA matrices (k/v_proj, ΔW is 256×2048) a single hop's Gram has a 1792-dim null space; measured recovery of a planted quiet set is Jaccard 0.03–0.10 (chance 0.008) vs 1.000 for column energy |
| A12 | MN-5's ladder floor is the **majority-class rate (0.8393)**, not the sealed predictors' 0.4821 | G3, recomputed: over PLENUM's 112 adjudicated cells the outcome mix is retained 94 / consumed 11 / partial 7, and all four sealed predictors score BELOW a constant "always retained" predictor |

---

## 0b. A11 — why the hop side is not an eigenbasis

The parent of a hop has a fine-tune CLOUD, so its `core32` — the bottom-32 eigenspace of the
consensus Gram — is a well-posed object and is used unchanged. A single hop has no cloud, and
applying the same recipe to one ΔW breaks on this architecture:

* `k_proj` / `v_proj` are **MQA**: ΔW is 256×2048, so ΔWᵀΔW has rank ≤ 256 and a **1792-dimensional
  null space**. Its "bottom 32 eigenvectors" are drawn essentially arbitrarily from that null
  space.
* `q_proj` / `o_proj` are exactly square, so a row-subsampled stability probe (A7) makes each half
  rank-deficient (1024 < 2048) — the instrument could not check itself.

Measured on a ΔW with a KNOWN planted quiet coordinate set (n=2048, k=32, chance Jaccard 0.008):

| shape | eigenbasis recovery | column-energy recovery |
|---|---|---|
| 256×2048 (k/v_proj, MQA) | **0.03 – 0.10** | **1.000** |
| 2048×2048 (q/o_proj) | 1.000 | 1.000 |
| 16384×2048 (gate/up_proj) | 1.000 | 1.000 |

So the hop's sink address is frozen as **the k input coordinates with the smallest normalised
column write energy** `e_j = ‖ΔW[:,j]‖²/‖ΔW‖²_F`. This is not a weaker substitute for the
eigenbasis: it is exact wherever the eigenbasis is exact, and exact where the eigenbasis is not.
It is also a plain sum over output rows, which is what makes the split-half gate meaningful.

Direction convention, stated because getting it wrong would invert the arm: the PARENT's address
is the **top**-k by `core32` leverage; the HOP's is the **bottom**-k by write energy. Both name
"the sink", from the two sides.

Consequence for scope: all 6 residual types stay in (A3's `down_proj` exclusion is unchanged, for
cost). The pre-A11 plan would have had to drop `k_proj`/`v_proj` outright.

---

## 1. A1 — MN-1's estimand, fully specified

The spec's MN-1 row says "per-hop sink-address overlap ... vs the overlap PREDICTED by
base-activation traffic alone (M-8 scorer applied to each parent)". Three readings are compatible
with that sentence. The frozen one:

**A hop** is an ordered pair (parent model P, child model C) for which ΔW = W_C − W_P is
key-aligned and computable on the Gemma-1-2B decoder (18 layers).

**The hop's own sink address** `A_hop` — where THIS hop declined to write: the **bottom**-k input
coordinates by normalised column write energy `e_j = ‖ΔW[:,j]‖² / ‖ΔW‖²_F` (amendment A11; §0b
gives the measured reason this is not an eigenbasis).

**The transport predictor** `A_parent` — the PARENT model's own banked sink address: the **top**-k
coordinates by leverage `ℓ_i = ‖U[i,:]‖²` of its consensus `core32`
(`mercator_predict.measured_address`, reused verbatim — the same readout M-8's 0.4160 is scored
against). This is the "was the sink already there" predictor.

**The traffic predictor** `A_traffic` — top-k coordinates of the parent's per-coordinate
activation RMS on the frozen wikitext batch. This is M-8's named incumbent, unchanged.

**The per-cell statistic**

```
observed_c = Jaccard(A_parent, A_hop)
traffic_c  = Jaccard(A_traffic, A_hop)
delta_c    = observed_c − traffic_c
```

**Summary**: per hop, `paired_delta_ci(observed, traffic)` over that hop's cells — paired because
cells differ enormously in how predictable their address is, and an unpaired contrast throws that
shared variation into the noise term.

**Frozen rule (unchanged from §2)**: INHERITED-BEYOND-TRAFFIC iff the CI clears 0 at ≥ 2
independent hops; TRAFFIC-ONLY iff no hop clears; else AMBIGUOUS.

**k**: the primary readout is k=32 (the banked bank width, and M-8's own k). k=8 is the
kernel-resolved secondary, reported in the same table, never as a separate claim.

### The hop roster (frozen)

| hop_id | parent | child | parent sink bank | cells | independent? |
|---|---|---|---|---|---|
| `g2b→pg1` | `google/gemma-2b` | `google/paligemma-3b-pt-224` | `shackleton_census_g2b` core32 | q_proj × 18 | yes |
| `pg1→pi0` | PG1 | `lerobot/pi0_base` | `humboldt/banks` core32 | 6 types × 18 = 108 | yes |
| `pg1→pi05` | PG1 | π0.5 | `humboldt/banks` core32 | 108 | yes |
| `pg1→ft_i` (×24) | PG1 | the 24 `paligemma-3b-ft-*-224` | **leave-one-out** consensus (A2) | 108 each | as ONE hop |

Four independent hops, so the ≥2 rule is attainable in both directions. The 24 family members
share a parent and are therefore ONE entry for the counting rule; their spread is reported as a
distribution, never as 24 independent confirmations.

---

## 2. A2 — the circularity confound and its fix

PG1's `core32` is the bottom-32 eigenspace of `Σ_i ΔW_iᵀΔW_i / ‖ΔW_i‖²_F` over exactly the 24
descendants. Asking "does hop `pg1→ft_7`'s sink sit where PG1's sink sits" with that bank is
asking whether ΔW_7 agrees with an object ΔW_7 helped define. The overlap would be inflated by
construction, the traffic null would not absorb it, and the arm would report
INHERITED-BEYOND-TRAFFIC for a purely arithmetic reason.

**Fix.** For hop `pg1→ft_i`, the parent bank is rebuilt from the OTHER 23:

```
G_loo(i) = G_all − ΔW_iᵀΔW_i / ‖ΔW_i‖²_F
```

The Gram is a sum, so this costs one subtraction plus one eigendecomposition per (cell, i) — no
second pass over the weights. The leave-one-out bank is out-of-sample with respect to the child
it is used to predict, which is what makes the number a transport measurement.

Note this is the ONLY eigendecomposition MN-1 performs. After A11 the hop side is a column-norm
sum, so eigh is confined to rebuilding the PARENT bank for the FT family; the three backbone hops
read their parent bank straight off S3 and do no eigendecomposition at all.

**The `g2b→pg1` hop needs no such fix**: gemma-2b's census roster is 12 community fine-tunes
(`Telugu-LLM-Labs/…`, `NexaAI/Octopus-v2`, `kykim0/…`, `abhinand/gemma-2b-tamil`,
`google/gemma-2b-aps-it`, `mlabonne/Gemmalpaca-2B`, `kortivai/…`, `wandb/gemma-2b-zephyr-sft`,
`pmking27/PrathameshLLM-2B`, `BachelorThesis/…`, `vaishnavi18/…`, `anakin87/gemma-2b-orpo`),
verified from `shackleton_census_g2b/out/atlas.jsonl` row `census_preflight_passed`. PaliGemma-1
is not among them. Likewise `pg1→pi0` and `pg1→pi05`: neither π0 nor π0.5 is in the 24.

---

## 3. A5/A6 — what the traffic null actually is

This is the most consequential thing preflight established, and it is not what the spec's prose
implies.

`mercator_w0gpu4` (the run the MERCATOR completion report names as `decided_by`, superseding
`w0gpu3`) recorded, over 72 cells at k=32 against PG1's measured `core32` banks:

| scorer | mean Jaccard |
|---|---|
| activation magnitude (the traffic address) | **0.4160** |
| M-8 predictor `mag·(1−cons)` | 0.3068 |
| gradient magnitude | 0.2790 |
| random | 0.0071 |

M-8's REFUTER FIRED: the mechanism-derived predictor lost to the activation-magnitude incumbent,
beating it on 12/72 cells.

Two consequences, both frozen:

1. **G4's target is 0.4160**, the activation-magnitude mean — the spec's "Jaccard 0.416-class"
   names the INCUMBENT's number, not the predictor's. The preflight reproduces all four scorers
   and requires the activation-magnitude mean to match to tolerance.
2. **MN-1's null is strong.** Nearly half of PG1's sink address is already predicted by nothing
   but where the parent's activations are large. Any transport signal must be found on top of
   that. §8's elegant-unification threat row is therefore not hypothetical: without the traffic
   subtraction, a mean overlap of 0.4-something between parent and child sinks would look like
   powerful evidence of inheritance and would be almost entirely activation energy.

---

## 4. A7 — the split-half stability gate (added)

A bottom-32 eigenbasis is only as well-determined as the eigenvalue gap at index 32. Where the
Gram's low end is near-degenerate, the eigenvectors — and therefore the address — rotate freely,
and a Jaccard against them measures nothing.

**Frozen gate.** For every hop cell, ΔW's output rows are split into two halves by row index
parity; each half yields its own Gram, `core32` and address; the cell's **self-consistency** is
the Jaccard between the two halves' addresses. Cells whose self-consistency does not exceed the
haar band are flagged `unstable` and EXCLUDED from the hop's paired CI, with the excluded count
printed in the arm's first line. If more than half a hop's cells are unstable, the hop's verdict
is VOID-INSTRUMENT (§5's rule: the validity gate is consumed inside the verdict expression).

This gate is why MN-1 can report TRAFFIC-ONLY honestly: without it, an unstable cell contributes
a near-zero observed overlap that would drag `delta` negative for instrumental reasons.

---

## 5. A9 — MN-3's kill rule, corrected

The spec's MN-3 row lists four readouts — "vs highway-projection, haar-32, and full-stream
controls" — and then writes its kill condition as "KILL: transfer no better than the haar
control". §5's standing rule is that a claim is never adjudicated against haar alone. Keying the
kill on the weakest control while a structured one is in the same table is an internal
inconsistency, and it is the direction that manufactures effects.

**Frozen**: MN-3 KILLS when frozen-probe transfer is no better than the **highway-projection**
control (the structured one). Haar-32 remains as the chance floor and full-stream as the ceiling;
both are reported, neither adjudicates. MN-2 and MN-13 already key on the energy-matched band and
are unchanged.

---

## 6. A10 — arms blocked on gates outside this program

Three of the four costliest arms are gated on deliverables MENDEL does not own. Declared now, so
the schedule does not discover them in Wave 3:

| arm | external gate | status at freeze |
|---|---|---|
| MN-15 | queue item 96's A2n promotion landing | BLOCKED-WITH-UNLOCK — unlock = the promotion lands in the COPERNICUS relay |
| MN-18 | the CURIOSITY append (director debt) | BLOCKED-WITH-UNLOCK — unlock = the append lands |
| MN-19 | queue items 96 (full) + 97 | BLOCKED-WITH-UNLOCK — the seal is the publication gate; it cannot be forced |

Each still gets its full instrument built and dry-run, so the unlock is a launch rather than a
project. The G1/G2/G3 branches are internal and run.

---

## 7. Compute plane

Per `memory/feedback_compute_policy` and §0 of the spec:

* **Local (control plane)** — analysis of already-banked JSON/npy artifacts, pure numerics, the
  dry-run gate, all document work. Explicitly cleared for banked-artifact analysis.
* **`pg run` r7i.2xlarge `--no-weights`** — CPU stages that exceed ~8 GB or need HF downloads.
* **`pg run` g6e.2xlarge** — every stage that runs a forward or backward pass.

`HF_HUB_DISABLE_XET=1`, heartbeat liveness, poll `out/metrics.json` never `job.log`, fresh S3
prefix per attempt, zero idle.

## 8. The dry-run gate

`bash scripts/mendel_check.sh` must pass before any launch: py_compile + pyflakes over every
`mendel_*` module, the handoff-freshness contract, and `pytest tests/test_mendel_*.py`. At freeze:
**58 tests green**, covering the registry, the paired CI, the permutation test (exact and sampled
regimes), BH-FDR, the atlas schema and its control-trinity enforcement, the manifest hasher, the
transport instrument on tiny tensors with closed-form answers, the derangement property of the
shuffle null, and the planted co-location control at four planted strengths.
