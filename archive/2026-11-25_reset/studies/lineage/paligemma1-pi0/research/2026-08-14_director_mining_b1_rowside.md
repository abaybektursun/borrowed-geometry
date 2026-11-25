# Director mining note — M-B1 row-side census, first cells (down_proj)

Logged 2026-08-15T02:06Z (local 2026-08-14 evening). Register: DISCOVERY. Everything here is
hypothesis-to-kill unless labeled otherwise. Mined by the director from
`results/mercator_b1b` (terminated run; its 18 down_proj cells are durable and final) plus
HUMBOLDT column-side banks (`humboldt/banks/`). The b1c relaunch recomputes the same cells
with a Lanczos path — automatic cross-eigensolver replication of every number below.

Provenance: b1b banks + atlas at commit 0a3c2031 (executor); analysis vs
`humboldt/banks/q_proj__L{0,9,17}__core32.npy`. Both bank sets derive from the SAME 24
sha-pinned Google PG1 fine-tunes (b1b `manifest.json`), so every claim below is a structural
fact about that one delta set — cross-matrix (q_proj deltas vs down_proj deltas), not
cross-data.

## Process record first (two director errors, both caught at the artifact)

1. I read the b1b atlas pivoting on (statistic, bank, layer) and concluded the row-side sink
   was NOT coordinate-pinned (leverage ≈ Haar). Wrong: the atlas writes TWO rows per
   statistic under §3's dual-basis rule (`basis: coord` / `basis: random_ref`), and my pivot
   let the random-ref row overwrite the coord row. The raw bank .npy refuted me.
2. I then attributed the mismatch to an atlas-writer bug. Also wrong: the atlas is correct
   and self-consistent with the surprise log; the error was mine. Retracted before leaving
   this note. The dual-basis design caught exactly the misread it was built to catch —
   score one for §3.

## R1 (hypothesis-to-kill) — the write-side sink is pinned to the same residual coordinates as the read-side sink, and the write column arrives first

All numbers recomputed from raw banks (fp64, orthonormality verified ≤ 2.4e-15).

a. **down_proj row-side core32 is coordinate-pinned.** Leverage max 0.668 (L0) / 0.699 (L9)
   / 0.899 (L17) against a Haar band ≈ 0.031–0.035 — 19–26x. anti32 (the write highway) is
   also pinned: 0.52 at coordinate 50 (L0). Matches the b1b surprise log (18/18 rows) and
   the atlas `basis: coord` rows.

b. **Row-side avoidance deepens with depth**: ratio 0.265 (L0) → 0.169–0.202 (L11–L15) →
   **0.048 (L17)**, 4x below the trend at the last layer. L17 replicates b1's terminated-run
   value (0.0475). Row-side spectrum is smooth at k=32 (λ33/λ32 = 1.001–1.023 at
   L0/9/16/17): the knob story holds on the output side; no row-side analogue of the lone L9
   ultra-avoided direction (bottom separation ≤ 1.28).

c. **Read/write coordinate convergence at depth, dissociation at L0.** Top-32 leverage-coord
   overlap between q_proj column core32 (read) and down_proj row core32 (write), same 2048
   residual axes: **L0: 0/32** (subspace mean cos² 0.0130, AT the Haar expectation 0.0156);
   **L9: 26/32** (cos² 0.273, 17x Haar; top principal cosines 0.87); **L17: 16/32 at k=32,
   96/128 at k=128** (cos² 0.254, 16x). Chance overlap at k=32 is 0.5 coordinates.

d. **The write column leads; the read column follows.** Coordinate 1967 is the rank-1
   leverage coordinate of the write bank at BOTH L0 and L9 (0.668 / 0.699) while ranking
   186/2048 in the read bank at L0 (0.0024) — the reader picks it up only by L9 (rank 15,
   0.532). Column stability: write_L0↔write_L9 top-32 overlap **21/32**; read_L0↔read_L9
   **0/32**. The writer-side avoided-coordinate set is in place from the first layer; the
   reader-side set converges onto it at depth. Consistent with (not proof of) the
   accumulation story H3 records on the activation side (first-position concentration
   develops with depth).

e. **Row-side highway concentration grows with depth**: top-32 eigenvalue share of the row
   Gram 0.108 (L0) → 0.175 (L9) → 0.246 (L16) → **0.418 (L17)**, top-1 alone 0.113 at L17.
   Output-side counterpart of H2's input-side down_proj hyper-concentration (L17 = 0.231).

## Named killers (in advance)

- **K1 — o_proj rows (b1c, pending).** PRE-REGISTERED 2026-08-15T02:06Z, before any o_proj
  row cell exists: if "writers anchor the column" is right, o_proj (the attention writer)
  row core32 at L0 should overlap write_L0's top-32 coordinate set well above chance AND be
  pinned (leverage ≫ Haar). If o_proj L0 rows are unpinned or pin to disjoint coordinates,
  R1-d collapses to "an MLP-writer column", not a writer column.
- **K2 — single-model scope.** PG1 only, one delta set. The other six b1c types plus any
  second family (M-9b's Llama cells) can kill the generalization.
- **K3 — leverage-threshold arbitrariness.** Overlap held at k=32/64/128; if it had held
  only at one k it would be a thresholding artifact. Recorded: it holds at all three
  (L9: 26/32, 54/64, 91/128).
- **K4 — same-delta-set circularity.** Read and write banks come from the same 24 deltas. A
  cross-matrix coincidence of avoided coordinates is still a nontrivial fact (q_proj and
  down_proj are different matrices), but any claim of "the residual stream carries one
  avoided coordinate set" needs the activation side (B1's activation-share cells) or a
  second family before it hardens.

## Resonance flagged, NOT claimed

M-12's contradicted direction (induction heads read the sink at 0.72x matched-random —
BELOW the twin band) and R1-d are both "readers avoid what writers anchor"-shaped. Different
objects entirely (attention q-slices vs weight-delta Grams); recorded as a rhyme to check,
not a unification. House rule: elegance raises scrutiny.

## K1 ADJUDICATED 2026-08-16 (prediction logged 2026-08-15T02:06Z, before any o_proj row cell existed)

**The prediction was CONFIRMED.** From `results/mercator_b1_narrow` banks (executor's run of
record), recomputed by the director from raw .npy:

- o_proj row core32 at L0 IS pinned: leverage max 0.264 vs Haar 0.031 (8.5x). Pinning grows
  with depth: 0.376 (L9, at coordinate 1967) -> 0.796 (L17).
- o_row vs down_row top-32 coordinate overlap: **20/32 at L0**, 28/32 at L9, 23/32 at L17
  (chance 0.5). The attention writer and the MLP writer share one avoided coordinate set at
  every depth, including L0. The "MLP-writer column" collapse branch named in K1 is dead:
  it is a WRITER column.
- Coordinate 1967 is rank 8 in o_row L0 and rank 1 in o_row L9 — the same coordinate that is
  rank 1 in down_row L0 and L9.
- The read-side dissociation replicates against the second writer: q_proj INPUT core32 vs
  o_row top-32 overlap is **0/32 at L0**, 26/32 at L9, 17/32 at L17 — same shape as vs
  down_row.
- Writer-writer subspace alignment grows with depth: mean cos² 0.134 (L0) -> 0.199 (L9) ->
  **0.469 (L17**, top principal cosines 0.96) — by the last layer the two writers' avoided
  subspaces are nearly one object.
- Cross-run replication is exact: down_row L0 core32 b1_narrow vs b1b — 32/32 same top
  coordinates, leverage max identical to 3 decimals.

## R3 (hypothesis-to-kill) — the address is activation-born and shared; the dynamics are optimizer-born and core-specific

Proposed as the reconciliation of MERCATOR's standing tension (core-specific in M-A3 27.7x /
M-Q 13x / M-E2, control-matched in M-A4 / M-D2 / M-G / M-A5). Classification rule: every arm
where the structured control matches the core is measuring an ACTIVATION-SIDE quantity
(traffic timing, SAE drift, motion share, repair fit); every arm where the core separates
13-33x is an INTERVENTION ON THE OPTIMIZER'S DENOMINATOR (scalarize it, rotate its basis).
Mechanism chain consistent with all of it: high activation energy -> large per-coordinate
second moment in the matrices touching those coordinates -> Adam suppression where gradient
consistency is low. The sink = high-energy ∩ high-noise (M-A3 stage 1's settling ratio); the
highway = high-energy ∩ high-consistency. Top-energy controls share the ADDRESS family, so
they match on every address-side statistic; only the core has the suppression DYNAMICS, so
denominator interventions separate it.

Named killer: a two-stage predictor (filter by activation energy, then split sink-vs-highway
by sign-consistency) should beat BOTH of M-8's scorers on address overlap AND assign the
highway correctly. If the consistency split adds nothing over the energy filter, R3's second
clause dies. M-E2's counterexample (sink beats a 1.8x-energy control at learnability) is the
standing anomaly R3 does not yet explain — flagged, not absorbed.

## Recurring endpoint anomaly, logged as a pattern

L17 is a different regime in every row-side census: down_proj avoidance 0.048 (4x below its
own depth trend), gate_proj 0.0129 (3x drop from L16), o_row pinning maximal (0.796), writer-
writer alignment maximal (0.469). PRAGNANZ logged a rank-32 endpoint anomaly once before.
The last layer's write machinery — everything feeding the final norm and lm_head — behaves
unlike the rest of the stack, consistently across instruments.

## The L17 gate/up agreement, adjudicated at coordinate level (director, 2026-08-16)

Executor's numbers verified exact in both atlases (gate 0.012912 / up 0.012908 at L17).
Added measurement from the raw banks: the two avoided row subspaces are UNRELATED mid-stack
and substantially ONE OBJECT at the last layer —

- L6: top-32 coordinate overlap 0/32, subspace mean cos² 0.0022 (Haar = 0.00195).
- L17: top-32 overlap **14/32** (chance 0.06), top-128 **86/128** (chance 1.0), mean cos²
  **0.1958** = 100x Haar, top principal cosines 0.885/0.851.

So the four-decimal agreement is not two independent profiles coinciding: at L17 the two
matrices' avoided subspaces merge onto shared MLP-hidden coordinates. Elementwise GeGLU
pair-coupling alone cannot explain it — the coupling exists at every layer but the alignment
appears only at L17. This is the same shape as the residual side (o_row/down_row alignment
cos² 0.134 at L0 -> 0.469 at L17): **at the output boundary, avoided structure converges
across matrices, in both the residual space and the hidden space.** Strengthens the
endpoint-regime pattern; the executor's leave-one-out discriminator remains the right next
check (a single repo could still drive it), with this coordinate-level result as its second
discriminator: if LOO survives AND the alignment persists, the boundary regime is structural.

## THE REFRAME (2026-08-16, user-blessed: "We follow the truth")

Milestone entry. After M-9b (core near-inert vs structured controls on all three foreign
bases), M-7 (protection lists lose to none/random on foreign bases; composition mechanism
refuted at zero overlap), and the six-arm structured-control pattern, the program adjusts:

- **Bedrock, untouched:** the gradient sink as a DYNAMICAL object — Adam second-moment
  suppression, basis-dependent, causally released (M-Q 13x, M-A3 27.7x), universal in
  Adam families, address predictable from the base. Proven by intervention.
- **Demoted to three-world hypothesis:** the PAYLOAD (precious cargo / protocol layer /
  load-bearing content). Worlds: cargo-everywhere / cargo-in-founding-lineage-only /
  parking-lot. Deciders: item 27 (FUNC vs top-energy on PG1 k=128) + structured-control
  re-adjudication. PG1 counterweights that keep world-1/2 alive: M-E2 (learnability vs a
  1.8x-energy control) and the M-AB amplifier (core-specific ICL carrier).
- **The flip worth remembering:** the deflationary world STRENGTHENS the durable-install
  lever — an empty, optimizer-defended subspace is a better vault than a full one.
- **Standing rule from the convergence:** every payload claim adjudicates against the
  structured control, never the Haar band alone. (Director R3 + executor M-9b/M-7
  observations, reached independently.)

## TWO LOAD-BEARING MATH CATCHES (director audit 2026-08-16, verified on banked spectra)

1. **The avoidance ratio's null cannot fail.** Bottom-k eigenspace share <= k/m for any
   PSD matrix; "vs a null of 1.0" is one-sided-tautological. All ratio rows are spectrum-
   decay descriptions. Claims that survive on proper nulls: pinning vs twins, convergence
   overlaps, causal cells, relative cross-type/layer/model comparisons (re-labeled as
   spectrum-shape). R1-b's "avoidance deepens with depth" re-reads as "the write spectrum
   concentrates with depth" — same numbers, honest name.
2. **The L17 discontinuity is a CONCENTRATION story.** Effective rank of down_proj row
   Grams: 929 (L0) -> 503 (L9) -> 273 (L16) -> **54 (L17)**; full numerical rank
   throughout. At L17, fine-tune writes live in ~54 effective dimensions (top-54 = 47%
   of energy). The tiny bottom shares follow arithmetically; the boundary object is the
   concentrated top + its unlit complement. Gate/up's four-decimal agreement gains a
   candidate mechanical route (GeGLU-shared backprop spans through the funnel). The
   L17 bottom-32 block spans a 3x eigenvalue range — NOT degenerate — so the banked
   pinning and my K1/L17 overlap results are numerically determined; LOO (item 22) and
   the shadow test (23) stay decisive. Wide-type cells cannot be rank-audited (extremes
   only banked) — a named gap; future cells bank tr^2/tr(G^2).

## CATCH 4 — the b1d distinctness statistic is biased toward +1 by construction
(director, 2026-08-16, on b1d5's banked result)

b1d_down verdict: distinct=False, input-vs-row Spearman **+0.977** (threshold 0.8 = "same
object under a transpose"). Before this travels: for a SINGLE delta, the row Gram
(dW dW^T) and the column Gram (dW^T dW) share their nonzero spectrum EXACTLY — identical
eigenvalues, different bases. The consensus sum over 24 deltas breaks the identity only
through cross-delta basis mixing, so the input-vs-row avoidance-profile correlation is
pulled toward +1 by construction for every type. The proper null for "same object" is
NOT zero correlation — it is the correlation induced by 24 random-basis deltas with the
SAME per-delta spectra. Consequences: down_proj's "not distinct" (0.977) is partly
forced; the informative content is the SPREAD across types (down 0.977 > v 0.948 >
o 0.577 > q 0.441 > k −0.162) — why the attention types escape the construction pull is
the real question (MQA shapes for k/v; cross-delta alignment differences for q/o).
Successor requirement: a same-spectrum random-basis null for any input-vs-row
comparison. Filed alongside catches 1-3; same family (a null that the construction
pre-loads).

## Reconciliations closed in the same pass

- The W0-7 AUC p95 discrepancy (director 0.566 vs M-C6 0.5407) is a UNIT difference, both
  correct: 0.566 is the p95 over all 21,364 raw per-layer rows; 0.5407 over the 196
  model x bank x corpus summary cells. M-C6's cell-level unit is the right one for the
  "level to clear" (0.69 lived at cell level). The raw-row max 0.9634 is a per-layer row,
  not a cell.
- The twelve orphaned DARWIN/HUMBOLDT registry jobs are already acked; `pg reconcile` shows
  only the live b1c run.

## MERCATOR closeout review (director, 2026-08-17; result-review skill, program depth)

As-of: worktree science/mercator @ fc8f4405 (2026-08-17 03:42 -0500); completion report
UTC 2026-08-17T08:39:07Z @ commit fdfd4c7c.

**Verified from artifacts** (each recomputed, none from prose): verdict tally by script
from the completion report arms list — 19 REFUTER-DID-NOT-FIRE / 8 VOID-INSTRUMENT /
8 REFUTER-FIRED / 8 COMPLETE-NO-SINGLE-GATE / 4 COVERAGE-IMPOSSIBLE / 1 COMPLETE-DOCUMENT
= 48, matching the executor's table. All seven M-B1 per-type ρ values verified against the
raw banked gates (`.mercator_report_cache/mercator_b1d5/b1d_attn/gates.json`,
`…/b1d_down/gates.json`, `mercator_b1dgate/gates.json`, `mercator_b1dup/gates.json`);
`mercator_b1_types.json` matches them to full precision. Defect-ledger density: 106
distinct M-D ids, zero gaps 1–106, across the two journals (1–31 live in the first
journal's prose). M-D84's three restored arms (M-A4, M-A5, M-12) all carry clean
re-run deciders in the completion report. The b1d4/b1d5 16-digit pooled-ρ identity is the
same deterministic gate recomputed over the same banked Grams — expected, not alarming.

**Found in the corpus, not in the report:** the old `mercator_b1d` prefix banks a
planted-rowspace POSITIVE control — planted_capture 0.99998 vs null 0.1189 (chance
0.125), suppression 0.02 — the b1d instrument demonstrably sees planted row-space
structure; the "able to have come out otherwise" evidence for the whole b1d family.
The six standing C9 no-quantity booleans at a3s2 and e4 are ROLLUPS beside fully
quantified gates that independently carry those verdicts (checked both gates.json
files); blast radius low, pending the different-model pass on all six.

**Paper-cuts filed (queue item 85; zero verdict changes):** provenance `"tudies/…"`
string strip; runbook step-9 `done:true` overstatement vs the packet note; M-B1
completion-entry artifacts/superseded field drift.

**Landings:** queue items 82 (per-type row-side account + same-spectrum null + o_proj
killer), 83 (robotics charter D7/E6), 84 (W1-T E5 parked-with-unlock), 85 (paper-cuts);
forward pre-registration on SHACKLETON V2 fresh-seed deltas logged 2026-08-17 before
that data exists. Item 47's non-mechanical critic pass DISPATCHED to a different model
(Opus-class) 2026-08-17; propagation and public claims stay gated on it.

## The different-model critic pass landed (2026-08-17, item 47 CLOSED)

Run by an Opus-class agent, read-only, on the packet + report cache. Director
spot-verified 8 of 8 attempted verdict-threatening claims from raw gates before filing
(a5j band + sibling gate; M-11 identical payloads; M-C2 three numbers + null gate;
M-D3 nested outcome field; m4d gate roster; mq2 grad_share core 0.0768 vs complement
0.0018; per-gauge core delivery 0.181→2.278; evidence blocks in the completion report).
All confirmed to the digit.

Headlines, in weight order: (1) M-Q s2 + M-A3 s2 are ONE finding with two legs (shared
base SHA/recipe/banks/readout; both uniformize per-coordinate v̂) — the bedrock stands,
counted once, with a newly NAMED confound (optimizer degradation; delivery~ppl ρ=0.9
across gauges) and its queued kill (matched-degradation control, item 86). (2) The
extremes pattern: anti32 ≥ core32 in 4 of 5 independent readouts no arm ever claimed —
item 27 now carries anti32 in every cell (item 87). (3) Verdict-register errata on
seven arms + evidence-block contamination on three, all recorded beside the frozen
verdicts, no swaps (item 88). (4) The report layer, not the journals, is where caveats
died — journals under-claim, the single-gate evidence block strips (rule, item 89).
Expectation-machinery row of the pass: M-A5's flow_matching moved MORE core motion than
supervised — opposite the pre-logged direction, buried under a gate that could not fail.

Reverse audit both directions: the critic did not verify M-B1's per-type numbers (the
director had, independently, from raw gates — complementary coverage, zero overlap
wasted); the director had not opened a5j/w2/wpa5/w0c2/m4d gate rows (the critic did).
The two passes met in the middle with no contradictions between them.

## Reverse audit, round two: the executor audits the reviewers (2026-08-17)

The executor checked the review + critic output against artifacts and found three real
misses. All three director-verified before filing:

1. **The clean bill on naked booleans was wrong as written.** Three verdicts (M-A3,
   M-D5, M-E4) are DECIDED on bare-flag gates — sole evidence gate, payload `ok` only.
   Verified: evidence blocks in the completion report + payload keys in all three
   banked files + the a3b source (refuted = NOT released_scalar AND NOT
   delivery_rises_with_eps; the current source stores both legs, the banked row predates
   the fix). The distinction the critic drew (file level vs report level) was right; the
   director's summary sentence flattened it into a false clean claim — on the bedrock
   arm. Corrected in item 47.
2. **The extremes table understated the structured control by 11×.** On the M-9b
   foreign-ablation row, topsigma32 = 107.92× is the row maximum; the review's rendering
   cited anti32's 9.5×. anti32 (Gram top) and topsigma32 (singular-spectrum top) answer
   different questions. Item 87 widened: item 27 carries BOTH sigma twins and anti32.
   M-D101 caution recorded: pre-fix M-9b artifacts have 6-bank batteries silently
   missing the largest number.
3. **M-7 was missing from the errata register.** Verified from mercator_m7b/gates.json:
   the frozen gate compares sink vs outlier only while none (Llama) and random (Qwen)
   beat every list; and the overlap mechanism is refuted by its own data (Qwen overlap
   0.0000, larger shortfall 0.1016). Now item 88(m).

Also banked from the executor's pass: the four remaining COVERAGE-IMPOSSIBLE arms are
real coverage limits (not stale-prefix artifacts); the M-D105 tie sweep is exhaustive
(14 repeated gate names, one disagreement = M-B1). Accepted process note: M-B1 is the
thinnest-reviewed arm (one reviewer, newest instrument) — logged in item 82; V2
replication is the second look. The M-E3 flag resolves to a known, disclosed confound:
e3_bits_matched passes on budget while its own payload records bulk_bits 3 vs exact
3.358 with the handicap direction stated on-row; item 52's integer-bulk re-run is the
queued fix — no new register entry.

Three review layers have now each caught what the previous one missed: self-audit →
different-model critic → executor reverse audit. Every catch is in the ledger or the
queue; none required a verdict swap.
