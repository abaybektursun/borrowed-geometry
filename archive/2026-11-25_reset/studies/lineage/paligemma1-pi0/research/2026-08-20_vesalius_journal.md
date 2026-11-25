# VESALIUS — live research journal

Appended at every milestone; never backfilled in batch. Predictions are logged
BEFORE the contrast is unblinded (spec §9, blind-analysis provenance).

## V0 — 2026-08-20 — framing and freeze

**Where this came from.** The director's observation: frontier-scale data is banked and
unmined. Seven `actstats.npz` sweeps (Qwen2.5 7B/14B/32B/72B, Llama-3.1-70B in two
disjoint window slices, gemma-2b), 1194 (layer, site) cells, ~150 MB, all already paid
for. Two things sit unreported inside them: open-item **94** (the 72B first-token
maximum relocating to layer 1 at 108x uniform — the largest concentration in the
program) and the fact that **two of the four banked arrays have never been read** —
`pos0_sq` (per-coordinate energy at position 0) beyond a single scalar, and
`pos_energy[1:]` beyond its mean.

**What I checked at the artifact before framing anything** (disclosed in spec §0.3, and
these are therefore SEEN quantities that cannot carry confirmatory weight):
- the seven npz exist on S3 at the keys in spec §0.1;
- item 94 reproduces: `amundsen_am4_scorer_validation.json` gives gate_proj_in L1 =
  107.99x, o_proj_in L1 = 90.54x, argmax layer 1 of 80 — by an independent path from
  the raw npz, cross-checked against the atlas JSONL;
- the per-model argmax of first-token concentration: 7B L27/28, 14B L47/48, 32B L63/64
  (all last layer) vs 72B **L1**/80. Llama-3.1-70B: L3/80 at 43.4x (`amundsen_am4_*`);
- `prepare_corpus.py` prepends BOS only for BOS-family tokenizers, so **Qwen position 0
  is an ordinary content token** and — all four Qwen rungs sharing
  `corpus_sha256 = e7ab3704...` — it is the *identical* token at every rung. Llama's is
  BOS (verified: `corpus_llama31_70b.npy[:,0] == 128000` in all 98 windows).

**The question I actually want answered, which nobody has asked.** The program's object
is `core32`, the top-32 coordinates by **all-token** energy. The largest concentration
in the program is a **positional** object. Are they the same thing? If yes, item 94 is a
depth statement about our own object. If no, the biggest number in the program belongs
to something the sink account does not describe. Both answers change what Paper 2 may
say, so the experiment is worth running — and it costs nothing.

**One design error caught and fixed before freeze.** My first draft named a
"magnitude-matched label-permutation null", carrying over item 91's standing rule. That
null is *degenerate for a set-overlap statistic*: permuting a vector's labels yields a
uniformly random top-k set, so it is exactly the uniform null and tests nothing extra.
Replaced with the **layer-shuffle null** — this cell's position-0 address against every
*other* layer's rest-of-sequence address at the same site — which preserves the model,
the site, the magnitude class and the residual-stream basis, and destroys only the
layer-and-position pairing. It is a demanding null by construction, because neighbouring
layers share a basis. `tests/test_vesalius.py::test_label_permutation_null_is_the_uniform_null`
pins the reason in code so the mistake cannot be re-made silently.

**Two dry-run failures, both my test expectations rather than the instrument:** BH at
n=4 correctly rejects two hypotheses (I had hand-written one), and `PR*d` counts
*effective* coordinates (3.72 for five unequal magnitudes), not nonzero ones. Tests
corrected to assert the true behaviour. 13/13 green.

**Predictions logged before unblinding** (grid P1-P8, spec §11): P1 IDENTITY ·
P2 trivial >= 0.9 · P3 layer-shuffle null median 0.10-0.40 · P3b effective width <= 8,
i.e. IDENTITY (narrow) · P4 SINK · P5 CONTAMINATED at the >=100x cells · P6 relocation
survives the gamma-free site · P7 unresolved at n=6 · P8 stable.

**Status: 0 run / 1194 unrun / 0 blocked.** Freeze next; nothing after it edits §6.

## V1 — 2026-08-20 — W1 preflight GREEN

Seven npz fetched (~150 MB). 1194 cells computed in 6.3 s of CPU. All 714 Qwen and gemma
cells re-derive the banked atlas JSONL to < 1e-9 on `pos0_share`, `top32_share@32` and
`pos0_top_coord_share`; the asserts are in `analysis_vesalius.preflight` and would have
raised. Item 94 reproduces by the independent raw-npz path at 107.99x / 90.54x, argmax
L1. Llama has no banked atlas, so its preflight is the a/b slice agreement (V3).

**Status: 1194 run / 0 unrun / 0 blocked.**

## V2 — 2026-08-20 — unblind, once

Filled the §11 grid exactly as frozen. **Two and a half of eight predictions landed
(P5, P8, and P6's rule).** Full grid in the result doc; the corrections that matter:

- I predicted IDENTITY for Q1. It returned **AMBIGUOUS**, and the width rider says why:
  median effective width of the position-0 profile at the two gamma-scaled spike cells is
  **1.2 and 1.0 coordinates**. I froze a k=32 set-overlap estimand for a 1-wide object.
  That is a spec defect, not a data defect, and it is mine. The verdict stands as frozen.
- I predicted the LOW stratum would be trivially ~1.0 (it is the degenerate control,
  where `rest_sq` approximately equals `sum_sq`). It came back **0.422**. The degenerate
  control was not degenerate — position 0 does not simply read the global core even where
  it carries almost no energy. I had reasoned about the denominator and not the object.
- Q2 straddles its own frozen bar: 2.33 at confirmation (CONTEXT), 1.80 at discovery
  (SINK), bar 2.0. Reported as unsettled rather than resolved, per §6's no-swap clause.

## V3 — 2026-08-20 — the instrument defect, found by following the width rider

Chasing why the SPIKE-stratum width (15.9) was so much larger than the two gate_proj_in
cells (1.2, 1.0), the position-0 coordinate profile at `o_proj_in` turned out to have only
`n_kv_heads x head_dim` distinct values with exact float ties at stride `head_dim`.
Mechanism: at position 0 causal attention can attend only to position 0, so the softmax
is degenerate and `o_proj_in` receives the value vector unmixed; under GQA the same value
block is repeated across every query head in a KV group. Verified exactly at all four
Qwen rungs (tie multiplicity 7/5/5/8 = n_heads/n_kv_heads), with `sum_sq` at the same
cells as the clean control. The critic pass then proved it directly by reshape: query
heads are **bit-identical within KV group** at position 0, and are not in `sum_sq`.

Consequences, reported plainly: position-0 coordinate-set claims at `o_proj_in` are void
(4 of 5 confirmation SPIKE cells), and **the frozen Q4 gamma-discriminator is
compromised** — `o_proj_in` was chosen because it has no gamma in front of it, and it
turns out to have a worse problem instead. The gamma question is now open, not closed,
and needs the 72B post_attention_layernorm weights that this bank does not hold (V-2).

This does NOT touch the gamma-floor concentration result, which is computed on `sum_sq`.
Stating the scope precisely is the point: a caught error is a win of the process only if
the blast radius is measured rather than guessed.

## V4 — 2026-08-20 — exploratory pass, and one hypothesis-to-kill

The frozen estimand having been mis-sized, went to coordinate resolution (labelled
EXPLORATORY, no confirmatory weight). A handful of coordinates carry the first token
across the whole stack in contiguous depth bands with sharp switches; item 94's spike is
the last layer of the first band in both >=70B models. That reading — **the first-token
maximum marks the hand-over layer of the sink** — is a *hypothesis-to-kill*, not a
finding, and the result doc labels it so. It is elegant and unifying, which per the house
rule is a reason to scrutinise it harder: it rests on n=2 large models and has had no
intervention run against it.

Qwen2.5-14B and -32B share the coordinate set {11, 1307, 3850, 4675} and agree on 24 of
48 layer-aligned dominant coordinates (chance 1/5120, p ~ 3e-76), with a clean
cross-family control (Qwen-72B vs Llama-70B: 0 of 80). **Blocked on a fact I cannot get
from the bank:** whether those two models were independently trained. Reported with the
blocker attached rather than as a finding.

## V5 — 2026-08-20 — closeout

**1194 run / 0 unrun / 0 blocked. $0 GPU.** Artifacts: spec, journal, result,
`vesalius_freeze.json`, `vesalius_cells.csv` (1194 rows), `vesalius_metrics.json`,
`vesalius_exploratory.json`, four figures (PNG + PDF), and three scripts
(`analysis_vesalius.py`, `vesalius_score.py`, `vesalius_explore.py`,
`vesalius_critic.py`). Critic pass: all checks pass by an independent path.

Four successor pre-registrations named (V-1 the intervention, V-2 the gamma test,
V-3 the Q2 power question, V-4 the E3 blocker). **The mission-facing question — is the
first-token sink the same object as core32 — is not answered**, and V-1 is the arm that
would answer it. Nothing here clears the predictive ∧ novel ∧ practical bar; this is a
description plus one caught instrument defect, and it is labelled as such.
