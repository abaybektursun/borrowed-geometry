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
