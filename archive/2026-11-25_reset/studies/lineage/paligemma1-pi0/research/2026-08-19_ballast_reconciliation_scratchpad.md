# Reconciliation scratchpad — the readout-dissociation sweep vs Ballast v2.1 (2026-08-19)

Working document. Claim-by-claim verdicts, the reasoning behind each, and where every
consequence lands (paper edit now / GUTENBERG arm / GB-C read-list). Feeds GB-6.

## Claim 1 — "the dissociation genre exists and you're not in it"

VERIFIED: Duan arXiv:2606.03002 (quantization improves ppl while degrading 18.7% of SAE
features); arXiv:2605.08137 (Wanda 50% on Mistral-7B: ppl +3.5%, stereotype reliance +83.7%;
authors still unverified); UniComp ○ unverified.
VERDICT: accept as positioning, not threat. Both papers compare a model TO ITS COMPRESSED SELF
and neither has a matched null. Our differentiation, to be stated in §7: a NAMED subspace,
found by cross-fine-tune consensus, priced against matched-energy/spectrum controls on both
readouts. "Perplexity missed something" (theirs) vs "this object is mispriced, by this much,
for this reason" (ours).
LANDS: §7 paragraph + 3 bib entries + GB-C rows.

## Claim 2 — "§5 commits the error §1 indicts" (the sweep's best point)

REASONING, carefully:
- A16 measures position DECODABILITY under ablation. Decodability collapse when you ablate the
  carrier is close to definitional — it locates the information, it does not show the model
  USES it. RMASK is our own banked proof that linear presence ≠ use; Basu is the field's.
- One precision the memo underweights: A16 is NOT fully definitional, because the +260-ppl
  energy-matched control SPARES decodability (0.80). That makes A16 a real SELECTIVE-CARRIAGE
  dissociation — the band, specifically, is where position lives; big matched damage elsewhere
  does not touch it. Non-trivial. But still carriage.
- §5's verb "preferentially READ for addressing" claims use. Wrong verb. §1's carry-vs-read
  distinction applies to our own addressing claim exactly as it applies to energy instruments.
VERDICT: accept. Two consequences:
(a) NOW (editorial): §5 and §8 re-verbed to "selective carrier of position information," with
    the carriage≠use caveat stated in the paper's own voice, and the behavioral test named
    as registered-pending.
(b) SPEC: GB-1 gains readout (iii) — positional BEHAVIOR under the same matched controls:
    induction/copying accuracy + positional retrieval on synthetic sequences (forward-only,
    ~zero marginal GPU). Optional rider (iv): patch-back reversibility (restore band
    activations, test whether decodability and behavior return — LATABLATE's replacement
    precedent makes this house-native).
(c) GB-1f fork condition upgrades: the reframe now requires the BEHAVIORAL dissociation, not
    decodability. Decodability-only → carriage language stays, inversion stays headline.

## Claim 3 — "the massive-activation field is converging on high-energy = functional"

VERIFIED: Vemula arXiv:2606.20743 — Ledger Residuals splits the stream into scratch +
protected decode accumulator; massive activations re-emerge in whichever representation the
model decodes from. Functional-side evidence.
VERDICT: accept the reading, reject the framing that it moves against us. Our position was
never "high energy is functionless": our positive control AGREES the spikes are load-bearing,
and even our cheap band selectively carries position. The correction is instrument-scope:
energy rank does not price ppl-deletion cost. §9 gets a real paragraph saying this.
SECOND consequence, subtler: the re-emergence result is an attractor-flavored reading that
strains the NAME. Ballast = inert cargo; a structure that re-forms under pressure is not inert
cargo. Program-internal evidence points the same way (mechanism-adjacent, deferred). The name
stays provisional; it is re-decided at the GB-1f fork with this on the table.
LANDS: §9 expansion + §10 naming sentence + bib + GB-C.

## Claim 4 — the RoPE deflation (most exposed flank; memo's formulation needs repair)

The memo asks: "is the band a RoPE frequency band?" As stated this is ill-posed for an
INPUT-space band: RoPE acts POST-projection, rotating 2-D pairs of head dimensions; the
residual stream in a RoPE model has no positional embedding — position content arrives via
attention mixing. The well-posed check: project the band through W_q (and W_k), measure the
IMAGE's energy distribution across RoPE frequency planes per head/layer, against the image of
matched-random subspaces. If the band's image concentrates on few planes (especially the
lowest frequencies), the deflation has teeth: conservation, energy, low gain, and position
carriage could all inherit from an architectural generator.
VERDICT: accept, with the corrected formulation. Weights-only, CPU, banked banks. New arm GB-R.
Pre-registered branches: EXCLUDED (image spread ≈ random's) → one-line §8 entry, flank closed;
FIRES → the object is re-described as a positional-frequency feeder — which is not a collapse
but an IDENTIFICATION, and the framing is re-decided with the owner (fork branch C).
Note: if RoPE fires AND the behavioral readout dissociates, the paper becomes "the conserved
band is the positional carrier circuit" — a different, arguably stronger identification paper.
That is why GB-R is a fork input, not just an exclusion row.

## Claim 5 — positional literature

Voita et al. 2019: the memo's summary ("positional heads least important by ablation") is
snippet-sourced and CONTRADICTS my own recollection (Voita's specialized heads, including
positional, were the ones retained/important under pruning). Neither source is trustworthy
here. GB-C: read Voita directly, plus Michel et al. 2019, and adjudicate what the priority
claim for "salience ≠ causal importance" actually is before §1 cites any lineage.
Other entries (Deconstructing Positional Information; RoPE-geometry/length-gen; PE survey):
GB-C verify-first rows, cite only what survives.

## Claim 6 — method neighbors

Ablation-reversibility import: accepted as GB-1 rider (iv) above. SCALPEL / subspace-aware
SAEs / cross-layer ablation: GB-C ○ rows.

## The decision picture after this sweep

The framing fork (GB-1f) now has three pre-registered branches:
A. RoPE EXCLUDED + behavior DISSOCIATES (+ A16 re-derives): reframe around functional
   addressing dissociation. Title, order, register change; name re-decided.
B. RoPE EXCLUDED + behavior does NOT dissociate: inversion stays headline; §5 stays carriage.
C. RoPE FIRES: object re-described as frequency-feeder; owner decides the framing (this is an
   identity shift, not a rule-resolvable branch).
Nothing about the headline is argued again; it is measured. The only edits made TODAY are the
ones correctness demands before any data: the §5 verb, the genre positioning, the cluster
paragraph, the RoPE pending-row, and the gates.
