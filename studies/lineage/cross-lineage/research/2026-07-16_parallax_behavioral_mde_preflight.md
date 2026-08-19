# PARALLAX paired behavioral-MDE preflight

**Frozen implementation:** `c344c93`  
**Provider:** Vast.ai only  
**Primary lineage:** `SigLIP + Gemma-1 -> PaliGemma-1 -> pi0`, with pi0.5 optional  
**Supporting lineage:** `SigLIP + Gemma-2 -> PaliGemma-2-pt -> PaliGemma-2-mix`

## Audit outcome

The first behavioral boundary remains worth running, but the initial implementation was not fit to
freeze: it perturbed teacher-forced answer-token positions. A direction learned there could retain
target-token structure and appear to transfer even if the image/prompt pathway had no directional
range. The frozen assay removes that route. Direction discovery and intervention touch only
non-padding image-and-prompt prefix positions; target suffix positions are readout-only.

The two lineages use the same experiment grammar but are not one numeric chain. Each fused base gets
its own discovery direction, activation-RMS amplitude, and rotated-versus-white intrinsic null band.
Only range verdict, effect divided by its lineage's frozen MDE, and construction ordering may cross
the lineage boundary. Raw logits, raw direction vectors, and raw unnormalized damage are not direct
Gemma-1-versus-Gemma-2 comparisons.

## High-leverage order

1. Use 16 discovery items (four per target) to learn one early-language prefix direction and select
   the smallest unsaturated amplitude independently in each lineage.
2. If either lineage has no readable amplitude, record `VOID_NO_READABLE_AMPLITUDE` and do not open
   confirmation for that lineage or widen the ladder after seeing the result.
3. Content-hash the calibration packet, both direction tensors, the selected amplitudes, both MDEs,
   code/config, and the existing confirmation seal into an arm freeze.
4. Only then read 32 sealed confirmation items (eight per target) and compare sensitive-coherent,
   orthogonal coherent, and orthogonal token-wise white fields at matched injected BF16 energy.
5. A lineage has range only if sensitive damage exceeds each null by its pre-frozen MDE and both
   familywise paired-bootstrap lower bounds exceed zero. A no-range result cancels the predictive
   operator fleet at this site; it does not trigger a larger diagnostic grid.

Calibration is two logical cells. Confirmation is six logical cells, below the eight-cell big-run
threshold. The discovery calibration requires roughly 43 forwards per lineage plus four
prefix-gradient batches, sequentially; it is intentionally small enough to stop early.

## Confound gates already passed

The complete local Vast test suite passed (`73 passed`). The no-science rehearsal then ran on the
cheapest available GPU on the durable-volume machine: one RTX 3060 at $0.1016296/hour. It loaded
PaliGemma-1 and PaliGemma-2 sequentially from the exact offline cache and used only a deterministic
mechanical image and fixed vector.

For both lineages:

- the observational hook and a literal zero-add intervention reproduced suffix logits bit exactly;
- the complete decoder-layer hook fired exactly once per forward;
- sensitive, orthogonal coherent, and orthogonal white constructions were finite;
- all model parameter object IDs, storage pointers, and mutation versions remained unchanged;
- the largest injected-BF16 per-token energy error was 0.0246%, below the frozen 0.5% ceiling;
- discovery items read: 0; confirmation items read: 0.

The packet SHA-256 is
`016629f58c151765af626391c4c2fadacdffe23a46ec59f4a0c3efcb7ddd5a29`. The same bytes are
stored locally and on durable Vast volume `45042496`. The rehearsal instance was destroyed and the
account returned to zero active instances before any H100 search.

## Remaining refusal conditions

No H100 calibration starts unless the current cheapest qualifying H100 passes an instance-bound
offline cache/runtime preflight and the staged source/config hashes match `c344c93`. Calibration may
read discovery only. No confirmation execution starts until a separately committed confirmation
runner has passed pure tests and mechanical rehearsal, and a content-addressed arm freeze binds the
actual calibration result.
