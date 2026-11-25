# PG2 fixed-amplitude localization rescue: sealed result

## Verdict

`DISTRIBUTED_OR_UNRESOLVED_POSITION_RANGE`.

At the fixed `0.001` amplitude, the full-prefix sensitive intervention replicated the earlier PG2
directional range on a wholly fresh 32-item panel. It beat both frozen matched-energy nulls by more
than the conservative localization MDE (`0.0216527358` nats), with positive familywise lower bounds.
The first localization assay's `0.0003` VOID was therefore an instrument-range boundary, not a
reversal of the earlier PG2 finding.

Image-token and prompt/BOS locations each have a statistically positive sensitive advantage, but
neither reaches the frozen MDE. Their difference is small and does not clear either directional
gate. The assay therefore cannot name an image-dominant, prompt-dominant, or mixed two-location
world. Operationally, the validated range appears only when the intervention spans the full
prefix; whether this reflects genuinely distributed dependence or an unresolved interaction is not
identified here.

## Frozen confirmation effects

| Contrast | Mean effect (nats) | Effect / MDE | Familywise positive lower bound | Gate |
|---|---:|---:|---:|---|
| Full sensitive - rotated | 0.026536485 | 1.2255 | 0.012663619 | green |
| Full sensitive - white | 0.027886730 | 1.2879 | 0.011302185 | green |
| Image sensitive - rotated | 0.012046460 | 0.5563 | 0.000916482 | positive, sub-MDE |
| Prompt sensitive - rotated | 0.015827807 | 0.7310 | 0.001170062 | positive, sub-MDE |
| Image advantage - prompt advantage | -0.003781347 | -0.1746 | -0.022430965 | unresolved |

The location arms are each matched to the full-prefix arm's total BF16 intervention energy, so the
two localized effects must not be added or treated as a decomposition of the full-prefix effect.
This is a token-position result only; it does not identify image-content semantics.

## Integrity and provenance

- The design, runners, fixed amplitude, fixed MDE, fresh-panel audit, and arm freeze were committed
  before confirmation access.
- The v2 panel contains 48 unique images/items and has zero item-ID, image-hash, or source-identity
  overlap with the consumed v1 confirmation panel.
- All 32 sealed confirmation items were evaluated exactly once in each of seven frozen arms.
- Observational identity and zero-add identity were exact; all 727 parameter versions were
  unchanged; the 64 intervention-hook calls matched the freeze.
- Maximum relative total-energy error was `0.000314128`; maximum per-token norm error was
  `0.000252403`, both below the `0.005` ceiling.
- Raw confirmation SHA-256:
  `d17215bae7bbc922565fb68ab7972e0e5f3dc1256b15855e2c0a5275264b4788`.
- Independent recomputation exactly reproduced the sealed verdict.

## Lineage and branch boundary

This is supporting PaliGemma-2 evidence. It does not reopen the canceled PaliGemma-1 site, transfer
to the primary PaliGemma-1-to-pi lineage, authorize a raw cross-Gemma comparison, or imply anything
about pi0/pi0.5. Under the frozen branch rule it licenses at most one full-prefix scalar G2
instrumentation cell. A spectrum, top-8 study, or operator atlas remains forbidden until that cell
is green.

The confirmation used the cheapest live Vast H100 compatible with the frozen CUDA 13 runtime
(`$1.934259/hour`, H100 PCIe, instance `45082219`). A nominally cheaper offer was rejected before
transfer because its CUDA 12.6 host could not run the frozen runtime without changing a confound.
The raw packet is stored locally and on persistent Vast volume `45042496`. All temporary instances
and keys were destroyed; no paid compute is running.
