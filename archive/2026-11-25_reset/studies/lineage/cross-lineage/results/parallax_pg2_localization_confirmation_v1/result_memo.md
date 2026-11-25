# PG2 prefix-position localization: sealed result

## Verdict

`VOID_NO_FULL_PREFIX_REPLICATION`.

The assay's frozen positive control did not beat either matched-energy null on the fresh 32-item
confirmation panel. Therefore the image-slot, prompt/BOS, and image-minus-prompt contrasts are not
interpretable. No token-position localization claim is licensed, and this assay cannot escalate to
G2.

This is an instrument-range VOID, not evidence against the earlier PaliGemma-2 result. The earlier
supporting-lineage confirmation was green at amplitude `0.001`. This separately calibrated assay's
frozen smallest-safe rule selected `0.0003` and a larger MDE (`0.0216527358` nats). Its discovery
panel also found `0.001` safe. A scientifically valid retry would therefore require a separately
frozen `0.001` rescue on an entirely fresh panel; the present confirmation panel is consumed.

## Frozen confirmation effects

| Contrast | Mean effect (nats) | Effect / MDE | Familywise positive lower bound |
|---|---:|---:|---:|
| Full sensitive - rotated | 0.008693777 | 0.4015 | -0.005927883 |
| Full sensitive - white | 0.006939108 | 0.3205 | -0.002941441 |
| Image sensitive - rotated | 0.008782391 | 0.4056 | -0.003030916 |
| Prompt sensitive - rotated | 0.003123853 | 0.1443 | -0.008063679 |
| Image advantage - prompt advantage | 0.005658537 | 0.2613 | -0.009460276 |

Both full-prefix positive-control gates fail. The remaining rows are reported for auditability only.
The design localizes token positions, never image-content semantics.

## Integrity and provenance

- All 32 sealed confirmation items were evaluated exactly once in each of seven frozen arms.
- The scientific runner parsed and evaluated zero confirmation items before the arm freeze.
- Observational identity and zero-add identity were exact; all 727 parameter versions were
  unchanged.
- The 64 intervention-hook calls matched the frozen expectation.
- Maximum relative total-energy error was `0.000329334`; maximum per-token norm error was
  `0.000304877`, both below the `0.005` limit.
- Raw confirmation SHA-256:
  `01d3ce8d89f2f6e3cbd20dc22e19b5c8f7321820f45d524fe5ed8cc64545438b`.
- Independent recomputation exactly reproduced the sealed verdict.

The calibration's `0.003` prompt arm was structurally unsafe (projected per-token fraction
`0.0106643` against a `0.005` ceiling). Execution stopped before that intervention and before any
result emission. The runner was then patched to mark unsafe ladder cells as skipped; all bindings
and preflights were regenerated before confirmation.

## Operational boundary

The run used the cheapest suitable H100 found in a fresh all-region Vast.ai query at launch
(`$1.88056/hour`, H100 PCIe, instance `45078735`). Exact model and runtime artifacts were staged
through the persistent Vast volume, and all temporary instances and keys were destroyed after
durable results returned. No paid compute is running.
