# PG2 full-prefix scalar operator cell: sealed result

## Registered verdict

`REDESIGN_KL_QUADRATIC_IDENTITY`.

The scalar cell completed mechanically, but the direct symmetric-KL curvature failed the first
registered numerical identity by orders of magnitude. The independent recomputation exactly
reproduces the frozen adjudicator: median KL-versus-VJP relative error is `409.6069` against a
`0.05` maximum, and p90 error is `2367.7476` against a `0.10` maximum. Under the frozen branch rule,
this non-green result closes operator escalation. It does not license the eight-direction bilinear
block, PaliGemma-1 replay, a spectrum, top-8/top-32 extraction, or an operator atlas.

This is an instrumentation verdict, not a claim that the underlying Fisher identity is false.

## What failed

All 32 direction-by-amplitude cells passed the registered absolute KL usability interval, but the
seven orthogonal controls reveal that this interval was too permissive for BF16 model outputs. Their
median symmetric KL remains almost constant across a six-fold amplitude range:

| Epsilon | Control median symmetric KL (nats) |
|---:|---:|
| `0.0005` | `0.0025391080` |
| `0.0010` | `0.0021689972` |
| `0.0020` | `0.0025943278` |
| `0.0030` | `0.0024333151` |

The maximum is only `1.1961x` the minimum. A resolved quadratic response would scale by `36x`
between the smallest and largest epsilon. Dividing this nearly fixed numerical floor by
`epsilon^2` makes the direct curvature and finite-difference Fisher estimates explode as epsilon
shrinks. The aggregate KL slopes therefore sit near zero rather than two, central-difference JVPs
are unstable, and several control VJPs change sign.

The frozen adjudicator stops at the first failed identity, but the downstream diagnostics are also
red:

| Diagnostic | Observed | Registered maximum | Multiple of limit |
|---|---:|---:|---:|
| KL/VJP median relative error | `409.6069` | `0.05` | `8192x` |
| KL/VJP p90 relative error | `2367.7476` | `0.10` | `23677x` |
| Fisher/VJP median relative error | `106.3390` | `0.05` | `2127x` |
| Fisher/VJP p90 relative error | `770.8814` | `0.10` | `7709x` |
| Maximum adjacent-epsilon JVP change | `1.51486` | `0.05` | `30.3x` |
| Median KL-slope error from two | `2.03642` | `0.15` | `13.6x` |
| p90 KL-slope error from two | `2.33251` | `0.30` | `7.8x` |

The minimum VJP Rayleigh value is `-15.5221`, below the independently recomputed PSD floor of
`-0.000004408`. That PSD failure is diagnostic only because the earlier registered gates already
failed.

## The useful clue inside the failure

The frozen sensitive direction is not behaving like the controls. At epsilon `0.002` and `0.003`,
its finite-difference Fisher and first-order VJP estimates differ by only `1.64%` and `2.38%`,
respectively. Its direct KL curvature remains farther away (`23.08%` and `15.94%`). This is
consistent with a real coherent sensitive-direction signal emerging above a BF16-dominated
control floor at the upper amplitudes.

That pattern is a redesign clue, not a passed result. Selecting only the sensitive direction or
only the two favorable amplitudes after confirmation would violate the frozen eight-direction
cell. A future, separately designed program would need a planted zero-perturbation floor assay,
signal-scaled amplitudes frozen before scientific-panel access, and preferably a true JVP or
higher-precision forward route before revisiting this operator question.

## Integrity and provenance

- The scientific runner, four-epsilon ladder, eight directions, gates, fresh panel, and arm freeze
  were committed before confirmation access.
- The fresh panel contains 8 unique items/images, balanced two per answer, with zero item, image,
  or source-identity overlap against both consumed 48-item localization panels.
- The exact evaluator first passed an RTX 3060 mechanical rehearsal and then a destination-bound
  H100 NVL rehearsal without reading panel metadata or evaluating panel items.
- The H100 preflight verified 32 source entries, 9 checkpoint files totaling `6,099,504,596` bytes,
  the `3,017,704,443`-byte runtime archive, the frozen arm, direction, and panel audit.
- The sealed run evaluated all 8 items across 8 directions and 4 epsilons: 32 cells, 388 expected
  and observed intervention-hook calls, and 128 energy audits.
- Observational identity and zero-add identity were exact; all 727 parameter versions were
  unchanged; inactive-position leakage was zero.
- Maximum BF16 field-energy relative error was `0.000147130`, below the `0.005` ceiling.
- Raw confirmation SHA-256:
  `bff8c7baf651f0b09bc6ea4f1b76250fb7960576dd7a1f4e9e062de3228cf46c`.
- Independent recomputation exactly reproduced the reported verdict and diagnostics.

The final confirmation used Vast.ai instance `45086196`, an H100 NVL in Bulgaria at
`$2.0277778/hour` including 50 GB scratch. Cheaper nominal offers were rejected before science for
broken SSH bootstrap or unusable transfer throughput. Raw artifacts are stored locally and on
persistent Vast volume `45042496`. All temporary compute was destroyed; Vast reports zero running
instances and only the original account key `694010`.

## Lineage and claim boundary

This result is local to supporting PaliGemma-2, language residual layer 0, real-image
teacher-forced suffix KL, and coherent full-prefix perturbations. It does not reverse the earlier
PaliGemma-2 directional-range or distributed/unresolved prefix-position results; it says the frozen
scalar operator instrument cannot adjudicate their local curvature on this numerical route.

It has no direct implication for the primary `SigLIP + Gemma-1 -> PaliGemma-1 -> pi0` lineage,
pi0/pi0.5, or raw cross-Gemma geometry. The primary PaliGemma-1 `NO_RANGE` boundary remains intact.
The supporting operator branch is now closed and banked.
