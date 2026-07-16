# PARALLAX sealed behavioral boundary — the lineages separate

**Primary lineage:** `SigLIP + Gemma-1 -> PaliGemma-1 -> pi0`, with pi0.5 optional

**Supporting lineage:** `SigLIP + Gemma-2 -> PaliGemma-2-pt -> PaliGemma-2-mix`

**Provider:** Vast.ai, cheapest qualifying H100 at launch (`H100 PCIe`, $1.89444/hour)

**Result:** PaliGemma-1 `NO_RANGE`; PaliGemma-2 `GREEN_DIRECTIONAL_RANGE`

## What was tested

At language layer 0 in each fused base, a sensitive coherent direction was learned from 16
discovery items. The intervention affected only non-padding image-and-prompt prefix positions;
teacher-forced answer positions were excluded. Damage was target-suffix NLL increase. Sensitive,
orthogonal coherent, and orthogonal token-wise white fields had matched injected BF16 energy.

Each lineage independently selected the smallest unsaturated activation-RMS fraction and froze its
own rotated-versus-white sign-flip MDE before confirmation opened:

| lineage | role | amplitude | frozen MDE (nats/token) |
|---|---|---:|---:|
| PaliGemma-1 | primary | 0.0003 | 0.01636 |
| PaliGemma-2 | supporting | 0.0010 | 0.01624 |

The threefold amplitude difference is itself a firewall reminder: raw effects are not a common
Gemma-generation scale. Cross-lineage reporting is limited to verdicts and effect divided by each
lineage's frozen MDE.

The content-addressed arm freeze was committed before confirmation metadata or images were read. It
bound the calibration packet, both direction tensors, amplitudes, MDEs, task seal, config, and
confirmation runner. The frozen selector subsequently parsed metadata for all 128 eligible task
rows to choose the lexicographically first eight per target; only the selected 32 images were
loaded and evaluated. This distinction was identified in the post-run provenance audit and does
not change the result, but it disqualifies the other 96 metadata rows as a fresh sealed reserve.

## Sealed result

| lineage | sensitive − rotated | sensitive − white | familywise lower bounds | verdict |
|---|---:|---:|---:|---|
| PaliGemma-1 | 0.52× MDE | 0.60× MDE | +0.00049, +0.00016 nats | `NO_RANGE` |
| PaliGemma-2 | 1.42× MDE | 1.29× MDE | +0.01043, +0.00665 nats | `GREEN_DIRECTIONAL_RANGE` |

PaliGemma-1's sensitive direction did produce positive damage relative to both controls, and both
bootstrap lower bounds were above zero. It nevertheless failed the pre-frozen practical-size gate
by a wide margin. Calling it range would replace the registered MDE with significance after the
fact. The honest primary-lineage result is `NO_RANGE`.

PaliGemma-2 cleared both parts of the registered gate against both nulls: effect at least one frozen
MDE and familywise paired-bootstrap lower bound above zero. Its result is
`GREEN_DIRECTIONAL_RANGE` at this exact site, loss, task, sequence mode, and amplitude.

Independent recomputation from all 192 raw rows reproduced every effect, MDE normalization, lower
bound, and verdict exactly.

## What this changes in the lineage story

This is direct evidence that the two rails do **not** tell one shared mechanistic story merely
because they share the experiment grammar. After their separate `SigLIP + Gemma -> PaliGemma`
fusion jumps, the same normalized early-language assay lands below usable range in the primary
PaliGemma-1 base and above range in the supporting PaliGemma-2 base.

That is a boundary, not a ranking. It does not say PaliGemma-2 is generally more sensitive or
better, because the amplitudes and raw activation/loss scales were independently calibrated. It
also says nothing yet about pi0 or pi0.5: those remain later descendants of the primary rail, not
extra points on a shared PaliGemma-1/PaliGemma-2 curve.

Under the frozen branch rules:

- the prediction-oriented operator fleet is canceled at this PaliGemma-1 site;
- PaliGemma-2 licenses only a limited operator-prediction test at this site, and only if its local G2
  operator validity gates pass;
- no paired full atlas is licensed, and no PaliGemma-2 number may be copied into PaliGemma-1.

## Narrow claim boundary

The earlier graft assay showed that both fused bases were at chance or lacked a clean native
image-dependent behavioral range on these task controls. Therefore the present PaliGemma-2 result
is a **prefix-to-suffix likelihood vulnerability**, not yet a visual-skill or practical-control
result. The affected prefix contains image and prompt tokens, so a future pre-frozen localization
cell must separate image-mediated range from generic prompt/language sensitivity before this is
called a multimodal task mechanism.

The current result is still decisive for resource allocation: expensive predictive mapping at the
primary site would be unlicensed, while a small supporting-lineage scalar G2/localization test is
now the only live escalation.

## Execution integrity

- observational hooks and literal zero-add interventions were bit exact in both lineages;
- every hook count matched; all 603/727 parameter identities, pointers, and mutation versions were
  unchanged;
- maximum injected-BF16 energy error was 0.0261%, below the frozen 0.5% ceiling;
- calibration confirmation reads: 0; pre-freeze confirmation reads: 0; post-freeze metadata rows
  parsed: 128; unique images/items evaluated: 32;
- confirmation SHA-256:
  `43b68686587e0e9eda28261040dbd8367b4fb019ce3df3ca9d586b3288294609`;
- exact results and evidence are stored locally and on durable Vast volume `45042496`;
- all Vast compute instances were destroyed and the temporary gateway-to-H100 key was revoked.

The normalized visual is
[`../results/parallax_behavioral_confirmation_v1/behavioral_boundary.png`](../results/parallax_behavioral_confirmation_v1/behavioral_boundary.png).
