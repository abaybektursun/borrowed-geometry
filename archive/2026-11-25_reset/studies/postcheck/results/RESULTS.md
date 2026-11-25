# POSTCHECK results — §6, filled from the artifacts

Every row is read from the `metrics.json` named in the provenance block; none is
recomputed here, and the last column is what the spec's kill conditions decide.

| claim or cell | measured | matches the draft wording | post as written / reword / drop |
|---|---|---|---|
| P1a gate BIAS PARAMETER, 36 layers (weights only, no forward pass) | 36 layers; bias -4.01 … -3.985 against −4.0; sigmoid(bias) 0.017803 … 0.018259; max deviation from sigmoid(−4) **0.000273** | yes, and tighter than the draft | **reword**: the bias is within 0.00027 of −4 in sigmoid terms |
| P1b REALIZED gate on real frames, 36 layers × 40 unseen frames | the model's own per-layer gate: min **0.016059**, median 0.01798, max **0.020578**; max deviation from sigmoid(−4) **0.00259**; every layer on every frame below the 0.05 kill threshold: yes | yes — this is the quantity the draft's 0.003 describes | **post as written**: 'within 0.003' is right for the realized gate |
| P1 other released MolmoAct models | 19 `allenai` MolmoAct repos, of which **17** are policy checkpoints; **1 of 17** has the gate (allenai/MolmoAct2-Think-LIBERO); 7 have it explicitly false; the rest predate the flag | the sentence about 'all Think fine-tunes' is too weak | **reword**: it is one checkpoint in the whole release, not a family trait |
| P1 base checkpoint has no gate | `MolmoAct2-Think`: 0 gate tensors in the safetensors | yes | post as written |
| P2 recipe versus config | base `action_expert_depth_gate` no, fine-tune yes per-layer at init −4.0; repo at `66b87e64efd9`: the flag on 85 lines, 2 commits ever, and **0 of 7** depth command blocks set it | yes | post as written |
| P4 file_index mismatches, absent episodes **[RETAGGED 2026-09-09, then RE-MEASURED: the scan used a hard-coded 378-file count and never opened `file-378.parquet`. Over all 379 files (`results/depthopen/data/1/out/p4_recheck.json`): 1,693 of 1,693 episodes present, 273,465 rows matching `info.json`, **373** off by exactly one, 0 absent. The off-by-one stands at 373; the 3 absent episodes and the 382-frame gap were artifacts]** | 1693 listed, 1690 present, **372** `data/file_index` mismatches, 0 span mismatches, **3** absent; every mismatch is off by exactly one ({"1": 372}) | yes — 372 and 3, as drafted | **reword to name the off-by-one**, which is one bug rather than 372 |
| P5 transform, arbiter | {"v1h1": "10/10", "v0h0": "1/10", "v0h1": "2/10", "v1h0": "0/10"}; 180° clears the floor of 8; 1 transform(s) pass | yes | post as written |
| P5 image match against shipped init states | median best correlation by transform: {"id": -0.227, "vflip": 0.423, "hflip": -0.157, "rot180": 0.864}; 180° is the argmax in **20 of 20** episodes individually | decisive | **a second independent instrument agreeing with the arbiter**, and it corrects DEPTHANCHOR: the released episodes DO start from the shipped initial states |
| P3 shuffle ÷ RGB on rendered frames | `libero:rendered` shuffle/C = **0.00146** [0.001200908685340097, 0.0017092503353509038] against m = 0.189 → reads = no (remove mode `gate0`) | yes | post as written |
| N1 base model shuffle ÷ RGB | `libero:both` shuffle/C = **0.0216** [0.01916593436064729, 0.023856910120230182] against m = 4.3 → reads = no (remove mode `no_depth`) | yes | **the registered branch does not fire**: the gate is incidental, so the draft message stands |
| N2 attention share on the depth positions (tuned) | per-layer median depth mass 0.0967 (min 0.0169, max 0.288) against 0.17 if attention were uniform → 0.569× uniform; probabilities normalized: yes | not posted | write-up only (mechanism) |
| N2 attention share (base) | not measured | — | write-up says it was not measured |
| N3 regenerated cells per call, shipped adaptive mode | 125 calls: median **17** of 100 cells regenerated (min 10, max 22); 0 of calls regenerate none, 0 regenerate all; 2.07 s per call | not posted | write-up only (cost) |

## Provenance

```json
{
 "files": "results/postcheck/files/2",
 "files_offsets": "results/postcheck/files/3",
 "render": "results/postcheck/render/1",
 "imagematch": "results/postcheck/render/2",
 "p3": "results/postcheck/p3/1",
 "n1": "results/postcheck/n1/2",
 "mech": "results/postcheck/mech/2"
}
```
