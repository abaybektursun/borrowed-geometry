# POSTCHECK results — §6, filled from the artifacts

Every row is read from the `metrics.json` named in the provenance block; none is
recomputed here, and the last column is what the spec's kill conditions decide.

| claim or cell | measured | matches the draft wording | post as written / reword / drop |
|---|---|---|---|
| P1 gate bias and realized gate, 36 layers | 36 layers; bias -4.01 … -3.985 against −4.0; sigmoid(bias) 0.017803 … 0.018259; max deviation from sigmoid(−4) **0.000273** | yes, and tighter | **reword to the measured number**: 0.003 was the draft, the truth is 0.00027 |
| P1 other released MolmoAct models | 19 released `allenai` MolmoAct models; **1** has the gate (allenai/MolmoAct2-Think-LIBERO); 7 have it explicitly false; 11 predate the flag | the sentence about 'all Think fine-tunes' is too weak | **reword**: it is one checkpoint in the whole release, not a family trait |
| P1 base checkpoint has no gate | `MolmoAct2-Think`: 0 gate tensors in the safetensors | yes | post as written |
| P2 recipe versus config | base `action_expert_depth_gate` no, fine-tune yes per-layer at init −4.0; repo at `66b87e64efd9`: the flag on 85 lines, 2 commits ever, and **0 of 7** depth command blocks set it | yes | post as written |
| P4 file_index mismatches, absent episodes | 1693 listed, 1690 present, **372** `data/file_index` mismatches, 0 span mismatches, **3** absent; every mismatch is off by exactly one ({"1": 372}) | yes — 372 and 3, as drafted | **reword to name the off-by-one**, which is one bug rather than 372 |
| P5 transform, arbiter | {"v1h1": "10/10", "v0h0": "1/10", "v0h1": "2/10", "v1h0": "0/10"}; 180° clears the floor of 8; 1 transform(s) pass | yes | post as written |
| P5 image match against shipped init states | best correlation by transform: {"id": -0.227, "vflip": 0.423, "hflip": -0.157, "rot180": 0.864} | decisive | **a second independent instrument agreeing with the arbiter**, and it corrects DEPTHANCHOR: the released episodes DO start from the shipped initial states |
| P3 shuffle ÷ RGB on rendered frames | `libero:rendered` shuffle/C = **0.00146** [0.001200908685340097, 0.0017092503353509038] against m = 0.189 → reads = no (remove mode `gate0`) | yes | post as written |
| N1 base model shuffle ÷ RGB | `libero:both` shuffle/C = **0.0216** [0.01916593436064729, 0.023856910120230182] against m = 4.3 → reads = no (remove mode `no_depth`) | yes | **the registered branch does not fire**: the gate is incidental, so the draft message stands |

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
