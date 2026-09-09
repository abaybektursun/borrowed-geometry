# The message — DRAFT, not sent

Written from `results/RESULTS.md` and nothing else, after the critic pass, in the order §7 requires: P1 and
P2 first because they can be checked in a minute, then P4 and P5 because they cost nothing to fix, then P3
with its scope, then the link. §7's exclusions are honoured: no closed-loop episode counts, no claim that
the monitor is useless, no generalization past this checkpoint and LIBERO, no arithmetic on the paper's
table.

**Nothing here has been sent.** Posting it is a decision for the repository owner, not for this study.

> **2026-09-09, claim 3 is WITHDRAWN pending re-measure. Do not post this message as it stands.**
> P4's scan walked `data/chunk-000/file-000` … `file-377` from a hard-coded count of 378 files. The Hub
> reports **379** entries under `data/chunk-000`, and the dataset viewer counts **273,465** rows in the
> actual parquet files — exactly `info.json`'s total, and 382 more than the scan saw. So `file-378.parquet`
> exists and holds the three episodes the claim calls absent. The sub-claims "3 listed episodes have no
> rows", "the 382-frame gap", and "the files are numbered 0–377" are therefore wrong. The off-by-one
> itself is unaffected by an unopened LAST file and still stands at 372, but every number in claim 3 is
> re-measured over an enumerated file list in DEPTHOPEN before any of it is posted.

---

Hi — I've been probing `MolmoAct2-Think-LIBERO`'s depth prefix and found four things in the released
artifacts that look like they'd be useful to you. Everything below is from a fresh download at a pinned
revision; the code and the artifacts are linked at the end.

**1. The depth gate in `MolmoAct2-Think-LIBERO` is still at its initialization.**
`config.json` has `action_expert_depth_gate: true`, `..._per_layer: true`, `..._init_bias: -4.0`. Reading
the 36 `action_expert_depth_gate.*.bias` tensors straight out of the safetensors, every one is within
**0.00027** of sigmoid(−4) = 0.017986. Running the model, the gate it actually computes on 40 frames is
0.0161–0.0206, within **0.0026** of the same value. The gate heads' weights are not zero (‖w‖₂ 0.0006 to
0.184), so the layer trained; the bias never moved. Whether that's intended is your call — I mention it
because the paper describes the gate as learning "how strongly each expert layer should use the depth
prefix", and on this checkpoint it hasn't moved from ~1.8%.

**2. The released checkpoint has the gate; the published recipe doesn't set it.**
`MolmoAct2-Think` has `action_expert_depth_gate: false`. Of the 17 policy checkpoints in the `allenai`
MolmoAct collection, `MolmoAct2-Think-LIBERO` is the only one with it `true`. In `allenai/molmoact2` at
`66b87e64`, `experiments/launch_scripts/train_lerobot.py` defaults `--action_expert_depth_gate` to `False`,
and the "Depth Fine-Tuning" block in `experiments/README.md` — which says to start from
`allenai/MolmoAct2-Think` — lists seven flags, none of them the gate. Of the seven depth command blocks in
that README, none sets it. So following the published recipe gives a model without the gate the released
one has. A line in that block would close the gap.

**3. `MolmoAct2-LIBERO-Dataset`'s `meta/episodes` has an off-by-one in `data/file_index`.**
*(WITHDRAWN pending re-measure — see the note at the top. The counts below came from a scan that stopped at
`file-377`.)*
Scanning all 378 data files' own `episode_index` and `index` columns: **372 of the 1,693 listed episodes**
point at the wrong file, and in every one of the 372 the listed index is exactly **one less** than the file
that actually holds the rows (episodes 3 through 1684; the offset histogram is `{1: 372}`, nothing else).
The listed values also run 0–**378** while the files are numbered 0–377. Separately, three listed episodes
(1690, 1691, 1692) have no rows in any file — their listed lengths, 133 + 140 + 109 = 382, are exactly the
gap between `info.json`'s 273,465 frames and the 273,083 present.

`dataset_from_index` and `length` are correct for all 1,690 episodes that exist, so anyone hitting this can
work around it by ignoring `data/file_index` and using the row spans.

**4. The dataset's images are the 180° rotation of the raw LIBERO render buffer.**
This isn't stated in the card, and it costs a day to find. Two independent checks agree. Matching each of 20
episodes' own first frame against renders of every one of that task's shipped initial states, the 180°
rotation wins in **20 of 20** episodes, at a median correlation of **0.864** (identity −0.227, vertical
+0.423, horizontal −0.157). And running the released policy on LIBERO-Object under each of the four
transforms of the render feed, 180° scores **10/10** while the others score 1/10, 2/10 and 0/10. One
sentence in the dataset card would save the next person the search.

(That also means the released episodes *do* start from LIBERO's shipped initial states — I had previously
concluded they didn't, because I'd only compared two of the four orientations.)

**5. Editing the depth grid barely moves the action, on frames the model has never seen.**
This is the finding the rest of the work is about, and it is narrower than it sounds, so here is exactly
what was measured. Through the checkpoint's own adaptive-depth path — the cached image identical to the
current one, so the released code replays the supplied grid verbatim — on 40 frames rendered from held-out
initial states: shuffling all 100 depth cells changes the action chunk by **0.15%** of what swapping in
another task's image changes it, and by **2%** of what re-sampling the flow-matching noise changes it.
Setting every cell to one code gives 0.4%. Removing the depth prefix entirely — the checkpoint's own gate
forced to 0 — gives 7.5%, which is 1.4× the sampler's own noise.

The grid itself is fine: it correlates 0.966 with the DepthAnything-2 map the released annotation pipeline
writes as its training target, and −0.97 with simulator ground-truth depth. The action expert does attend
to those positions — about 10% of its cross-attention mass, against 17% if attention were uniform. It's
what arrives after the 0.018 gate that doesn't change the action.

Scope, so this isn't overread: one checkpoint, `MolmoAct2-Think-LIBERO`, on LIBERO. I haven't tested the
DROID or YAM models, and I'm not claiming anything about depth reasoning in general.

Artifacts, code and the full method: <link>. Happy to be told I've measured something wrong — the scanner,
the weights reader and the edit battery are all in there.
