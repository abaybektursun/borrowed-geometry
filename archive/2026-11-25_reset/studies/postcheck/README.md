# POSTCHECK — verify every sentence before it is posted

**Status: complete. The message is drafted and NOT sent.** Read [`MESSAGE.md`](MESSAGE.md) for the draft,
[`results/RESULTS.md`](results/RESULTS.md) for §6 filled from the artifacts, and
[`JOURNAL.md`](JOURNAL.md) for the dated record including the critic pass.

A public message to the MolmoAct2 authors would carry five factual claims. Each was re-measured here from a
fresh download at a pinned revision, with new code where the claim allows it, before any of it could be
posted. Three further cells ran first because their outcome would have changed what the message says.

## What the nine cells found

| cell | result |
|---|---|
| **P1** the gate never trained | 36 biases within **0.00027** of sigmoid(−4) in the safetensors; the realized gate on 40 unseen frames within **0.0026**, never above 0.0206. **1 of 17** released policy checkpoints has the gate at all |
| **P2** the recipe does not set it | base `false`, fine-tune `true`; the launcher defaults `False`; **0 of 7** depth command blocks in the README set it; 2 commits ever touched the flag |
| **P3** the grid is inert at inference | on 40 frames rendered fresh: shuffling all 100 cells moves the action **0.15 %** of an image swap and **2.3 %** of the sampler's own noise |
| **P4** the episode metadata | **372 of 1,693** `data/file_index` values off by **exactly one**; 3 episodes listed and absent; the spans are correct |
| **P5** the 180° rotation | the image match picks it in **20 of 20** episodes at 0.864; the policy scores **10/10** under it against 1/10, 2/10 and 0/10 |
| **N1** the un-gated base | does not read its grid either, so the gate is incidental and the message does not change — but from an instrument with no room, and the entry says so |
| **N2** where the attention goes | the expert sends **~10 %** of its cross-attention to the depth positions against 17 % if uniform: attended, and empty |
| **N3** the shipped adaptive mode | median **17 of 100** cells regenerated per call, never 0 and never 100; exactly 100 codes and 1 tail token on every call |
| **P6** the paper's +0.9 | not posted, by §7 |

## What this study corrected in its parent

DEPTHANCHOR recorded that the released episodes do not start from LIBERO's shipped initial states (best
correlation 0.085). They do — at **0.864** — and its probe had compared only two of the four orientations.
No DEPTHANCHOR verdict moves: that probe had already been abandoned as a gate.

## Layout

| path | what |
|---|---|
| `SPEC.md` | the pre-registration: five claims with their kill conditions, three cells, and §7's exclusions |
| `MESSAGE.md` | the draft message, written from §6 after the critic pass. Not sent |
| `JOURNAL.md` | dated record: the seed, each cell, the critic pass and its three findings |
| `results/RESULTS.md` | §6, generated from the artifacts, with the post/reword/drop column computed |
| `results/<cell>/<n>/out/` | every banked artifact |
| `infra/pg/postcheck_weights.py` | the gate read: `safe_open` and nothing else, no transformers, no parent-study loader |
| `infra/pg/postcheck_dataset.py` | the metadata scan: four int64 columns over HTTP range reads, checked first on a planted three-file dataset |
| `infra/pg/postcheck_battery.py` | the edit battery P3 and N1 share — deliberately the parent study's engine, for comparability |
| `infra/aws_pg/jobs/postcheck_dryrun.py` | the offline gate: every rule against planted physics, both remove modes, no GPU |
