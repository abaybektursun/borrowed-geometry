# DEPTHOPEN — does letting the depth grid reach the action expert make a better policy?

**Status: running.** DEPTHANCHOR found the released fine-tune's depth grid causally inert; POSTCHECK found
its per-layer gate still at initialization, sigmoid(−4) ≈ 0.018, and the published recipe setting no gate at
all. This study asks the next question: **fine-tune with the channel open and see whether the policy reads
the grid, and whether reading it buys anything where explicit depth could help.**

Read [`SPEC.md`](SPEC.md) for the pre-registration, [`JOURNAL.md`](JOURNAL.md) for the dated record and the
amendments, [`CLAIMS.md`](CLAIMS.md) for one line per load-bearing claim, and
[`results/RESULTS.md`](results/RESULTS.md) for the numbers as they land.

## The design in one table

Five arms, all from `allenai/MolmoAct2-Think` at a pinned revision, same data, same steps, same seed, LoRA
rank 64 on the VLM with the action expert fully trained. They differ in **four flags and nothing else**:

| arm | gate | init bias | depth-code noise | what it is |
|---|---|---|---|---|
| A0 | per layer | −4.0 | 0.10 | the released condition at our scale — the control |
| A1 | per layer | 0.0 | 0.10 | opened gate, noise as shipped |
| A2 | per layer | −4.0 | 0.00 | shipped gate, no noise |
| A3 | per layer | **0.0** | **0.00** | opened gate, no noise — the primary treatment |
| A4 | none | — | 0.10 | the base model's own architecture, prefix at full weight |

Readouts: **R1** the gate after training (weights, and realized on 40 held-out frames), **R2** the
DEPTHANCHOR edit battery, **R3** cross-attention mass on the 100 depth positions, **R4** standard LIBERO as
a collapse check, **R5** LIBERO-plus camera-viewpoint and object-layout — the primary endpoint, because
standard LIBERO at 97–100 % has no room for the effect to appear in.

**Scope, stated before any compute (SPEC §0).** The released LIBERO fine-tune trained 10k steps at global
batch 32 on 8 GPUs; our arms train roughly 40× fewer samples on one L40S. No arm is compared with the
released checkpoint — every comparison is between our own arms at equal steps, data and seed, and the
released checkpoint is a reference row.

## What has landed so far

| cell | result |
|---|---|
| recon | the makers' four arm flags exist as §2 names them; the gate sits inside `get_action_expert_parameters`, so `--ft_action_expert=true` keeps it trainable; the HF export carries the gate config; LIBERO-plus is real, with the numbers the SPEC quotes |
| substrate | **379** data files (not the 378 both parents assumed), all 1,693 episodes and 273,465 rows present, **373** `data/file_index` values off by exactly one, no video files at all |
| subset | 91 whole source files → **400 episodes / 65,218 frames**, rebuilt self-consistently, image bytes hash-equal to the source, companions at 23.5 frames/s |
| D-6 | the companions are what the released model predicts: per-frame Spearman **0.994 / 0.984 / 0.890 / 0.970** against shuffled nulls 0.26 / 0.05 / 0.58 / 0.20 |
| G-smoke | **40.74 GB** of 48, **1.73 s/step** at batch 4, merged checkpoint written, export reloads and acts |
| **R1** | **the gate is set by the flag, not by training.** After 2,600 steps A0 (init −4.0) sits at bias −4.0 ± 0.0012, gate 0.0180; A3 (init 0.0) sits at 9.6e-07, gate **0.5000002**. Neither moves |
| **the paired test** | **opening the gate 28× changes nothing the action does.** On the same 40 frames: removing the depth prefix moves the action 0.0227 (A3) against 0.0217 (A0), paired difference +0.0026 with an interval covering zero; shuffling the grid +0.0001, covering zero. Attention mass on the depth positions 0.146 against 0.144, both ~0.85× uniform |
| R2 rule 1 | **no room** for both arms — the seed floor (0.175, 0.187) exceeds the RGB ceiling (0.155, 0.171), so the ratio rule cannot say "reads" or "does not read". Identity replay reproduces each arm's action to 1e-6, so the ratios are real |
| G-known | A0 scores **0 successes in its first 56** standard-LIBERO episodes at 10,400 samples, so H_better — which needs a control that can do the task — is cancelled |
| **the reference row** | the released `MolmoAct2-Think-LIBERO` on LIBERO-plus camera-viewpoint: **67.5 % [60.7, 73.6]** (135/200), by level 88 / 84 / 76 / 72 / 38 %. No MolmoAct number on this benchmark existed; the published rows are π₀ 13.8, π₀-Fast 65.1, OpenVLA-OFT 56.4 |
| offline gate | green, and every branch of every §6 rule fires on planted numbers — including the "no room" and "undecidable" branches the arms then produced |

## What this study already corrected in its parents

Both DEPTHANCHOR and POSTCHECK scanned the dataset with a **hand-typed `n_files=378`** and never opened
`file-378.parquet`. Consequences, corrected in both parents' journals the day they were found:

- POSTCHECK's "three episodes are listed and absent", its 382-frame gap against `info.json`, and its
  "files are numbered 0–377" were artifacts of the unopened file. Its drafted message carried them; it was
  unsent, and the sentence is now the re-measured one.
- The off-by-one itself stands and is one episode larger: **373**, not 372, every one off by exactly +1.
- DEPTHANCHOR's row index said "meta references a file-378 that does not exist". It exists.

No verdict in either parent moves. The lesson is the one `CLAUDE.md` already states for weight lists: a
hand-typed count is the same defect class, and the failure looked like a plausible finding rather than a
crash.

## Layout

| path | what |
|---|---|
| `SPEC.md` | the pre-registration: arms, readouts, gates, frozen rules, power, threats |
| `JOURNAL.md` | dated entries; amendments A1, A2 recorded before the affected cell ran |
| `CLAIMS.md` | one line per load-bearing claim with its status tag and artifact |
| `results/` | banked `metrics.json` per cell, `RESULTS.md`, `verdict.json`, figures |
| `infra/pg/depthopen_subset.py` | the subset builder: enumerate, scan, stratify, rebuild, verify |
| `infra/pg/depthopen_train.py` | the makers' trainer driven unmodified; our wrapper registers the mixture and instruments the optimizer for G-grad |
| `infra/pg/depthopen_rules.py` | SPEC §6's rules as code, gated on planted numbers before any arm ran |
| `infra/pg/depthopen_plus.py` | LIBERO-plus installed over the DEPTHANCHOR environment, and the stratified task sample |
| `infra/aws_pg/depthopen_drive.sh` | the whole run in the order §9 sets |
