# DEPTHOPEN — journal

Dated entries: what changed, why, and what is open. The pre-registration is `SPEC.md`; amendments are
recorded here with the reason before the affected cell runs, never after reading its result.

---

## 2026-09-09 — recon: the three sources this study runs on, read before any design

Worktree `../interp_research-depthopen`, branch `depthopen`, based on `postcheck` so the parents'
instruments (the DEPTHANCHOR battery and loop, POSTCHECK's gate reader and attention probe) are in hand.

The CPU recon job read the three things the SPEC assumes and this control plane had never opened. What it
found, and what each fact settles:

| read | fact | what it settles |
|---|---|---|
| `allenai/molmoact2` at POSTCHECK's pinned `66b87e64` | all four arm flags exist with the names §2 uses: `--action_expert_depth_gate`, `..._per_layer`, `..._init_bias` (default −4.0), `--depth_code_input_noise_rate` (default 0.0) | the five arms are expressible in the makers' launcher, unmodified |
| the same repo, `olmo/models/molmoact2/molmoact2.py:1343` | `get_action_expert_parameters()` **includes** the depth gate, and `--ft_action_expert=true` leaves that group trainable (`olmo/train/optim.py:161`) | G-grad should pass; the run still has to show a nonzero gradient |
| `olmo/data/lerobot_wrapper.py:502` | a dataset spec may carry `@<episode ranges>`, and `LEROBOT_DEPTH_DATA_ROOT` locates the companion dataset | the subset is expressible in a mixture; no fork of the loader |
| `experiments/scripts/merge_lora.py` + `olmo/hf_model/convert_molmoact2_to_hf.py` | LoRA merges into a full checkpoint, and the HF export copies the remote-code files and the tokenizer **and** carries `action_expert_depth_gate*` into `config.json` | every arm can be read by this study's own instruments, which load HF checkpoints |
| `sylvestf/LIBERO-plus` | the benchmark exists as the SPEC describes: `pip install -e .` over LIBERO, assets from `Sylvest/LIBERO-plus`, `libero/libero/benchmark/task_classification.json` mapping task ids to the 7 dimensions and 5 levels, `num_trials_per_task` 1. Its README's own table gives π₀ 13.8 / π₀-Fast 65.1 / OpenVLA-OFT 56.4 camera, which is where §3's headroom numbers come from | R5 is runnable and the reference numbers quoted in the SPEC are the benchmark's own |
| `allenai/MolmoAct2-LIBERO-Dataset` at `fe3ead44` | **379** data parquet files, 34.9 GB, `total_frames` 273,465 — and **no video files at all**: both camera streams are image bytes inside the parquet | the subset needs no video re-encoding, and the file count is not what the parents assumed |

**The file count, and two corrections in the parents.** DEPTHANCHOR's preflight passed a hand-typed
`n_files=378` and POSTCHECK inherited the constant (`postcheck_files.py:38`). `file-378.parquet` exists —
47.3 MB on the Hub at the same revision — and neither study ever opened it. The dataset viewer counts all
273,465 rows against POSTCHECK's 273,083, and the difference of 382 is exactly the listed length of
episodes 1690 + 1691 + 1692, the three POSTCHECK called absent. Both parents are corrected in their own
journals; POSTCHECK's P4 claim is retagged and its unsent message now carries the withdrawal at the top.
This study re-measures those four counts over an **enumerated** listing as stage 2 of its first job,
because it needs the true episode-to-file map anyway.

**A1 (amendment, before any compute): the subset is built, not pointed at.** §4 asks for "a fixed episode
subset drawn by seed, 400 episodes stratified by suite". It is built as a fresh self-consistent LeRobot v3
dataset of whole source data files rather than selected with `@episodes` against the release, because
(a) the release's `meta/episodes` `data/file_index` is wrong for 372 episodes and training must not
locate rows with it, (b) whole files keep the depth companion dataset aligned with the training dataset
with no re-chunking, since the generator works per file, and (c) only a quarter of the release has to be
downloaded. The rebuild copies rows verbatim — image bytes are hash-checked against the source — and
renumbers only `episode_index` and `index`; `meta` is derived from what the copied files contain, and the
`q01`/`q99` the trainer normalizes with are computed over the subset's own rows. The subset-to-source
episode mapping is banked.

**A2 (amendment): suite membership comes from the language string.** Stratification joins on
`meta/episodes`' own `tasks` text against the LIBERO benchmark task lists (banked as
`infra/pg/depthopen_suites.json` from DEPTHANCHOR's camera bank), so no CPU job needs a LIBERO or
robosuite install. POSTCHECK's P5 already showed the language string is the reliable join key in this
release. Files whose episodes straddle two suites are never selected, so a stratum cannot borrow from its
neighbour.

**Offline gate, green before any GPU.** `infra.aws_pg.jobs.depthopen_dryrun` plants an 8-file dataset that
carries the release's own off-by-one, then checks: the rebuilt meta locates every episode (21 mislocated in
the plant, 0 in the rebuild); image bytes and row order survive the copy (sha256 per episode); the
quantiles the trainer needs are written; stratification picks whole files per suite and hits the target;
and — the part that makes it a gate — the verifier **raises** on each of three planted defects (meta
pointing at the wrong file, a reordered episode, an episode listed but absent), and the file enumerator
raises on a gapped listing instead of scanning a truncated one, which is the defect that cost POSTCHECK a
claim.
