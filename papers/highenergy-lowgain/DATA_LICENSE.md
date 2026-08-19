# Data, models, and licensing

## Models

Every model used is a public checkpoint downloaded from the Hugging Face Hub at a pinned
revision. No model was trained for this paper; the fine-tune family is a pre-existing published
release, which is what makes the "24 fine-tunes of one base model, same initialization" premise
hold without any training of our own.

| Role | Repository | Revision (pinned) | License |
|---|---|---|---|
| Base of the primary object (O1) | `google/paligemma-3b-pt-224` | `35e4f46485b4d07967e7e9935bc3786aad50687c` | Gemma Terms of Use (gated) |
| The 24 fine-tunes (O1) | `google/paligemma-3b-ft-*-224` | per-repo, all 24 recorded in the frozen delta manifest `infra/pg/copernicus_delta_manifest.json` (manifest sha256 `ca2aa04b0c47531d5d9d2d708512ecf1305acda990d60aaf5151cb80a224040c`) | Gemma Terms of Use (gated) |
| Second substrate (O2) | `google/gemma-2b` | `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a` | Gemma Terms of Use (gated) |
| Third substrate (O3) | `Qwen/Qwen2.5-14B` | as recorded in the run manifest | Apache-2.0 |
| Second-family depth rider (cited only) | `meta-llama/Llama-3.1-70B` | as recorded in the run manifest | Llama 3.1 Community License |

The 24 fine-tune repositories are the complete `-224` PaliGemma-1 fine-tune set as published by
Google, enumerated in the frozen manifest rather than discovered by a live Hub query, so the
population is fixed and reproducible. Users of these weights are bound by the Gemma Terms of Use
and the Gemma Prohibited Use Policy; nothing in this work redistributes them.

## Evaluation corpus

Perplexity and NLL are measured on **WikiText-103-raw-v1, test split** (`Salesforce/wikitext`,
dataset revision `b08601e04326c79dfdd32d625aee71d232d685c3`, CC-BY-SA-3.0), tokenized with the
model's own tokenizer into 98 non-overlapping 512-token windows. The window count, the window
size, the revision, and the ordering are all frozen: per-window results are paired by window
index across arms, which is what makes the bootstrap a paired one. The MMLU headroom check uses
the standard MMLU test items under their original license, scored blank-image.

No data was collected from people, no private or personal data is involved, and nothing here
required human subjects review.

## What we release

- Every number in the paper, as machine-readable verdict JSON (see `ARTIFACTS.md` for paths and
  sha256 hashes).
- The instruments: the pure decision-rule and statistics core (`infra/pg/gutenberg_core.py`) with
  its weight-free test suite, and the job modules that ran on cloud hardware
  (`infra/aws_pg/jobs/gutenberg_*.py`, `infra/vast/cells/v1_ablation.py`).
- `reproduce.sh`, which regenerates every figure and the PDF from the banked artifacts, and
  verifies each artifact against its recorded content hash.
- The frozen pre-registration and the execution journal, including the amendments made before
  each arm ran and the defects found in our own work along the way.

We do not release model weights or derived weight banks that would constitute redistribution of
gated checkpoints. The bank-construction code and the pinned revisions are sufficient to rebuild
every bank from the original sources.

## Compute

All measurement ran on ephemeral, self-terminating single-GPU or CPU cloud instances. Realized
compute for the arms in this paper is on the order of a few GPU-hours and a few dollars in total;
per-run cost and duration are recorded in the run ledgers beside the artifacts. We report this
because the central claim is that the decisive control is *cheap*: matching a null on removed
energy costs one extra forward pass per arm, not a new training run.

## Paper license

The manuscript and figures are released under **CC-BY-4.0**. The code is released under the
repository's license. Cite the paper, not this file.
