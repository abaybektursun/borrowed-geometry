---
name: escape-research-silo
description: Strip coined terminology and audit a research idea, claim, or experiment against adjacent subfields under their native vocabularies. Use before committing to a thesis, naming a method, claiming novelty, or writing a paper/experiment plan.
---

# Escape the Research Silo (Hostile Cross-Subfield Audit)

Searching with your own metaphors almost always returns zero hits—even when adjacent fields solved or refuted the same object years ago under different names. Run this protocol before trusting any novelty claim.

## Step 1 — Strip All Coined Language (Bare-Object Translation)
Rewrite the claim in **one plain paragraph with zero coined terms or hardware/physics metaphors**, specifying only:
- **Mathematical object:** exact spaces, maps, symmetry groups (e.g., $O(r)$, $\mathrm{GL}(d)$, KL divergence, logit margin), and constraints (strictly frozen vs. LoRA, finite-depth vs. asymptotic).
- **Experimental setup:** exact inputs, training/calibration data required, reference model required (yes/no), and evaluation regime.
- **Concrete failure mode or capability:** what breaks without it, and what changes with it.

*Rule:* If the stripped paragraph sounds trivial or vague, the novelty was in the label, not the mechanism.

## Step 2 — Map Into 4–6 Adjacent Subfield Vocabularies
Identify the neighboring communities that study the same mathematical or functional object and list **their** search terms (including pre-2024 classical literature, not just recent buzzwords or current model families):

| If your claim touches... | Also search under... |
|---|---|
| Representation alignment / keys / gauges | Orthogonal Procrustes, CCA / RCCA / GCPA, SVCCA / CKA, model stitching, linear mode connectivity (*Re-Basin*), linear identifiability (sufficient statistics) |
| Frozen backbones on new domains | Frozen Pretrained Transformers (FPT), model reprogramming, reservoir computing / ESN / NG-RC, linear probing, randomized path signatures |
| Attention vs. FFN / modular memory | Key-value memories in FFNs, model editing (`ROME`/`MEMIT`/`WISE`/`T-Patcher`), structured/MoE pruning, PEFT / AdapterFusion / LoRA composition, lookup tables (`PLE`/`Engram`) |
| Fast model / compression diagnostics | Beyond perplexity, token-level KL divergence (KLD), top-1 flip rate, decision-margin shrinkage, synthetic multi-hop / NIAH / `RULER` probes, retrieval/induction head pruning |
| In-context dynamics / optimization | Nadaraya–Watson kernel regression, ICL as gradient descent / preconditioned GD, online RLS / Kalman linear attention, mesa-optimization |

## Step 3 — Run the Hostile-Reviewer Literature Search
For each adjacent vocabulary, search specifically to **kill** your claim:
1. **Find the strongest real baseline** (not the weakest strawman—e.g., equal-runtime KLD instead of raw PPL; paired decision margins; matched classical control/reservoirs).
2. **Find the known critiques and impossibility results** (e.g., stitching transferring answers not computation; global CKA/Procrustes scale confounds; silent-zone metric collapse).
3. **Read primary abstracts/PDFs, not one-line summaries.** Verify exact experimental conditions:
   - Strictly frozen vs. fine-tuned / LoRA / unfrozen norms?
   - Shared world / paired text prompts vs. disjoint worlds?
   - Zero-data synthetic vs. task-calibrated?
   - Same-model delta vs. cross-model absolute?
4. **Verify every citation ID live** (arXiv/DOI/venue/date). Never carry unverified IDs from scratch notes; watch for numbering collisions across preprint servers.

## Step 4 — Output the 3-Bucket Triage Matrix
Classify every sub-claim ruthlessly—no softening:

| Sub-claim | Closest Prior Art (Native Vocab + Verified ID) | Exact Setup Delta (If Any) | Verdict |
|---|---|---|---|
| ... | ... | ... | `DEAD / SCOOPED` \| `MUST-BEAT BASELINE` \| `UNCLAIMED DELTA` |

- **`DEAD / SCOOPED`:** Cut immediately. Do not rebrand with a new metaphor.
- **`MUST-BEAT BASELINE`:** Name the single missing head-to-head experiment (same compute/data budget) that decides whether your method actually wins.
- **`UNCLAIMED DELTA`:** State the exact narrow claim that survives hostile translation, plus the one kill-test that could still falsify it.

## Step 5 — The Compression Test (Final Sanity Check)
State the surviving contribution in **3 plain sentences** using **zero coined terminology**:
1. **What prior work established and where it fails** (citing the strongest real paper, not a strawman).
2. **The exact mechanism/intervention that survives all controls** (stating explicit failure boundaries alongside wins).
3. **The single decisive kill-test or baseline** required to make the claim airtight.

If an outsider from an adjacent field cannot understand and verify those 3 sentences in 5 minutes, strip more scaffolding before writing code or prose.
