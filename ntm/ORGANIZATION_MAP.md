# Organization Map — folding done worktrees into main

**Branch:** `housekeeping/fold-done-worktrees` (off `main` @ d858d05)
**Goal:** preserve unique authored content from *finished* worktrees into `main`, organized,
without deleting any worktree and without touching `main`'s own (currently dirty) working tree.

## Source worktrees (the "done / paused" set)

Selected by file mtime + git merge-state. Cold ≥10d, hold authored content not in main HEAD.

| worktree | last authored edit | git state | role |
|---|---|---|---|
| ntm-frozen-gemma-arxiv-v2 | 2026-05-18 (10d) | merged; uncommitted | arxiv LaTeX source + DRAFT rewrite |
| ntm-frozen-gemma-icml-paper | 2026-05-09 (19d) | merged; uncommitted | ICML workshop paper "Exapted Heads" + build infra |
| ntm-frozen-gemma-ogbench | 2026-05-07 (21d) | unmerged; uncommitted | new HIQL pipeline + B200 infra |
| borrowed-geometry-compress | 2026-04-28 (30d) | pushed; uncommitted | walker2d baselines table |
| ntm-frozen-gemma-d4rl-s1337 | 2026-04-27 (31d) | merged; uncommitted | blog-export scripts |
| ntm-frozen-gemma-recdepth | 2026-04-19 (39d) | merged; uncommitted | RD8 config + launch scripts |

**Not in this set (active, ≤2d edits — untouched):** aws, shuffled, transfer, decode, subspace,
frag, horizon, headabl, destroy, vla-plan, mps.

## Tier 1 — FOLD NOW (8 files, zero-conflict, mechanical)

Verified absent from `main` HEAD (`git cat-file -e main:<path>` fails for each). Self-contained;
no runtime dependency on any overlap edit. Copied verbatim, same relative path, grouped by origin.

| # | dest path (= source path) | from | commit group |
|---|---|---|---|
| 1 | paper/arxiv_src.tex | arxiv-v2 | paper:arxiv |
| 2 | paper/DRAFT_ICML.md | icml-paper¹ | paper:icml |
| 3 | paper/scripts/longtable_to_tabular.py | icml-paper | paper:icml |
| 4 | paper/scripts/make_fig_cube_ablation.py | icml-paper | paper:icml |
| 5 | scripts/export_heads_for_blog.py | d4rl-s1337 | scripts:blog |
| 6 | scripts/export_walker2d_for_blog.py | d4rl-s1337 | scripts:blog |
| 7 | configs/RD8_gol_hilbert_s42_small.yaml | recdepth | configs |
| 8 | docs/WALKER_BASELINES.md | compress | docs |

¹ arxiv-v2's DRAFT_ICML.md is byte-identical to icml-paper's (`diff` = 0 lines) → folded once.

## Tier 2 — REVIEW / DECIDE (not mechanical — your call)

These modify files that exist in `main` HEAD **and** are mid-edit in `main`'s working tree, or are
coupled units. Not folded automatically.

- **paper/DRAFT.md** — 3-way divergence: main HEAD (shipped to arxiv), main's uncommitted edits,
  arxiv-v2 (+377/−253), icml-paper (+100/−40). Editorial merge, not a copy.
- **paper/references.bib** — additive (arxiv-v2 +65 entries, icml-paper +115). Likely union-mergeable,
  but main also has uncommitted edits. Review the union.
- **ICML build wiring** — paper/Makefile (+42 icml targets), paper/build/figure-sizes.lua (+2),
  paper/build/styles/icml2026.{sty,bst}, paper/build/templates/icml.tex, plus root dupes
  paper/icml2026.{sty,bst}. Fold as a unit after confirming canonical layout (root vs build/styles
  duplication must be resolved, not blindly copied).
- **ogbench HIQL unit** — new files (src/train_hiql_ogbench.py, src/agents/gemma_hiql.py,
  src/tasks/ogbench_hiql_dataset.py, scripts/spawn_hiql.py, spawn_iql_b200.py, rerender_rollouts.py,
  5 phase2/3/4 configs) DEPEND ON overlap edits to infra/modal_app.py (+338) and
  src/train_iql_ogbench.py (+229). Those same two files are ALSO mid-edit in main's working tree
  → folding the new files alone would land non-running code. Reconcile the whole unit together.

## Tier 3 — DROP-RECOMMENDED (do not fold)

- recdepth `scripts/launch_*.sh` (6 files) — throwaway nohup orchestration with hardcoded paths;
  every config they invoke is already committed. No lasting value in main.

## Out-of-scope but flagged

- **main's working tree is dirty** (uncommitted: DRAFT.md, references.bib, modal_app.py,
  gemma_iql.py, train_iql_ogbench.py; untracked: MISSION.md, blog/, tier1 infra, research specs,
  fig17, export_cube_curves_for_blog.py). The Tier-2 merges should happen *after* main's own
  in-progress work is committed, to avoid a 4-way tangle. Surface for a separate decision.

## Version-control plan

1. This map → first commit.
2. Tier-1 folds → one commit per origin group (provenance in message). Specific files only, never `-A`.
3. Open PR `housekeeping/fold-done-worktrees` → `main` for Tier 1.
4. Tier 2 / Tier 3 / main-dirty → presented for decisions, no auto-action.
5. No worktree removed until explicitly retired.

## Outcomes (final)

- **Tier 1** — folded (8 files, 5 origin-grouped commits). ✅
- **A (stabilize main)** — main's own WIP committed in 9 themed commits; working tree clean
  (one dangling symlink `results/MT_copy_lr1e4` left for manual deletion). 38M rollout mp4/npz
  now gitignored. The fold branch was then synced to current main via merge. ✅
- **B (references.bib)** — real gap was only 3 entries (main's own commit already added the VLA
  cites): `marks2024sparse`, `templeton2024scaling`, `naikgupta2021` → 44 keys. ✅
- **C (paper/DRAFT.md)** — NOT folded. icml-paper's DRAFT.md ≡ main (2-line diff). arxiv-v2's is a
  544-line `arxiv-v2-refactor` (arXiv v2 prep), an editorial fork over the *shipped* paper — kept in
  its worktree for the author's decision; we do not overwrite the shipped DRAFT.md.
- **D (ICML build wiring)** — folded `build/styles/icml2026.{sty,bst}`, `build/templates/icml.tex`,
  `Makefile` icml targets, `figure-sizes.lua` (fig16/17). Root `paper/icml2026.{sty,bst}` are
  Makefile-generated build artifacts (mirrors neurips/iclr) — not folded. ✅
- **E (ogbench HIQL)** — ogbench WIP captured as a commit, then a **clean 3-way merge** (no
  conflicts) folded the HIQL pipeline + IQL eval-video/B200 changes alongside main's toy_train/use_frt. ✅
- **F (recdepth launch_*.sh)** — dropped (throwaway orchestration; RD8 config already folded). ✅

No worktree deleted. ogbench's WIP commit on `research/ogbench-april-2026` is local-only; its content
is preserved in this PR.
