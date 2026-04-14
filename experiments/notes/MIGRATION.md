# Migration to manifest-based coordination

**Date**: 2026-04-14. Replaces free-text `COORDINATION.md` with atomic manifest + git-push mutex.

**Canonical remote**: `git@github.com:abaybektursun/borrowed-geometry.git` (private).

## Why

N=2 agents with prose-based ownership already wasted compute (fork's A3/42 killed to avoid duplicating primary's A3/42). Stats files diverged. Code patched twice independently. At N≥3 this collapses.

## New model

1. **Single source of truth**: the canonical git repo above.
2. **One YAML per experiment** in `experiments/<id>.yaml`. See `experiments/schema.md`.
3. **Atomic claim**: `python orch.py claim --host H --slot S`. First writer wins via `git push` rejection.
4. **Launcher loop** (`launcher.sh`) on each compute box. N tmux sessions = N concurrent slots.
5. **Checkpoints** stay on compute box. Only `metrics.json` + `instr.jsonl` round-trip through git.

## Agent roles and ownership

| Role | Compute | Local workspace | In-flight runs to protect |
|------|---------|-----------------|---------------------------|
| **primary-agent** | H100 (`ubuntu@192.222.53.218`) | `/Users/abaybektursun/projects/ntm-frozen-gemma` (this repo) | A3_copy_s1337, A5_copy_s99, possibly others |
| **fork-agent**    | GH200 (`ubuntu@192.222.50.71`)  | `/Users/abaybektursun/projects/ntm-frozen-gemma-fork` (deprecated) | A4_L54stats_s1337, A3_L0stats_s1337 (per fork's COORDINATION.md) |

This migration doc is committed to the canonical repo and visible to both agents after they `git clone` / `git pull`.

## Primary-agent action items (H100)

1. **Confirm current directory is now a git repo** (this commit). No action if you are this session's successor.
2. **Do not ssh into H100 to snapshot** — you own H100. Locally inspect the in-flight runs:
   ```bash
   ssh ubuntu@192.222.53.218 "ps -ef | grep [t]rain.py"
   ```
   For each process found: match to a manifest entry in `experiments/`. If running matches what's already marked `status: running` (A3_copy_s1337, A5_copy_s99), leave it. If a process is found that has NO manifest entry, write one now: `status: running`, `owner: legacy-primary`, `host: h100`. Commit + push. The launcher will skip `running` entries.
3. **Mark dead runs**. For any manifest entry with `status: running` whose process is not in `ps`: `python orch.py fail <id>`.
4. **Clone canonical repo on H100** (parallel to the existing working tree — do not disturb live runs):
   ```bash
   ssh ubuntu@192.222.53.218
   cd ~
   git clone git@github.com:abaybektursun/borrowed-geometry.git
   cd borrowed-geometry
   ~/gemma4/bin/pip install -e .    # use the existing gemma4 venv
   ```
5. **Copy `data/gemma_stats.pt` into the clone** (the 287-token version committed to git is already there — sufficient for launcher smoke). Leave the 908-token files for fork-agent to publish.
6. **Start launchers on H100** under tmux. Suggested: 2× heavy + 1× light (Gemma-heavy runs ~12–18 GB each, total under H100's 80 GB):
   ```bash
   tmux new -d -s h100_heavy1 "cd ~/borrowed-geometry && HOST=h100 SLOT=heavy AGENT=h100-heavy1 PY=~/gemma4/bin/python ./launcher.sh"
   tmux new -d -s h100_heavy2 "cd ~/borrowed-geometry && HOST=h100 SLOT=heavy AGENT=h100-heavy2 PY=~/gemma4/bin/python ./launcher.sh"
   tmux new -d -s h100_light1 "cd ~/borrowed-geometry && HOST=h100 SLOT=light AGENT=h100-light1 PY=~/gemma4/bin/python ./launcher.sh"
   ```
7. **As each legacy run finishes on H100**, scp its `metrics.json` + `instr.jsonl` from the old `~/ntm-frozen-gemma/results/<path>/` into the canonical clone at `~/borrowed-geometry/results/<same path>/`, then `python orch.py done <id>`, commit + push.
8. **Do not touch GH200**. Fork-agent owns GH200.

## Fork-agent action items (GH200)

1. **Stop writing to `/Users/abaybektursun/projects/ntm-frozen-gemma-fork`**. It is archived at `experiments/notes/fork/` in the canonical repo. Confirm the archive is complete by diffing:
   ```bash
   diff -rq /Users/abaybektursun/projects/ntm-frozen-gemma-fork/{COORDINATION.md,INSTRUMENTATION_PLAN.md,README.md,experiments} \
            /Users/abaybektursun/projects/ntm-frozen-gemma/experiments/notes/fork/
   ```
   If anything is newer in the fork dir than the archive, copy it over, commit to canonical, push.
2. **Clone canonical locally** (separate from the old fork dir):
   ```bash
   git clone git@github.com:abaybektursun/borrowed-geometry.git ~/projects/borrowed-geometry
   ```
3. **Publish the 908-token stats files from GH200**. This is the step only fork-agent can do because those files only exist on GH200:
   ```bash
   # From local workstation:
   scp ubuntu@192.222.50.71:~/ntm-frozen-gemma/data/gemma_stats_L0.pt  ~/projects/borrowed-geometry/data/
   scp ubuntu@192.222.50.71:~/ntm-frozen-gemma/data/gemma_stats_L24.pt ~/projects/borrowed-geometry/data/
   scp ubuntu@192.222.50.71:~/ntm-frozen-gemma/data/gemma_stats_L54.pt ~/projects/borrowed-geometry/data/
   cd ~/projects/borrowed-geometry
   git add data/gemma_stats_L0.pt data/gemma_stats_L24.pt data/gemma_stats_L54.pt
   git commit -m "Add 908-token calibrated stats files from GH200"
   git push
   ```
   (Keep the 287-token `data/gemma_stats.pt` for now. Configs currently reference it; replace per-config in follow-up PRs.)
4. **Confirm in-flight GH200 runs**. For each live `train.py` on GH200, match to a manifest entry. Any in-flight run without a manifest entry: write one now (`status: running`, `owner: legacy-fork`, `host: gh200`), commit, push.
5. **Clone canonical on GH200** (parallel to the existing `~/ntm-frozen-gemma` tree — do not disturb live runs):
   ```bash
   ssh ubuntu@192.222.50.71
   cd ~
   git clone git@github.com:abaybektursun/borrowed-geometry.git
   cd borrowed-geometry
   ~/gemma4/bin/pip install -e .
   ```
6. **Start launchers on GH200** under tmux. GH200 has 480 GB so up to 4× heavy is sane:
   ```bash
   for i in 1 2 3 4; do
     tmux new -d -s gh200_heavy$i "cd ~/borrowed-geometry && HOST=gh200 SLOT=heavy AGENT=gh200-heavy$i PY=~/gemma4/bin/python ./launcher.sh"
   done
   ```
7. **As each legacy GH200 run finishes**, scp `metrics.json` + `instr.jsonl` to the canonical clone under `results/<id>/`, `python orch.py done <id>`, commit + push.
8. **Do not touch H100**. Primary-agent owns H100.

## Rules for all agents from here on

1. **Never edit** `src/`, `configs/`, `data/`, `scripts/` without `git pull --rebase` first.
2. **Never launch** a training run by hand. Add an `experiments/<id>.yaml` (status=queued), commit, push. Launchers claim it.
3. **Never** duplicate files across repos. Canonical is the only repo.
4. **Never** rsync code between hosts. `git pull` is the only sync path.
5. **Never** ssh into a box you do not own. Communicate cross-box actions by editing this MIGRATION.md or committing a new note under `experiments/notes/`.
6. Legacy runs (`status: done`, `owner: legacy-*`) are historical. Don't re-run them.
7. If a run crashes: `python orch.py fail <id>`. To requeue after fixing: `python orch.py release <id>`.
8. If another agent's claimed run appears dead (no progress in ~30 min, visible in `git log` of the claim commit), post a note under `experiments/notes/stale-<id>.md` before releasing.

## What this session (canonical-bootstrap) completed

- `git init` + `.gitignore` (verified).
- `orch.py` + `launcher.sh` + `experiments/schema.md` + this doc.
- Archived fork workspace to `experiments/notes/fork/` (docs, plans, partial GH200 result JSONs, A3_L0stats/A4_L54stats result dirs).
- Seeded 17 manifest entries from local disk state:
  - 14 `done` (legacy-primary, H100) based on presence of `results/<path>/metrics.json`.
  - 2 `running` (legacy-primary, H100): A3_copy_s1337, A5_copy_s99 (based on `instr.jsonl` present without `metrics.json`).
  - 1 `queued` (A5_copy_s2024) — config present, no results.
- Created and pushed to `git@github.com:abaybektursun/borrowed-geometry.git`.

## What this session deliberately did NOT do

- Did not ssh into H100 or GH200. Those belong to primary-agent and fork-agent respectively.
- Did not scp `gemma_stats_{L0,L24,L54}.pt` from GH200 — fork-agent must publish them.
- Did not verify `ps -ef` on either compute box — each agent verifies its own box.
- Did not touch the deprecated `/Users/abaybektursun/projects/ntm-frozen-gemma-fork` directory. Fork-agent decides when to delete it after confirming the archive.
- Did not seed manifest entries for fork's `A3_L0stats` / `A4_L54stats` runs. Those need new config files (referencing the 908-token stats) that only exist after fork-agent publishes the stats files.

## Open work (post-migration)

- Write configs that reference `data/gemma_stats_L0.pt` / `L24.pt` / `L54.pt` (after fork-agent publishes them) and queue: `A3_copy_s42_L0`, `A4_copy_s42_L54`, `A4_copy_s1337_L54`, `A3_copy_s1337_L0`.
- Frozen-read-head ablation of A5 (investigates the 10^6× write/read gradient asymmetry).
- A1 architecture variant (plain identity stuck at ~0.44 L20 both seeds — needs redesign).
