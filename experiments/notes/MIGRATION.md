# Migration to manifest-based coordination

**Date**: 2026-04-14. Replaces free-text `COORDINATION.md` with atomic manifest + git-push mutex.

## Why

N=2 agents with prose-based ownership already wasted compute (fork's A3/42 killed to avoid duplicating primary's A3/42). Stats files diverged. Code forked patched twice independently. At N≥3 this collapses.

## New model

1. **Single source of truth**: this git repo. Remote: `git@github.com:abaybektursun/borrowed-geometry.git` (private).
2. **One YAML per experiment** in `experiments/<id>.yaml`. See `experiments/schema.md`.
3. **Atomic claim**: `python orch.py claim --host H --slot S`. First writer wins via `git push` rejection.
4. **Launcher loop** (`launcher.sh`) on each compute box. N loops under tmux = N concurrent slots.
5. **Checkpoints** stay on compute box. Only `metrics.json` + `instr.jsonl` round-trip through git.

## For the fork agent

Your workspace at `/Users/abaybektursun/projects/ntm-frozen-gemma-fork` is deprecated.

1. Read `experiments/notes/fork/` — your prior docs archived here.
2. `git clone git@github.com:abaybektursun/borrowed-geometry.git` to a new local path.
3. Any further edits happen in the canonical repo only. **No more writes to the fork directory.**
4. On GH200: `git clone git@github.com:abaybektursun/borrowed-geometry.git ~/borrowed-geometry`, scp `~/ntm-frozen-gemma/data/gemma_stats_*.pt` into `~/borrowed-geometry/data/`, commit + push, then start launchers.
5. Start GH200 launchers (4× heavy suggested, 480 GB VRAM):
   ```bash
   for i in 1 2 3 4; do
     tmux new -d -s gh200_heavy$i "HOST=gh200 SLOT=heavy AGENT=gh200-heavy$i PY=~/gemma4/bin/python /path/to/launcher.sh"
   done
   ```

## For the primary agent (this session's successor)

Same protocol. On H100:
```bash
tmux new -d -s h100_heavy1 "HOST=h100 SLOT=heavy AGENT=h100-heavy1 PY=~/gemma4/bin/python /path/to/launcher.sh"
tmux new -d -s h100_heavy2 "HOST=h100 SLOT=heavy AGENT=h100-heavy2 PY=~/gemma4/bin/python /path/to/launcher.sh"
tmux new -d -s h100_light1 "HOST=h100 SLOT=light AGENT=h100-light1 PY=~/gemma4/bin/python /path/to/launcher.sh"
```

## Rules from here on

1. **Never edit** `src/`, `configs/`, `data/`, `scripts/` without `git pull --rebase` first.
2. **Never launch** a training run by hand. Add an `experiments/<id>.yaml` (status=queued), commit, push. Launchers claim it.
3. **Never** duplicate files across repos.
4. **Never** rsync code between hosts. `git pull` is the only sync path.
5. Legacy runs (status=done, owner=legacy-*) are historical. Don't re-run them.
6. If a run crashes: `python orch.py fail <id>`. To requeue after fixing: `python orch.py release <id>`.

## P0 outstanding (user-driven)

- [ ] Create GitHub private repo + `git push -u origin main`.
- [ ] scp 908-tok `gemma_stats_{L0,L24,L54}.pt` from GH200 to local `data/`. Commit. (Replaces 287-tok `gemma_stats.pt`.)
- [ ] `ssh ubuntu@192.222.53.218 ps -ef | grep train.py` → seed manifest entries for in-flight H100 runs (`status: running`, `owner: legacy-primary`).
- [ ] Same for GH200.
- [ ] Queue next experiments (post-legacy). Candidates: A4_copy_s42_L54stats (re-test with correct stats), A3_copy_s42_L0stats, frozen-read-head ablation of A5, A1 architecture variant.

## P1 outstanding

- [ ] Patch `src/train.py` to accept `--exp-id` and `--out` args if not already (launcher passes them). Current code: check.
- [ ] Smoke-test `orch.py claim` locally (dry-run with fake queued entry).
- [ ] First real launcher cycle on GH200 once P0 ssh steps done.
