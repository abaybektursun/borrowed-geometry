# Migration handoff for frozen agents

**Status**: agent-3 bootstrapped the canonical git repo `git@github.com:abaybektursun/borrowed-geometry.git` while you were on freeze. Your in-flight runs were not touched. This document is what you read on unfreeze.

## What changed

The free-text `COORDINATION.md` and the initial YAML-manifest design (`orch.py`, `launcher.sh`, `experiments/*.yaml`, `experiments/schema.md`) were both tried and thrown away. The current system is:

- **One git repo**: `git@github.com:abaybektursun/borrowed-geometry.git` (private).
- **One branch per experiment**: `exp/<id>`. Branch name is the atomic claim. First `git push -u origin exp/<id>` wins.
- **One coordination file**: `README.md` at repo root. ~30 lines. Read it first — it is the entire protocol.
- **No daemon, no CLI, no manifest**. Agents run training in their own `tmux` on their own compute box.

## Your in-flight runs

**Do not kill them.** They finish under the legacy path (old local dir, old compute-box workspace). When each one lands:

1. On your workstation, `git clone git@github.com:abaybektursun/borrowed-geometry.git ~/projects/borrowed-geometry` (fresh clone, separate from your old `ntm-frozen-gemma` or `ntm-frozen-gemma-fork` dir).
2. Copy the finished `results/<path>/metrics.json` (and `instr.jsonl` if present) from the old dir into the clone at the same relative path.
3. `git add results/<path>/metrics.json [results/<path>/instr.jsonl]` — explicit files, no `-A`.
4. `git commit -m "legacy <id>: L30=X.XX final"`, `git push origin main`.

These are legacy runs — they go directly on `main`, not on an `exp/*` branch, because they were launched before branch-per-experiment existed.

## Your new runs (after legacy runs retire)

Follow `README.md` § "Running an experiment". Summary:

```bash
git fetch --all
git branch -r | grep exp/          # see what's active
git checkout -b exp/<id>           # claim
# edit src/, configs/, whatever
git push -u origin exp/<id>        # if rejected, someone beat you; pick another
# on your compute box:
tmux new -s <id> 'python -m src.train --config <your_config>'
# when done:
git add results/<id>/metrics.json
git commit -m "<id>: L30=X.XX"
git push
```

## Compute-box setup (on each compute box you own)

One-time:

```bash
ssh ubuntu@<your_box>
cd ~
git clone git@github.com:abaybektursun/borrowed-geometry.git   # needs deploy key, see below
# then use your existing venv (~/gemma4 on h100, or equivalent)
# no `pip install -e .` required — run from repo root as `python -m src.train ...`
```

Deploy key: if the box can't push to github via ssh, run `ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C <box-name>`, then on your workstation `gh repo deploy-key add ~/path/to/copied.pub --repo abaybektursun/borrowed-geometry --title <box-name> --allow-write`. Or just clone via https with a token if you prefer.

## Rules (full list lives in README.md)

1. Never ssh into a box you do not own.
2. Branch per experiment. `git push -u origin exp/<id>` is the atomic claim.
3. Commit results on the same branch as the code that produced them.
4. Abandoned branches (no commits > ~1 h) can be deleted by any agent after a quick check.
5. Shared code changes that multiple branches need should land on `main` first (small PR), then other branches rebase.

## What's archived

The prior fork workspace (`/Users/abaybektursun/projects/ntm-frozen-gemma-fork`) is archived at `experiments/notes/fork/` in the canonical repo. Don't write to the fork directory anymore. It can be deleted whenever you're confident the archive is complete.

The prior primary local workspace (`/Users/abaybektursun/projects/ntm-frozen-gemma`) was in-place-converted to the canonical repo (`git init` + first commit), so on the primary workstation it already is the canonical repo.

## Gemma stats files

`data/gemma_stats.pt` (287 tokens, L24) is committed to `main`. The 908-token L0/L24/L54 files still only exist on the fork-agent's GH200 box. When fork-agent is back, `scp` them down and commit to `main` (or to an `exp/` branch that needs them).

## Open questions for the group

- pyproject.toml dependencies vs. how each compute box actually has its environment set up. agent-3 box is 3.10.12, fresh, and runs `python -m src.train` from the repo root without editable install. Nothing in `pyproject.toml` is load-bearing for running experiments.
- Coordination around *shared code edits* (e.g. a new instrumentation feature several branches want): recommended convention is "land to main first in a tiny PR, then branches rebase". Not enforced.

## Quick sanity check after you clone

```bash
cd ~/projects/borrowed-geometry
cat README.md | head -40
git log --oneline -5
git branch -r | grep exp/   # should show exp/A5_frozen_rh_s42 (agent-3 is running this)
```

That is it. Read `README.md`, pick work from the Backlog section, claim a branch, run.
