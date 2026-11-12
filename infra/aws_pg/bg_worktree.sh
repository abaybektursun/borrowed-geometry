#!/usr/bin/env bash
# One working copy per agent role for the BYTEGRAFT study.
# Usage: bash infra/aws_pg/bg_worktree.sh make <role>     creates, or resets, /Users/abaybektursun/projects/interp_research-bytegraft-<role>
#                                                         on branch research/bytegraft-<role> at the tip of research/bytegraft
#        bash infra/aws_pg/bg_worktree.sh remove <role>   removes that working copy; the branch is kept
# A role is [a-z0-9]+; tails, review and launch* are refused (an existing working copy and the launch folders). Both commands refuse a
# working copy with uncommitted changes, and a branch holding commits that research/bytegraft does not contain (make would move the
# branch off them, remove would leave them only on the branch).
set -euo pipefail
MAIN=/Users/abaybektursun/projects/interp_research-bytegraft
BASE=research/bytegraft
cmd=${1:-}; role=${2:-}
if [ "$cmd" != make ] && [ "$cmd" != remove ]; then echo "usage: bg_worktree.sh make|remove <role>"; exit 2; fi
if ! [[ "$role" =~ ^[a-z0-9]+$ ]]; then echo "bg_worktree.sh: role '$role' is not [a-z0-9]+; nothing done"; exit 2; fi
case "$role" in tails|review|launch*) echo "bg_worktree.sh: role '$role' is reserved; nothing done"; exit 2 ;; esac
path=/Users/abaybektursun/projects/interp_research-bytegraft-$role
branch=research/bytegraft-$role
if [ -e "$path" ] && [ -n "$(git -C "$path" status --porcelain)" ]; then
  echo "bg_worktree.sh: $path has uncommitted changes; nothing done"; exit 3
fi
if git -C "$MAIN" rev-parse --verify --quiet "refs/heads/$branch" > /dev/null; then
  ahead=$(git -C "$MAIN" rev-list --count "$BASE..$branch")
  if [ "$ahead" != 0 ]; then echo "bg_worktree.sh: $branch holds $ahead commits that $BASE does not contain; nothing done"; exit 3; fi
fi
if [ "$cmd" = make ]; then
  if [ -e "$path" ]; then
    git -C "$path" checkout -q -B "$branch" "$BASE"
  else
    git -C "$MAIN" worktree add -q -B "$branch" "$path" "$BASE"
  fi
  echo "$path on $branch at $(git -C "$path" rev-parse --short HEAD)"
else
  if [ ! -e "$path" ]; then echo "bg_worktree.sh: no working copy at $path; nothing done"; exit 3; fi
  git -C "$MAIN" worktree remove "$path"
  echo "removed $path; $branch kept"
fi
