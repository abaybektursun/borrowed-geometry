#!/bin/sh
# Pre-commit hook: run tools/check_results.py on every staged RESULTS file.
# Not installed by default. To install: cp tools/pre-commit_check_results.sh .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
# (in a linked worktree the hooks folder is the main repository's; `git rev-parse --git-common-dir` prints it).
# It checks the working-tree copy of each staged RESULTS file, so stage the file as it is on disk.
set -e
top=$(git rev-parse --show-toplevel)
files=$(git diff --cached --name-only --diff-filter=ACMR | grep -E '(^|/)RESULTS\.md$' || true)
[ -z "$files" ] && exit 0
cd "$top"
# shellcheck disable=SC2086
exec python3 -I tools/check_results.py $files
