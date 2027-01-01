# Agent & Server Repository Sync Runbook

Operational guide for all local worktrees, autonomous agents, and remote servers (`halo-cloud`, GPU VMs, auxiliary clones) working on `abaybektursun/interp-research`.

Every agent can execute the applicable procedure below locally without human intervention.

---

## What Changed (2026-12-31)

1. **Repository renamed on GitHub:**
   - Old: `abaybektursun/borrowed-geometry`
   - New: `abaybektursun/interp-research` (`git@github.com:abaybektursun/interp-research.git`)
   - GitHub currently redirects the old URL, but every clone should update its `origin` URL so future repo operations never break.
2. **Stale remote branches removed:**
   - Deleted on `origin`: `clean-neurons`, `depthanchor`, `postcheck`, `gh-pages`.
   - Only `main` remains on `origin`. GitHub Pages has been disabled.
3. **Public-repo cleanup committed on `origin/main` (normal fast-forward, no history rewrite yet):**
   - Removed private/non-research files (application drafts, archived agent memory, credit/billing logs, personal notes).
   - Sanitized `studies/cellgemma_workspace/personal_profile.py`: `DEFAULT_FITNESS_REPO` now reads from `CW1_PROFILE_DIR` (defaults to an unconfigured non-existent path instead of a hardcoded local path), and `run_stage2_jdecode_bio.py` falls back to empty profile metadata when unset. All `TAHOE_VERIFIED_DRUGS`, `MODE_A_PARSE_LIGANDS`, `IN_DOMAIN_SMALL_MOLECULES`, `ZEROSHOT_SMILES_CANDIDATES`, and `OOD_PEPTIDE_ALIASES` imports remain intact.

---

## Procedure A — Run Now on Every Local Worktree & Server

Execute this once in each checkout (`interp_research`, `../interp_research-*`, `halo-cloud`, cloud boxes). It is non-destructive and safe with uncommitted work.

### 1. Update `origin` remote URL and prune deleted branches

```bash
CURRENT_URL=$(git remote get-url origin)
case "$CURRENT_URL" in
  *borrowed-geometry*)
    NEW_URL="${CURRENT_URL/borrowed-geometry/interp-research}"
    git remote set-url origin "$NEW_URL"
    echo "Updated origin: $CURRENT_URL -> $NEW_URL"
    ;;
  *)
    echo "origin already up to date: $CURRENT_URL"
    ;;
esac

git fetch origin --prune
```

### 2. Sync your branch cleanly

- **If you are on `main` with a clean working tree (no unpushed commits):**
  ```bash
  git pull --ff-only origin main
  ```

- **If you are on `main` with local commits or dirty files in unrelated paths:**
  ```bash
  # Check for file overlap before merging
  git diff --name-only
  git diff --name-only HEAD..origin/main

  # Merge fast-forward / ort without touching unrelated dirty files
  git merge --no-edit origin/main
  ```
  *(If a dirty file overlaps, commit your explicit target files first or `git stash push -m "pre-sync" -- <overlapping-files>`, merge `origin/main`, then `git stash pop`.)*

- **If you are on a feature/subagent branch or isolated worktree:**
  ```bash
  # Rebase or merge origin/main into your branch only when ready
  git merge --no-edit origin/main
  ```

- **If you have local copies of deleted remote branches (`clean-neurons`, `depthanchor`, `postcheck`, `gh-pages`):**
  - Do **not** re-push them to `origin`.

### 3. Verify local state

```bash
git remote -v
git branch -r          # should show only origin/main (and origin/HEAD)
git status -s
```

---

## Procedure B — If a Coordinated History Rewrite (`git-filter-repo`) Is Announced Later

If the coordinator announces a history rewrite / force-push on `origin/main`, **every clone, worktree, and server must run this procedure before its next `git push`**.

> **CRITICAL RULE:** After a history rewrite, **NEVER run `git merge origin/main` or `git pull` (merge mode)** from a pre-rewrite checkout, and **NEVER force-push an un-reset branch**. Merging old pre-rewrite commits back into rewritten `origin/main` silently re-uploads every purged commit and file back to GitHub.

### 1. Back up any unpushed local commits as patches (before resetting)

```bash
# Find your unpushed commits relative to your OLD pre-rewrite base
OLD_BASE=$(git rev-parse origin/main)
N_LOCAL=$(git rev-list --count "${OLD_BASE}..HEAD")
echo "Unpushed local commits: $N_LOCAL"

if [ "$N_LOCAL" -gt 0 ]; then
  PATCH_DIR="/tmp/repo_sync_patches_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$PATCH_DIR"
  git format-patch -o "$PATCH_DIR" "${OLD_BASE}..HEAD"
  echo "Saved $N_LOCAL patch(es) to $PATCH_DIR"
fi
```

*(If you also have uncommitted tracked edits, save a diff backup or stash them: `git stash push -u -m "pre-rewrite-backup"`.)*

### 2. Fetch rewritten history and hard-reset your base branch

```bash
git fetch origin --prune --tags --force

# If on main:
git reset --hard origin/main

# If on a feature branch:
# git checkout -B "$(git branch --show-current)" origin/main
```

### 3. Re-apply ONLY your own saved patches (if any)

```bash
# Only if PATCH_DIR was created in step 1:
git am "$PATCH_DIR"/*.patch
```

*(Restore stashed edits if applicable: `git stash pop`.)*

### 4. Mandatory pre-push safety gate (must pass before `git push`)

```bash
# 1. origin/main must be an ancestor of HEAD
git merge-base --is-ancestor origin/main HEAD

# 2. Only your new commits should be ahead of origin/main (never dozens/hundreds of old commits)
git log --oneline origin/main..HEAD

# 3. Inspect exact changed files before pushing
git diff --stat origin/main..HEAD
```

If `git log --oneline origin/main..HEAD` shows commits you did **not** author after the rewrite, **STOP** — do not push; re-run steps 2–3 cleanly.

---

## Procedure C — If Repository Visibility Changes to Private

If `abaybektursun/interp-research` is flipped to private:

1. Test auth on each server:
   ```bash
   git ls-remote origin HEAD
   ```
2. If the server uses an unauthenticated `https://github.com/abaybektursun/interp-research.git` URL and fails, switch to SSH (if the machine has a GitHub SSH key) or configure `gh auth setup-git`:
   ```bash
   git remote set-url origin git@github.com:abaybektursun/interp-research.git
   git ls-remote origin HEAD
   ```

---

## Public-Repo Commit Hygiene (Standing Rules for All Agents)

This repository is public unless explicitly told otherwise. Before every commit and push:

1. **Stage explicitly by filename** (`git add <file1> <file2>`) — never `git add -A` or `git add .`.
2. **Never commit personal, medical, billing, or private operational data**, including:
   - Personal health records, labs, genotypes, or hardcoded links to private sibling repos (use env vars such as `CW1_PROFILE_DIR` instead).
   - Billing logs, API credit balances, Console organization IDs, third-party account names, or keys/tokens.
   - Personal agent memory dumps, session crash handoffs, or external application drafts.
   - Raw multi-MB `results/` dumps or local scratch paths (`/Users/...`).
3. **Never re-create deleted private directories or re-push pruned legacy branches** (`clean-neurons`, `depthanchor`, `postcheck`, `gh-pages`).
4. **Verify your staged diff before committing:**
   ```bash
   git diff --cached --stat
   ```
