# AGENTS.md

Follow this file only. Ignore `CLAUDE.md` and everything under `archive/` unless explicitly asked.

## Operating Style
- Think from first principles, move fast, parallelize aggressively with subagents, and follow surprising empirical signals.
- Keep a live theory/mechanism thread alongside experiments: generate bold hypotheses and kill them ruthlessly with clean tests.
- Write naturally and clearly—no bureaucratic templates, compliance rituals, or boilerplate ledgers.
- Follow and continuously update the live multi-agent & audit harness in [`meta/HARNESS.md`](meta/HARNESS.md) and [`meta/LESSONS.md`](meta/LESSONS.md): pair Neon builders/theorists with scoped Claude Code bug/confound auditors under the **Verify-Don't-Veto** rule (never give Claude Code unilateral kill authority or let pessimism/scoop-stretching stall direction; verify every line-level claim at the metal).
- Track all open/unmerged upstream open-source contributions in [`/Users/abaybektursun/projects/field-contrib/ACTIVE_CONTRIBUTIONS.md`](/Users/abaybektursun/projects/field-contrib/ACTIVE_CONTRIBUTIONS.md): keep unmerged PRs and their follow-ups live in our thread until merged or explicitly closed.

## Compute & Hardware
- **Laptop = control plane only.** Never download model weights/datasets or run heavy model passes locally.
- **GPU priority:**
  1. **Colab Ultra (free CU credits):** `./infra/colab/cb` — prefer warm sessions (`cb session up` → `cb session exec --file` → `cb session ssh` → `cb session stop` / `cb audit`); avoid blocking `cb run --timeout 0.0`.
  2. **Vast.ai:** `vastai` CLI when Colab tiers (`G4`/`A100`) are unavailable.
  3. **AWS:** `./infra/aws_pg/pg` (`--profile fuelos --region us-east-1`, S3 bucket `s3://pg-lineage-769063704696/`).
- **Zero-leak teardown:** Always destroy cloud GPUs immediately after pulling/syncing results and verify `0` running instances (`vastai show instances` and `./infra/colab/cb audit`).

## Engineering & Scientific Hygiene
- **Verify at the metal:** Always inspect raw saved outputs/samples and visually open generated plots—most "surprising" ML results have a simple cause visible in raw outputs.
- **Precision & controls:** Run residual-stream / hook / loss math in `fp32`; test effects against strong matched baselines/nulls; check full text of close papers before claiming novelty; fail loudly (never hide errors or silently drop failed runs).
- **Clean git:** Use isolated worktrees (`../interp_research-<name>`) when multiple agents write in parallel; commit files explicitly by name (never `git add -A`, never commit raw multi-MB `results/`).
