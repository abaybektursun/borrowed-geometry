# interp_research

Mechanistic interpretability & representation-geometry research on open language models.

- **Agent guide:** [`AGENTS.md`](AGENTS.md) *(ignore legacy `CLAUDE.md`)*

## Studies

- **SCALEREGIME** ([`studies/scaleregime/`](studies/scaleregime/)) — Separates parameter scale from MoE routing across 15 models (`Qwen3` `0.6B–35B`, `OLMoE-1B-7B`, blind-evaluated `Gemma 4` `E2B–31B`) on basis privilege, linear probe readout, write-space effective rank, angular vs. radial pruning geometry, and causal off-target spillover.
  - Start here: [`RESULTS.md`](studies/scaleregime/RESULTS.md) · [`THEORY_SYNTHESIS.md`](studies/scaleregime/THEORY_SYNTHESIS.md) · [`TOOLING_WISHLIST.md`](studies/scaleregime/TOOLING_WISHLIST.md) · [`figures/`](studies/scaleregime/figures/)

## Infrastructure

- **Colab Ultra (free CU credits, priority #1):** [`infra/colab/`](infra/colab/) (`./infra/colab/cb session up|exec|ssh|stop|audit`)
- **AWS ephemeral GPUs:** [`infra/aws_pg/`](infra/aws_pg/) (`./infra/aws_pg/pg`, profile `fuelos`, `us-east-1`, bucket `s3://pg-lineage-769063704696/`)
- **Reusable core utilities:** [`infra/pg/`](infra/pg/) and [`studies/scaleregime/lib/`](studies/scaleregime/lib/)

## Archive

- [`archive/2026-11-25_reset/`](archive/2026-11-25_reset/) — Pre-reset legacy studies, `meta/META.md`, `meta/FAILURES.md`, legacy `README_legacy.md`, and `SCALEREGIME` process boilerplate (`SPEC.md`, `CLAIMS_LEDGER.md`, `META_LOG.md`).
- [`archive/2026-09-04/`](archive/2026-09-04/) & [`archive/borrowed-geometry/`](archive/borrowed-geometry/) — Earlier archived projects.
