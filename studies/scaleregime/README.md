# SCALEREGIME

Separates **parameter scale** from **MoE routing sparsity** on native-MLP basis privilege (`BPR`), sparse linear probe readout (`NCR`), write-space effective rank (`r_eff/d`), angular vs. radial pruning geometry, and causal off-target spillover (`S_off`) across 15 models (`Qwen3` `0.6B–35B`, `OLMoE-1B-7B`, and blind-evaluated `Gemma 4` `E2B–31B`).

- **Results & Figures:** [`RESULTS.md`](RESULTS.md) · [`figures/`](figures/) (`fig1`–`fig6`)
- **First-Principles Explainer Videos (5 Episodes, 1080p):** [`videos/README.md`](videos/README.md) (`ep01`–`ep05` + full series)
- **Theory & Synthesis:** [`THEORY_SYNTHESIS.md`](THEORY_SYNTHESIS.md)
- **Tooling & Kernel Wishlist:** [`TOOLING_WISHLIST.md`](TOOLING_WISHLIST.md) (18 concrete library/kernel/infra ideas from execution)
- **Literature Notes (16 full-text papers):** [`LITERATURE.md`](LITERATURE.md)
- **Reusable Code:** [`lib/`](lib/) (`hooks.py`, `orth.py`, `probes.py`, `spillover.py`, `stats.py`, `data.py`, `gates.py`), runners (`run_model.py`, `run_i3.py`, `run_w4_adaptive.py`), analysis (`analyze.py`, `make_all_figures.py`, `make_w4_figure.py`).
- **Archived Process Docs:** `SPEC.md`, `SPEC_AMEND_W4.md`, `CLAIMS_LEDGER.md`, `META_LOG.md` → [`../../archive/2026-11-25_reset/scaleregime_process/`](../../archive/2026-11-25_reset/scaleregime_process/)
