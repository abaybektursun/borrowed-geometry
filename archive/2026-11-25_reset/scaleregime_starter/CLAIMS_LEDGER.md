# SCALEREGIME — Claims Ledger

One line per claim that any conclusion of `studies/scaleregime/` depends on. Updated the same day any artifact contradicts a claim (`CLAUDE.md` Provenance #2).

Status tags: `PROPOSED` | `VERIFIED` | `REFUTED` | `NOT_SEPARATED` | `VOID` | `WITHDRAWN` | `UNREAD_FULLTEXT`

| ID | Claim | Status | Deciding artifact / check |
|---|---|---|---|
| **SR-LIT-1** | Goodfire (*Neurons as an Interpretable Basis*, Nov 2026) tested `Qwen3.6-35B-A3B` top-320 routed masking (`92.2%` ablated, `1.886 -> 1.940`, `+0.054` nats) without a dense scale ladder or orthogonal basis-rotation control. | `UNREAD_FULLTEXT` | Web summary checked 2026-11-24; full-text read required in Wave -1 before `scaleregime-freeze-1`. |
| **SR-LIT-2** | Chaudhari et al. (`arXiv:2510.23671`, Oct 2025) evaluated MoE superposition only on toy synthetic autoencoders (`n=100, m=10, E=10`) with no pretrained LLMs. | `UNREAD_FULLTEXT` | Web summary checked 2026-11-24; full-text read required in Wave -1 before `scaleregime-freeze-1`. |
| **SR-LIT-3** | Anthropic (*Returning to the Neuron Basis*, Nov 2026) evaluated dense output-contribution polysemanticity without a dense-vs-MoE scale ladder or rotated-basis top-$k$ sparsity test. | `UNREAD_FULLTEXT` | Web summary checked 2026-11-24; full-text read required in Wave -1 before `scaleregime-freeze-1`. |
| **SR-CFG-1** | `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-30B-A3B` match exactly on `hidden_size=2048` and active MLP neurons per token (`6,144`), and all 14 roster models are ungated (`gated=False`) on Hugging Face. | `VERIFIED` | Live HF API & `config.json` fetch on 2026-11-24 (recorded in `SPEC.md` §3.1). |
| **SR-C0** | Preflight reproduces Goodfire's `Qwen3.6-35B-A3B` top-320 dynamic masking relative loss increase inside `[0.015, 0.060]` with `G_IDENT` and `G_ORTHO` passing. | `PROPOSED` | Pending Wave 0 (`results/w0/.../verdict.json`). |
| **SR-C1** | Native-neuron functional sparsity exceeds random orthogonal basis masking (`BPR(0.90) > 1.50`) and native top-16 probe beats rotated top-16 (`ΔAUROC > +0.05`), refuting `H_ROTINV`. | `PROPOSED` | Pending Wave 0/1 (`results/w1/.../verdict.json`). |
| **SR-C2** | `Qwen3-30B-A3B` vs dense ladder (`0.6B–32B`) separates `H_ROUTING` (MoE routing jump) from `H_SCALE` (smooth total-parameter scaling). | `PROPOSED` | Pending Wave 1 (`results/w1/.../verdict.json`). |
| **SR-C3** | Within `google/gemma-4-26B-A4B-it`, the parallel MoE branch exhibits higher basis privilege / lower normalized masked loss than the co-located dense MLP branch on identical tokens. | `PROPOSED` | Pending Wave 3 sealed unblind (`results/w3/.../verdict.json`). |
| **SR-C4** | Parametric scaling law fitted strictly on `Qwen3` predicts held-out `Gemma 4` (`E2B, E4B-it, 26B-A4B-it, 31B-it`) out-of-sample (`R^2 > 0.75`, Spearman `ρ = 1.0`). | `PROPOSED` | Pending Wave 3 sealed unblind (`results/w3/.../verdict.json`). |
| **SR-C5** | Off-target causal spillover (`S_off`) and effective write rank (`r_eff/d`) co-vary with or decouple from static magnitude sparsity across dense vs MoE models (bridge to modular computation reuse). | `PROPOSED` | Pending Wave 2/3 (`results/w2/`, `results/w3/`). |
