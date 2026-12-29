# Clean Neuron Evolution (`studies/clean_neuron_evolution`)

A pre-registered, multi-model causal study testing the **Clean Neuron / Recursive Generalization** hypothesis (Cammarata / Goodfire, Oct 15, 2026; Tigges et al., Nov 10, 2026; Lang Gao et al., Oct 28, 2026) across LLM pretraining checkpoints.

## Core Scientific Question
When an MLP neuron activates on multiple seemingly distinct concepts at the end of pretraining, which mechanism produced it?
1. **`H_SP` (Arbitrary Superposition):** Independent, orthogonal concepts packed together via capacity pressure.
2. **`H_RG` (Recursive Generalization):** Historical branching from an ancestral root job $O^*$ via active neuron-specific weight chase ($\Delta w_j$) and asymmetric lineage primacy.
3. **`H_GEO` (Shared Upstream / Distributional Geometry):** Stable probe sitting on an evolving, corpus-structured upstream manifold; new modes arrive via passive upstream drift ($\Delta h$) with no older-cluster primacy and no basis privilege beyond random directions.
4. **`H_GEO + H_SP` (Tiered Hybrid):** Top-tail activations ($> q_{99.9}$) exhibit `H_GEO`, while active mid/low-tier activations (carrying the bulk of LM-loss / scaling-law compute value) decay toward distributed `H_SP`.

## Scope Boundary
- **In scope:** Pretraining neuron evolution across **4 open-checkpoint models** (`Pythia-160M`, `Pythia-6.9B`, `OLMo-2-1124-7B`, `OLMo-3-1025-7B`) spanning scale (`160M → 6.9B`) and architecture/recipe (`GPT-NeoX` Pre-LN GELU on The Pile vs. `OLMo` Post-Norm SwiGLU on Dolma).
- **Explicitly out of scope (separate paper):** Post-training RLVR diffuse acquisition (`N13` SVD rank-$r$ transplant on `OLMo-3.1-7B-RL-Zero-Math`).

## Workspace Layout
```text
studies/clean_neuron_evolution/
├── README.md              # Overview, scope, asset pointers
├── THEORY_SYNTHESIS.md    # Living v1.0+ theory, 3x8 prediction matrix, 4-tier epistemic registry
├── SPEC_V2.md             # Frozen pre-registration: equations, 10 confound defenses, go/no-go gates
├── lib/                   # Shared fp32 adapter, Shapley/SwiGLU decomposition, Ward geometry, stats
├── experiments/           # Resumable stage runners (Exp 1..4)
├── tests/                 # CPU algebraic & synthetic parity tests
├── results/               # Small summary JSONs & Markdown tables ONLY (never commit >5 MB NPZs)
└── figures/               # Publication plots (.png + .pdf)
```

## Existing Verified Assets (Read-Only)
- **Prior OLMo-3-7B exploratory/dev bank (local):** `/Users/abaybektursun/projects/interp_research_banks/neurons/` (`w3/grid`, `next/recount2/arrays.npz`)
- **Prior archived studies:** `archive/2026-11-25_reset/studies/{already-clean,reuse,instruments,next}/`
- **S3 bucket:** `s3://pg-lineage-769063704696/` (`results/neurons/w3/grid/`, `results/instruments/e6b/1/out/harvest/` for `OLMo-2-1124-7B`)
- **New heavy outputs:** `/Users/abaybektursun/projects/interp_research_banks/clean_neuron_evolution/` and `s3://pg-lineage-769063704696/results/clean_neuron_evolution/`
