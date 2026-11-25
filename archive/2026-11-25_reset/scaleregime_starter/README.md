# SCALEREGIME

Separates **parameter scale** from **MoE routing sparsity** on native-MLP functional sparsity, privileged-basis strength (`BPR`), probe/steering capture (`NCR`), and off-target causal isolation (`S_off`) across `Qwen3` (`0.6B–35B`, dense + MoE) with a blind cross-family prediction and within-layer dense-vs-MoE natural experiment on `Gemma 4`.

- **Status:** Draft spec created 2026-11-24; not yet frozen or launched.
- **Spec:** [`SPEC.md`](SPEC.md)
- **Claims ledger:** [`CLAIMS_LEDGER.md`](CLAIMS_LEDGER.md)
- **Execution plan:** Cut worktree `../interp_research-scaleregime` (branch `research/scaleregime`, merging `infra/colab` for `cb`), complete Wave -1 (full-text reads + `dryrun.py`), then run Wave 0 preflight on Colab Ultra `G4` (96GB) and `L4`.
