# REALIZEDNULL — does a null matched on the realized query perturbation price the GUTENBERG band?

GB-1 found the 32-dim consensus band in PaliGemma's q_proj input 23× costlier to delete than a Haar subspace and 2.9× cheaper than an energy-matched twin.
This study tests one mechanism for that flip: deletion cost tracks E‖W_q P h‖², not E‖P h‖². It adds a twin matched on that realized perturbation, and mean-ablated rows.
Outcomes: `CONTROL-RULE` (a methods note), `BEYOND-*` (a finding about the band), `H0-*` (a zero-ablation or window artifact; nothing published).
Status: **DRAFT pre-registration, not frozen.** The user freezes it with a commit and the tag `realizednull-freeze-v1.0`. No code, no run yet.
Spec: [`SPEC.md`](SPEC.md). GPU and price report used for §12: [`gpu_selection_2026-11-01.md`](gpu_selection_2026-11-01.md) (copied unchanged).
Session 1: PaliGemma on AWS `g6.xlarge`, 2 runs, ~2.05 GPU-h planned (40 draws per confirmatory twin family). Session 2 (Qwen2.5-14B on vast.ai) runs only after a publishable session-1 verdict, and needs one IAM decision from the user.
Origin: the salvage review, [`../../research-evaluation-fable/salvage_2026-11-01/README.md`](../../research-evaluation-fable/salvage_2026-11-01/README.md) §2, and its adversarial pass [`round2_adversarial.md`](../../research-evaluation-fable/salvage_2026-11-01/round2_adversarial.md) Target 1. Banked inputs: `studies/lineage/paligemma1-pi0/research/gutenberg_gb1_verdict.json` and siblings (spec §0.2).
Live files (`JOURNAL.md`, `HANDOFF.md`, `CLAIMS.md`, `results/`, `RESULT.md`) are created by the executor in the worktree `../interp_research-realizednull`.
