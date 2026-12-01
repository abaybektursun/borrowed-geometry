# Meta-Level Research Harness (`meta/HARNESS.md`)

A lean, living operating system for high-velocity, high-rigor parallel agent research in `interp_research`. Updated continuously as we discover faster workflows, catch subtle bugs, or upgrade compute/code tooling.

---

## 1. Multi-Agent Division of Labor (Parallel by Default)

We run **as many independent agents in parallel as the task supports**, assigning each model family strictly to its comparative advantage:

| Role | Engine | Owns | Hard Boundaries |
|---|---|---|---|
| **Coordinator & Synthesis** | **Gemini 4 Neon** | Research direction, bold hypotheses, experimental design, parallel orchestration, metal-verification of all claims, go/no-go calls | Never trusts any subagent or auditor without verifying code/data at the metal |
| **Theory Construction, Validation & Mathematical Verification** | **Gemini 4 Carbon (High)** (`PROMPT=$(cat <<'EOF' ... EOF); agy --model gemini-4-carbon-high --mode plan --dangerously-skip-permissions -p "$PROMPT"`) | First-principles formal theory derivation, exact equation checking, hypothesis-registry validation/falsification against raw artifacts, killer-diagnostic design, blind quantitative predictions | Operates strictly in grounded read-only verification mode (`--mode plan`, single-quoted heredoc so zsh never expands backticks) over raw JSONs/NPZs/specs; every theoretical claim must cite exact artifact numbers and produce falsifiable bounds |
| **Parallel Builders, Theorists & Literature Cartographers** | **Neon Subagents** (`invoke_subagent`, `Model: inherit`) | Full-text literature audits, mathematical derivation, module implementation, CPU synthetic tests, GPU run orchestration, plotting & synthesis | Use isolated git worktrees (`../interp_research-<name>`) if multiple agents write concurrently |
| **Scoped Dry Raw-Data & Bug Auditor** | **Claude Code** (`claude -p --allowedTools "Read,Glob,Grep,Bash" -- "<prompt>"`) | Dry, exact raw-data verification: JSON/NPZ/sample parity tables, 200-seed CV distributions, synthetic numerical sims, line-by-line hit audits, `file:line` code bugs, tensor-shape/dtype/`fp32`/algebraic checks | **Strict Dry Raw-Data + Verify-Don't-Veto:** ZERO unilateral kill/veto authority; **NEVER rely on Claude's interpretations, decisions, pessimism, or takeaways** — instruct it dryly to return pure tables, numbers, and `file:line` facts only |
| **Independent Tie-Breaker** *(optional)* | **OpenAI Codex** (`codex`) | Third-family cross-check on high-stakes statistical verdicts or final paper claims | Invoked selectively on decisive results |

### Working Effectively With Claude Code (Dry Raw-Data & Anti-Pessimism Protocol)
Claude agents are elite at catching subtle implementation bugs, algebraic confounds (e.g., `svd_within`'s `k_keep / r` confound in `studies/scaleregime/lib/hooks.py`), and doing exhaustive mechanical parity audits across thousands of saved rows, **but** on frontier AI research they exhibit documented epistemic pessimism, rigidity, conservative framing, and scoop-stretching (`studies/claude-audit/MASTER_AUDIT_REPORT.md`). Therefore:
1. **Be very dry and surgical in every prompt:** Give exact file paths, exact columns/tables/scripts to run, and exact numerical outputs required. State explicitly: *"Return raw numbers, exact parity tables, and `file:line` discrepancies ONLY. No opinions, no interpretations, no strategic recommendations, no high-level takeaways."*
2. **Never rely on Claude's interpretations, verdicts, or decisions:** Consume ONLY Claude's raw numerical tables, synthetic check outputs, and verified `file:line` catches. Neon + Gemini 4 Carbon (High) own 100% of theoretical interpretation, statistical synthesis, and research direction.
3. **Verify at the metal:** Neon immediately inspects every cited line, raw sample, or numerical discrepancy. Real bugs and data anomalies get fixed immediately; any unrequested pessimistic framing or stretched scoop claim is discarded on sight.
4. **Always run asynchronously in background:** Never stall Neon builders or Carbon theorists waiting on Claude audits; fan out 2–3 parallel dry Claude audit workers (e.g., Phase 0/1 parity, Phase 2 parity, sample/grader audit) alongside live work.

---

## 2. Continuous Check / Audit / Review Pipeline (Fast Gates)

Every experiment passes concrete, zero-bureaucracy gates before scaling compute:

1. **Gate 1 — Pre-Flight Math & Full-Text Scoop Gate** *(before writing GPU code)*
   - Neon `research` verifies full text of closest papers (exact methods, gaps, datasets — never abstracts).
   - Scoped Claude Code pre-flight auditor flags exact tokenizer, norm, matrix-shape, and leakage traps.
   - Pre-registered spec freezes exact pairs, splits, matched controls, and kill/win criteria.
2. **Gate 2 — Local CPU Synthetic-Tensor & Parallel Code Audit Gate** *(before provisioning GPU)*
   - Fast CPU unit tests verify: `fp32` orthogonality (`<1e-5`), exact planted-rotation recovery (`donor → Q·donor`), strict subject-disjoint splits, matched parameter/energy/rank-share invariants, and strict `\n`-only JSONL serialization.
   - Parallel Claude Code diff/code review audits every hook, mask, Procrustes map, and grading function line-by-line; Neon verifies and patches every confirmed bug.
3. **Gate 2.5 — Live-Container Preflight Gate (`infra/preflight_gpu.py`)** *(immediately after VM boot, BEFORE downloading HF weights)*
   - Runs in `< 20s` inside the actual remote Colab/Vast container: verifies `torch`/`transformers` imports (auto-removing broken `torchvision`/`torchaudio` C++ ABI clashes), enforces `OPENBLAS_NUM_THREADS=8` / `OMP_NUM_THREADS=8`, checks free disk (`>= 2.5×` model size) and VRAM, benchmarks HF ingress (`>= 1 Gbps` on Vast; abort slow nodes immediately), and executes `--dryrun-synthetic --device cuda --dtype bfloat16` inside the live container so PyTorch API deltas (e.g., `2.5` vs `2.6+` `randn_like(generator=)`) and `bf16` parity bugs fail in 15s instead of 49 minutes into a run.
4. **Gate 3 — GPU Smoke & Instrument Calibration Gate** *(first ~15–30 min on GPU)*
   - Verify exact `identity` forward parity (hooked vs unhooked), exact `planted-rotation` positive control (recovers known `Q` and hits ceiling; wrong `Q'` collapses), and exact reproduction of ≥1 published anchor number before launching full sweeps.
   - Startup sanity check logs `lm_head`/embedding tying, prompt formatting, and raw baseline NLL/accuracy so `-it` logit-sharpness artifacts never sneak in unnoticed.
5. **Gate 4 — Metal-Check, Sample Inspection & Visual Audit Gate** *(after every GPU wave)*
   - Open raw saved generation/token JSONL samples directly via the study's unified inspector (`report_<study>.py`); never trust aggregate metrics alone.
   - Visually inspect every generated figure.
   - Run a scoped dry Claude Code artifact audit comparing final reported numbers/claims against code and saved JSON metrics.
6. **Gate 5 — Multi-Model Clean-Context Epistemic & Literature Panel** *(before claiming any general "Law"/"Theorem" or writing a paper)*
   - Launch **4 independent clean-context model families in parallel** (zero prior history): **Neon** (exhaustive frontier literature & novelty overlap), **Carbon High** (adversarial mathematical proof & RMT/epistemic stress-test), **Opus 5.5** (dry code/data/statistical confound audit), and **Fable 5.2** (dry disk-provenance traceability & missing-control matrix).
   - Metal-verify every catch across all 4 reports; immediately downgrade any single-pair, post-hoc, unpersisted, or confounded claim before spending more compute or drafting prose.

---

## 3. Infrastructure & Velocity Engineering Rules

Continuously fold tooling wins back into `infra/` and reusable `lib/` modules:
- **STRICTLY Colab Ultra FIRST (`./infra/colab/cb`, free CU credits); Vast.ai ONLY as last-resort fallback (paid cash!):** Always exhaust free Colab Ultra sessions (`G4` RTX PRO 6000 Blackwell 96 GB / `A100` 40–80 GB / `L4`) via `./infra/colab/cb` BEFORE renting paid Vast.ai GPUs (`vastai` costs real money!). Use warm persistent Colab sessions (`cb session up` → compact `tar.xz` upload via `cb session exec --file` → universal keepalive worker → pull lightweight summaries/metrics/samples excluding `*.pt`/multi-GB `.npz` caches via `tar | base64 -w 0` over SSH → `cb session stop` + verify `active_assignments == 0`, `usage_rate == 0.00/hr`, and `live_count == 0` via `cb audit --json` and `vastai show instances`). Only fall back to Vast.ai when Colab has genuinely zero capacity for the required tier (`verified=true inet_down>=2000 disk_space>=180`, PyTorch `>= 2.6`, destroy the instant artifacts land). Always enable `HF_XET_HIGH_PERFORMANCE=1` (preferring Xet over deprecated `HF_HUB_ENABLE_HF_TRANSFER=1`; upgrade conda `brotli/brotlicffi/httpx2` if `Brotli 1.1.0` conflicts), never embed `HF_TOKEN` inside uploaded script text, and prefer bit-exact ungated mirrors (`NousResearch/Meta-Llama-3.1-8B`).
- **Universal on-VM keepalive wrapper (`infra/remote_worker.py`):** Launch every detached Colab/Vast job (including ad-hoc verification runs) through `infra/remote_worker.py`, which touches `/content/.cb_idle_touch` on a 15s background thread and emits structured single-line `progress.json` status—eliminating ad-hoc `nohup` launches and manual 10-min `cb session exec` keepalive polling loops.
- **FP64-rate-aware SVD routing (`resolve_linalg_device`) + `OPENBLAS_NUM_THREADS=8`:** Route `fp64` Procrustes SVDs (`fit_procrustes`, `fit_joint_procrustes`, batched Gram `eigvalsh`) to CUDA ONLY on 1:2 datacenter FP64 GPUs (`A100`, `H100`, `H200`, `B200`, `V100`) and to CPU on 1:64 workstation/inference GPUs (`L4`, `L40`, `RTX PRO 6000 Blackwell`, `T4`, `A10`, Apple MPS)—which runs `7.7×` faster on Colab G4 Blackwell (`2.94s` CPU vs `22.72s` CUDA for a `4096×3584` fp64 SVD)—and always cap `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8` at process entry to avoid 256-vCPU futex thrashing on cloud hosts.
- **Stage-level `--resume` & shared donor screening/activation cache:** Every multi-stage GPU runner must write atomic stage checkpoints (`stage_*.done.json` / `.pt`) so crashes resume without recomputing completed stages, and reuse a shared per-model/layer donor screening + activation cache (`POOL_FIT` + `POOL_TEST` `T0` bitmask and states) across sibling scripts (`EXP-1/2`, `EXP-3/4`, `EXP-5`) instead of re-screening the same donor repeatedly.
- **Fail-fast recipient parity before Donor Pass 1 & depth-scaled `bf16` tolerances:** Run recipient runtime hook/MoE parity gates (`G_MOE_PARITY`, `G_EXP9A_PARITY`, `G_EXP9B_PARITY`) at T+30s *before* spending 10+ minutes on Donor Pass 1 screening; capture parity reference states at matched batch size (`B=2` for `B=2` Hopper `bf16` GEMM parity) and scale end-to-end `bf16` logit tolerances with hooked layer depth (`max(base_tol, per_layer_tol * n_layers)`).
- **Symmetric Verify-Don't-Veto across ALL model families:** Never accept unverified prose numbers from *any* panel auditor (Claude, Argon, Carbon, or Neon subagents); cross-check every numerical citation against a Python-generated disk digest before committing to `THEORY_SYNTHESIS.md`.
- **Frozen schema contract + unified `report_<study>.py` before parallel fan-out:** Before launching parallel builder subagents, freeze a canonical `TypedDict`/dataclass schema (`lib/schema_<study>.py`) and a single zero-KeyError `report_<study>.py` CLI so inspecting any completed run takes one command instead of ad-hoc JSON guessing.
- **Layer-checkpointed prefix caching:** Cache residual streams at the earliest intervention layer once per model/split so multi-arm sweeps (`k`, `native` vs `Q_2Π` vs `SVD` vs controls) skip redundant prefix forward passes (3–10× faster).
- **Scale-normalized parity & matched controls:** Match rank share (`k_keep / r`), parameter count, and write-space energy (`‖W_down δa‖₂`) explicitly; never compare unequal kept-rank fractions across architectures.
- **Strict `fp32`/`fp64` math & `FP32MasterAdamW` + 2-Pass KL Training:** Run all residual-stream hooks, `Q_2Π` transforms, RMSNorm folds, Jacobians, and loss/KL math in `fp32`, and all Procrustes SVDs / Gram eigendecompositions in `fp64`. When fine-tuning or unlearning `bf16` checkpoints, always use `FP32MasterAdamW` (avoiding `bf16` ULP zero-update stalls) with `reset_from_params()` rollback, 2-pass backward accumulation + answer-only `fp32` `log_softmax` + `gradient_checkpointing(use_reentrant=False)` (preventing `152k`-vocab KL OOMs), and explicit `p.grad = None` cleanup between variants.
- **Physical Temporal Cutoffs & Metal Verification for External Checkpoints:** For zero-exposure null controls, prefer physical post-cutoff temporal facts over relaxed absent-null heuristics (which leak latent pretraining exposure), and inspect raw generations of third-party HuggingFace checkpoints before interpreting aggregate log-prob curves (catching mode-collapsed `'/******/'` checkpoints and strict-grader paraphrase flips).

---

## 4. Meta-Evolution, Living Theory & Epistemic Promotion Rules

- **Living Theory Thread (`studies/<name>/THEORY_SYNTHESIS.md`):** Maintain a versioned (`v1.0 → v2.0 → ...`) first-principles theory document alongside every study with an explicit `OPEN / CONFIRMED / REFINED / REFUTED` hypothesis registry, exact equations, and blind quantitative predictions frozen *before* each GPU wave lands. Every empirical wave must explicitly validate or kill hypotheses from raw numbers and samples — never retrofit theory after the fact.
- **4-Tier Epistemic Promotion Ladder:** Never inflate single-pair fixes into grand laws. Enforce strict promotion tiers across all prose and theory docs:
  1. **`Observation (N=1)`** — Single model pair, single layer, or descriptive/correlational result.
  2. **`Working Hypothesis`** — Mechanistic explanation or exploratory/post-hoc split with a clean falsifiable prediction.
  3. **`Replicated Finding`** — Pre-registered effect reproduced cleanly across `>= 2` architecture pairs or causal controls with clean-graded metrics and cluster CIs.
  4. **`Law / Theorem`** — Reserved strictly for mathematically proven identities OR causal mechanisms replicated across `>= 2` distinct architecture families that have survived **Gate 5 (4-Model Clean-Context Panel)**.
- **Disk Provenance & Numeric Equation Verification:** Ban unpersisted inline-SSH numbers from `THEORY_SYNTHESIS.md` — every number cited must trace to a committed repo script and a persisted disk JSON/NPZ artifact. Before committing any closed-form analytical approximation or scaling bound in markdown, run a 5-line Python numeric cross-check against exact synthetic/empirical values (catching factor-of-2 or `|c|` vs `c²` typos at the metal).
- **Meta-Lessons Log (`meta/LESSONS.md`):** After every major milestone (spec lock, code gate, smoke run, wave completion), append concrete, non-redundant entries to [`meta/LESSONS.md`](LESSONS.md):
  - **Bugs caught early** (root cause + structural invariant preventing recurrence)
  - **Speed / infra upgrades landed** (measured speedup or friction removed)
  - **Claude-collaboration calibrations** (prompt patterns that yielded high-signal catches vs. noise)
  - **High-leverage opportunities discovered** (empirical surprises worth immediate follow-up)

---

## 5. Course-Correction Charter (7 Iron Rules)

Hard strategic guardrails adopted Dec 2026 after auditing 85 lessons and 34 candidate research proposals:

1. **Rule 1 — Gate-0 "Why Not Just Run X?" & Multi-Model Runtime Ban:** Ban multi-model runtime ensembles for capability claims unless total VRAM/FLOPs strictly beat the strongest single checkpoint (or weights physically cannot merge).
2. **Rule 2 — Gate-1 Full-Text Literature & Code Lock:** Run adversarial live arXiv/checkpoint verification **before Probe 1 AND before every mid-study pivot** — verify exact HF repo IDs, tensor shapes, and paper rules before planning.
3. **Rule 3 — Hardest Baseline + Official Benchmark in Probe 1:** Always launch on standardized suites (`SVA`, `MIB IOI`, `HumanEval 164`, `MATH-500`, `MMLU-Pro`, `IFEval`, `WMDP`, `SimpleQA`) against the strongest real baseline (`RelP`, `IG-10`, `Text-SFT`, `5-shot`, `WiSE-FT`). Zero positive claims from `n=30` custom toy suites.
4. **Rule 4 — Small-Lab Asymmetric Moat Filter:** Exploit our exact edge (`1–2×` Colab Ultra `A100 80GB` / `G4 96GB` + AWS `L40S` fallback + Carbon High analytical theory; **Vast.ai permanently retired**): methodological audit bombs, mathematical laws, single-model mechanistic physics, and zero-training diagnostics.
5. **Rule 5 — Two-Speed Compute Protocol:** Run a **15–30 GPU-minute Stage-0 killer diagnostic** (explicit numeric PASS/KILL bars + raw sample inspection) before authorizing any multi-hour sweep.
6. **Rule 6 — Hard 2-Probe Pivot Budget:** Max 2 probes per mechanism to beat its hardest baseline + null on an official benchmark; never resurrect a closed physical wall (`Probes 1–5` mid-layer cross-family Procrustes is permanently closed).
7. **Rule 7 — Single-Thesis 10× Depth Discipline:** Commit to ONE flagship thesis per sprint across `>= 3` architectural paradigms until publication-ready; cleanly decouple null/parked tracks (`Wave-3 Track A`, `studies/xtransfer/`) from active flagship codebases and papers.
