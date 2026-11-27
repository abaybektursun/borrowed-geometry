# Meta-Level Research Harness (`meta/HARNESS.md`)

A lean, living operating system for high-velocity, high-rigor parallel agent research in `interp_research`. Updated continuously as we discover faster workflows, catch subtle bugs, or upgrade compute/code tooling.

---

## 1. Multi-Agent Division of Labor (Parallel by Default)

We run **as many independent agents in parallel as the task supports**, assigning each model family strictly to its comparative advantage:

| Role | Engine | Owns | Hard Boundaries |
|---|---|---|---|
| **Coordinator & Synthesis** | **Gemini 4 Neon** | Research direction, bold hypotheses, experimental design, parallel orchestration, metal-verification of all claims, go/no-go calls | Never trusts any subagent or auditor without verifying code/data at the metal |
| **Theory Construction, Validation & Mathematical Verification** | **Gemini 4 Carbon (High)** (`agy --model gemini-4-carbon-high --mode plan --dangerously-skip-permissions -p "<prompt>"`) | First-principles formal theory derivation, exact equation checking, hypothesis-registry validation/falsification against raw artifacts, killer-diagnostic design, blind quantitative predictions | Operates strictly in grounded read-only verification mode (`--mode plan`) over raw JSONs/NPZs/specs; every theoretical claim must cite exact artifact numbers and produce falsifiable bounds |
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

## 2. Continuous Check / Audit / Review Pipeline (4 Fast Gates)

Every experiment passes four concrete, zero-bureaucracy gates before scaling compute:

1. **Gate 1 — Pre-Flight Math & Full-Text Scoop Gate** *(before writing GPU code)*
   - Neon `research` verifies full text of closest papers (exact methods, gaps, datasets — never abstracts).
   - Scoped Claude Code pre-flight auditor flags exact tokenizer, norm, matrix-shape, and leakage traps.
   - Pre-registered spec freezes exact pairs, splits, matched controls, and kill/win criteria.
2. **Gate 2 — Local CPU Synthetic-Tensor & Parallel Code Audit Gate** *(before provisioning GPU)*
   - Fast CPU unit tests verify: `fp32` orthogonality (`<1e-5`), exact planted-rotation recovery (`donor → Q·donor`), strict subject-disjoint splits, matched parameter/energy/rank-share invariants, and strict `\n`-only JSONL serialization.
   - Parallel Claude Code diff/code review audits every hook, mask, Procrustes map, and grading function line-by-line; Neon verifies and patches every confirmed bug.
3. **Gate 3 — GPU Smoke & Instrument Calibration Gate** *(first ~15–30 min on GPU)*
   - Verify exact `identity` forward parity (hooked vs unhooked), exact `planted-rotation` positive control (recovers known `Q` and hits ceiling; wrong `Q'` collapses), and exact reproduction of ≥1 published anchor number before launching full sweeps.
   - Startup sanity check logs `lm_head`/embedding tying, prompt formatting, and raw baseline NLL/accuracy so `-it` logit-sharpness artifacts never sneak in unnoticed.
4. **Gate 4 — Metal-Check, Sample Inspection & Visual Audit Gate** *(after every GPU wave)*
   - Open raw saved generation/token JSONL samples directly; never trust aggregate metrics alone.
   - Visually inspect every generated figure.
   - Run a scoped dry Claude Code artifact audit comparing final reported numbers/claims against code and saved JSON metrics.
5. **Gate 5 — Multi-Model Clean-Context Epistemic & Literature Panel** *(before claiming any general "Law"/"Theorem" or writing a paper)*
   - Launch **4 independent clean-context model families in parallel** (zero prior history): **Neon** (exhaustive frontier literature & novelty overlap), **Carbon High** (adversarial mathematical proof & RMT/epistemic stress-test), **Opus 5.5** (dry code/data/statistical confound audit), and **Fable 5.2** (dry disk-provenance traceability & missing-control matrix).
   - Metal-verify every catch across all 4 reports; immediately downgrade any single-pair, post-hoc, unpersisted, or confounded claim before spending more compute or drafting prose.

---

## 3. Infrastructure & Velocity Engineering Rules

Continuously fold tooling wins back into `infra/` and reusable `lib/` modules:
- **Colab Ultra first (`./infra/colab/cb`), Vast.ai second, AWS third:** Use warm persistent sessions (`cb session up` → compact `tar.xz` upload via `cb session exec --file` → detached worker → monitor via `cb session ssh` + non-overlapping `timeout 12s ./infra/colab/cb session exec <name> -c "pass"` every ~10 min to refresh `/content/.cb_idle_touch` and prevent the 45-min idle watchdog SIGTERM → pull lightweight summaries/metrics/samples excluding `*.pt`/multi-GB `.npz` caches using `tar -czf - ... | base64 -w0` over `cb session ssh` decoded locally via `tr -d '\r\n' | base64 -d | tar -xzf -` → `cb session stop` + verify `active_assignments == 0`, `usage_rate == 0.00/hr`, and `live_count == 0` via `cb audit --json` and `vastai show instances`). Never embed `HF_TOKEN` inside uploaded script text; prefer bit-exact ungated mirrors (`NousResearch/Meta-Llama-3.1-8B`); always commit/save remote analysis scripts in-repo rather than running untracked inline SSH one-liners for durable result JSONs.
- **Layer-checkpointed prefix caching:** Cache residual streams at the earliest intervention layer once per model/split so multi-arm sweeps (`k`, `native` vs `Q_2Π` vs `SVD` vs controls) skip redundant prefix forward passes (3–10× faster).
- **Resumable arm-level persistence:** Always write per-example JSONLs (`\n`-only) and per-arm `.npz`/`.json` checkpoints immediately so retries never recompute completed arms.
- **Scale-normalized parity & matched controls:** Match rank share (`k_keep / r`), parameter count, and write-space energy explicitly; never compare unequal kept-rank fractions across architectures.
- **Strict `fp32` math:** All Procrustes SVDs, orthogonal transforms (`Q_2Π`), RMSNorm folds, Jacobians, and loss/KL computations run in `fp32`.

---

## 4. Meta-Evolution & Living Theory Loop

- **Living Theory Thread (`studies/<name>/THEORY_SYNTHESIS.md`):** Maintain a versioned (`v1.0 → v2.0 → ...`) first-principles theory document alongside every study with an explicit `OPEN / CONFIRMED / REFINED / REFUTED` hypothesis registry, exact equations, and blind quantitative predictions frozen *before* each GPU wave lands. Every empirical wave must explicitly validate or kill hypotheses from raw numbers and samples — never retrofit theory after the fact.
- **Meta-Lessons Log (`meta/LESSONS.md`):** After every major milestone (spec lock, code gate, smoke run, wave completion), append concrete, non-redundant entries to [`meta/LESSONS.md`](LESSONS.md):
- **Bugs caught early** (root cause + structural invariant preventing recurrence)
- **Speed / infra upgrades landed** (measured speedup or friction removed)
- **Claude-collaboration calibrations** (prompt patterns that yielded high-signal catches vs. noise)
- **High-leverage opportunities discovered** (empirical surprises worth immediate follow-up)
