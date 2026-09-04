---
name: feedback-compute-policy
description: "Where and how compute runs: never on the Mac, AWS pg on g6e only, latest stable torch, poll metrics.json not logs, incremental save in fleet jobs"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 0079045b-510c-4887-89b9-5732d3607105
  modified: 2026-08-18T19:57:12.940Z
---

(Merged 2026-08-18 from six memories.)

1. **Never run experiments on the Mac.** Local = py_compile + docs + git + small API queries.
   No docker builds or container rehearsals either — those go to the Ubuntu box or an ephemeral
   self-terminating EC2 with logs to S3 ([[reference_infrastructure]]).
   **Scope: this rule is about model/GPU work.** Pure mathematics — symbolic proof (sympy),
   high-precision numerics (mpmath), Monte Carlo, simulation on synthetic objects, and analysis
   of already-banked JSON artifacts — RUNS LOCALLY on the Mac, cleared by the user 2026-08-18 for
   the math-studio closed-form projects ([[project_sinkform]]). Do not refuse local execution for
   a math project by misapplying the GPU rule.
2. **AWS GPU choice: g6e (L40S) only** for `pg run` — drop p5/H100 from `--type` lists entirely
   (inaccessible as of 2026-08; naming it only adds retry latency); never p4de. Default
   **g6e.2xlarge** (4 concurrent under the 32-vCPU G quota); CPU arms r7i.2xlarge `--no-weights`.
   3.3B-class full fine-tunes on 48 GB: CPU-offloaded optimizer with EXACT fp32 Adam —
   8-bit/approximate Adam is PROHIBITED wherever optimizer mechanics are the measured object.
   (Supersedes the Modal-era "most powerful GPU, B200/H200" rule — Modal has no credits.)
3. **Latest stable PyTorch everywhere.** Web-search the current version before pinning — never
   trust a stale pin. One image track, no legacy pins "for cache stability". After any torch
   bump, recompute baselines on the new stack; never compare numbers across stacks.
4. **Never poll job logs.** `job.log` is multi-MB sync spam (repeated fetches once filled the
   laptop disk to 0 bytes and hard-blocked every tool) — poll `out/metrics.json` (KB,
   structured), intervals ≥ 5 min. Fetch job.log once, only to diagnose a specific failure.
   Re-used S3 prefixes serve STALE artifacts (`STATUS`, metrics) from the previous run — use a
   fresh prefix per attempt, or verify artifact timestamps against instance launch time.
5. **Fleet jobs save incrementally.** Bind the results container into the streamed report BEFORE
   the cell loop (`cells=[]; rep["cells"]=cells`, append inside) — a post-loop crash must not
   lose trained cells (~7 GPU-h lost once). Guard post-loop stats on the arms actually run.

Related: [[feedback_working_process]], [[reference_infrastructure]].

## Vast.ai machine selection (user policy, 2026-09-02)
1. Most efficient FAST hardware — a bigger GPU (H100) is right exactly when its speedup beats
   its price premium; 2. no network/other bottlenecks; 3. cheapest satisfying 1+2.
**How to apply:** use `infra/vast/h2/launch.py auto <TTL>` — filters sm80/90 (stock-torch
kernels; Blackwell sm_120 breaks torch-2.5 images), reliability>0.98, cpu_ram≥64G, listed
inet≥800; ranks by DLPerf/$. Listed bandwidth LIES — the driver's 50MB ranged net-probe
(self-abort <10MB/s, rc=9) is the real gate. Always `yes | vastai destroy` (bare destroy
prompts and aborts with exit 0) and reconcile `vastai show instances` after ANY create attempt
— a create returning success=False can still create a billing ghost.
