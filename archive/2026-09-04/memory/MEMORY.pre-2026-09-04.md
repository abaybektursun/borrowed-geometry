# Memory — read this first
14 files in 4 groups, indexed below. This header is the store's contract.

**Write policy — do not spam this store:**
- Route every new durable fact into the EXISTING file for its kind (groups below). Create a new
  file only for a genuinely new KIND of durable fact.
- Never store results, numbers, or status snapshots — those live in artifacts
  (`studies/lineage/RESEARCH_INDEX.md`, result docs, metrics.json, git). Memory holds rules,
  references, and pointers only.
- Program closeout → append ONE registry line + any transferable lesson to `project_programs.md`.
- After editing a file, keep its index line here accurate. Delete what turns out wrong.

## User
- [User profile](user_profile.md) — pure truth-seeker, never defensive; ADHD-precise, no essays; teaching rules + protocol + mastery map + resume state

## Values & mission
- [Epistemics creed](feedback_epistemics_truth_seeking.md) — MANDATORY; four commitments; truth-abundance; direction selection (no competition framing); research taste (name the unnamed)
- [Mission](project_mission_reframe.md) — what fine-tuning preserves/changes + mechanism; foundation→production axis; cross-generation numeric firewall; program shape since 2026-09-02 = the lineage matrix (rows 1–4, readouts + graft + recovery columns; SAEs not required)
- [Ultimate goal (IFF bar)](project_success_criteria.md) — predictive ∧ novel ∧ practical; gates final claims only, never values or exploration

## How work runs
- [Provenance discipline](feedback_provenance_discipline.md) — verify at the artifact: baselines, results, citations, frozen rules, figures, critic pass, program metadata; CLAIMS_LEDGER (cite by ID + status); §0 already-done audit before any spec
- [Instrument design](feedback_instrument_design.md) — killing observation named; ceiling + VOID everywhere; structured controls; validated judges; offline gate before GPU; complete sweep figures; validity triple (fit·plant·identity) or VOID; cold-reader five questions before freeze
- [Communication](feedback_communication.md) — plain STE prose; Allen-Zhu structure; name the measure; teaching mode; answer questions first; never assume accusation
- [Working process](feedback_working_process.md) — own worktree/one branch; stay in lane; spec + result-review skills mandatory; autonomous specs and loops; liveness before status; GPU-h only
- [Compute policy](feedback_compute_policy.md) — never local; g6e L40S only, g6e.2xlarge default; latest stable torch; poll metrics.json not logs; incremental fleet saves; vast: DLPerf/$ auto-picker + net-probe + yes-piped destroy + ghost reconcile

## Reference & programs
- [Infrastructure](reference_infrastructure.md) — pg launcher + quotas (G 32 / Standard 16 vCPU), data stores, servers, HF token, job-env gotchas; vast harness (host-RAM floor, EC2 preflight, credential-leak fix); .pgvenv at worktree root; reconciler plist must point at a live worktree (was exit 127); vast v2 harness is the harness of record; S3 weight cache holds 18 repos incl. the Qwen3-4B-Instruct / Molmo2-4B / Molmo2-ER / MolmoAct2 chain (authority = `infra/pg/matrix_repo_facts.json:_meta.bucket_dirs`; verify with `aws s3 ls`); reconciler UNLOADED 2026-09-04; AMI pins from bake/pip-freeze.txt (torch 2.12.0 / transformers 5.9.0)
- [Code + API traps](reference_code_traps.md) — PaliGemma (eager/newline/suffix/loader/logits/embed), Gemma BOS, Gemma-4 slicing, α/r, MMLU scorer, LIBERO, OGBench, weight-space nulls; position-0 stats (o_proj_in GQA repetition voids pos-0 address claims)
- [Math-studio field guide](reference_math_studio.md) — ~/projects/linear-algebra/math-studio; lessons 01–05 notation + tier marks A–E; verify scripts per lesson; build then clean; audit stale at 3 lessons
- **[LIVE WAVE — VLA-TRACE](project_vla_trace.md) — READ FIRST for any research work.** Robot-FT traces in the language tower (ADL + J-lens) on Qwen3-4B-Instruct → Molmo2-ER → MolmoAct2; brief at `studies/vla-trace/README.md`; pre-registration before any GPU-hour.
- [Lineage program ARCHIVED 2026-09-04](../../../projects/ntm-frozen-gemma/studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md) — no surviving claim across ~60 items; every axis published/circular/refuted; read §9 before touching anything under `studies/lineage/`; never let an agent rediscover the conserved-subspace, MCQ-vs-cloze, or disconnection framings.
- [Programs map](project_programs.md) — **LINEAGE PROGRAM ARCHIVED 2026-09-04 (no surviving claim; branches merged; reconciler unloaded)**; ⚠ 2026-09-03 INSTRUMENT ALARM (C1-C5, C14-C16 SUSPECT: blank-image readout scores a token neither model emits; not quotable); gradient-sink world-model; COPERNICUS executing; AMUNDSEN closed (the matched-null inversion); MENDEL closed 2026-08-19; VESALIUS closed 2026-08-20 (banked-atlas mining, item 94 verified + re-described, o_proj_in pos-0 defect); GUTENBERG closed 2026-08-19 (Paper 1 completion: 15/17 run, the chain now closes on ONE object, make arxiv green, still short of the IFF bar); S-tier scoop sweep 2026-08-22 (no scoop, all narrowed, 'gradient sink' name taken); CARREL closed 2026-09-03 (BROCA band weight-transplant: distributed, activation-locality ≠ weight-locality, vision skill lost); RECONCILIATION 2026-08-25 (three agent works merged into UNDERSTANDING.md; ledger file; house term internal-only); NOETHER frozen/unrun 2026-09-02; MENDELEEV **CLOSED 2026-09-04 — no value**: the effect was published by VILA 2024 (2312.07533 §3.3) and the two-readout decomposition incl. its repair divergence by Feng et al. 2506.00688 §4.3 / SEFE 2505.02486 — NOT by Molmo2, which published only an MMLU-as-MCQ null (corrected 2026-09-04, CLOSEOUT §1.2); check the literature BEFORE the compute; verdict registry; transferable lessons incl. floor-is-not-a-ceiling, worktree-not-commit provenance, units-before-ratios, test-the-aggregation, reachable rule branches, size-the-estimand-to-the-object, degenerate-nulls-for-set-overlap; numbers only from artifacts
- [SINKFORM closed-form project](project_sinkform.md) — EXECUTED 12/12; T*=1/r²; effect size 3x not 45438x; mutant + resolution gates
- [Research evaluation (Fable, 2026-07-27 upd. 08-19)](project_research_evaluation_fable.md) — research-evaluation-fable/ (untracked): 93 units on frozen N/P/Pr/I rubric; still only REPRICE+GraftLM clear the bar; Adam-mechanism chain = sharpest asset; artifact URL inside; never read research-evaluation/ or ../ntm-frozen-gemma-audit
