# Live Meta-Lessons & Velocity Log (`meta/LESSONS.md`)

Updated continuously as we execute experiments. Each entry captures a verified bug/confound, infra speedup, or multi-agent calibration so we never repeat mistakes and iterate faster every cycle.

---

## 2026-11-26 — Initialization (From `SCALEREGIME` + `claude-audit` + `KEYGRAFT` Launch)

### Verified Bugs & Confounds Never to Repeat
1. **`svd_within` kept-rank-share confound (`studies/scaleregime/lib/hooks.py:870-883`):**
   - *Catch:* Claude Code red-team caught and Neon verified at the metal that `k_keep = (1 - p) * d_act` inside rank-$r = \min(d_{\text{model}}, d_{\text{act}})$ kept `50%` of write rank on `Qwen3-32B` vs `10%` on MoEs/`26B-A4B Dense` (`Spearman = -0.94` with `SVD/Nat`), AND used per-token `topk(|c*s|)` rather than fixed truncation.
   - *Invariant:* Every SVD vs. native comparison MUST explicitly match **kept rank share (`k_keep / r`)** (or report both parameter-matched AND rank-share-matched arms) and distinguish static vs. per-token truncation in both code and prose.
2. **Baseline formatting / `-it` overconfidence trap (`Gemma 4 -it` raw WikiText `NLL_0 = 4.4–9.9`):**
   - *Invariant:* Always run a 2-second startup sanity check logging baseline accuracy/NLL + sample tokens; never evaluate `-it` models on unformatted raw prose without checking if norm shrinkage artificially lowers loss.
3. **JSONL Unicode line-separator trap & `fp16` overflow (`> 65,504`):**
   - *Invariant:* Parse JSONL strictly with `.split("\n")` (never `.splitlines()`), and run all residual/hook/Procrustes/Jacobian/loss math in `fp32` (never cast intermediate activations to `fp16`).
4. **Silent `bf16` fused-kernel drift in MoE hooks (`grouped_mm` vs `F.linear`):**
   - *Invariant:* Bypass custom Python hooks (`orig_forward`) on untouched branches; run explicit hooked-vs-unhooked identity checks and log both `abs` and `rel` (`|Δ|/base`) parity.

### Multi-Agent Calibration (Neon + Claude Code)
1. **Claude Code CLI invocation:** Always pass `--allowedTools "Read,Glob,Grep"` and put `--` immediately before the prompt when using `--add-dir` (otherwise `--add-dir` consumes the prompt argument).
2. **Scoped Bug-Hunter vs. Open-Ended Strategist:** Scoped Claude Code red-team delivered an extraordinary line-level catch (`hooks.py:870-883`), while simultaneously writing overly pessimistic global verdicts. Always separate **line-level bug auditing** (Claude Code's sweet spot) from **research direction & synthesis** (Neon's domain).

### Infra & Speedup Priorities (Active Queue for `KEYGRAFT`)
- [ ] **Layer-checkpointed residual prefix caching** for 5–10× faster multi-arm counterfactual grafting (`k`, `native` vs `Q_2Π` vs `SVD` vs controls).
- [ ] **Exact closed-form `fp32` Procrustes + semi-orthogonal scaling** library (`studies/keygraft/lib/procrustes.py`) with built-in planted-rotation unit test.
- [ ] **Cross-tokenizer subject-span & multi-token answer grader** tested on `Llama`, `Qwen2.5`, `Qwen3`, and `Gemma` tokenizers before touching a GPU.
- [ ] **Warm Colab Ultra session workflow** (`3,030+ CU` available) with non-blocking tarball upload (`cb session exec --file`) + S3 live mirror + verified zero-leak teardown.

### Pre-Flight Traps Caught by Scoped Claude Code Auditor (`KEYGRAFT`, 2026-11-26)
*(Proof that scoped bug-hunting under `Verify-Don't-Veto` works with zero negativity and maximum precision!)*
5. **Cross-tokenizer & template span traps:** Never use `str.find(subject)` (substring collision: `"Niger"` in `"Nigeria"`). Compute `[c0, c1)` directly at template construction, verify `tok(prompt)[:p+1] == tok(prompt[:c1])`, require `p >= 1` and `>= 1` post-subject token (Qwen has no BOS; pos 0 is content), grade normalized decoded strings with word-boundary check (avoiding `"New York"`/`"New Delhi"` first-token collision), and teacher-force answers via `tok(prompt + " " + ans)[len(tok(prompt)):]` rather than standalone `" Paris"`.
6. **KV-cache `generate()` hook trap:** Hooks fire on `seq_len == 1` decode steps — patch subject index strictly on prompt prefill (`hidden.shape[1] > p`).
7. **Gemma-2 norm placement & `gamma = 1 + weight` trap:** Pre-MLP norm is `pre_feedforward_layernorm` (not `post_attention_layernorm`), `gamma = 1 + weight`, and `mlp.forward` outputs pass through `post_feedforward_layernorm` — so additive grafts MUST read raw `h_mid` via pre-hook on the pre-MLP norm and add `Δ_B` at decoder-layer output AFTER any post-FFN norm! Also fit `(R, s, μ)` at `h_mid` for weight grafting (distinct from `h_out` for Plato's Key).
8. **Energy-matching `<= 1` clamp & falsifier stratum:** Never clamp realized per-token write-energy scale to `<= 1` (under-scales random controls on additive grafts). Always include `TEST_NEITHER_KNOWN` (facts neither donor nor recipient recalls) as a hard falsifier for donor-knowledge grafting.

### Gate-2 Code Audit Catches (`task-131` on `align/fork_engine/gates/stats`, 2026-11-26)
9. **`fp64` Procrustes SVD for ill-conditioned real LLM keys:** With `1000×` activation spread (massive activations), `fp32` Procrustes SVD had `1.7e-2` recovery error vs `1.2e-12` in `fp64`. Always compute cross-covariance + SVD in `float64` (negligible `<0.3s` cost at `4096×4096`).
10. **Duplicate `gate_id` overwrite trap:** Aggregating `GateResult`s in a `dict[gate_id, result]` silently overwrites a failing direction with a passing second direction. Always aggregate across all instances of a `gate_id` (`all(passed)`) and distinguish `PASS` / `FAIL` / `VOID`.
11. **`make_random_orth_map` energy mismatch when `d_A != d_B`:** Copying `s_pull`/`s_push` from fitted `R` to `R_rand` drops random control energy to `0.60×` when rectangular; always recompute `s_pull`/`s_push` on `R_rand`.
12. **Hook registration & Gemma-2 `layer_types`:** Register hooks inside `try:` (cleanup on error), forbid hooks targeting `< start_layer`, strip `"cache"` kwarg in transformers 5.x, and inspect `config.layer_types` for Gemma-2 sliding-window masks.

### Gate-2 Code Audit Catches (`task-136` on `models/hooks/attrib/cache/data/dryrun`, 2026-11-26)
13. **Compact-slice global-vs-local index bug (`hooks.py:1327`):** Passing global neuron IDs into a pre-sliced `DonorSlice` without remapping through `neuron_indices` silently binds to wrong neurons; also forbid passing pre-sliced weights to `rot_hidden_q2pi` / `svd_*` arms.
14. **Proper-noun prefix collision in string grading (`data.py:1175`):** Allowing any non-alnum char (including space) after an alias credits `"Mexico City"` for `"Mexico"` and `"Georgia Tech"` for `"Georgia"`. Require EOS, punctuation, or a lowercase continuation word (reject space + capitalized proper noun).
15. **50-way candidate pool scope (`data.py:1443`):** Never build the 50-way candidate pool only from the current batch/call (batch size 1 makes every fact rank-1 `DARK_MEM`). Always pass full-dataset `candidate_pool_by_relation`.
16. **Per-token iso-energy decoding crash (`hooks.py:1100`):** `[B, T]` energy target crashes at greedy decode step `T+1`; handle decode-step lengths cleanly and apply `alpha` after matching.
17. **Gemma-4 vs Gemma-2 RMSNorm & GELU:** Only `Gemma/Gemma2/Gemma3RMSNorm` use `1 + weight`; `Gemma4RMSNorm` uses raw `weight`. `GELUTanh` must map to `"gelu_tanh"`, not `"gelu"`.

### Gate-2 Code Audit Catches (`task-157` on `run_phase0.py` & `run_phase1.py`, 2026-11-26)
18. **Basis seed parity across rank & hook (`run_phase1.py:1496` vs `:455`):** Ranking rotated coordinates with `seed=0` while applying `restore_rot_q2pi_k` with a per-fact seed turned the rotated control into random coordinates (`-5.8` vs `+307.9`), silently inflating native-vs-rot! Always pass one deterministic seed object shared between ranking and hook application.
19. **Off-by-one post-swap layer (`l_B + 1`, `run_phase1.py:880`):** When a swap patches the *output* of layer `l_B`, downstream measurement & rescue layers MUST start strictly at `l_B + 1` (including `l_B` injects a no-op layer into swapped arms while giving unswapped controls an extra layer).
20. **Paired DeLong CV fold parity (`run_phase1.py:246-247`):** Nested models `M0` and `M1` MUST share the exact same CV fold split seed before calling paired DeLong.
21. **Caller-scope `del` for 24 GB L4 host RAM (`run_phase0.py:227`):** Deleting a model inside a helper function leaves the caller's reference alive (50+ GB host RAM peak across twins); always `del model` in caller scope before allocating the next model.
22. **Clean `claude -p` quoting:** Always pipe prompts to `claude -p` via single-quoted `<< 'EOF'` heredoc so zsh never expands backticks or `$`.

### Gate-2 Code Audit Catches (`task-163` on `run_phase2.py`, `analyze.py`, `launch_gpu.py`, 2026-11-26)
23. **Colab 45-min idle watchdog (`session_server.py:95-98, 227`):** `cb session ssh` does NOT refresh `/content/.cb_idle_touch`; only `cb session exec` does! Long detached Colab runs MUST ping `cb session exec <name> -c "pass"` every ~10 min to prevent silent SIGTERM at 45 min.
24. **Never tar multi-hundred-MB `.pt` weight caches back to laptop & never embed `HF_TOKEN` in scripts:** Pull only lightweight summaries/metrics/samples/logs, verify `active_assignments == 0` after `cb session stop`, and use ungated mirrors (`NousResearch/Meta-Llama-3.1-8B`) so tokens never touch uploaded scripts.
25. **Relation-ordered head-slicing trap:** When a dataset loader groups facts by relation, slicing `[:N]` draws only from the first 1–2 relations. Always stratify/shuffle deterministically before subsampling fit/val/retention/falsifier subsets.
26. **Retention denominator invariant:** Compute `Ret_known` strictly over `base_correct == True` facts so retention lies strictly in `[0, 1]` and never exceeds `1.0` on near-no-op arms.
27. **Schema-key drift across phases:** Always verify downstream readers (`run_phase2.py`, `analyze.py`) against exact JSON keys emitted by upstream runners (`run_phase0.py`, `run_phase1.py`) — e.g. `phase0_verdict.verdict` and `procrustes_fit.best_l_A/best_l_B`.

### Live GPU Launch Lesson (`kg-p0-repro`, 2026-11-26)
28. **Syntax-compile generated remote worker strings:** Nested triple-quoted string templates in launcher scripts turn `"\\n"` into a literal newline inside the inner `.py` file, causing silent immediate `<defunct>` exit before `worker.log` opens! Always run `compile(worker_code, ...)` inside both `--dry-run` and remote bootstrapper before `Popen`.

### Live Multi-GPU Telemetry Lessons (`kg-p0-repro/moe/square`, 2026-11-26)
29. **Progress prints inside long eval loops:** Add periodic `[grade] i/N` progress logs inside `grade_answer_batch` so `worker.log` shows live ETA alongside `heartbeat.jsonl` GPU util (`86–100%`).
30. **Shared-donor cache reuse across pairs:** When fanning out multiple pairs from the same donor (`Llama-3.1-8B -> Qwen2.5 / OLMoE / Qwen3-8B`), caching/mirroring Pass 1 donor outputs to S3 eliminates redundant donor forward passes across sessions.
31. **Device normalization inside `nn.Module.__init__` (`hooks.py:1535`):** CPU `dryrun.py` cannot catch `index_select` CPU-vs-CUDA mismatches when `selected_indices` are built on CPU while donor weights live on CUDA. Always align `idx`, `R_fp32`, and `a_null_full` to `w_gate_full.device` inside `__init__`.
32. **Narrow full-dataset relations (`color` = 4 valid answers in PopQA):** Require `len(valid_cands) >= 2` when an explicit full-dataset `candidate_pool_by_relation` is provided (keeping `>= 5` only when no full pool is supplied to catch batch-size-1 mistakes).
33. **Exclude multi-GB activation `.npz` caches (`donor_phase0.npz`, `recip_acts.npz`) from SSH pulls:** `donor_phase0.npz` is `5.8 GB`! Keep activation caches on the warm VM / S3 and pull only lightweight JSON/per-fact/sample artifacts over SSH.
34. **Never overlap two `cb session exec` calls on the same session:** Concurrent Jupyter websocket `exec` calls can hang indefinitely; kill stale `exec` tasks before re-issuing, and prefer fast `cb session ssh` for status checks / file uploads (using `cb session exec -c "pass"` ONLY once per ~10 min as a non-overlapping idle-touch keepalive).
35. **Always match active subspace span & column norms in $W_{\text{down}}$ $Q_{2\Pi}$ nulls:** Rotating all $d_{\text{act}}$ columns dilutes the top-$N$ active factual write subspace across inactive columns (producing a `+0.0087` `holm_p=0.001` false positive even when true 1-to-1 sisterhood is `0.0006`, `p=0.54`!), and normalizing *after* $Q_{\text{topN}}$ lets high-norm columns dominate the rotated mixture. Always run subspace-matched $Q_{\text{topN}}$ with normalize-before-$Q$ averaged across multiple draws.
36. **Guard logistic regression interactions against complete separation under L2 regularization:** When any factor level (e.g., `Type-II` at `0/12`) has zero positives across all cells, L2-regularized logistic `beta_3way` is determined purely by the penalty strength and cluster bootstrap hits its floor `p = 2/(B+1)`! Always check positive counts per factor level and return `status="underpowered_complete_separation"`, `p=1.0`.
37. **Control for sample-size (`n_r`) and fit-set composition in per-relation spectral metrics:** Effective rank $r_{\text{eff}}(r) \le n_r - 1$ and top-$k$ variance $E_8(r) \ge 8/(n_r - 1)$ correlate at $\rho \approx 0.95$ with sample size, and a skewed PCA fit set (92% geographic `both_known`) confounds $f_{256}(r)$ with fit share. Always compute $r_{\text{eff}}, E_8, O_{r_1,r_2}$ at matched subsample size `n_sub=64` (multi-draw average) and fit the global PCA basis on a relation-balanced `POOL_FIT` sample; never report asymptotic Spearman $p$-values for $n < 5$.
38. **Use canonical namespaced HF dataset IDs (`Salesforce/wikitext`, not `wikitext`):** `huggingface_hub` v1.x raises `HfUriError: Repository id must be 'namespace/name'` on legacy un-namespaced dataset names.
