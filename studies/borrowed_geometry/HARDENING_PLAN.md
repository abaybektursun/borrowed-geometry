# Borrowed Geometry — Hardening, Kill-Test & De-Hyping Plan (`Exp 18A / 18B`)

**Status:** Pre-registered before GPU provisioning (2026-12-29).  
**Mandate:** Halt all new phase sprawl (`Rule 7`), clean up four verified metal bugs/confounds (`_fit_c1a_robust`, `Φ_K-comp`, `Llama arm2link`, `Exp 17F K24_sym`), de-hype `RESULTS.md`, and run the #1 missing causal kill-test (**Attack #1: Pre-Training Ablate Head → Retrain Adapter**) plus clean `n = 3` replications of the core thesis on parallel **low-bid Vast.ai SPOT ONLY** GPUs.

---

## 1. Thesis Boundary (Halting Phase Sprawl per Rule 7)

`RESULTS.md` (`1,726` lines, Phases I–XVII) entangled four separate tracks. Effective immediately:

| Track | Experiments | Status | Action |
|---|---|---|---|
| **CORE FLAGSHIP THESIS** | `Exp 2–3, 6, 8, 10A, 11A, 13B, 15A, 16A, 17A/D/H, 17C.1, 17L, 17M, 17N, 17O, 17P (duality surgery), 17Q, 17R` | **ACTIVE — HARDEN & REPLICATE** | Execute Attack #1 (`18A`) + clean `n=3` replications (`18B`) + `CLAIMS.md` + de-hyped `RESULTS.md` |
| **Track 1 — MoE Shell Carving & Modular Cartridges** | `Exp 15C, 17B-Pivot, 17F, 17G, 17I, 17K` | **PARKED / DECOUPLED** | Zero new GPU spend; cleanly disclose `K24_sym` Logic/OBQA collapse, `17G Part 1` space-token `220` logit-lens retraction, `17B` recalibrated `row_shuffle_K24`, and `17I/17K` 2-pass Python chaining in `RESULTS.md` |
| **Track 2 — Toy Coprocessor & Bus-Bottlenecked Robotics** | `Exp 9B, 15B, 17J` (and `"World Record"` robotics framing in `17L/17M/17P`) | **PARKED (keep dual-gauge `quad2d` + clean `arm2link` reconciliation only)** | Reconcile `Llama arm2link` `0.486` vs `0.105` causally (`18B-2`); add `post_shock_rmse_alive` to `lib/exp9_robotics.py`; strip all `"World Record"` cross-wrapper comparisons |
| **Track 3 — Engram / Compact L2 Position-Wise ROM** | `Exp 17E, 17S, 17T, 17U` | **PARKED / SEPARATE PAPER** | Zero new phase sprawl; record the partial `17U` `proteins_aa32` (`V=32`) boundary & `17S` pre/post-commit `_fit_c1a_robust` skew honestly in `RESULTS.md` |

---

## 2. Metal Catches Confirmed & Exact Remediation

1. **Attack #1 — Missing "Ablate Head → Retrain Adapter" Control (`Exp 18A`):**
   - *Metal fact:* 100% of head ablations across `Exp 2–17U` were strictly post-hoc (`@torch.no_grad()` on already-trained adapters). Two saved intact runs (`llama_1a_mid` without `InputStatsMatcher`, `Mistral L12–17`) ALREADY solved tasks via low-English-score shadow heads (`eng_ind < 0.01`, $\rho \le 0$). Moreover, GQA induction heads cluster tightly inside single KV groups (`Qwen2.5 L14 kv=0` holds `6/6` induction heads; `Mistral L18 kv=0` holds `4/4`).
   - *Action:* Run pre-training differentiable fp32 head ablation → train $(W_{\text{in}}, W_{\text{out}})$ from scratch across 3 families (`Llama-3.1-8B L12–17`, `Qwen2.5-7B L10–15`, `Mistral-7B L15–20` + `L12–17`), BOTH `0%-MLP` and `Intact`, across `k=1 prev`, `k=8 eng`, full GQA `KV-group` wipeout, full `Tier-B` tail wipeout (`ind > 0.05 ∪ prev > 0.10`), English-corpus mean-ablation bias control, and `3×` matched random controls (`layer+entropy` and `KV-group` matched), followed by **masked surviving-head $\bar{S}$ attention alignment**, **2nd-order causal ablation**, and **2nd-round whack-a-mole retraining**.
2. **`_fit_c1a_robust` Selection Leak, Unseeded Init & `pre_rmsnorm` Flips (`lib/clean_adapter.py` + `Exp 18B`):**
   - *Metal facts:*
     - `_fit_and_eval_adapter` (`exp17a:451-458`) omitted `init_seed`, causing `0.33 vs 0.98` bimodal flips on identical frozen weights.
     - `_fit_c1a_robust` (`exp17s:456-487`, imported by `17t`/`17u`) and retries in `17o`/`17p`/`17q`/`17r` minimized `eval_l64` directly on the reported test batch, silently flipped `pre_readout_rmsnorm` (`17p Bamba-9B` uncontrolled!; `17q mamba_only_s101`; unlogged Stage 3 in `17s/17t/17u`), and explicitly excluded nulls (`17o:931`, `17p:863`, `17q:409`).
     - Mid-run git commits created pre/post-retry skew inside `17O` (5 vs 5), `17R` (2 vs 3), and `17S` (5/16 pre-commit incl. both `dense_baseline` seeds).
   - *Action:* Replace with `lib/clean_adapter.py:fit_adapter_clean` (deterministic `init_seed`, strictly disjoint `val_tag` vs `test_tag`, locked `pre_readout_rmsnorm`, symmetric candidate budget across ALL arms including nulls, dual `primary_fixed_test` + `val_selected_test` logging). Run `Exp 18B` on `Bamba-9B` & `Zamba2-2.7B` matched `pre_rmsnorm`, `Exp 17R` clean `n=3` seeds, and `Exp 17O` matched-step (`1000` steps) symmetric-null `n=3` seeds.
3. **`Φ_K-comp` Dropping 39/95 Checkpoints (`0.9316` vs `1.0000`) & Cross-Architecture Failure (`scripts/audit_phi_all_checkpoints.py`):**
   - *Metal facts:* `exp17a:856-875` has `if / elif / elif` with no `else:`, silently dropping 39/95 checkpoints (including ALL 8 non-0M Proteins checkpoints, 27 Pythia checkpoints, and `anchor_ar_assoc_d512`), plus a dead second `elif`. Including all 95 drops `Φ_K-comp` to `0.9316` (`mid50`) / `0.9918` (`17A.4`-rescued) / `0.8732` (`C1a < 0.35`). Across all 37 unique standalone models (`17a1+17d+17l`), `Φ_K-comp = 0.7768` (`0.6753` excl. RowShuffle) and `Φ_Platonic = 0.8363`; on 17 unseen open models, `0.5000 / 0.5857`; on 6 protein LLMs (`17L`), `0.3333 / 0.3333`. `SmolLM2-135M` (`C1a=1.011`) was mislabeled `expected_positive=True` in `17d v4`.
   - *Action:* Patch `exp17a:850-877`, generate persisted `results/exp18_hardening/phi_full_audit.json`, fix numeric typos (`Proteins 1B Bento = 0.7063`), recompute `BLOOM-560M/1.1B` `P_prev` with ALiBi slopes, and reframe `Φ_K-comp`/`Φ_Platonic` strictly as **within-family developmental detectors**, retiring all universal-AUROC-1.00 claims.
4. **Llama `arm2link` `0.486` vs `0.105` Discrepancy (`Exp 17J` vs `Exp 17R`) & `Exp 17F` `K24_sym`:**
   - *Metal facts:* `Exp 17J` used `BusCoupledControllerModel` (frozen 32-dim `w_bus` that failed `C1a = 1.02` chance + `pre_rmsnorm=True` + `bus_rms_w=0.02`, `8,802` params) + crash-pooled RMSE (`5/64` crashes), while `Exp 17R` used unconstrained `LinearTransferModel` (`86,018` params, `pre_rmsnorm=False`, `0/64` crashes); `Exp 17L/17M` also ran `880/730` steps vs `2,800`. `Exp 17F` `K24_sym` hurt `Pure Logic` (`-26 pp`) and `Open-Book QA` (`-40 pp`) vs `Trivia` (`-2 pp`) on `Qwen3-30B-A3B` (and `-30.2 / -61.7 pp` vs `-2 pp` on `Qwen2.5-7B`).
   - *Action:* Run exact 3-arm causal decomposition of `Llama-3.1-8B arm2link` (`n=3` DAgger seeds, adding `post_shock_rmse_alive` to `lib/exp9_robotics.py`) and publish full honest `Exp 17F/17B/17G/17I/17K` tables in `RESULTS.md`.
5. **De-Hyping `RESULTS.md` & Creating `CLAIMS.md`:**
   - Strip all `"Nobel-Grade"`, `"World Record"`, `"All-Time Record"`, `"Breakthrough"`, `"Airtight"`, `"Bulletproof"`, `"Shatters/Crushes"`, `"Landmark"`, `🏆`, `!!`, and premature `"Theorems"`/`"Laws"` (reserving `"Theorem"` strictly for the Volterra nilpotency math identity).

---

## 3. Pre-Registered Hypotheses & Kill Criteria (`Exp 18A` & `Exp 18B`)

### `Exp 18A` — Attack #1: Pre-Training Ablate Head → Retrain Adapter

Let $E_0$ be intact (`k0`) held-out test error (`C1a` / `C2` `eval_l64` MSE, or `1A` `eval_l60` bit-err), $E_{\text{RS}}$ be `RowShuffle` error, and define **retained skill** $\text{Skill}(S) = \frac{E_{\text{RS}} - E(M_{-S})}{E_{\text{RS}} - E_0}$.

- **H1 (Hard English-Induction Necessity):** Wiping out the English induction/prev-token circuit before training (`kv_group_eng` or `tierB_eng_wipe`) collapses retrained performance to $\text{Skill}(\text{tierB}) \le 0.25$ while size-matched random wipeout retains $\text{Skill}(\text{rand\_tierB}) \ge 0.80$ (paired gap $\Delta \text{Skill} \ge 0.55$).
- **H2 (Redundant English-Head Pool / Backup Recruitment):** Single-head ablation (`k1_prev`) recovers under retraining ($\text{Skill}(k1) \ge 0.70$) **by recruiting backup English heads** ($\rho_{\bar{S}} > 0.25, p < 0.01$, and top-4 recruited heads have `eng_ind > 0.10` or `eng_prev > 0.10` or share English KV groups), **AND** full `tierB_eng_wipe` collapses ($\text{Skill}(\text{tierB}) \le 0.35$, with $\text{Skill}(\text{rand\_tierB}) - \text{Skill}(\text{tierB}) \ge 0.45$).
- **H3 (Generic Pretrained Routing — Kills Strong Induction Necessity):** Even after full `tierB_eng_wipe`, retrained adapters achieve $\text{Skill}(\text{tierB}) \ge 0.70$ (within $0.15$ of `rand_tierB`), surviving-head alignment over $\bar{S}$ is null/negative ($\rho_{\bar{S}} \le 0.10$), top recruited heads have low English scores (`< 0.05`), and 2nd-order ablation of those newly recruited non-English heads collapses $M_{-\text{tierB}}$ while remaining English heads do not.
- **H_MLP_Split (Intact vs. `0%-MLP` Structural Dissociation):** H3 holds on **Intact** slices (frozen MLPs synthesize new routing keys into generic heads, explaining `Mistral L12–17`), while **H1/H2 holds on `0%-MLP` pure Attention** slices (where linear adapters cannot manufacture non-induction circuits without MLPs).
  - *Decision Rule:* We grade `0%-MLP` and `Intact` **separately and literally** against H1/H2/H3 — zero post-hoc goalpost moving!

### `Exp 18B` — Clean `fit_adapter_clean` Replications & Confound Kill-Tests

- **18B-1 (`Bamba-9B-v2` & `Zamba2-2.7B` Matched-`pre_rmsnorm` Kill-Test):**
  - *PASS (Bamba within-weights Class I teleportation survives):* Under strictly matched `pre_rmsnorm=False` (and matched `True`), `bamba__hybrid_no_sel_0mlp` still flattens `κ=1→100` (`k100/k1 <= 1.35`, beating `hybrid_0mlp` and `mamba_only_0mlp` by `>= 25%` on `k100`) AND increases `flush` (`>= 1.15`).
  - *KILL (Confound):* If `mamba_only_0mlp` at matched `pre_rmsnorm=False` ties or beats `hybrid_no_sel_0mlp` on `k100` (within `10%`), retract the Bamba `1.9×` `κ=100` claim as a `pre_rmsnorm` artifact.
- **18B-2 (`Exp 17R` Flagship Forgetting Gauge `n=3` Seeds + `Llama arm2link` Reconciliation):**
  - *PASS (Gauge Dial):* Across `n=3` deterministic adapter seeds (`42, 101, 202`) using `fit_adapter_clean` (disjoint `val`/`test`, locked `pre_rmsnorm=False`), zero-shot `λ: 1.00 → 0.80` monotonically reduces `flush` by `>= 35%` and `shC1a` by `>= 40%` while crossing Jacobian peak from Static RLS to `FF-RLS` on `>= 4/5` universes (`Llama, Qwen, ProGen2, Feynman`, reversed by `BLOOM −ALiBi`), with symmetric `RowShuffle` nulls staying `>= 0.90` on `test_l64`.
  - *PASS (Llama `arm2link` Causal Decomposition):* Across `n=3` DAgger seeds on `seed=18430`, `Direct(pre_rms=F)` beats `BusCoupled(frz32, pre_rms=T)` by `>= 2.0×` on `post_shock_rmse` AND `>= 2.5×` on `torque_mse_post` (alive-only), cleanly attributing `0.486` vs `0.105` to the `BusCoupled` bottleneck + `pre_rmsnorm` + crash pooling.
- **18B-3 (`Exp 17O` Matched-Step Symmetric-Null `n=3` Duality Check):**
  - *PASS:* At identical `1000` steps, locked `pre_rmsnorm=False` (plus `True` arm on `Mamba-2-2.7B`), and symmetric null retries across `n=3` seeds, Softmax (`Llama`, `Qwen`) maintains `κ=100` invariance (`k100/k1 <= 1.35`, `flush >= 1.05`) while `Mamba-2-2.7B` flushes shocks (`flush <= 0.88`) and solves `d=16` (`<= 0.45`), with both `Qwen RS` and `Mamba-2 no_sel` nulls at `>= 0.85` `test_l64`.

---

## 4. Parallel Vast.ai SPOT ONLY Compute Plan (Strict Low-Bid Discipline)

- **Policy:** `interruptible` (SPOT ONLY), verified hosts (`reliability >= 0.98`, `inet_down >= 2000 Mbps`, `disk_space >= 150 GB`, `cuda >= 12.4`, `amd64`), **bid `<= min_bid + $0.015` (hard ceiling `$0.32/hr` per GPU — never bid high prices that defeat spot)**.
- **SPOT Resilience:** Every runner writes atomic per-arm JSONs and supports `--resume` + live `progress.json` + automatic immediate destruction upon verified artifact pull (`vastai show instances --raw` audit).
- **4 Parallel SPOT Nodes (`~$1.00–$1.80` total estimated cost):**
  1. **`bg-spot-18a-llama`** (`1× 40–94 GB` SPOT, `~$0.17–$0.28/h`, `~75 min`): `Exp 18A` Attack #1 on `Llama-3.1-8B` (`L12–17`, `0%-MLP` + `Intact` + `InputStatsMatcher` check, `C1a`, `C2`, `1A`).
  2. **`bg-spot-18a-qwen-mistral`** (`1× 40–94 GB` SPOT, `~$0.17–$0.28/h`, `~90 min`): `Exp 18A` Attack #1 on `Qwen2.5-7B` (`L10–15`, `0%-MLP` + `Intact`, `C1a`, `C2`, `1A`) + `Mistral-7B-v0.1` (`L15–20` + `L12–17` `0%-MLP` vs `Intact`, `C1a`).
  3. **`bg-spot-18b-gauge-arm2link`** (`1× 40–94 GB` SPOT, `~$0.17–$0.28/h`, `~75 min`): `Exp 18B` `--suite exp17r_clean_n3` + `--suite llama_arm2link_reconcile` (incl. `BLOOM-560M/1.1B` `P_prev`).
  4. **`bg-spot-18b-hybrids-duality`** (`1× 40–94 GB` SPOT, `~$0.17–$0.28/h`, `~75 min`): `Exp 18B` `--suite bamba_zamba2_matched` + `--suite exp17o_matched_n3`.
