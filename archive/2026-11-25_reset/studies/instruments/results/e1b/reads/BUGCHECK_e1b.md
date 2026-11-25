# BUGCHECK_e1b: is E1b's near-zero unrelated-neuron baseline a bug? (2026-11-04)

Checker: an Opus 5.5 subagent, branch research/inst-bug. Banks read-only by absolute path in the main worktree; no model, no launch. Script `bugcheck_e1b.py` (this folder) writes `bugcheck_e1b.json`; every number below is in that JSON or in the named metrics.json. Side J, mean value, medians over 56 pairs, falls in units of a_P, unless named.

**Verdict: no bug. The cross knock-out can and does move the target on both models.** Its signed fall is near zero for two measured reasons. (a) The direct first-order cross term is near zero on all three models, Olmo included. (b) The non-direct push that carries Olmo's 0.074 is absent on Qwen and two-signed (it cancels) on gemma. None of H1 to H6 is a bug. One new finding: Olmo's windows do carry a BOS, left unwritten as on Gemma, so the BOS difference named in READ_e1b item 17a and erratum E1b-e is wrong for Olmo (item 12).

1. **H1 layer mismatch: not a bug.** `build_items_e1b.py` line 110 builds candidates only as same-layer pairs (L, a, b), and `UR.planted_unit` has one `layer` for both terms. Cross-set members at or above the pole's layer: 0 of 5,600 (u and e) on each model, Olmo included. The attribution covers layers < L only ([N, L·W]) and `ablation_dict` asserts l < L, so the job needs no layer filter and drops nothing.

2. **H2 wrong target: not a bug.** Side J reads `UR.planted_unit(p)` = a_A + λ a_B, both + poles at p's layer. The cross set is the top 50 of the O rows of the same planted unit's attribution (`instruments_e1b.py` 305 to 311). This is line for line E1's `pair_pass1` and SPEC4's `jobs/reuse_ablate.py` `planted`, which also rank the planted unit on both sides, not B alone. Checks on the banks:
   - J_terms column 0 matches the bank's a_A at J contexts to a median 3.2% (gemma) and 2.0% (Qwen); the gap is the 256-token window against the full prefix.
   - Column 1 / λ matches the bank's a_B at O contexts to 3.4% and 1.9%.
   - The terms sum to a_before within 1.5e-7, and λ = a_rank25 / b_rank25 exactly.
   - Purity is a median 1.00 on both sides (lowest 0.42, on a gemma J side).
   - J_cross = O_own and O_cross = J_own in all 4 × 56 × 3 comparisons (0 mismatches).

3. **The cross set is a working driver set.** Read on its own side O (as O_own_u), the same 50 neurons drop the target by 0.55 (gemma) and 0.66 (Qwen). That is as much as own on J (0.53 and 0.66). The ranking works for the cross set.

4. **H3 the write misses the marked token: not a bug.**
   - `replaced` writes every position ≥ start: start = 1 after a BOS (Gemma, Olmo) and 0 without one (Qwen).
   - The marked token is the row's last position (`pack`), so it is always ≥ start.
   - The post-hook assertion in `reuse_ablate.replaced` always runs. `readout` asserts one check per ablated layer per batch. E1b reads through E1's `read` unchanged.
   - Identity arm: |Δ| exactly 0 on every J side (and on 142 sides per model in metrics.json).
   - Planted gate, median |Δa_P| at dose 1 and dose 10: 0.0148 and 0.184 (gemma), 0.0039 and 0.0136 (Qwen).
   - Window lengths match: median 256 tokens; 86%, 87% and 83% of windows are full (Olmo, gemma, Qwen).

5. **The cross write reaches J's target and moves it.** The sign-free per-context change |a_P after − a_P before| / max |a_P before| is 0.037 (gemma), 0.0085 (Qwen) and 0.074 (Olmo). The signed change in the same units is 0.0031, 0.0013 and 0.059. On gemma the cross write moves the target half as far as on Olmo, but in both directions, so the signs cancel. The reader's "near zero in absolute terms" holds for the signed fall only.

6. **H5 the cross set is random in direct terms: true on all three models.** So it does not make E1b's zero inevitable. First-order fall Σ_k (a_k(x) − ā_k) c_k(x) / a_P(x), from the banked U_a and U_c (c includes r_L):

   | first-order fall | Olmo | gemma | Qwen |
   |---|---|---|---|
   | cross_u | 0.0016 | 0.0043 | 0.0016 |
   | random_u | −0.0003 | −0.0023 | 0.0009 |
   | own_u | 0.57 | 0.83 | 1.16 |
   | measured cross / first-order cross | 47× | 0.5× | 1.4× |

   Olmo's 0.074 is not the direct term. It is a non-direct push (through other positions, attention and norms), and the construction leaves room for that push on every model. Instrument check: first-order against measured own fall over pairs has Spearman 0.77, 0.77 and 0.80. With c's columns permuted (the failing input) it drops to 0.10, 0.20 and 0.17.

7. **Non-direct paths are live in the E1b pipeline.**
   - The cross set's largest-|ā| member written alone at ā moves a_P by 0.0146 against a first-order 0.0026 (gemma, 5.5×) and by 0.0029 against 0.0004 (Qwen, 7×). Olmo: 0.032 against 0.0013 (25×).
   - Gemma's top tercile (layers 23 to 33) shows a non-direct push: cross 0.033 against a first-order 0.0007. It sits at the random set's level (0.039), not above it.
   - On Olmo's layers 15 and 26 the cross push is above random: cross 0.127 and 0.100, random 0.007 and 0.042.

8. **H4 the pre-MLP norm: not a bug.**
   - The readout reads g and u from the model, so it needs no norm convention.
   - The ranking folds r_L = 1/rms(h_L) into c_g and c_u (`instruments_adapter.unit_terms`). r_L is one positive number per context, so it cannot reorder neurons within a context; it can only reweight the 12 contexts in the sum.
   - Completeness on real weights is 1.6e-3 and 1.7e-3 against a line of 1e-2 (not 1e-3). The wrong layer's columns give 0.80 and 0.53. On the dry run's tiny models, removing r_L gave 0.66 and 0.39.
   - Item 3 shows the cross set is ranked correctly.
   - Side note: gemma's Pearson of first-order against measured own fall is −0.27 because of one pair, PL08_15 (a_P near 0.02 on some J contexts; first-order 8.7, measured −0.38). Without it the Pearson is 0.87.

9. **H6 dtype: not a difference.** All three runs are bf16 (metrics.json `dtype`). The write is cast to the module's dtype and asserted in that dtype on every model.

10. **H6 index offsets: not a bug.** The bank's a is reproduced at 16 contexts of 3 poles with ratio 0.0 (the next pole's a gives 0.33 and 0.61). Item 2's a_A and a_B matches confirm each pair's layer and neuron indices on the adapter's text tower.

11. **H6 signs, λ, exclusion: not a bug.** Pairs are + poles with sign +1 on both terms. Singles map '+' to +1 (`parse_pole` index 0). B_t members in J's cross sets: 366 (gemma), 66 (Qwen) and 135 (Olmo) under u, 0 under e on all three, so the mask is applied once, to e only. Mean own/cross overlap: 0.029 and 0.008 (Olmo 0.026).

12. **BOS: the open difference is mis-stated, not a bug.** All 576 banked E1 sample prompts begin with `<|endoftext|>` (Olmo's bos_id 100257, also in the o7_t15 harvest manifest), and its full windows are 257 tokens. All 648 of Gemma's begin with `<bos>`, also 257 tokens when full. Qwen's are at most 256 tokens; two of its 648 windows start with a corpus `<|endoftext|>` separator, which is written like any other token. So Olmo and Gemma both leave a BOS unwritten, and only Qwen writes position 0. BOS cannot explain gemma's missing term. The wrong sentence "Olmo and Qwen have none" appears in READ_e1b items 17a and 21, erratum E1b-e, NEXT.md item 1 and the `figures_e1b.py` caption (line 87). The reader and coordinator should correct these; this check edits none of them.

13. **Other construction checks.** Pairs with a J and an O context in one 2,048-token chunk: Olmo 3 of 56, gemma 0, Qwen 0. Near Olmo's relative depths (layers within 2 of 5/32, 15/32 and 26/32 of each model), the cross fall is 0.003, −0.006 and 0.007 (gemma) and 0.008, 0.001 and 0.002 (Qwen), against Olmo's 0.018, 0.127 and 0.100. Neither shared prefixes nor the depth spread explains the zero.

14. **Still open: confounds of H_model, not bugs.** E1b changed two things besides the model: sides come from each neuron's own top 50 in separate documents (SPEC4 split one scan of a_plant), and poles span every layer. The model differences also include the pre-MLP norm and the members' scale. Amendment 38 skipped the Olmo slice on real weights, so E1b's item construction never ran on Olmo. The run that separates model from construction is E1b's job on Olmo-3 T_15, with items built by `build_items_e1b.py`'s rule from the harvest bank `interp_research-neurons-harvest/bank/neurons/w1/o7_t15`. That is one relaunch, about 0.3 GPU-h. No offline recomputation can stand in for it, because the non-direct term needs forwards.

15. **Scope.** This check changes no frozen number and no R5 reading. It removes "a bug in the cross arm" as an explanation. It narrows the claim to: on these two models the cross set's push on the target has no consistent sign, and on Olmo it does.
