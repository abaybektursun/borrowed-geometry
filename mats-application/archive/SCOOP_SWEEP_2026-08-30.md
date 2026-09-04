# MATS application scoop sweep — REPRICE line — 2026-08-30

Five parallel search agents, method per `studies/lineage/S_TIER_SCOOP_SEARCH_BRIEF.md` (kill the
claim, verify every arXiv ID at the abstract page, show queries). All IDs below were
abstract-verified by the agents unless marked [u] (search-snippet/listing only) or [body]
(detail from paper body, not abstract). RULE: re-verify any number at the paper before it
enters the application text.

## Verdicts

### Dead (already published)
| our claim | killed by |
|---|---|
| Restore unlearned knowledge with one steering vector | 2606.03291 (one direction recovers 50–90% of TOFU-unlearned knowledge); 2411.02631 (Seyitoğlu, activation steering extracts unlearned info); 2409.18025 (directional ablation restores RMU to baseline) |
| Grade unlearning methods by intervention-based recovery | 2605.24614 (Unlearning Depth Score via activation patching, 150 models, 8 methods); 2608.11408 (J-Access forecasts recovery) |
| EM is shallow / aligned model latent / cheap restoration | 2506.19823 (OpenAI: few hundred benign samples restore alignment); 2506.11618 (Soligo: one direction ablates EM); 2607.09053 (Rao: the realignment measurement is already contested) |
| Knowledge intact at t=0 after unlearning, visible in another format | 2506.07795 (Ye: "Form-Dependent Bias", ORT benchmark — QA collapses, MCQ still reads); 2510.07626 (Fan: MCQ overstates unlearning); 2505.02884 (Sun: obfuscation not removal) |
| Use likelihood readouts to audit unlearning | TOFU 2401.06121 is already likelihood-based; 2506.00688 (evals inconclusive) |
| Relearning speed separates never-knew from unlearned | Golatkar CVPR 2020 "Eternal Sunshine" [u]; 2506.06278 (Lee: never-knew-from-scratch gold control on WMDP) |

### Alive (nobody found doing it)
1. **Dual behavioral readouts during relearning** — MCQ recovers while cloze never moves.
   Closest: 2505.16831 (Xu — second readout is representational, not behavioral);
   2602.03379 (Yoon — benign relearning is syntax/format-driven; no dual readouts).
2. **Incidental fine-tune producing the full MCQ-at-chance / cloze-intact dissociation** on real
   knowledge (our W11→REPRICE result). Nearest antithesis: 2506.10236 (Jang — deliberate
   unlearning shows output≈logit agreement, no dissociation). The π0 lineage's own Knowledge
   Insulation paper 2505.23705 treats the VLM benchmark drop as real capability loss.
3. **Engineered vs incidental forgetting head-to-head on one matched recovery axis.** Both legs
   published separately (2409.18025: 10 unrelated examples restore RMU; 2311.12786: fine-tuning
   is a thin wrapper), never compared. Closest single paper: 2505.16831.
4. **The 2-D recovery surface (examples × adapter rank) as a depth measure.** 1-D budgets are
   standard (TAR 2408.00761 counts FT steps; Łucki counts examples; MemoRa 2510.03263 [u]
   motivates the rank axis); the joint sweep is unclaimed.
5. **"Natural sandbagging"** — post-training format damage mimics incapability on capability
   evals; restoration cost distinguishes absent / disconnected / deliberately hidden.
   Components exist: 2502.02180 (Hofstätter — format broke auto-eval [body]); 2405.19550
   (Greenblatt — few demos elicit password-locked capability); 2512.07810 (Taylor — behavioral
   sandbagging detection unreliable). The framing and the three-way triage are unclaimed.
6. Residual, weaker: unified restoration-cost axis across pathologies (EM/unlearning/refusal/
   incidental) — open but synthesis-flavored (2511.14017 already bridges unlearning→EM);
   constant-shift-geometry → which intervention family restores (must reconcile 2409.18025's
   projection-success counterexample).

### Position-against papers (the thesis in neighboring settings — cite, do not fight)
- **2501.13453** Zheng, ICLR 2025 — "Spurious Forgetting": continual-learning drops are task
  alignment, not knowledge; reversible; bottom-layer freezing prevents.
- **2606.06032** [u] — vision: accuracy 54.8%→0% while probes retain ~76%; classifier reset
  restores 75.7% ("accessibility collapse").
- **2309.10105** Kotha — fine-tuning suppresses, conjugate prompting recovers.
- **2606.02860** Chaudhury — forgetting = interface misalignment, toy scale.
- **2603.18353** Basu — knowledge–action gap; replacement-style steer fixed 24% (not 20%).

## Consolidated must-cite table
| ID | yr | one line |
|---|---|---|
| 2309.17410 | 2023 | Patil: "deleted" info recoverable from hidden states |
| 2311.12786 | 2023 | Jain: fine-tuning is a thin wrapper; capabilities revive in few steps |
| 2304.15004 | 2023 | Schaeffer: emergence is metric choice |
| 2305.13264 | 2023 | Hu & Levy: prompting understates knowledge vs probability measurement |
| 2402.16835 | 2024 | Lynch: eight robust-unlearning evals |
| 2402.01781 | 2024 | Alzahrani: MCQ format changes shift leaderboards |
| 2402.14499 | 2024 | Wang: first-token probs mismatch text answers >60% |
| 2406.08446 | 2024 | OLMES: CF vs MCF crossover institutionalized |
| 2407.15018 | 2024 | Wiegreffe: answer-symbol selection is a separable circuit |
| 2406.05946 | 2024 | Qi: safety alignment is few tokens deep |
| 2408.00761 | 2024 | TAR: tamper-resistance counted in FT steps survived |
| 2409.18025 | 2024 | Łucki: 10 examples / ablation restore RMU |
| 2410.08827 | 2024 | Deeb & Roger: RTT recovers 88% on held-out unlearned facts |
| 2406.13356 | 2024 | Hu: benign relearning jogs memory back |
| 2410.16454 | 2024 | Zhang: 4-bit quantization restores forgotten knowledge 21%→83% |
| 2501.13453 | 2025 | Zheng: spurious forgetting = alignment not knowledge |
| 2505.16831 | 2025 | Xu: reversible vs catastrophic regimes; suppression not erasure |
| 2506.07795 | 2025 | Ye: Form-Dependent Bias; ORT benchmark |
| 2506.10236 | 2025 | Jang: prompt attacks; output≈logit in unlearned models |
| 2506.00688 | 2025 | Feng: unlearning evals inconclusive both directions |
| 2506.06278 | 2025 | Lee: unlearn-then-distill ≈ never-knew robustness |
| 2510.07626 | 2025 | Fan: MCQ overstates unlearning vs open-QA |
| 2509.23782 | 2025 | Park: answers encoded in hidden states while MCQ fails |
| 2605.24614 | 2026 | Lee: Unlearning Depth Score via activation patching |
| 2606.03291 | 2026 | Xiang: one steering direction recovers 50–90% TOFU |
| 2608.11408 | 2026 | Song: J-Access forecasts recovery; Goodharting hides |
| 2602.03379 | 2026 | Yoon: benign relearning driven by syntax/format |
| 2603.18353 | 2026 | Basu: interpretability without actionability |
| 2506.19823 | 2025 | OpenAI: EM persona feature; cheap realignment |
| 2506.11618 | 2025 | Soligo: convergent linear EM direction |
| 2405.19550 | 2024 | Greenblatt: password-locked models; few demos elicit |
| 2502.02180 | 2025 | Hofstätter: Elicitation Game; FT most trustworthy elicitor |
| 2512.07810 | 2025 | Taylor: sandbagging auditing games |
| 2505.23705 | 2025 | Driess (π0): Knowledge Insulation — treats VLM drop as real loss |

## Flagged unverified (do not cite without pinning)
Golatkar 2020 [u]; 2606.06032 first author [u]; 2510.03263 MemoRa [u]; 2403.09613 [u];
2406.13356 abs verified but "jogging" details [body]; Hofstätter format-breakage [body];
TOFU metric names via secondary sources; OpenAI "~120 examples" figure unverified ("few
hundred" is the abstract's wording); 2607.21356, 2606.23700, 2606.09068, 2601.19231 [u].
