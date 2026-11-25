The finding that most changes the plan: on 2026-11-07 the wsp repository published an agent-written weight change that installs a capability the model lacked (a Claude Opus agent wrote an exact 1-to-12-digit adder as 10 new layers, 980,273 non-zero weights, into Qwen2.5-0.5B: 27.4% to 100% on 960 hidden problems, perplexity ratio 1.0008), so W1 as written in `adoptions_2026-11-08.md` ("None installs a skill the model did not have") no longer holds without qualification.

# Research pass 2 for BYTEGRAFT, 2026-11-09 (delta on pass 1 of 2026-11-08)

Pages read through WebFetch (a summarizing model reads the page); PDFs 2605.07284 and 2609.26621 as `pdftotext` text;
GitHub through `gh api`. "Full text": all of it covered. "Main body": the first 100,000 characters covered, late appendices and
references not. "Summary only": a search summary or abstract; no claim below rests on one.

## §1. Q1: which answer position the field reads when outputs agree for a prefix

No paper found defines the study's exact rule for patching between checkpoints. The nearest is Zhou 2605.07284: both models
decode greedily from one prompt, the common token is appended while they agree, and the first position where their top-1
tokens differ is the one position read. On items the donor F answers correctly, F's greedy output is the gold answer, so
that position is the same one the study's new rule picks (S's first departure from gold, teacher-forced on the gold prefix).
Under greedy decoding, the first teacher-forced departure is also S's first free-running error, since the prefixes are equal
up to it (this follows from the definitions; it is not a cited result). After that position the two readings differ.

| paper | year | arXiv id or URL | position rule, in their words | read level |
|---|---|---|---|---|
| Zhou, "Same Targets, Different Computation" | 2026 | 2605.07284 | "compare greedy top-1 predictions step by step ... The first position with different top-1 tokens defines the intervention event and the ordered token pair (t−, t+)"; on GSM8K "the first content-bearing disagreement" | full text (PDF) |
| Deiseroth et al., "Divergent Token Metrics" | 2023 | 2311.01544 | FDT: first index where the compressed model's argmax differs from the base model's greedy token, the base completion fed "in a single forward pass"; SDT counts every such index | full text |
| Du et al., "Greedy Decoding Is Not Precision-Invariant" (TMLR) | 2026 | 2609.26621 | "The First Divergence Step (t∗) is the position of the first token mismatch" between BF16 and FP16 greedy runs | full text, §3, §6.2, Fig. 1 |
| Lasy, Knees, Woltran, verbatim memorization circuits | 2025 | 2506.21588 | "divergence points"; branch comparison: the same context followed by the memorized token or by "the model's highest probability token"; metrics read at that one step | full text |
| Lin et al., "The Unlocking Spell on Base LLMs" (token distribution shift) | 2023 | 2312.01552 | aligned model's greedy output o; base model fed "q + {o1, …, ot−1}"; "base rank" η of o_t at every position; unshifted η = 1, marginal 1 < η ≤ 3, shifted η > 3 | main body |
| Qi et al., "Safety Alignment Should Be Made More Than Just a Few Tokens Deep" | 2024 | 2406.05946 | per-token KL(aligned ‖ base) at every position k, "conditioned on the harmful response prefix" | main body |
| Meng et al., "Sparse but Critical" (ICLR 2026) | 2026 | 2603.22446 | JS divergence at every position of the RL model's sequences; cross-sampling draws the other model's token where JS > ε, up to a budget k | main body |
| Sarti et al., PECoRe (ICLR 2024) | 2023 | 2310.01188 | contextual output "force-decoded in the non-contextual setting"; a score at every token; tokens "one standard deviation above the per-example mean" selected; the foil is generated on the contextual prefix | main body |
| Mondorf, Wold, Plank, "Circuit Compositions" (string-edit operations) | 2024 | 2410.01434 | faithfulness "averaged across all output tokens", and a variant read only where the two tasks' gold outputs differ | main body |
| Sun, "Circuit Stability Characterizes Language Model Generalization" | 2025 | 2505.24731 | "next-token patching": per-position KL conditioned on the expected prefix, summed over n positions; "joint-token patching": one KL over the joint n-token distribution | full text |
| Dura, Öztürk, Tekir, sequential activation patching | 2026 | 2608.22332 | metric at the first token of the final-answer span after "The answer is"; limitation: "does not fully evaluate the complete generated answer sequence" | main body |
| Fierro et al., "How Do Multilingual Language Models Remember Facts?" | 2025 | 2410.14387 | tokens generated before the object are put "in the input text to ensure that" the next token is the object's first token | full text |
| Haklay et al., position-aware circuit discovery (PEAP, ACL 2025) | 2025 | 2502.04577 | metric at "the final position T"; schemas label spans so examples of different lengths line up | main body |
| Heimersheim, Nanda, "How to use and interpret activation patching" | 2024 | 2404.15255 | single-token answers only; nothing on multi-token answers or generated sequences | full text |
| Zhang, Nanda, best practices of activation patching | 2023 | 2309.16042 | single-token answers; "STR replaces the key tokens by similar ones with equal sequence length"; nothing on multi-token answers | main body |
| Prakash et al., cross-model activation patching (CMAP) | 2024 | 2402.14811 | fine-tuned head outputs patched into the base model on the same input; "we only use single-token objects" | main body |
| Ameisen et al., circuit tracing methods | 2025 | transformer-circuits.pub/2025/attribution-graphs/methods.html | a graph is for "a target token on a particular prompt"; nothing on multi-token completions | main body (200k of 207k chars) |
| Yang et al., "The Mirage of Model Editing" (ACL 2025) | 2025 | 2502.11177 | criticizes a teacher-forced "token-level match ratio" and stopping at the gold length; WILD decodes autoregressively with a natural stop | main body |
| Inseq PR #195 (Sarti) | 2023 | github.com/inseq-team/inseq/pull/195 | contrastive attribution "can only be applied to tokens in the same positions"; `contrast_targets_alignments` pairs original and contrast indices | full text |

Summary only, cited for nothing: Kirch et al. 2511.17408 (off-policy probes); Bigelow et al. 2412.07961 (forking tokens);
Venhoff et al. 2510.07364; Feucht et al. 2504.03022; 2604.01639; He et al. 1905.10617 and Arora et al. 2204.01171 (exposure bias).

**Who reads only the first position, and who reads all.** With patching, only the first divergence: Zhou, Lasy, Dura, Fierro.
Zhou tests later positions as controls: random later disagreements from the same rollouts keep 56% of the first-divergence
interaction, the future token pair scored before the divergence keeps 3%, and a teacher-forced 8-token continuation gives
+2.71 logits against +1.50 at N = 0 (Table 8, App. E). Without per-position patching, all positions: Lin, Qi, Meng and Sarti
compute a divergence at every position; Deiseroth's SDT counts every departure; Sun's next-token patching sums the
teacher-forced KL over all positions; Mondorf reads all positions and the differing subset. No paper found patches each
position after the first divergence of a donor and recipient checkpoint.

**Known failure modes, with sources.**
1. *The first divergence between base and tuned checkpoints is often a style or format token.* Llama-2-7B against its chat
   model: 77.7% of 1,000 answers' tokens unshifted, 92.2% within the base top 3; shifted tokens were mostly "Thank", "Hello",
   "Here", "However", "cannot" (Lin §2.2). The KL is "significantly higher in the first few tokens" (Qi). Average divergence is
   higher near the start of the response (Meng). Zhou's GSM8K read uses "the first content-bearing disagreement" and excludes
   prompts without one; the text read does not define it. Here, C49 already skips the gold's leading space (1,000 of 1,200
   golds); whether the first departure lands on a quote, eos or space byte on Bolmo is unmeasured.
2. *After the first departure, free-running errors are consequences of it; teacher-forced errors are not.* "The FDT may cause
   further divergence during the iterative generation process" (Deiseroth). One flipped token changed the output length on
   24 of 59 diverged prompts, by 34 tokens on average (Du, Fig. 1b). "Teacher forcing prevents error propagation" (Yang).
3. *Teacher forcing and gold-length stopping overstate an edited model's score.* Llama-3-8B, teacher-forced against
   autoregressive: WISE 0.908 to 0.765, GRACE 0.412 to 0.036 context-guided (Yang, Table 5). Stopping at the gold length
   against a natural stop: FT-M 1.000 against 0.202, ROME 0.954 against 0.478 (Table 6). The study's `decode` stops at the gold
   length L: "Correct if L bytes are generated and equal gold" (SPEC.md `decode` row). A patch that writes the gold bytes and
   then does not stop counts as correct under that rule.
4. *A first divergence at a near tie is unstable.* "Divergence is a margin event": top-two margin at t∗ had median ≈ 1e-5 on
   diverged prompts (30 of 59 exact ties) against ≈ 5.9 on agreeing ones (TinyLlama-1.1B, GSM8K, n = 100; Du, Fig. 1a).
5. *Position misalignment.* Zhou's shared prefix "guarantees identical token IDs and positions for residual replacement";
   separate native histories give +1.51 and +1.49 against +1.68 shared. Summing effects across positions that mean different
   things can cancel them (Haklay). Contrastive attribution at mismatched positions needs an explicit alignment (Inseq #195).
6. *The first position is a local reading.* "First-divergence cross-patching measures local next-token compatibility, not
   average completion behavior" (Zhou §7). Averaging over copied positions hides the edit: the copy circuit's faithfulness on
   swap was 0.64 over the full sequence and 0.01 on the differing tokens (Mondorf §4.3.1).

**Checks Zhou ran that the study could copy** (rows in §5): patching a model's own state back into itself reproduces its
logits exactly; a random later disagreement as the comparison for the first; forcing one token at the divergence and letting
the model continue (GSM8K suffix accuracy 74.9% with the descendant's token against 71.7% with the base's, n = 1,120).

## §2. Q2: agents that edit or write weights, 2026-11-07 to 2026-11-09

| item | date | what it did | size | comparison | installs a new skill |
|---|---|---|---|---|---|
| mfaseehuddin/wsp, Track A, agent o60 ("Claude Opus, 60 passes"; version not stated) | hidden result committed 2026-11-07 21:20 UTC; site data updated 2026-11-08 | wrote an exact adder for a+b= (1 to 12 digits) as 10 new layers before layer 0 of Qwen2.5-0.5B base; 960 hidden problems, 4 prompt formats (2 unseen): 27.4% to 100%; ordinary-text check perplexity ratio 1.0008, top-1 agreement 0.9943 (`experiments/llm/results_o60.json`) | 980,273 non-zero weights changed or added (`final_log.txt`); 12 or 13 of 60 forward passes; about 268k tokens | the unedited model (0% at 9 to 12 digits); agent s60 (Claude Sonnet) 75.3%; no gradient or fine-tuning arm | yes, close: a capability the model lacked; but new layers, a designed algorithm, not taken from another checkpoint |
| XLRA/weight-space-coding, training phase | 2026-11-07 to 11-09 | two rounds of rejection-sampling fine-tuning from the unedited model (R-O) against the agent edit E: code level (32.5% against 32.3%), behind elsewhere (MATH-500 42.8% against 56.9%, IFEval 36.6% against 58.2%); GRPO learned to print the example output | E: the edit of pass 1 | RFT, GRPO | no: "The edits unlock what the model can already do" |
| Deep Gains (Arun S), "Teaching a model to say 'I don't know'" | 2026-11-08 | Opus 5.5 scaled 12 neurons of Qwen2.5-0.5B-Instruct (11 by 1.3, one by 1.6): invented answers on unknown questions 48% to 23%; known-question accuracy −4.4 points | 10,752 weights; 10 forward passes | a random same-size edit in the same tensors gave 7% of the effect; no gradient arm | no: "strengthen or redirect what a model already computes" |
| ajaygrover/weight-space-programming-stacking | 2026-11-07 | replicated Astra's Qwen3.5-0.8B loop edit (46.8% MATH-500) and stacked an Opus 5.5 edit (one direction removed from 24 matrices): 52.2% | Astra: 2 tensors, rank 1 | random edit of the same size and structure: 20 of 100; base 6 | no (loop and doubt control) |
| HomoHabilis/weight-space-programming, Exp 10 | 2026-11-07 | Opus edits of "Wait" neurons (22.1321 and others) in 4-bit Qwen3.5-4B; 95 held-out LiveCodeBench problems: thinking off 52.6% to 59.5% (p ≈ 0.05), thinking on 55.8% to 61.1% (not significant) | a few neurons | QLoRA estimated at about 28 h, not run | no (thinking control) |
| oumi-ai/weights-lab v0.5, proving ground | 2026-11-07 to 11-08 | planted copy mechanisms in GPT-2 small (redundant heads, self-repairing heads, decoy heads) to score an agent's written claim with and without the skill | four changed heads | skill arm against control arm; no results in the doc read | no (a test set) |
| Cenrax/weight-space-programming-claude | 2026-11-08 | Opus 5.5 replication: read RL policies, repaired MountainCar 0% to 100%, wrote a 9×9 Go network, named the sycophantic Gemma 3 270M fine-tune 6 of 6 from weights | up to 1.5M parameters written | PPO networks | no |
| csinva/weight-space-programming-autoresearch (iWSP) | commits to 2026-11-09 | Opus writes transformers from scratch; "All 26 Opus runs reach 100% on the hidden set" of algorithmic tasks; fresh sessions rebuild all 26 from 200-word descriptions | small | per-task baselines | no (no pretrained model edited) |
| mfaseehuddin/wsp, Track D and pure-weights chat | 2026-11-07 to 11-08 | hand-written Next-Concept-Model help-desk bot nco (Opus) 97.3% exact on 448 hidden messages; pure-weights chat 45.6% | small | NCM 12 to 17% | no |
| Butkeraites, "Can a Language Model Write the Weights?" | 2026-11-06 (before the window; not in pass 1) | LLM-written MLP scoring rules in SCIP: 0.63× default time on crew scheduling, but SCIP's pseudocost rule 0.99× | small MLPs | SCIP default, pseudocost | no |

No commits in the window: vayllon301, MaceTenth, handnet. The Takehi post is unchanged since 2 Nov; its benchmark is still being
built. Found, not read: OpenWiSH (harness, 11-06), ttm/weight-space-programming (11-04), ASPD 2609.37731 (September).

**The answer to the specific question.** Yes, one item is close. The wsp o60 graft gives Qwen2.5-0.5B exact long addition it
did not have (0% from 9 digits). It differs from W1 in three ways. It adds new layers instead of changing existing weights. It
implements a designed algorithm (carry lookahead, fixed-offset attention heads), not a skill another checkpoint learned. Its
last layer writes a vector of RMS 1e4 at each answer position that sets the output by itself (`EXPLANATION.md` group 13), and
it fires on any digits+digits= in ordinary text, at a stated cost of about 20 to 30 nats per event. W1 survives if restated: an
agent-written change to existing weights that installs a skill a later checkpoint of the same model learned, smaller than a
gradient fit at equal accuracy.

## §3. Q3: five items from pass 1's "Found, not read in full"

**Fang et al., NeuroMerging, 2503.05320 (main body).** Splits each neuron's delta into the part parallel to the pretrained
neuron's weight vector and the orthogonal rest. On T5-Large, keeping only the orthogonal part gave 58.8 total average against
58.7 for the fine-tuned models; only the parallel part gave 51.9 (Table 6). No single-task grafting. Adopt: copy F's Δ(n) for a
candidate neuron as its parallel part only (one number per row) and as its orthogonal part only. Test: C on `dev` of S plus the
parallel parts of the 300 top copy-effect neurons, against A4's 300 learned multipliers; if the parallel parts give nothing, A4
is predicted to give little.

**Mukherjee et al., "RL Finetunes Small Subnetworks", 2505.11711 (full text).** Counts entries unchanged within 1e-5 in bf16: RL
checkpoints 68.5% to 96.0% unchanged, SFT about 6% to 15% (Table 1, Fig. 1); updates nearly full rank (99.2% to 99.8%) and in
every layer and matrix except layer norm; training only the changed entries matched full training (DPO average 41.9 against
40.3); overlap across seeds 60.5% against 36.7% at random. In-distribution data drives the sparsity. Bolmo's Stage 2 trained
every parameter on 39.3B tokens with AdamW (`RESEARCH_bolmo.md` Q1). Adopt: per tensor, the count of Δ entries with |Δ| ≤ 1e-5
and of bit-equal entries. Test: if more than half of the MLP entries of Δ are unchanged, A7's learned mask is compared against
"all changed entries" at the same N, and the count bounds which mask sizes mean anything.

**Yang et al., "Word Recovery", 2603.10771 (full text).** Inputs split into single characters; a logit-lens read at each character
position recovers the word's token: maximum recovery 57.7 to 96.8 across three instruct models (Table 1). Removing the recovered
token's direction from early layers hurt multiple-choice accuracy; from late layers it did little; masking attention among one
word's characters in early layers hurt (figures only). Adopt: the same read on Bolmo's body at the edited word's last position.
Test: share of S-wrong F-right items where F's body recovers the edited word's token by body layer 8 and S's does not, against
the same share on items both get right.

**Hou, Hu, Zhang, SubTokenTest, 2601.09089 (main body).** Ten tasks over six abilities (spelling, inverse spelling, counting,
indexing, substitution, token length). A linear probe for the bag-of-characters count at the last token of Qwen-2.5-7B-Instruct
rises over the first 2 to 3 layers, then plateaus; shuffled labels give about 0.16 macro F1. No causal test. Adopt: nothing
beyond L6. Test: none proposed.

**Liu et al., "Implicit Curriculum", 2604.08510 (full text).** 91 tasks over about 20 checkpoints of nine models from 410M to 13B
(OLMo-2, OLMo-3, Amber, Crystal, Pythia): copying emerges first, then simple string operations; mean Spearman of orders .81; all
three strong inversions involve first_letter; function vectors predict held-out composite trajectories at R² .68 to .84. Adopt:
function vectors (last-position state on correctly answered prompts) for the 12 tasks in F. Test: Spearman across task pairs
between the cosine of F's function vectors for tasks i and j and the G on task j of a patch built only from task i's items.

## §4. Field terms the study's documents do not use

- first divergent token (FDT); share of divergent tokens (SDT): Deiseroth et al. 2311.01544.
- first divergence; first-divergence cross-patching; upstream-dependence interaction; raw-shared and native histories; first
  content-bearing disagreement; constrained continuation: Zhou 2605.07284.
- first divergence step; top-two logit margin; exact agreement rate; semantic agreement rate: Du et al. 2609.26621.
- token distribution shift; base rank; unshifted, marginal and shifted positions: Lin et al. 2312.01552. Shallow safety
  alignment: Qi et al. 2406.05946. Cross-sampling: Meng et al. 2603.22446.
- context-sensitive token identification (CTI); contextual cues imputation (CCI); P-CXMI; contrastive attribution; foil:
  Sarti et al. 2310.01188 and Inseq.
- next-token patching; joint-token patching: Sun 2505.24731. Position-aware edge attribution patching (PEAP); dataset
  schema: Haklay et al. 2502.04577.
- teacher-forced against autoregressive evaluation; target length truncation; WILD: Yang et al. 2502.11177.
- divergence point; branch comparison; memorization decision: Lasy et al. 2506.21588. Differing-token faithfulness: Mondorf.
- bionic circuits (wsp README); proving ground, planted mechanism, decoy, self-repairing head (oumi-ai weights-lab). RL-induced
  update sparsity: Mukherjee et al. Neuronal task vector, parallel and orthogonal components: Fang et al. Word recovery: Yang
  et al. 2603.10771. Implicit curriculum; function vectors; composition bottleneck: Liu et al. 2604.08510.

## §5. Rows proposed for `LIT_surgery.md` §9 ("what we adopt" is proposed; Fable decides)

| citation with URL and date | what it did, in one sentence | what it did that this study does not | what we adopt | the cheapest test here that would show whether adopting it helps |
|---|---|---|---|---|
| Zhou, "Same Targets, Different Computation", arXiv 2605.07284, https://arxiv.org/abs/2605.07284, v2 10 Aug 2026 [full] | At the first position where a base and a post-trained checkpoint's greedy top-1 tokens differ, crossed upstream and late layers of the two (boundary layer 19 of 32); the late stack added +2.44 logits toward the tuned token after tuned upstream state against +0.76 after base state, family-balanced interaction +1.680 over five pairs. | Controls on the position itself: random later disagreements (56% of the effect), the future pair scored early (3%), native histories, an 8-token continuation, and an exact self-patch check. | proposed: every per-item instrument also runs at one random later departure on the same item, and records the ordered pair (gold byte, S's byte) and their logit difference | Share of the top 20 copy-effect neurons shared between the first departure and a random later departure on the same 50 items, and C on `dev` of two patches built from each list at the same N. |
| Deiseroth et al., "Divergent Token Metrics", arXiv 2311.01544, https://arxiv.org/abs/2311.01544, v3 3 Apr 2024 [full] | Fed the base model's greedy completion to a compressed model in one forward pass and scored the first index where its argmax differs (FDT) and the count of such indices (SDT); FDT told pruned-lowest from random pruning where perplexity did not (Fig. 2). | Counts every teacher-forced departure, not only the first. | proposed: per item, SDT (the number of gold positions where S's teacher-forced argmax differs) beside the first departure | Share of S-wrong F-right items with SDT = 1; and C on `check` of one patch on the SDT = 1 items against the SDT > 1 items. |
| Meng et al., "Sparse but Critical", arXiv 2603.22446, https://arxiv.org/abs/2603.22446, 23 Mar 2026, ICLR 2026 [main body] | More than 83% of positions of RL outputs showed near-zero JS divergence from the base model; drawing the RL model's token at high-divergence positions in base generations took AIME24 from 8.23 to over 25 with 3.86% of tokens (Qwen2.5-32B, SimpleRL). | A decoding-time test of how many donor tokens carry the gain. | proposed: S decodes with F's byte substituted at S's first departure only, then continues greedily; the count of substitutions S needs to reach gold | Share of S-wrong F-right items S finishes correctly after one substituted byte. Near 100% says the first departure carries the item; near 0% says a patch must act at several positions. |
| Du et al., "Greedy Decoding Is Not Precision-Invariant", arXiv 2609.26621, https://arxiv.org/abs/2609.26621, 22 Sep 2026, TMLR [full, §3, §6.2] | Found that BF16 and FP16 greedy outputs part where the top-two logit margin is near zero (median ≈ 1e-5 against ≈ 5.9), and that one flip changes the rest of the output. | Records the margin at the first divergence. | proposed: S's top-two margin at the deciding row; items whose margin is below the largest logit change of A1's one-ulp state are flagged | Count of S-wrong F-right items whose deciding row flips under A1's one-ulp state; and G of the best patch on flagged against unflagged items. |
| Yang et al., "The Mirage of Model Editing", arXiv 2502.11177, https://arxiv.org/abs/2502.11177, v5 31 May 2025, ACL 2025 [main body] | Showed that teacher-forced scoring and stopping at the gold length overstate edited models: FT-M 1.000 at gold length against 0.202 with a natural stop (Llama-3-8B, Table 6). | Scores edits with a natural stop. | proposed: `decode` continues 8 bytes past L; every entry records whether the output stops (eos or closing quote) within them | For S, F and each committed patch, the share of correct items whose next bytes stop, against the same share for F; a patch below F on it is writing gold bytes without the skill's stop. |
| Mondorf, Wold, Plank, "Circuit Compositions", arXiv 2410.01434, https://arxiv.org/abs/2410.01434, v3 23 Jun 2025 [main body] | Found circuits for ten string-edit operations in a 58M seq2seq model; the copy circuit's faithfulness on swap was 0.64 over all output tokens and 0.01 on the tokens where the outputs differ. | Reads scores only where outputs differ. | proposed: any whole-answer score of a patch (KL to F, mean log-probability) also read on the edited positions only | KL(F ‖ θ) on edited positions against copied positions, for the best patch and a random patch of the same N. |
| Lin et al., "The Unlocking Spell on Base LLMs", arXiv 2312.01552, https://arxiv.org/abs/2312.01552, 2023 [main body] | Teacher-forced the base model on the aligned model's greedy output: 77.7% of tokens rank 1, shifted tokens are mostly stylistic and early. | Classifies every divergent position by token type. | proposed: the deciding row's byte class (letter, space, quote, eos, other) recorded per item | Share of first departures on Bolmo that are quote, space or eos bytes; above 10% means the rule needs Zhou's "first content-bearing" variant. |
| mfaseehuddin, *wsp* Track A, https://github.com/mfaseehuddin/wsp, `experiments/llm/results_o60.json`, 2026-11-07 [files read in full] | A Claude Opus agent wrote an exact adder as 10 new layers (980,273 non-zero weights) into Qwen2.5-0.5B: 27.4% to 100% on 960 hidden problems, perplexity ratio 1.0008. | Installs a capability the model lacked, by added layers and a designed algorithm. | proposed: W1 restated as a change to existing weights that installs a skill a later checkpoint learned; o60 cited as the nearest prior result | none: a claim change, not a measurement. |
| Mukherjee et al., "RL Finetunes Small Subnetworks", arXiv 2505.11711, https://arxiv.org/abs/2505.11711, v2 18 Dec 2025 [full] | 68.5% to 96.0% of entries unchanged within 1e-5 after RL against 6% to 15% after SFT; training only the changed entries matched full training. | Counts unchanged entries of the delta. | proposed: per-tensor count of Δ entries with \|Δ\| ≤ 1e-5 and bit-equal | Share of unchanged MLP entries of Δ; above 50% adds "all changed entries" to A7 at the same N. |
| Fang et al., NeuroMerging, arXiv 2503.05320, https://arxiv.org/abs/2503.05320, v4 10 Sep 2025 [main body] | The orthogonal part of each neuron's delta kept T5-Large at 58.8 (fine-tuned 58.7); the parallel part alone gave 51.9. | Splits a neuron's delta into a scale and a direction change. | proposed: copy effect of the parallel and orthogonal parts of Δ(n) separately | C on `dev` of S plus the parallel parts of the 300 top copy-effect neurons, against A4's fit on the same 300. |
| Liu et al., "What do Language Models Learn and When?", arXiv 2604.08510, https://arxiv.org/abs/2604.08510, 9 Apr 2026 [full] | Across about 20 checkpoints of nine models, copying emerged first and string operations next; function-vector similarity predicted held-out task trajectories (R² .68 to .84). | Predicts transfer between tasks from task representations. | proposed: function vectors of the 12 tasks in F | Spearman across task pairs between F's function-vector cosine and the G on task j of a patch built from task i only. |

## §6. Every search run (WebSearch; "ext." is extended mode)

1. activation patching multi-token answers which token position teacher forcing
2. "first divergent token" base model fine-tuned model generation interpretability
3. "first differing token" OR "first divergence" activation patching circuit language model
4. "The Mirage of Model Editing" teacher forcing evaluation overestimates editing
5. token distribution shift base vs aligned LLM teacher forcing aligned output rank of token under base model "shifted" positions
6. "Safety Alignment Should Be Made More Than Just a Few Tokens Deep" per-token KL aligned base first tokens
7. PECoRe context-sensitive token identification contrastive forced decoding KL per position Sarti
8. "Position-aware" automatic circuit discovery variable length examples schema positions Haklay
9. circuit discovery multi-token output generation "all answer tokens" metric sum log probability teacher forced completion attribution
10. off-policy vs on-policy text interpretability activations teacher-forced on another model's output changes internal mechanism probes steering 2025 2026
11. memorization circuits divergence point where model stops reproducing memorized text activation patching 2506.21588
12. mechanistic interpretability character manipulation task LLM circuit insert delete substitute letters spelling patching neurons 2025 2026
13. "Base Models Know How to Reason, Thinking Models Learn When" hybrid model steering which token positions
14. multi-digit addition LLM activation patching each answer digit position teacher forced previous digits carry mechanism
15. "forking tokens" OR "critical tokens" base versus fine-tuned model token-level divergence where outputs first differ reasoning
16. Inseq contrastive attribution contrast_targets alignment different length generations "contrast_targets_alignments"
17. causal tracing "first token" of multi-token object answer limitation factual recall patching "multi-token" entities evaluation
18. ACL 2025 mechanistic analysis knowledge recall real-world question answering multi-token answers "single-token" prior work later answer tokens
19. "teacher forcing" "activation patching" sequence answer each token position mechanistic interpretability arXiv
20. "Promote, Suppress, Iterate" one-to-many factual queries later answers teacher forcing positions mechanism
21. "Dual-Route Model of Induction" concept induction heads token induction heads copying multi-token words Feucht
22. transformer circuit copy sequence with one modification "copy" task edit position interpretability string reversal sorting circuit generated output each position
23. "first token where" two checkpoints OR "two models" disagree greedy decoding activation patching mechanism 2026 arXiv (ext.)
24. "exposure bias" OR "teacher forcing" interpretability circuit differs between teacher-forced and free-running generation mechanism analysis
25. Minder crosscoder chat-tuning "sparsity artifacts" KL divergence chat base model token positions first tokens template tokens fraction closed
26. "first incorrect token" OR "first error token" logit difference interpretability patching language model generation
27. path patching autoregressive generation multiple output tokens later positions circuit "generated tokens" sequence-level metric limitations
28. model diffing base fine-tuned "first token" where completions diverge prefix forcing "prefill" base model with fine-tuned output recovers behavior
29. "weight-space programming" LLM agent writes weights November 2026 (ext.)
30. LLM agent edits model weights directly installs new skill without gradient descent github November 2026 (ext.)
31. "hand-written weights" OR "LLM-written weights" OR "weight surgery" Claude Opus language model neurons edit capability 2026 (ext.)
32. arXiv 2611 LLM agent writes neural network weights language model new capability "weight-space" paper November 8 2026 (ext.)
33. "Interpretable weight-space programming builds transparent transformers and brain encoding models"
34. Takehi weight-space programming benchmark harness released follow-up skill installation Qwen agent edit adds capability (ext.)
35. weight-space programming replication results LessWrong OR "Hacker News" OR substack agent edited weights new skill November 7 2026 (ext.)
36. "skill" installed by editing weights language model agent "did not have" OR "never had" weight-space programming critique new capability test (ext.)
37. Goodfire research November 2026 new post neurons weights editing agent (ext.)
38. "weight patching" OR "dynamic weight grafting" OR "skill localization" neurons checkpoint transfer arXiv November 2026 (ext.)
39. LLM weight surgery skill installation agent neurons language model "Opus 5.5" OR "Fable 5.1" edits weights results November 2026 (ext.)
40. "model diffing" OR "parameter decomposition" OR "keystone neurons" OR "super weights" new paper November 2026 neurons fine-tuning delta (ext.)

`gh api` reads (metadata, commits since 2026-11-06, raw files) of 19 repositories: wsp, XLRA, vayllon301, MaceTenth, handnet,
oumi-ai/weights-lab, Cenrax, csinva, ajaygrover, HomoHabilis, vukrosic, Dh-Van, OpenWiSH, ttm, Hammad-Anjum, KidIkaros,
RikiyaT/lm_understand-logs, di37, brighterr/awesome-weight-space-programming (last commit 2026-11-03). Direct fetch: the Takehi post.
