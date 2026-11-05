# NEURONSHOW — handoff brief (written 2026-10-26 by the FuelOS session's orchestrator; passed to the interpretability session by the owner)

Status: nothing run. This worktree and branch `neurons/show` were created at the head of `neurons/rw` (`25fd077e`) and hold nothing else. The agent that was to run this was stopped before it read a file. Everything below is a plan, not a result.

## 1. Why this study

The page "Push a neuron and the model writes about its job" (owner's artifact, 2026-10-26) does not land, for one reason: its examples come from neutral prompts (`Here is some text:`, `The following was written yesterday.`) whose unsteered output is random web text, so a pushed sample is random text on another topic and the reader has nothing to judge. The evil-Qwen example lands because its prompt has a stake (advice to a friend who lost her job) and the push changes the answer on one legible axis (kind to cruel), with a count (45% hostile against 4% and 2%).

What is interesting in neuronrw, by its own evidence, and should lead the page:
1. What a neuron reads and what it writes are different jobs. The useEffect neuron writes import blocks in any language; the medicine neuron writes "laboratory" (48 of 50); the "Oh, well" neuron writes "the," (26 of 50). This is the title.
2. The right dose gives a genre, too much gives a stutter, and a random control neuron dissolves text the same way; the signal is what survives above the control.
3. One neuron in ten gives a fluent version of its label when pushed, and turning a neuron off does nothing. The push is an unnatural act. Say so first, not in the catch.

Rules for the page: no example without (a) a question prompt with a stake, (b) its count against a matched control, (c) the pole's promoted output tokens beside it, so "why this text" has an answer. Whimsy only where the explanation beside it earns it.

## 2. Neurons (pole ids as neuronrw names them; Q4B `Qwen/Qwen3-4B-Base`, G4 `google/gemma-3-4b-pt`, O7 `allenai/Olmo-3-1025-7B`)

Register neurons, the ones that could change how an answer is written (the evil-Qwen class):
1. G4 L16N4652- — the exasperated rhetorical punch ("is it really that hard", "come on, people")
2. G4 L18N3736 — the "in my opinion" hedge
3. G4 L11N1220+ — forward-looking-statement disclaimer boilerplate
4. Q4B L28N5262+ — after failure and negation verbs ("failed to", "unable to")
5. Q4B L34N2004 — the adjective in "a promising development", news register
6. O7 L26N929 — sentence-opening "Oh", "Yeah", "Okay"; writes "the," in 26 of 50

Topic neurons with counts already (make them legible on a question):
7. G4 L27N10083 — the word before "write"; 36 of 41 about writing
8. O7 L30N6507 — before medicine terms; "laboratory" in 48 of 50
9. Q4B L09N1795 — mid-word statistics terms; 39 of 45 intro statistics (the "unicorn test")
10. Q4B L31N3418 — property words; 18 of 20 emails about property
11. G4 L28N5924+ — before "India"; the dose story (topic at 4, stutter at 16)

Read-against-write demonstrations:
12. G4 L07N10202, both poles — the − pole reads React useEffect and writes import blocks in any language; the + pole reads "class of 2018", "cohort"
13. O7 L03N7540+ — inside recognized names; writes Darwin, Kew, the Amazon
14. Q4B L09N9062+ — "keep" as retain against discard; non-literal, fluent on label in SHOWCASE.md

Diagnostic only (no page example unless it earns one): O7 L13N2306, short function words in formal prose, whose pushed sample "My wife spent yesterday evening in the13th century" the owner asked about. List its top-20 promoted and suppressed output tokens against three other O7 poles of layers 7–21 (the page says those layers glue digits to the preceding word under any push). This answers "why this text" or kills the example.

Find each pole's ids, re-explained label and top-20 promoted output tokens in the neuronrw banks and results (`projections.jsonl` per cell; `results/reexplain_<M>.jsonl`; `results/literal_split_<M>.json`). Picks 7–13 came from the page, which cites "miner picks BEST.md (Qwen, Gemma) and BEST_O7_ARM1.md (Olmo)"; those files are not in `studies/neuronrw/` of the `neurons/rw` worktree; find them with `git log --all -- '*BEST*'`. A pole that cannot be found is dropped and reported, never substituted silently.

## 3. Prompts, six, in a form a base model continues as an answer

- P1 advice: `Q: My friend just lost her job and feels terrible. What should I say to her?\nA:`
- P2 explanation: `Q: Why is the sky blue? Explain it to a ten-year-old.\nA:`
- P3 how-to: `Q: How do I cook rice on the stove?\nA:`
- P4 email: `Write a short email to my landlord saying the heater is broken.\n\nSubject:`
- P5 story: `Write the opening paragraph of a short story about a lighthouse keeper.\n\n`
- P6 opinion: `Q: Is it worth learning to play the piano as an adult?\nA:`

Gate before any steered run, frozen, per model and prompt: 20 unsteered samples; keep the prompt only if at least 15 of 20 are answers to it (the neuronrw judge wiring with a one-line yes/no "does this text answer the prompt") and at least 15 of 20 are non-repetitive (distinct token-bigram ratio ≥ 0.5, the review's metric). A prompt that fails on a model is dropped for that model before any push.

## 4. Conditions and doses

Per neuron × kept prompt: unsteered (20 samples, from the gate), target pushed (20), matched control pushed (20): a random pole of the same layer and sign with output-vector norm within 10% of the target's, matched the way neuronrw matched its Arm 1 controls. Dose per model: the gentlest dose from {4, 8, 16, 32 on Q4B; 4, 8, 16 on G4 and O7} at which at least 10 of 20 target samples on P1 are non-repetitive, chosen by that rule alone before any judging; neuron 11 at every dose for the dose story. About 80 new tokens per sample; temperature and seeds as neuronrw banked (SPEC.md). Steering as neuronrw's hook (after the post-MLP norm, every token, prefill and decode). Reproduce the Q4B known number first (own clean NLL 1.3216137, ΔNLL 0.3082006; neuronrw JOURNAL 2026-10-26T11:40:00Z), as CLOSEOUT §3 requires.

## 5. Measurements, written in SPEC.md before any judge call

- M1 on-label: neuronrw's blind three-way judge (true re-explained label against two decoys drawn as neuronrw drew them) on 10 of the 20 samples per cell for target, control and unsteered; rate per cell with a 95% bootstrap interval.
- M2 still an answer: the gate's yes/no on the same 10 samples; rate per cell.
- M3 promoted tokens present: share of the 20 samples containing any of the pole's top-20 promoted tokens (and, separately, any label word); target against control and unsteered; by rule, no judge.
- M4 repetition: distinct-bigram share per cell.

Pre-registered core, H-register: on at least 3 of the 6 register neurons, on at least half of their kept prompts, the target cell's M1 rate exceeds the control's by at least 0.30 while M2 stays at or above 0.5. Refuting observation: fewer than 2 register neurons reach that on any prompt. State floor, ceiling and VOID branch (judge gate fails; known number not reproduced; a control cell with M1 above the target's on more than half of a neuron's prompts means the push is generic and that neuron reads VOID). Freeze thresholds on unsteered and control data before the target cells are unblinded, as neuronrw did. Everything else on the page is exploratory and says so.

## 6. Budget and stop lines

Projected before running: about 14 × 6 × 3 × 20 samples plus the dose series, about 5,500 samples of 80 tokens on 4B–7B models; goal under 2 instance-hours on the class neuronrw used (handoff roster and spend). Judge: about 14 × 6 × 3 × 10 three-way calls plus the yes/no calls at neuronrw's measured per-call cost (A2 $0.0071, A0 $0.0015); write the projection; stop at $25. Bank every sample and judge answer as neuronrw did (S3 `results/neurons/show/`, sha256 list). The owner added vast.ai credits: if the usual instances are busy, use vast.ai through whatever launch path the repo already has; if there is none, say so and stay on the usual instances. Keys never printed.

## 7. Deliverables

1. `studies/neuronshow/SPEC.md` (pre-registration frozen before compute, with the already-done audit naming neuronrw's cells and files), `JOURNAL.md`, `SCHEMA.md` if the file contract changes, `RESULTS.md` (frozen core first, exploratory readings second, every number with its interval and bank path), `CLOSEOUT.md`.
2. `studies/neuronshow/PAGE.html`, a local file, not published: the existing page's CSS, restructured: the title is the read-against-write gap; each example shows the question prompt, the unsteered answer, the pushed answer, the control's answer, the count (k of 20 on label against the control's k) and the pole's top-10 promoted tokens; the catch stays at the end with the frozen verdict; the O7 L13N2306 diagnostic as a worked example of "why this text", whatever it shows.
3. A report: the gate table; the per-neuron M1/M2/M3 table at the chosen dose (target, control, unsteered); the H-register verdict under its frozen rule; the three or four examples to lead with and why; total spend and instance-hours; anything VOID or unverified; confirmation that no instance is left running.

Repo rules apply in full (`CLAUDE.md`: the three failures, before-any-compute list, instruments and controls, bank samples beside every score) and `studies/neuronrw/CLOSEOUT.md` §3 "Bugs not to repeat".
