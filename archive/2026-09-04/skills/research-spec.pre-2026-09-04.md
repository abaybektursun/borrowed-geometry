---
name: research-spec
description: Write rigorous, top-tier research project specs and pre-registrations. Use when the user asks to draft, plan, design, harden, or review an experiment plan, pre-registration (prereg), study design, ablation/eval protocol, or research proposal — especially for ML interpretability, model evaluation, or any empirical study where conclusions must survive adversarial review. Applies strong-inference, blind-analysis, control-trinity, estimand, and provenance discipline across the full lifecycle: framing → spec → reproducible substrate → execution journal → artifacts → blind closeout. The pack is authored so that, once frozen, the research is executed fully autonomously (no human in the loop) downstream.
---

# Research spec writing

**Definitions first.** A *spec* (pre-registration) is a contract that constrains the analyst before the data is seen. It is not a to-do list. A *freeze* is the act of locking that contract into a commit — tag + SHA + UTC timestamp — before the decisive data exists.

**The one law behind everything in this file:** *a result is believable exactly to the extent that its analysis was fixed before the data arrived.* Every principle below fixes more of the analysis earlier; every gate checks that you actually did.

The bar: a spec an elite reviewer — Stanford/MIT/DeepMind/Anthropic-tier, plus an adversarial methodologist from another field — would call airtight.

**This is a playbook, not a creed.** Every principle comes with the procedure that executes it and the gate that proves it. A principle you cannot execute is decoration. Default to the simplest harness that decisively answers the question; rigor comes from discipline, not complexity.

**Global skill.** This file governs *method*. Project-specific machinery — exact paths, the compute launcher, the canonical baseline script, naming roots — lives in the project's `CLAUDE.md`/conventions; read those and bind the generic mandates here to them. Never hardcode one project's infra into this file.

## How to use it — the lifecycle

Run the phases in order. Each ends in a **gate**; do not spend the next dollar of effort before passing it.

```
Phase 0 Front-end      question → competing hypotheses → Minimum Decisive Experiment
Phase 1 Spec           the fill-in template (the contract)
Phase 2 Substrate      isolated, reproducible, no-idle harness + code provenance
Phase 3 Execute        blind runbook + live research journal + critic-before-belief
Phase 4 Artifacts      provenance, figures, on-disk organization, cite-verify
Phase 5 Closeout       unblind once → result maps to grid → retraction discipline
```

The **14 principles** are the invariants every phase enforces; phases cite them by number rather than restating them.

**Who does what.** Authoring is collaborative; execution is autonomous. Phases 0–2 — framing the question, freezing the spec, building the substrate — are done *with* the user. Once the pack is frozen, Phases 3–5 (run → artifacts → unblind) run **fully autonomously, no human in the loop.** That is a hard constraint on the author: write the pack so the downstream executor never has to stop and ask. Every fork the run will hit must already be resolved in the spec — frozen decision rules, a pre-specified response to each pre-mortem failure, an end-to-end runnable runbook, a pivot rule for blocked paths. An executor that hits an unspecified fork can only halt (wastes the run) or improvise (breaks the blind). The spec's job is to leave no such fork.

## The rigor core — 14 principles (non-negotiable)

Each principle opens with its law — one sentence you can quote without this file. The operational detail follows.

1. **Strong inference (Platt).** *Design the experiment that excludes a hypothesis, not the one that supports it.* State competing hypotheses and a crucial experiment that eliminates at least one. Write a falsification table: for each hypothesis, the observation that kills it. If no possible result could falsify your favourite hypothesis, the design is broken.

2. **Blind analysis.** *Every threshold is frozen before the real contrast is computed.* Freeze every threshold, cut, and decision rule on **control data only**. Provide an outcome-blind results template — empty tables plus a prediction grid — that gets filled *whatever* the result.

3. **Controls beat the null, not zero.** *"Better than zero" is not evidence; "better than the best achievable null" is.* Every claim needs three controls: a positive control (the instrument detects a known-present effect), a null/seed-diff baseline (the effect exceeds measurement noise), and a shuffle test (the structure collapses under permutation). Report effects against the achievable null at FDR, never against zero.

4. **Estimand discipline (ICH E9).** *Say exactly what number you are estimating before you estimate it.* The estimand is that pre-specified target, in five attributes: population, treatment/contrast, variable, intercurrent-event handling, summary measure (with CI). No fishing afterward for whichever metric looks good.

5. **Discovery/confirmation split.** *Explore anywhere; confirm once, on data the explorer never saw.* Explore freely on a discovery half; promote the top-k findings (k fixed in advance) and test them **once** on a sealed confirmation half under multiplicity control (BH-FDR). The confirmation estimate is the headline — discovery values are upward-biased generators (the *winner's curse*: whatever won discovery partly won by luck). The analyst who tunes the pipeline never sees confirmation data.

6. **Provenance-first.** *A number without an artifact behind it does not exist.* Every number points to its artifact: run id + file path + commit SHA. Never quote a baseline from prose, memory, or a prior report — recompute it from the canonical source at analysis time. Hand-transcribed numbers rot and flip conclusions.

7. **Causal claims are confirmatory; descriptive claims are exploratory.** *A correlation is a hypothesis; an intervention is a result.* A feature/direction/correlation stays a hypothesis until an intervention (steer/ablate/patch) moves the outcome past a matched-random baseline with a monotone dose-response. Label everything exploratory unless it cleared this bar.

8. **Threats-to-validity budget.** *List the ways you could be wrong before a reviewer does.* Enumerate failure modes in a table: each row = threat → effect on the result → mitigation. Report `value ± stat ± syst`. A mitigation you cannot run is **disclosed as a limitation**, never hidden.

9. **Critic-before-belief; fail-loud.** *No result is believed until someone paid to break it has failed.* An adversarial reviewer (a different model / a second person) audits each result before it is believed. Code fails loudly on bad state — never `try/except` that swallows errors, never synthetic-data fallbacks, never a null spun as "promising signal."

10. **Honest scope.** *One setting is an anecdote; say exactly which population the claim covers.* Report nulls and uninterpretable findings. Replicate the anchor at a different scale/condition to bound external validity. Pre-commit to reporting the full map whichever way it lands.

11. **Simplicity — in the most controlled setting.** *The simplest design that decisively answers the question wins; prefer the setting where one variable moves cleanly over the setting where three move together.* Name a *Minimum Decisive Experiment* a time-pressured researcher could run alone; everything else is corroboration. When an idealized/controlled probe answers the same question as an in-the-wild study, take the controlled one. No premature instruments, no abstraction for hypothetical futures.

12. **Fail-fast preflight.** *Prove the harness on a known number before trusting it on an unknown one.* Before any expensive run, reproduce one known/cached number to prove the harness is wired correctly. Gate the real contrast behind it.

13. **Instrument & code provenance.** *The spec rides on code, and code drifts; verify the code the way you verify a baseline.* Verify the substrate — exact functions, flags, file locations, key/shape counts — against the tree *at freeze*, with the same recompute-don't-transcribe discipline as #6. Name the exact instrument as an estimand attribute: which function, which forward condition, what it returns, the alignment key that makes per-unit results paired. Keep a NEW-vs-REUSED reuse ledger, every line verified. And **dry-run-validate the pure logic weight-free** — transforms, key partitions, null gates on tiny tensors; no model, no GPU — before freeze. Distinct from #12: the dry-run proves the LOGIC; the preflight proves the WIRING.

14. **Sample capture — every eval carries real data.** *A number whose real input and real output you have never looked at is a rumour.* Every readout banks, beside its score, a handful of REAL examples: the actual prompt the model saw, its actual prediction, its actual top token or decoded generation, the candidates it scored with their scores, the gold, and whether it was right — chosen as one instance the instrument scored correct and one it scored wrong, not the first n. Multi-prompt readouts bank every prompt of one instance; interventions bank the same instance read through each arm (clean, damaged, patched); dose ladders bank one per dose so the answer can be watched changing. These go in the artifact and into the writeup as a **sample report** that states its own coverage over the full roster, listing readouts with no data yet as PENDING rather than omitting them. Cost: bytes. Payoff: the failure mode this catches — an instrument that produces a plausible number while measuring something other than its name — is otherwise caught only by luck, months later, after the claims have shipped.

---

## Phase 0 — Front-end: question → Minimum Decisive Experiment

*Enforces #1, #7, #11. Most weak specs fail here, not in the statistics: the skeleton is worthless if it answers the wrong question.*

Procedure:
1. **Name the decision.** What will be done differently if the result lands one way vs the other? If a null and a positive lead to the same next action, there is no experiment worth running — stop.
2. **Build the hypothesis tree.** List the competing explanations, mutually exclusive where possible. Always include the boring one — artifact, measurement effect, confound — not just your favourite.
3. **Find the discriminator.** For each pair of hypotheses, name the single observation that points to one and away from the other.
4. **Pick the MDE.** The Minimum Decisive Experiment is the *cheapest* observation whose alternative outcomes force *different conclusions* and prune the most branches. Prefer the most controlled setting that still answers the question (#11). Name the MDE explicitly; everything else in the spec is corroboration.
5. **Pre-mortem (Klein).** Assume the result came back null or uninterpretable, and write down what killed it: a confound, no dynamic range, contamination, an out-of-distribution forward. Fold each failure into the design *now*, before writing the skeleton — and pre-specify the **response** to each (re-run, pivot to the next angle, or disclose-and-continue), so the autonomous executor downstream has an answer instead of a reason to stop.

**Gate:** the competing hypotheses make *opposite* predictions on one primary readout, and the MDE is something one person could run alone.

**Example — the whole method in five lines.**
- *Claim:* "fine-tuning deleted capability X," measured only by proxy **P**.
- *Decision:* is X lost, or is **P** broken? (this changes whether every prior result gets re-scoped)
- *Tree:* H_real (X genuinely lost) vs H_proxy (a P-format artifact; X intact under another readout).
- *Discriminator:* measure X by a second proxy **P′**, *orthogonal in format to P*, on the **same items, paired by item-id**. H_real ⇒ the same items fail on P′; H_proxy ⇒ they survive on P′.
- *MDE:* P′ on the same items. *Pre-mortem:* P′ might differ by forward condition rather than format → match the forward across P and P′.

---

## Phase 1 — The spec document (fill-in template)

*Enforces #2, #3, #4, #5, #8, #10. Thirteen sections; each is a promise, and the parenthetical names the principle it executes.*

0. **Status + provenance** — prereg/exploratory; freeze tag + commit SHA + UTC; parent docs; the provenance rule (#6).
1. **Mission tie-in, question, competing hypotheses + falsification table** (from Phase 0; #1).
2. **Estimand** — the 5 ICH E9 attributes stated explicitly + the exact instrument (function, forward condition, return, per-unit alignment key) (#4, #13).
3. **Design** — the instrument(s); the named MDE; what each extra piece *adds* (#11).
4. **Data** — manifest with content hashes + sizes; discovery/confirmation split; forward-condition parity; contamination control (#5).
5. **Controls** — positive / null / shuffle / width / seed, each gating a *specific* claim (#3).
6. **Metrics + frozen decision rules** — thresholds calibrated on control data; what each outcome means (#2).
7. **Statistical analysis plan** — bootstrap CIs on every number, FDR for multiplicity, effect-size-vs-null, stability across seeds/widths (#3, #5).
8. **Threats-to-validity budget** — the table (#8).
9. **Blind protocol + execution runbook** — strict order, gates, fail-fast preflight, unblind-once, AND the session plan (waves per session, wave-boundary stops, HANDOFF artifact spec) (#2, #12; Phase 3).
10. **Artifacts, logs, figure suite, and the sample report** (Phase 4; #14 — every readout's real input and real output, one right instance and one wrong).
11. **Pre-registered prediction grid** — filled at unblinding (#2; Phase 5).
12. **Compute budget + references.**

---

## Phase 2 — Engineering substrate (isolated, reproducible, no-idle)

*Enforces #12, #13. An experiment a stranger cannot re-run from one commit is not yet evidence. (Pineau reproducibility checklist; Gebru datasheets / Mitchell model cards for the data+model surface.)*

- **Isolation.** One experiment = its own worktree/branch. Never mutate the shared/main worktree or another experiment's state.
- **Determinism.** Pinned + logged environment; seeded RNG with the seed logged; content-hash the data and configs. Randomness that isn't logged isn't reproducible.
- **Compute.** Ephemeral, self-terminating, **zero-idle** jobs via the project's launcher; smoke-test on a tiny slice before scaling. The project's `CLAUDE.md` names the concrete launcher and paths — bind to them.
- **Reproducibility test.** A second person, given one commit SHA + the logged config, reproduces the headline number. If they can't, the substrate isn't done.

### Instrument & code provenance (the harness the spec rides on)

A spec is only as airtight as the code it assumes — and code drifts. *Building* the harness is itself a spec-validation phase: it catches what reading cannot.

- **Verify the code surface at freeze; never transcribe it.** Every signature, return shape, flag (`--x` exists/absent), key/shape count, and "function lives in module Z" is grepped against the tree at freeze. A "verified absent — must be written" must actually be grepped; a "subset-aware extension of `fn` (lines N–M)" must confirm `fn` exposes that surface today. Stale code claims rot like stale baselines — a false NEW wastes a build; a false REUSED ships a gap.
- **Instrument identity is an estimand attribute.** Name the measurement function, its forward condition, what it returns, and the alignment key that makes per-unit results paired (e.g. a per-item hash).
- **Verified reuse ledger.** Enumerate NEW vs REUSED code; verify each line against the tree before freeze.
- **Weight-free dry-run gate (before freeze).** Unit-test the instrument's PURE logic on tiny tensors — no model, no GPU; seconds on a laptop. Distinct from #12's runtime preflight: the dry-run proves the logic before any compute is spent.
- **Layering.** Keep the instrument's reusable pure core separable from run orchestration and unit-testable in isolation; the spec says where each lives.

**Gate:** dry-run logic test passes; reuse ledger verified line-by-line; reproducibility test green; the sample-capture path is exercised by the dry-run (a right instance, a wrong instance, and any generative or multi-prompt readout).

---

## Phase 3 — Execution: blind runbook + research journal

*Enforces #2, #9, #12.*

- **Runbook, strict order.** The fail-fast preflight (#12) is the *first* step — reproduce a known number on real weights before the real contrast. Then controls before contrast. Then unblind once.
- **Live research journal (the lab-notebook tradition — Faraday/Feynman).** Distinct from machine logs (`run.log`/`events.jsonl` = the execution *trace*); the journal is the *judgment* trace. Start it day one; **append at every milestone, never backfill in batch**. Each entry: `date · what changed · why · what's now open`. Crucially, **record predictions before unblinding** — a contemporaneous prediction is the strongest evidence against HARKing (Hypothesizing After the Results are Known: presenting a post-hoc story as if it were predicted) and hindsight rewriting, and doubles as blind-analysis provenance.
- **Critic-before-belief (#9).** A different model / second person adversarially audits each result *before* it is believed. Code fails loud — no swallowed errors, no synthetic fallbacks, no null spun as "signal."
- **Session-capacity contract (bounded-context executor).** An executor is a bounded-context
  process, and a pack sized beyond one context does not fail loudly — it silently collapses to
  whatever fits, and the collapse surfaces only when someone asks. Therefore: at freeze, the pack
  is PARTITIONED INTO SESSIONS (which waves/arms per session; rule of thumb — a session carries at
  most ~2 NEW instruments or ~10 arms of implement+gate+launch+score+re-derive work). A session
  may end ONLY at a wave or arm boundary, and ending one REQUIRES writing a `HANDOFF` artifact
  (ledger state, open jobs, exact next action, resume steps) — a session that ends without one is
  a defect, not an event. Every status/completion report's FIRST line is the run/unrun/parked
  count over the FULL roster, so partial execution can never read as completion. The program's
  check script enforces what it can mechanically (report headline counts; handoff present before
  a new session launches).
- **Autonomous execution (no human in the loop).** A frozen pack runs end-to-end without check-ins — the executor never pauses to ask *which threshold*, *is this good enough*, or *what now*; the frozen rules, the estimand, and the pre-mortem responses already answer those. When a path blocks (a bug, a dry GPU pool, an OOM, a null), it recovers or pivots to the next pre-specified angle and keeps going; it halts only on explicit user direction or a blocker it genuinely cannot resolve, which it documents in the journal first. Anything the run needs but cannot derive — a credential, a path, an open decision — is a **spec defect to fix before freeze**, not a runtime interrupt. (The blind protocol still holds: pivoting means moving to a *pre-specified* branch, never improvising a new rule after seeing data.)

**Gate:** the preflight reproduced the known number; the journal shows predictions logged *before* the contrast was unblinded; the frozen pack runs end-to-end with no human decision required mid-run.

---

## Phase 4 — Artifacts, provenance, figures, organization (first-class)

*Enforces #6. Nothing is reported that is not on disk with a script + input hash behind it.*

- **Samples (required, one file per cell).** `samples.json`: per readout × arm × item-set, the real
  examples of #14 — actual prompt (tail, with full length stated), actual prediction, actual top
  token/generation with its probability, scored candidates, gold, correct/incorrect. A results doc whose
  readouts have no samples is incomplete and its numbers are not quotable.
- **Artifacts.** Data manifest (path, content-hash, shape, provenance); model/checkpoint configs; machine-readable per-unit result tables (parquet/CSV); a `metrics.json` holding every number the figures cite; a `controls.json`; human `run.log` + append-only `events.jsonl`; realised compute logged per stage; an **artifact registry** mapping every figure/number → generating script + input hashes + a DISCOVERY/CONFIRMATORY tag.
- **Figure suite — effective, not decorative.**
  - Every figure illustrates a claim *independently backed by a number + CI + null* — a figure is never evidence on its own (visuals manufacture narrative as easily as prose).
  - Each panel: error bars / CI bands, the **null/baseline overlaid**, a plain-language finding in the title, a one-line "how to read," raw context in the caption, a provenance footer (run id · SHA · input hash · tag).
  - Colourblind-safe palette; **PNG for review + PDF for the paper**; `savefig(bbox_inches="tight")` so titles never clip.
  - Lead with the headline chart, then faithfulness/robustness/control panels. Every figure is critic-reviewed before synthesis.
- **On-disk organization (lineage one hop from any claim).** A canonical per-study fileset — **prereg (frozen) → journal (live) → result → figures** — with dated, consistent naming and an **index** that says what is live vs historical. The result doc links back to and fills the *frozen* prereg's prediction grid; every figure links to its registry row.
- **Cite-verify gate.** No citation enters any doc without **claim-level** verification: confirm the paper supports *this specific sentence*, not merely that the arXiv id resolves. Record the supporting quote/location. Tag each as **predicted-by** vs **consistent-with** — never inflate the second into the first.

**Gate:** every number in the writeup resolves to a registry row; every citation has a recorded claim-level check; **every readout in the results doc has real samples behind it, and the sample report states its coverage over the full roster**.

---

## Phase 5 — Closeout: unblind → result → retraction discipline

*Enforces #2, #6, #9, #10. This is where good experiments are quietly turned into bad conclusions.*

- **Unblind once.** Fill the pre-registered prediction grid 1:1, *whatever* the result. Report nulls and uninterpretables (#10). The result doc's headline is the confirmation-half estimate (#5).
- **State findings as numbered Results.** Each finding is one declarative sentence a reader can quote without the paper ("Result 2. No small k floors control."). Caveats follow in their own sentences, never woven into the claim. A null is stated in the same plain register as a positive.
- **Independence firewall.** Never adopt the comparison system's number as your own threshold/cut — importing a cross-study value as a decision boundary breaks the independence the comparison rests on.
- **No post-unblind rule swap.** Do not reinterpret a frozen decision rule after seeing the result to flip a verdict. If the rule was wrong, say so and report both readings — don't silently re-derive.
- **Post-critic regeneration.** When an adversarial review changes a verdict, **regenerate every downstream artifact** — figures and tables silently keep the pre-critic verdict otherwise. Keep every reported CI inside the frozen instrument.
- **Recompute, don't snapshot.** Conclusions live in artifacts + the current writeup; never cache a result number in prose/memory where it can rot out of sync. A wrong-sourced number is **retracted and recomputed**, not papered over.

**Gate:** the grid is filled for every pre-registered prediction (including nulls); no threshold or rule changed after unblinding without an explicit, labelled re-freeze.

**Handoff — the tandem lifecycle.** Closeout is not the end of the loop. After Phase 5, the
**result-review skill** governs the independent review pass: it re-derives the load-bearing
numbers from artifacts, runs the cannot-fail battery over the gates this spec froze, mines
what the execution never opened, and adjudicates delivery against this contract (prediction
grid, falsification table, coverage in both directions, controls per statistic, register
discipline). Its outputs are the NEXT spec's Phase 0 inputs: successor questions with named
killers → the next falsification table; forward pre-registrations → the next expectation
rows; instrument fixes → the next validity gates; blocked-with-unlock verdicts → the next
coverage map, explicitly, or they silently vanish. When the review finds a defect in the
spec itself — a gate that could not fire, a missing arm, an oversubscribed budget — that
lesson is filed as a dated amendment where the next spec author will look.

---

## Definition of done (check before declaring a spec ready)

- [ ] **Phase 0:** the decision is named; competing hypotheses make opposite predictions; a simple MDE is named; a pre-mortem folded its failure modes into the design.
- [ ] **Spec:** estimand's 5 attributes explicit with a CI; falsification table present; every threshold set on control data; outcome-blind template + prediction grid exist.
- [ ] **Controls:** each claim has its positive control, null baseline, and shuffle test; discovery/confirmation split + promotion rule (k) + FDR specified.
- [ ] **Provenance:** no baseline baked from prose — each says "recompute from <artifact> @ SHA"; every cited code signature/flag/file/key-count verified against the tree at freeze; instrument named in the estimand; reuse ledger verified; weight-free dry-run passes.
- [ ] **Substrate:** own worktree; pinned+logged env + seeds; reproducibility test green; ephemeral no-idle compute.
- [ ] **Execution:** fail-fast preflight is the first runbook step; the research journal is live and logs predictions before unblind; the frozen pack runs end-to-end **autonomously** — every fork pre-resolved, each pre-mortem failure has a response, blocked paths have a pivot rule — with no mid-run human check-in.
- [ ] **Capacity:** the roster is partitioned into executor sessions at freeze; sessions stop only at wave/arm boundaries; the HANDOFF artifact and resume steps are specified; every report headline carries run/unrun/parked counts over the full roster.
- [ ] **Artifacts:** registry + figure suite specified, each figure tied to number+CI+null; on-disk lineage (prereg→journal→result→figures) + index; every citation has a claim-level check.
- [ ] **Closeout:** independence firewall stated; post-critic regeneration + no-rule-swap committed; recompute-don't-snapshot.
- [ ] A Minimum Decisive Experiment is named and is simple.

## Anti-patterns to refuse

- Quoting baselines/results from memory, chat history, or a prior report instead of recomputing.
- HARKing — presenting an exploratory finding as if it were pre-registered; backfilling the journal after the fact.
- Thresholds chosen after seeing the real contrast; reinterpreting a frozen rule post-unblind to flip a verdict.
- "Beats zero / F1=0.5 is meaningful signal" without a null.
- Figures that assert a conclusion not separately backed by a number + CI + null; not regenerating figures after a verdict changes.
- `try/except` that hides failures; synthetic-data fallbacks; over-engineered instruments before the simple decisive one is run.
- Adding scope/abstraction the question does not require.
- A spec that needs a human decision mid-run (an unspecified threshold, an "inspect-then-decide" step, a fork the executor must escalate); halting an autonomous run on the first blocker instead of recovering or pivoting to the next pre-specified angle.
- A pack sized beyond one executor context with no session charter — scope silently collapses to whatever fits, and a "done" report buries the run/unrun count below the fold. (COPERNICUS 2026-08-17: 43 arms, one session, 6 banked — the executor stopped correctly at a wave boundary, but the spec had left it no chartered way to be anything but a single session.)
- Working on the shared/main worktree; leaving GPU idle; un-pinned/un-logged env or seeds.
- Citing a function signature/flag/key-count/file from memory instead of verifying against the tree; declaring code NEW/REUSED unchecked; a runtime-only preflight with no weight-free dry-run.
- Citing a paper unverified at the claim level; inflating "consistent-with" into "predicted-by".
- Importing a comparison system's number as your own threshold; snapshotting a result number into prose/memory.
- Stating a principle without the procedure that executes it (this skill's own failure mode).

## Voice

Write the spec so a newcomer could repeat every rule back: define each object at its first mention, one idea per sentence, each frozen rule stated so it is mechanically checkable, caveats after the claim they qualify — never woven in. Clarity is part of substance, not a compression trade-off (this skill governs *substance*, not prose compression). If the user has a frozen prereg already, add new work as a clearly-marked, dated post-freeze **exploratory** amendment with no confirmatory weight — never silently edit a frozen confirmatory plan.
