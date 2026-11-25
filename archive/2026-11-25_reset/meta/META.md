# META: how the research and its infrastructure are run

Not what was found (each study's journal) and not incidents (`infra/**/operations/`). Three reviews, direction first, then how
the research is done, then how the infrastructure is used. One short dated entry per review, newest first: what was observed, the
cause, the one change, how the next entry checks it. Written by the `meta-review` skill.

## 2026-11-24 (02:10Z) · direction, research, infrastructure, failures · OFFTARGET closed; the mining ranked before it scrutinized

- **Previous entry's checks:** 0 of the 11 contradicted statements removed (still carried; the task stayed read-only on main).
  The first GPU run after that entry was a settling measurement for IR-B (`studies/offtarget`, branch `research/offtarget`), not
  a new line.
- **Start** (the owner's goal, 2026-11-23): "Scan, scrutinize, ask the very important questions ... and find me the gold."
- **Went:** 12 close-read agents on 48 candidates (`mining/2026-11-23/GOLD.md`): 36 rated not worth more, 3 small reports hold,
  4 leads. Then one run: OFFTARGET rule A counts (0.0667 [0.0493, 0.0778], line 0.027), rule B does not count (match 37 and
  40 of 56 against 75%); audited by a different model, no number differed (`pass2/P9_offtarget_audit.md`).
- **Research:** the run was set beside arXiv 2605.08348 before launch (SPEC §1, "differs in": the unrelated set's own level per
  checkpoint). The strongest conventional control, a random set matched closely on summed mean activation, was not in the
  run; the audit found the random arm reaches 0.76 of the unrelated set's summed mean activation, which leaves the excess
  over random unexplained. Told to the owner, narrowed after the audit, then restored as exploratory evidence by a planned analysis of the same files:
  "the control must use the same selection procedure" (`studies/offtarget/RESULTS.md`, last section).
- **Infrastructure:** brief 00:16Z → launch 00:49Z → first GPU second 00:50Z (34 min, of which build and dry run 28). One
  refused launch (`InsufficientInstanceCapacity` on a single type). Estimate 0.7 GPU-h, actual about 1.0 (four steps
  00:50Z to 01:48Z, `results/1/pipeline_status.json`).
- **Failures:** (1) launch with one instance type; (2) a JSONL reader using `.splitlines()` on text with Unicode separators
  (`studies/offtarget/scripts/verdict.py`, fixed there; 130 other `.py` files under `infra/` and `studies/` contain `read_text().splitlines()`, not checked for
  whether they read text with such separators).
- **Cause (direction):** the first mining pass ranked candidates from readers' notes and novelty searches, and the close reads
  that followed overturned the ranking. About a third of the agents went to that ordering.
- **Change (step 2, delete; not made):** the 11 contradicted statements, carried. **Change (step 3; not made):** `pg run`
  default `--type` as the list of g6e sizes that carry the same GPU; not made because `infra/aws_pg` is shared code on main.
- **Addendum, 02:35Z:** run 2 (fresh pairs, rule C frozen first) read "not separated": 0.0310 [0.0159, 0.0722] against 0.024
  (`studies/offtarget/results/2/verdict2.json`). Estimate 0.3 GPU-h, actual 1,044 s. The exploratory size from run 1 shrank on
  fresh pairs; it had been told to the owner as "about three times" and is withdrawn.
- **Addendum, 03:45Z:** COMDECIDE closed as "does not beat" (`studies/comdecide/results/2/verdict.json`, branch
  `research/comdecide`). Direction: this lead was in the first-pass notes as open and was left out of the summary; it was the only
  candidate with a practical leg and should have been run before the two OFFTARGET runs. Estimate 1.3 to 1.7 GPU-h, actual
  1,488 s (estimate high 3.5 times). Failure: attempt 1 died on a window the stored perplexity code cannot locate (known risk,
  0.17 GPU-h); the job now builds its window list from the tokenizer alone; the shared code in
  `infra/aws_pg/jobs/invariant_core_func.py` still stops on such a window.
- **Next entry checks:** whether the next run on this line includes a random arm matched within 10% on summed mean
  activation; whether any launch is refused for capacity with a single type.

## 2026-11-23 (23:06Z) · direction, research · mining pass over every study: 3 of 23 checked claims not found in the literature

- **Previous entry's checks:** K ran on Modal and its readout was committed at 11:03Z on 2026-11-14 (`2bd3a6591`), before 17:00Z.
  Minutes to first GPU second on the first hackathon run: not checked here; that run is in the iterate-hack repository.
- **Start** (the owner, 2026-11-23): "mine the most interesting, most practical, most useful but most importantly NOVEL findings".
  GPU runs in this repository since the last entry: 0. This session ran 11 readers and 5 web novelty checkers, read-only.
- **Observed** (`mining/2026-11-23/interp_research_findings.md`, `TOP.md`): of 78 candidate findings, 23 were checked on the web:
  3 not found, 18 published in part, 2 published. No finding is novel, predictive and practical at once. The two lineage arcs
  (May to August) add nothing new. 11 statements in closeouts, READMEs and public copies are contradicted by their artifacts;
  one example: `README.md` still states "2.20× against 4.4×", withdrawn by `studies/depthoff/ERRATA_2026-11-04.md` on 2026-11-05.
- **Cause:** a correction is written as a new errata or audit file, and the summary that readers open first (README, closeout,
  public copy) is left as it was. Novelty was also judged inside each study by its own search; 2 literature files missed a
  public method they re-used (`interp_research_raw/N1_…`, `N2_…`).
- **Change (step 2, delete; not made):** remove the 11 contradicted statements from the summaries. Not made because this
  session's task was read-only and `README.md` holds another writer's uncommitted edits. Carried.
- **Next entry checks:** how many of the 11 are removed; whether the first GPU run after this entry is one of the settling
  measurements listed in `TOP.md` (five cost 0 to 1 GPU-h) or opens a new line.

## 2026-11-14 (10:05Z) · direction, research, infrastructure · RLNEURONS: from neuron comparison to an audit of the RL gain

- **Start** (the owner, 2026-11-13): "a practical result, whether it's effectiveness, capability, speeding things up, or making
  them more efficient"; interpretability demos are the fallback. Path since the last entry (branch `clean-neurons`): RLN-3
  (5 models x plain / prefill / forced commit, `527a65620`), the overlap check (`847801fc9`), RLN-4 (`2693027a0`). Every run
  tests the mission's sentence (how much of base 60.4 -> RL 92.0 on MATH-500 is decoding); runs testing none: 0.
- **Told and narrowed:** a three-sample vote score (75.2) and pass@3 (81) were given to the owner and three consultant sessions;
  n13's base run and RLN-3's plain run share seeds (176 of 500 texts identical, `scratchpad/yield3b.py`). Retracted the same hour.
  The NLL pair 1.351 / 1.339 was quoted without a file and retracted earlier. Cause: numbers combined across runs with no
  check that the runs were independent draws.
- **Published:** the prefill and the 16k-against-12k length effect are in Wang 2610.06851 and the Olmo 3 paper (2512.13961
  A.6.4); the "differs in X" line (base model at equal tokens, harder set cleaned of 72 training-set problems) is in SPEC3 §11,
  dated after RLN-3's launch, not before the brief. The previous entry's check fails on the date.
- **Infrastructure:** RLN-4 decision 06:15Z -> first GPU second 09:39Z (204 min): 16 launch attempts on `g7e.2xlarge` and
  `p5.4xlarge` refused (`tasks/b9qayzslw.output`), the quota held by the study's own four RLN-3 jobs; attempt 01 then failed in
  setup (`805499dff`). Obtained `g6e.2xlarge` at about 240 tokens/s against 590 planned, so the cell that decides the next
  step (K) is not reached on AWS. JMECH: still open, not audited.
- **Change (step 2, delete; landed):** `rln4_prep.py` check 6 refuses any (model, problem, seed) pair that repeats across
  cells or equals an earlier run's, with failing inputs, and `agree()` uses the grader's equivalence test (`ace5c4807`), so
  cross-run sample counts and string-matched votes cannot be built again. Not made: a launch list that includes the L40S from
  the first attempt (shared `pg`; carried).
- **Next entry checks:** whether K ran on Modal and its readout decided the stitched-training row before 17:00Z; minutes from
  decision to first GPU second on the first hackathon run.

## 2026-11-13 (18:20Z) · direction, research, infrastructure · JMECH: seven runs, two of them landed on published results

- **Start** (`studies/jmech/SPEC2.md`, "Goal and what one experiment can reach"): "say where the paper's 'workspace' is in the
  network, in terms of components"; the owner, 2026-11-12: "we're trying to ground the J space".
- **Path** (credit 25.16 -> 20.65, `vastai show user`; notes `infra/vast/operations/2026-11-12_jmech*.md`): JMECH-1 run1/run2
  (a handle check, groundwork); E2 (components: on the goal); E3 (same heads for an inferred country: on the goal); E4 (a lens
  vector split into components: on the goal); E5 (an unlearning application: not the goal); E6 (the recipe against published
  scores). Runs testing no part of the goal's sentence: 1 (E5).
- **Published:** E5 ($0.68) reproduced hide-not-remove (Guo et al. 2410.12949 §3.2); E6 ($1.08) found the lens score LOSES to
  MAPS and the copy score in 6 of 6 cells (`studies/jmech/e6/results/run1/metrics.json` -> `categories`; MAPS 2412.11965 §4.2).
  The owner was told on 2026-11-12 that weights-only naming of heads was new; retracted after E6's literature pass.
- **Cause:** for E2 and E5 the literature pass ran beside or after the design, and "not found" from partial reads was reported as
  new. Where the pass came first (E6), it found MAPS before any GPU second and the five-model stage was never rented.
- **Failures:** the band arm re-swapped at each layer and G_ident could not see it (run1 band rows lost, $0.25; removed in run2
  by a read-back check in `run.py`). Random head sets could contain the top heads (INTERMEDIATE in E2 and E3): a defect of the
  frozen rule, still in `SPEC2.md`. The Opus weekly limit stopped E6's Stage 0.
- **Previous entry's check** (agents' accepted wiring changes, BYTEGRAFT): not checked; this session did not touch that study.
- **Change (step 2, delete):** E6's Stage 2 (four more models) and the unlearning follow-ups are dropped
  (`studies/jmech/e6/SPEC.md`, Amendment 3). Not yet done: JMECH has no journal, no closeout, no second-model read, no commit.
- **Next entry checks:** for the next line of work, the "differs in X" line against a published table, dated before the first
  brief; whether JMECH was audited and closed or left open.

## 2026-11-12 (18:25Z) · direction · the owner's correction: the product is the coordination of agents, not a join method

- **Observed:** from `route_1` on (about 14 hours) every connection was chosen by the coordinator's design and a scripted
  greedy; the builder, the reviewer and the two auditors were the only agents, and none of them chose a connection. The
  coordinator then went on tuning the join by hand (scales, layer ranges, a longer wiring, an output part on Pythia). The
  owner, 18:17Z: "our engineering goal is not to create a universal method for doing it directly but rather universal
  methods for coordinating swarms of agents to figure it out ... We're finding a way of coordinating swarms of agents to do
  it, just like cells" (`HANDOFF.md` §2 item 24). The morning entry below had already said "no agent chose a connection" and
  no step followed from it.
- **Cause:** the scoreboard named a join's accuracy, so the work climbed the join. `select_1` to `select_3` (agents as plain
  searchers tie a script, lose to a greedy with more scored sets) were read as "use the script" and not as "give the agents
  what a script cannot do".
- **Change:** the scoreboard is the swarm pointed, unchanged, at a pair it has not seen (`GRAFT.md`, "What we are building";
  step 39). The service stays as what the swarm acts on. Hand-tuning of a join stops. The hosts of step 38 are kept unseen
  for the swarm; the greedy is the comparison at equal scored specs.
- **Next entry checks:** how many accepted changes to the shared wiring came from agents; whether an agent's note named a
  cause that changed what was searched; the swarm's count beside the greedy's on Pythia.

## 2026-11-12 (16:35Z) · infrastructure and research · the owner's review of the whole flow: where the time goes

Asked by the owner: "let's do a quick review of our entire flow of work. What can be optimized, made more efficient, made more
effective, and sped up?" Measured on the 17 sessions since the seventeenth read (16.56 instance-hours;
`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`) and on `wire_3c_pythia`, `wire_3d_pythia`, `wire_2e_h` start metrics.

- **Observed, largest first.**
  (1) A held-out read with its controls took 55 minutes: 4 wirings by 360 items at 2.3 s per item (`wire_3d_pythia`, 15:27Z to
  16:22Z); the start-up estimate said 1.05 s per item, measured without a wiring.
  (2) A session takes 21 to 23 minutes from launch to ready and every code change needs a new one: about 7.5 minutes before the
  job runs, 5.6 for the fit items' states, about 7 for the two cache-equality checks and the float64 pass. At about 20 minutes
  each, 17 sessions spent about 5.7 instance-hours starting, a third of the total. Four sessions stopped at a start-up check
  (0.93) and one idled out unused (0.72).
  (3) The greedy rescored all 300 candidates at every step: 74 s per step, 43 minutes for 35 steps. The pair sweep offered 12
  of 256 donor heads because all 98,304 pairs would take 6.7 hours.
  (4) One builder on one 1,700-line file: builds run one after another (three were waiting at 16:35Z), and a small change
  took 17 minutes, 10 of them the local test run.
  (5) The coordinator: about an hour of this morning on documents; `GRAFT.md` is too large to read in one pass, which every
  context restart pays again.
  (6) The scripted search cannot read its own outputs: the closing-quote defect was found by a reader of eight decoded rows,
  2.5 hours after the search began. API spend is $4.36 of $600; no agent has searched since `select_3`.
  (7) The donor alone is above every joined system, so reaching its level has little practical value alone.
- **Changes, in code or infrastructure.**
  (1) Right counts on a list from one teacher-forced pass per item (`exact` over gold + closing is the strict rule; known
  answer 16 ties the two), decodes only for a final wiring's stored texts. (2) Fit states and passed checks stored under a
  hash of the code they depend on. (3) The greedy inside the service, rescoring only the leading candidates. These three are
  the builder's next build, ahead of the second family. (4) The service file split so two builders can work at once; local
  tests per part. (5) One committed launch command; idle stop at 5 minutes; no relaunch while the study's own sessions are
  shutting down (4 minutes lost per launch at 16:25Z). (6) A reader of decoded rows after every new best wiring; agents that
  each own a task, a host or a group of failing items, run against the service through the API from an instance. (7) A host
  much larger than the donor (Pythia 6.9B through the present adapter), on edits that need knowledge the donor lacks; whether
  it fits on one GPU beside the donor is to be checked. `GRAFT.md` keeps the state and the open builds; closed steps go to an
  archive file.
- **Next entry checks:** minutes from launch to ready; minutes for a held-out read; seconds per greedy step; the share of
  instance-hours spent starting.

## 2026-11-12 (morning) · direction · a positive signal on the separately trained host; what the build loop did

- **Start** (`studies/bytegraft/MISSION.md`): join two networks so the joined system does what the host could not get by
  re-routing what it carries, with the connections found, built and verified by LLM agents, and no end-to-end training.
- **Path since the last entry** (about 5.5 hours; one service, nine sessions): `route_1` said the join's gain on `main` is
  mostly the donor's attention weights (77 of 160 against the join's 95). `wire` made a candidate join a JSON spec. On H, 15
  host heads given F's attention weights read 76 of 160 test and 44 of 80 fresh items with no map and no training (the pairs
  chosen by a greedy search scored on 80 labelled dev items); adding `out` U, F's attention-output differences through the
  fitted map U, gives 98 and 50; H alone 12 and 6 (`studies/bytegraft/JOURNAL.md`, the `wire` entries).
- **Where the mission's sentence stands:** by its wording this is re-routing what the host carries; the routes come from
  another network at run time. It is the first internal effect of ours in a separately trained network. The joined system
  is level with the donor alone on the 160 test items (98 against 101; −0.019, −0.094 to +0.056) and below it on the 80 fresh
  items (50 against 59; −0.1125, −0.2125 to −0.0125; AUDIT i). The connections were found by a scripted greedy search that the coordinator and
  the builder set up; no agent chose a connection.
- **What the loop did:** about 30,000 scored specs and 100 decoded specs in 5.5 hours, against one question per 90 minutes
  before. Three things cost time: a start-up cache that filled the GPU, a cap of 10,000 specs, and 32 minutes of search on a
  score that was not the target (the first-departure score; fixed by `seq`, rank correlation with decoding 0.96 against 0.11).
- **Is it the next best step to audit now?** The two controls are in on the select items (S's weights 8 of 120, another
  item's 0). The repeat with decoded texts stored is running; an independent reader follows. In parallel the build moves on:
  a host of another model family (`GRAFT.md` step 32), because the method's reach is the question that changes what this is.
- **Next entry checks:** the re-read's counts against the first read; Pythia alone against Pythia with F's weights.

## 2026-11-12 (late night) · direction · the owner's correction: we are building, not studying

- **Observed:** after `select_3` the coordinator spent two audits, a recomputation of 93 intervals and 13 sentence corrections
  on whether agents beat a script by 0.06, with the GPU idle for 1 hour 47 minutes (03:55Z to 05:42Z). Nothing in that time made
  a joined system better. The owner's words (`HANDOFF.md` §2, 14 to 17): "We are engineering a novel solution"; "We are not
  testing and validating. We are inventing And building"; "engineer aggressively until we have some positive signal"; "all of
  our engineering has to be a well-oiled machine".
- **Cause:** every question was a new job with its own plan entry, frozen rule, review, journal entry and audit, about 90
  minutes from decision to GPU, so the work followed what could be measured carefully and not what would raise the number.
- **Change:** one scoreboard number (edit accuracy on the separately trained host) and a build loop: a candidate join is a
  wiring spec scored by one long-lived service in about a second (`GRAFT.md`, "How we work"). Audits, intervals and frozen
  sentences are kept for a signal that is about to be called a result. `route_1`, already running, is read as a go or no-go
  for one part of the build.
- **Next entry checks:** scored candidates per hour, and the best number on the board.

## 2026-11-12 (night) · direction · the tie was not a ceiling; the mission's own control was never run

- **Start** (`studies/bytegraft/MISSION.md`): join two networks so the joined system does what the host could not get by re-routing
  what it carries, with the connections found, built and verified by LLM agents working locally, and no end-to-end training.
- **Path since the last entry** (one run, 1.57 instance-hours by the compute record's seventeenth read): `select_3`. Greedy selection with 1,048 scored sets reads 0.469 and
  0.475 on the unseen item sets; the agents' mean with 60 scored sets 0.378 and 0.344 (+0.091, +0.131; the sentence holds in 50 of
  50 reseedings). The agents are narrowly above a script without the attention-change rankings (+0.059, +0.081, lower ends 0.006);
  a script with those rankings matches them (AUDIT h, h2).
- **Where the mission's sentence stands:** "found by LLM agents": three tests. With a cheap score that orders unseen results, a
  plain search with more scored sets is above agents, script and gradient ranking; no accuracy from the language model beyond the
  evidence table is shown. What has support is narrower: the agents found which column of the evidence mattered. "Does what the
  host could not get by re-routing": the sentence names a control, the host's own values moved along the donor's attention
  weights, and no run took it. Every join carried attention weights and values together.
- **Is another agents-against-search run the next best step?** No. Equal-budget comparisons of agents and classical search are
  published (research pass 9, C), our three runs point the same way, and the score here has a gradient.
- **Next best step:** `route_1` (`GRAFT.md` step 30), about one instance-hour: on `main`, the donor's attention weights with the
  host's values, and the reverse, against the join. If weights alone reach the join, the study's one internal join is re-routing
  by the mission's own wording, and attention weights, which are indexed by row and need no map between coordinate systems,
  become a way into a separately trained network. If they give nothing, the join adds content and the criterion is met more
  sharply than shown.
- **Alternatives not chosen:** the 7B pair (a larger copy of the same published form); agents against greedy at equal budgets.
- **Next entry checks:** what `route_1` printed, and what was changed in "State of the evidence" (1) because of it.

## 2026-11-12 (night) · research · a recount that differed was explained away; an independent method found the defect

- **Observed:** every interval since `join_1` resampled `ins_word` and `sub_word` at the same positions (the seed was the byte
  sum of the task's name; both give 869). Four pre-launch reviews, seven audits and every recomputation script passed over it,
  because each reproduced the job's intervals with the job's method. The coordinator's own recount of `select_3` gave a lower end
  of 0.006 where the job gave 0.000, and the coordinator put the gap down to a different seed. AUDIT h used independent draws,
  saw the same gap and traced it. AUDIT h2: of 57 quoted results (93 intervals), 1 printed sentence changes, 11 have an
  interval end that moves by more than 0.01, 45 are unchanged (`results/audit_2026-11-12h2/h2_table.json` `counts`).
- **Cause:** a reproduction with the same method confirms the code ran, not that the method is right; and a number that differs
  between two computations was treated as noise without measuring how large seed noise is.
- **Change (code):** a seed distinct for every task, with a local check that fails under the old rule. The audit's driver
  recomputes any run's intervals from its stored rows with independent draws (`results/audit_2026-11-12h2/`).
- **Next entry checks:** whether any later recount by the coordinator differed from a job's number, and what was done about it.

## 2026-11-12 (night) · infrastructure · the local test run and the two agent slots set the pace (`select_3`)

- **Observed:** plan entry written 00:47Z, first commit 01:30Z, launchable commit 02:18Z, launch 02:19Z: 92 minutes from decision
  to GPU, of which about 60 were three waits on a 20-minute local test run. Service: 71.5 minutes, 53 of them greedy's 1,048 sets
  at 3.0 s each, mean GPU utilization 54%. Final read: job start 5.6 minutes after launch, 24 minutes in all, utilization 45%.
  Audit, corrections and literature queue behind two agent slots; the GPU sat unused for the three hours after the read.
- **Cause:** every scored set and every decode is one forward at a time; the local test run rebuilds earlier runs' products;
  work that could overlap waits for a slot.
- **Change:** the local test run now runs one part alone (`5909c35ba`; `select_1`'s part alone 440 s, `select_3`'s still about 1,100 s). Not yet changed:
  scoring several sets in one batch (it changes the numerics, so it needs its own identity check), and the two-slot limit, which
  is the owner's rule for the laptop.
- **Next entry checks:** minutes from decision to GPU for `route_1`, and its utilization.

## 2026-11-12 (later) · direction · the stop was premature: the tie had no measured ceiling

- **Observed:** the entry below stopped the study on a tie: agents, a script and the gradient ranking all at 0.36 to 0.39 with 16
  heads. No run had measured what 16 heads can reach. A tie at the ceiling says nothing about the methods.
- **Cause:** the comparison was read without first showing it had room to separate methods (the project's own rule for
  instruments), and the coordinator closed the study on its own judgment while the standing goal says to continue.
- **Change:** one run (`GRAFT.md` step 29): greedy selection with about 900 scored sets as the reference for room, and a script
  without the ranking an agent found. The write-up stands as the record up to `select_2`.
- **Next entry checks:** whether the test had room, and what was concluded about the agent claim once that was known.

## 2026-11-12 · direction · the agent claim was tested twice; the study stops here

- **Start** (`studies/bytegraft/MISSION.md`): join two networks so the joined system does what the host could not, with the
  connections found, built and verified by LLM agents working locally, and no end-to-end training.
- **Path since the last direction entry** (five runs, about 2.4 instance-hours, each on the mission's distinctive part):
  `select_1`: two agents given a per-head evidence table and 60 scored sets chose 16 of 256 heads that read 0.394 and 0.363 on
  unseen items; search without the table 0.14; the gradient ranking 0.356. `select_2`: a fixed script with the same table and
  60 scored sets reads 0.375, and the same on fresh items (30 of 80 against the agents' 31 and 24). The previous entry's "Going"
  line called the comparison "black-box search"; that comparison had no table, which the sixth audit showed is most of the gap.
- **Where the mission's sentence stands:** (1) "does what the host could not": only where the two models share coordinates,
  and there the joined model reaches the donor's level, not beyond; across separately trained networks only a weaker form of a
  published method. (2) "found by LLM agents": agents match a script and the gradient ranking; no accuracy advantage of the
  language model is shown, and about 0.06 either way is not excluded. The script was written after watching the agents and its
  best first-round ranking is one an agent found, so what the agents may have added is that ranking; a script without it was
  not run (AUDIT g §8.1, §8.3). (3) "no end-to-end training": held throughout.
- **Is another run the next best step?** No. Each open line has its answer by a rule written before the run. Further runs on
  these models and tasks would be questions about closed results.
- **What is worth keeping:** the measurements (the split of a join into what the host's own blocks do and what goes straight
  to the output; that only the output part crosses between separately trained networks; that the evidence table with 60
  scored sets and a fitted model matches the gradient ranking, while one line of the table alone does not, 0.219 against
  0.356, AUDIT g §8.4); and the way of working (rules before runs, the conventional method in the same job, an independent
  audit of every result, failures fixed in code).
- **Next:** the independent audit of `select_2`, then a short write-up of the study. A new mission is the owner's to set; the
  one observation from this entry that bears on it: in two days nothing an agent chose beat what a short script or a gradient
  chose, and everything that worked was found by running the published method first.
- **Next entry checks:** that the write-up says only what the audits left standing.

## 2026-11-11 (late) · direction · three lines answered in one day; what is left of the mission is the agent claim

- **Start** (`studies/bytegraft/MISSION.md`): join two networks so the joined system does what the host could not, with the
  connections found, built and verified by LLM agents working locally, and no end-to-end training.
- **Path since the last direction entry** (five runs, about 3.9 instance-hours; each named its part of the mission's sentence):
  `diff_3` Run M: on shared coordinates the join reaches the donor's level and about two thirds of its gain goes through the
  host's own blocks. `diff_3` Run H and `diff_4`: across separately trained networks closed-form rotations give no internal
  effect that holds on fresh items (10 against 6 of 80). `chain_2`: the character edits do not compose at 1B. All three lines are
  closed. Nothing found is above a published method or above the donor alone.
- **What was never tested:** a connection found by an agent. Every connection in phase 2 was designed by the coordinator. Phase 1
  tested agents setting weight values and they lost to a rank-1 LoRA. The published record (research pass 9, C): no agent has
  matched a gradient baseline at installing a skill; classical search beat pure LLM agents at equal evaluations; agents won
  where they chose units and a fit set the values.
- **Is another join, map or host the next best step?** No. Those are questions about results that are closed.
- **Next best step for the mission:** one small test of the agent claim in the form where it has the best published chance:
  agents choose which of the 256 attention heads to carry on `main` (the one join with an internal part), from interpretability
  evidence and a fixed number of evaluations, against black-box search at the same number of evaluations and against the
  gradient ranking we already have. About two instance-hours. If agents do not beat black-box search there, the agent claim has
  failed in its most favourable form and BYTEGRAFT ends with a short honest write-up.
- **Alternative not chosen:** stop now and write up. Reason: it would leave the mission's one distinctive claim untested in
  phase 2 for the price of two instance-hours.
- **Next entry checks:** whether that test ran with black-box search in the same job, and what was decided from it.

## 2026-11-11 · failures · fix the cause in code, never by adding text (the owner's order)

- **Observed:** today every mistake was answered with a new written rule: about fifteen lines added to the plan's "How we size
  work", reading notes under four steps, a rule in each agent brief. `chain_1` then failed on a step that only one job file
  knew about.
- **Cause:** a rule in a document has to be read and remembered by every later session; the thing that failed is still there.
- **Change:** a failure is closed by removing its cause: change the code or infrastructure, or delete the text that caused it.
  `meta/FAILURES.md` lists only classes whose cause is still in place; rows are deleted when the code change lands. Five such
  changes are being built now (one place enters the environment, launch scripts, one wait script, bounded dry-run output,
  tracing off around the token).
- **Next entry checks:** which rows left `meta/FAILURES.md`, and which of today's written rules in the plan were deleted because
  code now enforces them.

## 2026-11-11 · direction · a day spent following one result away from the mission (BYTEGRAFT phase 2)

- **Start** (`studies/bytegraft/MISSION.md`, the goal text): join two networks so the joined system does what the host could not
  get by re-routing what it carries, "with the connections found, built and verified by many LLM agents working locally", no
  end-to-end training. The owner's first idea: an LLM merges a byte-level and a token-level model, no gradient learning.
- **Path:** the first steps (the per-word variable, the letters, one letter connector, the instrument server) were on the
  mission's parts. From `join_1` on, every run asked the next question about one working result, the attention-write join:
  where it sits, its controls, other hosts, maps between hosts. Each step was sound and each was the conventional follow-up.
  None tested a connection found by an agent; the coordinator designed every one. The line ended at proxy tuning, published.
  This is the failure `MISSION.md` names (the conventional study), in a new form: care spent on a side branch.
- **Going:** one run in flight (`diff_3`, 29 GPU-minutes) decides whether the first join is more than proxy tuning [it did not: its
  proxy tuning arm was a token-readout form; the published byte-level form is owed (`studies/bytegraft/GRAFT.md`, correction above
  (m))] [corrected 2026-11-11, AUDIT e §8.8]. A literature
  pass that returns published experiments is running for the two unpublished candidates: connections found by agents, and
  character edits that no model here has.
- **Is it the next best step?** The run in flight: yes, it settles what phase 2 holds. After it, no: another question about the
  join would not be. The next step must test the mission's distinctive part, agents finding and verifying a connection by local
  tests, against a conventional method run in the same first job.
- **Change:** each step's lines name which part of the mission's sentence the step tests (does what the host could not; found by
  agents locally; no end-to-end training). A step that tests none needs a stated reason.
- **Next entry checks:** of the runs since, how many tested a part of the mission's sentence, and which.

## 2026-11-11 · infrastructure · first measurements (BYTEGRAFT, four runs)

- **Observed** (`map_1`, `diff_1`, `diff_2a`, `diff_2b`; each run's `out/args.json` `utc`, `out/dmon.log`, `metrics.json` step
  `seconds`): launch to job start 7.1 to 8.7 minutes. Mean GPU utilization 54 to 59%: decodes run one item at a time through three
  models. Every run reloads the models (about 50 s), repeats the same known answers (about 65 s) and refits the same maps (265 to
  345 s). Brief to launch 50 and 58 minutes (`diff_2`, `diff_1`): each new question was new code in one job file (now 3,807 lines,
  dry run 2,529), a review and a fix round. The 32-vCPU quota fits four g6e.2xlarge; at most two ran at once.
- **Not measured yet:** dry-run duration; whether batched decoding is correct under the join's hooks.
- **Change:** none made yet. Candidates by expected gain: batch the decodes; store fitted maps and reuse them by gate; ask a new
  question through the instrument server when its operations suffice.
- **Next entry checks:** utilization, and minutes from decision to first GPU second, for the next run.

## 2026-11-11 · research · we re-derived a published method (BYTEGRAFT)

- **Observed:** three runs (`map_1`, `diff_1`, `diff_2`; 3.97 instance-hours) and about six hours of builds, reviews and audits
  ended at proxy tuning (2401.08565), which is published across tokenizers at the byte level (2506.14123 §4.4). The owner's outside
  check found the second paper. Eight literature passes had not.
- **Cause:** (1) the passes searched our framing and hidden-state variants, never the conventional method's name with our
  setting's properties. (2) They recorded what papers claim, not which experiments they ran, so no planned run was set beside a
  published table. (3) The conventional comparison was listed as owed since pass 7 and was run last, after two runs built on the
  new form.
- **Change:** the literature step returns each close paper's experiments (models, data, metric, numbers) and one line per planned
  run: "differs in X" or "replicates it: do not run". The strongest conventional method goes into the first run of a new line.
- **Next entry checks:** for every run since, the published experiment it was set beside before launch.
- **2026-11-11, later the same day:** repeated within hours: `diff_3` Run M was reported as above proxy tuning from a weaker form of
  the method and without the donor-alone row; caught by the coordinator's own check and by AUDIT e. Rule added: a comparison sentence
  names the method's published form and the donor-alone number beside it.
