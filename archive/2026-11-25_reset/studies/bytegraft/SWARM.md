# SWARM: many agents mapping two networks, piece by piece (version 0.3, 2026-11-12)

The owner (`HANDOFF.md` §2, items 2, 3 and 24): "let's say we have thousands of LLM agents figuring out different aspects of the
grafting ... We then need to use them in a way that allows them all to work together to combine their methods and hook these
models together." "LLMs should be low-level engineers that figure out much smaller-scale mechanistical interactions." "Our
engineering goal is not to create a universal method for doing it directly but rather universal methods for coordinating swarms
of agents to figure it out ... just like cells."

The product is this coordination. A join found by it on one pair of models is an example. The plan entry is `GRAFT.md` step 39.

## The swarm's own environment (the owner, 18:23Z; `HANDOFF.md` §2 item 25)

"The swarm needs to collect its own algos, skills, And knowledge. Only those that are truly high-leverage and help them to
coordinate and get the task done. There is a very important distinction. All of the skills and documents and everything we have
is for you. The swarm has to have an extremely different environment of context, memory, task, goal, and mission. Because they
need to coordinate."

- **The wall.** No document of this study is given to an agent: not `GRAFT.md`, not the journal, not this file, not the
  finding that attention weights cross. An agent's context holds only: the swarm's mission, the run's goal, its own task, the
  tool descriptions (what each operation does, never which one works), the library's entries in view, and the recent record.
- **Mission, goal, task** (three texts written for the agents, stored with the swarm, not with the study). Mission, the same
  for every pair: two networks are to be joined so the host does what the donor can; many agents, each seeing a small part;
  no training of the whole; work counts when another agent can build on it. Goal, per run: this donor, this host, this skill,
  the guard count to raise. Task, per agent: its territory.
- **The library** (the swarm's memory; written by agents, kept by measured use; it lives under the swarm's own prefix).
  - Knowledge: a fact with the request that shows it (the request id and its result). Not admitted without one.
  - Skill: a short procedure in words that another agent can follow, with the entry it was learned from.
  - Algorithm: a named recipe built from the tools, with parameters: lists to combine into changes, a request to send them
    to, a rule for what to keep (for example: every donor head against the heads of one host layer, keep the five largest
    gains). Any agent can run it as one tool call.
  - Ranking by votes tied to wins (the owner, 19:13Z, `HANDOFF.md` §2 item 32: "we need some kind of filtering and ranking
    system. When an agent likes a certain skill or piece of knowledge, it can upvote it using a simple upvote system whenever
    it leads to a win ... they can use this library as they want"). How the vote is cast, with the measured failure each
    rule answers (research pass 11, Q2 and Q4):
    - Before an attempt an agent names the entries it relies on. When the service measures a win (an accepted change), each
      named entry gets one upvote; when the attempt is refused, one miss. The agent does not vote after seeing the result
      (agents credit entries they did not use; wrong notes spread: a wrong peer flipped a correct answer in 62.9% of cases).
    - An entry's rank is its smoothed win rate, (wins + 1) / (wins + misses + 2), once it has a minimum number of uses; a
      raw count would favour whatever was written first.
    - An agent's wins do not count for its own entries.
    - Each agent's view holds a fixed small number of entries for its task: the highest ranked, and a few new ones with no
      votes yet so they can earn some. The rest stay stored. (Adding every experience lowered success from 67.53 to 55.48;
      skills agents wrote for themselves with no curation scored 8 to 11.5 points below no skills.)
    - Entries are added one at a time and never rewritten as a whole (a memory rewritten whole shrank and fell below no
      memory).
    - Every swarm run has a twin with the library off, at the same budget. Without it nothing says the library helps.
  - One ranking number, the win rate (the owner, 19:15Z, item 34: "actually win based would be better right?", after
    proposing ratings of novelty, truthfulness and usefulness at 19:14Z, item 33). No opinion ratings. Beside the win rate,
    two checks that are not scores:
    - Rerun: a different agent reruns the request behind an entry before it is trusted. An entry no one has rerun is shown
      as unverified; one failed rerun takes it out of view. (The win rate alone finds a false entry only after several
      agents have lost by it; agents wrote results that did not match their code into a shared record: pass 11, A15.)
    - Duplicates: at entry a simple worker compares the new entry with those held and near-duplicates are merged, so one
      idea's wins are not split (for a change, its signature is the items it turns right and wrong).
    - An agent's standing is the sum of wins that other agents had while relying on its entries. Standing, not a planner,
      moves budget between agents (life cycle, below).
- **What the coordinator still supplies:** the operations themselves (move a named quantity from a place in the donor to a
  place in the host, with a scale and, where needed, a map). Agents adding operations is a later version.

## The shape (version 0.3, 19:40Z; decided by research pass 11 and the goal of 19:19Z)

The goal: "many agents on independent pieces of the two networks, each piece with its own test, never many agents editing one
shared result; every swarm run carries two baselines at the same budget (one agent; random candidates) and a twin with the
library off." The evidence behind it (`research_pass_2026-11-12b.md`): at equal budget, many agents on one shared result do not
beat one agent or random candidates in any published control; they help where the work splits into independent pieces, each
with its own test, and they find more distinct things than isolated agents do.

**What the swarm is for.** The owner's aim is to identify generalizable compute. So the swarm's output is a map: for each
piece of the donor and of a host, what it computes and whether another network can use it, each sentence with its test. A
join is then put together from the map by a script. The script does the search, because a script wins a search with a cheap
score; the agents do what a script cannot: read outputs, state what a piece computes, design the experiment that would show
it wrong, and say what it implies for a case not yet run.

**A piece, and its own test.**
- A part of the donor (one head or one MLP): what it attends to or writes on the task; whether the hosts lose the skill
  when it is switched off (`GRAFT.md` step 40); which other parts it needs.
- A head of a host: which donor head's weights it can use (the single-pair table); what it does in the host alone.
- A group of parts that only matter together: found by an agent from its pieces' tables, tested by switching the group off.
An agent owns one piece at a time and takes it from a board of pieces not yet described. Pieces do not depend on each
other's results, so agents do not wait on each other and no agent can overwrite another's work.

**What an agent can run** (execution; all through the service, no agent code in this version).
- The tables computed once by scripts (free to read): every single pair's score; every donor part switched off alone.
- Readouts on its piece: where a head looks, row by row, on chosen items (step 37).
- Switch-offs and wirings of its own choosing, scored on its items.
- Its own text: an agent may write a new prompt (with the answer it expects) and run the donor and host on it under a
  wiring. This is what lets an agent test a cause and not only read a table: "if this head points at the word after the
  instructed one, then moving that word should move where it looks".
- Simple workers, as a service: label what went wrong in a set of answers; compare a new entry with the library.

**What counts as a win** (the library ranks by wins; the owner, items 32 to 34).
- An entry about a piece must carry a prediction for a case the agent has not run: another host, another task, or items
  it never saw. The service runs that case later, by script. The prediction lands or it does not. That is the win, and it
  is measured, not judged.
- A rerun of an entry's own experiment by a different agent is the gate before the entry is shown as trusted.
- A script's join that uses the map is the last test: the same script given only the scripts' own tables is its
  comparison.

**The two baselines and the twin** (every run, same dollars and same scored specs).
- One agent with the whole budget, working through the same pieces in turn.
- No agent: the prediction for a new case is the table's value from the old case (for a new host, the same donor head's
  best single-pair score there; for a new task, the old task's switch-off effect).
- The twin: the same swarm with the library hidden.
What would count: the swarm's entries predict the new case better than the table does and better than one agent's, at the
same budget; and on the next pair, the swarm that carries its library predicts better than its twin.

**What is built, and what is needed for the first run.**
- Built: the service with scores, counts and controls on three host families; the agent runner with budgets, logs, stops
  and library calls (`9d1d67684`); the calls for simple workers (`infra/pg/neurons_llm.py`).
- Needed: the two tables (step 40's list, and the single-pair sweeps we hold); the readout (step 37); a request that runs
  an agent's own text; the board of pieces; the prediction record and its scoring by script; entries with a prediction
  field; the two baselines in the runner.
- Not in this version: agents editing a shared wiring (`swarm_propose`), agents' own code in a sandbox, roles beyond
  mapper and rerunner, life cycle by standing. The sections below marked stage 0 describe the shared-wiring form and are
  kept as the record of what was first sketched.

**First run, when the pieces above exist.** Donor F, host Pythia, the word-edit tasks. Pieces: the donor parts that step
40's table shows matter, and the host heads the wiring uses. Held-out cases for the predictions: the same pieces on a host
of another family (step 38) and on a second task (step 36), run by script after the agents stop. Read: the share of
predictions that land, for the swarm, for one agent, for the table, and for the twin.

## How the swarm is engineered (the thinking of 18:45Z, kept; the shape above decides where it differs; the owner, `HANDOFF.md` §2 item 26)

"There are workers called via API that are very simple: given text, they output text, like judges or interpretability judges.
We still need them ... they don't need their own engineering, just the context. When I'm talking about swarms, however, they
need engineering because they need their own context, execution, and coordination. How are we thinking? I don't think we put
any thought into any of this."

**Two classes, kept apart.**
- Simple workers: one call, text in, text out, no tools, no memory. Judges ("does this request's result support this
  sentence"), describers ("what does this head attend to, from these twenty rows"), labelers ("what went wrong in each of
  these answers"), the keeper of the library (merge two entries that say the same thing). Thousands, cheap. Engineering:
  the context handed to them and a check of their output's form. Code we hold: `infra/pg/neurons_llm.py` (calls with retry
  and usage), `infra/pg/neurons_explain.py`.
- Swarm agents: a loop that acts on the two networks, keeps its own working memory, and coordinates with the others. Tens at
  first. They call the simple workers as a service.

**Why execution is the centre.** With a fixed set of operations a swarm can only search among them, and where a cheap score
exists a script wins that search: agents choosing head sets tied a script and lost to a greedy with more scored sets, three
times (`GRAFT_closed.md`, steps 27 to 29). What a script cannot do is read outputs, state a cause, and build a new
measurement or a new kind of connection. So agents running their own experiments is the core of the design, not a later
extra; the fixed operations of stage 0 are there to shake out the plumbing.

**Execution: three tiers, one GPU shared by all.**
1. Look-ups, free: tables computed once per pair by scripts (every single pair's effect on the fit items, every head's
   attention readout on a fixed item set) and described in words by simple workers. An agent reads a table row instead of
   spending the GPU.
2. Standard experiments, queued: the requests of the table below. One service process holds the models; requests are served
   in turn by requester with a quota of GPU seconds per agent; identical requests are answered from the board; weights-only
   scores from several agents are merged into one batched pass.
3. An agent's own code, sandboxed: a cell of Python run against the loaded models through a narrow interface (read a named
   quantity at a site on given items; write one at a site; run the host forward), with a time limit, no network, and no
   access to golds or to the guard, verifier, test and fresh items. One process holds the models; each agent has its own
   namespace; cells run one at a time; after each cell the process checks that no hook is left and that the weights' hashes
   are unchanged. Code we hold from phase 1: the kernel (`infra/pg/bytegraft_kernel.py`: a persistent namespace behind JSON
   lines, time limits, pause between cells), the sandbox (`infra/aws_pg/jobs/bytegraft_sandbox.py`), the single-agent loop
   (`infra/pg/bytegraft_loop.py`). They serve one agent with one kernel; the new work is many namespaces on one set of
   loaded models and the queue.
- A number from an agent's own code is not trusted by itself. A new kind of connection becomes usable by the swarm only as
  a part the service's own scorer applies, after (a) it reproduces a case with a known answer (at scale 0, or a site given
  its own quantity, the host's logits do not move) and (b) a different agent has read the code against the model's forward.
  The acceptance rule then measures it like any other part. These are the gates the coordinator uses with its builder and
  reviewer today, moved inside the swarm as roles.

**Context: what an agent sees at each turn.**
- Fixed: mission, goal, its role and task; the tools.
- Retrieved: library entries for its territory (by task, layer, head; most used by others first), the table rows for its
  sites, the recent record.
- Its own working memory: every few turns the agent writes a state note (what I know, what I tried, what next); when its
  transcript grows past a limit its context is rebuilt from the fixed part, the state note and the last turns (phase 1's
  handoff rule). It never receives another agent's transcript, only what that agent put in the library or the record.
- Its budgets, shown every turn: tool calls, GPU seconds, dollars.

**Coordination: no agent and no coordinator plans the join.**
- One shared wiring and a mechanical rule for a change (below).
- One shared library kept by measured use (above).
- A board of open problems that agents take work from: made by rule from the state (the items of a task still wrong, a
  site no agent has described, an accepted change not yet re-read, a library entry not yet checked by a second agent) and
  by agents ("I saw this, someone should check that"). A free agent takes the open problem that fits its role and has the
  fewest agents on it; a claim lapses after a set time. This replaces territories assigned by the coordinator.
- Roles, chosen when an agent starts by what the board holds most of: mapper (describes sites, fills tables and
  knowledge), fixer (items of one task), verifier (re-reads on items the proposer did not hold), integrator (looks for
  parts that work against each other, proposes removals), builder and reviewer of new parts.
- Changes that only pay together: an agent may propose a change that contains another agent's refused change, read from
  the record.
- Life cycle by a rule, not a planner: a fixed number of agents alive; when one ends, the next starts in the role the
  board needs most; a role's share of the budget follows what it lately yielded per dollar (accepted changes, entries used
  by others).

**Where it runs.** On the GPU instance: the service (models, scorer, queue, sandbox), and a supervisor process with the
agent loops (no GPU, no weights; about 150 MB each), talking through a folder on the instance's disk; everything is copied
to the run's prefix as it happens. Simple workers are called from the supervisor. Nothing runs on the laptop.

**Stages.**
- 0, plumbing: fixers and one verifier with fixed operations, the shared wiring, the rule, the library. Run on Pythia to
  see what breaks. (The sections below describe this stage.)
- 1: the tables and their descriptions; the board of open problems; roles; the queue by requester.
- 2: agents' own experiments in the sandbox; builder and reviewer roles; new parts through the two gates.
- 3: life cycle by yield; more than one GPU.
- 4: the same swarm with its carried library on pairs it has not seen (`GRAFT.md` step 38). This is the scoreboard.

**What is measured about the swarm itself.** Accepted changes per dollar and per GPU hour. The share of accepted changes
whose reason names another agent's entry. The share of experiments that repeat one already on the board. The share of
agent-built parts that pass both gates. On a new pair: the count reached with the carried library against an empty one.

**From published practice** (a quick search, 18:45Z; figures from search summaries, not from full texts; research pass 11 reads
the papers and may correct this).
- The working designs without a lead agent share two things: one artifact every agent edits and an automatic test that
  decides (a shared repository with lock files and a test suite; a program database with an evaluator). The shared wiring
  with the service's rule is that pair. A lock on claimed work with a time limit is the published way to share out tasks.
- A flat setup where every agent does everything is reported to churn, with no agent taking the hard problems. So roles
  from stage 1, and an owner for each hard problem: the board's largest open problem always has one agent whose only task
  it is.
- Agents that work independently with nothing checking them are reported to multiply errors (17 times against 4 with a
  check). So a second agent's re-read is part of every stage, not a later addition.
- A memory rewritten as a whole is reported to lose detail; one that grows by small entries is not. The library only adds
  entries and changes their place in view.
- More agents are reported to hurt on work that is sequential. The shared wiring is the sequential part here, so it must
  stay the small part: most of an agent's calls are local experiments, few are proposals. An option taken from the
  evolutionary systems, not yet decided: several wirings kept side by side (one per group of agents), with parts moving
  between them under the same rule, so that the swarm is not held at one wiring that no single change improves.

**Not yet thought through.** How many agents one GPU can feed (a standard experiment takes 0.25 to 3 s; an agent turn 10
to 30 s). What keeps the rule from stopping at a wiring no single change improves. How credit is split when a change
rests on three agents' entries. What a simple worker's wrong description costs when agents build on it, and how it is
caught. Whether roles should be fixed for an agent's life.

## What an agent is (stage 0)

One language-model loop with tools, a small territory, and a budget. It is not told which kind of connection works.
- **Item territory:** about 20 dev items of one task. Job: make them right. Read what the host writes, find the cause, try
  small changes, propose one.
- **Site territory** (version 1): one host layer or one donor head. Job: say what it does on the task, with a test for
  every sentence, as a note the others can use.
- **Verifier:** no territory of its own. Job: re-read accepted changes on items their proposer did not hold.

## What the agents share

- **The wiring W:** one spec (a list of parts, `bytegraft_wire`'s docstring), with a version number. Every agent's tools
  work against the current W.
- **The rule for a change** (enforced by the service, no agent decides it): the proposer's own right count rises by at
  least 1, and the right count on the guard list does not fall. Agents see the guard list's count, never its items.
- **The record:** every accepted change with its reason, every refused one with the counts, and short notes. Any agent can
  read it. This is how a finding on one territory changes what another agent tries.

## The requests (service side; each is one request kind in the existing store)

A change is `{"add": [part, ...], "remove": [index into W, ...]}`; either list may be empty. A `swarm_propose` reason may
name library entries by id (`uses`). Counts are right counts by
bytes from one teacher-forced pass per item (`count`'s rule). Every request names its `agent`.

| kind | in | out |
|---|---|---|
| `swarm_state` | | `version`, `wiring`, `guard` {right, items, per_task}, `territories` {name: {task, right, items}}, the last 30 `notes`, the last 20 `accepted` and 20 `refused` |
| `swarm_items` | `territory`, `n` (at most 8), `which` (wrong, right, all) | per item: `id`, the prompt's last line, `gold`, the host alone's decoded text, the decoded text under the current W (decoded once per version and kept) |
| `swarm_try` | `territory`, `changes` (at most 64) | per change: own `right` before and after, ids `turned_right` and `turned_wrong`, `seq`, or `error`; W is not changed; the guard list is not read |
| `swarm_propose` | `territory`, `change`, `reason` (one sentence: the cause the change answers) | `accepted`, `version`, own and guard counts before and after, `why_refused` |
| `swarm_note` | `text` (at most 400 characters) | `ok` |
| `swarm_learn` | `kind` (knowledge, skill, algorithm), `name`, `text` (at most 600 characters), `evidence` (a request id; required for knowledge), for an algorithm its `recipe` | `ok`, the entry's id; refused without evidence |
| `swarm_library` | `kind`, `query` (words) | the entries in view: id, name, text, use by other agents, author |
| `swarm_run` | an algorithm's id, its parameters, `territory` | the recipe's result, as `swarm_try` would give for its kept changes |
| `swarm_look` (step 37) | `territory`, `items` (at most 4), `donor_heads`, `host_heads` (at most 8 each) | per item and deciding row: for each head the row it attends most, that row's token, the weight, and the next gold token |

The service counts scored specs per agent (a `swarm_try` change is one; a `swarm_propose` is two lists). Territories, the
guard list and the verifier's list are drawn at start by a fixed seed from the dev edit items outside `check` and `select`,
by task, and stored in `metrics.json`. The test and fresh lists are never served to an agent.

## The runner (agent side; a new module, `infra/pg/bytegraft_swarm.py`)

Built for stage 0: `9d1d67684` on `research/bytegraft-hosts` (new files; its local test of 10 checks passes, each with a
failing input). Choices it fixed, which the service side follows:
- Requests go through `bytegraft_wire_client.ask`. A response is the table's `out` object at top level; lists sit under
  `results`, `items` and `entries`; a failure carries `error`.
- A library entry's kind is `entry_kind` (`kind` is the request's kind).
- The runner fills in `agent`, `territory` and `library` in every body; an agent cannot choose its territory. The
  verifier's list is a named territory (`verifier_territory`). `swarm_state.guard` includes `alone`.
- Item agents take the first territories of each task, sorted by name. An agent is done after two replies in a row with no
  tool call. Each tool result starts with its request id (so it can be cited as evidence) and ends with the calls left.
- One dollar stop for the run; no dollar budget per agent.
- Its estimate for 8 agents of 30 calls each: about $12 on the Sonnet-class model, $23 on the Opus-class, under $1 on the
  Haiku-class (from the repository's price table; up to twice that with longer replies). About 30 to 50 agents before the
  service, the store's polling or the API's rate limits bind.

- N agents, each a tool loop through the API (the backend classes of `infra/pg/bytegraft_loop.py`), each with a system
  text (its job, its territory, the tools, the rule, the budget; nothing about which part works), a budget of tool calls
  and of dollars, and a spend stop for the whole run.
- Every message, tool call and tool result of every agent is stored as it happens (one JSONL per agent under the run's
  prefix), so a reader who did not run it can recount everything.
- A scripted backend for the local test: an agent whose only move is "try every candidate, propose the best".
- Model names are checked against the API's model list at start, never written from memory.

## What is read

On a pair the swarm has seen (Pythia): the right count of the final W on the test list, beside the client greedy's from
the empty wiring at the same number of scored specs, and the host alone. Then the swarm, unchanged, on a pair it has not
seen (`GRAFT.md` step 38). Beside the counts: how many accepted changes; which notes named a cause that changed what was
tried.

## Known answers (each with an input that makes it fail)

1. One scripted agent whose territory is the fit items and whose candidates are the greedy's: the swarm's path equals the
   client greedy's path by `count`.
2. A proposal that lowers the guard count is refused; one that leaves the proposer's own count unchanged is refused.
3. The verifier's list shares no item with any territory or with the guard list; the test and fresh lists are not
   reachable through any swarm request.
4. `swarm_try` leaves W and its version unchanged.
5. No text of the study's documents is in any agent's context: the runner builds each context from the swarm's own
   prefix and the tool descriptions only, and a test searches the built contexts for marker strings of the study's files.
6. A knowledge entry without a request id is refused; an entry's use count does not rise from its own author's changes.
