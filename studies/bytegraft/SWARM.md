# SWARM: many agents acting on one shared join (version 0.1, 2026-11-12)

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
  - Use is counted by the service: an entry is used when an accepted change names it in its reason, or when a recipe is run
    and a change from its result is accepted. An agent's context shows the entries with the most use by other agents; an
    entry with none after a set number of accepted changes leaves the view (it stays stored).
  - Between pairs: skills and algorithms are carried to the next pair; knowledge is tagged with its pair and is not.
    The count reached on a new pair with the carried library, against the same swarm with an empty one, is the measure of
    what the swarm collected.
- **What the coordinator still supplies:** the operations themselves (move a named quantity from a place in the donor to a
  place in the host, with a scale and, where needed, a map). Agents adding operations is a later version.

## What an agent is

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
