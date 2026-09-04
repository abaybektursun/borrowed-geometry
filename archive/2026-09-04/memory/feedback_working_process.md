---
name: feedback-working-process
description: "How work runs: worktrees, scope discipline, mandatory spec/review skills, full autonomy on frozen specs, loops never self-terminate, journals on live workstreams, liveness before any status claim, GPU-h only"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 0079045b-510c-4887-89b9-5732d3607105
  modified: 2026-08-18T19:57:03.958Z
---

(Merged 2026-08-18 from twelve memories.)

**Git + scope**
1. Own worktree always (`../ntm-frozen-gemma-<name>`); ONE branch per worktree, all session work
   on it; commit specific files, never `-A`. A "missing" file is usually in another worktree —
   `git worktree list` first.
2. Stay in the assigned lane: asked for a spec, deliver ONLY the spec — no journals, code stubs,
   infra, or "shall I implement next". Finish one thing before proposing the next — no second
   lineage or registry while the active one has open deltas.

**Research lifecycle**
3. Every spec / pre-registration goes through the **research-spec skill** (13 principles + the
   Definition-of-Done checklist, audit reported honestly). Every review of executions, completion
   reports, or artifact batches goes through the **result-review skill**
   (`~/.claude/skills/result-review`; 8 phases; reverse audit is mandatory when another agent
   reviewed the same corpus).
4. Full autonomy on research specs: never ask clarifying questions — decide, record the decision
   as a pre-freeze §0.5 amendment audited against artifacts, execute. Genuine ambiguity → the
   house convention plus a frozen sensitivity row, not a question.
5. Autonomous loops never self-terminate: empty queue ⇒ fire new experiments that move the
   project; stop only on explicit user direction (or hard account failure). Schedule the next
   wakeup every turn.
6. Journals live from day one on any RUNNING workstream — append at every milestone (launch,
   gate, freeze, unblind, critic), every number citing its artifact path. Do NOT pre-create a
   journal when the task is authoring a spec; the journal starts when execution starts.

**Status + estimates**
7. Never report progress without a liveness check (`infra/aws_pg/pg_alive.sh`): cite a live
   instance ID or an artifact timestamp, never a watcher's silence — silence is not evidence of
   work. A committed fix is launched in the same turn. Every monitor gets a per-phase deadline
   AND a periodic heartbeat; a change-only watcher is silent when wedged, and silence reads as
   progress.
8. Never estimate engineering time ("~1 week", "ROI", "low lift"). GPU-hours and run counts only.

Related: [[feedback_epistemics_truth_seeking]], [[feedback_compute_policy]],
[[feedback_provenance_discipline]].
