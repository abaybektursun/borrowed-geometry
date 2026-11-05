# SPEC11 build notes (worker, 2026-11-02)

Branch `research/sharedbirth`. Built: `infra/aws_pg/jobs/reuse_sharedbirth.py`, `infra/aws_pg/steps/reuse_sharedbirth.json`,
`studies/reuse/scripts/verdict_sharedbirth.py`, `infra/aws_pg/jobs/reuse_dryrun_sharedbirth.py`. SPEC11 is not edited. Four points where the
spec, the brief and the data do not line up. Each is built as described below and can be changed in one place.

## 1. The K existence rule: the brief keeps one K that §2 drops

The brief's wording: a K exists when every carrier whose role is J has birth at or before t_b(J), *or the K is an O\* of a carrier*.
§2's wording: a K exists when "its own case's birth is at or before t_b(J)"; "K born later are excluded". §5's existence gate has the failing
input "a K born after t_b(J)".

The two readings differ on one K in the real list:

- case `L09N10681+:c0` (primary, t_b = T_11), K = c4.
- c4's own case `L09N10681+:c4` was born at T_12, after T_11.
- c4 is also the O\* of `L09N10681+:c6` (born T_13). So the brief's "or an O\* of a carrier" clause keeps it.

Under the brief's wording the list holds a K that the items date after t_b(J). That K is exactly §5's failing input, so the existence gate would
fail on the real input. The job and the verdict therefore follow §2: K's own case's birth decides, and a K with no own case (only an O\*) is kept.

| reading | primary | fresh | K reads | births T_7..T_13 |
|---|---|---|---|---|
| §2 (built) | 47 | 36 | 101 | 3, 4, 4, 10, 8, 24, 30 |
| brief | 48 | 36 | 102 | 3, 4, 4, 10, 9, 24, 30 |

Under §2, 34 K and 24 SPEC10 cases are dropped. One of the dropped cases is the only SPEC10 case born at T_6. The rule lives in two places:
`reuse_sharedbirth.exists` in the job and `verdict_sharedbirth.later` / `expected` in the verdict. The dry run prints this K and asserts the §2 count.

K's birth is read from the items' own case (primary or fresh, live or not), not from SPEC10's carriers. Carriers list live cases only. On the real
items the two sources agree for every K.

## 2. The rule's K: §6 reads every K, §8 reads K with own fall at least 0.25

§6 gives Y1/Y1f as the median of d = I_O − I_K over live cases, with no restriction on K. §8 (second threat) says "the rule reads K with own fall
at least 0.25 and the rest reported". As the brief instructs, Y1 and Y1f use §6: every existing K. The reading restricted to K with own fall
at least 0.25 is computed with the same bootstrap and line, and it is reported beside the rule (`reported.<set>.strong_K_reading`, and the
GRID11 rule rows) with no decision. The coordinator should settle §6 against §8 before the freeze.

## 3. T_7 has no primary case: no known number to read there

T_7's listed cases are 3 fresh cases (0 primary). §4's known number compares the primary cases' own′ and cross_O with SPEC4's birth-load falls,
so the T_7 job records `known_spec4` as not read. The verdict's gate pools the 47 primary cases over the loads in list order. Line: median
absolute difference at most 0.01. Failing input: the next case's SPEC4 falls, cyclic. Each load's job record is checked against the verdict's
value on that load's primary cases (T_8 to T_13: 4, 4, 4, 5, 18, 12 cases). For the same reason, each load's sample cases are the first three
cases of that load's list, primary first. They are not the first three primary cases, which is what SPEC10 used.

## 4. The K-validity failing input cannot fail at every load by itself

At T_13 no case has a K dropped. A per-load "put the later-born K back" input would leave the T_13 gate unchanged. So every load's job
computes the K-validity record over the whole list (no forward is needed). That record is the same at every load: value 0, and its failing
input gives a problem in each of the 30 SPEC10 cases that had a K dropped. The verdict recomputes the record over the whole list from the items'
births.

## Local data used by the dry run and the verdict's defaults

SPEC4's birth-load falls (`studies/reuse/results/birth/1/t<nn>/falls/`, t07 to t13) were not present in this worktree. They were copied,
untracked and not committed, from `../interp_research-reuse/studies/reuse/results/birth/1/t<nn>/falls/`. That lets the verdict's default
`--birth-run` and the dry run's real-input check (`check_refs` at each load) read them. The job fetches the same banks from
`s3://pg-lineage-769063704696/results/mdl/mendeleev_reuse_birth/cells/birth/t<nn>/` (its `metrics.json` and `falls/`). The S3 `cases_t15.json`
and `verdict_birth.json` have the same sha256 as the tracked local files (e3f652c7… and 5e16a6a5…).
