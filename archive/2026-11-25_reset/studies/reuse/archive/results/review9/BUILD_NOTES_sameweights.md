# SPEC9 build notes (worker, 2026-11-02)

Where the build departs from SPEC9's words, and what was built instead. No gate or rule changes. Each item is for the coordinator before the freeze.

## 1. The ceiling splits halve O*, not J (§5 room)

§5 says the room is read on "the primary ceiling splits' two halves of J". In `inputs/birth_items.json` every primary case's `ceiling.c` equals its `o_star` (150 of 150), and SPEC4 §3 calls them "ceiling halves of O*". The 0.38 that §5 cites is SPEC4's T_15 median over these 129 splits (`results/birth/1/t15/metrics.json → ceiling[*].s`, median 0.38; SPEC6's T_15 bank gives 0.38 as well).

Built: the job captures the 129 distinct splits exactly as the items give them (`ceiling.sides_tok`, each side capped at 12). The room is read on them, minus 0.060, with the line at 0.20. On SPEC4's T_15 reading the room is 0.32, so the gate has 0.12 of margin before it fails.

## 2. The items carry no shared-document flag (§8)

§8 asks for "the shared-document flag of the items reported per set". `birth_items.json` has no such field. Its `flagged` field is UNITE's judge decoy test (SPEC.md §4 says it is not used).

Built: the verdict computes the flag per case. A case shares a document when the capped J contexts and the capped O* contexts have a marked token in the same document, using `searchsorted(doc_offsets, tok, "right")` on the harvest corpus's `doc_offsets.npy`. This is the rule in `build_items_birthobject.py` line 79. On the real items it gives **0 of 150 primary and 0 of 93 fresh**. So §8's premise that "some primary cases were not [filtered]" does not hold under this rule. The flag is reported with its count, and so is d on the cases without one. No rule reads it.

## 3. SPEC6's T_15 sets are not in this worktree (§4 known number)

`studies/reuse/results/generic/1/generic/t15/prebirth/` is not committed. `../interp_research-reuse` holds an untracked local pull of it (300 files, 388 MB). S3 holds it under `results/reuse/generic/1/out/generic/t15/prebirth/` (300 objects, checked read-only).

- The job fetches it from S3 before any forward. It asserts that both files of every primary case exist, are at T_15, belong to the case's pole and hold the case's capped contexts. All 300 local files pass these checks.
- The verdict reads `--spec6-bank`, whose default is the REPO path. Run it from the merged reuse worktree, or pass that worktree's path.
- On the local pull, every SPEC6 D′ equals the first 50 entries outside B_t of its own top-200 bank (300 of 300). This is the exclusion gate's consistency check, so the check passes on real bfloat16 sets. The unexcluded top 50 holds 794 B_t members across 217 of the 300 sets, so the exclusion gate's failing input fires on real data.

## 4. Choices the spec leaves open

- **Capture identity.** §5 says "20 contexts twice, 0". The job uses the first primary case with L ≥ 1 and at least 20 capped J + O* contexts, takes its first 20 (J, then O*), and applies SPEC5's tolerance of 1e-5 on a_P (`reuse_dating.ID_TOL`, read by `verdict_dating.load_gates`). SPEC5's and SPEC8's loads read exactly 0.
- **Swap draw.** The three swaps are three distinct cases, each on a neuron other than P's (the neuron is the pole without its sign). They may share a neuron with each other: on the real items, 3 of 243 cases have their three swaps on fewer than 3 neurons. The draw uses 230 distinct source cases; one source is used at most 9 times. The verdict re-implements the draw from §2's words and compares it with the banked draw, case by case. The two implementations agree on the real items.
- **Swap-validity failing input.** §5 says "a swap drawn from the same neuron". Built: in each case, swap_1 is replaced by the first other case on P's neuron in item order (or by the case itself when the neuron has no other case). This is deterministic, not drawn. By construction it fails the check for every case.
- **Room failing input.** "The halves' labels shuffled across cases" is built as the side-2 sets permuted across the splits by `default_rng(0).permutation` (splits in sorted order). Fixed points are counted and recorded in the gate.
- **Live.** SPEC4's live flags at birth (`verdict_birth.json → cases.primary_birth, fresh_birth`, not cancelled): 149 primary and 91 fresh.
- **Known number in the job.** The job records the known number as `known_spec6` but does not assert it, so the bank is complete even when the gate fails. The verdict recomputes it from the local SPEC6 bank and asserts that it equals the job's record case by case.

## 5. Load estimate (from the items and the banked draw, `reuse_ablate.n_forwarded`)

| part | captures | tokens forwarded |
|---|---|---|
| own contexts (J and O*, 243 cases) | 4,979 | 1,185,750 |
| swapped sets (729) | 7,290 | 1,741,153 |
| primary ceiling splits (129) | 1,901 | 453,392 |
| known block, capture identity, ā positions | 288 | about 107,200 |
| total | 14,458 | about 3.49 M |

SPEC6's T_15 load forwarded 10.97 M tokens in 652 s of units, with full readouts. This load runs captures only, each truncated at P's layer.
