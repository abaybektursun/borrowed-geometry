# SPEC10 build notes (worker, 2026-11-02)

Where the build departs from SPEC10's words, and what was built instead. No gate line and no rule line changes. Each item is for the coordinator before the freeze.

## 1. The case count is 107, not 108 (§3 against §5)

§3 cites the SPEC9 read's count: 108 cases, 64 primary on 28 neurons and 44 fresh on 18. That read took K from every other case on the pole, including cases cancelled at birth. §5's K validity requires every K to be live.

Built: K comes only from live cases (a K is the c or the o_star of another live case on the pole). On the real items this gives **64 primary cases on 28 neurons and 43 fresh on 17**, 135 K reads, 1 or 2 K per case. This is the coordinator's count. The one case dropped is `L10N4041+:c1` (fresh). The only other case on its pole, `L10N4041+:c0`, is cancelled at birth.

## 2. Which cases the rules read (§6 "live cases")

§6 says "the median over live cases" and does not name the load. SPEC4's convention is "live = read at that load and not cancelled".

Built:

- The listed cases are §3's (SPEC4's live flags at birth).
- X1, X1f and every reported item read the listed cases that are not cancelled at this load. The test is SPEC4's cancel rule on own′ and random′: own′ < 2 |random′|, or fewer than 3 contexts with a_P > 0.
- d over every listed case, with no cancel rule, is reported beside the rule.
- The positive control and the cancel share read every listed case, as SPEC4's verdict read them over every read case.

At SPEC4's T_15 load, 0 of the 150 primary cases were cancelled. The fresh cases have never been read at T_15.

## 3. Positive control and cancel share are read per set

§5 names one positive control and one cancel share. Built: one of each per set (primary, fresh), as SPEC4's verdict reads them. The fresh set decides and has never been read at T_15. A pooled median would be 64 primary against 43 fresh and could hide a weak fresh set. Any failed gate stamps both rules "not read".

## 4. Each arm costs a clean readout too; there is an identity arm

Each arm is one call to the parent's `evaluate` (a clean readout, then the ablated readout). That call writes `falls/<case>__<arm>.npz` as soon as the arm is read, in SPEC4's layout. This doubles §3's count of ablated forwards.

The job also reads an identity arm on J. This is the parent's check that an empty ablation moves no a_P by 1e-3, with own′ as its failing input. It gives the positive control its identity value. §2 does not list it.

Load count from the real items (`reuse_ablate.n_forwarded`, printed by the dry run):

- captures: 3,434 contexts, 821,515 tokens;
- readouts (clean and ablated): 16,312 contexts, 3,929,808 tokens;
- the known block, the capture identity and the ā positions: 104,272 tokens;
- total: 4.86 M tokens.

At SPEC6's measured units rate (16,634 tokens/s on an L40S) the units take about 290 s. Job wall time is about 0.15 h, plus instance start.

## 5. Choices the spec leaves open

- **A K shared by two cases.** Such a K is captured and read again for each case. Its D′, its own fall and the reverse arm are recomputed per case, and the verdict reads them per case.
- **Sibling.** A K is a sibling when it is the J of a live case on the pole whose o_star equals the case's o_star. 88 of the 135 K reads are siblings. A K carried only as another case's O* (18 of 135) is never a sibling under this rule.
- **K validity's identity value.** Each case's J reads are checked against its items' J_tok; the value is the count of mismatches.
- **The known number against SPEC6.** The job records it and the verdict decides; the job does not assert it, as in SPEC9. The parent's known number and completeness, the capture identity, K validity and the identity arm are asserted in the job, after their numbers are written.
- **The exclusion's failing input.** Each ranked arm's npz carries its set's top-200 bank (no exclusion). The verdict rebuilds the unexcluded ranking from it and checks that every D′ is the first 50 entries outside B_t. random′ has no ranking; it is checked member by member.
- **Capture identity.** This is SPEC9's `Job.identity`, unchanged. §5 describes it ("20 contexts twice, 0; failing input the hook on L−1"); SPEC4 had none.

## 6. Inputs on S3 (read-only checks)

- **The birth verdict.** The launcher's tarball ships `infra/` only, so the job reads the S3 copy at `results/reuse/sharedinputs/inputs/verdict_birth.json`. The coordinator has uploaded it, and it is 1,035,816 bytes, the size of the repo's copy. The job records its sha256. The verdict requires that sha256 to equal the repo copy's, `5e16a6a5…4a73`.
- **SPEC6's falls.** S3 holds 1,730 free-scale npz under `results/reuse/generic/1/out/generic/t15/falls/`. Before any forward, the job checks the 64 primary cases' own and cross files. The dry run ran the same check on the local tracked copy, and 64 of 64 pass.
- **The items.** `results/mdl/reuse_birth/inputs/birth_items.json` on S3 is 630,300 bytes, the size of the repo's copy. The verdict requires the job's items_sha256 to equal the local file's.
