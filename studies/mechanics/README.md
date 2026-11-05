# MECHANICS study (2026-11-04): which neurons compute things that are not about the text's meaning?

Read `SPEC_mechanics.md` first (the frozen rules, the amendments, the post-unblinding records and errata at its end), then `results/RESULTS.md` (Results 1 to 15 and the decision), `results/CLAIMS.md`, the read `results/screen/1/read/READ_mechanics.md`, the discovery pass `results/screen/1/discovery/DISCOVERY_mechanics.md` (exploratory), `NEXT.md` and `JOURNAL.md`.

**What was asked.** The user's hypothesis: some neurons compute something real that is not interpretable as regular language. One screen feeds OLMo-3-7B at T_15 random-token sequences, repeated and not, and reads every neuron's response; finds the induction heads and ablates them; pulls the flagged neurons' real passages from the harvest bank; joins the audit; asks a reader; and opens the families.

**Status (2026-11-04 14:45 CST): run 1 closed.** R1 holds (1,336 induction neurons, null 0); R2 refuted on the point (the top 8 heads carry a quarter of the response); R3 holds (their passages carry repeats 8 times as often); R4 cancelled (no room); R5 not separated (no room). Exploratory discovery: the induction family is two kinds, and a few hundred neurons respond to rare-token input with a fixed-sign offset whose passages are spam and nonsense. After the three sanity checks: the repeat's effect is symmetric in sign, repetition is not yet separated from predictability (the control forward is NEXT item 0), and "nearly silent on gibberish" was withdrawn. Successors in `NEXT.md`; the direct test of the hypothesis is item 1, on Opus.

**Bank of record.** `s3://pg-lineage-769063704696/results/mechanics/screen/1/out/` (440.8 MB); locally `results/screen/1/` (the npz files are not in git: 105.6 MB; the 3,494 context files are, 335 MB, in their own commit).

**Cost.** GPU 0.18 h billed (about $0.54); API $0.68 on key 2 (the Sonnet reader batch, before the user's Opus order of 14:19 CST). Operations record: `infra/aws_pg/operations/2026-11-04_mechanics_screen_run.md`.
