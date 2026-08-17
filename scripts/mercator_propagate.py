#!/usr/bin/env python3
"""MERCATOR §8 step 10, second half — the closeout propagation draft.

The program's results have to reach two places that are known to drift apart:
`studies/lineage/RESEARCH_INDEX.md` and the `studies/lineage/README.md` ledger. This script writes
ONE draft block from the completion report so the two cannot disagree about what MERCATOR found;
the final prose is edited from it, which is why the output is a draft file rather than an in-place
patch — the README's entries are hand-written analysis and a generated paragraph dropped into them
would read as one.

It also emits the memory notes worth keeping: one per NEW instrument that outlived its arm, since
those are what the next program reuses and they are exactly what gets lost between programs.

Run:  PYTHONPATH=. python3 scripts/mercator_propagate.py --research-dir studies/.../research
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from infra.pg import mercator_core as M                                    # noqa: E402

# The instruments this program built that a successor would want, and the one-line fact about each
# that is expensive to rediscover. Written by hand because "what was expensive to learn" is not
# derivable from the code.
INSTRUMENT_NOTES = {
    "mercator_rowgram": ("output-side (row) consensus Gram; the bottom-32 of a 16384-wide row Gram "
                         "costs O(n^3) and BOTH a LAPACK subset driver and shifted Lanczos are "
                         "worse, so the dense path with a sized budget is the only one that works"),
    "mercator_gauge": ("PG1 has an exact residual-stream gauge: fold every RMSNorm gain to 1 and "
                       "rotate. The absolute 1e-4 logit tolerance is unreachable in fp32; gate "
                       "against the MEASURED reassociation floor. TF32 must be off"),
    "mercator_train.BreatheValve": ("a gradient-side subspace valve is self-cancelling under Adam: "
                                    "amplifying g inside a subspace amplifies sqrt(v) with it, and "
                                    "gain 128 delivers 7% of what it asks"),
    "mercator_train.ScalarDenomAdam": ("Adam with one denominator per matrix; coincides with "
                                       "ExactAdam exactly when v_hat is uniform, which is what "
                                       "makes the swap controlled"),
    "mercator_pretrain": ("small-pretrain substrate with a BlockAdam ladder whose ends ARE "
                          "ExactAdam and ScalarDenomAdam; SGD is in the set because it is exactly "
                          "rotation-equivariant. Give scalar_adam its own learning rate or it "
                          "diverges"),
    "mercator_erosion": ("stamp erosion is INSTANTANEOUS at an eroding amplitude — flat from step "
                         "2 to 135 — so there is no decay rate to fit; and at a saturated "
                         "amplitude retained-1 IS sqrt(write traffic) by construction"),
    "mercator_format": ("the r-ladder family format. Pricing it needs a BYTE-MATCHED incumbent and "
                        "nothing else works: against an fp16 backbone the format wins ~3x on "
                        "backbone quantization alone and the gate cannot fail; against a "
                        "same-bits backbone at equal RANK the format is strictly dearer and the "
                        "gate cannot pass. Spend its surplus on the incumbent's motion rank and "
                        "measure both capabilities there (M-D40)"),
    "aws_pg heartbeat + pg liveness": (
        "liveness measured from /proc by the SUPERVISOR, not inferred from what the job prints. "
        "The harness ran for its whole life with the job's stdout as the only channel, so 'is it "
        "alive' was answerable only when the science code chose to speak — and it does not speak "
        "inside a snapshot_download or a 16384-wide eigendecomposition. A healthy job mid-download "
        "and a dead one produce byte-identical silence, and job.log is re-uploaded every 30s "
        "regardless so mtime says nothing either. That cost a killed census (~5h, M-D97) and a "
        "redundant hedge (recensus7). run_job.sh now heartbeats cpu_seconds / net_rx / read+write "
        "bytes every 30s; `pg liveness` classifies COMPUTING / DOWNLOADING / IO / NO-PROGRESS; and "
        "`pg kill` REFUSES an instance whose counters are advancing without --force. First real "
        "reading confirmed the design: cpu delta 0, net delta 2.09 GB in 32s, log unchanged — the "
        "exact signature previously misread as a stall (M-D103)"),
    "mercator_critic": ("the mechanical half of a critic pass, run against banked artifacts; the "
                        "defect ids M-D<n> COLLIDE with the arm names M-D1..M-D5, and a ledger "
                        "entry has TWO forms (bold prose, table row) that the checker must both "
                        "know or a 58-row table registers as zero"),
    "mercator_assemble_wave": ("per-wave figures. Draw the WHOLE battery on every axis: a "
                               "core-only plot of M-D2 shows 0.181 and reads as a clean positive, "
                               "while the full battery puts anti32 at 0.213 above it. Pull with "
                               "`*atlas.jsonl` — the unanchored pattern misses the "
                               "out/<step>/ path every pipeline writes to"),
    "mercator_report": ("resolve each gate to its OWN latest occurrence, not the latest prefix: a "
                        "re-run supersedes the same gate, but an arm whose stages live in "
                        "different prefixes needs the older one too"),
    "mercator_recensus": ("the foreign-family census WITH eigenvectors banked, which DARWIN's "
                          "census discarded. Two things cost real runs to learn. (1) A consumer "
                          "must never spell its producer's S3 prefix as a constant: the launcher "
                          "refuses a prefix that already holds a STATUS, so a retried dependency "
                          "always lands under a new name, and an empty `aws s3 sync` exits 0 — "
                          "three arms recorded COVERAGE-IMPOSSIBLE against banks that existed two "
                          "prefixes over. Take the prefix as an argument and ASSERT on an empty "
                          "dependency. (2) The census walks its bases in ORDER under a wall-clock "
                          "budget while `run_job.sh` streams `out/` every 30s, so a reaped run "
                          "leaves banks that are indistinguishable from finished ones; "
                          "`recensus_partial.json` is the completeness signal. Corollary: put the "
                          "base that decides answerability FIRST — M-C4's only within-family pair "
                          "was bases 1 and 5, so a truncated census could never answer it"),
    "mercator_core.load_recensus_banks": ("indexes bank prefixes, refuses a filename that appears "
                                          "in two of them (rosters are live Hub queries, so two "
                                          "runs of one base can write different eigenvectors under "
                                          "identical names), and reports which bases actually "
                                          "finished"),
    "mercator_critic.C9": ("the check for this program's most expensive defect class — an empty "
                           "result flowing into a gate that cannot tell 'nothing to measure' from "
                           "'measured nothing' (M-D71, M-D90/92, M-D99). Scans every banked gate "
                           "boolean and reports any that scored with no quantity, no non-empty "
                           "container, and no declared outcome. Write it carefully: a measured "
                           "NUMBER is evidence at any value (0.0 and -0.77 both are), only "
                           "CONTAINERS have to be non-empty — testing `value > 0` reintroduces "
                           "M-D40's magnitude-without-polarity error inside the tool meant to "
                           "catch it"),
}


# GATE-DESIGN LESSONS, as opposed to instruments. Each one is a case where MERCATOR's frozen gate
# returned the right answer to the question it was asked and the artifact underneath said something
# the verdict did not carry. They are written as rules for the SUCCESSOR's gates, because the only
# honest moment to change a gate is before it has a number, and every one of these was found after.
GATE_LESSONS = [
    ("every cell of a multi-cell arm must be in the verdict map",
     "M-9b has three pre-registered cells and the report mapped one. Its gates are written through "
     "an f-string (`m9b_{cellname}_transfers`), so a grep for literal gate names does not find them. "
     "Mapped: ablation ok=True. Unmapped: addressability ok=False. The arm would have been recorded "
     "REFUTER-DID-NOT-FIRE when the full map gives REFUTER-FIRED — the opposite verdict from a third "
     "of its own evidence (M-D100)."),
    ("a selection-rule arm needs `none` and `random` in its gate, not only the rival rule",
     "M-7's gate compares the sink protection list against the outlier list and nothing else. It "
     "passes. But on Llama-3.2-3B protecting NOTHING beats every list (none 11.8558 < sink 11.8571 "
     "< outlier 11.8605), and on Qwen2.5-3B the RANDOM null wins outright (12.0427 < 12.0464 < "
     "12.0487). A treatment-vs-treatment gate can pass while both treatments lose to doing nothing. "
     "M-G already had a floor gate for exactly this; M-7 did not."),
    ("adjudicate against the structured control, not only the Haar band",
     "M-9b's per-cell gates compare core32 against the Haar twin band. On Llama the core clears it "
     "in the fourth decimal (1.0006 vs a band topping at 1.0003) and reads as a transfer — while "
     "topsigma32, in the same row, does 107.92x the damage. A Haar twin is big nowhere, so beating "
     "it is weak evidence. On this arm the two rules disagree about two of three cells."),
    ("validate the READOUT before scoring the gate, and make a degenerate readout fail loudly",
     "M-C4's gate passed on a table where gemma-7b evaluates at ppl 1.85e7 and the Qwen and Llama "
     "resonance profiles are constant vectors (spread 1e-6 and 4.6e-3). A constant profile is not a "
     "fingerprint, and the cosine of exactly 1.0000 between two flat vectors entered the "
     "cross-family set as its maximum. Nothing in the arm checked that the probe MOVED anything. A "
     "profile-comparison arm needs a positive control that the profile is non-constant, and any arm "
     "reading perplexity needs a sane-ppl bound on the base, before either is allowed to score "
     "(M-D104)."),
    ("a reproducibility check validates the pipeline, never the readout",
     "M-C4 ran twice over two censuses of gemma-7b differing by one derivative and agreed to four "
     "decimals. That is determinism: two runs of a broken instrument agree with each other. Do not "
     "let a sensitivity check that was set up honestly be spent as corroboration once it comes out "
     "convenient."),
    ("a job run once per cell must SCOPE its gate name to that cell",
     "mercator_b1_distinct is invoked once per matrix type and wrote one unscoped gate name every "
     "time. Under a single prefix it banked ok=True (attention, rho=-0.6425) and ok=False "
     "(down_proj, rho=+0.9773); the report's latest-per-gate resolver keys on the prefix timestamp, "
     "which TIES, so max() returned whichever the iteration reached first and M-B1's verdict was "
     "decided by dictionary ordering. Scope the name (…__q_k_v_o) so per-cell answers stay per-cell "
     "and an arm-level claim has to be assembled deliberately (M-D105)."),
    ("a gate must state its own N, and refuse to score at N=0",
     "The program's most expensive defect class, three times: M-D71 (a refuter compared two empty "
     "coordinate sets), M-D90/92 (an empty atlas read as schema drift), M-D99 (an empty `s3 sync` "
     "read as absent data). Each exited 0 with a well-formed artifact and a verdict that read as a "
     "fact about the world. Critic check C9 enforces it mechanically."),
    ("name the producer prefix as an argument, and assert on an empty dependency",
     "A consumer that spells its producer's S3 prefix as a constant goes stale by construction, "
     "because the launcher refuses to reuse a prefix that already holds a STATUS, so every retry of "
     "the dependency moves it. Three arms recorded COVERAGE-IMPOSSIBLE against banks that existed "
     "two prefixes over (M-D99). The three modules that got this right all `assert` on an empty "
     "dependency; the two that failed did not."),
]


def main():
    ap = argparse.ArgumentParser(description="MERCATOR closeout propagation draft")
    ap.add_argument("--research-dir", required=True)
    a = ap.parse_args()
    rd = pathlib.Path(a.research_dir)
    rep_path = rd / "2026-08-15_mercator_completion_report.json"
    assert rep_path.exists(), (
        f"{rep_path} is missing — run scripts/mercator_report.py first; the propagation draft is "
        f"assembled from the report and never from the journals")
    rep = json.loads(rep_path.read_text())
    by_verdict = rep["by_verdict"]
    arms = {r["arm"]: r for r in rep["arms"]}

    def block(verdict):
        return [f"`{a_}` ({arms[a_]['queue_item']})" for a_ in sorted(arms)
                if arms[a_]["verdict"] == verdict]

    lines = [
        "# MERCATOR — closeout propagation draft",
        "",
        f"Generated by `scripts/mercator_propagate.py` at {M.utc_now()} from the completion "
        f"report. **Draft**: the README ledger's entries are hand-written analysis and this is "
        f"assembled counts plus pointers — edit, do not paste.",
        "",
        "## Verdict counts (recorded outcomes, NOT graduations)",
        "",
        "| verdict | n | arms |",
        "|---|---|---|",
    ]
    for v in sorted(by_verdict, key=lambda k: -by_verdict[k]):
        lines.append(f"| {v} | {by_verdict[v]} | {', '.join(block(v)) or '—'} |")
    lines += [
        "",
        f"Coverage: **{rep['coverage']['queue_items']} queue items, "
        f"{rep['coverage']['uncovered']} uncovered**, {rep['n_arms']} arms.",
        "",
        "## What a verdict is not",
        "",
        rep["what_a_verdict_is"],
        "",
        "## Instruments worth carrying to the next program",
        "",
    ]
    for name, note in sorted(INSTRUMENT_NOTES.items()):
        lines.append(f"- **`{name}`** — {note}")
    lines += [
        "",
        "## Gate-design rules for the successor's gates",
        "",
        "Each of these is a case where a MERCATOR gate returned the right answer to the question it "
        "was asked, and the artifact underneath said something the verdict did not carry. They are "
        "written as rules for the NEXT spec because the only honest moment to change a gate is "
        "before it has produced a number, and every one of these was noticed after.",
        "",
    ]
    for rule, why in GATE_LESSONS:
        lines += [f"- **{rule}**  \n  {why}", ""]
    lines += [
        "",
        "## Propagation targets",
        "",
    ]
    for t in rep["propagation_targets"]:
        lines.append(f"- {t}")
    lines += [
        "",
        "## The one thing a different model still has to do",
        "",
        "`mercator_critic_packet.json` holds the non-mechanical half of §8 step 9: whether each "
        "refuter was the right refuter, whether each control was the right control, and whether "
        "any two arms are reporting one measurement twice. The mechanical half passes all its "
        "checks; that is not the same as the pass being done.",
        "",
    ]
    dest = rd / "2026-08-15_mercator_propagation_draft.md"
    dest.write_text("\n".join(lines) + "\n")
    print(json.dumps({"draft": str(dest), "by_verdict": by_verdict,
                      "n_instrument_notes": len(INSTRUMENT_NOTES)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
