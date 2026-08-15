"""MERCATOR §8 step 4 — the freeze.

Three things, in one place so they cannot drift apart:

  1. PRE-LOG the expected-pattern rows for a wave (§3: "expected-pattern row pre-logged per arm",
     BEFORE the arm runs). The REFUTER is taken verbatim from `mercator_program.ARMS`, which holds
     the spec's own line; the DIRECTION is the spec's or the queue's stated prediction, quoted in
     the table below with its source. Neither is invented at run time.
  2. RENDER the §5 coverage table.
  3. WRITE the freeze record: tag + commit SHA + UTC + the coverage/budget totals.

Run:  PYTHONPATH=. python3 scripts/mercator_freeze.py --wave W0 --out studies/.../
An expectation that already exists is left alone — the protocol refuses to edit one, and this
script must be re-runnable without becoming a way around that.
"""
import argparse
import json
import pathlib
import subprocess
import sys

from infra.pg import mercator_core as M
from infra.pg import mercator_program as P

# The expected DIRECTION per arm, with the source of the prediction. Quoted from the spec or the
# queue; where neither states a direction, the row says so explicitly rather than inventing one —
# "no direction stated" is itself the pre-logged expectation, and it is the honest one for a
# measurement arm whose whole point is that nobody knows.
DIRECTIONS = {
    # ---- Wave K ----
    "M-K1": ("critic returns validity findings; the fold amends this spec pre-freeze or does not",
             "spec §4 Wave K"),
    # ---- Wave 0 ----
    "M-D1": ("at least one DARWIN summary carries a verdict field contradicting its own artifact "
             "(W2-F's composition_passes is the known instance)", "queue D1"),
    "M-A7": ("the REFEREE dose lookup resolves to 0.0 from a non-numeric key; the true helpful "
             "dose is a positive lambda on REFEREE's own ladder", "queue A7"),
    "M-1": ("k_proj shows the avoidance effect in a non-MQA family too, i.e. the sink's q_proj "
            "concentration is NOT explained by multi-query asymmetry", "queue item 1"),
    "M-B1": ("the row space carries a second, distinct suppressed subspace — not merely the "
             "input-side spectrum re-read", "queue B1"),
    "M-9a": ("verticality and q_proj scoping hold cross-family; the Llama published outlier "
             "indices do NOT coincide with our spike list", "queue item 9"),
    "M-8": ("per-coordinate gradient magnitude x sign-inconsistency recovers the measured address "
            "better than an activation-magnitude list", "queue item 8"),
    "M-A6": ("DOME's gradient-covariance outlier subspace overlaps the sink above the twin band",
             "queue A6"),
    "M-mine": ("Muon moves the sink, and the damage that follows tracks the motion power law",
               "spec §4 M-mine, pre-logged prediction"),
    "M-V": ("no VLA base has >=12 key-aligned full-FT derivatives, so the census is "
            "COVERAGE-IMPOSSIBLE and the count is the deliverable", "queue standing W0-5"),
    "M-C6": ("resonance-informed features beat the recomputed OOD AUC baseline", "queue C6"),
    "M-D3": ("OLMo's published loss-spike times are retrodicted above chance by sink motion",
             "queue D3"),
    "M-D4": ("no base yet has >=2 held-out minority-recipe fine-tunes, so W0-10 stays parked",
             "queue D4"),
    "M-D5": ("the Ruscio claims we would cite are consistent-with rather than predicted-by",
             "queue D5"),
    # ---- Wave 1 ----
    "M-12": ("induction heads read the sink MORE than the twin band — they are principal readers "
             "of it, and the induction bump and the crystallization step coincide on the same "
             "OLMo suite", "queue item 12"),
    "M-G": ("rank-32 core readers recover more caption/VQA capability from a frozen pi0 re-shell "
            "than equal-capacity readers on complement/haar/anti banks", "queue standing W1-G"),
    "M-Q": ("the Hadamard-rotated arm moves the sink MORE than the unrotated arm at the same "
            "recipe and seeds — the sink's address is a property of the Adam basis, not of the "
            "function", "queue standing W1-Q / spec §4 M-Q"),
    "M-A4": ("sink-coordinate activation traffic is already high in EARLY OLMo checkpoints, "
             "before avoidance crystallizes — the address story needs the two-stage form",
             "queue A4"),
    "M-2": ("crystallization stays late across Pythia sizes, so 'forms late' survives replication",
            "queue item 2"),
    "M-3": ("a Muon-trained base shows a weak or absent sink — no per-coordinate second moment, "
            "no gradient sink", "queue item 3"),
    "M-9b": ("the foreign base is load-bearing, carries elevated activation share, and is "
             "input-addressable — the three GPU universals hold outside Gemma", "queue item 9"),
    "M-B7": ("per-language sink-energy variance exceeds the twin band and is NOT explained by "
             "script or tokenization covariates", "queue B7 / HUMBOLDT F9a"),
    "M-C4": ("resonance profiles are more stable within a family than across families, so they "
             "work as an API-level lineage probe", "queue C4"),
    "M-A2": ("the breathe ladder has a damage onset above W1-S's swept range, and the onset "
             "tracks REFEREE's motion power law", "queue A2"),
    "M-A3": ("the per-coordinate Var(g)/m^2 diagnostic separates sink coordinates from twins, and "
             "scalar-denominator normalized SGD does not suppress them", "queue A3"),
    "M-4": ("stamps at matched EDIT-SCALE amplitude still survive better in the sink than in the "
            "highway (the mark-vs-function confound does not explain W1-L), and erosion rate is "
            "monotone in subspace write traffic", "queue item 4"),
    "M-E4": ("dropping the top-decile gradient-sink-aligned examples improves retention on a "
             "recipe that actually damages, relative to a random-decile drop", "queue E4"),
    "M-AB": ("at least one task shows real ICL lift at n with power; a sink-exciting preamble "
             "increases few-shot lift over matched-length neutral and twin-resonant prefixes",
             "queue standing W1-A/B + C5"),
    "M-E2": ("sink-activation matching beats hidden-state and logit matching at equal distillation "
             "budget", "queue E2"),
    "M-E3": ("routed KV-cache quantization beats uniform KV quantization at matched bits, and the "
             "advantage grows with context length", "queue E3 / item 7c"),
    "M-D2": ("a gemma-1-compatible dictionary exists and at least one of its directions aligns "
             "with the core above the twin band", "queue D2"),
    # ---- Wave 2 ----
    # Pre-logged before the wave runs and before any Wave-2 arm has produced a row. The Wave-1
    # results (M-Q's gauge dependence, M-A3's denominator dependence) are already in hand, so
    # where a direction follows from them the source says so rather than pretending the spec
    # anticipated it — a prediction that borrows a measured result must name the loan.
    "M-10": ("a sanctioned register block is adopted: the adoption angle leaves the Haar band when "
             "the second moment is computed per block rather than per coordinate",
             "spec §4/W2 + M-A3 stage 2 (the denominator's shape is the lever)"),
    "M-11": ("the rotation-equivariant twin has no spiky leverage structure, because M-Q stage 2 "
             "found the sink's address is a property of the coordinate frame",
             "spec §4/W2 + M-Q stage 2"),
    "M-B2": ("evicting the core moves the emergent sink onto a different block rather than "
             "abolishing it", "queue B2"),
    "M-B3": ("an output-only student grows its sink at coordinates that overlap the teacher's "
             "above chance", "queue B3"),
    "M-B4": ("a transplanted core persists and accelerates crystallization relative to a "
             "matched-random transplant", "queue B4"),
    "M-B5": ("quality-late curriculum shifts the crystallization step without changing the final "
             "loss at matched budget", "queue B5"),
    "M-B6": ("some batch class scores above the shuffled-attribution null; no direction is stated "
             "for WHICH class, and inventing one would be the finding", "queue B6"),
    "M-A5": ("non-supervised regimes move the sink LESS than supervised at matched realized "
             "motion", "queue A5"),
    # ---- Wave P ----
    "M-C1": ("the linter's damage forecast beats the no-model baseline by the pre-set factor on "
             "held-out fine-tunes", "queue C1"),
    "M-C2": ("highway-collision profile predicts TIES-merge damage better than the norm-product "
             "baseline", "queue C2"),
    "M-C3": ("the r-ladder streaming format beats the own-SVD incumbent on capability-per-byte",
             "queue C3"),
    "M-5": ("sink-excluded top-k converges better than naive top-k at matched bandwidth, because "
            "M-A3 stage 2 measured the sink's delivery ratio at ~0.2 against ~7 for a random "
            "subspace — bytes spent there buy motion that does not happen",
            "queue item 5 + M-A3 stage 2"),
    "M-6": ("the rate-of-change format costs fewer bytes than the own-SVD incumbent at matched "
            "capability", "queue item 6"),
    "M-7": ("the protection list transfers: it beats outlier-column selection on Llama and Qwen "
            "too", "queue item 7"),
    "M-C7": ("1-in-N sampled telemetry detects the planted drift at an overhead the full ladder "
             "does not justify", "queue C7"),
    "M-C8": ("no direction: this is a release arm whose deliverable is the packaged artifact and "
             "its manifest, and a release has no refuter to be right or wrong about",
             "queue C8"),
    "M-C9": ("core readers beat twin readers on wild models with documented lost faculties, as "
             "M-G tests on the pi0 re-shell", "queue C9"),
}


def prelog(wave: str, exp_path: pathlib.Path) -> dict:
    exp = M.Expectations(exp_path)
    arms = [a for a in P.ARMS if P.ARMS[a]["wave"] == wave]
    assert arms, f"no arms in wave {wave}"
    missing = [a for a in arms if a not in DIRECTIONS]
    assert not missing, (
        f"no pre-logged direction for {missing}. §3 requires an expected-pattern row per arm "
        f"BEFORE it runs; add the direction with its spec/queue source, or the arm cannot launch")
    out = {}
    for a in sorted(arms):
        if exp.by_arm(a):
            out[a] = {"id": exp.by_arm(a)[-1]["id"], "state": "already-logged"}
            continue
        direction, source = DIRECTIONS[a]
        rid = exp.log(a, refuter=P.ARMS[a]["refuter"],
                      direction=f"{direction}  [source: {source}]", utc=M.utc_now())
        out[a] = {"id": rid, "state": "logged", "source": source}
    return out


def _git(*args):
    root = pathlib.Path(__file__).resolve().parents[1]
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description="MERCATOR freeze / per-wave expectation pre-log")
    ap.add_argument("--wave", required=True, choices=list(P.WAVE_ORDER))
    ap.add_argument("--research-dir", required=True,
                    help="studies/lineage/paligemma1-pi0/research")
    ap.add_argument("--tag", default=None, help="freeze tag to record (does not create it)")
    a = ap.parse_args()
    rd = pathlib.Path(a.research_dir)
    assert rd.is_dir(), f"{rd} is not a directory"

    logged = prelog(a.wave, rd / "2026-08-14_mercator_expectations.jsonl")
    status = P.ArmStatus(rd / "2026-08-14_mercator_arm_status.json")
    (rd / "2026-08-14_mercator_coverage.md").write_text(P.render_coverage_md(status))

    rec = {"program": M.PROGRAM, "wave": a.wave, "tag": a.tag,
           "commit_sha": _git("rev-parse", "HEAD"),
           "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "utc": M.utc_now(), "totals": P.totals(),
           "wave_cap_audit": P.wave_cap_audit(),
           "expectations": logged,
           "spec": P.SPEC_SOURCE, "queue": P.QUEUE_SOURCE}
    p = rd / f"2026-08-14_mercator_freeze_{a.wave}.json"
    p.write_text(json.dumps(rec, indent=2, sort_keys=True))
    print(json.dumps({"wave": a.wave, "n_expectations": len(logged),
                      "newly_logged": sum(1 for v in logged.values() if v["state"] == "logged"),
                      "commit_sha": rec["commit_sha"][:12], "utc": rec["utc"],
                      "freeze_record": str(p)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
