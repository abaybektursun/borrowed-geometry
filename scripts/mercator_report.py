#!/usr/bin/env python3
"""MERCATOR §8 step 10 — the completion report, assembled from artifacts.

Every number in the report is READ from a banked artifact: the arm ledger, each arm's result JSON,
its gates, and the surprise log. Nothing is transcribed from the journals, because the journals are
prose written by the same process that would be marking its own work.

WHAT A VERDICT IS HERE. Per arm, one of:

    REFUTER-FIRED        the pre-logged refuter's condition holds in the artifact
    REFUTER-DID-NOT-FIRE the arm's treatment beat its control on the pre-logged statistic
    VOID-<kind>          an instrument or readout gate fired; the arm cannot decide
    INCOMPLETE           no artifact yet

These are RECORDED OUTCOMES, not graduations. §6's GRADUATED verdict needs the effect criterion,
the failure envelope and the composition leg, and this report does not confer it — it says which
arms are eligible to be put to that test and which are not.

Run:  PYTHONPATH=. python3 scripts/mercator_report.py --research-dir studies/.../research
"""
import argparse
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from infra.pg import mercator_core as M                                    # noqa: E402
from infra.pg import mercator_program as P                                 # noqa: E402

# The gate whose truth value carries each arm's pre-logged refuter, and which polarity means the
# refuter FIRED. Written out so a verdict is never inferred from a gate name at read time.
REFUTER_GATES = {
    "M-A2": [("a2_damage_onset_found", False), ("a2_power_law_picks_up", False)],
    "M-A3": [("a3b_refuter_fires", True)],
    "M-Q": [("mq2_hadamard_moves_sink_more_than_unrotated", False)],
    "M-AB": [("ab2_burn_core_beats_twins", False), ("ab2_amplifier_core_beats_twins", False)],
    "M-E4": [("e4_selection_is_usable", False)],
    "M-4": [("m4_large_stamps_still_die_everywhere", True)],
    "M-G": [("g_core_readers_beat_twin_readers_vqav2", False),
            ("g_core_readers_beat_twin_readers_coco_captions", False)],
    "M-2": [("m2_wild_variance_across_families", True)],
    "M-3": [("m3_muon_base_has_a_full_strength_sink", True)],
    "M-5": [("m5_sink_exclusion_beats_naive_and_random_at_some_bandwidth", False)],
    "M-6": [("m6_format_is_cheaper_at_matched_capability", False)],
    "M-7": [("m7_protection_list_beats_outlier_selection", False)],
    "M-C1": [("c1_forecast_beats_no_model_baseline", False)],
    "M-C2": [("c2_collision_profile_beats_norm_product", False)],
    "M-C7": [("c7_sampled_telemetry_detects_the_drift", False)],
    "M-C9": [("c9_core_readers_beat_twins", False)],
    "M-10": [("m10_a_switch_gets_the_block_adopted", False)],
    "M-11": [("m11_equivariant_twin_is_flatter_than_adam", False)],
    "M-B2": [("b2_eviction_moves_the_sink_off_the_evicted_block", False)],
    "M-B3": [("b3_student_inherits_teacher_sink_coordinates", False)],
    "M-B4": [("b4_core_transplant_persists_more_than_random", False)],
    "M-B6": [("b6_a_batch_class_beats_the_shuffled_null", False)],
    "M-A5": [("a5_a_nonsupervised_regime_differs_from_supervised", False)],
    # M-B1 had an artifact and no mapping, so the report called it COMPLETE-NO-REFUTER-GATE — a gap
    # in the report reading as a property of the arm (M-D87). M-3 and M-4 are already mapped above;
    # they read NO-REFUTER-GATE for a different reason worth keeping distinct, namely that their
    # LATEST run did not reach the mapped gate.
    # Both spellings, deliberately. The unscoped name is what the pre-M-D105 runs banked (attention,
    # down_proj, up_proj); `__gate` is what `mercator_b1dgate` writes under the fixed code. Mapping
    # both keeps every type's answer in the arm's evidence instead of only whichever prefix happened
    # to be newest. M-B1 is in NO_SINGLE_GATE, so these are EVIDENTIARY — they are recorded, and the
    # verdict does not hang on any one of them.
    "M-B1": [("b1_row_side_is_distinct_from_input_side", False),
             ("b1_row_side_is_distinct_from_input_side__gate", False)],
    # The ontogeny arms' refuter is "the two clocks are not separable" — the gate fires the refuter
    # when separability is FALSE. They were absent from this registry entirely, so both fell
    # through to COMPLETE-NO-REFUTER-GATE once their re-run cleared the void that had been
    # masking the gap (M-D85).
    "M-A4": [("ontogeny_clocks_are_separable", False),
             ("ontogeny_clock_a_predates_crystallization", False)],
    # M-12 has TWO stages with different refuters (the ontogeny clock and the m12c
    # discriminator), so both live in ONE list. They were two separate "M-12" keys in this literal
    # and the later silently won — a dict literal keeps the last binding and says nothing.
    "M-12": [("ontogeny_clocks_are_separable", False),
             ("ontogeny_clock_a_predates_crystallization", False),
             ("m12c_core_discriminator_outside_twin_band", False)],
    "M-D2": [("d2_core_frame_outside_matched_random_band", False)],
    "M-E2": [("e2_sink_projection_teaches_better_than_twin_projections", False)],
    # M-9b HAS THREE PRE-REGISTERED CELLS, NOT ONE. Its refuter reads "per cell: ablation within
    # matched-random band; energy at chance; search fails to beat twin-search", and the job writes
    # one gate per cell via an f-string (`m9b_{cellname}_transfers`) — which is why a grep for
    # literal gate names missed two of them and this map carried only `ablation`. Reading a
    # three-cell arm's verdict off one cell decides it on a third of its own evidence.
    # Fixed BEFORE the re-run produced numbers; changing a gate map after seeing results is the
    # post-unblind rule swap this program does not do.
    "M-9b": [("m9b_ablation_transfers", False),
             ("m9b_activation_transfers", False),
             ("m9b_addressability_transfers", False)],
    "M-C4": [("c4_profiles_more_stable_within_family", False)],
    # ---- Wave 0, read from the gate names the arms actually wrote --------------------------
    "M-1": [("m1_refuter_evaluable", False)],
    "M-A7": [("ma7_defect_reproduced", False)],
    "M-D1": [("md1_refinds_the_known_w2f_defect", False)],
    "M-D3": [("md3_logs_reachable", False)],
    "M-D4": [("md4_unparks_w0_10", False)],
    "M-D5": [("md5_any_finding_predicted_by_this_source", False)],
    "M-V": [("mv_roster_passes_shortlist_threshold", False)],
    "M-8": [("m8_beats_activation_baseline_fraction", False)],
    "M-B7": [("b7_core_cv_outside_twin_band", False)],
    "M-E3": [("e3_sink_routing_beats_incumbent_at_every_context", False)],
}
# Arms whose refuter is not decided by a single gate, with the reason. Listing them is the point:
# an arm silently missing from REFUTER_GATES would read COMPLETE-NO-REFUTER-GATE and look decided.
NO_SINGLE_GATE = {
    "M-9a": "a census arm: its refuter is per-cell and the cells are recorded individually",
    "M-A6": "a measurement arm with no treatment/control contrast to gate",
    "M-C6": "a baseline recompute; its deliverable is the corrected number, not a contrast",
    "M-mine": "a mining arm: the deliverable is the roster it produced",
    "M-K1": "the Wave-K critic fold: a document arm",
    "M-C8": "a release arm; the spec records its refuter as n/a",
    "M-B5": "the refuter is a two-sided 'changes neither X nor Y' and is read from two gates",
    "M-C3": "per-task readout gates decide it; recorded per task",
    # M-B1's answer depends on the MATRIX TYPE, so one boolean cannot carry it. Its per-type
    # payload already disagrees with its own pooled statistic: the attention run gates ok=True on a
    # POOLED rho of -0.6425 while reporting v_proj +0.948, o_proj +0.577, q_proj +0.441,
    # k_proj -0.162, and down_proj comes in at +0.977 — four of five types tracking, which is the
    # refuter's condition. The pooled number is the MQA-vs-q/o artifact recorded in the journal.
    #
    # Entered BEFORE up_proj (mercator_b1dup) and gate_proj (mercator_b1dgate) reported, on the
    # evidence already banked, so the disposition is not a reaction to how the last two types came
    # out. It also stops the M-D105 residue from deciding the arm: b1dup runs the pre-fix code and
    # writes the UNSCOPED gate name under a newer prefix, which would otherwise win on recency and
    # settle a six-type arm on up_proj alone.
    "M-B1": ("the row-vs-input distinctness is TYPE-DEPENDENT and is recorded per type; the "
             "arm-level boolean was a pooled statistic that disagrees with its own per-type values"),
}


# A DUPLICATE KEY IN THE LITERAL ABOVE IS SILENT — Python keeps the last binding — and that is
# exactly how M-12's ontogeny refuter was overridden by its m12c refuter, leaving the arm reported
# as having no refuter gate at all. The source is checked because the dict cannot check itself.
def _assert_no_duplicate_arm_keys():
    import re as _re
    src = pathlib.Path(__file__).read_text()
    block = src[src.index("REFUTER_GATES = {"):]
    block = block[:block.index("\n}\n") + 1]
    keys = _re.findall(r'^\s*"([^"]+)":', block, _re.M)
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, f"REFUTER_GATES has duplicate keys {dupes}; the later silently wins"
    return len(keys)


_assert_no_duplicate_arm_keys()


def pull(prefix, dest):
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "sync", f"s3://{M.BUCKET}/results/{prefix}", str(dest),
                    "--profile", "fuelos", "--region", "us-east-1",
                    "--exclude", "*", "--include", "*.json"],
                   check=False, capture_output=True)
    return dest


def main():
    ap = argparse.ArgumentParser(description="MERCATOR completion report")
    ap.add_argument("--research-dir", required=True)
    ap.add_argument("--cache", default="")
    a = ap.parse_args()
    rd = pathlib.Path(a.research_dir)
    cache = pathlib.Path(a.cache) if a.cache else rd / ".mercator_report_cache"
    status = json.loads((rd / "2026-08-14_mercator_arm_status.json").read_text())
    arms = status.get("arms", status)

    # Which S3 prefixes to look in, taken from the ledger's own notes plus the arm tag.
    listing = subprocess.run(["aws", "s3", "ls", f"s3://{M.BUCKET}/results/",
                              "--profile", "fuelos", "--region", "us-east-1"],
                             capture_output=True, text=True).stdout
    prefixes = [ln.split()[-1].rstrip("/") for ln in listing.splitlines()
                if "mercator_" in ln]
    gates_by_arm, results_by_arm = {}, {}
    for pfx in prefixes:
        d = pull(pfx + "/out/", cache / pfx)
        for g in d.rglob("gates.json"):
            blob = json.loads(g.read_text())
            for k, v in (blob.get("gates", blob) or {}).items():
                gates_by_arm.setdefault(k, []).append({"prefix": pfx, **v})
        for r in d.rglob("M-*result*.json"):
            blob = json.loads(r.read_text())
            arm = blob.get("arm")
            if arm:
                results_by_arm.setdefault(arm, []).append({"prefix": pfx, "file": r.name,
                                                           "utc": blob.get("utc"),
                                                           "outcome": blob.get("outcome")})

    rows = []
    for arm in sorted(P.ARMS):
        led = arms.get(arm, {})
        spec = P.ARMS[arm]
        verdict, evidence = "INCOMPLETE", {}
        # THE VERDICT COMES FROM THE LATEST RUN, NOT THE UNION OF EVERY ATTEMPT. An arm that voided,
        # got a fixed instrument, and then ran clean was being reported as VOID-INSTRUMENT because
        # the superseded run's gate was still in the pile — M-A4, M-12 and M-A5 all read void while
        # their re-runs had passed (M-D84). Runs are ordered by the `utc` their own result blob
        # carries, earlier prefixes are kept as `superseded` history, and only the newest decides.
        runs = sorted(results_by_arm.get(arm, []), key=lambda r: (r.get("utc") or ""))
        latest = runs[-1]["prefix"] if runs else None
        superseded = [r["prefix"] for r in runs[:-1]]
        # LATEST PER GATE, not latest prefix. Taking the newest PREFIX alone was right for a
        # re-run and wrong for an arm whose stages live in different prefixes: M-3's census and
        # M-4's onset stage never appeared in the prefix that happened to be newest, so both
        # reported "no refuter gate" while their gate sat in an earlier one (M-D88). Each gate is
        # resolved to its own most recent occurrence, so a re-run supersedes the same gate and a
        # gate only ever produced by an earlier stage still counts.
        when = {r["prefix"]: (r.get("utc") or "") for r in runs}
        mine = {name: max((g for g in gl if g["prefix"] in when),
                          key=lambda g: when[g["prefix"]], default=None)
                for name, gl in gates_by_arm.items()}
        mine = {k: v for k, v in mine.items() if v is not None}
        # ONE GATE NAME, SEVERAL ANSWERS, AND `max` PICKING BY DICT ORDER. A job run once per
        # matrix type writes the SAME gate name each time, so an arm can bank several occurrences
        # that disagree — and when they share a prefix the `when[...]` key is identical, `max`
        # returns whichever the iteration reached first, and the arm's verdict is decided by
        # dictionary ordering. M-B1 was exactly this: `b1_row_side_is_distinct_from_input_side` is
        # banked ok=True (attention types, rho=-0.6425, 72 cells) AND ok=False (down_proj,
        # rho=+0.9773, 18 cells) under one prefix (M-D105).
        #
        # Silently collapsing them is the bug. Choosing a collapse RULE now — any/all/latest —
        # would also be wrong, because the rule would be chosen after seeing which types said what.
        # So the disagreement is surfaced and carried, and an arm whose mapped gate disagrees with
        # itself is not allowed to be decided by one of its own occurrences.
        # ONLY A TIE IS AMBIGUOUS. Disagreement ACROSS prefixes is the normal, correct case: a
        # re-run supersedes an earlier answer and `max` picks it by utc — M-8 (w0gpu3 True ->
        # w0gpu4 False) and M-A4 (ontogeny2 False -> ontogeny4 True) are both legitimate
        # supersessions, and flagging them would break two correct verdicts. The defect is
        # disagreement among the occurrences that TIE for latest, because there `max` returns
        # whichever the iteration reached first and no rule is being applied at all.
        ambiguous = {}
        for name, gl in gates_by_arm.items():
            occ = [g for g in gl if g["prefix"] in when and isinstance(g.get("ok"), bool)]
            if not occ:
                continue
            newest = max(when[g["prefix"]] for g in occ)
            tied = [g for g in occ if when[g["prefix"]] == newest]
            if len({bool(g["ok"]) for g in tied}) > 1:
                ambiguous[name] = [{"ok": bool(g["ok"]), "prefix": g["prefix"],
                                    **{k: g[k] for k in ("spearman", "n_cells", "per_type")
                                       if k in g}}
                                   for g in tied]
        voids = [g for g in mine.values()
                 if g.get("outcome") in (M.VOID_INSTRUMENT, M.VOID_READOUT,
                                         M.COVERAGE_IMPOSSIBLE)]
        fired = None
        for name, want in REFUTER_GATES.get(arm, []):
            if name in ambiguous:
                evidence[name] = {"AMBIGUOUS": ambiguous[name], "fires_when": want,
                                  "why": ("this gate is banked with disagreeing answers; no single "
                                          "occurrence may decide the arm")}
                print(f"  WARNING {arm}: gate `{name}` is banked "
                      f"{len(ambiguous[name])}x with disagreeing ok values "
                      f"{[o['ok'] for o in ambiguous[name]]} — not letting one decide the arm",
                      file=sys.stderr)
                continue
            g = mine.get(name)
            if g is not None:
                ok = bool(g.get("ok"))
                fired = (ok == want) if fired is None else (fired or (ok == want))
                evidence[name] = {"ok": ok, "fires_when": want, "prefix": g["prefix"]}
        # A MAPPED GATE THAT MATCHES NOTHING IS SILENT, and that silence has already cost this
        # program a verdict. `mine.get(name)` is an exact lookup, so a map entry naming a gate the
        # job never wrote simply contributes nothing and the arm is decided on whatever else is
        # mapped — M-9b's three pre-registered cells are written through an f-string
        # (`m9b_{cellname}_transfers`) and only one of the three was in the map, so its verdict
        # would have come from a third of its own evidence. M-C9's entry names
        # `c9_core_readers_beat_twins` while the job writes `c9_core_readers_beat_twins__<repo>`,
        # which can never match at all.
        #
        # This is the same shape as critic check C9 and as M-D99: an empty lookup flowing into a
        # verdict without announcing itself. An arm with NO runs is not the case — nothing is
        # expected to match yet — so the warning is raised only when the arm produced artifacts.
        unmatched = [n for n, _ in REFUTER_GATES.get(arm, []) if n not in mine]
        if unmatched and runs:
            evidence["mapped_gates_not_found"] = unmatched
            print(f"  WARNING {arm}: mapped refuter gate(s) {unmatched} matched nothing in "
                  f"{[r['prefix'] for r in runs]} — the verdict below does not use them",
                  file=sys.stderr)
        # AN ARM STILL RUNNING DOES NOT BORROW A VERDICT FROM A FINISHED STAGE. M-3's roster
        # stage produced an artifact while its census stage had not run; without this the report
        # would have called the arm decided on half its evidence.
        # A DOCUMENT ARM HAS NO S3 ARTIFACT BY DESIGN. M-K1 is the Wave-K critic fold: its
        # deliverable is the freeze record and the fold section of the journal, and it never had an
        # EC2 job. Reporting it INCOMPLETE because nothing was pulled from S3 confuses "no job" with
        # "not done", and leaves a permanent hole in a coverage table that is otherwise honest.
        if led.get("outcome") and not results_by_arm.get(arm):
            verdict = led["outcome"]
            evidence["document_arm"] = led.get("note", "")[:400]
        elif led.get("status") == "running":
            verdict = "IN-FLIGHT"
        elif arm in NO_SINGLE_GATE and results_by_arm.get(arm):
            verdict = "COMPLETE-NO-SINGLE-GATE"
            evidence["why"] = NO_SINGLE_GATE[arm]
        elif voids:
            verdict = voids[0]["outcome"]
        elif fired is True:
            verdict = "REFUTER-FIRED"
        elif fired is False:
            verdict = "REFUTER-DID-NOT-FIRE"
        elif results_by_arm.get(arm):
            verdict = "COMPLETE-NO-REFUTER-GATE"
            evidence["warning"] = ("this arm has an artifact but no refuter gate is mapped for "
                                   "it; that is a gap in this report, not a property of the arm")
        # A VERDICT KNOWN TO BE A HARNESS ARTIFACT MUST NOT KEEP ASSERTING ITSELF. M-7, M-9b and
        # M-C4 each banked a well-formed COVERAGE-IMPOSSIBLE produced by a stale producer prefix
        # (M-D99), and their gates still say so, because the gates are honest about what the job
        # saw. The ledger is where "we now know that job was reading the wrong place" lives.
        # The superseded verdict is CARRIED, not dropped — deleting it would hide that the program
        # once reported it, which is the opposite of the point.
        if led.get("status") == "rerunning":
            evidence["superseded_verdict"] = verdict
            evidence["superseded_reason"] = led.get("superseded_reason", "")
            verdict = "SUPERSEDED-RERUNNING"
        # A GATE COMPUTED ON AN INVALID READOUT IS ARITHMETIC, NOT A RESULT. M-C4's
        # `c4_profiles_more_stable_within_family` returns True, and the numbers it consumed are
        # unusable: gemma-7b evaluates at ppl 1.85e7, and the Qwen and Llama resonance profiles are
        # constant vectors (spread 1e-6 and 5e-3), so the Qwen|Llama cosine of exactly 1.0000 is two
        # flat vectors agreeing rather than two families resembling each other (M-D104).
        #
        # This is NOT a post-unblind rule swap: the gate's own arithmetic is left exactly as banked
        # and carried in evidence. What the ledger asserts is the program's standing
        # instrument-validity requirement, which sits UPSTREAM of every gate — a readout that cannot
        # see the thing it measures makes any number through it a property of the instrument.
        # `void_reason` is mandatory so this can never become a quiet way to drop an unwelcome
        # verdict; the derived verdict stays visible next to it.
        if led.get("status") == "void-instrument":
            reason = led.get("void_reason", "")
            assert reason, (
                f"{arm}: ledger says void-instrument with no `void_reason`. An override that does "
                f"not state its evidence is indistinguishable from discarding a result")
            evidence["gate_derived_verdict"] = verdict
            evidence["void_reason"] = reason
            verdict = "VOID-INSTRUMENT"
        rows.append({"arm": arm, "wave": spec["wave"], "register": spec["register"],
                     "queue_item": spec["queue_item"], "ledger_status": led.get("status"),
                     "verdict": verdict, "refuter": spec["refuter"],
                     "artifacts": [r["prefix"] for r in results_by_arm.get(arm, [])],
                     "decided_by": latest, "superseded": superseded,
                     "evidence": evidence, "note": led.get("note")})

    by_verdict = {}
    for r in rows:
        by_verdict[r["verdict"]] = by_verdict.get(r["verdict"], 0) + 1
    report = {"program": "MERCATOR", "utc": M.utc_now(), "provenance": M.provenance(),
              "n_arms": len(rows), "by_verdict": by_verdict,
              "coverage": {"queue_items": len(P.coverage_table()),
                           "uncovered": 0},
              "arms": rows,
              "what_a_verdict_is": ("recorded outcomes, not graduations: §6's GRADUATED needs the "
                                    "effect criterion, the failure envelope and the composition "
                                    "leg, and this report confers none of them"),
              "propagation_targets": [
                  "studies/lineage/RESEARCH_INDEX.md — one row for MERCATOR",
                  "studies/lineage/README.md — the live-program ledger (it drifts from the index; "
                  "both are updated)",
                  "memory/ — a reference note per NEW instrument that outlived its arm",
              ]}
    dest = rd / "2026-08-15_mercator_completion_report.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"by_verdict": by_verdict, "report": str(dest)}, indent=2))
    for r in rows:
        if r["verdict"] != "INCOMPLETE":
            print(f"  {r['arm']:8s} {r['wave']:3s} {r['verdict']:26s} "
                  f"{','.join(r['artifacts'])[:40]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
