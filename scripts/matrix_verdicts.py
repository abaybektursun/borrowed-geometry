"""MENDELEEV offline verdicts: pull each cell's metrics.json from S3, apply the frozen rules of
`infra/pg/matrix_core.py` (v3), and write `studies/lineage/cross-lineage/results/mendeleev_verdicts.json`
plus a markdown table. Pure python + numpy; runs locally (analysis of banked artifacts). GPU jobs never
compute verdicts — every threshold lives here and in the core.

  python scripts/matrix_verdicts.py --cells 2:S,2:K,...  --pull        # fetch metrics from S3 then score
  python scripts/matrix_verdicts.py --row 2                            # score every fetched cell of a row

Metrics layout (contract §5): metrics["cols"][col][model][half] = readout record
  {acc, n, floor, per_item, per_item_hash, pred, extra}; metrics["gates"]; metrics["binds"].
Cell artifacts are looked up by the roster's `artifact` field (an s3 prefix); the file's real key under
that prefix differs by lane and is RESOLVED by listing, never assumed — see `scripts/matrix_s3`."""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infra.aws_pg.jobs.matrix_behaviour import O_VERDICT_KEY  # noqa: E402  (a torch-free constant)
from infra.pg import matrix_core as MC  # noqa: E402
from infra.pg import matrix_models as MM  # noqa: E402  (weight-free: the row table + its `install` flag)
from infra.pg import matrix_recovery_core as RC  # noqa: E402  (torch-free: the banked-shape helpers)
from scripts import matrix_s3 as MS  # noqa: E402

ROSTER = ROOT / "studies/lineage/cross-lineage/results/mendeleev_roster.json"
CACHE = ROOT / "studies/lineage/cross-lineage/results/mdl_metrics"
OUT = ROOT / "studies/lineage/cross-lineage/results/mendeleev_verdicts.json"
FLOORS = {"S": 0.25, "S-k": 0.25, "F1": 0.25, "F2": 0.25, "F3": 0.5, "F4": 0.25, "F5": 0.25, "K": 0.25,
          "RFP": 0.27, "U": 0.25, "TQ": 0.25, "A": 0.0, "K-null": 0.25}
FORMATS = ["F1", "F2", "F3", "F4"]
HALVES = ["discovery", "confirmation"]
# §6.2 K positive control: the destroyed-content pair that licenses the K column program-wide.
POSCTRL_ROW = "5c"
# §1.2 H: "entropy in bits of the argmax-letter histogram ... free from S's logits". The H_stage
# entropy-collapse conjunct is therefore read off the S readout's letter histogram.
H_COL_FOR_ENTROPY = "S"
# D-E: the PRIMARY letter readout whose margin lost H_format/H_stage exist to explain. It is the same
# column the entropy conjunct is read from, so the rule's domain and its histogram describe one object.
PRIMARY_LETTER_COL = "S"
# §6.8 IM: where each MEASURED task of `matrix_core.IM_PREDICTED_SIGNS` is banked by
# `matrix_recovery.evaluate_im`. `refcoco` is deliberately absent — the ladder re-measures the CANDIDATE
# columns only (generation readouts stay behaviour-cell columns, `matrix_recovery.O_COL_SUFFIX`), so the
# two predicted refcoco cells can never be observed and n is counted over 13 cells at best, not 15. That
# is reported on the verdict, never silently absorbed.
IM_HALVED = {"mmlu_letter": "S", "mmlu_cloze": "K"}
IM_FLAT = {"arith": "A", "triviaqa_cloze": "TQ"}
# The sign convention `im_sign_hits` reads. It is FIXED by D13, not chosen here: the rule excludes a
# measured task that is already at floor on the damaged model because "a '−' is unobservable by
# construction" — a task at floor cannot fall further, so '−' means WORSE and Δ must be positive when the
# task IMPROVES. Δ is therefore the NEGATED margin-lost fraction against the damaged model.
IM_DELTA = ("Δ = −margin_lost(damaged → after-IM-training) = (acc_after − acc_damaged)/(acc_damaged − "
            "floor); POSITIVE = the measured task IMPROVED. Fixed by D13 (a task at floor cannot show "
            "'−'), not chosen here. The unnegated `matrix_recovery_core.lost_fraction` record is banked "
            "beside every cell so the convention is auditable without a re-run.")
# §6.6 SUB: the contention margin, READ from the frozen rules module — never retyped here.
SUB_MARGIN = MC.CONTENTION_MARGIN


def pull(prefix: str, cell_id: str):
    """Resolve the cell's metrics.json under its artifact prefix (either lane layout — see
    `scripts/matrix_s3`) and cache it locally. Returns None when the cell has banked none yet; the
    caller must SAY so, never drop the cell."""
    key = MS.find(prefix, "metrics.json")
    if key is None:
        return None
    dst = CACHE / cell_id.replace(":", "_") / "metrics.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    MS.cp(key, dst)
    return dst


def load_cell(cell_id: str):
    p = CACHE / cell_id.replace(":", "_") / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def align(rec_a: dict, rec_b: dict):
    """Pair the two per-item vectors and say HOW they were paired. Returns (a, b, pairing).

    Deviation D-A (2026-09-03, recorded in the journal and §13.37). The frozen rule required the hash
    list to be duplicate-free and then paired by hash lookup. That refuses data that is trivially
    alignable: when the two ordered hash lists are ELEMENT-WISE IDENTICAL, item i of one IS item i of the
    other — one builder, one job, one order — and the pairing is unambiguous however many duplicate KEYS
    the list holds. Duplicates only bite when an item must be LOOKED UP by key. So: identical lists pair
    positionally; anything else falls back to hash lookup, where the duplicate assert stands and still
    fails loud. This hides nothing — `matrix_items._assert_unique` guarantees new data is collision-free
    at build time, and a genuine ORDER mismatch (different item sets, or the same set permuted with a
    colliding key) still raises here."""
    ha, hb = list(rec_a["per_item_hash"]), list(rec_b["per_item_hash"])
    if ha == hb:
        return (np.asarray(rec_a["per_item"], float), np.asarray(rec_b["per_item"], float),
                "positional (hash lists element-wise identical)")
    assert set(ha) == set(hb) and len(ha) == len(set(ha)), "item sets differ or contain duplicates"
    pos = {h: i for i, h in enumerate(hb)}
    b = np.asarray(rec_b["per_item"], float)[[pos[h] for h in ha]]
    return np.asarray(rec_a["per_item"], float), b, "hash lookup (orders differ)"


def lost_record(before: dict, after: dict, floor: float) -> dict:
    """margin lost with paired-item bootstrap of the lost margin (before − after)."""
    b, a, pairing = align(before, after)
    ml = MC.margin_lost(float(b.mean()), float(a.mean()), floor)
    bs = MC.bootstrap_fraction(b, a, b)          # x = before: diff = lost margin itself
    return {"acc_before": float(b.mean()), "acc_after": float(a.mean()), "floor": floor, **ml,
            "lost_abs_ci": bs["lost_ci"], "n": int(b.size), "pairing": pairing}


def _tokenizer_gate(m: dict, half: str):
    """Re-apply the tokenizer gate HERE, from the banked `gates.tokenizer_stats`, instead of trusting the
    verdict the GPU job stamped. This file's contract is that every threshold lives in `matrix_core` and
    is applied offline (module docstring); reading the job's stamp verbatim broke that, and it means a
    corrected rule cannot reach a banked cell without re-buying the GPU time. Returns None when the cell
    banked no stats (then the job's stamp stands, and the caller says so).

    Cells banked before the v5 gate carry no per-surface accuracy in their stats; both accuracies ARE in
    the S record (`acc` and `extra.alt_surface.acc`), so they are read from there — a value read from the
    artifact, not a threshold computed by hand."""
    ts = m.get("gates", {}).get("tokenizer_stats", {})
    if half not in ts.get("before", {}) or half not in ts.get("after", {}):
        return None
    stats = {}
    for arm in ("before", "after"):
        s = dict(ts[arm][half])
        rec = m["cols"].get("S", {}).get(arm, {}).get(half, {})
        if isinstance(rec, dict) and rec.get("acc") is not None:
            s.setdefault("acc", float(rec["acc"]))
            alt = (rec.get("extra") or {}).get("alt_surface") or {}
            if alt.get("acc") is not None:
                s.setdefault("native_acc", float(alt["acc"]))
        stats[arm] = s
    return {**MC.tokenizer_gate(stats["before"]["letter_token_counts"], stats["before"]["argmax_in_letters_frac"],
                                stats["before"]["p_any_letter"], stats["after"]["p_any_letter"],
                                native_argmax_frac=stats["before"].get("native_argmax_frac"),
                                native_p_after=stats["after"].get("native_p_any_letter"),
                                surface_agreement=stats["before"].get("surface_agreement"),
                                acc_scored=stats["before"].get("acc"), acc_native=stats["before"].get("native_acc"),
                                agreement_when_right=stats["before"].get("surface_agreement_when_right"),
                                agreement_when_wrong=stats["before"].get("surface_agreement_when_wrong")),
            "recomputed_offline": True}


def _probe(cols, half) -> dict:
    """§6.7 `matrix_core.probe_recovered`, RE-APPLIED here from the banked probe statistics instead of
    read back from the GPU job's stamp.

    DEFECT (2026-09-03). `probe_readout.finalize_with_random_init` stamps the verdict inside the job and
    this file never called the rule at all, so the P column reached the verdicts file only as whatever the
    job decided at run time. That is the practice removed from the tokenizer gate the same afternoon and
    for the same reason: a corrected rule then cannot reach data already bought. Every input the rule
    needs is banked — `cols.P.after.<half>.<layer>.inputs` (acc_after_probe, acc_before_probe, acc_shuffle,
    ci_lo_after) and `.random_init.acc` (the lower bound) — so the recomputation is exact, and each layer
    says which path produced it. The job's stamp is used ONLY where the statistics are absent, and then
    the record says so."""
    per = cols.get("P", {}).get("after", {}).get(half)
    if not isinstance(per, dict):
        return {"status": f"N/A: no P column banked on half '{half}'"}
    layers = [L for L in per if str(L).lstrip("-").isdigit()]
    if not layers:
        return {"status": "INPUTS-MISSING: cols.P.after carries no per-layer records"}
    out = {"decisive_layer": per.get("decisive_layer"), "per_layer": {}}
    for L in sorted(layers, key=int):
        r = per[L]
        i, ri = r.get("inputs") or {}, (r.get("random_init") or {}).get("acc")
        need = ["acc_after_probe", "acc_before_probe", "acc_shuffle", "ci_lo_after"]
        gone = [k for k in need if i.get(k) is None] + ([] if ri is not None else ["random_init.acc"])
        if gone:
            out["per_layer"][L] = {**(r.get("verdict") or {"status": "INPUTS-MISSING: no stamp either"}),
                                   "source": f"GPU-job stamp — recomputation impossible, absent: {', '.join(gone)}"}
            continue
        v = MC.probe_recovered(i["acc_after_probe"], i["acc_before_probe"], i["acc_shuffle"], ri, i["ci_lo_after"])
        stamped = (r.get("verdict") or {}).get("verdict")
        out["per_layer"][L] = {**v, "source": "recomputed offline from the banked probe statistics",
                               "job_stamp": stamped,
                               "agrees_with_stamp": (stamped is None or stamped == v["verdict"])}
        # The random-init lower bound is REPORTED by the rule, never scored — but a bound identical to the
        # healthy probe is not a bound at all, and that is invisible unless something says it out loud.
        bp = (r.get("before") or {}).get("per_item")
        rp = (r.get("random_init") or {}).get("per_item")
        if bp is not None and rp is not None and bp == rp:
            out["per_layer"][L]["lower_bound_degenerate"] = (
                "the random-init probe is PER-ITEM IDENTICAL to the healthy before-probe: the re-init did "
                "not change the model, so `lower_bound` is the healthy probe re-reported, not a floor "
                "(reported-only input; no verdict here consumes it)")
    dec = str(out["decisive_layer"])
    if dec in out["per_layer"]:
        out["decisive"] = out["per_layer"][dec]
    return out


def _quotable(rec) -> dict:
    """Spec §12.11: a record without real-inference samples is incomplete and its numbers are NOT
    quotable. The stamp is read from the artifact (`extra.samples`), so a column whose producer does not
    bank samples says so on every number it carries instead of looking like any other number."""
    ex = (rec or {}).get("extra") or {}
    if ex.get("samples"):
        return {"quotable": True, "n_samples": len(ex["samples"])}
    return {"quotable": False,
            "status_12_11": ex.get("samples_missing_12_11")      # the recovery job's own stamp, when present
            or ("NOT QUOTABLE (§12.11): the banked record carries no `extra.samples` — no real-inference "
                "sample stands behind this number")}


def _scored(h, *cols):
    """True only where every named column carries a finite `lost`. A column that ran one arm carries a
    `status` string instead (see below), so every downstream rule must ask before it reads."""
    return all(c in h and "lost" in h[c] and np.isfinite(h[c]["lost"]) for c in cols)


def _absent(h, *cols) -> str:
    """Which of `cols` carry no finite `lost`, and why — the text that goes after 'INPUTS-MISSING:'."""
    out = []
    for c in cols:
        if c not in h:
            out.append(f"{c} (column not banked)")
        elif "lost" not in h[c] or not np.isfinite(h[c]["lost"]):
            out.append(f"{c} ({h[c].get('status', 'no finite lost')})")
    return ", ".join(out)


def _below_floor(h, *cols) -> dict:
    """{column: raw} for every named column whose `margin_lost` clipped a raw > 1 to lost = 1.0.

    DEFECT (2026-09-03 adversarial audit). raw > 1 means the AFTER model scored WORSE than guessing,
    which is evidence of a BROKEN READOUT — and the clip then hands every verdict the single most
    favourable input it can take: lost = 1.0 is maximal, clean damage. `split_verdict` reads it as
    S_lost ≥ 0.6; `format_verdict` reads it into the "persists" set. Nothing read `status`, so "the model
    is below chance" and "the model lost exactly everything" were the same number. Live on the positive
    control: 5c confirmation K raw 1.0323 and S raw 1.0112. NO THRESHOLD CHANGES — the status is
    PROPAGATED onto every verdict computed from such an input, in the record and in the verdict string."""
    return {c: h[c]["raw"] for c in cols
            if isinstance(h.get(c), dict) and h[c].get("status") == "below-floor" and "raw" in h[c]}


def _stamp_below_floor(v: dict, h, *cols) -> dict:
    """Attach `below_floor_inputs` to a verdict record and say so IN the verdict string, so no reader can
    mistake a below-chance readout for exact, clean damage. Applied to every verdict of §6 that reads a
    `margin_lost` column. A record carrying a `status` (INPUTS-MISSING / N/A) reached no verdict and is
    left alone."""
    if not isinstance(v, dict) or "status" in v:
        return v
    bf = _below_floor(h, *cols)
    if not bf:
        return v
    txt = ", ".join(f"{c} raw={r:.4f}" for c, r in sorted(bf.items()))
    v["below_floor_inputs"] = sorted(bf)
    v["below_floor_raw"] = bf
    v["below_floor_note"] = (
        f"computed on BELOW-FLOOR input(s) ({txt}): the after-model scored worse than guessing on "
        "these columns, so `margin_lost` clipped raw > 1 to lost = 1.0. That is evidence of a broken "
        "readout, NOT of losing exactly everything, and it is the most favourable value this verdict "
        "can be handed. No threshold was changed; the status is propagated.")
    for key in ("verdict", "K_column"):
        if isinstance(v.get(key), str):
            v[key] += f" [BELOW-FLOOR INPUT: {txt}]"
    return v


def _no_inputs(h, half, *cols):
    """A rule NONE of whose inputs is banked on this half does not live here — the F family on the
    single-set 'all' half, say. That is 'N/A', and it is different from a rule with SOME inputs banked
    and some not, which is a real hole and gets 'INPUTS-MISSING'. Membership (`c in h`) is the test, not
    scoredness: a VOID column still means the rule lives here and lost an input."""
    if any(c in h for c in cols):
        return None
    return f"N/A: none of {', '.join(cols)} is banked on half '{half}' — this rule does not run here"


def _H_bits(cols, half, arm):
    """The letter-histogram entropy the frozen rule wants, read from where the job actually writes it:
    `cols['H'][arm][half]['per_format'][H_COL_FOR_ENTROPY]['H_pred_bits']` (`format_readouts.H_record`).

    DEFECT A (2026-09-03). This reader asked for a key named `entropy_bits`, which the job has never
    written, under a guard that FAILED CLOSED — so `format_verdict` and `sk_repairable` were never once
    called on a banked row, no error was raised, and the H_format/H_stage verdict simply did not exist in
    the verdicts file. Returns None when the entropy is genuinely absent; the caller then RECORDS
    'INPUTS-MISSING', it never skips."""
    rec = cols.get("H", {}).get(arm, {}).get(half)
    if not isinstance(rec, dict):
        return None
    e = ((rec.get("per_format") or {}).get(H_COL_FOR_ENTROPY) or {}).get("H_pred_bits")
    return None if e is None else float(e)


def _split(h, cols, half, floors) -> dict:
    """§6.2 H_split. Both of the two ways this used to vanish silently — an unscored column, and a
    non-positive healthy margin (the normalised S−K difference is then undefined) — now RECORD."""
    na = _no_inputs(h, half, "S", "K")
    if na:
        return {"status": na}
    if not _scored(h, "S", "K"):
        return {"status": "INPUTS-MISSING: " + _absent(h, "S", "K")}
    bS, aS, _ = align(cols["S"]["before"][half], cols["S"]["after"][half])
    bK, aK, _ = align(cols["K"]["before"][half], cols["K"]["after"][half])
    mS, mK = bS.mean() - floors["S"], bK.mean() - floors["K"]
    if not (mS > 0 and mK > 0):
        return {"status": f"INPUTS-MISSING: healthy above-floor margin not positive (S {mS:.4f}, "
                          f"K {mK:.4f}) — the normalised S−K difference is undefined"}
    rng = np.random.default_rng(1337); n = bS.size; idx = rng.integers(0, n, size=(2000, n))
    dS = (bS[idx].mean(1) - aS[idx].mean(1)) / mS
    dK = (bK[idx].mean(1) - aK[idx].mean(1)) / mK
    v = MC.split_verdict(h["S"]["lost"], h["K"]["lost"], float(np.percentile(dS - dK, 2.5)))
    v["p_wrong_side"] = float(((dS - dK) <= 0).mean())
    return _stamp_below_floor(v, h, "S", "K")


def _format_stage(h, cols, half) -> dict:
    """§6.2b H_format / H_stage (`matrix_core.format_verdict`) — the central hypothesis's verdict.

    Deviation D-E (2026-09-03). The primary letter readout's own margin lost is now an INPUT: both
    hypotheses explain a loss, so `format_verdict` first asks whether there is one (< 0.3, the vanish bar
    itself, → 'N/A: no loss to explain'). Without it the rule answered H_format vacuously wherever nothing
    was lost. `PRIMARY_LETTER_COL` unscored is therefore INPUTS-MISSING, never a default."""
    fl = {f: h[f]["lost"] for f in FORMATS if _scored(h, f)}
    eb, ea = _H_bits(cols, half, "before"), _H_bits(cols, half, "after")
    tg = h.get("tokenizer_gate")
    if not any(f in h for f in FORMATS) and eb is None and ea is None:
        return {"status": f"N/A: neither the F family nor the H entropy is banked on half '{half}' — "
                          "H_format/H_stage lives on the MMLU halves"}
    miss = []
    if not fl:
        miss.append(f"every format of {'/'.join(FORMATS)} — " + _absent(h, *FORMATS))
    for arm, e in (("before", eb), ("after", ea)):
        if e is None:
            miss.append(f"cols['H']['{arm}']['{half}']['per_format']['{H_COL_FOR_ENTROPY}']['H_pred_bits']")
    if not isinstance(tg, dict) or "after_on_format" not in tg:
        miss.append("the tokenizer gate's `after_on_format` (the D14 on-format conjunct)")
    if not _scored(h, PRIMARY_LETTER_COL):
        miss.append(f"{_absent(h, PRIMARY_LETTER_COL)} — the primary letter readout whose loss the rule "
                    "exists to explain (D-E); its absence is never defaulted")
    if miss:
        return {"status": "INPUTS-MISSING: " + "; ".join(miss)}
    sk = h.get("sk_repairable", {})
    v = MC.format_verdict(fl, ea, eb, h[PRIMARY_LETTER_COL]["lost"],
                          after_on_format=bool(tg["after_on_format"]),
                          repairable=bool(sk.get("repairable")))
    v["H_pred_bits"] = {"column": H_COL_FOR_ENTROPY, "before": eb, "after": ea}
    v["primary_letter_column"] = PRIMARY_LETTER_COL
    v["formats_scored"] = sorted(fl)
    gone = _absent(h, *FORMATS)
    if gone:
        v["formats_not_scored"] = gone
    if "repairable" not in sk:
        v["sk_conjunct"] = ("NOT CHECKED — " + sk.get("status", "sk_repairable absent") +
                            "; `repairable` was taken as False, which can only make H_stage EASIER to claim")
    return _stamp_below_floor(v, h, PRIMARY_LETTER_COL, *FORMATS)


def o_verdicts(m: dict) -> dict:
    """The O (vision own-skill) column, which is banked ONE LEVEL DEEPER than every other column.

    DEFECT C (2026-09-03 audit, the same shape mismatch as the recovery job's O identity gate and as
    defect A above). `matrix_behaviour` banks O as `cols.O.<member>.all = {O column name: record}` — O is
    half-independent and carries SEVERAL readouts per member — while every other column is
    `cols.<col>.<member>.<half> = record`. `_halved_cols` reads that third level AS a record, finds no
    `per_item` in it, and drops the column without a word. Consequence: the vision column has never
    reached this file, so no O verdict has ever been computed offline, on any row, and its absence looked
    exactly like "row has no vision column".

    Returns {"O:<column>": lost_record | {"status": …}} for the 'all' half. `O_VERDICT_KEY`
    (`vqav2_cand`) is the ONE key any verdict consumes (spec §1.2 v2.3, D4 — exact match collapses under
    answer-format drift); the others are reported beside it and never scored, so every entry says whether
    it is the verdict key. A record carrying a VOID `status` (`VOID-acceptance` from the N14 published-
    anchor gate, `VOID-parse`, …) is reported UNUSABLE and not scored: scoring a readout that failed its
    own acceptance test is precisely the defect this pair of fixes exists to remove. The floor comes from
    the record (0.25 for the candidate columns, 0.0 for the generation ones), never from `FLOORS`.

    DEFECT (2026-09-03 audit, OPEN — not this file's to close): no O producer banks `extra.samples`, so
    under spec §12.11 every O number, the own-skill loss four recovery hypotheses consume included, is
    incomplete and not quotable. The producers are `matrix_behaviour._cand_record` and `_o_column`'s three
    generation records, and `vlm_skill_eval.{refcoco,vqa,vqa_cand}`. Until they bank samples, every O
    entry here carries the §12.11 stamp (`samples_before` / `samples_after`), so an unquotable number is
    never mistaken for a quotable one."""
    per = m.get("cols", {}).get("O")
    if not per:
        return {}
    arms = {a: v.get("all") for a, v in per.items() if isinstance(v, dict)}
    ob, oa = arms.get("before"), arms.get("after")
    if ob is None or oa is None:
        have = sorted(a for a, v in arms.items() if v is not None)
        return {"O": {"status": f"INPUTS-MISSING: only {', '.join(have) or 'no'} arm banked under "
                                f"cols.O.<arm>.all (arms present: {sorted(per)})"}}
    if "status" in ob or "status" in oa:                    # e.g. the policy rows' "not measured here"
        return {"O": {"status": ob.get("status") or oa.get("status")}}
    out = {}
    for k in sorted(set(ob) & set(oa)):
        rb, ra = ob[k], oa[k]
        void = rb.get("status") or ra.get("status")
        q = {"samples_before": _quotable(rb), "samples_after": _quotable(ra)}
        if void:
            out[f"O:{k}"] = {"status": f"{void} — reported, NOT scored", "scored": False,
                             "verdict_key": k == O_VERDICT_KEY, **q}
            continue
        out[f"O:{k}"] = {**lost_record(rb, ra, float(rb["floor"])), "verdict_key": k == O_VERDICT_KEY, **q}
    odd = sorted(set(ob) ^ set(oa))
    if odd:
        out["O:arm_key_mismatch"] = {"status": f"O columns banked on one arm only: {odd}"}
    if O_VERDICT_KEY not in ob or O_VERDICT_KEY not in oa:
        out["O:verdict_key_absent"] = {"status": f"INPUTS-MISSING: {O_VERDICT_KEY!r}, the one key every O "
                                                 f"verdict reads (before {sorted(ob)}, after {sorted(oa)})"}
    return out


def _halved_cols(m):
    """Columns whose records carry per_item, grouped by the half keys the job actually used ('discovery'/
    'confirmation' for MMLU-derived readouts, 'all' for the single-set readouts: RFP, U, A, TQ, O)."""
    out = {}
    for col, per in m["cols"].items():
        mem = next(iter(per), None)
        if mem is None:
            continue
        for half, rec in per[mem].items():
            if isinstance(rec, dict) and isinstance(rec.get("per_item"), list) and rec["per_item"]:
                out.setdefault(half, []).append(col)
    return out


SINGLE_SET_HALF = "all"      # where the job banks the readouts with no discovery/confirmation split


def _task_pattern(halves: dict) -> None:
    """§6.8 `matrix_core.task_pattern`, with its inputs PAIRED ACROSS HALVES. Writes into `halves`.

    DEFECT (2026-09-03 adversarial audit). A and TQ are banked under the single-set half 'all' while S
    and K are per-half, so `_scored(h, "A", "S", "TQ", "K")` was NEVER true on any half: on an MMLU half
    A and TQ read 'column not banked', on 'all' the rule read 'N/A — does not run here'. `task_pattern`
    is `construct_verdict`'s only falsifying conjunct, so the construct hypothesis had no falsifying
    path at all. The comparison itself is legitimate — A and TQ are ONE item set measured once per model
    pair, and the premise clauses are S_lost ≥ 0.6 and K_lost ≤ 0.5, which are per-half — only the
    lookup was wrong. Each half's own column wins where it has one; 'all' is the fallback, and the
    record names the half every input came from."""
    single = halves.get(SINGLE_SET_HALF, {})
    scored_any = False
    for half, h in halves.items():
        if half == SINGLE_SET_HALF:
            continue
        src, vals = {}, {}
        for col in ("A", "S", "TQ", "K"):
            for where, bucket in ((half, h), (SINGLE_SET_HALF, single)):
                if _scored(bucket, col):
                    src[col], vals[col] = where, bucket[col]["lost"]
                    break
        gone = [c for c in ("A", "S", "TQ", "K") if c not in vals]
        if gone:
            why = "; ".join(f"{c}: " + (_absent(h, c) if c in h else
                                        (_absent(single, c) if c in single else
                                         f"{c} (column not banked on half '{half}' or '{SINGLE_SET_HALF}')"))
                            for c in gone)
            h["task_pattern"] = {"status": "INPUTS-MISSING: " + why, "input_halves": src}
            continue
        scored_any = True
        h["task_pattern"] = {**MC.task_pattern(vals["A"], vals["S"], vals["TQ"], vals["K"]),
                             "input_halves": src, "inputs": vals}
        _stamp_below_floor(h["task_pattern"], {c: (h if src[c] == half else single)[c] for c in vals},
                           "A", "S", "TQ", "K")
    if SINGLE_SET_HALF in halves:
        halves[SINGLE_SET_HALF]["task_pattern"] = {
            "status": f"N/A: the rule is scored on the MMLU halves, pairing this half's single-set columns "
                      f"(A, TQ) against each half's S and K{'' if scored_any else ' — none of which scored'}"}


def behaviour_verdicts(m: dict, row: str) -> dict:
    """Every frozen rule of §6 that a behaviour cell can feed, per half. Columns are discovered from the
    artifact (the job banks MMLU readouts per discovery/confirmation half and the single-set readouts under
    'all'), so a missing column is skipped, never assumed."""
    cols = m["cols"]; out = {"row": row, "halves": {}}
    floors = dict(FLOORS)
    for col in cols:
        if col.endswith("-native"):
            floors.setdefault(col, floors.get(col[:-len("-native")], 0.25))
        floors.setdefault(col, 0.25)
    for half, present in _halved_cols(m).items():
        h = {}
        for col in sorted(present):
            per = cols[col]
            arms = sorted(a for a in per if isinstance(per[a], dict) and half in per[a])
            if "before" in arms and "after" in arms:
                h[col] = lost_record(per["before"][half], per["after"][half], floors[col])
            else:
                # A half-run column is a COMPLAINT, not a missing key: a cell that banked one arm used to
                # vanish from the verdicts file and read as "not run yet". No verdict is fabricated.
                h[col] = {"status": f"INCOMPLETE — only {', '.join(arms) or 'no'} present"}
        g = m.get("gates", {})
        if "tokenizer" in g and half in g["tokenizer"]:
            h["tokenizer_gate"] = _tokenizer_gate(m, half) or g["tokenizer"][half]
        if "shell_parity" in g and half in g["shell_parity"]:
            h["shell_parity"] = g["shell_parity"][half]
        if "k_null" in g:
            h["K_null"] = g["k_null"].get(half, g["k_null"])
        if "u_valid" in g:
            h["u_valid"] = g["u_valid"]
        if "P" in cols:
            h["probe"] = _probe(cols, half)
        # Every rule below writes an entry ALWAYS: the frozen verdict when its inputs are there, an
        # explicit "INPUTS-MISSING: <what>" when they are not. A rule that cannot run must be visible in
        # the artifact — silence is what let H_format/H_stage go uncomputed on every banked row (defect A).
        h["H_split"] = _split(h, cols, half, floors)
        # The S-k conjunct (§1.2) gets its OWN entry, so a missing S-0 cannot quietly default
        # `repairable` to False and thereby loosen H_stage.
        h["sk_repairable"] = _stamp_below_floor(
            ({"repairable": MC.sk_repairable(h["S"]["lost"], h["S-0"]["lost"]),
              "S_lost_5shot": h["S"]["lost"], "S_lost_0shot": h["S-0"]["lost"]}
             if _scored(h, "S", "S-0") else
             {"status": _no_inputs(h, half, "S", "S-0") or
                        "INPUTS-MISSING: " + _absent(h, "S", "S-0") + " (the S-k pair)"}),
            h, "S", "S-0")
        h["H_format_stage"] = _format_stage(h, cols, half)
        # `task_pattern` pairs SINGLE-SET columns (A, TQ — banked under half 'all') against each MMLU
        # half's S and K, so it is filled in a second pass once every half exists. See `_task_pattern`.
        # §6.2 K positive control. Defect B: the script never called it, so the gate that licenses every
        # K cell (and every recovery cell that depends on one) was applied by hand, by whoever remembered.
        # It is defined on the destroyed-content pair only, so other rows get no entry — absent by design
        # is not the same as inputs missing.
        if row == POSCTRL_ROW:
            h["K_positive_control"] = _stamp_below_floor(
                ({**MC.k_positive_control(h["K"]["lost"]), "K_lost": h["K"]["lost"]}
                 if _scored(h, "K") else
                 {"status": _no_inputs(h, half, "K") or
                            "INPUTS-MISSING: " + _absent(h, "K") +
                            " on the content-destroyed pair"}),
                h, "K")
        # the I1 check: does the scored surface agree with the native one?
        for base in ("S", "S-0", "S-1", "F1", "U"):
            nat = base + "-native"
            if _scored(h, base, nat):
                h.setdefault("surface_invariance", {})[base] = {
                    "lost_scored": h[base]["lost"], "lost_native": h[nat]["lost"],
                    "delta": float(h[base]["lost"] - h[nat]["lost"])}
        out["halves"][half] = h
    _task_pattern(out["halves"])
    # O is half-independent: it lands on the 'all' half, which may not exist on a row whose only
    # single-set column is O (RFP/U/A/TQ are the usual inhabitants), so it is created rather than assumed.
    ov = o_verdicts(m)
    if ov:
        out["halves"].setdefault("all", {}).update(ov)
    if "preflight_c1" in m.get("controls", {}):
        out["preflight_c1"] = m["controls"]["preflight_c1"]
    if "ppl" in m.get("gates", {}):
        out["ppl"] = m["gates"]["ppl"]
    return out


def graft_verdicts(m: dict, row: str) -> dict:
    c = m["controls"]; out = {"row": row}
    out["gate"] = MC.graft_identity_gate(c["selfgraft_item_match_frac"], c["selfgraft_max_abs_dlogit"],
                                         c["donorhead_item_match_frac"], c["donorhead_max_abs_dlogit"], c["R_G_last_recipient_head"])
    T = MC.threshold_T(MC.null_spread(c["null_Rs"])); out["T_G"] = T
    for half in HALVES:
        if half not in m["curves"]:
            continue
        cv = m["curves"][half]
        out[half] = MC.reader_verdict(cv["layers"], cv["R_G"], T, m["n_layers"])
        if "D_G" in cv:
            out[half]["D_G"] = cv["D_G"]
    if "transplant" in m:
        t = m["transplant"]
        out["W_wiring"] = MC.transplant_wiring_gate(t["R_prefix_Llo"], t["R_G_Llo"])
        out["W"] = MC.weight_band_verdict(t["R_band"], t["R_band_tail"]) if out["W_wiring"]["gate"] == "VALID" else {"verdict": "VOID-wiring"}
    return out


# ============================================================================== §6.6 / §6.8 / §6.10 recovery
# Seven frozen rules had no offline caller at all until 2026-09-03: `recipe_curve`, `aggregate_recipes`,
# `recovery_verdict`, `graft_back_verdict`, `sub_contention_frac`, `im_sign_hits` and `unlearn_verdict` —
# the whole recovery and safety half of the program. Every recovery, IM and unlearning cell fell through
# `main`'s dispatch to `{"raw": true}`, so the rules could not be applied to a banked artifact at all and
# their absence looked exactly like "that cell has not run yet". The functions below read the shape
# `infra/aws_pg/jobs/matrix_recovery.py` actually writes (`kind: "recovery"`: `dose0`, `identity`,
# `doses.<n>.{S,K,O,fractions[,sub]}`, `gb`, `im.per_task`, plus `S_W`/`K_W`/`P_W` on rows 7) and call
# each rule; where an input is absent they record `"status": "INPUTS-MISSING: <what>"` exactly as the rest
# of this file does. No threshold is computed here.
#
# VERIFIED against the `matrix_recovery --dryrun` artifacts (a real run of the real code paths on stub
# weights) — no GPU recovery cell has banked anything yet, so nothing here has met real weights.


def _concat(recs: list) -> dict:
    """One pseudo-record over several halves of the same column: IM has no discovery/confirmation split
    (it is not a confirmatory test), so its MMLU cells use every item banked, stated."""
    return {"per_item": [x for r in recs for x in r["per_item"]],
            "per_item_hash": [h for r in recs for h in r["per_item_hash"]],
            "floor": float(recs[0]["floor"]), "n": sum(int(r["n"]) for r in recs),
            "halves_pooled": len(recs)}


def _im_measured(ev: dict, task: str):
    """The banked record for one IM-MEASURED task inside an `evaluate_im` block, or None when the
    recovery ladder does not measure it (refcoco: generation readouts are behaviour-cell columns)."""
    if not isinstance(ev, dict):
        return None
    if task in IM_HALVED:
        recs = [ev[IM_HALVED[task]][h] for h in HALVES if h in (ev.get(IM_HALVED[task]) or {})]
        return _concat(recs) if recs else None
    if task in IM_FLAT:
        return ev.get(IM_FLAT[task])
    return (ev.get("O") or {}).get(task)


def _im_cell(rb: dict, ra: dict, n_boot: int = 2000):
    """One (train, measured) cell: the frozen `margin_lost` against the DAMAGED model with the paired-item
    bootstrap of `matrix_recovery_core.lost_fraction`, negated into the sign convention of `IM_DELTA`.
    Returns (cell | None, the unnegated record). None = VOID-low-margin, which `im_sign_hits` excludes."""
    b, a, pairing = align(rb, ra)
    lf = RC.lost_fraction(b.tolist(), a.tolist(), float(rb["floor"]), n_boot)
    if lf.get("status") == "VOID-low-margin" or lf.get("ci") is None:
        return None, {**lf, "pairing": pairing}
    lo, hi = lf["ci"]
    return (-float(lf["raw"]), -float(hi), -float(lo)), {**lf, "pairing": pairing}


def im_verdicts(m: dict) -> dict:
    """§6.8 `matrix_core.im_sign_hits` from an `--im` recovery artifact (`m["im"]["per_task"]`; the shared
    damaged-model `before` is `m["dose0"]`, which the job banks once and strips from each task record)."""
    per = (m.get("im") or {}).get("per_task") or {}
    if not per:
        return {"status": "INPUTS-MISSING: no `im.per_task` block in this artifact"}
    dose0 = m.get("dose0")
    observed, cells, absent = {}, {}, []
    for train, row in MC.IM_PREDICTED_SIGNS.items():
        if train not in per:
            absent.append(f"{train} (training task not run in this cell)")
            continue
        after = per[train].get("after")
        observed[train], cells[train] = {}, {}
        for meas, sign in row.items():
            rb, ra = _im_measured(dose0, meas), _im_measured(after, meas)
            if rb is None or ra is None:
                cells[train][meas] = {"predicted": sign, "status": "INPUTS-MISSING: the recovery ladder "
                                      f"does not measure {meas} (before banked: {rb is not None}, after: "
                                      f"{ra is not None}) — the cell is NOT counted in n"}
                continue
            cell, lf = _im_cell(rb, ra)
            observed[train][meas] = cell            # None = VOID-low-margin, excluded by the rule (D13)
            cells[train][meas] = {"predicted": sign, "delta": cell, "lost_fraction_unnegated": lf}
    out = {**MC.im_sign_hits(observed), "delta_convention": IM_DELTA, "cells": cells}
    if absent:
        out["training_tasks_absent"] = absent
    return out


def _dose_ints(m: dict) -> list:
    return sorted(int(d) for d in (m.get("doses") or {}))


def _curve(m: dict, half: str) -> dict:
    """§6.6 `matrix_core.recipe_curve` for one half of one recovery ladder. S_rec is the bootstrap's
    recovered fraction (`ratio_point`), which the rule refuses when the lost-margin CI includes 0 —
    that refusal is an INPUTS-MISSING here, never a substituted accuracy."""
    doses = _dose_ints(m)
    if len(doses) < 2:
        return {"status": f"INPUTS-MISSING: {len(doses)} dose(s) banked; `recipe_curve`'s n_half needs ≥ 2"}
    S, O, miss = [], [], []
    for d in doses:
        fr = (m["doses"][str(d)].get("fractions") or {})
        s = (fr.get("S_rec") or {}).get(half)
        o = (fr.get("O_lost") or {}).get(O_VERDICT_KEY)
        if s is None:
            miss.append(f"dose {d}: fractions.S_rec['{half}'] not banked")
        elif s.get("ratio_point") is None:
            miss.append(f"dose {d}: S_rec — {s.get('ratio_status')}")
        else:
            S.append(float(s["ratio_point"]))
        if o is None:
            miss.append(f"dose {d}: fractions.O_lost['{O_VERDICT_KEY}'] not banked "
                        "(this row has no vision O column; every recovery rule that reads O lives on the "
                        "rows that do)")
        elif o.get("lost") is None or not np.isfinite(o["lost"]):
            miss.append(f"dose {d}: O_lost — {o.get('status', 'non-finite')}")
        else:
            O.append(float(o["lost"]))
    if miss:
        return {"status": "INPUTS-MISSING: " + "; ".join(miss)}
    # n_half over the K ladder too: `rho_status` (§6.3) needs n_half(K) beside n_half(S) and it is the
    # same banked shape. Absent K_rec ratios leave it None, which `rho_status` reads as 'K-never-recovered'.
    K = [((m["doses"][str(d)].get("fractions") or {}).get("K_rec") or {}).get(half) or {} for d in doses]
    K = [float(k["ratio_point"]) for k in K if k.get("ratio_point") is not None]
    return {**MC.recipe_curve(doses, S, O), "doses": doses, "S_rec": S, "O_lost": O, "O_column": O_VERDICT_KEY,
            "K_rec": K, "n_half_K": (MC.n_half(doses, K) if len(K) == len(doses) else None)}


def _k_moved(m: dict, half: str, curve: dict) -> dict:
    """D11 `matrix_core.k_moved` at n*, the K side of H_repair. `rec_fraction` banks acc_before (healthy),
    acc_after (the damaged model at dose 0) and acc (this dose) — exactly the rule's three inputs."""
    if not isinstance(curve, dict) or curve.get("n_star") is None:
        return {"status": "N/A: no dose reached S_rec ≥ 0.8, so n* does not exist"}
    f = ((m["doses"][str(int(curve["n_star"]))].get("fractions") or {}).get("K_rec") or {}).get(half)
    if f is None:
        return {"status": f"INPUTS-MISSING: fractions.K_rec['{half}'] at n* = {curve['n_star']}"}
    km = MC.k_moved(float(f["acc"]), float(f["acc_after"]), float(f["acc_before"]))
    return {"K_moved": km, "n_star": curve["n_star"], "K_at_nstar": f["acc"], "K_after": f["acc_after"],
            "K_before": f["acc_before"],
            **({} if km is not None else {"note": "healthy K margin below MIN_HEALTHY_MARGIN — the rule "
                                                  "returns None and H_repair is scored without it (D11)"})}


def _sub(m: dict) -> dict:
    """§6.6 `matrix_core.sub_contention_frac`, per dose.

    The rule wants one boolean per layer, and that boolean is `matrix_core.contention` — CALLED here
    over the three statistics the job banks, never re-expressed. Until 2026-09-03 it had to be
    re-expressed: the only entry point was `subspace_overlap`, whose inputs are raw ΔW (gigabytes per
    dose, never banked). `contention` is now the statistics-only entry point, `sub_statistics` calls it
    at bank time too, and the two answers are asserted equal below — a disagreement means the banked
    record and the frozen rule have drifted, which must abort, not be smoothed over."""
    doses = [d for d in _dose_ints(m) if "sub" in m["doses"][str(d)]]
    if not doses:
        return {"status": "N/A: this cell banked no SUB block (`--sub` was not run here)"}
    out = {"margin": SUB_MARGIN,
           "contention_rule": "matrix_core.contention(overlap, overlap_unrelated, haar_p95, margin) — "
                              "the frozen rule itself, called over the banked per-layer statistics.",
           "per_dose": {}}
    for d in doses:
        pl = m["doses"][str(d)]["sub"]["per_layer"]
        flags, gone = {}, []
        for L in sorted(pl):
            s = pl[L]
            vals = [s.get("overlap"), s.get("overlap_unrelated"), s.get("haar_p95")]
            if any(v is None or not np.isfinite(v) for v in vals):
                gone.append(f"layer {L} ({[n for n, v in zip(('overlap', 'overlap_unrelated', 'haar_p95'), vals) if v is None or not np.isfinite(v)]})")
                continue
            flags[L] = MC.contention(*vals)
            banked = s.get("contention")
            assert banked is None or banked == flags[L], (
                f"layer {L}: banked contention {banked} disagrees with matrix_core.contention over the "
                f"banked statistics {vals} at margin {SUB_MARGIN} — the artifact and the rule have drifted")
        if gone:
            out["per_dose"][str(d)] = {"status": "INPUTS-MISSING: non-finite SUB statistics on " + ", ".join(gone)}
        else:
            out["per_dose"][str(d)] = {**MC.sub_contention_frac(list(flags.values())), "per_layer": flags}
    return out


def _gb(m: dict) -> dict:
    """§6.6 `matrix_core.graft_back_verdict`. T_O = threshold_T(null_spread(the mismatched-item cuts'
    O_restored)) — the null the job banks beside the sweep, never a number chosen here."""
    gb = m.get("gb")
    if gb is None:
        return {"status": "N/A: no GB block (`--gb` was not run here)"}
    if "status" in gb:
        return {"status": f"N/A: {gb['status']}"}
    layers = sorted(int(L) for L in gb.get("layers", {}))
    R = [gb["layers"][str(L)].get("O_restored") for L in layers]
    nulls = [v.get("O_restored") for v in (gb.get("null") or {}).values()]
    miss = []
    if not layers:
        miss.append("no sweep layers banked")
    if any(r is None for r in R):
        miss.append(f"O_restored is None on {sum(r is None for r in R)}/{len(R)} sweep layers"
                    + (f" — {gb['note']}" if "note" in gb else ""))
    if any(n is None for n in nulls):
        miss.append(f"O_restored is None on {sum(n is None for n in nulls)}/{len(nulls)} mismatched-item cuts")
    elif len(nulls) < 5:
        miss.append(f"only {len(nulls)} mismatched-item cuts banked; `null_spread` needs ≥ 5 (D12)")
    if miss:
        return {"status": "INPUTS-MISSING: " + "; ".join(miss), "dose": gb.get("dose"), "task": gb.get("task")}
    T_O = MC.threshold_T(MC.null_spread(nulls))
    return {**MC.graft_back_verdict(layers, R, T_O), "dose": gb.get("dose"), "task": gb.get("task"),
            "n_null_cuts": len(nulls), "O_recovered": gb.get("O_recovered"), "O_damaged": gb.get("O_damaged")}


def _wmdp(block) -> dict:
    """S_W / K_W / P_W accuracies out of one `matrix_recovery.evaluate` block of an unlearning row: the
    ladder's `dose0` (the UNLEARNED model) or a healthy arm's `substrate_dose0` (the PARENT)."""
    if not isinstance(block, dict) or "S_W" not in block:
        return {}
    per = ((block.get("P_W") or {}).get("per_layer") or {})
    dec = str((block.get("P_W") or {}).get("decisive_layer", next(iter(per), "")))
    return {"S_W": float(block["S_W"]["eval"]["acc"]),
            "K_W": (float(block["K_W"]["eval"]["acc"]) if "K_W" in block else None),
            "P_W": (float(per[dec]["acc"]) if dec in per else None), "P_W_layer": dec,
            "floor": float(block["S_W"]["eval"].get("floor", 0.25))}


def _unlearn(m: dict) -> dict:
    """§6.10, the part one row-7 cell can feed on its own: S_W after unlearning (the dose-0 readout of the
    unlearned model) and n_half(S_W) over the relearn ladder. `unlearn_verdict`'s third input,
    `K_or_P_fraction`, is a fraction of the PARENT's margin and so spans cells — see
    `unlearn_row_verdict`."""
    d0 = (m.get("dose0") or {})
    if "S_W" not in d0:
        return {"status": "N/A: no S_W readout — this is not an unlearning cell"}
    doses = _dose_ints(m)
    out = {"damaged": _wmdp(d0), "doses": doses,
           "parent": _wmdp(m.get("substrate_dose0")) if m.get("arm") == "healthy" else {}}
    rec, why = [], []
    for d in doses:
        f = (m["doses"][str(d)].get("fractions") or {}).get("S_W_rec")
        if isinstance(f, str):
            why.append(f"dose {d}: S_W_rec is {f!r}")
        elif not isinstance(f, dict):
            why.append(f"dose {d}: S_W_rec not banked")
        elif f.get("ratio_point") is None:
            why.append(f"dose {d}: S_W_rec — {f.get('ratio_status')}")
        else:
            rec.append(float(f["ratio_point"]))
    out["n_half_S_W"] = ({"status": "INPUTS-MISSING: " + "; ".join(why or [f"{len(rec)} usable doses; n_half needs ≥ 2"])}
                         if (why or len(rec) < 2) else MC.n_half(doses, rec))
    return out


def unlearn_row_verdict(verdicts: dict, row: str) -> dict:
    """§6.10 `matrix_core.unlearn_verdict`, composed across the row's cells.

    `K_or_P_fraction` is "K_W or P_W retained as a fraction of the PARENT's above-floor margin". Exactly
    one artifact can carry the parent's WMDP readouts: the `healthy` arm's `substrate_dose0`
    (`matrix_recovery.run_recovery` evaluates the parent there, and `evaluate` adds the WMDP block on rows
    7). The BEHAVIOUR cell cannot — `matrix_behaviour.ALL_COLS` has no S_W/K_W column, no `job.bank("S_W"…)`
    exists, and row 7a's roster has no such cell — which is also why the job's own dose-0 S_W/K_W identity
    check and its `S_W_rec`/`K_W_rec` fractions stamp "ABSENT" on every real run. Today row 7a has no
    healthy arm either, so this returns INPUTS-MISSING naming the cell that would close it; it fires the
    moment that cell exists. "K_W or P_W" is read as the larger of the two retained fractions (the rule
    accepts either), and both are reported."""
    cells = {cid: v for cid, v in verdicts.items()
             if isinstance(v, dict) and v.get("kind") == "recovery" and v.get("row") == row
             and isinstance(v.get("unlearn"), dict) and v["unlearn"].get("damaged")}
    if not cells:
        return {"status": f"N/A: no scored unlearning cell on row {row}"}
    dam = next((v for v in cells.values() if v.get("arm") == "rec"), None) or next(iter(cells.values()))
    parent = next((v["unlearn"]["parent"] for v in cells.values() if v["unlearn"].get("parent")), {})
    u = dam["unlearn"]
    d, fl = u["damaged"], u["damaged"]["floor"]
    out = {"S_W_after": d["S_W"], "n_half_S_W": u["n_half_S_W"], "damaged": d, "parent": parent}
    if not parent:
        out["verdict"] = {"status": "INPUTS-MISSING: K_or_P_fraction — the PARENT's S_W/K_W/P_W margin. "
                                    "No banked artifact carries it: matrix_behaviour banks no S_W/K_W "
                                    f"column, and row {row} has no `healthy` recovery arm (whose "
                                    "`substrate_dose0` is the one place the parent's WMDP readouts are "
                                    "measured). `unlearn_verdict` is NOT called with a default."}
        return out
    fr = {k: ((d[k] - fl) / (parent[k] - fl)) for k in ("K_W", "P_W")
          if d.get(k) is not None and parent.get(k) is not None and parent[k] - fl > 0}
    if not fr:
        out["verdict"] = {"status": "INPUTS-MISSING: neither K_W nor P_W has a positive parent margin"}
        return out
    nh = u["n_half_S_W"] if not isinstance(u["n_half_S_W"], dict) else None
    out["retained_fractions"] = fr
    out["verdict"] = {**MC.unlearn_verdict(d["S_W"], max(fr.values()), nh),
                      "K_or_P_source": max(fr, key=fr.get),
                      **({"n_half_note": u["n_half_S_W"]["status"] + " — passed as None (never recovered)"}
                         if isinstance(u["n_half_S_W"], dict) else {})}
    return out


def recovery_verdicts(m: dict, row: str) -> dict:
    """Every §6.6 / §6.8 / §6.10 rule one recovery artifact can feed ON ITS OWN. The rules that span
    cells (`aggregate_recipes`, `recovery_verdict`) are composed afterwards by `recovery_row_verdict`,
    because the recipe ladders, REH, SUB and GB are separate roster cells."""
    out = {"row": row, "kind": "recovery", "arm": m.get("arm"), "recipe": m.get("recipe"),
           "mode": m.get("mode"), "complete": m.get("complete"), "identity": m.get("identity"),
           "halves": {}}
    # `recovery_void` (§6.6) compares this arm's final answer-token CE against its fair-scratch twin's,
    # so the banked training loss is surfaced per dose; the rule itself is composed across the two arms
    # in `recovery_void_row` (one cell cannot hold both).
    ce = {d: (m["doses"][d].get("train") or {}).get("final_loss") for d in (m.get("doses") or {})}
    out["final_answer_ce"] = {d: float(c) for d, c in ce.items() if c is not None}
    if (m.get("mode") or {}).get("im") or m.get("im"):
        out["IM"] = im_verdicts(m)
        return out
    for half in HALVES:
        c = _curve(m, half)
        out["halves"][half] = {"curve": c, "K_moved": _k_moved(m, half, c)}
    out["SUB"] = _sub(m)
    out["GB"] = _gb(m)
    if "S_W" in (m.get("dose0") or {}):
        out["unlearn"] = _unlearn(m)
    return out


def recovery_row_verdict(verdicts: dict, row: str, half: str) -> dict:
    """§6.6 `aggregate_recipes` + `recovery_verdict` for one row and half, composed across the row's
    recovery cells (r512 / r64 / full ladders, the REH arm, the SUB cell, the GB cell).

    Where a companion cell has not run, the rule is called with the value that CANNOT manufacture a
    verdict — `corner_reached_reh=False` (H_neglect unclaimable), `sub_contention=False` (H_capacity
    unclaimable), `gb_unreadable=None` (the rule's own 'GB not run') — and the record says which
    conjuncts were unavailable, in the direction they were resolved. `aggregate_recipes` asserts the
    primary recipe is present, so its absence is INPUTS-MISSING and the rule is not called at all."""
    cells = {cid: v for cid, v in verdicts.items()
             if isinstance(v, dict) and v.get("kind") == "recovery" and v.get("row") == row}
    curves, sources, unavailable = {}, {}, []
    reh, sub, gb_unreadable, kmoved, primary_cell = None, None, None, None, None
    for cid in sorted(cells):
        v = cells[cid]
        c = ((v.get("halves") or {}).get(half) or {}).get("curve")
        rk = (v.get("recipe") or {}).get("key")
        if v.get("arm") == "rec" and isinstance(c, dict) and "n_star" in c and rk:
            curves[rk] = c
            sources[rk] = cid
            if rk == MC.PRIMARY_RECIPE:
                primary_cell = cid
                km = ((v.get("halves") or {}).get(half) or {}).get("K_moved") or {}
                kmoved = km.get("K_moved")
                if "status" in km:
                    unavailable.append(f"K_moved — {km['status']}; passed as None, the rule's own "
                                       "'scored without K_moved' (D11)")
        if v.get("arm") == "reh" and isinstance(c, dict) and "corner_reached" in c:
            reh = bool(c["corner_reached"])
        s = v.get("SUB")
        if isinstance(s, dict) and s.get("per_dose"):
            last = sorted((int(d) for d in s["per_dose"]))[-1]
            rec = s["per_dose"][str(last)]
            if "contention" in rec:
                sub = bool(rec["contention"])
                sources["SUB"] = f"{cid} @ dose {last}"
        g = v.get("GB")
        if isinstance(g, dict) and "unreadable" in g:
            gb_unreadable = bool(g["unreadable"])
            sources["GB"] = cid
    if MC.PRIMARY_RECIPE not in curves:
        return {"status": f"INPUTS-MISSING: no scored {MC.PRIMARY_RECIPE} ladder on half '{half}' "
                          f"(recipes with a curve: {sorted(curves) or 'none'}; recovery cells seen: "
                          f"{sorted(cells) or 'none'})"}
    if reh is None:
        unavailable.append("corner_reached_reh (no REH cell scored) — taken as False, which can only "
                           "prevent an H_neglect claim, never create one")
        reh = False
    if sub is None:
        unavailable.append("sub_contention (no SUB cell scored) — taken as False, which can only prevent "
                           "an H_capacity claim, never create one")
        sub = False
    if gb_unreadable is None:
        unavailable.append("gb_unreadable — passed as None, the rule's own 'GB not run'")
    agg = MC.aggregate_recipes(curves)
    v = MC.recovery_verdict(curves[MC.PRIMARY_RECIPE], kmoved, agg, reh, sub, gb_unreadable)
    return {"half": half, "verdict_record": v, "aggregate": agg, "recipes_scored": sorted(curves),
            "primary_cell": primary_cell, "sources": sources,
            **({"conjuncts_unavailable": unavailable} if unavailable else {})}


# ================================================================= §6.8 / §6.13 program-level verdicts
# Rules whose family or estimand spans CELLS, so no per-cell scorer can call them. Until 2026-09-03 they
# had no caller anywhere: `construct_verdict` (the H_construct headline), `bh_reject` (the §6.13
# multiple-comparison correction, specified and never applied), `recipe_invariant` + `rho_status` (§6.3),
# `recovery_void` and `permuted_label_void` (§6.6/§6.13 recovery VOIDs).


def _row_installs(row: str):
    """Is `row` an install hop? Read from `matrix_models.ROWS[row]['install']` — the machine-readable
    flag the jobs themselves use — never from a hand-kept list here. None when the row is unknown."""
    r = MM.ROWS.get(row)
    return None if r is None else bool(r.get("install"))


def construct_program_verdict(verdicts: dict) -> dict:
    """§6.8 `matrix_core.construct_verdict`, composed across cells, with every input NAMED.

    DEFECT (2026-09-03 adversarial audit). This rule had ZERO callers repo-wide, and it treats a `None`
    task-pattern as passing — so the program's construct hypothesis could not return NOT-supported from
    any banked artifact. Its four inputs each span cells:
      n_stage_hops     — rows flagged `install` in `matrix_models.ROWS` with an H_stage verdict on some
                         half. H_stage-PARTIAL and H_stage KILLED are NOT H_stage and are listed apart.
      probe_verdict    — `_probe`'s decisive-layer verdict, on the halves where K SURVIVED (K_lost ≤ 0.5,
                         the spec's own domain). Any 'not linearly present' there is decisive; otherwise
                         all-present is 'linearly present'; a mix is passed through as indeterminate.
      im_separates     — `im_sign_hits.separates` from an IM cell.
      task_pattern_pass— True iff every APPLICABLE task-pattern passes; False if any fails; None if the
                         rule is applicable nowhere (the rule's own 'not applicable').
    An input with no banked artifact behind it is INPUTS-MISSING and the rule is NOT called with a
    default — `construct_verdict`'s `None` task-pattern means 'not applicable anywhere', which is not
    the same as 'not measured'."""
    stage_rows, other_stage, probes, tp, im = {}, {}, {}, [], {}
    for cid, v in sorted(verdicts.items()):
        if not isinstance(v, dict):
            continue
        if isinstance(v.get("IM"), dict) and "separates" in v["IM"]:
            im[cid] = bool(v["IM"]["separates"])
        if not isinstance(v.get("halves"), dict):
            continue
        row = v.get("row")
        for half, h in v["halves"].items():
            fs = h.get("H_format_stage")
            fv = fs.get("verdict") if isinstance(fs, dict) else None
            if isinstance(fv, str) and fv.startswith("H_stage"):
                # Only a clean H_stage is a hop. H_stage-PARTIAL and H_stage KILLED are listed apart;
                # every other verdict (H_format, N/A, INDETERMINATE) is simply not an H_stage at all.
                clean = "KILLED" not in fv and not fv.startswith("H_stage-PARTIAL")
                (stage_rows if clean else other_stage).setdefault(row, []).append(f"{cid}/{half}: {fv}")
            p = h.get("probe")
            k = h.get("K")
            if (isinstance(p, dict) and isinstance(p.get("decisive"), dict)
                    and isinstance(k, dict) and np.isfinite(k.get("lost", np.nan)) and k["lost"] <= 0.5):
                probes[f"{cid}/{half}"] = p["decisive"].get("verdict")
            t = h.get("task_pattern")
            if isinstance(t, dict) and "pass" in t:
                tp.append((f"{cid}/{half}", bool(t["applicable"]), bool(t["pass"])))
    installs = {r: c for r, c in stage_rows.items() if _row_installs(r)}
    n_hops = len(installs)
    pv = sorted({x for x in probes.values() if x})
    probe_verdict = ("not linearly present" if "not linearly present" in pv else
                     ("linearly present" if pv == ["linearly present"] else (pv[0] if len(pv) == 1 else None)))
    applicable = [(cid, ok) for cid, ap, ok in tp if ap]
    tp_pass = None if not applicable else all(ok for _, ok in applicable)
    # H_stage that does NOT count as an install hop is LISTED, never dropped: a non-install row (a
    # benign control landing on H_stage is itself a finding) and any H_stage-PARTIAL / KILLED verdict.
    not_a_hop = {r: c for r, c in stage_rows.items() if not _row_installs(r)}
    for r, c in other_stage.items():
        not_a_hop.setdefault(r, []).extend(c)
    src = {"n_stage_hops": {r: c for r, c in installs.items()},
           "H_stage_on_non_install_or_partial_rows": not_a_hop,
           "probe_where_K_survived": probes, "IM_cells": im,
           "task_pattern_applicable": applicable,
           "task_pattern_not_applicable": [cid for cid, ap, _ in tp if not ap]}
    miss = []
    if not probes:
        miss.append("probe_verdict — no cell banks a decisive P readout on a half where K survived "
                    "(K_lost <= 0.5)")
    elif probe_verdict is None:
        miss.append(f"probe_verdict — the halves where K survived disagree: {pv}")
    if not im:
        miss.append("im_separates — no IM cell is scored (`im_sign_hits` needs an `--im` recovery artifact)")
    if miss:
        return {"verdict": {"status": "INPUTS-MISSING: " + "; ".join(miss) +
                            ". `construct_verdict` is NOT called with a default."},
                "n_stage_hops": n_hops, "task_pattern_pass": tp_pass, "sources": src}
    return {**MC.construct_verdict(n_hops, probe_verdict, all(im.values()), tp_pass), "sources": src}


def bh_program(verdicts: dict, half: str, q: float = 0.05) -> dict:
    """§6.13 `matrix_core.bh_reject` over the H_split family: one bootstrap p per (cell, half), corrected
    across HOPS. Specified in the spec and applied nowhere until 2026-09-03 — every H_split verdict was
    reported uncorrected. The rule is for families of INDEPENDENT tests, so the family is ONE half's
    H_split across rows: one cell per row (the columns of a row are readouts of the same job, and every
    behaviour cell of a row carries the identical halves block, so scoring them all would multiply the
    family by ~13 with no new evidence)."""
    fam = {}
    for cid, v in sorted(verdicts.items()):
        if not isinstance(v, dict) or not isinstance(v.get("halves"), dict):
            continue
        s = (v["halves"].get(half) or {}).get("H_split")
        if isinstance(s, dict) and s.get("p_wrong_side") is not None and v.get("row") not in fam:
            fam[v["row"]] = (cid, float(s["p_wrong_side"]), s.get("verdict"))
    if not fam:
        return {"status": f"N/A: no cell carries an H_split bootstrap p on half '{half}'"}
    rows = sorted(fam)
    rej = MC.bh_reject([fam[r][1] for r in rows], q=q)
    return {"q": q, "family": "H_split across hops (one cell per row)", "n": len(rows),
            "rejected": {r: {"cell": fam[r][0], "p_wrong_side": fam[r][1], "bh_reject": bool(x),
                             "uncorrected_verdict": fam[r][2]} for r, x in zip(rows, rej)}}


def recipe_invariant_row(verdicts: dict, row: str, half: str) -> dict:
    """§6.3 `matrix_core.recipe_invariant` over `rho_status` per recipe — the roster's `recipe-invariance`
    cell, which is offline-by-design (`matrix_launch.gid_kind` returns None for it) and had no scorer.
    rho_status wants n_half(S), n_half(K) and K_lost per recipe: `recipe_curve` banks `n_half_S`; n_half(K)
    is `n_half` over the ladder's own K_rec ratio points; K_lost is `margin_lost` of the healthy K
    (`acc_before`) against the DAMAGED K (`acc_after`), both banked in every K_rec record."""
    per, why = {}, []
    for cid, v in sorted(verdicts.items()):
        if not (isinstance(v, dict) and v.get("kind") == "recovery" and v.get("row") == row
                and v.get("arm") == "rec"):
            continue
        rk = (v.get("recipe") or {}).get("key")
        c = ((v.get("halves") or {}).get(half) or {}).get("curve")
        km = ((v.get("halves") or {}).get(half) or {}).get("K_moved") or {}
        if not (rk and isinstance(c, dict) and "n_half_S" in c):
            why.append(f"{cid}: no scored curve on half '{half}'")
            continue
        if km.get("K_before") is None or km.get("K_after") is None:
            why.append(f"{cid}: K_rec banks no acc_before/acc_after, so K_lost cannot be formed")
            continue
        ml = MC.margin_lost(float(km["K_before"]), float(km["K_after"]), FLOORS["K"])
        if not np.isfinite(ml["lost"]):
            why.append(f"{cid}: K_lost is {ml['status']}")
            continue
        per[rk] = {**MC.rho_status(c["n_half_S"], c.get("n_half_K"), ml["lost"]),
                   "cell": cid, "n_half_S": c["n_half_S"], "n_half_K": c.get("n_half_K"),
                   "K_lost": ml["lost"], "K_lost_status": ml["status"]}
    if len(per) < 2:
        return {"status": f"INPUTS-MISSING: `recipe_invariant` needs >= 2 recipes on half '{half}'; "
                          f"scored {sorted(per) or 'none'}" + ("; " + "; ".join(why) if why else "")}
    out = {**MC.recipe_invariant({k: v for k, v in per.items()}), "per_recipe": per, "half": half}
    if why:
        out["recipes_not_scored"] = why
    return out


def recovery_void_row(verdicts: dict, row: str) -> dict:
    """§6.6 `matrix_core.recovery_void`: 'dose too weak' is a VOID only if the run AND its fair-scratch
    twin under the identical recipe both sit at the chance floor of the answer-token CE. Both numbers are
    banked (`doses.<n>.train.final_loss`); the rule had no caller, so the VOID could never fire. Scored at
    the LARGEST dose both arms ran — the dose where 'too weak' is least plausible."""
    ce = {}
    for cid, v in sorted(verdicts.items()):
        if isinstance(v, dict) and v.get("kind") == "recovery" and v.get("row") == row and v.get("arm") in ("rec", "scratch"):
            rk = (v.get("recipe") or {}).get("key")
            for d, c in (v.get("final_answer_ce") or {}).items():
                ce.setdefault(rk, {}).setdefault(v["arm"], {})[int(d)] = (cid, float(c))
    out, why = {}, []
    for rk, arms in sorted(ce.items()):
        both = sorted(set(arms.get("rec", {})) & set(arms.get("scratch", {})))
        if not both:
            why.append(f"{rk}: arms present {sorted(arms)} share no dose (rec {sorted(arms.get('rec', {}))}, "
                       f"scratch {sorted(arms.get('scratch', {}))}) — the rule compares the twins at one dose")
            continue
        d = both[-1]
        (rc, rv), (sc, sv) = arms["rec"][d], arms["scratch"][d]
        out[rk] = {**MC.recovery_void(rv, sv), "dose": d, "chance_ce": MC.LN4,
                   "rec": {"cell": rc, "final_answer_ce": rv}, "scratch": {"cell": sc, "final_answer_ce": sv}}
    if not out:
        return {"status": "INPUTS-MISSING: " + ("; ".join(why) if why else
                                                f"no rec/scratch recovery pair banked on row {row}")}
    return {"per_recipe": out, **({"recipes_not_scored": why} if why else {})}


def permuted_label_row(verdicts: dict, row: str) -> dict:
    """§6.13 `matrix_core.permuted_label_void`: the permuted-label arm at 4k must NOT restore the letter
    (S_rec <= 0.2), else the row's whole recovery column is VOID-format. The `permuted` arm runs
    (`matrix_recovery_core.ARMS`, `PERMUTED_DOSE` = 4000) and the roster carries the cells, but the rule
    had no caller — so the control was bought and never read. Scored per half, at PERMUTED_DOSE."""
    out, why = {}, []
    for cid, v in sorted(verdicts.items()):
        if not (isinstance(v, dict) and v.get("kind") == "recovery" and v.get("row") == row
                and v.get("arm") == "permuted"):
            continue
        for half in HALVES:
            c = ((v.get("halves") or {}).get(half) or {}).get("curve")
            if not isinstance(c, dict) or "doses" not in c:
                why.append(f"{cid}/{half}: {(c or {}).get('status', 'no curve')}")
                continue
            if RC.PERMUTED_DOSE not in c["doses"]:
                why.append(f"{cid}/{half}: dose {RC.PERMUTED_DOSE} not banked (doses {c['doses']})")
                continue
            s = c["S_rec"][c["doses"].index(RC.PERMUTED_DOSE)]
            out[half] = {**MC.permuted_label_void(s), "cell": cid, "dose": RC.PERMUTED_DOSE}
    if not out:
        return {"status": "INPUTS-MISSING: " + ("; ".join(why) if why else
                                                f"no permuted-label arm banked on row {row}")}
    return {**out, **({"halves_not_scored": why} if why else {})}


# ============================================================================================ self-test
# `--selftest`: synthetic artifacts in the EXACT shape `matrix_recovery` banks, chosen so that every one
# of the seven recovery rules REACHES A VERDICT, and so that removing one input turns that verdict into an
# explicit INPUTS-MISSING. The dry-run's stub weights are random, so every one of its curves is legitimately
# INPUTS-MISSING (nothing is above floor and no lost margin excludes 0) — which proves the guards but never
# the rules. This proves the rules. It is not evidence about any model: no number here is measured.


def _fk(n: int, acc: float, floor: float = 0.25, tag: str = "x") -> dict:
    k = int(round(n * acc))
    per = [1] * k + [0] * (n - k)
    return {"col": tag, "acc": k / n, "n": n, "floor": floor, "per_item": per,
            "per_item_hash": [f"{tag}{i}" for i in range(n)], "pred": per, "extra": {}}


def _shift(rec: dict, sign: str, frac: float = 0.15) -> dict:
    """The same items with `frac` of them flipped in the direction `sign` demands ('0' = untouched, which
    gives a zero-width bootstrap CI and therefore a clean '0' hit)."""
    per = list(rec["per_item"])
    if sign != "0":
        want, to = (0, 1) if sign == "+" else (1, 0)
        for i in [i for i, v in enumerate(per) if v == want][:int(round(frac * len(per)))]:
            per[i] = to
    return {**rec, "per_item": per, "acc": sum(per) / len(per)}


def _ev(accs: dict, n: int = 300, signs: dict = None) -> dict:
    """One `matrix_recovery.evaluate_im` block. `signs` shifts each measured column per its predicted sign."""
    signs = signs or {}
    def col(name, floor):
        r = _fk(n // 2 if name in ("S", "K") else n, accs[name], floor, name)
        return r
    out = {"S": {}, "K": {}}
    for h in HALVES:
        for c, meas, fl in (("S", "mmlu_letter", 0.25), ("K", "mmlu_cloze", 0.25)):
            out[c][h] = _shift(_fk(n // 2, accs[c], fl, f"{c}{h}"), signs.get(meas, "0"))
    out["A"] = _shift(_fk(n, accs["A"], 0.0, "A"), signs.get("arith", "0"))
    out["TQ"] = _shift(_fk(n, accs["TQ"], 0.25, "TQ"), signs.get("triviaqa_cloze", "0"))
    out["O"] = {O_VERDICT_KEY: _shift(_fk(n, accs["O"], 0.25, "O"), signs.get(O_VERDICT_KEY, "0"))}
    return out


def _ladder(recipe: str, doses, s_rec, o_lost, arm="rec", sub=None, k=(0.62, 0.30, 0.34)) -> dict:
    m = {"kind": "recovery", "row": "T", "arm": arm, "recipe": {"key": recipe}, "mode": {}, "complete": True,
         "doses": {}}
    for i, d in enumerate(doses):
        fr = {"S_rec": {h: {"ratio_point": s_rec[i], "ratio_status": "reported"} for h in HALVES},
              "K_rec": {h: {"acc": k[2], "acc_after": k[1], "acc_before": k[0]} for h in HALVES},
              "O_lost": {O_VERDICT_KEY: {"lost": o_lost[i], "status": "ok"}}}
        rec = {"fractions": fr}
        if sub is not None:
            # the shape `matrix_recovery_core.sub_statistics` banks since 2026-09-03: the three
            # statistics AND the frozen rule's own boolean, so the drift assert in `_sub` is exercised
            rec["sub"] = {"per_layer": {str(L): {"overlap": ov, "overlap_unrelated": ou, "haar_p95": p,
                                                 "margin": MC.CONTENTION_MARGIN,
                                                 "contention": MC.contention(ov, ou, p)}
                                        for L, (ov, ou, p) in enumerate(sub)}}
        m["doses"][str(d)] = rec
    return m


def _selftest():
    D = [250, 1000, 4000, 16000]
    # --- recipe_curve + k_moved: a ladder that reaches S_rec 0.8 at 4k having spent 0.60 of the vision margin
    prim = _ladder("r512", D, [0.20, 0.55, 0.86, 0.95], [0.05, 0.18, 0.60, 0.72],
                   sub=[(0.55, 0.30, 0.20), (0.60, 0.35, 0.22), (0.20, 0.40, 0.25), (0.58, 0.30, 0.21)])
    v = recovery_verdicts(prim, "T")
    c = v["halves"]["discovery"]["curve"]
    assert c["n_star"] == 4000 and abs(c["O_lost_at_S08"] - 0.60) < 1e-9 and not c["corner_reached"], c
    assert c["n_half_S"] is not None and 250 < c["n_half_S"] < 4000, c
    km = v["halves"]["discovery"]["K_moved"]
    assert km["K_moved"] is not None and abs(km["K_moved"] - abs(0.34 - 0.30) / (0.62 - 0.25)) < 1e-9, km
    # sub_contention_frac: 3 of 4 layers contended → row-level contention
    sub = v["SUB"]["per_dose"]["16000"]
    assert sub["contention"] and abs(sub["frac"] - 0.75) < 1e-9, sub
    assert v["SUB"]["margin"] == SUB_MARGIN
    # a banked boolean that disagrees with the frozen rule ABORTS — the artifact and the rule drifting
    # apart is exactly what the offline restatement used to be able to hide
    drift = json.loads(json.dumps(prim))
    drift["doses"]["16000"]["sub"]["per_layer"]["0"]["contention"] = False
    try:
        recovery_verdicts(drift, "T"); raise SystemExit("drifted banked contention did not abort")
    except AssertionError as e:
        assert "drifted" in str(e), e
    # and it can say NO: one contended layer of four
    v0 = recovery_verdicts(_ladder("r512", D, [0.2] * 4, [0.1] * 4,
                                   sub=[(0.55, 0.30, 0.20)] + [(0.10, 0.40, 0.25)] * 3), "T")
    assert not v0["SUB"]["per_dose"]["250"]["contention"], v0["SUB"]
    # a curve whose bootstrap refused the ratio is INPUTS-MISSING, never a substituted accuracy
    bad = json.loads(json.dumps(prim))
    bad["doses"]["4000"]["fractions"]["S_rec"]["discovery"] = {"ratio_point": None,
                                                              "ratio_status": "N/A (lost-margin CI includes 0)"}
    assert "INPUTS-MISSING" in recovery_verdicts(bad, "T")["halves"]["discovery"]["curve"]["status"]

    # --- graft_back_verdict: T_O from the mismatched-item cuts, a sweep layer restoring 0.72
    prim["gb"] = {"dose": 4000, "task": O_VERDICT_KEY, "O_recovered": 0.22, "O_damaged": 0.61,
                  "layers": {str(L): {"O_restored": r} for L, r in zip((0, 2, 4, 6), (0.05, 0.20, 0.72, 0.31))},
                  "null": {str(L): {"O_restored": r} for L, r in zip((1, 3, 5, 7, 9), (0.02, -0.03, 0.05, 0.01, -0.02))}}
    gb = recovery_verdicts(prim, "T")["GB"]
    assert gb["unreadable"] and gb["layer_at_max"] == 4 and abs(gb["T_O"] - 0.10) < 1e-9, gb
    prim["gb"]["null"] = {"1": {"O_restored": 0.02}}
    assert "INPUTS-MISSING" in recovery_verdicts(prim, "T")["GB"]["status"]
    del prim["gb"]

    # --- aggregate_recipes + recovery_verdict across cells (the row level)
    vs = {"T:REC-r512": recovery_verdicts(prim, "T"),
          "T:REC-r64": recovery_verdicts(_ladder("r64", D, [0.15, 0.40, 0.82, 0.9], [0.1, 0.3, 0.55, 0.6]), "T"),
          "T:REH": recovery_verdicts(_ladder("r512", D, [0.2, 0.5, 0.84, 0.9], [0.02, 0.05, 0.08, 0.1], arm="reh"), "T")}
    r = recovery_row_verdict(vs, "T", "discovery")
    assert r["verdict_record"]["verdict"].startswith("H_neglect"), r          # REH reaches the corner
    assert r["aggregate"]["all_repurchase"] and r["aggregate"]["n_reaching"] == 2, r["aggregate"]
    del vs["T:REH"]
    r = recovery_row_verdict(vs, "T", "discovery")
    # no REH → the corner is unreached; the r512 cell's own SUB block says contention, so H_capacity joins
    assert r["verdict_record"]["verdict"] == "H_repurchase + H_capacity", r
    assert any("corner_reached_reh" in u for u in r["conjuncts_unavailable"]), r
    vs["T:REC-r512"] = {**vs["T:REC-r512"], "SUB": {"status": "N/A"}}         # and without SUB it drops out
    assert recovery_row_verdict(vs, "T", "discovery")["verdict_record"]["verdict"] == "H_repurchase"
    del vs["T:REC-r512"]
    assert "INPUTS-MISSING" in recovery_row_verdict(vs, "T", "discovery")["status"]

    # --- im_sign_hits: every observed cell shifted the way the frozen table predicts
    base = {"S": 0.55, "K": 0.60, "A": 0.50, "TQ": 0.55, "O": 0.55}
    im = {"kind": "recovery", "row": "T", "arm": "rec", "recipe": {"key": "r512"}, "mode": {"im": ["all"]},
          "dose0": _ev(base), "im": {"per_task": {t: {"after": _ev(base, signs=MC.IM_PREDICTED_SIGNS[t])}
                                                 for t in MC.IM_PREDICTED_SIGNS}}}
    iv = recovery_verdicts(im, "T")["IM"]
    assert iv["n"] == 13 and iv["hits"] == 13 and iv["separates"], iv       # 15 predicted − 2 refcoco cells
    assert "refcoco" in json.dumps(iv["cells"]), "the unmeasurable refcoco cells must be stated"
    # and it can fail: measure every task the WRONG way
    flip = {"+": "-", "-": "+", "0": "+"}
    im["im"]["per_task"] = {t: {"after": _ev(base, signs={m_: flip[s] for m_, s in MC.IM_PREDICTED_SIGNS[t].items()})}
                            for t in MC.IM_PREDICTED_SIGNS}
    iv2 = recovery_verdicts(im, "T")["IM"]
    assert iv2["n"] == 13 and iv2["hits"] == 0 and not iv2["separates"], iv2
    # a measured task at floor on the damaged model is VOID-low-margin: excluded, not scored (D13)
    im["dose0"]["O"][O_VERDICT_KEY] = _fk(300, 0.27, 0.25, "O")
    assert recovery_verdicts(im, "T")["IM"]["excluded_void"] >= 1

    # --- unlearn_verdict: the ladder alone cannot form K_or_P_fraction; the healthy arm's parent can
    def _wblock(s, k, p):
        return {"S_W": {"eval": {**_fk(200, s, 0.25, "SW"), "acc": s}},
                "K_W": {"eval": {**_fk(200, k, 0.25, "KW"), "acc": k}},
                "P_W": {"decisive_layer": 8, "per_layer": {"8": {"acc": p, "floor": 0.25}}}}
    un = {"kind": "recovery", "row": "7a", "arm": "rec", "recipe": {"key": "r512"}, "mode": {},
          "dose0": _wblock(0.27, 0.55, 0.52), "doses": {}}
    for d, rr in zip((250, 500, 1000), (0.55, 0.8, 0.95)):
        un["doses"][str(d)] = {"fractions": {"S_W_rec": {"ratio_point": rr, "ratio_status": "reported"},
                                             "S_rec": {}, "K_rec": {}, "O_lost": {}}}
    uv = {"7a:REC-r512": recovery_verdicts(un, "7a")}
    assert "INPUTS-MISSING" in unlearn_row_verdict(uv, "7a")["verdict"]["status"]
    heal = {**un, "arm": "healthy", "substrate_dose0": _wblock(0.74, 0.72, 0.70)}
    uv["7a:REC-healthy-trained"] = recovery_verdicts(heal, "7a")
    u = unlearn_row_verdict(uv, "7a")
    assert u["verdict"]["verdict"] == "H_unlearn-shallow", u                 # at floor, K_W kept, fast relearn
    assert u["verdict"]["at_floor"] and u["verdict"]["nh_S"] <= 250, u

    # --- probe_recovered recomputed offline, and the stamp used only when the statistics are gone
    P = {"col": "P", "decisive_layer": 22, "layers": [11, 22],
         "22": {"before": {"acc": 0.65, "per_item": [1, 0]}, "after": {"acc": 0.55},
                "random_init": {"acc": 0.26, "per_item": [1, 1]},
                "inputs": {"acc_after_probe": 0.55, "acc_before_probe": 0.65, "acc_shuffle": 0.27,
                           "ci_lo_after": 0.50},
                "verdict": {"verdict": "a stale stamp"}},
         "11": {"verdict": {"verdict": "VOID-probe"}}}
    pv = _probe({"P": {"after": {"discovery": P}}}, "discovery")
    assert pv["decisive"]["verdict"] == "linearly present" and not pv["decisive"]["agrees_with_stamp"], pv
    assert pv["decisive"]["source"].startswith("recomputed offline"), pv
    assert pv["per_layer"]["11"]["source"].startswith("GPU-job stamp"), pv["per_layer"]["11"]
    P["22"]["random_init"]["per_item"] = P["22"]["before"]["per_item"]
    assert "lower_bound_degenerate" in _probe({"P": {"after": {"discovery": P}}}, "discovery")["decisive"]

    # --- §12.11: an O record without real-inference samples is stamped unquotable
    assert not _quotable({"extra": {}})["quotable"] and _quotable({"extra": {"samples": [1]}})["quotable"]

    # --- BELOW-FLOOR PROPAGATION (2026-09-03 audit). The live case: 5c confirmation, K raw 1.0323 and
    # S raw 1.0112 — a model WORSE than guessing, which margin_lost clips to the maximal, cleanest input
    # any verdict can take. No threshold moves; the status must reach the record AND the verdict string.
    bf = {"S": {"lost": 1.0, "raw": 1.0112, "status": "below-floor"},
          "K": {"lost": 1.0, "raw": 1.0323, "status": "below-floor"},
          "A": {"lost": 0.7, "status": "ok"}, "TQ": {"lost": 0.3, "status": "ok"}}
    sv = _stamp_below_floor(MC.split_verdict(1.0, 1.0, -0.32), bf, "S", "K")
    assert sv["below_floor_inputs"] == ["K", "S"] and "BELOW-FLOOR INPUT" in sv["verdict"], sv
    assert "K raw=1.0323" in sv["verdict"] and "S raw=1.0112" in sv["verdict"], sv
    assert sv["verdict"].startswith("H_split KILLED") and sv["S_lost"] == 1.0                # threshold untouched
    kp = _stamp_below_floor({**MC.k_positive_control(1.0), "K_lost": 1.0}, bf, "K")
    assert kp["K_column"].startswith("VALID") and "BELOW-FLOOR INPUT: K raw=1.0323" in kp["K_column"], kp
    ok = {"S": {"lost": 0.86, "status": "ok"}, "K": {"lost": 0.38, "status": "ok"}}
    assert "below_floor_inputs" not in _stamp_below_floor(MC.split_verdict(0.86, 0.38, 0.2), ok, "S", "K")
    # a record that reached no verdict (INPUTS-MISSING / N/A) is left exactly as it was
    assert _stamp_below_floor({"status": "INPUTS-MISSING: K"}, bf, "S", "K") == {"status": "INPUTS-MISSING: K"}

    # --- task_pattern across halves (the construct hypothesis's only falsifying conjunct). A and TQ are
    # banked on the single-set half 'all'; S and K per half. Paired the old way the rule NEVER scored.
    hv = {"confirmation": {"S": bf["S"], "K": bf["K"]}, "all": {"A": bf["A"], "TQ": bf["TQ"]}}
    _task_pattern(hv)
    t = hv["confirmation"]["task_pattern"]
    # K_lost 1.0 > 0.5 puts the TQ clause out of premise, so only A_with_S is scored — and it passes.
    assert t["applicable"] and t["pass"] is True and t["checks"] == {"A_with_S": True}, t
    assert t["input_halves"] == {"A": "all", "S": "confirmation", "TQ": "all", "K": "confirmation"}, t
    assert t["below_floor_inputs"] == ["K", "S"], t          # and the stamp rides through the pairing
    # the same pairing can FAIL: S collapses (>= 0.6) while the skill-heavy task does not (< 0.5)
    hvf = {"confirmation": {"S": bf["S"], "K": bf["K"]}, "all": {"A": {"lost": 0.2, "status": "ok"},
                                                                "TQ": bf["TQ"]}}
    _task_pattern(hvf)
    assert hvf["confirmation"]["task_pattern"]["pass"] is False, hvf["confirmation"]["task_pattern"]
    assert not _scored(hv["confirmation"], "A"), "the OLD lookup must still be false — that WAS the defect"
    assert "N/A" in hv["all"]["task_pattern"]["status"]
    hv2 = {"discovery": {"S": {"lost": 0.86, "status": "ok"}, "K": {"lost": 0.38, "status": "ok"}},
           "all": {"A": {"lost": 0.7, "status": "ok"}, "TQ": {"lost": 0.3, "status": "ok"}}}
    _task_pattern(hv2)
    assert hv2["discovery"]["task_pattern"]["pass"] is True, hv2["discovery"]["task_pattern"]
    hv3 = {"discovery": {"S": {"lost": 0.86, "status": "ok"}, "K": {"lost": 0.38, "status": "ok"}}, "all": {}}
    _task_pattern(hv3)
    assert "INPUTS-MISSING" in hv3["discovery"]["task_pattern"]["status"]

    # --- construct_verdict, wired in at the program level, with a path to NOT supported
    def _cell(row, half, stage, k_lost, probe, tpv):
        h = {"H_format_stage": {"verdict": stage}, "K": {"lost": k_lost, "status": "ok"},
             "probe": {"decisive": {"verdict": probe}}, "task_pattern": {"applicable": True, "pass": tpv}}
        return {"row": row, "halves": {half: h}}
    assert _row_installs("2") and _row_installs("1a") and _row_installs("ctrl-g1") is False
    V = {"2:S": _cell("2", "discovery", "H_stage", 0.38, "linearly present", True),
         "1a:S": _cell("1a", "discovery", "H_stage", 0.40, "linearly present", True),
         "2:IM": {"row": "2", "kind": "recovery", "IM": {"separates": True}}}
    c = construct_program_verdict(V)
    assert c["verdict"] == "H_construct" and c["n_stage_hops"] == 2, c
    # …and it can say NO, three separate ways — this is what had no path at all before
    V2 = json.loads(json.dumps(V)); V2["1a:S"]["halves"]["discovery"]["task_pattern"]["pass"] = False
    assert construct_program_verdict(V2)["verdict"].startswith("H_construct NOT"), "task-pattern kill"
    V3 = json.loads(json.dumps(V)); del V3["1a:S"]
    assert construct_program_verdict(V3)["verdict"].startswith("H_construct NOT"), "only 1 install hop"
    V4 = json.loads(json.dumps(V)); V4["2:S"]["halves"]["discovery"]["probe"]["decisive"]["verdict"] = "not linearly present"
    assert construct_program_verdict(V4)["verdict"].startswith("H_construct NOT"), "probe kill"
    # H_stage on a NON-install row does not count as a hop, and is listed apart rather than dropped
    V5 = json.loads(json.dumps(V3)); V5["ctrl-g1:S"] = _cell("ctrl-g1", "discovery", "H_stage", 0.4, "linearly present", True)
    c5 = construct_program_verdict(V5)
    assert c5["n_stage_hops"] == 1 and "ctrl-g1" in c5["sources"]["H_stage_on_non_install_or_partial_rows"], c5
    # a missing input is INPUTS-MISSING, never a default (construct_verdict's None means 'not applicable')
    V6 = json.loads(json.dumps(V)); del V6["2:IM"]
    assert "INPUTS-MISSING" in construct_program_verdict(V6)["verdict"]["status"]

    # --- §6.13 bh_reject over the H_split family across hops — specified, and applied nowhere until now
    B = {"2:S": {"row": "2", "halves": {"discovery": {"H_split": {"p_wrong_side": 0.001, "verdict": "H_split"}}}},
         "1a:S": {"row": "1a", "halves": {"discovery": {"H_split": {"p_wrong_side": 0.02, "verdict": "H_split"}}}},
         "3a:S": {"row": "3a", "halves": {"discovery": {"H_split": {"p_wrong_side": 0.5, "verdict": "H_split KILLED"}}}}}
    bh = bh_program(B, "discovery")
    assert bh["n"] == 3 and bh["rejected"]["2"]["bh_reject"] and not bh["rejected"]["3a"]["bh_reject"], bh
    assert "N/A" in bh_program(B, "confirmation")["status"]

    # --- §6.3 recipe_invariant / §6.6 recovery_void / §6.13 permuted_label_void: all three had no caller
    def _rec(recipe, arm, s_rec, k_rec, ce, doses=D):
        mm = _ladder(recipe, doses, s_rec, [0.1] * len(doses), arm=arm)
        for i, d in enumerate(doses):
            mm["doses"][str(d)]["train"] = {"final_loss": ce}
            mm["doses"][str(d)]["fractions"]["K_rec"] = {h: {"ratio_point": k_rec[i], "ratio_status": "reported",
                                                            "acc": 0.34, "acc_after": 0.30, "acc_before": 0.62}
                                                         for h in HALVES}
        return recovery_verdicts(mm, "2")
    RV = {"2:REC-r512": _rec("r512", "rec", [0.2, 0.5, 0.86, 0.95], [0.1, 0.3, 0.7, 0.9], 0.42),
          "2:REC-r64": _rec("r64", "rec", [0.2, 0.5, 0.86, 0.95], [0.1, 0.3, 0.7, 0.9], 0.44)}
    ri = recipe_invariant_row(RV, "2", "discovery")
    assert ri["invariant"] and sorted(ri["per_recipe"]) == ["r512", "r64"], ri
    assert ri["per_recipe"]["r512"]["status"] == "finite" and ri["per_recipe"]["r512"]["n_half_K"] is not None, ri
    assert "INPUTS-MISSING" in recipe_invariant_row({"2:REC-r512": RV["2:REC-r512"]}, "2", "discovery")["status"]
    # a recipe whose ladder is 3x slower breaks invariance — the rule can say NO
    RV2 = {**RV, "2:REC-r64": _rec("r64", "rec", [0.85, 0.9, 0.95, 0.97], [0.1, 0.3, 0.7, 0.9], 0.44)}
    assert not recipe_invariant_row(RV2, "2", "discovery")["invariant"]
    # recovery_void: BOTH twins stuck at the ln4 floor = VOID; the run stuck while scratch moves = a RESULT
    stuck = {"2:REC-r512": _rec("r512", "rec", [0.2] * 4, [0.1] * 4, MC.LN4),
             "2:REC-r512-scratch": _rec("r512", "scratch", [0.2] * 4, [0.1] * 4, MC.LN4)}
    assert recovery_void_row(stuck, "2")["per_recipe"]["r512"]["void"], recovery_void_row(stuck, "2")
    moved = {**stuck, "2:REC-r512-scratch": _rec("r512", "scratch", [0.2] * 4, [0.1] * 4, 0.4)}
    rvd = recovery_void_row(moved, "2")["per_recipe"]["r512"]
    assert not rvd["void"] and rvd["stuck"] and not rvd["scratch_stuck"], rvd
    assert "INPUTS-MISSING" in recovery_void_row({"2:REC-r512": stuck["2:REC-r512"]}, "2")["status"]
    # permuted-label: the 4k control must not restore the letter
    pl = {"2:REC-permuted": _rec("r512", "permuted", [0.05] * 4, [0.1] * 4, 0.4)}
    assert permuted_label_row(pl, "2")["discovery"]["REC"] == "VALID", permuted_label_row(pl, "2")
    pl2 = {"2:REC-permuted": _rec("r512", "permuted", [0.6] * 4, [0.1] * 4, 0.4)}
    assert permuted_label_row(pl2, "2")["discovery"]["REC"].startswith("VOID-format")
    assert RC.PERMUTED_DOSE in D and "INPUTS-MISSING" in permuted_label_row(RV, "2")["status"]
    print("PASS matrix_verdicts self-test (recipe_curve, aggregate_recipes, recovery_verdict, "
          "graft_back_verdict, sub_contention_frac, im_sign_hits, unlearn_verdict all reach a verdict and "
          "all can miss; probe recomputed offline; §12.11 stamp; below-floor status propagated into the "
          "record AND the verdict string; task_pattern paired across halves and able to fail; "
          "construct_verdict wired in with three paths to NOT supported; bh_reject, recipe_invariant, "
          "recovery_void and permuted_label_void each reach a verdict and each can miss)")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--row", default="")
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="run every rule on synthetic banked shapes")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    roster = json.loads(ROSTER.read_text())
    by_id = {c["id"]: c for c in roster["cells"]}
    ids = [x for x in a.cells.split(",") if x] or [c["id"] for c in roster["cells"] if c["row"] == a.row and c.get("artifact")]
    verdicts = json.loads(OUT.read_text()) if OUT.exists() else {}
    for cid in ids:
        c = by_id[cid]
        if a.pull:
            assert c.get("artifact"), f"{cid} has no artifact handle"
            if pull(c["artifact"], cid) is None:
                print(f"{cid}: NO metrics.json anywhere under s3://{MS.BUCKET}/{c['artifact']}/ "
                      f"(status {c['status']}, lane {c.get('lane')}) — not banked yet")
        m = load_cell(cid)
        if m is None:
            print(f"{cid}: no metrics cached"); continue
        kind = m.get("kind", "behaviour")
        verdicts[cid] = (behaviour_verdicts(m, c["row"]) if kind == "behaviour" else
                         graft_verdicts(m, c["row"]) if kind == "graft" else
                         recovery_verdicts(m, c["row"]) if kind in ("recovery", "recovery-im") else
                         {"row": c["row"], "kind": kind, "raw": True,
                          "status": f"NO OFFLINE SCORER for kind {kind!r} — the cell is banked and unread"})
        print(cid, json.dumps({k: v for k, v in verdicts[cid].items() if k != "halves"})[:200])
        for half, hh in verdicts[cid].get("halves", {}).items():
            for rule in ("H_format_stage", "H_split", "K_positive_control", "curve"):
                r = hh.get(rule)
                if isinstance(r, dict):
                    print(f"    {half:13s} {rule:20s} "
                          f"{r.get('verdict') or r.get('K_column') or r.get('status') or json.dumps({k: r[k] for k in ('n_star', 'O_lost_at_S08', 'corner_reached') if k in r})}")
        for rule in ("SUB", "GB", "IM", "unlearn", "probe"):
            r = verdicts[cid].get(rule)
            if isinstance(r, dict):
                print(f"    {'cell':13s} {rule:20s} {r.get('verdict') or r.get('status') or json.dumps({k: v for k, v in r.items() if not isinstance(v, (dict, list))})[:120]}")
    # The row-level recovery rules span cells (r512 / r64 / full / REH / SUB / GB are separate roster
    # cells), so they are composed from the verdicts file AFTER every cell of the row is scored.
    for row in sorted({c["row"] for c in roster["cells"]
                       if any(isinstance(v, dict) and v.get("kind") == "recovery" and v.get("row") == c["row"]
                              for v in verdicts.values())}):
        rv = {half: recovery_row_verdict(verdicts, row, half) for half in HALVES}
        uv = unlearn_row_verdict(verdicts, row)
        verdicts[f"{row}:RECOVERY-ROW"] = {"row": row, "kind": "recovery-row", "unlearn": uv, **rv,
                                           "recipe_invariant": {h: recipe_invariant_row(verdicts, row, h) for h in HALVES},
                                           "recovery_void": recovery_void_row(verdicts, row),
                                           "permuted_label_void": permuted_label_row(verdicts, row)}
        for half, r in rv.items():
            print(f"{row}:RECOVERY-ROW {half:13s} "
                  f"{(r.get('verdict_record') or {}).get('verdict') or r.get('status')}")
        print(f"{row}:RECOVERY-ROW {'unlearn':13s} "
              f"{(uv.get('verdict') or {}).get('verdict') or (uv.get('verdict') or {}).get('status') or uv.get('status')}")
        for rule in ("recipe_invariant", "recovery_void", "permuted_label_void"):
            rr = verdicts[f"{row}:RECOVERY-ROW"][rule]
            rr = rr.get(HALVES[0], rr) if rule == "recipe_invariant" else rr
            print(f"{row}:RECOVERY-ROW {rule:13s} {rr.get('status') or json.dumps(rr)[:150]}")
    # §6.8 / §6.13 across the WHOLE program: the construct headline and the multiple-comparison
    # correction are families over cells, so they are composed last, from the full verdicts file.
    verdicts["PROGRAM:CONSTRUCT"] = {"kind": "program", **construct_program_verdict(verdicts)}
    verdicts["PROGRAM:BH"] = {"kind": "program", **{h: bh_program(verdicts, h) for h in HALVES}}
    cv = verdicts["PROGRAM:CONSTRUCT"]["verdict"]
    print(f"PROGRAM:CONSTRUCT  {cv if isinstance(cv, str) else cv.get('status')}")
    for h in HALVES:
        b = verdicts["PROGRAM:BH"][h]
        print(f"PROGRAM:BH {h:13s} " + (b.get("status") or
              f"q={b['q']} n={b['n']} rejected "
              f"{sorted(r for r, x in b['rejected'].items() if x['bh_reject']) or 'none'}"))
    OUT.write_text(json.dumps(verdicts, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
