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
    return v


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
    return v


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
    the record (0.25 for the candidate columns, 0.0 for the generation ones), never from `FLOORS`."""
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
        if void:
            out[f"O:{k}"] = {"status": f"{void} — reported, NOT scored", "scored": False,
                             "verdict_key": k == O_VERDICT_KEY}
            continue
        out[f"O:{k}"] = {**lost_record(rb, ra, float(rb["floor"])), "verdict_key": k == O_VERDICT_KEY}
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
        # Every rule below writes an entry ALWAYS: the frozen verdict when its inputs are there, an
        # explicit "INPUTS-MISSING: <what>" when they are not. A rule that cannot run must be visible in
        # the artifact — silence is what let H_format/H_stage go uncomputed on every banked row (defect A).
        h["H_split"] = _split(h, cols, half, floors)
        # The S-k conjunct (§1.2) gets its OWN entry, so a missing S-0 cannot quietly default
        # `repairable` to False and thereby loosen H_stage.
        h["sk_repairable"] = ({"repairable": MC.sk_repairable(h["S"]["lost"], h["S-0"]["lost"]),
                               "S_lost_5shot": h["S"]["lost"], "S_lost_0shot": h["S-0"]["lost"]}
                              if _scored(h, "S", "S-0") else
                              {"status": _no_inputs(h, half, "S", "S-0") or
                                         "INPUTS-MISSING: " + _absent(h, "S", "S-0") + " (the S-k pair)"})
        h["H_format_stage"] = _format_stage(h, cols, half)
        h["task_pattern"] = (MC.task_pattern(h["A"]["lost"], h["S"]["lost"], h["TQ"]["lost"], h["K"]["lost"])
                             if _scored(h, "A", "S", "TQ", "K") else
                             {"status": _no_inputs(h, half, "A", "S", "TQ", "K") or
                                        "INPUTS-MISSING: " + _absent(h, "A", "S", "TQ", "K")})
        # §6.2 K positive control. Defect B: the script never called it, so the gate that licenses every
        # K cell (and every recovery cell that depends on one) was applied by hand, by whoever remembered.
        # It is defined on the destroyed-content pair only, so other rows get no entry — absent by design
        # is not the same as inputs missing.
        if row == POSCTRL_ROW:
            h["K_positive_control"] = ({**MC.k_positive_control(h["K"]["lost"]), "K_lost": h["K"]["lost"]}
                                       if _scored(h, "K") else
                                       {"status": _no_inputs(h, half, "K") or
                                                  "INPUTS-MISSING: " + _absent(h, "K") +
                                                  " on the content-destroyed pair"})
        # the I1 check: does the scored surface agree with the native one?
        for base in ("S", "S-0", "S-1", "F1", "U"):
            nat = base + "-native"
            if _scored(h, base, nat):
                h.setdefault("surface_invariance", {})[base] = {
                    "lost_scored": h[base]["lost"], "lost_native": h[nat]["lost"],
                    "delta": float(h[base]["lost"] - h[nat]["lost"])}
        out["halves"][half] = h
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--row", default="")
    ap.add_argument("--pull", action="store_true")
    a = ap.parse_args()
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
        verdicts[cid] = behaviour_verdicts(m, c["row"]) if kind == "behaviour" else (
            graft_verdicts(m, c["row"]) if kind == "graft" else {"row": c["row"], "kind": kind, "raw": True})
        print(cid, json.dumps({k: v for k, v in verdicts[cid].items() if k != "halves"})[:200])
        for half, hh in verdicts[cid].get("halves", {}).items():
            for rule in ("H_format_stage", "H_split", "K_positive_control"):
                r = hh.get(rule)
                if isinstance(r, dict):
                    print(f"    {half:13s} {rule:20s} {r.get('verdict') or r.get('K_column') or r['status']}")
    OUT.write_text(json.dumps(verdicts, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
