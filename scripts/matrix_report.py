"""MENDELEEV sample report — every eval in the program with REAL data behind it.

For each readout the program runs, the report shows: what the instrument is, the actual prompt the model
saw (tail), what the model actually predicted, what it actually emitted as its top token or generation,
the candidates it scored with their scores, the gold, and whether it was right — for one item it got
right and one it got wrong. Nothing here is a summary statistic standing in for the data.

  python scripts/matrix_report.py --pull                  # fetch samples.json for every RUNNING/DONE cell
  python scripts/matrix_report.py                         # render from what is cached
  python scripts/matrix_report.py --out path.md

Source: `samples.json`, resolved UNDER each roster artifact prefix. All three jobs write that one name
(`matrix_behaviour._bank_samples`, `matrix_graft`, `matrix_recovery` — spec §12.11, one samples file per
cell); the earlier `graft_samples.json` / `recovery_samples.json` names were never written by anything, so
the report resolved nothing for those cells. The two lanes bank a cell's files under different layouts, so
the key is found by listing, never assumed (`scripts/matrix_s3`).
A cell with no samples file is listed as PENDING, never silently omitted — the report states its own
coverage over the full roster."""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import matrix_s3 as MS  # noqa: E402

ROSTER = ROOT / "studies/lineage/cross-lineage/results/mendeleev_roster.json"
CACHE = ROOT / "studies/lineage/cross-lineage/results/mdl_samples"
OUT = ROOT / "studies/lineage/cross-lineage/research/2026-09-03_mendeleev_sample_report.md"
BUCKET = "pg-lineage-769063704696"

# every readout the program defines, with the one-line statement of what it measures (spec §1.2)
READOUTS = {
    "S": "MMLU letter answer, 5-shot: next-token probability on ' A'..' D' after 'Answer:'. The skill readout.",
    "S-native": "The same read on the NO-SPACE letters — the on-format surface inside the VLM shell (confound 31).",
    "S-0": "The same letter read with 0 shots (the in-context-repair test, §1.2 S-k rule).",
    "S-1": "The same letter read with 1 shot.",
    "F1": "Letter read with the OPTION ORDER permuted (fixed derangement) — the position-bias control.",
    "F2": "Same items answered '1'..'4' instead of 'A'..'D' — a second answer format.",
    "F3": "Verification format: four yes/no prompts per item, one true and three false; balanced accuracy.",
    "F4": "Same items with '(A)'-style labels; the letter is read after the open bracket.",
    "F5": "Options shown WITH letters, but the OPTION TEXT is scored — the bridge between letter and content.",
    "K": "MMLU cloze: the four option TEXTS scored as continuations with the choices hidden. The knowledge readout.",
    "K-null": "The same scoring with option texts from a DIFFERENT item — must land at floor, or K is measuring length.",
    "RFP": "Read-from-passage: the answer is in the prompt. Separates reading from recall.",
    "U": "Two-hop items built from MMLU facts: recall the answer, then answer a question about it.",
    "U-shortcut": "The same items with the FIRST hop removed — the healthy model must fail these, or U is a shortcut.",
    "A": "Arithmetic word problems, exact match on a generated integer, plus a 4-way candidate read. Skill-heavy.",
    "TQ": "TriviaQA answers scored 4-way as option text. Knowledge-heavy.",
    "P": "A ridge-logistic probe on the residual stream: is the answer linearly present without a donor?",
    "O": "The fine-tune's OWN skill (RefCOCO / VQAv2 / TextVQA), exact match and a format-robust candidate read.",
    "ppl": "Clean-text perplexity — the fluency check; a ratio above 20 flags the row as fluency-broken.",
    "G": "Activation graft: paste the healthy model's layer-L residual into the damaged model, per layer.",
    "W": "Weight transplant: copy the healthy model's weights for a layer band into the damaged model.",
    "REC": "Recovery: fine-tune the damaged model on MMLU at each dose and re-read every column.",
    "GB": "Graft-back: paste the PRE-recovery activations into the recovered model — is the lost skill unread or gone?",
    "SUB": "Subspace overlap between the install update and the recovery update, against an unrelated-update null.",
    "IM": "Interference matrix: train on one task, measure every task.",
    "INS": "Dictionary instruments (crosscoder / transferred SAE / diff-SAE) with their validity triple.",
}
# `<col>-native` is promoted to a full column by `matrix_behaviour.Job.bank` for every letter readout,
# so the table names them rather than letting them appear only as rows in the body.
READOUTS.update({c + "-native": "The same read on the NO-SPACE letters — the on-format surface inside "
                                "the VLM shell (confound 31)."
                 for c in ("S-0", "S-1", "F1", "F2", "F4", "U", "U-shortcut")})

# Readouts that will NEVER carry samples, and why. This is the distinction the table used to hide: a
# permanent defect and a cell that has simply not run yet both read `PENDING`, so "no capture path" was
# indistinguishable from "come back tomorrow".
NO_CAPTURE = {
    "SUB": "NOT APPLICABLE — a pure subspace statistic (principal angles between two weight updates). "
           "It runs no items and makes no predictions, so there is no inference to sample. Its validity "
           "rests on the unrelated-adapter null, not on §12.11.",
    "INS": "PENDING (no job module) — the dictionary instruments have no job module in this tree and "
           "their cells are parked; no capture path can be added until one exists.",
}


def pull_all():
    """Fetch every banked samples file for the artifacts the roster is tracking. Iterates the ARTIFACT
    handles, not a truncated prefix: the AWS pack lane puts a cell's files under `<attempt>/out/<gid>/`
    and the Vast lane under `mendeleev_<rental>/cells/<cid>/`, so the group id is part of the path and
    the layout differs by lane. Returns (fetched, artifacts with nothing) — an empty-handed artifact is
    NAMED, never dropped."""
    r = json.loads(ROSTER.read_text())
    arts = sorted({c["artifact"] for c in r["cells"]
                   if c.get("artifact") and c["status"] in ("RUNNING", "DONE")})
    got, empty = [], []
    for p in arts:
        hit = False
        key = MS.find(p, "samples.json")
        if key is not None:
            dst = CACHE / p.replace("/", "_") / "samples.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            MS.cp(key, dst)
            got.append(str(dst.relative_to(CACHE))); hit = True
        if not hit:
            empty.append(p)
    return got, empty


def fence(text, lang=""):
    return "```" + lang + "\n" + str(text).rstrip() + "\n```"


def render_sample(sm: dict) -> list:
    L = []
    sc = sm.get("scored_correct")
    if sm.get("score_label"):                       # ppl and any other non-accuracy readout says its own
        verdict = sm["score_label"]
    elif sc is None:
        verdict = "not scored right/wrong"
    elif sc >= 0.999:
        verdict = "CORRECT"
    elif sc <= 0.001:
        verdict = "WRONG"
    else:
        verdict = f"{sc:.2f} (PARTIAL CREDIT)"
    pick = f" [{sm['selection']}]" if sm.get("selection") else ""
    L.append(f"*Item {sm.get('item_index')}{pick} — model predicted `{sm.get('predicted')}`, "
             f"gold `{sm.get('gold')}`, scored {verdict}.*")
    if sm.get("readout_kind"):
        L.append(f"*Readout: {sm['readout_kind']}.*")
    if sm.get("prompt_tail"):
        L.append("The prompt the model actually saw (last part of " + str(sm.get("prompt_chars")) + " characters):")
        L.append(fence(sm["prompt_tail"]))
    if sm.get("model_output_text") is not None:
        L.append("What the model actually generated:")
        L.append(fence(sm["model_output_text"]))
    if sm.get("model_top_token_id") is not None:
        txt = f" = {sm['model_top_token_text']!r}" if sm.get("model_top_token_text") is not None else ""
        L.append(f"Its actual top token over the full vocabulary: id `{sm['model_top_token_id']}`{txt} "
                 f"with probability {sm.get('model_top_token_p'):.3f}." if isinstance(sm.get("model_top_token_p"), float)
                 else f"Its actual top token: id `{sm['model_top_token_id']}`{txt}.")
    if sm.get("candidates"):
        rows = ["| candidate | score |", "|---|---|"]
        cs = sm.get("candidate_scores") or []
        # Marks come ONLY from the explicit index fields. `predicted` is not always a position in this
        # list — A generates an INTEGER answer against four option texts, so marking on `predicted`
        # mismarked option 0-3 whenever the arithmetic answer happened to be 0-3 (2026-09-03 defect).
        # A readout whose predictions do index the candidates banks `chosen_index` / `gold_index`.
        chosen, gold_i = sm.get("chosen_index"), sm.get("gold_index")
        for j, cand in enumerate(sm["candidates"]):
            v = f"{cs[j]:.4f}" if j < len(cs) else ""
            mark = ("" + (" ←chosen" if j == chosen else "") + (" ←gold" if j == gold_i else ""))
            rows.append(f"| {str(cand)[:90]} | {v}{mark} |")
        L.append("\n".join(rows))
        if chosen is None and gold_i is None:
            L.append("*(This readout's prediction is not a position in the candidate list — see "
                     "`predicted` above; the candidates are the parallel 4-way read.)*")
    elif sm.get("candidate_scores"):
        L.append("Scores over the answer options: " + ", ".join(f"{x:.4f}" for x in sm["candidate_scores"]))
    if sm.get("four_prompts_tail"):
        L.append("All four verification prompts and whether the model said yes:")
        for j, p in enumerate(sm["four_prompts_tail"]):
            yes = (sm.get("said_yes") or [None] * 4)[j]
            gold = (sm.get("is_gold") or [None] * 4)[j]
            L.append(f"- proposal {j} (this one is {'TRUE' if gold else 'false'}); model said "
                     f"{'YES' if yes else 'no'}:\n" + fence(str(p)[-200:]))
    return L


def blocks(cols: dict):
    """Yield (readout, where, block, problem) over EITHER samples.json layout.

    There are two, and they disagreed. `matrix_behaviour.samples_stage` nests
    `cols[col][model][half] = {acc, n, floor, samples}`; `matrix_graft` / `matrix_recovery` call
    `format_readouts.collect_samples`, which keys by the PATH it walked —
    `cols["doses/8/S/discovery"] = {col, acc, n, floor, samples}`, one level deep. The renderer assumed
    the nested shape unconditionally and died `AttributeError: 'float' object has no attribute 'items'`
    on the first non-empty graft or recovery file; it had not fired only because every graft file banked
    so far is an empty shell. Both shapes are read here, the readout name is taken from the block's own
    `col` when the flat key carries one, and ANY other shape is reported in the document as a defect
    rather than crashing the run or being silently skipped."""
    for key, v in sorted(cols.items()):
        if not isinstance(v, dict):
            yield str(key), "", None, f"expected a mapping, found {type(v).__name__}"
            continue
        if "samples" in v:                                    # flat: one block, path in the key
            yield str(v.get("col") or key.split("/")[-1]), str(key), v, None
            continue
        for model, per_half in sorted(v.items()):             # nested: col / model / half
            if not isinstance(per_half, dict):
                yield str(key), str(model), None, f"expected model→half mapping, found {type(per_half).__name__}"
                continue
            for half, blk in sorted(per_half.items()):
                if isinstance(blk, dict) and "samples" in blk:
                    yield str(key), f"model `{model}`, item set `{half}`", blk, None
                else:
                    yield str(key), f"{model}/{half}", None, \
                        f"expected a sample block, found {type(blk).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.pull:
        got, empty = pull_all()
        print(f"pulled {len(got)} sample files")
        for p in empty:
            print(f"  NO samples file yet under s3://{BUCKET}/{p}/")
    roster = json.loads(ROSTER.read_text())
    files = sorted(CACHE.rglob("*.json"))
    by_row = {}
    for f in files:
        d = json.loads(f.read_text())
        by_row.setdefault(d.get("row", "?"), []).append((f.name, d))

    L = ["# MENDELEEV — sample report: every eval with real data behind it", "",
         "Generated by `scripts/matrix_report.py`. For each readout this shows the actual prompt the model",
         "saw, what it actually predicted and emitted, the candidates it scored with their scores, the gold,",
         "and whether it was right — for one item the model got right and one it got wrong. Nothing is a",
         "summary statistic standing in for the data. Smoke cells are labelled; they are plumbing checks,",
         "not results.", ""]
    from collections import Counter
    cnt = Counter(c["status"] for c in roster["cells"])
    L += [f"**Roster coverage:** {len(roster['cells'])} cells — "
          f"{cnt.get('DONE',0)} done, {cnt.get('RUNNING',0)} running, {cnt.get('NEW',0)} unrun, "
          f"{cnt.get('PARKED',0)} parked. Sample files found: {len(files)}.", ""]

    have, defects = set(), []
    for row, ds in by_row.items():
        for fname, d in ds:
            for col, where, blk, problem in blocks(d.get("cols", {})):
                if problem:
                    defects.append(f"`{fname}` → `{col}` {where}: {problem}")
                else:
                    have.add(col.split(":")[0])
                    have.add(col)

    L += ["## What every readout in the program measures", "",
          "Three states, and they are not the same thing. `yes` — real samples are banked below.",
          "`PENDING` — no cell of this readout has run yet; it will carry samples when one does.",
          "`NO CAPTURE PATH` — a PERMANENT defect: the code that produces this readout banks no samples,",
          "so no amount of waiting will fill it in and its numbers are not quotable (§12.11).",
          "`NOT APPLICABLE` — the readout has no per-item inference to sample. Until 2026-09-03 all four",
          "read `PENDING`, which hid a permanent defect behind a temporary-looking word.", "",
          "| readout | what it measures | samples below |", "|---|---|---|"]
    for col, desc in READOUTS.items():
        state = "yes" if col in have else NO_CAPTURE.get(col, "PENDING (no cell run yet)")
        L.append(f"| `{col}` | {desc} | {state} |")
    L.append("")
    if defects:
        L += ["### DEFECT — sample blocks the report could not read", "",
              "These are shapes `blocks()` does not recognise. They are listed rather than skipped: a",
              "block the renderer cannot read is a readout with no data behind it.", ""]
        L += [f"- {x}" for x in defects] + [""]

    for row in sorted(by_row, key=str):
        L.append(f"## Row {row}")
        for fname, d in by_row[row]:
            tag = " (SMOKE — plumbing check, not a result)" if d.get("smoke") else ""
            L.append(f"### from `{fname}`{tag}")
            seen_col = None
            for col, where, blk, problem in blocks(d.get("cols", {})):
                if col != seen_col:
                    L.append(f"#### `{col}` — {READOUTS.get(col.split(':')[0], 'see the spec §1.2')}")
                    seen_col = col
                if problem:
                    L.append(f"**UNREADABLE ({where}): {problem}**")
                    continue
                head = f"**{where or 'block'}"
                if isinstance(blk.get("acc"), float):
                    head += f" — accuracy {blk['acc']:.4f} on {blk.get('n')} items (floor {blk.get('floor')})"
                elif blk.get("n") is not None:
                    head += f" — n {blk.get('n')} (this readout reports no accuracy)"
                L.append(head + "**")
                for sm in (blk.get("samples") or [])[:2]:
                    L += render_sample(sm) + [""]
    pathlib.Path(a.out).write_text("\n".join(L) + "\n")
    covered = [c for c in READOUTS if c in have]
    na = [c for c in READOUTS if c not in have and c in NO_CAPTURE]
    print("wrote", a.out, f"({len(L)} lines, {len(files)} sample files, "
          f"{len(covered)}/{len(READOUTS)} readouts with real samples, "
          f"{len(na)} not-applicable / no-capture, {len(defects)} unreadable blocks)")
    if defects:
        print("DEFECT: " + str(len(defects)) + " sample blocks could not be read — see the report")


if __name__ == "__main__":
    main()
