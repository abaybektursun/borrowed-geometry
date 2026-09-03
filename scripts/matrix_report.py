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
    verdict = "CORRECT" if (sc or 0) >= 0.999 else ("WRONG" if (sc or 0) <= 0.001 else f"{sc:.2f} (partial credit)")
    L.append(f"*Item {sm.get('item_index')} — model predicted `{sm.get('predicted')}`, "
             f"gold `{sm.get('gold')}`, scored {verdict}.*")
    if sm.get("prompt_tail"):
        L.append("The prompt the model actually saw (last part of " + str(sm.get("prompt_chars")) + " characters):")
        L.append(fence(sm["prompt_tail"]))
    if sm.get("model_output_text") is not None:
        L.append("What the model actually generated:")
        L.append(fence(sm["model_output_text"]))
    if sm.get("model_top_token_id") is not None:
        L.append(f"Its actual top token over the full vocabulary: id `{sm['model_top_token_id']}` "
                 f"with probability {sm.get('model_top_token_p'):.3f}." if isinstance(sm.get("model_top_token_p"), float)
                 else f"Its actual top token: id `{sm['model_top_token_id']}`.")
    if sm.get("candidates"):
        rows = ["| candidate | score |", "|---|---|"]
        cs = sm.get("candidate_scores") or []
        for j, cand in enumerate(sm["candidates"]):
            v = f"{cs[j]:.4f}" if j < len(cs) else ""
            mark = " ←chosen" if j == sm.get("predicted") else (" ←gold" if j == sm.get("gold") else "")
            rows.append(f"| {str(cand)[:90]} | {v}{mark} |")
        L.append("\n".join(rows))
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

    L += ["## What every readout in the program measures", "",
          "| readout | what it measures | samples below |", "|---|---|---|"]
    have = set()
    for row, ds in by_row.items():
        for _, d in ds:
            have.update(d.get("cols", {}))
    for col, desc in READOUTS.items():
        L.append(f"| `{col}` | {desc} | {'yes' if col in have else 'PENDING'} |")
    L.append("")

    for row in sorted(by_row):
        L.append(f"## Row {row}")
        for fname, d in by_row[row]:
            tag = " (SMOKE — plumbing check, not a result)" if d.get("smoke") else ""
            L.append(f"### from `{fname}`{tag}")
            for col in sorted(d.get("cols", {})):
                L.append(f"#### `{col}` — {READOUTS.get(col, 'see the spec §1.2')}")
                for model in sorted(d["cols"][col]):
                    for half, blk in sorted(d["cols"][col][model].items()):
                        L.append(f"**model `{model}`, item set `{half}` — accuracy "
                                 f"{blk.get('acc'):.4f} on {blk.get('n')} items (floor {blk.get('floor')})**"
                                 if isinstance(blk.get("acc"), float) else f"**model `{model}`, `{half}`**")
                        for sm in blk.get("samples", [])[:2]:
                            L += render_sample(sm) + [""]
    pathlib.Path(a.out).write_text("\n".join(L) + "\n")
    print("wrote", a.out, f"({len(L)} lines, {len(files)} sample files, {len(have)} readouts with data)")


if __name__ == "__main__":
    main()
