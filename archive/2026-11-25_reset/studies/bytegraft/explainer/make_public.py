"""Write the public copy of the explainer: the page, its data, the build script, the result files the build reads, the audits
and journal entries the page cites, with private names replaced line by line and every replacement logged in REDACTIONS.md.
The hand-written files of the public folder (README.md, LICENSE, CITATION.cff, PUBLISH.md) are kept; nothing is pushed.

    python3 make_public.py <public folder>

Fails if a mapping it expects is missing or if a searched pattern survives in any written file.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent            # studies/bytegraft/explainer
STUDY = HERE.parent                               # studies/bytegraft
AUDITS = ["AUDIT_2026-11-11e.md", "AUDIT_2026-11-11f.md", "AUDIT_2026-11-12g.md", "AUDIT_2026-11-12h.md", "AUDIT_2026-11-12h2.md",
          "AUDIT_2026-11-12i.md", "AUDIT_2026-11-12j.md", "AUDIT_2026-11-12k.md"]
JOURNAL_HEADS = re.compile(r"`(join_3|join_4|pair_1|dist_1|diff_2|select_[123]|route_1|wire|contains_word|spell)`|`diff_3` Run M|"
                           r"(third|fifth|sixth) independent audit|shared bootstrap|parts of the donor|boring explanation|pointer read again|map fitted")

# (pattern, replacement, class): applied to every written text file, line by line
RULES = [
    (r"s3://pg-lineage-\d{12}", "s3://<s3-bucket>", "S3 bucket name (contains the AWS account id)"),
    (r"pg-lineage-\d{12}", "<s3-bucket>", "S3 bucket name (contains the AWS account id)"),
    (r"/pg-lineage/[\w./-]+", "<ssm-parameter>", "credential store parameter name"),
    (r"\bfuelos\b", "<aws-profile>", "AWS profile name"),
    (r"/private/tmp/claude-[^\s`'\")]+", "<local-scratchpad>", "local session scratchpad path"),
    (r"/Users/[A-Za-z0-9_.-]+/projects/", "<local>/", "local absolute path containing the username"),
    (r"\bi-0[0-9a-f]{8,17}\b", "<instance>", "EC2 instance id"),
]
SURVIVE = re.compile(r"pg-lineage|(?<![\d.])7690\d{8}(?!\d)|fuel[o]s|/Users/|AKIA|ssh-rsa|\.claude/|/private/tmp", re.I)   # the account id as a whole number, not digits inside a float

# the page: references to files that are elsewhere in the public copy, or not public
PAGE_MAP = [
    ('<script src="join_explainer_data.js"></script>', '<script src="data.js"></script>'),
    ("BYTEGRAFT · studies/bytegraft · stored runs, no new computation", "BYTEGRAFT · snapshot of the study at @@COMMIT@@ · stored runs, no new computation"),
    ("(studies/bytegraft/MISSION.md)", "(the study's MISSION.md, in its working repository, not public)"),
    ("(studies/bytegraft/SCOREBOARD.md)", "(study/SCOREBOARD.md)"),
    ("Sources: studies/bytegraft/JOURNAL.md (select_1 to select_3)", "Sources: study/JOURNAL_excerpt.md (select_1 to select_3)"),
    ("src: \"this page; studies/bytegraft/GRAFT.md, JOURNAL.md;", "src: \"this page; study/JOURNAL_excerpt.md;"),
    ("// research_pass_2026-11-11a.md and -11b.md)", "// the study's research passes, not public)"),
    ("as the study's notes record them (LIT_bytes.md, LIT_surgery.md,", "as the study's literature notes record them (not public;"),
    ("From the study's handoff of 2026-11-13, 01:45Z", "From the study's handoff notes of 2026-11-13, 01:45Z, not public"),
    ("Sources: JOURNAL.md (the wire entries)", "Sources: study/JOURNAL_excerpt.md (the wire entries)"),
]
SOURCES_PUBLIC = '''  $("#sources").innerHTML = "Sources. In this repository: results/ (every result file the build reads, copied from the study at @@COMMIT@@), " +
    "study/ (the audits AUDIT_2026-11-11e to AUDIT_2026-11-12k, SCOREBOARD.md and JOURNAL_excerpt.md, the journal entries this page uses) and " +
    "build/build_explainer_data.py, which writes data.js and checks every count against the audit, recompute and result files. " +
    "Not in this repository: the per-item decode rows the build also reads, kept in the study's S3 bucket under results/bytegraft/ " +
    "(join/join_4, join/join_3, join/diff_3m, join/dist_1, bench/select_1, select/select_1_final_a and _b, select/select_2_final, select/select_3_final, " +
    "pair/pair_1, route/route_1, bench/wire_2i_h and bench/wire_3d_pythia), the CUTE prompts (bank/smoke_7/season_1/published.jsonl) " +
    "and the OLMo-2-0425-1B tokenizer and both config.json files from the model repositories.";
'''


def commit() -> str:
    return subprocess.run(["git", "-C", str(STUDY), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def redact(text: str, name: str, log: list) -> str:
    out = []
    for n, line in enumerate(text.split("\n"), 1):
        for pat, rep, cls in RULES:
            line, k = re.subn(pat, rep, line)
            if k:
                log.append((name, n, cls, rep, k))
        out.append(line)
    return "\n".join(out)


def page(text: str, sha: str) -> str:
    for a, b in PAGE_MAP:
        assert text.count(a) == 1, f"page mapping not found once: {a!r} ({text.count(a)})"
        text = text.replace(a, b.replace("@@COMMIT@@", sha))
    i = text.index('  $("#sources").innerHTML = ')
    j = text.index(";\n", i) + 2
    return text[:i] + SOURCES_PUBLIC.replace("@@COMMIT@@", sha) + text[j:]


def scoreboard(text: str, edits: list) -> str:
    """The owner's verbatim words at the top are paraphrased (as the clean-neurons copy did); logged as an edit, not a redaction."""
    lines = text.split("\n")
    assert lines[2].startswith("The owner, 2026-11-12, 19:56Z") and lines[6].endswith("evaluations for specific tasks.\"")
    lines[2:7] = ["The study's owner, 2026-11-12: two levels of success, both measured and tracked. First, reusing one model's computation",
                  "in another with no training. Second, climbing benchmarks and scoring evaluations on specific tasks.", "", "", ""]
    edits.append(("study/SCOREBOARD.md", "3-7", "the owner's verbatim message paraphrased in two lines (lines 5 to 7 left empty so later line numbers match)"))
    k = next(n for n, line in enumerate(lines) if line.startswith("| F: the attention weights of 6 heads, into 15 host heads | DeepSeek-Coder"))
    lines[k] = lines[k].replace("of 6 heads", "of 7 heads", 1)
    edits.append(("study/SCOREBOARD.md", str(k + 1), "DeepSeek-Coder row: 6 heads corrected to 7 (results/wire_dscoder/chosen_pairs.json holds 7 distinct Bolmo heads; JOURNAL.md lists seven)"))
    return "\n".join(lines)


def journal_excerpt() -> str:
    lines = (STUDY / "JOURNAL.md").read_text().split("\n")
    heads = [i for i, line in enumerate(lines) if line.startswith("## ")]
    parts = []
    for k, i in enumerate(heads):
        if JOURNAL_HEADS.search(lines[i]):
            j = heads[k + 1] if k + 1 < len(heads) else len(lines)
            parts.append(f"<!-- JOURNAL.md lines {i + 1} to {j} -->\n" + "\n".join(lines[i:j]).rstrip() + "\n")
    head = ("# BYTEGRAFT journal, the entries this page uses\n\nVerbatim from the study's JOURNAL.md (private working repository), entry by entry, "
            "with the line range of each; private names replaced as listed in REDACTIONS.md. Entries refer to other study files "
            "(GRAFT.md, HANDOFF.md, NOTES_*.md, review files) that are not in this repository.\n\n")
    return head + "\n".join(parts)


def main(out: Path):
    sha = commit()
    log, edits, written = [], [], []

    def put(rel: str, text: str):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(redact(text, rel, log))
        written.append(rel)

    for d in ("docs", "build", "results", "study"):
        if (out / d).exists():
            shutil.rmtree(out / d)
    put("docs/index.html", page((HERE / "join_explainer.html").read_text(), sha))
    put("docs/data.js", (HERE / "join_explainer_data.js").read_text())
    put("build/build_explainer_data.py", (HERE / "build_explainer_data.py").read_text())
    for rel in (HERE / "public_results.txt").read_text().split():
        put(rel, (STUDY / rel).read_text())
    for a in AUDITS:
        put(f"study/{a}", (STUDY / a).read_text())
    put("study/SCOREBOARD.md", scoreboard((STUDY / "SCOREBOARD.md").read_text(), edits))
    put("study/JOURNAL_excerpt.md", journal_excerpt())

    bad = [(rel, n, line[:120]) for rel in written for n, line in enumerate((out / rel).read_text().split("\n"), 1) if SURVIVE.search(line)]
    assert not bad, f"patterns survive: {bad[:10]}"
    rows = "\n".join(f"| `{f}` | {n} | {c} | `{r}` | {k} |" for f, n, c, r, k in log)
    erows = "\n".join(f"| `{f}` | {n} | {w} |" for f, n, w in edits)
    rules = "\n".join(f"| {c} | `{r}` |" for _, r, c in RULES)
    (out / "REDACTIONS.md").write_text(
        f"# Redactions\n\nThe files in `docs/`, `build/`, `results/` and `study/` are copies of the study's files at commit {sha} of its private "
        f"working repository. A script (`studies/bytegraft/explainer/make_public.py` there) applied the rules below line by line, logged every "
        f"replacement, and refused to finish if any searched pattern survived. {len(log)} replacements in {len({x[0] for x in log})} files; no "
        f"line was added or removed by a redaction. `study/JOURNAL_excerpt.md` holds whole entries of the study's journal, each marked with its "
        f"line range there; the other copied files keep the study's line numbers.\n\n"
        f"The page was also changed where it names files: paths to files in this repository point here, files not published are named as not "
        f"public, and the sources line lists what is here and what is not.\n\n## Rules\n\n| pattern class | replacement |\n|---|---|\n{rules}\n\n"
        f"## Edits that are not redactions\n\n| file | line | what changed |\n|---|---|---|\n{erows}\n\n"
        f"## Every redaction\n\n| file | line | pattern class | replacement | count |\n|---|---|---|---|---|\n{rows}\n")
    print(f"wrote {len(written)} files to {out}; {len(log)} replacements; study commit {sha}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
