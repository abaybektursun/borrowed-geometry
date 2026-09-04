#!/usr/bin/env python3
"""Convert pandoc longtable blocks to table*+tabular for ICML twocolumn."""
import re, sys, pathlib

p = pathlib.Path(sys.argv[1])
src = p.read_text()

def convert_block(m):
    spec = m.group(1)
    body = m.group(2)
    # Keep newlines; only strip the longtable-specific commands themselves.
    body = re.sub(r"\\endhead\b", "", body)
    body = re.sub(r"\\endfirsthead\b", "", body)
    body = re.sub(r"\\endlastfoot\b", "", body)
    body = re.sub(r"\\endfoot\b", "", body)
    body = re.sub(r"\\noalign\{\}", "", body)
    # Collapse runs of empty lines that may result.
    body = re.sub(r"\n\s*\n", "\n", body)

    cap_match = re.search(r"\\caption\{(.*?)\}\\\\\s*", body, re.DOTALL)
    caption = ""
    if cap_match:
        caption = "\\caption{" + cap_match.group(1) + "}\n"
        body = body[:cap_match.start()] + body[cap_match.end():]

    return ("\\begin{table*}[t]\n\\centering\n" + caption +
            "\\begin{tabular}{" + spec + "}\n" + body.strip() +
            "\n\\end{tabular}\n\\end{table*}\n")

# Match optional pandoc \LTcaptype wrapper around the longtable.
pat_with_wrap = re.compile(
    r"\{\s*\\def\s*\\LTcaptype\{none\}\s*"   # {\def\LTcaptype{none}
    r"\\begin\{longtable\}\[?\]?\{(.*?)\}\n(.*?)\\end\{longtable\}\s*\}",
    re.DOTALL,
)
src = pat_with_wrap.sub(convert_block, src)

pat_plain = re.compile(r"\\begin\{longtable\}\[?\]?\{(.*?)\}\n(.*?)\\end\{longtable\}", re.DOTALL)
src = pat_plain.sub(convert_block, src)

p.write_text(src)
print(f"longtable -> table*: processed {p}")
