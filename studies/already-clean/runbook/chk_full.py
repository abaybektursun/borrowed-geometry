"""usage: chk_full.py <agent task output jsonl> <chunk dir>
Did every r<k>/user.txt reach the agent whole? The Read tool caps a result's size and returns the first lines only, with
no error flag and no marker in the result (seen 2026-10-24: 42 of 52 numbered lines for a 73 KB file). For every request some
Read result of its user.txt must contain the final 60 characters of the file's last line (a cut result loses the tail).
Earlier line-count rules overcounted (splitlines() separators; a lone CR changes the tool's numbering); the tail rule replaced them 2026-10-24. Reads tool results for that tail string only. Prints a JSON summary; exits 1 if any user.txt never arrived whole."""
import json, pathlib, re, sys
out, d = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
reqs = sorted(p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"r\d+", p.name))
def tail(path):             # the last 60 characters of the file's final line (CR removed): present only in a whole result
    data = path.read_text(encoding="utf-8").rstrip("\n")
    return data.split("\n")[-1].replace("\r", "")[-60:]
want = {str(p / "user.txt"): tail(p / "user.txt") for p in reqs}
uses, best = {}, {k: False for k in want}
for line in open(out):
    if not line.strip():
        continue
    ev = json.loads(line); msg = ev.get("message", ev); content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, list):
        continue
    for c in content:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "tool_use" and c.get("name") == "Read" and c.get("input", {}).get("file_path") in want:
            uses[c["id"]] = c["input"]["file_path"]
        if c.get("type") == "tool_result" and c.get("tool_use_id") in uses and not c.get("is_error"):
            r = c.get("content"); txt = r if isinstance(r, str) else "".join(x.get("text", "") for x in r if isinstance(x, dict))
            p = uses[c["tool_use_id"]]
            best[p] = best[p] or (want[p] in txt.replace("\r", ""))
short = [pathlib.Path(p).parent.name for p in want if not best[p]]
print(json.dumps({"chunk": d.name, "requests": len(reqs), "user_txt_whole": len(want) - len(short), "short_reads": short}))
sys.exit(0 if not short else 1)
