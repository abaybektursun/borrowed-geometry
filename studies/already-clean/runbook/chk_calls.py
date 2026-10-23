"""usage: chk_calls.py <agent task output jsonl> <chunk dir>
Audits an answering agent's tool calls by name and target only (never tool results):
every r<k>/user.txt in the chunk must have been opened with the Read tool; Bash is allowed only for `ls` of the chunk dir
and `date -u ...`; the only Write/Edit target is <chunk dir>.out.jsonl; that file must have been Read after it was written.
Prints a JSON summary and exits 1 on any violation."""
import json, pathlib, re, sys
out, d = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
want_out = str(d.with_name(d.name + ".out.jsonl"))
n_req = len([p for p in d.iterdir() if p.is_dir()])
calls = []
for line in open(out):
    try: ev = json.loads(line)
    except Exception: continue
    msg = ev.get("message", ev)
    content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, list): continue
    for c in content:
        if isinstance(c, dict) and c.get("type") == "tool_use":
            calls.append((c.get("name"), c.get("input", {})))
reads = [i.get("file_path", "") for n, i in calls if n == "Read"]
user_read = {k for k in range(n_req) if str(d / f"r{k}" / "user.txt") in reads}
bash_bad = [i.get("command", "")[:120] for n, i in calls if n == "Bash"
            and not re.match(r"^\s*(ls(\s|$)|date\s+-u)", i.get("command", ""))]
writes_bad = [i.get("file_path", "") for n, i in calls if n in ("Write", "Edit", "NotebookEdit") and i.get("file_path") != want_out]
wrote_at = [k for k, (n, i) in enumerate(calls) if n in ("Write", "Edit") and i.get("file_path") == want_out]
reread = any(k > wrote_at[-1] and n == "Read" and i.get("file_path") == want_out for k, (n, i) in enumerate(calls)) if wrote_at else False
foreign_reads = [p for p in reads if not (p.startswith(str(d) + "/") or p == want_out)]
res = {"chunk": d.name, "requests": n_req, "user_txt_read_via_Read": len(user_read), "bash_other_than_ls_date": bash_bad,
       "writes_elsewhere": writes_bad, "reads_outside_chunk": foreign_reads, "reread_output_after_write": reread}
ok = len(user_read) == n_req and not bash_bad and not writes_bad and not foreign_reads and reread
print(json.dumps(res)); sys.exit(0 if ok else 1)
