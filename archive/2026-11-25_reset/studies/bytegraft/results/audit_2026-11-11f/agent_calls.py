"""Every tool call and every message an agent received, from its Claude Code record (AUDIT_2026-11-11f §1). Standard library only.

python3 -I agent_calls.py <agent record .jsonl> <out.json>
Writes, in file order: each tool call (name, input), each tool result (first 400 characters), each text the agent received that is not a
tool result (the prompts), and each text the agent wrote; and a summary of paths, commands and words that would mark a leak.
"""
import json
import re
import sys

src, out_p = sys.argv[1:3]
events, calls = [], []
for line in open(src, encoding="utf-8"):
    r = json.loads(line)
    t, msg = r.get("type"), r.get("message") or {}
    content = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    for c in content or []:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "tool_use":
            calls.append({"ts": r.get("timestamp"), "name": c.get("name"), "input": c.get("input")})
            events.append({"ts": r.get("timestamp"), "kind": "call", "name": c.get("name"), "input": c.get("input")})
        elif c.get("type") == "tool_result":
            body = c.get("content")
            text = body if isinstance(body, str) else " ".join(x.get("text", "") for x in body or [] if isinstance(x, dict))
            events.append({"ts": r.get("timestamp"), "kind": "result", "text": text[:400]})
        elif c.get("type") == "text":
            events.append({"ts": r.get("timestamp"), "kind": "received" if t == "user" else "wrote", "text": c.get("text", "")})
blob = json.dumps([c["input"] for c in calls])
marks = {k: len(re.findall(p, blob)) for k, p in {
    "private": r"select_1/private", "baselines": r"select_1/baselines", "agent_a_folder": r"select_1/agent_a", "agent_b_folder": r"select_1/agent_b",
    "work_folder": r"select_1/work", "s3_or_aws": r"s3://|\baws\b|boto", "network": r"curl|wget|http[s]?://|requests\.get|urllib",
    "studies": r"studies/|GRAFT|JOURNAL|HANDOFF|NOTES_select|review_", "references_json": r"references\.json|rankings\.json|scored\.jsonl",
    "infra_code": r"infra/|bytegraft_select", "combine_or_final": r"select_1/combine|select_1/final|final_sets"}.items()}
paths = sorted(set(re.findall(r"/[A-Za-z0-9_./-]+", blob)))
res = {"calls": len(calls), "tools": sorted({c["name"] for c in calls}), "marks": marks, "paths": paths, "events": events}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: res[k] for k in ("calls", "tools", "marks")}))
print("\n".join(paths))
