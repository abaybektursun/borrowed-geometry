#!/usr/bin/env python3
"""Standing context — any CLAUDE.md, anything under a .claude/ directory, the auto-memory — is read-only
for agents. A Write/Edit/MultiEdit to it is saved under ~/.claude/context-staging/ at the same path and
the tool call is blocked. The harness never loads that directory. When the user asks to clear it, an
agent copies the approved files to their live paths and deletes the rest.

Install: cp infra/tools/context_gate.py ~/.claude/hooks/ and register it for PreToolUse
(matcher Write|Edit|MultiEdit) and SessionStart in ~/.claude/settings.json."""
import json, pathlib, sys

HOME = pathlib.Path.home(); STAGE = HOME / ".claude" / "context-staging"
d = json.load(sys.stdin)
if d.get("hook_event_name") == "SessionStart":
    n = sum(1 for p in STAGE.rglob("*") if p.is_file()) if STAGE.exists() else 0
    print(f"context staging: {n} pending (the user clears it)"); sys.exit(0)
tool, ti = d.get("tool_name"), d.get("tool_input", {}); fp = ti.get("file_path")
if tool not in ("Write", "Edit", "MultiEdit") or not fp: sys.exit(0)
p = pathlib.Path(fp).expanduser().resolve(); s = str(p)
protected = p.name in ("CLAUDE.md", "CLAUDE.local.md") or ("/.claude/" in s and not ("/projects/" in s and "/memory/" not in s))
if not protected or STAGE in p.parents: sys.exit(0)
stage = STAGE / s.lstrip("/")
base = stage.read_text() if stage.exists() else (p.read_text() if p.exists() else "")
if tool == "Write": new = ti.get("content", "")
else:
    new = base
    for e in ([ti] if tool == "Edit" else ti.get("edits", [])): new = new.replace(e.get("old_string", ""), e.get("new_string", ""))
stage.parent.mkdir(parents=True, exist_ok=True); stage.write_text(new)
sys.stderr.write(f"context gate: {s} is standing context and read-only for agents; your version is staged for the user. Continue without it.\n")
sys.exit(2)
