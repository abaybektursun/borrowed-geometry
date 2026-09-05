#!/usr/bin/env python3
"""Persistent context — any CLAUDE.md, anything under a .claude/ directory (skills, settings, hooks), the
auto-memory — is read-only for agents. A Write/Edit to it is blocked and the agent is told why; if the
change is worth keeping, the agent writes its version to the same path under ~/.claude/context-staging/,
which the harness never loads. The user reviews staging with an agent when they choose; approved files
are copied to their live paths and the rest deleted. Installed at ~/.claude/hooks/context_gate.py for
PreToolUse (Write|Edit|MultiEdit) and SessionStart."""
import json, pathlib, sys
STAGE = pathlib.Path.home() / ".claude" / "context-staging"
d = json.load(sys.stdin)
if d.get("hook_event_name") == "SessionStart":
    print(f"context staging: {sum(1 for p in STAGE.rglob('*') if p.is_file()) if STAGE.exists() else 0} pending"); sys.exit(0)
fp = d.get("tool_input", {}).get("file_path")
if not fp: sys.exit(0)
p = pathlib.Path(fp).expanduser().resolve(); s = str(p)
if STAGE in p.parents or not (p.name in ("CLAUDE.md", "CLAUDE.local.md") or ("/.claude/" in s and not ("/projects/" in s and "/memory/" not in s))): sys.exit(0)
sys.stderr.write(f"context gate: {s} is persistent context; agents may not change it. If your change should survive, write your version to {STAGE}{s} for the user's review. Then continue.\n"); sys.exit(2)
