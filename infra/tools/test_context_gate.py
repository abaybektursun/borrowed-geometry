"""Runs the context gate against crafted hook inputs under a temporary HOME. No live context is touched."""
import json, os, re, subprocess, sys, tempfile, pathlib
GATE = pathlib.Path(__file__).with_name("context_gate.py")
SN = "context-" + "staging"
tmp = pathlib.Path(tempfile.mkdtemp()); env = dict(os.environ, HOME=str(tmp))
repo = pathlib.Path(__file__).resolve().parents[2]
claude = tmp / ".claude"; (claude / "skills" / "s").mkdir(parents=True); (claude / "skills" / "s" / "SKILL.md").write_text("line one\nline two\n")
mem = claude / "projects" / re.sub(r"[/_]", "-", str(repo)) / "memory"; mem.mkdir(parents=True); (mem / "MEMORY.md").write_text("# m\n- a pointer\n")
live_claude = tmp / "proj" / "CLAUDE.md"; live_claude.parent.mkdir(); live_claude.write_text("# rules\nkeep this\n")
staging = tmp / ".claude" / SN

def call(tool, ti, event="PreToolUse"):
    payload = {"hook_event_name": event, "cwd": str(repo), "session_id": "t", "tool_name": tool, "tool_input": ti}
    r = subprocess.run([sys.executable, str(GATE)], input=json.dumps(payload), capture_output=True, text=True, env=env)
    return r.returncode, (r.stderr or r.stdout).strip()
def cli(*a): return subprocess.run([sys.executable, str(GATE), *a], capture_output=True, text=True, env=env).stdout.strip()
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(f"  {'pass' if cond else 'FAIL'}  {name}" + (f"   [{detail[:110]}]" if not cond else ""))

shadow = staging / "tree" / str(live_claude.resolve()).lstrip("/")
sk_shadow = lambda p: staging / "tree" / str(p.resolve()).lstrip("/")
rc, msg = call("Edit", {"file_path": str(live_claude), "old_string": "keep this", "new_string": "keep this\nadded one"})
check("Edit CLAUDE.md blocked and mirrored", rc == 2 and shadow.read_text() == "# rules\nkeep this\nadded one\n", msg)
check("block message does not name the staging tree", SN not in msg, msg)
rc, msg = call("Edit", {"file_path": str(live_claude), "old_string": "added one", "new_string": "added one\nadded two"})
check("second Edit composes on the shadow", rc == 2 and shadow.read_text().endswith("added one\nadded two\n"), msg)
check("live file untouched", live_claude.read_text() == "# rules\nkeep this\n")
rc, msg = call("Edit", {"file_path": str(live_claude), "old_string": "not there", "new_string": "x"})
check("Edit whose old_string is absent: blocked with the reason", rc == 2 and "does not apply" in msg, msg)
sk = claude / "skills" / "s" / "SKILL.md"; rc, msg = call("Write", {"file_path": str(sk), "content": "new skill\n"})
check("Write skill mirrored", rc == 2 and sk_shadow(sk).read_text() == "new skill\n", msg)
rc, msg = call("Write", {"file_path": str(mem / "feedback_x.md"), "content": "---\nname: x\ntype: feedback\n---\nacc 0.42\n**Why:** y\n"})
check("memory proposal carries its verdict", rc == 2 and "0.42" in msg, msg)
rc, msg = call("Write", {"file_path": str(repo / "infra" / "tools" / "x.py"), "content": f"print('{SN}')"})
check("a repo file whose CONTENT names the staging tree is not blocked", rc == 0, msg)
rc, msg = call("Bash", {"command": "sed -i '' 's/a/b/' .claude/skills/aws-pg/SKILL.md"}); check("Bash sed -i on a skill blocked", rc == 2, msg)
rc, msg = call("Bash", {"command": "touch ~/.claude/skills/new/SKILL.md"}); check("Bash touch under .claude blocked", rc == 2, msg)
rc, msg = call("Bash", {"command": "grep -n x CLAUDE.md 2>/dev/null | head"}); check("Bash read of live context passes", rc == 0, msg)
for tool, ti in (("Read", {"file_path": str(shadow)}), ("Grep", {"pattern": "x", "path": str(staging)}), ("Glob", {"pattern": "**/*", "path": str(staging)}),
                 ("Bash", {"command": f"cat {staging}/log.jsonl"}), ("Write", {"file_path": str(shadow), "content": "x"})):
    rc, msg = call(tool, ti); check(f"{tool} touching the staging tree refused", rc == 2 and "not for agents" in msg, msg)
rc, msg = call("Bash", {"command": "python3 ~/.claude/hooks/context_gate.py review"}); check("the CLI passes the Bash gate", rc == 0, msg)
rc, msg = call("Write", {"file_path": str(repo / "studies" / "vla-trace" / "README.md"), "content": "x"}); check("research doc is not protected", rc == 0, msg)
rc, msg = call("SessionStart", {}, event="SessionStart"); check("SessionStart prints memory and pending lines", "memory:" in msg and "context staging: 5 pending" in msg, msg)
out = cli("list"); check("list shows the pending file with +/- counts", str(live_claude) in out and "+2" in out, out)
out = cli("review"); check("review prints a unified diff", "+added two" in out, out)
out = cli("promote", str(mem / "feedback_x.md")); check("promote refuses a failed memory verdict", "refused" in out and not (mem / "feedback_x.md").exists(), out)
out = cli("promote", str(live_claude)); check("promote copies shadow -> live", "promoted" in out and live_claude.read_text().endswith("added two\n") and not shadow.exists(), out)
(claude / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": [{"hooks": [{"type": "command", "command": "other"}]}], "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "python3 old/context_gate.py"}]}]}}))
(claude / ("context-" + "unlock")).touch()
out = cli("install"); d = json.loads((claude / "settings.json").read_text())
check("install registers PreToolUse and SessionStart, drops the old UserPromptSubmit entry, keeps other hooks, removes the old lock file",
      "installed" in out and (claude / "hooks" / "context_gate.py").exists()
      and all(any("context_gate" in json.dumps(e) for e in d["hooks"][ev]) for ev in ("PreToolUse", "SessionStart"))
      and not any("context_gate" in json.dumps(e) for e in d["hooks"].get("UserPromptSubmit", []))
      and any("other" in json.dumps(e) for e in d["hooks"]["PreToolUse"]) and not (claude / ("context-" + "unlock")).exists(), out)
cli("discard", "all"); check("discard all empties the shadow tree", not any(p.is_file() for p in (staging / "tree").rglob("*")))
print("ALL PASS" if ok else "FAILURES"); sys.exit(0 if ok else 1)
