#!/usr/bin/env python3
"""Context gate — source of record. Installed copy: ~/.claude/hooks/context_gate.py

Standing context is read-only for agents: every CLAUDE.md, everything under a `.claude/` directory
(skills, settings, hooks), and the auto-memory (`~/.claude/projects/*/memory/`).

LOCKED (normal operation)
  A Write/Edit/MultiEdit to standing context is applied to a SHADOW TREE that mirrors the live paths,
      ~/.claude/context-staging/tree/<absolute path of the target>
  so the shadow file is always "live + every pending proposal". The live file is unchanged. A Bash
  command that would write standing context is refused and logged. The staging tree never enters an
  agent's context: any tool call touching it is refused.

REVIEW (unlocked)
  The user — not an agent — opens a review by writing the phrase  `review context`  in a message; the
  UserPromptSubmit hook sees it and unlocks live edits for two hours (`lock context` closes early).
  During a review the agent may read staging and run:
      context_gate.py list               pending proposals and logged commands
      context_gate.py review [target]    unified diff, live -> shadow
      context_gate.py promote <target|all>   copy shadow -> live (refuses a failed memory verdict)
      context_gate.py discard <target|all>
      context_gate.py lock
  Memory writes still pass the quality check (type, size caps, rot markers, text copied from the repo).

  context_gate.py install   copies this file into place and registers PreToolUse, UserPromptSubmit and
                            SessionStart (needs the review window).
"""
import json, os, re, sys, glob, pathlib, time, datetime, difflib, shutil

HOME = pathlib.Path.home()
STAGING = HOME / ".claude" / "context-staging"
SHADOW = STAGING / "tree"
LOG = STAGING / "log.jsonl"
UNLOCK = HOME / ".claude" / "context-unlock"
UNLOCK_HOURS = 2
HOOK_DEST = HOME / ".claude" / "hooks" / "context_gate.py"
SETTINGS = HOME / ".claude" / "settings.json"
GATED_TOOLS = ("Write", "Edit", "MultiEdit", "Bash", "Read", "Grep", "Glob")
REVIEW_OPEN = re.compile(r"\breview context\b", re.I)
REVIEW_CLOSE = re.compile(r"\block context\b", re.I)

FILE_WORDS, INDEX_WORDS, MAX_FILES = 120, 250, 8
ALLOWED_TYPES = {"user", "feedback"}
ROT = [
    (r"\b\d+\.\d+\b", "a decimal number (a result or a pin)"),
    (r"\d\s?%", "a percentage (a result)"),
    (r"±|\bCI\b", "an interval (a result)"),
    (r"\bas of\b|\bcurrently\b|\bright now\b|\btoday\b", "a status phrase"),
    (r"\bRUNNING\b|\bPENDING\b|\bin flight\b|\bTODO\b|\bWIP\b|\bstatus:", "a status marker"),
]
SHINGLE = 8

def die(msg): sys.stderr.write("context gate: " + msg + "\n"); sys.exit(2)
def words(s): return len(s.split())
def body_of(t):
    m = re.match(r"^---\n.*?\n---\n", t, re.S); return t[m.end():] if m else t
def fm_type(t):
    m = re.match(r"^---\n(.*?)\n---\n", t, re.S)
    if not m: return None
    k = re.search(r"^\s*type:\s*([a-z]+)", m.group(1), re.M); return k.group(1) if k else None
def norm(s): return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()
def shingles(tok): return {" ".join(tok[i:i+SHINGLE]) for i in range(max(0, len(tok)-SHINGLE+1))}
def unlocked(): return UNLOCK.exists() and (time.time() - UNLOCK.stat().st_mtime) < UNLOCK_HOURS * 3600
def project_key(cwd): return re.sub(r"[/_]", "-", cwd)        # the harness's encoding: slashes and underscores become dashes
def memory_dir_for(cwd): return HOME / ".claude" / "projects" / project_key(cwd) / "memory"
def shadow_of(target: str) -> pathlib.Path: return SHADOW / target.lstrip("/")
def live_of(shadow: pathlib.Path) -> pathlib.Path: return pathlib.Path("/") / shadow.relative_to(SHADOW)

def is_protected(p: str) -> bool:
    if os.path.basename(p) in ("CLAUDE.md", "CLAUDE.local.md"): return True
    if "/.claude/" not in p: return False
    if "/projects/" in p and "/memory/" not in p: return False      # transcripts, tool results
    return True
def is_memory(p: str) -> bool: return "/.claude/" in p and "/projects/" in p and "/memory/" in p

def mentions(ti: dict, needle: str) -> bool:
    return any(isinstance(v, str) and needle in v for v in ti.values()) or \
           any(isinstance(v, list) and any(isinstance(x, str) and needle in x for x in v) for v in ti.values())

def apply(tool, ti, base: str):
    if tool == "Write": return ti.get("content", ""), None
    edits = [ti] if tool == "Edit" else ti.get("edits", [])
    s = base
    for e in edits:
        o, n = e.get("old_string", ""), e.get("new_string", "")
        if o and o not in s: return s, f"old_string not found in the current text: {o[:60]!r}"
        s = s.replace(o, n) if o else s + n
    return s, None

def memory_verdict(path: pathlib.Path, content: str, cwd: str):
    body = body_of(content); reasons = []
    for rx, why in ROT:
        m = re.search(rx, body)
        if m: reasons.append(f"'{m.group(0)}' is {why}")
    if path.name == "MEMORY.md":
        if words(body) > INDEX_WORDS: reasons.append(f"MEMORY.md would be {words(body)} words; cap {INDEX_WORDS}")
    else:
        t = fm_type(content)
        if t not in ALLOWED_TYPES: reasons.append(f"frontmatter type {t!r}; only {sorted(ALLOWED_TYPES)} may be files — a project/reference fact is one pointer line in MEMORY.md")
        if words(body) > FILE_WORDS: reasons.append(f"file would be {words(body)} words; cap {FILE_WORDS}")
        if t == "feedback" and "**Why:**" not in content: reasons.append("a feedback memory needs a **Why:** line")
        d = path.parent; n = (len(list(d.glob("*.md"))) if d.is_dir() else 0) + (0 if path.exists() else 1)
        if n > MAX_FILES: reasons.append(f"memory would have {n} files; cap {MAX_FILES}")
    repo = [pathlib.Path(cwd)/"CLAUDE.md", pathlib.Path(cwd)/"README.md"] + [pathlib.Path(x) for x in glob.glob(os.path.join(cwd, "studies", "*", "README.md"))]
    bsh = shingles(norm(body))
    for rf in repo:
        if rf.is_file():
            hit = bsh & shingles(norm(rf.read_text()))
            if hit: reasons.append(f"\"{sorted(hit, key=len)[-1]}\" is copied from {rf.name} — link the file, do not copy its text")
    return reasons

def log(rec):
    STAGING.mkdir(parents=True, exist_ok=True)
    rec["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
    with LOG.open("a") as f: f.write(json.dumps(rec) + "\n")
def log_records(): return [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()] if LOG.exists() else []

WRITE_TOKENS = re.compile(r"\btee\b|\bsed\s+-i|\bperl\s+-i|\bcp\s|\bmv\s|\brm\s|\brsync\b|\btruncate\b|\bdd\s|\bpatch\b|\btouch\b|\bln\s|\bchmod\b|write_text|open\([^)]*['\"][wa]")
PROTECTED_MENTION = re.compile(r"CLAUDE(\.local)?\.md|/\.claude/|(^|[\s\"'=])\.claude/|/memory/|/skills/|/hooks/")
def bash_writes_protected(cmd: str) -> bool:
    if not PROTECTED_MENTION.search(cmd): return False
    stripped = re.sub(r"\d?>>?\s*(&\d|/dev/null)", "", cmd)
    return bool(WRITE_TOKENS.search(cmd) or ">" in stripped)

# ---------- CLI ----------
def pending_shadows(): return sorted(p for p in SHADOW.rglob("*") if p.is_file()) if SHADOW.is_dir() else []
def cli(argv):
    cmd, arg = argv[0], (argv[1] if len(argv) > 1 else "")
    if cmd == "list":
        sh = pending_shadows(); cmds = [r for r in log_records() if r.get("tool") == "Bash" and not r.get("cleared")]
        if not sh and not cmds: print("nothing pending"); return
        for s in sh:
            live = live_of(s); v = [r.get("verdict") for r in log_records() if r.get("target") == str(live) and r.get("verdict")]
            a = live.read_text().splitlines() if live.exists() else []; b = s.read_text().splitlines()
            d = list(difflib.unified_diff(a, b, lineterm=""))
            plus = sum(1 for l in d if l.startswith("+") and not l.startswith("+++")); minus = sum(1 for l in d if l.startswith("-") and not l.startswith("---"))
            print(f"{live}\n    +{plus} -{minus} lines   memory verdict: {v[-1] if v else 'n/a'}")
        for r in cmds: print(f"(bash) {r['ts']}  {r['payload'][:100]}")
    elif cmd == "review":
        for s in pending_shadows():
            live = live_of(s)
            if arg and arg not in str(live): continue
            a = live.read_text().splitlines() if live.exists() else []; b = s.read_text().splitlines()
            print("\n".join(difflib.unified_diff(a, b, fromfile=f"live {live}", tofile=f"shadow {s}", lineterm="")) or f"{live}: shadow identical to live")
    elif cmd == "unlock": UNLOCK.touch(); print(f"review window open for {UNLOCK_HOURS} h")
    elif cmd == "lock": UNLOCK.unlink(missing_ok=True); print("locked")
    elif cmd == "promote":
        if not unlocked(): print("refused: not in a review window (the user opens one by writing `review context`)"); return
        for s in pending_shadows():
            live = live_of(s)
            if arg != "all" and arg not in str(live): continue
            v = [r.get("verdict") for r in log_records() if r.get("target") == str(live)]
            if v and v[-1]: print(f"refused {live}: memory verdict — {v[-1]} (edit the shadow first)"); continue
            live.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(s, live); s.unlink(); print("promoted", live)
    elif cmd == "discard":
        for s in pending_shadows():
            if arg == "all" or arg in str(live_of(s)): s.unlink(); print("discarded", live_of(s))
        if arg == "all":
            recs = log_records()
            for r in recs: r["cleared"] = True
            LOG.write_text("".join(json.dumps(r) + "\n" for r in recs))
        for d in sorted((p for p in SHADOW.rglob("*") if p.is_dir()), reverse=True) if SHADOW.is_dir() else []:
            if not any(d.iterdir()): d.rmdir()
    elif cmd == "install":
        if not unlocked(): print("refused: not in a review window"); return
        HOOK_DEST.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(__file__, HOOK_DEST)
        d = json.loads(SETTINGS.read_text()); h = d.setdefault("hooks", {})
        for ev in ("PreToolUse", "SessionStart", "UserPromptSubmit"):
            h[ev] = [e for e in h.get(ev, []) if "context_gate" not in json.dumps(e) and "memory_gate" not in json.dumps(e)]
        gate = {"type": "command", "command": f"python3 {HOOK_DEST}", "timeout": 10}
        h["PreToolUse"].append({"matcher": "|".join(GATED_TOOLS), "hooks": [gate]})
        h["SessionStart"].append({"hooks": [gate]}); h["UserPromptSubmit"].append({"hooks": [gate]})
        SETTINGS.write_text(json.dumps(d, indent=2)); print(f"installed {HOOK_DEST}; PreToolUse({'|'.join(GATED_TOOLS)}), UserPromptSubmit, SessionStart registered")
    else: print(__doc__)

# ---------- hook ----------
def main():
    if len(sys.argv) > 1: return cli(sys.argv[1:])
    data = json.load(sys.stdin); event = data.get("hook_event_name"); cwd = data.get("cwd") or os.getcwd()
    if event == "UserPromptSubmit":
        prompt = data.get("prompt", "") or ""
        if REVIEW_CLOSE.search(prompt): UNLOCK.unlink(missing_ok=True); print("context gate: locked")
        elif REVIEW_OPEN.search(prompt):
            UNLOCK.touch(); print(f"context gate: REVIEW WINDOW OPEN for {UNLOCK_HOURS} h — start with `python3 {HOOK_DEST} list`, then `review`, then promote/discard on the user's decisions, then `lock`")
        return
    if event == "SessionStart":
        d = memory_dir_for(cwd)
        if d.is_dir():
            files = list(d.glob("*.md")); print(f"memory: {len(files)} files, {sum(words(p.read_text()) for p in files)} words (caps {MAX_FILES} files, index {INDEX_WORDS}w)")
        else: print(f"memory: no memory dir for {cwd}")
        n = len(pending_shadows()) + sum(1 for r in log_records() if r.get("tool") == "Bash" and not r.get("cleared"))
        print(f"context staging: {n} pending; the user opens a review by writing `review context`" + ("   [REVIEW WINDOW OPEN]" if unlocked() else ""))
        return
    if event != "PreToolUse": return
    tool = data.get("tool_name"); ti = data.get("tool_input", {})
    if tool not in GATED_TOOLS: return
    if not unlocked() and (mentions(ti, "context-staging") or mentions(ti, "context-unlock")):
        die("the context staging tree and the review lock are off limits outside a review window. The user opens one by writing `review context`.")
    if tool == "Bash":
        cmd = ti.get("command", "")
        if bash_writes_protected(cmd) and not unlocked():
            log({"tool": "Bash", "target": "(command)", "session": data.get("session_id", ""), "cwd": cwd, "payload": cmd, "verdict": ""})
            die("that command writes to standing context (CLAUDE.md / .claude / skills / hooks / memory), which is read-only outside a review window. "
                "It is logged. To propose a change, use the Write or Edit tool on the live path: the proposal is captured for review and the live file stays unchanged.")
        return
    if tool not in ("Write", "Edit", "MultiEdit"): return
    fp = ti.get("file_path")
    if not fp: return
    path = pathlib.Path(fp).expanduser().resolve(); p = str(path)
    if not is_protected(p): return
    shadow = shadow_of(p)
    base = shadow.read_text() if shadow.exists() else (path.read_text() if path.exists() else "")
    new, err = apply(tool, ti, base)
    verdict = memory_verdict(path, new, cwd) if is_memory(p) and not err else []
    if unlocked():
        if verdict: die("memory quality: " + "; ".join(verdict))
        return
    if err:
        log({"tool": tool, "target": p, "session": data.get("session_id", ""), "cwd": cwd, "payload": json.dumps(ti)[:2000], "verdict": "", "error": err})
        die(f"{p} is standing context and read-only outside a review window, and this edit does not apply on top of the pending proposal for it ({err}). "
            "Propose the whole file with the Write tool instead.")
    shadow.parent.mkdir(parents=True, exist_ok=True); shadow.write_text(new)
    log({"tool": tool, "target": p, "session": data.get("session_id", ""), "cwd": cwd, "payload": f"{len(new)} chars", "verdict": "; ".join(verdict)})
    die(f"{p} is standing context and read-only outside a review window. Your change is captured as a proposal; the live file is unchanged. "
        "Continue the task without it. The user promotes proposals in a review (`review context`)." + (f" Memory quality: {'; '.join(verdict)}." if verdict else ""))

if __name__ == "__main__":
    main()
