"""BYTEGRAFT swarm runner dry run (`infra/pg/bytegraft_swarm.py`): no API call, no GPU, no model. A fake of the service's swarm_* requests
over a toy join (a wiring is a list of parts {"part": "toy", "id": k}; an item needs a set of parts and is hurt by another; it is right
when the wiring holds every part it needs and none that hurts it; some parts hurt guard items), and scripted agents through
`bytegraft_loop.ScriptBackend`. Checks, each with an input that makes it fail:
- (a) SWARM.md known answer 1 in the fake: one agent whose only move is "try every candidate, propose the best" follows the path of the
  wire client's own greedy (`bytegraft_wire_client.greedy`, by count) over the same candidates (failing input: the agent proposes the
  candidate of smallest gain);
- (b) two agents on two territories both get changes accepted, and each sees the other's accepted change in its next swarm_state (a
  refused change is counted as refused); the files recount the summary (failing input: the second agent's change names a part its items
  do not need);
- (c) a library entry written by one agent appears in the other's context, and its use rises only when the other agent's accepted change
  names it, not from the author's own accepted change nor from a refused one (failing inputs: the other agent never reads the library; a
  service that counts every naming);
- (d) the wall: every context of a small run (system text, tools, every message) holds none of the study's marker strings, and no file
  under a studies/ folder is opened during the run (failing inputs: a goal field holding one; a context with one put in; a studies/ file
  opened);
- (e) stops: the budget stop ends that agent only; the dollar stop ends every agent; an API failure after the loop's retry rule ends that
  agent only (a retried one goes on); STATUS under the run prefix ends every agent (threads, through the store); a model not in the API's
  list stops the run before any request (failing inputs: a larger budget, a dollar stop out of reach, fewer failures than attempts, no
  STATUS);
- (f) four agents in threads through the store (`bytegraft_wire_client.ask`, a fake service polling it): all finish, all changes are
  accepted, and the files recount the summary (failing input: one reply's dollars altered in its file).
Prints BYTEGRAFT_DRYRUN_SWARM_OK.
    PYTHONPATH=. python3 -m infra.aws_pg.jobs.bytegraft_dryrun_swarm
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

from infra.pg import bytegraft_bench_client as BC
from infra.pg import bytegraft_loop as L
from infra.pg import bytegraft_swarm as S
from infra.pg import bytegraft_wire_client as WC
from infra.pg.bytegraft_scorer import prices

MODEL = sorted(prices())[0]          # any priced model id: the script backend sends nothing
MARKERS = ("GRAFT", "JOURNAL", "wire_2", "wire_3", "route_1", "chosen_pairs", "AUDIT", "attention weights cross")
OPERATIONS = 'A part {"part": "toy", "id": k}, k in 0..15, switches on toy unit k.'
# item id: (parts it needs, parts that hurt it)
ITEMS = {**{f"f{i}": ({0}, set()) for i in range(4)}, **{f"f{i}": ({1}, set()) for i in range(4, 7)}, "f7": ({2}, set()), "f8": ({2}, set()),
         "f9": ({3, 4}, set()), "f10": ({3, 4}, set()), "f11": (set(), {5}),
         "a0": ({10}, set()), "a1": ({10}, set()), "a2": ({10}, set()), "b0": ({11}, set()), "b1": ({11}, set()), "b2": ({12}, set()),
         "c0": ({13}, set()), "d0": ({14}, set()), "v0": ({10}, set()), "v1": (set(), {11}),
         "g0": (set(), {6}), "g1": (set(), set()), "g2": (set(), {12})}
TERRITORIES = {"fit": ("spell", [f"f{i}" for i in range(12)]), "ta": ("ins_char", ["a0", "a1", "a2"]), "tb": ("del_char", ["b0", "b1", "b2"]),
               "tc": ("swap_char", ["c0"]), "td": ("sub_char", ["d0"]), "verifier": ("mixed", ["v0", "v1"])}
GUARD = ["g0", "g1", "g2"]
CANDIDATES = list(range(6))
FOLDERS = []                         # every run's folder, removed when all checks pass


def part(k: int) -> dict:
    return {"part": "toy", "id": k}


class FakeService:
    """The swarm_* requests of SWARM.md's table over the toy join, for the territories named. `any_naming`: the registered input of (c),
    a use counted from every change that names an entry (own or not, accepted or not)."""

    def __init__(self, names: tuple, any_naming: bool = False):
        self.territories = {n: TERRITORIES[n] for n in names}
        self.wiring, self.version, self.notes, self.accepted, self.refused, self.library, self.log = [], 0, [], [], [], {}, {}
        self.lock, self.n, self.any_naming = threading.Lock(), 0, any_naming

    def right(self, ids: list, wiring: list) -> list:
        on = {p["id"] for p in wiring}
        return [i for i in ids if ITEMS[i][0] <= on and not ITEMS[i][1] & on]

    def apply(self, change: dict) -> list:
        return [p for k, p in enumerate(self.wiring) if k not in set(change["remove"])] + list(change["add"])

    def send(self, who: str, body: dict) -> tuple:
        with self.lock:
            self.n += 1
            rid = f"{who}--r{self.n:05d}"
        return rid, self.answer(rid, body)

    def answer(self, rid: str, b: dict) -> dict:
        with self.lock:
            out = self.handle(b)
            self.log[rid] = (b, out)
            return json.loads(json.dumps(out))

    def handle(self, b: dict) -> dict:
        k, W = b["kind"], self.wiring
        ids = self.territories[b["territory"]][1] if "territory" in b else None
        if k == "swarm_state":
            return {"version": self.version, "wiring": W, "operations": OPERATIONS,
                    "guard": {"right": len(self.right(GUARD, W)), "items": len(GUARD), "alone": len(self.right(GUARD, [])), "per_task": {}},
                    "territories": {n: {"task": t, "right": len(self.right(x, W)), "items": len(x)} for n, (t, x) in self.territories.items()},
                    "notes": self.notes[-30:], "accepted": self.accepted[-20:], "refused": self.refused[-20:]}
        if k == "swarm_items":
            r = set(self.right(ids, W))
            pick = [i for i in ids if b["which"] == "all" or (i in r) == (b["which"] == "right")][:b["n"]]
            return {"items": [{"id": i, "last_line": f"edit item {i}", "gold": f"gold {i}", "alone": f"host {i}", "now": f"wired {i}"} for i in pick]}
        if k == "swarm_try":
            before, res = set(self.right(ids, W)), []
            for ch in b["changes"]:
                after = set(self.right(ids, self.apply(ch)))
                res.append({"before": len(before), "after": len(after), "turned_right": sorted(after - before), "turned_wrong": sorted(before - after), "seq": 0.0})
            return {"results": res}
        if k == "swarm_propose":
            new = self.apply(b["change"])
            own, guard = [len(self.right(ids, W)), len(self.right(ids, new))], [len(self.right(GUARD, W)), len(self.right(GUARD, new))]
            ok = own[1] >= own[0] + 1 and guard[1] >= guard[0]
            row = {"agent": b["agent"], "territory": b["territory"], "change": b["change"], "reason": b["reason"], "uses": b["uses"], "own": own, "guard": guard}
            for e in b["uses"]:
                if e in self.library and (self.any_naming or (ok and self.library[e]["author"] != b["agent"])):
                    self.library[e]["use"] += 1
            if ok:
                self.wiring, self.version = new, self.version + 1
                self.accepted.append(row | {"version": self.version})
            else:
                self.refused.append(row)
            return {"accepted": ok, "version": self.version, "own_before": own[0], "own_after": own[1], "guard_before": guard[0], "guard_after": guard[1],
                    "why_refused": None if ok else ("the guard count falls" if guard[1] < guard[0] else "your right count does not rise")}
        if k == "swarm_note":
            self.notes.append({"agent": b["agent"], "text": b["text"]})
            return {"ok": True}
        if k == "swarm_learn":
            if b["entry_kind"] == "knowledge" and b.get("evidence") not in self.log:
                return {"ok": False, "why_refused": "knowledge needs the id of a request that shows it"}
            eid = f"L{len(self.library) + 1}"
            self.library[eid] = {"id": eid, "kind": b["entry_kind"], "name": b["name"], "text": b["text"], "use": 0, "author": b["agent"]}
            return {"ok": True, "id": eid}
        if k == "swarm_library":
            words = b["query"].lower().split()
            return {"entries": [e for e in self.library.values() if b["entry_kind"] in ("all", e["kind"])
                                and all(w in (e["name"] + " " + e["text"]).lower() for w in words)]}
        return {"error": f"{k} is not served by the fake"}


def serve(store_dir: Path, run_dir: Path, fake: FakeService, halt: threading.Event, status_after: int = None) -> None:
    """The fake behind the store, as the service reads it: each request under requests/ answered once under responses/; with
    `status_after`, STATUS is written under the run prefix after that many answers and nothing more is answered."""
    store, run, seen = BC.Folder(store_dir), BC.Folder(run_dir), set()
    while not halt.is_set():
        for _, name in store.list("requests"):
            if name not in seen:
                seen.add(name)
                store.put(f"responses/{name}", json.dumps(fake.answer(name[:-5], json.loads(store.get(f"requests/{name}")))).encode())
                if status_after is not None and len(seen) >= status_after:
                    run.put("STATUS", b"stopped: the dry run")
                    return
        time.sleep(0.002)


class SwarmScript(L.ScriptBackend):
    """`ScriptBackend` whose steps may name a swarm tool ({"tool": name, "input": {...}}; the base's one tool call is renamed), and whose
    next step may come from `policy(messages)` once the script is used up."""

    def __init__(self, cfg: dict, policy=None):
        super().__init__(cfg)
        self.policy, self.swarm_steps = policy, {}

    def call(self, req: dict):
        if self.policy is not None and self.at >= len(self.steps):
            self.steps.append(self.policy(req["messages"]))
        step = self.steps[self.at] if self.at < len(self.steps) else {}
        if "tool" in step:
            self.swarm_steps[self.at] = step
            self.steps[self.at] = {"python": "", **({"usage": step["usage"]} if "usage" in step else {})}
        reply, usage = super().call(req)
        sw = self.swarm_steps.get(self.at - 1)
        if sw is not None:
            b = next(b for b in reply["content"] if b["type"] == "tool_use")
            b["name"], b["input"] = sw["tool"], sw["input"]
        return reply, usage


def last_result(messages: list):
    """The last tool result's response (JSON) in the history, when the last message holds one; else None."""
    c = messages[-1]["content"]
    blocks = [b for b in c if b["type"] == "tool_result"] if isinstance(c, list) else []
    return json.loads(blocks[0]["content"]) if blocks else None


def config(tmp: Path, **over) -> dict:
    c = {"item_agents_per_task": 1, "verifier": False, "verifier_territory": "verifier", "models": {"item": MODEL, "verifier": MODEL},
         "effort": {"item": "low", "verifier": "low"}, "max_tokens": 4000, "budget": {"item": 30, "verifier": 30}, "dollar_stop": 1e9,
         "library_prefix": "swarm/library/dryrun", "api_wait_s": 0, "retry_base_s": 0.001, "result_chars": 30000, "work": str(tmp),
         "goal": {"donor_text": "a model that reads bytes", "host_text": "a model that reads tokens", "skill_text": "editing the letters of a word",
                  "donor_layers": 16, "donor_heads": 16, "host_layers": 24, "host_heads": 16}}
    for k, v in over.items():
        c[k] = {**c[k], **v} if isinstance(v, dict) and isinstance(c.get(k), dict) else v
    return c


def run_swarm(fake: FakeService, scripts: dict = None, policies: dict = None, schedule: str = "rounds", transport: str = "memory",
              status_after: int = None, listed: set = None, **over) -> tuple:
    """One run in a fresh folder; scripts and policies by territory. (swarm, summary, run folder)."""
    tmp = Path(tempfile.mkdtemp(prefix="dryrun_swarm_"))
    FOLDERS.append(tmp)
    run_store = BC.Folder(tmp / "run")

    def backend_for(agent):
        p = tmp / f"script_{agent.name}.json"
        p.write_text(json.dumps((scripts or {}).get(agent.territory, [])))
        return SwarmScript({"script": str(p), "model": agent.model, "api_wait_s": 0, "retry_base_s": 0.001, "out": str(tmp)},
                           (policies or {}).get(agent.territory))
    halt, th = threading.Event(), None
    if transport == "memory":
        send = fake.send
    else:
        store = BC.Folder(tmp / "store")
        th = threading.Thread(target=serve, args=(tmp / "store", tmp / "run", fake, halt, status_after))
        th.start()
        send = lambda who, body: WC.ask(store, run_store, who, body)      # noqa: E731
    swarm = S.Swarm(config(tmp, **over), send, run_store, backend_for, {MODEL} if listed is None else listed)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):     # ask's request lines; failed agents' lines
        s = swarm.run(schedule)
    halt.set()
    if th is not None:
        th.join()
    return swarm, s, tmp / "run"


def rows_of(run_dir: Path, agent: str) -> list:
    return [json.loads(x) for x in (run_dir / "swarm" / "agents" / f"{agent}.jsonl").read_text().splitlines()]


def recount(run_dir: Path) -> dict:
    """Per agent, from its file alone: tool calls, API calls, dollars, proposals accepted and refused, the stop reason."""
    out = {}
    for p in sorted((run_dir / "swarm" / "agents").glob("*.jsonl")):
        rows = rows_of(run_dir, p.stem)
        props = [r["response"] for r in rows if r["event"] == "result" and r["tool"] == "swarm_propose" and "error" not in r["response"]]
        out[p.stem] = {"tool_calls": sum(r["event"] == "intent" for r in rows), "api_calls": sum(r["event"] == "reply" for r in rows),
                       "dollars": sum(r["dollars"] for r in rows if r["event"] == "reply"), "accepted": sum(x["accepted"] for x in props),
                       "refused": sum(not x["accepted"] for x in props), "status": [r["reason"] for r in rows if r["event"] == "stop"]}
    return out


def recounts(run_dir: Path, s: dict) -> bool:
    """The summary equals what the files recount, per agent and in total."""
    rc = recount(run_dir)
    per = all(rc[n]["tool_calls"] == a["tool_calls"] and rc[n]["api_calls"] == a["api_calls"] and math.isclose(rc[n]["dollars"], a["dollars"])
              and rc[n]["accepted"] == a["proposals"]["accepted"] and rc[n]["refused"] == a["proposals"]["refused"] and rc[n]["status"] == [a["status"]]
              for n, a in s["agents"].items())
    return per and set(rc) == set(s["agents"]) and math.isclose(sum(r["dollars"] for r in rc.values()), s["dollars"])


def accepted_parts(run_dir: Path, agent: str) -> list:
    """The parts added by the agent's accepted proposals, in order, read from its file."""
    rows = rows_of(run_dir, agent)
    intents = {r["seq"]: r["input"] for r in rows if r["event"] == "intent"}
    return [intents[r["seq"]]["change"]["add"][0]["id"] for r in rows if r["event"] == "result" and r["tool"] == "swarm_propose" and r["response"]["accepted"]]


def last_state(run_dir: Path, agent: str) -> dict:
    return [r["response"] for r in rows_of(run_dir, agent) if r["event"] == "result" and r["tool"] == "swarm_state"][-1]


# ------------------------------------------------------------------------------------------------ (a) known answer 1
def greedy_policy(cands: list, best: bool = True):
    """Try every remaining candidate (one change each), propose the one of largest gain (ties to the earlier; `best` False: the smallest
    gain of at least 1, the registered input), until no candidate gains."""
    left, st = list(cands), {"pending": None, "done": False}

    def policy(messages):
        r = last_result(messages)
        if st["done"]:
            return {"text": "done"}
        if r is not None and "accepted" in r:
            assert r["accepted"], r
            left.remove(st["pending"])
        elif r is not None and "results" in r:
            gains = [x["after"] - x["before"] for x in r["results"]]
            ok = [i for i in range(len(left)) if gains[i] >= 1]
            if not ok:
                st["done"] = True
                return {"text": "done"}
            k = max(ok, key=lambda i: (gains[i], -i)) if best else min(ok, key=lambda i: (gains[i], i))
            st["pending"] = left[k]
            return {"tool": "swarm_propose", "input": {"change": {"add": [part(left[k])], "remove": []}, "reason": f"unit {left[k]} turns the most items right", "uses": []}}
        if not left:
            st["done"] = True
            return {"text": "done"}
        return {"tool": "swarm_try", "input": {"changes": [{"add": [part(c)], "remove": []} for c in left]}}
    return policy


def client_greedy() -> list:
    """`bytegraft_wire_client.greedy` by count over the same candidates on the fit items, its request answered by the toy join."""
    fake, ids = FakeService(("fit",)), TERRITORIES["fit"][1]
    real = WC.request
    WC.request = lambda store, run, requester, kind, specs, items=None, compare=None: [{"count": {"share": len(fake.right(ids, sp)) / len(ids)}} for sp in specs]
    with contextlib.redirect_stdout(io.StringIO()):
        path = WC.greedy(None, None, [part(c) for c in CANDIDATES], [], "dryrun", by="count")
    WC.request = real
    return [p["added"]["id"] for p in path[1:]]


def test_a() -> list:
    want = client_greedy()
    _, s, run = run_swarm(FakeService(("fit",)), policies={"fit": greedy_policy(CANDIDATES)})
    _, s_bad, run_bad = run_swarm(FakeService(("fit",)), policies={"fit": greedy_policy(CANDIDATES, best=False)})
    got, bad = accepted_parts(run, "item1"), accepted_parts(run_bad, "item1")
    print(f"(a) known answer 1: the client greedy's path {want}; the swarm agent's {got} ({s['agents']['item1']['status']}, "
          f"{s['agents']['item1']['tool_calls']} tool calls); the agent proposing the smallest gain (failing input) {bad}")
    return [("(a)", got == want and len(want) >= 2 and bad != want)]


# ------------------------------------------------------------------------------------------------ (b) two territories
def two_scripts(b_part: int) -> dict:
    """ta's agent adds unit 10, then reads the state twice; tb's agent proposes unit 12 (it hurts a guard item), then `b_part`, then
    reads the state."""
    prop = lambda k, why: {"tool": "swarm_propose", "input": {"change": {"add": [part(k)], "remove": []}, "reason": why, "uses": []}}      # noqa: E731
    state = {"tool": "swarm_state", "input": {}}
    return {"ta": [prop(10, "unit 10 is missing on every item"), state, state],
            "tb": [prop(12, "unit 12 is missing on b2"), prop(b_part, "unit 11 is missing on b0 and b1"), state]}


def test_b() -> list:
    def run(b_part):
        _, s, rd = run_swarm(FakeService(("ta", "tb")), scripts=two_scripts(b_part))
        names = {a["territory"]: n for n, a in s["agents"].items()}
        sees = {t: [r["agent"] for r in last_state(rd, names[t])["accepted"]] for t in ("ta", "tb")}
        ok = (s["agents"][names["ta"]]["proposals"] == {"accepted": 1, "refused": 0} and s["agents"][names["tb"]]["proposals"]["accepted"] == 1
              and names["tb"] in sees["ta"] and names["ta"] in sees["tb"])
        return ok, s, rd, names, sees
    ok, s, rd, names, sees = run(11)
    bad, s_bad, _, _, sees_bad = run(13)
    rec = recounts(rd, s)
    print(f"(b) two territories: proposals {{{', '.join(f'{t}: ' + json.dumps(s['agents'][names[t]]['proposals']) for t in ('ta', 'tb'))}}}; "
          f"accepted changes seen in each agent's last swarm_state {sees}; files recount the summary {rec}; tb's change naming unit 13 "
          f"(failing input): passes {bad}, seen {sees_bad}")
    return [("(b)", ok and rec and not bad)]


# ------------------------------------------------------------------------------------------------ (c) the library
def author_policy():
    """ta's agent: try unit 10, write knowledge citing that request, propose unit 10 naming its own entry."""
    st = {"k": 0, "eid": None}

    def policy(messages):
        r, st["k"] = last_result(messages), st["k"] + 1
        if st["k"] == 1:
            return {"tool": "swarm_try", "input": {"changes": [{"add": [part(10)], "remove": []}]}}
        if st["k"] == 2:
            return {"tool": "swarm_learn", "input": {"entry_kind": "knowledge", "name": "unit 10 on ins_char", "evidence": r["request"],
                                                     "text": "Adding unit 10 turns every ins_char item right (see the evidence request)."}}
        if st["k"] == 3:
            return {"tool": "swarm_propose", "input": {"change": {"add": [part(10)], "remove": []}, "reason": "unit 10 is missing", "uses": [r["id"]]}}
        return {"text": "done"}
    return policy


def reader_policy(reads: bool = True):
    """tb's agent: read the library until an entry is in view (or, `reads` False, leave notes instead), then propose unit 12 (refused:
    a guard item) and unit 11 (accepted), both naming the entry."""
    st = {"eid": None, "props": 0, "notes": 0}

    def policy(messages):
        r = last_result(messages)
        if r is not None and r.get("entries"):
            st["eid"] = r["entries"][0]["id"]
        if st["eid"] is None:
            if not reads:
                st["notes"] += 1
                return {"tool": "swarm_note", "input": {"text": "reading my items"}} if st["notes"] <= 4 else {"text": "done"}
            return {"tool": "swarm_library", "input": {"entry_kind": "all", "query": ""}}
        st["props"] += 1
        if st["props"] <= 2:
            k = (12, 11)[st["props"] - 1]
            return {"tool": "swarm_propose", "input": {"change": {"add": [part(k)], "remove": []}, "reason": f"unit {k} is missing", "uses": [st["eid"]]}}
        return {"text": "done"}
    return policy


def test_c() -> list:
    def run(reads=True, any_naming=False):
        sw, s, rd = run_swarm(FakeService(("ta", "tb"), any_naming), policies={"ta": author_policy(), "tb": reader_policy(reads)})
        a = {x.territory: x for x in sw.agents}
        written = a["ta"].written
        entry_text = "Adding unit 10 turns every ins_char item right"
        in_ctx = entry_text in json.dumps(a["tb"].messages)
        return written, in_ctx, s["library_use"], s
    written, in_ctx, use, s = run()
    _, in_ctx_bad, _, _ = run(reads=False)
    _, _, use_bad, _ = run(any_naming=True)
    ok = len(written) == 1 and in_ctx and use == {written[0]: 1}
    bad_rule_caught = use_bad != {written[0]: 1}
    print(f"(c) library: ta's agent wrote {written}; in tb's context {in_ctx}; use {use} after ta's own accepted change, tb's refused change "
          f"and tb's accepted change all named it; tb never reading the library (failing input): in context {in_ctx_bad}; a service counting "
          f"every naming (failing input): use {use_bad}")
    return [("(c)", ok and not in_ctx_bad and bad_rule_caught)]


# ------------------------------------------------------------------------------------------------ (d) the wall
def contexts(swarm) -> dict:
    return {a.name: a.system + "\n" + json.dumps(S.TOOLS) + "\n" + json.dumps(a.messages) for a in swarm.agents}


def leaks(ctx: dict) -> list:
    return sorted({(n, m) for n, t in ctx.items() for m in MARKERS if m in t})


OPENED, WATCH = [], [False]
sys.addaudithook(lambda ev, args: OPENED.append(str(args[0])) if WATCH[0] and ev == "open" else None)


def test_d() -> list:
    look = [{"tool": "swarm_state", "input": {}}, {"tool": "swarm_items", "input": {"n": 3, "which": "wrong"}},
            {"tool": "swarm_try", "input": {"changes": [{"add": [part(10)], "remove": []}, {"add": [part(11)], "remove": []}]}},
            {"tool": "swarm_library", "input": {"entry_kind": "all", "query": "unit"}}, {"tool": "swarm_note", "input": {"text": "unit 10 helps v0"}}]
    OPENED.clear()
    WATCH[0] = True
    sw, s, _ = run_swarm(FakeService(("ta", "tb", "verifier")), scripts={"ta": look, "tb": look, "verifier": look}, verifier=True)
    WATCH[0] = False
    studies_opened, watched = [p for p in OPENED if "/studies/" in p], len(OPENED)
    ctx = contexts(sw)
    sw_bad, _, _ = run_swarm(FakeService(("ta", "tb")), scripts={"ta": look}, goal={"skill_text": "the skill in chosen_pairs"})
    planted = {**ctx, "item1": ctx["item1"] + " attention weights cross"}
    FOLDERS.append(Path(tempfile.mkdtemp(prefix="dryrun_swarm_wall_")))
    probe = FOLDERS[-1] / "studies"
    probe.mkdir()
    (probe / "notes.md").write_text("x")
    OPENED.clear()
    WATCH[0] = True
    (probe / "notes.md").read_text()
    WATCH[0] = False
    probe_caught = [p for p in OPENED if "/studies/" in p]
    sizes = {n: len(t) for n, t in ctx.items()}
    print(f"(d) the wall: contexts of {sorted(ctx)} ({sizes} characters, {s['agents']['verifier']['tool_calls']} verifier tool calls) hold "
          f"markers {leaks(ctx)}; files under studies/ opened during the run {studies_opened} of {watched} opens watched; a goal field "
          f"holding chosen_pairs (failing input): {leaks(contexts(sw_bad))}; a context with one put in (failing input): {leaks(planted)}; a "
          f"studies/ file opened (failing input): {len(probe_caught)} caught")
    return [("(d)", not leaks(ctx) and not studies_opened and watched > 50 and len(ctx) == 3 and leaks(contexts(sw_bad)) and leaks(planted)
             and len(probe_caught) == 1)]


# ------------------------------------------------------------------------------------------------ (e) stops
def notes(n: int, usage: dict = None) -> list:
    return [{"tool": "swarm_note", "input": {"text": f"note {k}"}, **({"usage": usage} if usage else {})} for k in range(n)]


def test_e() -> list:
    out = []
    # the budget: ta's agent has 6 calls scripted, tb's 2; budget 3
    def budget(n):
        _, s, _ = run_swarm(FakeService(("ta", "tb")), scripts={"ta": notes(6), "tb": notes(2)}, budget={"item": n})
        return {a["territory"]: (a["status"], a["tool_calls"]) for a in s["agents"].values()}
    got, bad = budget(3), budget(10)
    ok_b = got == {"ta": ("budget", 3), "tb": ("done", 2)} and bad["ta"] != ("budget", 3)
    print(f"(e) budget 3: {got}; budget 10 (failing input): {bad}")
    out.append(("(e) budget", ok_b))
    # the dollar stop: every reply costs one input price (1M uncached input tokens); stop at 2.5 replies
    price = prices()[MODEL]["input"]
    big = {"input_tokens": 1_000_000, "output_tokens": 0, "cache_creation": 0, "cache_read": 0}

    def dollars(stop):
        _, s, rd = run_swarm(FakeService(("ta", "tb")), scripts={"ta": notes(5, big), "tb": notes(5, big)}, dollar_stop=stop)
        return s, rd
    s, rd = dollars(2.5 * price)
    s_bad, _ = dollars(1e9)
    st = sorted({a["status"] for a in s["agents"].values()})
    ok_d = st == ["dollar_stop"] and s["stop_reason"] == "dollar_stop" and 2.5 * price <= s["dollars"] < 2.5 * price + 2 * price and recounts(rd, s) \
        and sorted({a["status"] for a in s_bad["agents"].values()}) == ["done"]
    print(f"(e) dollar stop at {2.5 * price:.3f}: statuses {st}, run dollars {s['dollars']:.3f} over {sum(a['api_calls'] for a in s['agents'].values())} "
          f"replies; out of reach (failing input): {sorted({a['status'] for a in s_bad['agents'].values()})}, {s_bad['dollars']:.3f}")
    out.append(("(e) dollars", ok_d))
    # an API failure: ta's agent fails 6 times in a row (the loop's attempts), tb's twice (retried), tc's never
    def failure(times):
        scripts = {"ta": notes(1) + [{"error": 500, "times": times}] + notes(2), "tb": [{"error": 500, "times": 2}] + notes(2), "tc": notes(3)}
        _, s, rd = run_swarm(FakeService(("ta", "tb", "tc")), scripts=scripts)
        by = {a["territory"]: (a["status"], a["tool_calls"]) for a in s["agents"].values()}
        err = [r["error"] for n, a in s["agents"].items() if a["territory"] == "ta" for r in rows_of(rd, n) if r["event"] == "error"]
        return by, err
    by, err = failure(L.neurons_llm.RETRY_ATTEMPTS)
    by_bad, _ = failure(2)
    ok_f = by == {"ta": ("failed", 1), "tb": ("done", 2), "tc": ("done", 3)} and len(err) == 1 and "Resumable" in err[0] and by_bad["ta"] == ("done", 3)
    print(f"(e) API failure: {by}, ta's recorded error {err[0][:90]!r}; failing {2} times instead of {L.neurons_llm.RETRY_ATTEMPTS} (failing input): {by_bad}")
    out.append(("(e) api failure", ok_f))
    # STATUS: the fake service, behind the store, writes STATUS after 6 answers; agents in threads
    def status(after):
        _, s, _ = run_swarm(FakeService(("ta", "tb")), scripts={"ta": notes(8), "tb": notes(8)}, schedule="threads", transport="store", status_after=after)
        return sorted({a["status"] for a in s["agents"].values()}), s["stop_reason"]
    got_s, bad_s = status(6), status(None)
    ok_s = got_s == (["service_status"], "service_status") and bad_s[0] == ["done"]
    print(f"(e) STATUS after 6 answers (threads, through the store): {got_s}; no STATUS (failing input): {bad_s}")
    out.append(("(e) status", ok_s))
    # a model not in the API's list
    refused = None
    try:
        run_swarm(FakeService(("ta",)), listed={"another-model"})
    except AssertionError as e:      # the expected refusal at start, read below
        refused = str(e)
    print(f"(e) a model not in the API's model list: {refused!r}; listed (the other runs): accepted")
    out.append(("(e) model list", refused is not None and "not in the API's model list" in refused))
    return out


# ------------------------------------------------------------------------------------------------ (f) threads through the store
def test_f() -> list:
    def script(k):
        return [{"tool": "swarm_state", "input": {}}, {"tool": "swarm_try", "input": {"changes": [{"add": [part(k)], "remove": []}]}},
                {"tool": "swarm_propose", "input": {"change": {"add": [part(k)], "remove": []}, "reason": f"unit {k} is missing", "uses": []}},
                {"tool": "swarm_note", "input": {"text": f"unit {k} added"}}]
    terr = {"ta": 10, "tb": 11, "tc": 13, "td": 14}
    fake = FakeService(tuple(terr))
    t0 = time.time()
    _, s, rd = run_swarm(fake, scripts={t: script(k) for t, k in terr.items()}, schedule="threads", transport="store")
    secs = time.time() - t0
    rec = recounts(rd, s)
    n = next(iter(s["agents"]))
    p = rd / "swarm" / "agents" / f"{n}.jsonl"
    rows = p.read_text().splitlines()
    k = next(i for i, x in enumerate(rows) if json.loads(x)["event"] == "reply")
    rows[k] = json.dumps({**json.loads(rows[k]), "dollars": json.loads(rows[k])["dollars"] + 1.0})
    p.write_text("\n".join(rows) + "\n")
    rec_bad = recounts(rd, s)
    statuses = sorted({a["status"] for a in s["agents"].values()})
    print(f"(f) threads through the store: {len(s['agents'])} agents, statuses {statuses}, accepted {[a['proposals']['accepted'] for a in s['agents'].values()]}, "
          f"wiring version {fake.version}, {len(fake.log)} requests, {secs:.1f} s; files recount the summary {rec}; one reply's dollars "
          f"altered (failing input): {rec_bad}")
    return [("(f)", statuses == ["done"] and fake.version == 4 and rec and not rec_bad)]


def main() -> None:
    t0 = time.time()
    BC.POLL_S = 0.002
    res = test_a() + test_b() + test_c() + test_d() + test_e() + test_f()
    failed = [k for k, ok in res if not ok]
    print(f"checks: {len(res)}, failed: {failed}; {time.time() - t0:.1f} s")
    assert not failed, f"FAILED {failed}; the runs' folders are kept: {[str(p) for p in FOLDERS]}"
    for p in FOLDERS:
        shutil.rmtree(p)
    print("BYTEGRAFT_DRYRUN_SWARM_OK")


if __name__ == "__main__":
    main()
