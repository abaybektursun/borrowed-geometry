"""BYTEGRAFT swarm runner: N language-model agents, each a tool loop through the API, acting on one shared wiring held by the `wire`
service. Each tool is one `swarm_*` request of SWARM.md's table (version 0.1), sent through the store as `bytegraft_wire_client.ask`
sends any request, and answered by the service one at a time. No torch, no models, no file of the study's documents: an agent's context
is built only from the swarm's texts (`bytegraft_swarm_texts/`: mission, goal, task), the tool descriptions below with the service's
`operations` text, the library entries in view and the recent record (SWARM.md, the wall).

    python -m infra.pg.bytegraft_swarm --store <requests store> --run <run prefix> --config <config.json>

The config: item_agents_per_task; verifier (true or false); verifier_territory (the name of the verifier's list among swarm_state's
territories); models and effort, each {"item": ..., "verifier": ...}; max_tokens (per reply); budget {"item": n, "verifier": n} (tool
calls per agent); dollar_stop (the run's, in list-price dollars); library_prefix; goal {donor_text, host_text, skill_text, donor_layers,
donor_heads, host_layers, host_heads}; api_wait_s and retry_base_s (`bytegraft_loop.Backend`'s retry rule); result_chars (a tool result
is cut to this many characters); work (a local folder for the backend's liveness file). Model names come from the config only and are
checked at start against the API's model list and the price table.

Agents: per task (sorted), the first item_agents_per_task territories of that task (sorted by name) get one item agent each, named item1,
item2, ... in that order; then one verifier, named verifier, on the verifier's territory. The runner puts `agent`, `library` and, for
swarm_items, swarm_try, swarm_propose, swarm_run and swarm_look, `territory` into every request body; an agent never names them. The
body's `kind` is the request kind (the store's form), so the library entry's kind of swarm_learn and swarm_library is `entry_kind`. A
response is the table's out object at its top level (per-change lists under `results`, items under `items`, library entries under
`entries`, each entry with `id` and `use`), with `error` when the request failed. Each tool result is the response with its request id
first ({"request": id, ...}), so an agent can cite it as evidence.

Stops: an agent stops after its budget of tool calls, after two replies in a row with no tool call (it said it is done), after
DISCARD_LIMIT discarded replies in a row (refusal or output limit), or when its API call fails after the loop's retry rule (status
"failed", with the traceback in its record; the others go on). The run stops every agent before its next API call once the dollars of
all replies reach dollar_stop (replies already in flight finish: the overshoot is at most one reply per agent), or once STATUS appears
under the run prefix. The process exits 1 when an agent failed.

Records, under <run prefix>/swarm/: agents/<agent>.jsonl, one row per event as it happens (start with the system text and tools;
request, the context's own requests; message, each user message as it enters the history; reply, each API reply with its usage, dollars
and running totals; intent and result, each tool call and its response; stop); runner.jsonl, the runner's own requests; summary.json, per
agent its calls, dollars, proposals accepted and refused, library entries written and their use, and the run's totals.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path

from infra.pg import bytegraft_select_client as SC
from infra.pg import bytegraft_wire_client as WC
from infra.pg.bytegraft_kernel import cut
from infra.pg.bytegraft_loop import AnthropicBackend
from infra.pg.bytegraft_scorer import prices, row_dollars, utc_now

TEXTS = Path(__file__).resolve().parent / "bytegraft_swarm_texts"
DISCARD_LIMIT = 3
TERRITORY_KINDS = ("swarm_items", "swarm_try", "swarm_propose", "swarm_run", "swarm_look")
CHANGE = {"type": "object", "additionalProperties": False, "required": ["add", "remove"],
          "properties": {"add": {"type": "array", "items": {"type": "object"}, "description": "parts to add, in the forms the goal text lists"},
                         "remove": {"type": "array", "items": {"type": "integer"}, "description": "indices into the shared wiring of parts to remove"}}}
HEADS = {"type": "array", "maxItems": 8, "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
         "description": "[layer, head] pairs"}


def tool(name: str, description: str, properties: dict, required: list) -> dict:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties, "required": required, "additionalProperties": False}}


TOOLS = [
    tool("swarm_state", "Read the shared state: the wiring and its version number, the guard count (right guard items of all guard items), "
         "every territory's task and right count, the last 30 notes, and the last 20 accepted and 20 refused changes with their reasons "
         "and counts.", {}, []),
    tool("swarm_items", "Read up to 8 items of your territory: per item its id, the last line of its prompt, the gold answer, what the host "
         "alone writes, and what the host writes under the current wiring.",
         {"n": {"type": "integer", "minimum": 1, "maximum": 8}, "which": {"type": "string", "enum": ["wrong", "right", "all"]}}, ["n", "which"]),
    tool("swarm_try", "Score up to 64 changes on the items of your territory, each against the current wiring, without changing the wiring: "
         "per change your right count before and after, the ids of the items that turn right and of those that turn wrong, and seq (the "
         "mean log-probability of the gold answers), or an error. The guard items are not read.",
         {"changes": {"type": "array", "maxItems": 64, "items": CHANGE}}, ["changes"]),
    tool("swarm_propose", "Propose one change to the shared wiring. It is accepted only if your own right count rises by at least 1 and the "
         "guard count does not fall. The answer gives whether it was accepted, the new version, and your and the guard's counts before "
         "and after, or why it was refused. reason: one sentence, the cause the change answers. uses: the ids of the library entries the "
         "change builds on.",
         {"change": CHANGE, "reason": {"type": "string"}, "uses": {"type": "array", "items": {"type": "string"}}}, ["change", "reason", "uses"]),
    tool("swarm_note", "Leave a short note in the record for the other agents (at most 400 characters).",
         {"text": {"type": "string", "maxLength": 400}}, ["text"]),
    tool("swarm_learn", "Write an entry into the swarm's library. knowledge: a fact, with evidence, the id of the request whose result shows "
         "it (refused without one). skill: a short procedure in words another agent can follow, naming the entry it was learned from. "
         "algorithm: a named recipe built from the tools, with its parameters in recipe, that any agent can run as one call. At most 600 "
         "characters of text. The answer gives the entry's id.",
         {"entry_kind": {"type": "string", "enum": ["knowledge", "skill", "algorithm"]}, "name": {"type": "string"},
          "text": {"type": "string", "maxLength": 600}, "evidence": {"type": "string"}, "recipe": {"type": "object"}}, ["entry_kind", "name", "text"]),
    tool("swarm_library", "Search the library: the entries in view with their id, kind, name, text, use by other agents and author. "
         "entry_kind all returns every kind; an empty query returns every entry in view.",
         {"entry_kind": {"type": "string", "enum": ["knowledge", "skill", "algorithm", "all"]}, "query": {"type": "string"}}, ["entry_kind", "query"]),
    tool("swarm_run", "Run a library algorithm on the items of your territory with the given parameters: the result is what swarm_try gives "
         "for the changes the recipe keeps.",
         {"algorithm": {"type": "string", "description": "the entry's id"}, "parameters": {"type": "object"}}, ["algorithm", "parameters"]),
    tool("swarm_look", "For up to 4 items of your territory, at each deciding row: for each named head the row it attends to most, that row's "
         "token, the weight, and the next gold token.",
         {"items": {"type": "array", "maxItems": 4, "items": {"type": "string"}}, "donor_heads": HEADS, "host_heads": HEADS},
         ["items", "donor_heads", "host_heads"]),
]
KINDS = tuple(t["name"] for t in TOOLS)


def text(name: str) -> str:
    return (TEXTS / f"{name}.md").read_text(encoding="utf-8").strip()


def fill(template: str, values: dict) -> str:
    """The template with every {field} replaced in one pass (a value holding braces is not read again); the fields named in the template
    must be exactly the keys given."""
    field = re.compile(r"\{([a-z_]+)\}")
    assert set(field.findall(template)) == set(values), f"template fields {sorted(set(field.findall(template)))} against values {sorted(values)}"
    return field.sub(lambda m: str(values[m.group(1)]), template)


def check_models(cfg: dict, listed: set, table: dict) -> None:
    """Every role's model is in the API's model list and has a price row, before any request."""
    for role in ("item", "verifier") if cfg["verifier"] else ("item",):
        m = cfg["models"][role]
        assert m in listed, f"{role}: model {m!r} is not in the API's model list"
        assert m in table, f"{role}: model {m!r} has no row in analyze.py PRICES, so its replies cannot be priced"


def assign(territories: dict, per_task: int, verifier: str, with_verifier: bool) -> list:
    """[(agent, role, territory)]: per task (sorted), the first `per_task` territories of that task by name, one item agent each (the
    verifier's territory is never an item agent's); then, `with_verifier`, the verifier on its territory."""
    by_task = {}
    for name in sorted(territories):
        if name != verifier:
            by_task.setdefault(territories[name]["task"], []).append(name)
    out = []
    for task in sorted(by_task):
        assert len(by_task[task]) >= per_task, f"task {task}: {len(by_task[task])} territories, {per_task} item agents asked"
        out += [(f"item{len(out) + 1}", "item", t) for t in by_task[task][:per_task]]
    if with_verifier:
        assert verifier in territories, f"the verifier's territory {verifier!r} is not among the service's territories"
        out.append(("verifier", "verifier", verifier))
    return out


class SwarmAnthropic(AnthropicBackend):
    """`bytegraft_loop.AnthropicBackend` (its request form, retry rule, spend stops and usage rows) with the swarm's tools and a system text."""

    def __init__(self, cfg: dict, system: str, client=None):
        super().__init__({**cfg, "attribution_offered": False}, client)
        self.tools, self.system = TOOLS, system

    def request(self, messages: list) -> dict:
        return {**super().request(messages), "system": self.system}


class Agent:
    def __init__(self, swarm, name: str, role: str, territory: str, number: int):
        self.swarm, self.name, self.role, self.territory, self.number = swarm, name, role, territory, number
        self.budget = swarm.cfg["budget"][role]
        self.model = swarm.cfg["models"][role]
        self.rows, self.messages, self.system, self.backend = [], [], None, None
        self.status, self.calls, self.turns, self.dollars, self.idle, self.discarded = None, 0, 0, 0.0, False, 0
        self.tokens = {k: 0 for k in ("prompt_tokens", "completion_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        self.accepted, self.refused, self.written = 0, 0, []

    def rec(self, row: dict) -> None:
        self.rows.append({"utc": utc_now(), **row})
        self.swarm.run_store.put(f"swarm/agents/{self.name}.jsonl", "".join(json.dumps(r) + "\n" for r in self.rows).encode())

    def send(self, kind: str, args: dict) -> tuple:
        body = {**args, "kind": kind, "agent": self.name, "library": self.swarm.cfg["library_prefix"]}
        if kind in TERRITORY_KINDS:
            body["territory"] = self.territory
        return self.swarm.send(self.name, body)

    def open(self) -> None:
        """The context: system text (mission, goal, task), the tools, and a first message with the record and the library in view, from
        this agent's own swarm_state and swarm_library requests."""
        c, n_agents = self.swarm.cfg, len(self.swarm.agents)
        sid, state = self.send("swarm_state", {})
        lid, lib = self.send("swarm_library", {"entry_kind": "all", "query": ""})
        self.rec({"event": "request", "kind": "swarm_state", "request": sid, "response": state})
        self.rec({"event": "request", "kind": "swarm_library", "request": lid, "response": lib})
        assert isinstance(state["operations"], str), "swarm_state's operations is a text"
        g, guard = c["goal"], state["guard"]
        goal = fill(text("goal"), {**{k: g[k] for k in ("donor_text", "host_text", "skill_text", "donor_layers", "donor_heads", "host_layers",
                                                         "host_heads")},
                                   "guard_alone": guard["alone"], "guard_items": guard["items"], "guard_now": guard["right"],
                                   "operations": state["operations"]})
        common = {"budget": self.budget, "agent": self.number, "n_agents": n_agents}
        if self.role == "item":
            t = state["territories"][self.territory]
            task = fill(text("task_item"), {**common, "n_items": t["items"], "task": t["task"], "right_now": t["right"]})
        else:
            task = fill(text("task_verifier"), common)
        self.system = "\n\n".join([text("mission"), goal, task])
        record = {k: v for k, v in state.items() if k != "operations"}
        first = (f"The record now (swarm_state, request {sid}):\n{json.dumps(record, indent=1)}\n\n"
                 f"The library entries in view (swarm_library, request {lid}):\n{json.dumps(lib, indent=1)}")
        self.rec({"event": "start", "role": self.role, "territory": self.territory, "model": self.model, "budget": self.budget,
                  "system": self.system, "tools": TOOLS})
        self.backend = self.swarm.backend_for(self)
        self.say(first)

    def say(self, content) -> None:
        self.messages.append({"role": "user", "content": content})
        self.rec({"event": "message", "role": "user", "content": content})

    def stop(self, reason: str) -> None:
        self.status = reason
        self.rec({"event": "stop", "reason": reason, "calls": self.calls, "turns": self.turns, "dollars": self.dollars})

    def step(self) -> None:
        """One API reply and its tool call, or a stop."""
        if self.backend is None:
            self.open()
        why = self.swarm.halted()
        if why:
            self.stop(why)
            return
        self.turns += 1
        reply = self.backend.create(f"{self.name}-t{self.turns}", self.messages)
        u = reply["usage"]
        d = row_dollars(u, self.swarm.table)
        self.dollars += d
        for k in self.tokens:
            self.tokens[k] += u[k]
        self.rec({"event": "reply", "turn": self.turns, "stop_reason": reply["stop_reason"], "content": reply["content"], "usage": u,
                  "dollars": d, "agent_dollars": self.dollars, "run_dollars": self.swarm.charge(d)})
        if reply["stop_reason"] in ("refusal", "max_tokens"):
            self.discarded += 1
            if self.discarded >= DISCARD_LIMIT:
                self.stop("discarded")
                return
            self.say(f"[Your last reply was discarded (stop reason {reply['stop_reason']}), so no tool ran. Send a shorter reply.]")
            return
        assert reply["stop_reason"] in ("tool_use", "end_turn"), reply["stop_reason"]
        self.discarded = 0
        if reply["content"]:
            self.messages.append({"role": "assistant", "content": reply["content"]})
        calls = [b for b in reply["content"] if b["type"] == "tool_use"]
        if not calls:
            if self.idle:
                self.stop("done")
                return
            self.idle = True
            self.say("[No tool was called. A second reply with no tool call ends your work.]")
            return
        self.idle = False
        results = [self.tool(b) for b in calls]
        left = self.budget - self.calls
        self.say(results + [{"type": "text", "text": f"[{left} tool calls left]"}])
        if left <= 0:
            self.stop("budget")

    def tool(self, block: dict) -> dict:
        self.calls += 1
        seq, name, args = self.calls, block["name"], block["input"]
        self.rec({"event": "intent", "seq": seq, "tool": name, "input": args})
        if name not in KINDS:
            resp, rid = {"error": f"no tool {name}"}, None
        else:
            t0 = time.monotonic()
            rid, resp = self.send(name, args)
            self.rec({"event": "result", "seq": seq, "tool": name, "request": rid, "seconds": round(time.monotonic() - t0, 3), "response": resp})
        if name == "swarm_propose" and "error" not in resp:
            self.accepted += bool(resp["accepted"])
            self.refused += not resp["accepted"]
        if name == "swarm_learn" and resp.get("ok"):
            self.written.append(resp["id"])
        return {"type": "tool_result", "tool_use_id": block["id"], "is_error": "error" in resp,
                "content": cut(json.dumps({"request": rid, **resp}), self.swarm.cfg["result_chars"])}

    def fail(self, e: BaseException) -> None:
        """A failed API call (after the retry rule) or request: this agent stops, loudly; the others go on."""
        self.swarm.halted()                                 # STATUS, if it is there, stops the run
        reason = "service_status" if self.swarm.service_stopped() else "failed"
        self.rec({"event": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        self.stop(reason)
        print(f"[swarm] agent {self.name} stopped ({reason}): {type(e).__name__}: {e}", file=sys.stderr, flush=True)

    def summary(self) -> dict:
        return {"role": self.role, "territory": self.territory, "model": self.model, "status": self.status, "tool_calls": self.calls,
                "api_calls": self.turns, "tokens": self.tokens, "dollars": self.dollars, "proposals": {"accepted": self.accepted, "refused": self.refused},
                "library_written": self.written}


class Swarm:
    """The run: `send(requester, body)` -> (request id, response) reaches the service; `run_store` is the run prefix (records, STATUS);
    `backend_for(agent)` gives an agent's backend once its system text is built; `listed` is the API's model list."""

    def __init__(self, cfg: dict, send, run_store, backend_for, listed: set):
        self.cfg, self.run_store, self.backend_for = cfg, run_store, backend_for
        self.table = prices()
        check_models(cfg, listed, self.table)
        self._send, self.lock, self.dollars, self.stop_reason, self.rows = send, threading.Lock(), 0.0, None, []
        self.agents, self.t0 = [], utc_now()

    def send(self, requester: str, body: dict) -> tuple:
        rid, resp = self._send(requester, body)
        assert isinstance(resp, dict), resp
        return rid, resp

    def runner_request(self, kind: str, args: dict) -> dict:
        rid, resp = self.send("runner", {**args, "kind": kind, "agent": "runner", "library": self.cfg["library_prefix"]})
        self.rows.append({"utc": utc_now(), "kind": kind, "request": rid, "response": resp})
        self.run_store.put("swarm/runner.jsonl", "".join(json.dumps(r) + "\n" for r in self.rows).encode())
        return resp

    def start(self) -> None:
        state = self.runner_request("swarm_state", {})
        plan = assign(state["territories"], self.cfg["item_agents_per_task"], self.cfg["verifier_territory"], self.cfg["verifier"])
        self.agents = [Agent(self, name, role, t, k + 1) for k, (name, role, t) in enumerate(plan)]

    def charge(self, d: float) -> float:
        with self.lock:
            self.dollars += d
            if self.dollars >= self.cfg["dollar_stop"] and self.stop_reason is None:
                self.stop_reason = "dollar_stop"
            return self.dollars

    def service_stopped(self) -> bool:
        return any(n == "STATUS" for _, n in self.run_store.list(""))

    def halted(self):
        """Why every agent stops before its next API call, or None."""
        if self.stop_reason is None and self.service_stopped():
            with self.lock:
                self.stop_reason = self.stop_reason or "service_status"
        return self.stop_reason

    def drive(self, agent: Agent, steps: int = None) -> None:
        """Steps `agent` until it stops (or `steps` times); an exception stops it alone, recorded."""
        k = 0
        while agent.status is None and (steps is None or k < steps):
            k += 1
            try:
                agent.step()
            except Exception as e:      # noqa: BLE001     recorded in the agent's file and summary, printed, and the exit code is 1
                agent.fail(e)

    def run(self, schedule: str = "threads") -> dict:
        """"threads": every agent in its own thread at once; "rounds": one step of each agent in turn, in order (deterministic, for tests)."""
        self.start()
        if schedule == "threads":
            ts = [threading.Thread(target=self.drive, args=(a,), name=a.name) for a in self.agents]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        else:
            assert schedule == "rounds", schedule
            while any(a.status is None for a in self.agents):
                for a in self.agents:
                    self.drive(a, 1)
        return self.finish()

    def finish(self) -> dict:
        s = {"started": self.t0, "ended": utc_now(), "stop_reason": self.stop_reason or "every agent stopped", "dollars": self.dollars,
             "dollar_stop": self.cfg["dollar_stop"], "library_prefix": self.cfg["library_prefix"], "config": self.cfg,
             "agents": {a.name: a.summary() for a in self.agents}, "library_use": None}
        self.run_store.put("swarm/summary.json", json.dumps(s, indent=1).encode())
        if not self.service_stopped():                  # the use of the entries written, as the service counts it (by other agents)
            lib = self.runner_request("swarm_library", {"entry_kind": "all", "query": ""})
            use = {e["id"]: e["use"] for e in lib["entries"]}
            s["library_use"] = {i: use.get(i, "not in view") for a in self.agents for i in a.written}
            for a in self.agents:
                s["agents"][a.name]["library_use"] = {i: s["library_use"][i] for i in a.written}
            self.run_store.put("swarm/summary.json", json.dumps(s, indent=1).encode())
        return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--store", "--run", "--config"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    store, run = SC.store_of(a.store), SC.store_of(a.run)
    Path(cfg["work"]).mkdir(parents=True, exist_ok=True)
    import anthropic
    client = anthropic.Anthropic(max_retries=0, timeout=anthropic.Timeout(1800.0, connect=30.0))     # key from ANTHROPIC_API_KEY
    listed = {m.id for m in client.models.list()}

    def backend_for(agent):
        return SwarmAnthropic({"model": agent.model, "effort": cfg["effort"][agent.role], "max_tokens": cfg["max_tokens"],
                               "api_wait_s": cfg["api_wait_s"], "retry_base_s": cfg["retry_base_s"], "out": cfg["work"]}, agent.system, client)
    swarm = Swarm(cfg, lambda who, body: WC.ask(store, run, who, body), run, backend_for, listed)
    s = swarm.run("threads")
    print(json.dumps({k: s[k] for k in ("stop_reason", "dollars")} | {n: (v["status"], v["tool_calls"], round(v["dollars"], 3))
                                                                       for n, v in s["agents"].items()}), flush=True)
    sys.exit(1 if any(v["status"] == "failed" for v in s["agents"].values()) else 0)


if __name__ == "__main__":
    main()
