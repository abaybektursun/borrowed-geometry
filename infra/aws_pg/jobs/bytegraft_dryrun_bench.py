"""BYTEGRAFT `bench_1` dry run: the instrument server (`bytegraft_bench`), its client (`infra/pg/bytegraft_bench_client.py`) and the first
question script (`studies/bytegraft/bench/q_pointer1_repro.py`) on pointer_1's fakes. No weights, no GPU, no network.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_bench --out <dir>

The fakes are `bytegraft_dryrun_core`'s `PointerBolmo` and `PointerToken` (pointer_1's: Bolmo's `generate` contract with cached body calls,
rows from byte spans, a body layer that moves the "which word" pointer from the operand's rows into the last prompt row) with three
additions: a plain forward on the patch fake that computes what its `generate` computes (for `readout`, `_decide`), connector_1's
`ConnEncoder` as its local encoder (the state at byte t is a fixed code of its id), and `config.hidden_size`. Every gate of the server has
a registered input that makes it fail. Prints BYTEGRAFT_DRYRUN_BENCH_OK and the count of checks.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY

from infra.aws_pg.jobs import bytegraft_bench as B
from infra.aws_pg.jobs import bytegraft_connector_o as CO
from infra.aws_pg.jobs import bytegraft_pointer as P
from infra.aws_pg.jobs.bytegraft_dryrun_core import (COUNT, P_H, P_U, ConnEncoder, I, M, PointerBolmo, PointerToken, PointerTokenTok, Z,
                                                     check, fake_core, p_answer, p_embed, p_ends, p_layout, p_noise)
from infra.pg import bytegraft_bench_client as C

REPO = pathlib.Path(__file__).resolve().parents[3]
HERE = "infra.aws_pg.jobs.bytegraft_dryrun_bench"


# ------------------------------------------------------------------------------------------------ the fakes
class BenchBolmo(PointerBolmo):
    """pointer_1's patch fake with a plain forward: rows from the parse it is given (`p_embed` on prompt patches, `p_noise` on answer
    patches), the body run once on every row (hooks see one call), the answer `p_answer` reads from the prompt rows, and at row t >= C-1
    the class its `generate` writes at answer byte t - C + 1 (the boundary form before a space); row C-2 prefers the last prompt byte's
    boundary form, as its forced step does. `jitter`: pointer_1's (a new offset in every `generate`, carried by BOS and the operand's rows).
    `fjitter`: a new offset in every plain forward only. `fshift`: the plain forward writes the answer in capitals, so teacher forcing
    disagrees with `generate`. Built from a fixed seed, so two copies have one state root."""

    def __init__(self, jitter: bool = False, fjitter: bool = False, fshift: bool = False):
        torch.manual_seed(5)
        super().__init__(torch.eye(P_H), jitter=jitter)
        self.model.local_encoder = ConnEncoder(False)
        self.config, self.fjitter, self.fshift = SimpleNamespace(hidden_size=P_H), fjitter, fshift

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        assert boundary_mask is not None and input_ids.shape[0] == 1, "the readout passes its parse, batch 1"
        self.model.local_encoder(input_ids, true_boundary_mask=boundary_mask)       # once per forward, through __call__, as Bolmo's (:1050)
        ids, z = input_ids[0].tolist(), boundary_mask[0].tolist()
        full = bytes(i - Z.OFFSET for i in ids[1:])
        n = full.rindex(b'Answer: "') + len(b'Answer: "')                            # prompt bytes; C = n + 1
        text, ends = full[:n].decode("latin-1"), [t for t, b in enumerate(z) if b]
        spans = [(0, 0)] + list(zip(ends, ends[1:]))
        jit = 0.1 + 0.1 * float(torch.rand(1)) if self.fjitter else 0.0
        lay = p_layout(text)
        h = (torch.stack([p_embed(text, a, b, lay, False, jit) if b <= n else p_noise(full[a:b]) for a, b in spans]) @ self.q.T).unsqueeze(0)
        for layer in self.model.layers:
            layer.cache = None
            h = layer(h)
        k = sum(b <= n for _, b in spans)
        answer = p_answer(text, spans[:k], h[0, :k], self.q, *self.moses)
        out = ((answer.upper() if self.fshift else answer) + ' "').encode() + b"x" * 64
        logits = torch.full((len(ids), Z.VOCAB), -20.0)
        logits[n - 1, ids[n]], logits[n - 1, ids[n] + Z.BOUNDARY] = 5.0, 10.0
        for t in range(n, len(ids)):
            logits[t, out[t - n] + Z.OFFSET + (Z.BOUNDARY if out[t - n + 1] == ord(" ") else 0)] = 20.0
        return SimpleNamespace(logits=logits[None])


class BenchToken(PointerToken):
    """pointer_1's token fake with OLMo's `model.embed_tokens` (called with the ids each step feeds, which connector_O's `TokenLetterWrite`
    records), a plain forward (rows as its `generate` builds them, the body once, at row t >= C-1 the token its `generate` writes at gold
    token t - C + 1; connector_O's `o_logits` reads it) and `config.hidden_size`. `body_off` moves one body entry, so S's body no longer
    equals O's; `fjitter` and `fshift` as on the patch fake."""

    def __init__(self, body_off: bool = False, fjitter: bool = False, fshift: bool = False):
        super().__init__(torch.eye(P_H))
        torch.manual_seed(9)
        self.V = max(self.tok.vocab.values()) + 1
        self.model.embed_tokens = torch.nn.Embedding(self.V, 1)
        self.config, self.fjitter, self.fshift = SimpleNamespace(hidden_size=P_H), fjitter, fshift
        if body_off:
            with torch.no_grad():
                self.model.layers[0].w[0, 0] += 1e-3

    def spans(self, ids: list) -> tuple:
        parts = [self.tok.bytes_of[i] for i in ids[1:]]
        ends = [int(e) for e in np.cumsum([len(q) for q in parts])]
        return b"".join(parts), [(0, 0)] + list(zip([0] + ends[:-1], ends))

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        ids = input_ids[0].tolist()
        self.model.embed_tokens(input_ids)
        full, spans = self.spans(ids)
        n = full.rindex(b'Answer: "') + len(b'Answer: "')
        C = sum(b <= n for _, b in spans)
        text, lay = full[:n].decode("latin-1"), p_layout(full[:n].decode("latin-1"))
        jit = 0.1 + 0.1 * float(torch.rand(1)) if self.fjitter else 0.0
        for layer in self.model.layers:
            layer.cache = None
        h = self.body(torch.stack([p_embed(text, a, b, lay, self.direct, jit) if b <= n else p_noise(full[a:b]) for a, b in spans]))
        answer = p_answer(text, spans[:C], h[:C], self.q, *self.moses)
        new = self.tok.encode((answer.upper() if self.fshift else answer) + ' "' + "x" * 64)
        logits = torch.full((1, len(ids), self.V), -20.0)
        for t in range(C - 1, len(ids)):
            logits[0, t, new[t - C + 1]] = 20.0
        return SimpleNamespace(logits=logits)

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        """`PointerToken.generate` with `embed_tokens` called on the prompt and then on each new token, as HF's loop feeds them."""
        ids = x[0].tolist()
        assert ids[0] == self.tok.bos_token_id and do_sample is False
        self.model.embed_tokens(x)
        full, spans = self.spans(ids)
        text = full.decode("latin-1")
        for layer in self.model.layers:
            layer.cache = torch.zeros(1, 0, P_H)
        lay = p_layout(text)
        final = self.body(torch.stack([p_embed(text, a, b, lay, self.direct) for a, b in spans]))
        new = self.tok.encode(p_answer(text, spans, final, self.q, *self.moses) + ' "' + "x" * 64)
        for step in range(max_new_tokens):
            ids.append(new[step])
            self.model.embed_tokens(torch.tensor([[new[step]]]))
            self.body(p_noise(self.tok.bytes_of[new[step]]).unsqueeze(0))
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        return torch.tensor([ids])


def bench_core(s_jitter: bool = False, f_fjitter: bool = False, body_off: bool = False, f_fshift: bool = False, o_fjitter: bool = False,
               o_fshift: bool = False):
    def load(key: str, device: str = "cpu", dtype=torch.float32):
        if key == "token_1b":
            return BenchToken(body_off, o_fjitter, o_fshift).to(device)
        return BenchBolmo(jitter=s_jitter and key == "stage1_1b", fjitter=f_fjitter and key == "final_1b", fshift=f_fshift and key == "final_1b").to(device)
    return fake_core(load)


def bench_core_jitter():
    return bench_core(s_jitter=True)


def bench_core_fjitter():
    return bench_core(f_fjitter=True)


def bench_core_body():
    return bench_core(body_off=True)


def bench_core_fshift():
    return bench_core(f_fshift=True)


def bench_core_ofjitter():
    return bench_core(o_fjitter=True)


def bench_core_ofshift():
    return bench_core(o_fshift=True)


# ------------------------------------------------------------------------------------------------ helpers
def fails(name: str, fn, text: str):
    """fn raises an AssertionError or ValueError whose message holds `text` (the gate that fired is the one named)."""
    try:
        fn()
    except (AssertionError, ValueError) as e:
        check(name, text in str(e), f"{type(e).__name__}: {e}")
        return
    raise AssertionError(f"FAILED {name}: nothing raised")


def setup(tmp: pathlib.Path) -> SimpleNamespace:
    """P0 (an empty patch in a commit folder, with S's root recorded), stored decodes of the fakes on the word-task smoke items, and
    pointer_1's own job run on the same fakes (its runs.jsonl and pairs.json)."""
    core = bench_core()
    run = tmp / "p0run" / "out"
    M.Patch().write(run / "commits" / "1")
    s_root = M.state_root(M.state_of(core.models.load("stage1_1b")))
    (run / "commits.jsonl").write_text(json.dumps({"event": "result", "n": 1, "state_root": s_root}) + "\n")
    dev = [x for x in I.load_smoke(25) if x["task"] in P.TASKS]
    known = {}
    for x, key in (("F", "final_1b"), ("S", "stage1_1b"), ("S+P0", "stage1_1b"), ("O", "token_1b")):
        m = core.models.load(key)
        rows = []
        for it in dev:
            r = Z.token_decode(m, m.tok, it) if key == "token_1b" else Z.decode(m, m.model.tokenizer, it)
            rows.append({"id": it["id"], "prompt": it["context"].encode(), "gold": it["gold"].encode(), "generated": r["generated"],
                         "correct": r["correct"], "gold_prob": list(r["gold_prob"])})
        known[x] = tmp / f"stored_{x}.parquet"
        pd.DataFrame(rows).to_parquet(known[x])
    I.write_set(tmp / "pointer_dev.jsonl", I.load_smoke(25))
    pout = tmp / "pointer_out"
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_pointer", "--core", f"{HERE}:bench_core", "--dev", str(tmp / "pointer_dev.jsonl"),
           "--p0", str(run / "commits" / "1"), "--out", str(pout), "--work", str(tmp / "pointer_work"), "--sentences", "6", "--points", "input,9",
           "--n1", "2", "--n2", "1", "--n3", "1", "--n-align", "1", "--ks", "1", "--k-between", "1", "--min-pairs", "2"]
    res = subprocess.run(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True)
    check("[bench] pointer_1's job runs on the bench fakes and writes runs.jsonl and pairs.json", res.returncode == 0 and (pout / "runs.jsonl").exists(),
          res.stderr[-2000:])
    return SimpleNamespace(p0=str(run / "commits" / "1"), commits=run / "commits.jsonl", s_root=s_root, known={x: str(p) for x, p in known.items()},
                           pointer=str(pout), dev=dev)


def server_args(tmp: pathlib.Path, inp: SimpleNamespace, name: str, core: str = "bench_core", **kw) -> SimpleNamespace:
    a = SimpleNamespace(out=str(tmp / name / "out"), work=str(tmp / name / "work"), core=f"{HERE}:{core}", root=str(tmp / name / "store"),
                        p0=inp.p0, known=[f"{x}={p}" for x, p in inp.known.items()], pointer=inp.pointer, idle_s=600.0, poll_s=0.05,
                        n_stored=4, n_identity=2, n_swaps=4, n_deciding=2, results=str(tmp / name / "results"))
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def started(a) -> B.Bench:
    bench = B.start(a)
    B.known_all(bench, a)
    return bench


def metrics(a) -> dict:
    return json.loads((pathlib.Path(a.out) / "metrics.json").read_text())


# ------------------------------------------------------------------------------------------------ tests
def test_transport(tmp: pathlib.Path):
    st = C.Folder(tmp / "store_t")
    st.put("in/b.json", b"[1]")
    time.sleep(0.01)
    st.put("in/a.json", b"[2]")
    st.put("in/a.npz", C.npz_bytes({"v": np.ones(3)}))
    check("[transport] the folder store lists requests oldest first, not by name, and leaves no temporary file",
          C.inbox(st) == ["b", "a"] and not list((tmp / "store_t" / "in").glob("*.part")), C.inbox(st))
    raw, npz = C.take_request(st, "a")
    check("[transport] a request comes with its npz; one without has none", raw == b"[2]" and npz is not None and C.take_request(st, "b")[1] is None)
    for bad in ("s3://pg-lineage-769063704696/results/bytegraft/other/x", "s3://other-bucket/results/bytegraft/bench/x"):
        fails(f"[transport] an S3 session outside results/bytegraft/bench/ is refused: {bad}", lambda bad=bad: C.Bucket(bad, None), "a session is a prefix")
    b = C.Bucket("s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1", "fuelos")
    check("[transport] the S3 store names the profile and the region on every call", b.cli == ["aws", "--profile", "fuelos", "--region", "us-east-1"]
          and C.Bucket("s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1", None).cli == ["aws", "--region", "us-east-1"])

    # the client's checks of a result (review W1, C5) and its timeout (C1)
    st = C.Folder(tmp / "store_r")
    sent = [{"op": "spans", "model": "F", "prompt": "x"}]
    st.put("out/r1/result.json", json.dumps({"request_id": "r1", "request": sent, "error": None, "results": [{}], "arrays": {"0.15": [1, P_H]}}).encode())
    fails("[client] result.json listed, its declared npz absent: the client fails, never an empty dict (registered failing input, W1)",
          lambda: C.read_result(st, "r1", sent), "its npz holds {}")
    st.put("out/r1/result.npz", C.npz_bytes({"0.15": np.zeros((2, P_H), np.float32)}))
    fails("[client] an npz whose shapes differ from the declared ones fails", lambda: C.read_result(st, "r1", sent), "declares arrays")
    st.put("out/r1/result.npz", C.npz_bytes({"0.15": np.ones((1, P_H), np.float32)}))
    rec = C.read_result(st, "r1", sent)
    check("[client] the declared npz is read whole: names and shapes as declared, the server's list kept", rec["arrays"] == {"0.15": [1, P_H]}
          and rec["tensors"]["0.15"].shape == (1, P_H) and float(rec["tensors"]["0.15"].sum()) == P_H)
    fails("[client] a result that echoes another request fails (registered failing input, C5)",
          lambda: C.read_result(st, "r1", [{"op": "spans", "model": "O", "prompt": "x"}]), "does not echo")
    ids = [C.new_id() for _ in range(200)]
    check("[client] request ids are unique, carry a random suffix and sort before stop", len(set(ids)) == 200
          and all(re.fullmatch(r"r\d+_[0-9a-f]{8}", r) and C.NAME.match(r) for r in ids) and sorted(ids + ["stop"])[-1] == "stop")
    C.POLL_S = 0.05

    def ask_fails(store, exc, **kw):
        t0 = time.time()
        try:
            C.Client(store).ask(sent, **kw)
        except exc as e:
            return str(e), time.time() - t0
        raise AssertionError("ask returned")
    live = C.Folder(tmp / "store_live")
    live.put("heartbeat.jsonl", b"{}\n")
    msg, took = ask_fails(live, TimeoutError, timeout=0.3)
    check("[client] a live session with no answer waits; an explicit timeout ends the wait", "no result after 0.3 s" in msg and 0.3 <= took < 5, msg)
    stale = C.Folder(tmp / "store_stale")
    stale.put("heartbeat.jsonl", b"{}\n")
    os.utime(tmp / "store_stale" / "heartbeat.jsonl", (time.time() - 400, time.time() - 400))
    msg, took = ask_fails(stale, RuntimeError)
    check("[client] heartbeat.jsonl older than LIVE_S (300 s) and no out/alive: ask raises at once (registered failing input, C7)",
          "no life for 4" in msg and took < 5, msg)
    stale.put("out/alive", b"1\n")
    msg, took = ask_fails(stale, TimeoutError, timeout=0.3)
    check("[client] a fresh out/alive keeps the client waiting although heartbeat.jsonl is stale", "no result" in msg, msg)
    C.LIVE_S = 0.3
    msg, took = ask_fails(C.Folder(tmp / "store_none"), RuntimeError)
    check("[client] a session that never shows life: ask raises LIVE_S after it began (registered failing input)", "no life" in msg and 0.3 <= took < 5, msg)
    C.LIVE_S = 300.0


def test_known(tmp: pathlib.Path, inp: SimpleNamespace) -> B.Bench:
    a = server_args(tmp, inp, "main", n_stored=20, n_identity=8, n_swaps=8, n_deciding=8)
    bench = started(a)
    k = metrics(a)["known"]
    check("[known] (a) passes: five state roots, S + P0's the commit's, S's body equals O's, fp32", k["a"]["pass"] and len(k["a"]["state_roots"]) == 5
          and k["a"]["state_roots"]["S+P0"] == inp.s_root == k["a"]["commit_root"] and all(len(v) == 64 for v in k["a"]["state_roots"].values())
          and k["a"]["checks"]["S's body equals O's"] and k["a"]["body_tensors"] == 16, k["a"]["checks"])
    check("[known] (b) passes: 20 stored decodes per model reproduce byte for byte (S, S + P0, F, O)",
          k["b"]["pass"] and all(k["b"][x]["n"] == 20 and k["b"][x]["same_generated"] == 1.0 and not k["b"][x]["differ_generated"] for x in ("S", "S+P0", "F", "O")))
    check("[known] (c) passes: every prompt row but BOS written back at input, 9, 15 keeps 8 of 8 outputs in each of the five models",
          k["c"]["pass"] and all(k["c"][x]["stays"] == k["c"][x]["of"] == 8 and k["c"][x]["rows_written"] > 8 * 3 for x in B.MODELS))
    check("[known] (d) passes: 8 of pointer_1's stored F swaps at point 9 reproduce through the server's operations",
          k["d"]["pass"] and k["d"]["same"] == k["d"]["of"] == 8 and {s for _, s, _ in k["d"]["runs"]} == {"w1", "w2"}, k["d"])
    check("[known] (e) passes: the deciding row written back at all 17 points keeps the top and a log-odds change of exactly 0.0, repeat "
          "difference 0.0, 8 of 8 in each of the five models (Bolmo and O)",
          k["e"]["pass"] and all(k["e"][x]["kept"] == 8 and k["e"][x]["max_abs_change"] == 0.0 == k["e"][x]["repeat_max_abs_change"] for x in B.MODELS), k["e"])
    check("[known] (f) passes: readout's top byte and bits equal the plain decode on every compared position, no disagreement listed (Bolmo, "
          "connector_1's against); O's teacher-forced tokens equal token_decode's by id (connector_O's against)",
          k["f"]["pass"] and all(k["f"][x]["bytes"] == 1.0 == k["f"][x]["bits"] and k["f"][x]["bits_compared"] > 8 and k["f"][x]["mismatches"] == []
                                 for x in B.BOLMO) and all(k["f"][x]["agree"] == k["f"][x]["compared"] > 8 for x in ("O", "O+P0")), k["f"])
    check("[known] (g) passes: on the first pair where replace changes the text, add v - x and set_coord to v give replace's text and add 0 and "
          "set_coord to its own value give the plain text, in each of the five models", k["g"]["pass"]
          and all(k["g"][x]["pass"] and k["g"][x]["power"] and k["g"][x]["pair"] == [k["g"][x]["pairs_tried"][0][0], k["g"][x]["pairs_tried"][0][1]]
                  and len(k["g"][x]["pairs_tried"]) == 8 for x in B.MODELS), k["g"])
    near = {"kind": "byte", "at": 3, "margin": 0.4}
    v1 = B.f_verdict([(199, 200, 199, 200)], [near, {**near, "kind": "bit"}])
    v2 = B.f_verdict([(199, 200, 200, 200)], [{**near, "margin": 1.5}])
    v3 = B.f_verdict([(196, 200, 200, 200)], [{**near, "at": a} for a in range(4)])
    check("[known] (f)'s line on synthetic counts: 0.995 with near-ties passes; 0.995 with one disagreement of margin 1.5 fails (registered failing "
          "input); 0.98 with near-ties fails (registered failing input)", v1["pass"] and not v2["pass"] and v2["above_margin"] == 1 and not v3["pass"]
          and v3["bytes"] == 0.98, (v1["pass"], v2, v3["bytes"]))
    for rid in ("known_b", "known_c_write", "known_d_swap", "known_e_write", "known_f_read", "known_g"):
        rec = json.loads((pathlib.Path(a.root) / "out" / rid / "result.json").read_text())
        check(f"[known] start-up request {rid} is a result like any other, published to the store: commit, state roots, the request as "
              "received, seconds", rec["commit"] == os.environ["PG_GIT_SHA"] and rec["state_roots"] == k["a"]["state_roots"]
              and isinstance(rec["request"], list) and rec["seconds"] >= 0 and rec["error"] is None)
    check("[known] result folders live outside --out: --out holds metrics.json and no result (review W1)", (pathlib.Path(a.out) / "metrics.json").exists()
          and not any(p.is_dir() for p in pathlib.Path(a.out).iterdir()) and (pathlib.Path(a.results) / "known_b" / "result.json").exists())
    fails("[known] --results inside --out is refused (registered failing input, W1)", lambda: B.start(server_args(tmp, inp, "res_in_out",
          results=str(tmp / "res_in_out" / "out" / "results"))), "must lie outside --out")
    return bench


def test_operations(bench: B.Bench, inp: SimpleNamespace):
    lib = bench.lib
    pj = json.loads(pathlib.Path(inp.pointer, "pairs.json").read_text())
    prompts, pairs = pj["prompts"], {p["id"]: p for p in pj["pairs"]}
    runs = [json.loads(x) for x in pathlib.Path(inp.pointer, "runs.jsonl").read_text().splitlines()]
    pr = pairs[next(r["pair"] for r in runs if r["part"] == "part1" and r["host"] == "F" and r["site"] == "w1")]
    base, src = prompts[pr["base"]], prompts[pr["source"]]
    gb, gs = base["gold"].encode(), src["gold"].encode()
    L = max(len(gb), len(gs))

    def batch(ops, npz=None):
        arrays = {}
        with torch.no_grad():
            return bench.run_batch("t", ops, npz or {}, arrays), arrays

    def serve(rid, ops, tensors=None):
        rec = bench.serve(rid, json.dumps(ops).encode(), C.npz_bytes(tensors) if tensors else None)
        assert rec["error"] is None, rec["error"]
        return rec["results"]

    # spans
    (fs, os_), _ = batch([{"op": "spans", "model": "F", "prompt": base["context"]}, {"op": "spans", "model": "O", "prompt": base["context"]}])
    ends = p_ends(base["context"], True)
    toks = PointerTokenTok()
    ids = toks.encode(base["context"])
    e = [sum(len(toks.bytes_of[i]) for i in ids[:k + 1]) for k in range(len(ids))]
    check("[ops] spans: Bolmo's rows are its own parse (BOS, then each patch), O's its tokens; prompt_rows counts them",
          fs["spans"] == [[0, 0]] + [list(x) for x in zip([0] + ends[:-1], ends)] and fs["prompt_rows"] == len(fs["spans"])
          and os_["spans"] == [[0, 0]] + [list(x) for x in zip([0] + e[:-1], e)] and os_["prompt_rows"] == len(ids) + 1, (fs, os_))
    lb = fs["prompt_rows"] - 1
    ls = batch([{"op": "spans", "model": "F", "prompt": src["context"]}])[0][0]["prompt_rows"] - 1

    # decode
    (df, do), _ = batch([{"op": "decode", "model": x, "prompt": base["context"], "max_bytes": len(gb), "gold": base["gold"]} for x in ("F", "O")])
    check("[ops] decode with a gold: generated bytes, correct, first error; gold probabilities on Bolmo, none from O's token_decode",
          df["generated"].encode("latin-1") == gb and df["correct"] and df["first_error"] is None and len(df["gold_prob"]) == len(gb)
          and do["generated"].encode("latin-1")[:len(gb)] == gb and do["correct"] and do["gold_prob"] == [] and df["written"] == [], (df, do))
    fails("[ops] decode: max_bytes must be the gold's length", lambda: batch([{"op": "decode", "model": "F", "prompt": base["context"], "max_bytes": len(gb) + 1,
                                                                             "gold": base["gold"]}]), "not the gold's length")
    cap = serve("t_cap", [{"op": "decode", "model": "F", "prompt": src["context"], "max_bytes": L, "capture": {"points": ["9", "15"], "rows": [ls]}},
                          {"op": "decode", "model": "F", "prompt": base["context"], "max_bytes": L, "capture": {"points": ["15"], "rows": [lb]}}])
    arr = np.load(pathlib.Path(bench.results, "t_cap", "result.npz"))
    check("[ops] capture in decode: rows into the result's npz as <op>.<point>, [rows, H]; the source's pointer at its last row (layer 15) names w2",
          arr["0.15"].shape == (1, P_H) and arr["1.15"].shape == (1, P_H) and cap[0]["arrays"] == ["0.9", "0.15"]
          and abs(float(arr["0.15"][0, P_U]) - float(arr["1.15"][0, P_U])) > 1e-2)

    # replace, against pointer_1's own decode
    rep = serve("t_rep", [{"op": "decode", "model": "F", "prompt": base["context"], "max_bytes": L,
                           "edits": [{"kind": "replace", "point": "15", "rows": [lb], "vectors": {"result": "t_cap", "key": "0.15"}}]}])[0]
    m, _, tok = bench.handles["F"]
    row, ix = P.decode("bolmo", m, tok, base, max(gb, gs, key=len), bench.Z, lib, put={"15": {lb: (torch.tensor(arr["0.15"][0]), None)}})
    check("[ops] replace: the other prompt's last row at layer 15 makes the base edit w2 (follow); the server's decode equals pointer_1's "
          "`decode` with the same put, byte for byte and row for row", P.outcome(rep["generated"].encode("latin-1"), gb, gs) == "follow"
          and rep["generated"].encode("latin-1") == row["generated"] and {tuple(w) for w in rep["written"]} == ix.applied == {("15", lb)}, rep)

    # add and set_coord
    d = arr["0.15"] - arr["1.15"]
    res, _ = batch([{"op": "decode", "model": "F", "prompt": base["context"], "max_bytes": L, "edits": [{"kind": "add", "point": "15", "rows": [lb], "vectors": {"npz": k}}]}
                    for k in ("d", "z")], {"d": d, "z": np.zeros_like(d)})
    check("[ops] add: the difference added at the last row follows, a zero vector stays",
          [P.outcome(r["generated"].encode("latin-1"), gb, gs) for r in res] == ["follow", "stay"], [r["generated"] for r in res])
    u = np.eye(P_H, dtype=np.float32)[P_U]
    res, _ = batch([{"op": "decode", "model": "F", "prompt": base["context"], "max_bytes": L,
                     "edits": [{"kind": "set_coord", "point": "15", "rows": [lb], "u": {"npz": "u"}, "t": float(t)}]}
                    for t in (arr["0.15"][0, P_U], arr["1.15"][0, P_U])], {"u": u})
    check("[ops] set_coord: the pointer coordinate set to the other prompt's value follows, to its own value stays",
          [P.outcome(r["generated"].encode("latin-1"), gb, gs) for r in res] == ["follow", "stay"], [r["generated"] for r in res])

    # readout
    item = B.Bench.item("direct", base["context"], base["gold"])
    x, mask, logits = lib._decide(m, item, 1)
    C_ = x.shape[1] - 1
    (r1,), ar = batch([{"op": "readout", "model": "F", "prompt": base["context"], "gold": base["gold"], "j": 1,
                        "capture": {"points": ["15"], "rows": [lb], "encoder": [0, 5]}}])
    check("[ops] readout: the folded log-odds, top byte and bits are the library's `_decide` read directly; the deciding row is the last row",
          r1["logodds"] == lib._gold_logodds(logits[-1], gb[1] + Z.OFFSET) and r1["top"] == lib._first_byte(logits[-1]) and r1["top"]["id"] == gb[1] + Z.OFFSET
          and r1["bits"] == [bool(b) for b in mask[0, C_ - 1:].tolist()] and r1["deciding_row"] == r1["rows"] - 1 == lb and r1["parse_flips"] == [], r1)
    check("[ops] readout capture: the deciding row of the teacher-forced forward equals the row decode computed at that patch (layer 15)",
          np.abs(ar["0.15"] - arr["1.15"]).max() < 1e-6)
    table = m.model.local_encoder.table
    check("[ops] readout capture of the encoder: per-byte states at text bytes 0 and 5 are the fake encoder's codes of those bytes",
          np.allclose(ar["0.encoder"][:, 32:], table[[x[0, 1].item(), x[0, 6].item()]].numpy()) and not ar["0.encoder"][:, :32].any())
    (rz,), _ = batch([{"op": "readout", "model": "F", "prompt": base["context"], "gold": base["gold"], "j": 1,
                       "edits": [{"kind": "replace", "point": "15", "rows": [r1["deciding_row"]], "vectors": {"npz": "z"}}]}], {"z": np.zeros((1, P_H), np.float32)})
    check("[ops] readout edit at the deciding row: a zero row at layer 15 removes the pointer, the top byte becomes the fake's no-answer byte",
          rz["top"]["byte"] == "x" and rz["logodds"] < r1["logodds"] and rz["written"] == [["15", r1["deciding_row"]]], rz)
    jd = next(i for i, (p, q) in enumerate(zip(gb, gs)) if p != q)
    (rd, ra), _ = batch([{"op": "readout", "model": "F", "prompt": base["context"], "gold": base["gold"], "j": jd,
                          "edits": [{"kind": "replace", "point": "15", "rows": [lb], "vectors": {"npz": "s"}}]},
                         {"op": "readout", "model": "F", "prompt": base["context"], "gold": base["gold"], "j": len(gb) - 1,
                          "edits": [{"kind": "add", "point": "9", "rows": [0, lb + 1], "vectors": {"npz": "z2"}}]}],
                        {"s": arr["0.15"], "z2": np.zeros((2, P_H), np.float32)})
    check("[ops] readout edits act on any row of the forward: the other prompt's last prompt row makes byte j (where the golds part) the "
          "other gold's; an add on BOS and on the first answer row is written", rd["top"]["id"] == gs[jd] + Z.OFFSET and ra["rows"] > lb + 1
          and ra["written"] == [["9", 0], ["9", lb + 1]], (rd, ra["rows"]))

    # readout on O and O + P0: connector_O's o_logits and o_readout
    mo, _, otok = bench.handles["O"]
    ids_o = [otok.bos_token_id] + otok.encode(base["context"], add_special_tokens=False)
    gt = otok.encode(base["gold"], add_special_tokens=False)
    jo = len(gt) // 2
    lo = CO.o_logits(mo, torch.tensor([ids_o + gt[:jo]]))
    direct = CO.o_readout(lo, gt[jo], gt[jo + 1], Z.token_byte_map(otok))
    (o1, o0), ao = batch([{"op": "readout", "model": "O", "prompt": base["context"], "gold": base["gold"], "j": jo},
                          {"op": "readout", "model": "O+P0", "prompt": base["context"], "gold": base["gold"], "j": 0,
                           "capture": {"points": ["15"], "rows": [len(ids_o) - 1]}}])
    check("[ops] readout on O: the gold token's log-odds, top token and rank are connector_O's `o_readout` on `o_logits` read directly; the "
          "deciding row is the last; `tops` are the gold tokens on this fake", o1["logodds"] == direct["logodds"] and o1["top"]["id"] == direct["top_id"] == gt[jo]
          and o1["rank"] == direct["rank"] == 1 and o1["deciding_row"] == o1["rows"] - 1 == len(ids_o) + jo - 1 and o1["tops"] == gt[:jo + 1], (o1, direct))
    (doc,), ad = batch([{"op": "decode", "model": "O+P0", "prompt": base["context"], "max_bytes": len(gb), "capture": {"points": ["15"], "rows": [len(ids_o) - 1]}}])
    check("[ops] readout capture on O: the last prompt row of the teacher-forced forward equals the row token_decode's prefill computed",
          np.abs(ao["1.15"] - ad["0.15"]).max() < 1e-6 and o0["deciding_row"] == len(ids_o) - 1)
    (oz,), _ = batch([{"op": "readout", "model": "O", "prompt": base["context"], "gold": base["gold"], "j": 0,
                       "edits": [{"kind": "replace", "point": "15", "rows": [len(ids_o) - 1], "vectors": {"npz": "z"}}]}], {"z": np.zeros((1, P_H), np.float32)})
    check("[ops] readout edit on O at the deciding row (layer 15, before the final norm): a zero row removes the pointer and the top token changes",
          oz["top"]["id"] != gt[0] and oz["logodds"] < o0["logodds"] and oz["written"] == [["15", len(ids_o) - 1]], oz)

    # registered failing inputs
    ref = {"result": "t_cap", "key": "0.15"}
    one = lambda **kw: {"op": "decode", "model": "F", "prompt": base["context"], "max_bytes": L, **kw}     # noqa: E731
    fails("[ops] a (point, row) written twice raises (registered failing input)", lambda: batch([one(edits=[
        {"kind": "replace", "point": "15", "rows": [lb], "vectors": ref}, {"kind": "add", "point": "15", "rows": [lb], "vectors": ref}])]), "written twice")
    fails("[ops] a vector of the wrong width raises (registered failing input)", lambda: batch([one(edits=[
        {"kind": "add", "point": "15", "rows": [lb], "vectors": {"npz": "w"}}])], {"w": np.zeros((1, P_H + 1), np.float32)}), f"wanted (1, {P_H})")
    fails("[ops] set_coord with a u that is not a unit vector raises (registered failing input)", lambda: batch([one(edits=[
        {"kind": "set_coord", "point": "15", "rows": [lb], "u": {"npz": "u"}, "t": 1.0}])], {"u": 2 * u}), "not 1")
    fails("[ops] decode: an edit on an answer row is not written and raises (registered failing input)", lambda: batch([one(edits=[
        {"kind": "replace", "point": "15", "rows": [lb + 1], "vectors": ref}])]), "not written")
    fails("[ops] decode: a capture of an answer row raises", lambda: batch([one(capture={"points": ["15"], "rows": [lb + 1]})]), "outside the")
    fails("[ops] decode: the encoder is captured in readout only", lambda: batch([one(capture={"encoder": [0]})]), "captured in readout")
    fails("[ops] readout: a row past the forward's rows raises (registered failing input)", lambda: batch([{"op": "readout", "model": "F",
          "prompt": base["context"], "gold": base["gold"], "j": 1, "edits": [{"kind": "replace", "point": "15", "rows": [r1["rows"]], "vectors": ref}]}]), "outside the")
    fails("[ops] readout on O: the encoder is captured on Bolmo models only", lambda: batch([{"op": "readout", "model": "O", "prompt": base["context"],
          "gold": base["gold"], "j": 0, "capture": {"encoder": [0]}}]), "on Bolmo models")
    fails("[ops] readout on O: j past the gold's tokens raises", lambda: batch([{"op": "readout", "model": "O", "prompt": base["context"], "gold": " x", "j": 9}]),
          "outside the gold's")
    fails("[ops] an unknown field raises", lambda: batch([{"op": "spans", "model": "F", "prompt": "x", "row": 1}]), "unknown ['row']")
    fails("[ops] an unknown model raises", lambda: batch([{"op": "spans", "model": "Q", "prompt": "x"}]), "is not one of")
    fails("[ops] a point outside input, 0 to 15 raises", lambda: batch([one(edits=[{"kind": "replace", "point": "16", "rows": [lb], "vectors": ref}])]), "is not one of")


def test_loop(bench: B.Bench, tmp: pathlib.Path):
    prompt = json.loads(pathlib.Path(bench.m["args"]["pointer"], "pairs.json").read_text())["pairs"][0]["base"]
    ctx = json.loads(pathlib.Path(bench.m["args"]["pointer"], "pairs.json").read_text())["prompts"][prompt]["context"]
    st = C.Folder(tmp / "loop_order")
    for rid in ("b_first", "a_second"):
        st.put(f"in/{rid}.json", json.dumps([{"op": "spans", "model": "O", "prompt": ctx}]).encode())
        time.sleep(0.01)
    st.put("in/stop.json", b"{}")
    time.sleep(0.01)
    st.put("in/c_after.json", b"[]")
    bench.store = st
    why = bench.loop(60, 0.01)
    times = {r: (tmp / "loop_order" / "out" / r / "result.json").stat().st_mtime_ns for r in ("b_first", "a_second")}
    check("[loop] two requests listed out of name order are served oldest first; stop.json ends the server after them, and a request "
          "listed after it is not served", why.startswith("stopped") and times["b_first"] < times["a_second"] and bench.m["last_request"] == "a_second"
          and not (tmp / "loop_order" / "out" / "c_after").exists(), why)
    t0 = time.time()
    bench.store = C.Folder(tmp / "loop_idle")
    why = bench.loop(0.3, 0.05)
    polls, stamp = (pathlib.Path(bench.out) / "alive").read_text().split()
    check("[loop] with no request for the idle limit the server ends; every poll rewrote out/alive, the lease's progress file (review C1)",
          why.startswith("idle") and time.time() - t0 >= 0.3 and int(polls) >= 5 and float(stamp) >= t0, (why, polls))
    st = bench.store = C.Folder(tmp / "loop_fail")
    st.put("in/r_bad.json", json.dumps([{"op": "nonesuch", "model": "F"}]).encode())
    try:
        bench.loop(60, 0.01)
        stopped = None
    except SystemExit as e:
        stopped = str(e)
    rec = json.loads((tmp / "loop_fail" / "out" / "r_bad" / "result.json").read_text())
    check("[loop] a failed request writes its traceback into its published result and stops the server non-zero (registered failing input)",
          stopped is not None and "Traceback" in rec["error"] and "nonesuch" in rec["error"] and rec["results"] is None
          and bench.m["status"] == "failed:r_bad", stopped)


def test_known_failures(tmp: pathlib.Path, inp: SimpleNamespace):
    def stops(name: str, a, which: str, detail) -> dict:
        try:
            started(a)
            code = None
        except SystemExit as e:
            code = str(e)
        mt = metrics(a)
        check(name, code is not None and mt["status"] == f"known_failed:{which}" and not mt["known"][which]["pass"]
              and all(mt["known"][k]["pass"] for k in "abcdefg"[:"abcdefg".index(which)]), (code, mt["status"]))
        return detail(mt["known"][which])

    bad = tmp / "p0bad" / "out"
    shutil.copytree(pathlib.Path(inp.p0).parents[1], bad)
    (bad / "commits.jsonl").write_text(json.dumps({"event": "result", "n": 1, "state_root": "0" * 64}) + "\n")
    stops("[known] (a) a commit root that is not S + P0's stops the server non-zero (registered failing input)",
          server_args(tmp, inp, "fail_a1", p0=str(bad / "commits" / "1")), "a", lambda k: check("[known] ... the root check names it", not k["checks"]["S+P0 root is the commit's"]))
    stops("[known] (a) an O whose body differs from S's stops the server (registered failing input)", server_args(tmp, inp, "fail_a2", core="bench_core_body"), "a",
          lambda k: check("[known] ... the body check names it", not k["checks"]["S's body equals O's"] and k["checks"]["S+P0 root is the commit's"]))
    d = pd.read_parquet(inp.known["F"])
    first = sorted(d["id"])[0]
    d.loc[d["id"] == first, "generated"] = d.loc[d["id"] == first, "generated"].map(lambda g: bytes(g) + b"!")
    d.to_parquet(tmp / "stored_F_bad.parquet")
    a = server_args(tmp, inp, "fail_b")
    a.known = [k if not k.startswith("F=") else f"F={tmp / 'stored_F_bad.parquet'}" for k in a.known]
    stops("[known] (b) one stored F decode that differs by one byte stops the server (registered failing input)", a, "b",
          lambda k: check("[known] ... F differs on that item alone, the others pass", not k["F"]["pass"] and [x["id"] for x in k["F"]["differ_generated"]] == [first]
                          and k["S"]["pass"] and k["O"]["pass"]))
    stops("[known] (c) a model that redraws an offset carried by BOS in every run fails the write-back of its own rows and stops the server "
          "(registered failing input: pointer_1's)", server_args(tmp, inp, "fail_c", core="bench_core_jitter"), "c",
          lambda k: check("[known] ... S fails, F passes", not k["S"]["pass"] and k["S"]["stays"] < k["S"]["of"] and k["F"]["pass"]))
    runs = pathlib.Path(inp.pointer, "runs.jsonl").read_text().splitlines()
    k0 = next(i for i, x in enumerate(runs) if (lambda r: r["part"] == "part1" and r["host"] == "F" and r["point"] == "9" and r["site"] in ("w1", "w2"))(json.loads(x)))
    r0 = json.loads(runs[k0])
    runs[k0] = json.dumps({**r0, "generated": r0["generated"] + "!"})
    pbad = tmp / "pointer_bad"
    shutil.copytree(inp.pointer, pbad)
    (pbad / "runs.jsonl").write_text("\n".join(runs) + "\n")
    stops("[known] (d) a stored pointer_1 text that differs stops the server (registered failing input)", server_args(tmp, inp, "fail_d", pointer=str(pbad)), "d",
          lambda k: check("[known] ... on that run alone", k["same"] == k["of"] - 1 and k["differ"][0]["pair"] == r0["pair"]))
    stops("[known] (e) a model whose plain forward redraws its offset fails the deciding-row write-back and stops the server (registered failing input)",
          server_args(tmp, inp, "fail_e", core="bench_core_fjitter"), "e", lambda k: check("[known] ... F fails, S passes", not k["F"]["pass"] and k["S"]["pass"]))
    stops("[known] (e) on O: a token model whose plain forward redraws its offset fails the deciding-row write-back (registered failing input)",
          server_args(tmp, inp, "fail_eo", core="bench_core_ofjitter"), "e", lambda k: check("[known] ... O and O + P0 fail, the Bolmo models pass",
                                                                                           not k["O"]["pass"] and not k["O+P0"]["pass"] and k["F"]["pass"]))
    stops("[known] (f) a Bolmo model whose teacher-forced forward writes other bytes than its generate stops the server (registered failing input, C2)",
          server_args(tmp, inp, "fail_f", core="bench_core_fshift"), "f", lambda k: check("[known] ... F below the line, its disagreements listed "
                                                                                         "with margins above 1.0, S passes", k["F"]["bytes"] < B.F_LINE
                                                                                         and k["F"]["above_margin"] > 0 and not k["F"]["pass"] and k["S"]["pass"],
                                                                                         {kk: v for kk, v in k["F"].items() if kk != "mismatches"}))
    stops("[known] (f) on O: teacher forcing that disagrees with token_decode by token id stops the server (registered failing input)",
          server_args(tmp, inp, "fail_fo", core="bench_core_ofshift"), "f", lambda k: check("[known] ... O fails, the Bolmo models pass",
                                                                                           k["O"]["agree"] < k["O"]["compared"] and k["F"]["pass"], k["O"]))
    orig = B.Hooks._at

    def no_add(self, point, h):       # a broken add: marked written, never added
        n = h.shape[-2]
        self.applied |= {(point, r) for r in self.add.get(point, {}) if self.on_prompt and self.lo <= r < self.lo + n}
        return P.Interchange._at(self, point, h)
    B.Hooks._at = no_add
    try:
        stops("[known] (g) an add that writes nothing stops the server: add v - x no longer gives replace's text (registered failing input, C3)",
              server_args(tmp, inp, "fail_g"), "g", lambda k: check("[known] ... the add check names it; add 0 still passes",
                                                                    not k["F"]["checks"]["add v - x gives replace's text"] and k["F"]["checks"]["add 0 gives the plain text"], k["F"]))
    finally:
        B.Hooks._at = orig
    def no_write(self, point, h):    # every write marked done and none made: replace changes nothing either
        n = h.shape[-2]
        if self.on_prompt:
            self.applied |= {(point, r) for d in (self.put, self.add) for r in d.get(point, {}) if self.lo <= r < self.lo + n}
        put, self.put = self.put, {}
        out = P.Interchange._at(self, point, h)
        self.put = put
        return out
    B.Hooks._at = no_write
    try:
        stops("[known] (g) with no power: when replace changes the text on none of (c)'s pairs, (g) fails, since a write that does nothing would "
              "pass its other checks (registered failing input, C8)", server_args(tmp, inp, "fail_g_power"), "g",
              lambda k: check("[known] ... every model without power, every pair tried", all(not k[x]["power"] and len(k[x]["pairs_tried"]) == 2
                                                                                            and not any(t[2] for t in k[x]["pairs_tried"]) for x in B.MODELS), k))
    finally:
        B.Hooks._at = orig
    os.environ["PG_GIT_SHA"] = "dryrun-dirty"
    try:
        stops("[known] (a) a commit marked -dirty is refused (registered failing input, C4)", server_args(tmp, inp, "fail_dirty"), "a",
              lambda k: check("[known] ... the commit check names it", not k["checks"]["the commit is clean (no -dirty)"]))
    finally:
        os.environ["PG_GIT_SHA"] = "dryrun"


def test_end_to_end(tmp: pathlib.Path, inp: SimpleNamespace):
    """The server as its own process on a local store, the client in this process, the question script as a process."""
    a = server_args(tmp, inp, "e2e", n_swaps=8)
    store = C.Folder(a.root)
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_bench", "--out", a.out, "--work", a.work, "--core", a.core, "--root", a.root,
           "--p0", a.p0, *sum((["--known", k] for k in a.known), []), "--pointer", a.pointer, "--idle-s", "300", "--poll-s", "0.05", "--results", a.results,
           "--n-stored", "4", "--n-identity", "2", "--n-swaps", "8", "--n-deciding", "2"]
    log = (tmp / "e2e_server.log").open("w")
    proc = subprocess.Popen(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, stdout=log, stderr=subprocess.STDOUT)

    def status():                     # run_job.sh: heartbeat.jsonl every 30 s while the job lives, STATUS when it exits
        while proc.poll() is None:
            store.put("heartbeat.jsonl", f"{time.time()}\n".encode())
            time.sleep(0.2)
        store.put("STATUS", f"exit={proc.returncode}\n".encode())
    threading.Thread(target=status, daemon=True).start()
    try:
        e2e_checks(tmp, inp, a, proc)
    finally:                          # a failed check must not leave the server polling on the shared laptop; the failure still raises
        if proc.poll() is None:
            proc.kill()


def e2e_checks(tmp: pathlib.Path, inp: SimpleNamespace, a, proc):
    C.POLL_S = 0.2
    c = C.session(a.root)
    pj = json.loads(pathlib.Path(inp.pointer, "pairs.json").read_text())
    base = pj["prompts"][pj["pairs"][0]["base"]]
    r = c.ask([{"op": "spans", "model": "F", "prompt": base["context"]}, {"op": "spans", "model": "O+P0", "prompt": base["context"]}])
    check("[e2e] the client's first request is answered after start-up: commit, five state roots, the request as received, seconds",
          r["commit"] == os.environ["PG_GIT_SHA"] and len(r["state_roots"]) == 5 and r["request"][1]["model"] == "O+P0" and r["seconds"] >= 0
          and r["results"][0]["prompt_rows"] == len(r["results"][0]["spans"]) and r["arrays"] == {} == r["tensors"], r)
    last = r["results"][0]["prompt_rows"] - 1
    r = c.ask([{"op": "decode", "model": "S+P0", "prompt": base["context"], "max_bytes": 8, "capture": {"points": ["input", "15"], "rows": [0, last]}}])
    check("[e2e] ask returns the declared arrays, read from the npz the server uploaded first", r["arrays"] == {"0.input": [2, P_H], "0.15": [2, P_H]}
          and set(r["tensors"]) == {"0.input", "0.15"} and r["tensors"]["0.15"].shape == (2, P_H))
    v = r["tensors"]["0.15"]
    r = c.ask([{"op": "decode", "model": "S+P0", "prompt": base["context"], "max_bytes": 8, "edits": [{"kind": "replace", "point": "15", "rows": [0, last],
                                                                                                    "vectors": {"npz": "v"}}]}], tensors={"v": v})
    check("[e2e] a request's own npz carries its vectors to an edit", r["results"][0]["written"] == [["15", 0], ["15", last]])
    q = [sys.executable, str(REPO / "studies" / "bytegraft" / "bench" / "q_pointer1_repro.py"), "--session", a.root]
    n_lines = len((REPO / "studies" / "bytegraft" / "bench" / "q_pointer1_repro.py").read_text().splitlines())
    res = subprocess.run(q + ["--pointer", inp.pointer], cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=600)
    check(f"[e2e] q_pointer1_repro.py ({n_lines} lines) reproduces pointer_1's stored F swaps at point 9 through the client: 12 of 12",
          res.returncode == 0 and res.stdout.startswith("12 of 12") and n_lines < 100, res.stdout + res.stderr[-2000:])
    pbad = tmp / "pointer_bad_q"
    shutil.copytree(inp.pointer, pbad)
    runs = (pbad / "runs.jsonl").read_text().splitlines()
    k0 = next(i for i, x in enumerate(runs) if (lambda r: r["part"] == "part1" and r["host"] == "F" and r["point"] == "9" and r["site"] in ("w1", "w2"))(json.loads(x)))
    runs[k0] = json.dumps({**json.loads(runs[k0]), "generated": "changed"})
    (pbad / "runs.jsonl").write_text("\n".join(runs) + "\n")
    res = subprocess.run(q + ["--pointer", str(pbad)], cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=600)
    check("[e2e] the script's own check fails on a changed stored text and prints it (registered failing input)",
          res.returncode == 1 and res.stdout.startswith("11 of 12") and "differs:" in res.stdout and "'changed'" in res.stdout, res.stdout)
    c.stop()
    code = proc.wait(timeout=120)
    time.sleep(0.5)
    text = (tmp / "e2e_server.log").read_text()
    check("[e2e] stop.json ends the server process with exit 0; metrics.json counts the requests", code == 0 and "BYTEGRAFT_BENCH_OK stopped" in text
          and metrics(a)["status"].startswith("stopped") and metrics(a)["served"] >= 3, text[-1500:])
    try:
        c.ask([{"op": "spans", "model": "F", "prompt": "x"}])
        gone = None
    except RuntimeError as e:
        gone = str(e)
    check("[e2e] a request after the server exited raises instead of waiting", gone is not None and "exited" in gone, gone)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_bench", a.out)
    os.environ["PG_GIT_SHA"] = "dryrun"
    torch.set_num_threads(4)
    t0 = time.time()
    test_transport(tmp)
    inp = setup(tmp)
    print(f"setup: {COUNT['checks']} checks, {time.time() - t0:.0f} s", flush=True)
    bench = test_known(tmp, inp)
    print(f"test_known: {COUNT['checks']} checks, {time.time() - t0:.0f} s", flush=True)
    test_operations(bench, inp)
    print(f"test_operations: {COUNT['checks']} checks, {time.time() - t0:.0f} s", flush=True)
    test_loop(bench, tmp)
    print(f"test_loop: {COUNT['checks']} checks, {time.time() - t0:.0f} s", flush=True)
    test_known_failures(tmp, inp)
    print(f"test_known_failures: {COUNT['checks']} checks, {time.time() - t0:.0f} s", flush=True)
    test_end_to_end(tmp, inp)
    print(f"test_end_to_end: {COUNT['checks']} checks, {time.time() - t0:.0f} s", flush=True)
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_BENCH_OK")


if __name__ == "__main__":
    main()
