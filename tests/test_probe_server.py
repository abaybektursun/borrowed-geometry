"""infra/pg/probe_server.py on tiny random models (no download): every operation, the startup identity check, the
request loop on bad requests, and the filesystem client.  pytest tests/test_probe_server.py"""
from __future__ import annotations

import json
import threading

import pytest
import torch
import torch.nn.functional as F

from infra.aws_pg.jobs.neuron_off_dryrun import BOS, tiny_model, tiny_tokenizer
from infra.pg import neuron_rw_core as R
from infra.pg import probe_client as PC
from infra.pg import probe_server as S

ARCH = {"Q4B": "qwen3", "G4": "gemma3", "O7": "olmo3"}
PROMPT = "import numpy as np\n"
TEXT = "import numpy as np\nimport pandas as pd\nfrom torch import nn"


def loaded(dtype=torch.bfloat16) -> dict:
    out = {}
    for k, a in ARCH.items():
        model, tok = tiny_model(a, dtype=dtype), tiny_tokenizer(BOS[a])
        ids = [torch.tensor([R.prompt_ids(tok, TEXT * 3)])]
        out[k] = (model, tok, [x["rms"] for x in R.residual_rms(model, ids, 1)["layers"]])
    return out


@pytest.fixture(scope="module")
def srv():
    return S.ProbeServer(loaded(), identity_poles={k: "L01N9+" for k in ARCH})


def steer(srv, key, pushes, **kw):
    return srv.handle({"op": "steer", "model": key, "pushes": pushes, "prompt": PROMPT, "n": 3, "max_new_tokens": 6,
                       "seed": 7, **kw})


@pytest.mark.parametrize("key", list(ARCH))
def test_startup_identity(srv, key, tmp_path):
    rep = srv.startup(tmp_path)
    m = rep["models"][key]["identity"]
    assert rep["pass"] and m["push_dose0_max_abs_diff"] == 0.0 and m["ablator_identity_max_abs_diff"] == 0.0
    assert m["failing_input_dose1_max_abs_diff"] > 0.0
    assert json.loads((tmp_path / "startup.json").read_text())["pass"]


@pytest.mark.parametrize("key", list(ARCH))
def test_steer(srv, key):
    model, tok, _ = srv.models[key]
    P = len(R.prompt_ids(tok, PROMPT))
    out = steer(srv, key, [{"pole": "L01N9+", "dose": 4}, {"pole": "L00N7-", "dose": -2}])
    assert len(out["samples"]) == 3 and len(out["top5_prefill"]) == 5
    for s in out["samples"]:
        assert isinstance(s["text"], str) and 0.0 <= s["bigram_ratio"] <= 1.0
        assert s["top5_step1"] is None or len(s["top5_step1"]) == 5
    assert out["positions_pushed_prefill"] == [P - 1] and out["n_decode_steps_pushed"] >= 1
    assert [p["layer_injected"] for p in out["pushes"]] == [1, 0]
    # dose 0 reproduces the unhooked generation; the same seed reproduces itself; a push changes the prefill logits
    zero = steer(srv, key, [{"pole": "L01N9+", "dose": 0}])
    plain = srv.generate(key, PROMPT, [], {"n": 3, "max_new_tokens": 6, "temperature": 0.7, "seed": 7})
    assert [s["token_ids"] for s in zero["samples"]] == [s["token_ids"] for s in plain["samples"]]
    assert zero["top5_prefill"] == plain["top5_prefill"]
    assert steer(srv, key, [{"pole": "L01N9+", "dose": 4}, {"pole": "L00N7-", "dose": -2}]) == out
    big = steer(srv, key, [{"pole": "L01N9+", "dose": 40}])
    assert big["top5_prefill"] != plain["top5_prefill"]
    # one position only: "last" pushes P - 1 in the prefill and no decode step, and its prefill top 5 equals "gen"'s
    last = steer(srv, key, [{"pole": "L01N9+", "dose": 40}], positions="last")
    assert last["positions_pushed_prefill"] == [P - 1] and last["n_decode_steps_pushed"] == 0
    assert last["top5_prefill"] == big["top5_prefill"]
    first = steer(srv, key, [{"pole": "L01N9+", "dose": 40}], positions="first")
    assert first["positions_pushed_prefill"] == [0 if tok.bos_token_id is None else 1]
    lst = steer(srv, key, [{"pole": "L01N9+", "dose": 40}], positions=[P - 1, P + 1])
    assert lst["positions_pushed_prefill"] == [P - 1] and lst["n_decode_steps_pushed"] == 1
    allp = steer(srv, key, [{"pole": "L01N9+", "dose": 40}], positions="all")
    assert allp["positions_pushed_prefill"] == list(range(P))
    ov = steer(srv, key, [{"pole": "L01N9+", "dose": 40}], layer_override=0)
    assert ov["pushes"][0]["layer_injected"] == 0 and ov["pushes"][0]["layer"] == 1
    assert ov["pushes"][0]["alpha_abs"] == big["pushes"][0]["alpha_abs"]


@pytest.mark.parametrize("key", list(ARCH))
def test_ablate(srv, key):
    out = srv.handle({"op": "ablate", "model": key, "poles": ["L01N9+", "L00N7-"], "prompt": PROMPT, "n": 3,
                      "max_new_tokens": 6, "seed": 7})
    assert len(out["samples"]) == 3 and [z["pole"] for z in out["zeroed"]] == ["L01N9+", "L00N7-"]
    assert sum(z["n_row_positions_zeroed"] for z in out["zeroed"]) > 0
    # nothing editable (exclude_first past the end) reproduces the unhooked generation
    none = srv.handle({"op": "ablate", "model": key, "poles": ["L01N9+"], "prompt": PROMPT, "n": 3, "max_new_tokens": 6,
                       "seed": 7, "exclude_first": 10_000})
    plain = srv.generate(key, PROMPT, [], {"n": 3, "max_new_tokens": 6, "temperature": 0.7, "seed": 7})
    assert [s["token_ids"] for s in none["samples"]] == [s["token_ids"] for s in plain["samples"]]
    assert none["zeroed"][0]["n_row_positions_zeroed"] == 0


@pytest.mark.parametrize("key", list(ARCH))
def test_read(srv, key):
    model, tok, _ = srv.models[key]
    out = srv.handle({"op": "read", "model": key, "pole": "L01N9-", "text": TEXT})
    ids = R.prompt_ids(tok, TEXT)
    assert [t["id"] for t in out["tokens"]] == ids and all(t["signed"] == -t["a"] for t in out["tokens"])
    ref, j = R.firing_max(model, ids, 1, 9, -1, 0)
    assert out["max_signed"]["i"] == j and abs(out["max_signed"]["signed"] - ref) < 1e-6


@pytest.mark.parametrize("key", list(ARCH))
def test_vocab(srv, key):
    model, tok, _ = srv.models[key]
    out = srv.handle({"op": "vocab", "model": key, "pole": "L00N7-"})
    assert len(out["promoted"]) == len(out["suppressed"]) == 20
    col = R.text_tower(model).layers[0].mlp.down_proj.weight[:, 7].detach().float()
    assert abs(out["column_norm"] - float(col.norm())) < 1e-6
    scores = R.unembed(model, (R.final_norm_gain(model) * -col / col.norm())[None])[0]
    assert [t["id"] for t in out["promoted"]] == scores.topk(20).indices.tolist()
    assert [t["id"] for t in out["suppressed"]] == scores.topk(20, largest=False).indices.tolist()


@pytest.mark.parametrize("key", list(ARCH))
def test_lens(key):
    srv32 = S.ProbeServer({key: loaded(torch.float32)[key]}, identity_poles={key: "L01N9+"})          # fp32: the lens at the last layer = the model
    out = srv32.handle({"op": "lens", "model": key, "pole": "L00N7-", "dose": 30, "prompt": PROMPT})
    assert [r["layer"] for r in out["layers"]] == [0, 1]
    assert [t["id"] for t in out["layers"][-1]["top5_clean"]] == [t["id"] for t in out["model_top5_clean"]]
    assert [t["id"] for t in out["layers"][-1]["top5_pushed"]] == [t["id"] for t in out["model_top5_pushed"]]
    assert out["layers"][0]["top5_pushed"] != out["layers"][0]["top5_clean"]
    z = srv32.handle({"op": "lens", "model": key, "pole": "L00N7-", "dose": 0, "prompt": PROMPT})
    assert all(r["top5_pushed"] == r["top5_clean"] for r in z["layers"])


@pytest.mark.parametrize("key", list(ARCH))
def test_nll(srv, key):
    model, tok, _ = srv.models[key]
    ids = R.prompt_ids(tok, TEXT)
    t = torch.tensor([ids])
    with torch.no_grad():
        ref = F.cross_entropy(model(input_ids=t).logits[0, :-1].float(), t[0, 1:], reduction="none")
    out = srv.handle({"op": "nll", "model": key, "text": TEXT})
    assert [r["i"] for r in out["tokens"]] == list(range(1, len(ids)))
    assert max(abs(r["nll_clean"] - float(ref[r["i"] - 1])) for r in out["tokens"]) < 1e-4
    assert all(r["delta"] == 0.0 for r in out["tokens"])
    z = srv.handle({"op": "nll", "model": key, "text": TEXT, "pushes": [{"pole": "L01N9+", "dose": 0}]})
    assert all(r["delta"] == 0.0 for r in z["tokens"])
    p = srv.handle({"op": "nll", "model": key, "text": TEXT, "pushes": [{"pole": "L01N9+", "dose": 30}]})
    assert any(r["delta"] != 0.0 for r in p["tokens"])
    a = srv.handle({"op": "nll", "model": key, "text": TEXT, "ablate": ["L01N9+"]})
    assert a["exclude_first"] == len(ids) - len(tok(TEXT, add_special_tokens=False).input_ids)


def test_loop_bad_requests_and_client(srv, tmp_path):
    req, resp = tmp_path / "requests", tmp_path / "responses"
    req.mkdir()
    resp.mkdir()
    (req / "a_badjson.json").write_text("{not json")
    bad = {"bad_op": {"op": "nope"}, "bad_field": {"op": "vocab", "model": "G4", "pole": "L00N7-", "extra": 1},
           "missing": {"op": "read", "model": "G4", "pole": "L00N7-"}, "bad_pole": {"op": "vocab", "model": "G4", "pole": "N7"},
           "bad_model": {"op": "vocab", "model": "X", "pole": "L00N7-"},
           "bad_layer": {"op": "vocab", "model": "G4", "pole": "L09N7-"}}
    for name, r in bad.items():
        (req / f"{name}.json").write_text(json.dumps(r))
    (req / "z_good.json").write_text(json.dumps({"op": "vocab", "model": "G4", "pole": "L00N7-"}))
    (req / "w.json").write_text(json.dumps({"op": "vocab", "model": "G4", "pole": "L00N7-", "id": "../escape"}))
    (req / "bad name!.json").write_text(json.dumps({"op": "vocab", "model": "G4", "pole": "L00N7-"}))
    assert srv.serve_once(req, resp) == len(bad) + 3
    for name in ["a_badjson", *bad]:
        r = json.loads((resp / f"{name}.json").read_text())
        assert r["ok"] is False and r["error"] and "Traceback" in r["traceback"], name
    assert json.loads((resp / "z_good.json").read_text())["ok"]
    assert json.loads((resp / "w.json").read_text())["id"] == "w" and not (tmp_path / "escape.json").exists()
    assert len(list(req.glob("*.json"))) == len(bad) + 4                       # requests are never moved or deleted
    assert srv.serve_once(req, resp) == 0                                      # answered once only
    stop = threading.Event()
    th = threading.Thread(target=srv.serve, args=(req, resp, 0.05, stop), daemon=True)
    th.start()
    r = PC.ask(req, resp, {"op": "read", "model": "Q4B", "pole": "L00N3+", "text": TEXT}, timeout=60)
    stop.set()
    th.join(5)
    assert r is not None and r["ok"] and r["result"]["tokens"]
