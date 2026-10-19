"""neurons_llm: the request/response format, schema validation, collect's failure listing, and the
API backends' request construction (no API is called; no keys are read except a fake one).

    uv run --no-project --with pytest --with transformers --with tokenizers --with anthropic \
        --with numpy pytest infra/pg/tests/test_neurons_llm.py -q
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from infra.pg import neurons_llm as llm

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "items", "p"],
          "properties": {"answer": {"type": "string", "enum": ["A", "B"]},
                         "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer"}},
                         "p": {"type": "number", "minimum": 0, "maximum": 1}}}


def _req(i, model="m-1", temperature=1.0):
    return llm.make_request(f"judge:L00N{i}+:c0:r0s0", "judge", model, temperature, 100, "sys", f"user {i}", SCHEMA)


def _respond(explain, batch, texts, model="m-1"):
    llm.write_jsonl_new(llm.responses_path(explain, batch),
                        [{"id": rid, "model": model, "text": t, "utc": "2026-10-21T00:00:00Z"} for rid, t in texts])


def test_schema_errors_cover_each_keyword():
    ok = {"answer": "A", "items": [1, 2], "p": 0.5}
    assert llm.schema_errors(SCHEMA, ok) == []
    bad = {"answer": "C", "items": [1, "x", 3], "p": 1.5, "extra": 1}
    errs = " ".join(llm.schema_errors(SCHEMA, bad))
    for needle in ("not in", "maxItems", "expected integer", "maximum", "unexpected key"):
        assert needle in errs
    assert "missing key 'p'" in " ".join(llm.schema_errors(SCHEMA, {"answer": "A", "items": [1, 2]}))
    assert llm.schema_errors({"type": "integer"}, True) != []          # a bool is not an integer
    with pytest.raises(ValueError, match="unsupported schema keywords"):
        llm.check_schema({"type": "object", "properties": {"x": {"type": "string", "pattern": "a"}}})
    with pytest.raises(ValueError, match="unsupported schema keywords"):
        _ = llm.make_request("judge:x:0", "judge", "m", 1.0, 10, "s", "u", {"type": "string", "format": "date"})


def test_api_schema_drops_unsupported_constraints_recursively():
    sent = llm.api_schema(SCHEMA)
    text = json.dumps(sent)
    for k in llm.API_DROPPED_KEYWORDS:
        assert k not in text
    assert sent["properties"]["answer"]["enum"] == ["A", "B"] and sent["additionalProperties"] is False
    assert "minItems" in json.dumps(SCHEMA)                          # the original is untouched


def test_make_request_rejects_bad_role_model_and_id():
    with pytest.raises(ValueError, match="unknown role"):
        llm.make_request("x:1:0", "x", "m", 1.0, 1, "s", "u", SCHEMA)
    with pytest.raises(ValueError, match="model id"):
        llm.make_request("judge:1:0", "judge", "", 1.0, 1, "s", "u", SCHEMA)
    with pytest.raises(ValueError, match="must start with the role"):
        llm.make_request("writer:1:0", "judge", "m", 1.0, 1, "s", "u", SCHEMA)


def test_collect_round_trip_logs_hashes(tmp_path):
    reqs = [_req(i) for i in range(3)]
    llm.write_requests(tmp_path, "b", reqs)
    texts = [(r["id"], json.dumps({"answer": "A", "items": [1, 2], "p": 0.1})) for r in reqs]
    _respond(tmp_path, "b", texts)
    answers = llm.collect(tmp_path, "b", "manual")
    assert set(answers) == {r["id"] for r in reqs}
    calls = llm.read_jsonl(tmp_path / "calls.jsonl")
    assert [c["id"] for c in calls] == [r["id"] for r in reqs]
    assert calls[0]["prompt_sha256"] == llm.sha256_text(json.dumps(["sys", "user 0"]))
    assert calls[0]["response_sha256"] == llm.sha256_text(texts[0][1])
    assert {c["backend"] for c in calls} == {"manual"}
    with pytest.raises(ValueError, match="already in"):
        llm.collect(tmp_path, "b", "manual")                         # never logged twice


def test_collect_lists_every_bad_id_and_logs_nothing(tmp_path):
    reqs = [_req(i) for i in range(5)]
    llm.write_requests(tmp_path, "b", reqs)
    good = json.dumps({"answer": "A", "items": [1, 2], "p": 0.1})
    _respond(tmp_path, "b", [
        (reqs[0]["id"], good),
        (reqs[1]["id"], "not json"),
        (reqs[2]["id"], json.dumps({"answer": "Z", "items": [1, 2], "p": 0.1})),
        (reqs[3]["id"], good),
        (reqs[3]["id"], good),                                      # repeated
        ("judge:extra:c0:r0s0", good)])                              # reqs[4] missing, one extra
    with pytest.raises(ValueError) as e:
        llm.collect(tmp_path, "b", "manual")
    msg = str(e.value)
    for needle in (f"{reqs[1]['id']}: text is not JSON", f"{reqs[2]['id']}: $.answer",
                   f"{reqs[3]['id']}: answered more than once", f"{reqs[4]['id']}: missing answer",
                   "judge:extra:c0:r0s0: no such request"):
        assert needle in msg
    assert not (tmp_path / "calls.jsonl").exists()


def test_collect_rejects_model_mismatch_and_backend_mismatch(tmp_path):
    reqs = [_req(0)]
    llm.write_requests(tmp_path, "b", reqs)
    _respond(tmp_path, "b", [(reqs[0]["id"], json.dumps({"answer": "A", "items": [1, 2], "p": 0}))], model="other")
    with pytest.raises(ValueError, match="answered by model 'other'"):
        llm.collect(tmp_path, "b", "manual")
    with pytest.raises(FileNotFoundError):                           # API backend without its record
        llm.collect(tmp_path, "b", "anthropic")
    llm.backend_sidecar_path(tmp_path, "b").write_text(json.dumps({"backend": "anthropic", "effort": "high"}))
    with pytest.raises(ValueError, match="answered by an API backend"):
        llm.collect(tmp_path, "b", "manual")
    with pytest.raises(ValueError, match="names backend 'anthropic'"):
        llm.collect(tmp_path, "b", "openai_compat")


def test_collect_check_callback_runs_before_logging(tmp_path):
    reqs = [_req(0)]
    llm.write_requests(tmp_path, "b", reqs)
    _respond(tmp_path, "b", [(reqs[0]["id"], json.dumps({"answer": "A", "items": [1, 2], "p": 0}))])
    with pytest.raises(ValueError, match="custom rule"):
        llm.collect(tmp_path, "b", "manual", check=lambda req, x: ["custom rule"])
    assert not (tmp_path / "calls.jsonl").exists()


def test_anthropic_request_construction():
    req = _req(0, model="claude-opus-5-5")
    kw = llm.anthropic_kwargs(req, "high")
    assert kw["model"] == "claude-opus-5-5" and kw["max_tokens"] == 100 and kw["system"] == "sys"
    assert kw["messages"] == [{"role": "user", "content": "user 0"}]
    assert "temperature" not in kw and "thinking" not in kw
    assert kw["output_config"]["effort"] == "high"
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": llm.api_schema(SCHEMA)}
    with pytest.raises(ValueError, match="cannot set temperature"):
        llm.anthropic_kwargs(_req(0, temperature=0.0), "high")
    with pytest.raises(ValueError, match="effort"):
        llm.anthropic_kwargs(req, "extreme")


def test_openai_compat_request_construction():
    req = _req(0, model="qwen/qwen3-235b")
    provider = llm.provider_object(["fireworks"], ["bf16"])
    assert provider == {"order": ["fireworks"], "allow_fallbacks": False, "quantizations": ["bf16"]}
    p = llm.openai_payload(req, provider)
    assert p["messages"][0] == {"role": "system", "content": "sys"} and p["temperature"] == 1.0
    assert p["response_format"]["json_schema"]["schema"] == llm.api_schema(SCHEMA)
    assert p["provider"]["allow_fallbacks"] is False
    assert "provider" not in llm.openai_payload(req, None)
    with pytest.raises(ValueError, match="at least one provider"):
        llm.provider_object([], None)


def test_run_batch_through_a_stub_client_then_collect(tmp_path, monkeypatch):
    """The anthropic path end to end with a stub in place of the SDK client: responses appended per
    call, backend recorded, collect accepts it and logs backend=anthropic."""
    reqs = [_req(i, model="claude-opus-5-5") for i in range(2)]
    llm.write_requests(tmp_path, "b", reqs)
    sent = []

    def create(**kw):
        sent.append(kw)
        return SimpleNamespace(stop_reason="end_turn", model=kw["model"], content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=json.dumps({"answer": "B", "items": [3, 4], "p": 1}))])
    monkeypatch.setattr(llm, "anthropic_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    llm.run_batch(tmp_path, "b", "anthropic", {"effort": "medium"})
    assert len(sent) == 2 and all("temperature" not in kw for kw in sent)
    llm.run_batch(tmp_path, "b", "anthropic", {"effort": "medium"})   # resume: nothing left to send
    assert len(sent) == 2
    with pytest.raises(ValueError, match="different backend settings"):
        llm.run_batch(tmp_path, "b", "anthropic", {"effort": "high"})
    assert len(llm.collect(tmp_path, "b", "anthropic")) == 2
    assert {c["backend"] for c in llm.read_jsonl(tmp_path / "calls.jsonl")} == {"anthropic"}


def test_call_anthropic_raises_on_refusal():
    req = _req(0, model="claude-opus-5-5")
    msg = SimpleNamespace(stop_reason="refusal", model="claude-opus-5-5", content=[])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg))
    with pytest.raises(RuntimeError, match="refusal"):
        llm.call_anthropic(client, req, "high")
