"""neurons_llm: the request/response format, schema validation, collect's failure listing, and the
API backends' request construction (no API is called; no keys are read except a fake one).

    uv run --no-project --with pytest --with transformers --with tokenizers --with anthropic \
        --with numpy pytest infra/pg/tests/test_neurons_llm.py -q
"""
from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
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
    p = llm.openai_payload(req, provider, "json_schema")
    assert p["messages"][0] == {"role": "system", "content": "sys"} and p["temperature"] == 1.0
    assert p["response_format"]["json_schema"]["schema"] == llm.api_schema(SCHEMA)
    assert p["provider"]["allow_fallbacks"] is False
    assert "provider" not in llm.openai_payload(req, None, "json_schema")
    assert llm.openai_payload(req, None, "json_object")["response_format"] == {"type": "json_object"}
    assert "response_format" not in llm.openai_payload(req, None, "none")
    with pytest.raises(ValueError, match="response_format"):
        llm.openai_payload(req, None, "xml")
    with pytest.raises(ValueError, match="at least one provider"):
        llm.provider_object([], None)


def settings_for(backend, model, **extra):
    return {"backend": backend, "models": {r: model for r in llm.ROLES}, "temperature": 1.0, **extra}


def test_settings_file_is_checked_and_deepinfra_names_every_role(tmp_path):
    s = llm.load_settings(Path(llm.__file__).parent / "settings" / "deepinfra.json")
    assert s["backend"] == "openai_compat" and s["base_url"] == "https://api.deepinfra.com/v1/openai"
    assert s["key_env"] == "NEURONS_API_KEY_1" and set(s["models"].values()) == {"deepseek-ai/DeepSeek-V4.1-Flash-1017"}
    assert not any("sk-" in str(v) for v in s.values())                # a name, never a key
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"backend": "openai_compat", "models": {}, "temperature": 1.0}))
    with pytest.raises(ValueError, match="missing"):
        llm.load_settings(bad)
    bad.write_text(json.dumps(settings_for("manual", "m")))
    with pytest.raises(ValueError, match="not an API backend"):
        llm.load_settings(bad)


def test_run_batch_through_a_stub_client_then_collect(tmp_path, monkeypatch):
    """The anthropic path end to end with a stub in place of the SDK client: responses and usage
    appended per call, backend and reported model recorded, collect accepts it."""
    reqs = [_req(i, model="claude-sonnet-5-5") for i in range(2)]
    llm.write_requests(tmp_path, "b", reqs)
    sent = []

    def create(**kw):
        sent.append(kw)
        return SimpleNamespace(stop_reason="end_turn", model=kw["model"], usage=SimpleNamespace(input_tokens=7, output_tokens=3),
                               content=[SimpleNamespace(type="thinking", thinking=""),
                                        SimpleNamespace(type="text", text=json.dumps({"answer": "B", "items": [3, 4], "p": 1}))])
    monkeypatch.setattr(llm, "anthropic_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    settings = settings_for("anthropic", "claude-sonnet-5-5", effort="medium")
    llm.run_batch(tmp_path, "b", settings)
    assert len(sent) == 2 and all("temperature" not in kw for kw in sent)
    llm.run_batch(tmp_path, "b", settings)                            # resume: nothing left to send
    assert len(sent) == 2
    llm.run_batch(tmp_path, "b", {**settings, "effort": "high"})       # a resumed batch on other settings is recorded
    side = json.loads(llm.backend_sidecar_path(tmp_path, "b").read_text())
    assert side["settings"] == settings and [r["settings"]["effort"] for r in side["later_settings"]] == ["high"]
    with pytest.raises(ValueError, match="refusing to mix backends"):
        llm.run_batch(tmp_path, "b", settings_for("openai_compat", "claude-sonnet-5-5", base_url="https://x",
                                                  key_env="K", response_format="json_object"))
    llm.run_batch(tmp_path, "b", settings_for("anthropic", "claude-haiku-5-5", effort="medium"))
    assert len(sent) == 2                                             # every line answered: nothing checked or sent
    assert json.loads(llm.backend_sidecar_path(tmp_path, "b").read_text())["reported_models"] == ["claude-sonnet-5-5"]
    assert [u["prompt_tokens"] for u in llm.read_jsonl(llm.usage_path(tmp_path, "b"))] == [7, 7]
    assert len(llm.collect(tmp_path, "b", "anthropic")) == 2
    assert {c["backend"] for c in llm.read_jsonl(tmp_path / "calls.jsonl")} == {"anthropic"}


def test_openai_compat_run_never_writes_or_prints_the_key(tmp_path, monkeypatch, capsys):
    """DeepInfra's path with urlopen stubbed: the key travels only in the Authorization header; it is
    in no file written and nothing printed. An HTTP error carries the server's body."""
    secret = "TESTKEY-not-a-real-key-0123456789"
    monkeypatch.setenv("NEURONS_API_KEY_TEST", secret)
    model = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    llm.write_requests(tmp_path, "b", [_req(0, model=model)])
    seen = []

    class Reply:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return io.BytesIO(json.dumps(self.body).encode())

        def __exit__(self, *a):
            return False

    def urlopen(http, timeout):
        seen.append((http.full_url, http.get_header("Authorization"), json.loads(http.data)))
        return Reply({"model": model, "usage": {"prompt_tokens": 11, "completion_tokens": 5},
                      "choices": [{"finish_reason": "stop",
                                   "message": {"content": json.dumps({"answer": "A", "items": [1, 2], "p": 0.5})}}]})
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    settings = settings_for("openai_compat", model, base_url="https://api.deepinfra.com/v1/openai",
                            key_env="NEURONS_API_KEY_TEST", response_format="json_object")
    llm.run_batch(tmp_path, "b", settings)
    url, auth, body = seen[0]
    assert url == "https://api.deepinfra.com/v1/openai/chat/completions" and auth == f"Bearer {secret}"
    assert body["response_format"] == {"type": "json_object"} and secret not in json.dumps(body)
    assert len(llm.collect(tmp_path, "b", "openai_compat")) == 1
    usage = llm.read_jsonl(llm.usage_path(tmp_path, "b"))[0]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["model"]) == (11, 5, model)
    assert all(secret not in f.read_text() for f in tmp_path.rglob("*") if f.is_file())
    out = capsys.readouterr()
    assert secret not in out.out and secret not in out.err

    def refuse(http, timeout):
        raise llm.urllib.error.HTTPError(http.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error": "unknown field"}'))
    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    llm.write_requests(tmp_path, "c", [_req(1, model=model)])
    with pytest.raises(RuntimeError, match="HTTP 400 .*unknown field") as e:
        llm.run_batch(tmp_path, "c", settings)
    assert secret not in str(e.value)


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


class Reply:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return io.BytesIO(json.dumps(self.body).encode())

    def __exit__(self, *a):
        return False


def stub_endpoint(fail: dict, delays: dict, log: list):
    """urlopen stand-in: the request named in `fail` gets its listed HTTP codes first; `delays` (s)
    make later requests finish before earlier ones."""
    lock = threading.Lock()

    def urlopen(http, timeout):
        body = json.loads(http.data)
        rid = body["messages"][1]["content"]
        with lock:
            codes = fail.get(rid, [])
            code = codes.pop(0) if codes else None
            log.append((rid, code))
        if code is not None:
            raise llm.urllib.error.HTTPError(http.full_url, code, "x", {}, io.BytesIO(b'{"error": "busy"}'))
        time.sleep(delays.get(rid, 0.0))
        return Reply({"model": MODEL, "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                      "choices": [{"finish_reason": "stop",
                                   "message": {"content": json.dumps({"answer": "A", "items": [1, 2], "p": 0.5})}}]})
    return urlopen


def deepinfra_like(tmp_path):
    return settings_for("openai_compat", MODEL, base_url="https://api.deepinfra.com/v1/openai",
                        key_env="NEURONS_API_KEY_TEST", response_format="json_schema")


def batch_of(tmp, name, n):
    reqs = [llm.make_request(f"judge:{name}:{i}", "judge", MODEL, 1.0, 100, "sys", f"user {i}", SCHEMA) for i in range(n)]
    llm.write_requests(tmp, name, reqs)
    return reqs


def test_concurrent_run_handles_out_of_order_answers_and_a_429(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURONS_API_KEY_TEST", "k")
    sleeps = []
    monkeypatch.setattr(llm, "backoff_sleep", sleeps.append)
    settings = deepinfra_like(tmp_path)
    results = {}
    for concurrency, where in ((8, tmp_path / "par"), (1, tmp_path / "seq")):
        reqs = batch_of(where, "b", 10)
        log = []
        delays = {f"user {i}": (10 - i) * 0.01 for i in range(10)}     # later requests answer first
        monkeypatch.setattr(llm.urllib.request, "urlopen", stub_endpoint({"user 3": [429]}, delays, log))
        llm.run_batch(where, "b", settings, concurrency=concurrency)
        order = [r["id"] for r in llm.read_jsonl(llm.responses_path(where, "b"))]
        attempts = {u["id"]: u["attempts"] for u in llm.read_jsonl(llm.usage_path(where, "b"))}
        assert attempts == {r["id"]: 2 if r["id"] == "judge:b:3" else 1 for r in reqs}
        results[concurrency] = (llm.collect(where, "b", "openai_compat"), order,
                                json.loads(llm.backend_sidecar_path(where, "b").read_text())["reported_models"])
    assert sleeps == [2.0, 2.0]                                       # one backoff per run
    assert results[8][0] == results[1][0] and results[8][2] == results[1][2] == [MODEL]
    assert results[8][1] != [f"judge:b:{i}" for i in range(10)]       # answers arrived out of order
    assert results[1][1] == [f"judge:b:{i}" for i in range(10)]       # sequential: retried in place, in order


def test_retry_gives_up_after_six_attempts_naming_the_id_and_keeps_finished_answers(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURONS_API_KEY_TEST", "k")
    sleeps = []
    monkeypatch.setattr(llm, "backoff_sleep", sleeps.append)
    batch_of(tmp_path, "b", 4)
    log = []
    monkeypatch.setattr(llm.urllib.request, "urlopen", stub_endpoint({"user 2": [503] * 6}, {}, log))
    with pytest.raises(RuntimeError, match=r"judge:b:2: gave up after 6 attempts: .*HTTP 503"):
        llm.run_batch(tmp_path, "b", deepinfra_like(tmp_path), concurrency=1)
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0]
    kept = {r["id"] for r in llm.read_jsonl(llm.responses_path(tmp_path, "b"))}
    assert "judge:b:2" not in kept and {"judge:b:0", "judge:b:1"} <= kept
    batch_of(tmp_path, "c", 1)
    monkeypatch.setattr(llm.urllib.request, "urlopen", stub_endpoint({"user 0": [400]}, {}, log))
    with pytest.raises(RuntimeError, match=r"HTTP 400"):              # not retryable: one attempt, no sleep
        llm.run_batch(tmp_path, "c", deepinfra_like(tmp_path), concurrency=4)
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0]


def test_run_many_answers_every_batch_in_one_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEURONS_API_KEY_TEST", "k")
    monkeypatch.setattr(llm.urllib.request, "urlopen", stub_endpoint({}, {}, []))
    settings = tmp_path / "s.json"
    settings.write_text(json.dumps(deepinfra_like(tmp_path)))
    for name in ("a", "b"):
        batch_of(tmp_path, name, 3)
    llm.main(["run-many", "--explain", str(tmp_path), "--batches", "a,b", "--settings", str(settings), "--concurrency", "2"])
    assert all(len(llm.collect(tmp_path, name, "openai_compat")) == 3 for name in ("a", "b"))
    assert capsys.readouterr().out.count("responses") == 2


def test_call_anthropic_raises_on_refusal():
    req = _req(0, model="claude-opus-5-5")
    msg = SimpleNamespace(stop_reason="refusal", model="claude-opus-5-5", content=[])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg))
    with pytest.raises(RuntimeError, match="refusal"):
        llm.call_anthropic(client, req, "high")


SETTINGS_DIR = Path(llm.__file__).parent / "settings"


@pytest.mark.parametrize("name,refusal", [("deepinfra_opus_explainer.json", "Opus is not called through the API"),
                                          ("deepinfra_opus_explainer_writer.json", "retired")])
def test_settings_naming_opus_are_refused(name, refusal):
    with pytest.raises(ValueError, match=refusal) as e:
        llm.load_settings(SETTINGS_DIR / name)
    assert name in str(e.value)


@pytest.mark.parametrize("name,model,roles", [
    ("deepinfra_sonnet_explainer.json", "anthropic/claude-sonnet-5-5", ("explainer", "second_reader")),
    ("deepinfra_flash_second_reader.json", MODEL, llm.ROLES),
    ("deepinfra.json", MODEL, llm.ROLES)])
def test_non_opus_settings_load_and_a_run_refuses_a_batch_prepared_with_another_model(tmp_path, name, model, roles):
    s = llm.load_settings(SETTINGS_DIR / name)
    assert {r: s["models"][r] for r in llm.ROLES} == {r: model if r in roles else MODEL for r in llm.ROLES}
    assert (s["base_url"], s["key_env"], s["temperature"], s["response_format"]) == \
        ("https://api.deepinfra.com/v1/openai", "NEURONS_API_KEY_1", 1.0, "json_schema")
    other = "qwen/other-model"
    llm.write_requests(tmp_path, "d2-explainer", [llm.make_request("explainer:L00N0+:0", "explainer", other, 1.0, 100,
                                                                   "sys", "user", SCHEMA)])
    with pytest.raises(ValueError, match=r"model or temperature differs from the settings for \['explainer:L00N0\+:0'\]"):
        llm.run_batch(tmp_path, "d2-explainer", s)                    # refused before any call or key read


def test_opus_is_never_called_through_an_api(tmp_path, monkeypatch):
    """SPEC_D1 §2.2 model policy (2026-10-20): settings or requests naming Opus are refused before any
    request is sent, on both API backends; a request file never names a provider-routed Opus id; a
    non-Opus Anthropic id (Sonnet) passes."""
    sent = []
    monkeypatch.setenv("NEURONS_API_KEY_TEST", "k")
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda http, timeout: sent.append(http) or Reply(
        {"model": json.loads(http.data)["model"], "usage": {"prompt_tokens": 3, "completion_tokens": 2},
         "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"answer": "A", "items": [1, 2], "p": 0.5})}}]}))
    with pytest.raises(ValueError, match=r"explainer:L00N0\+:0: model 'anthropic/claude-opus-5-5': Opus is not called"):
        llm.make_request("explainer:L00N0+:0", "explainer", "anthropic/claude-opus-5-5", 1.0, 100, "s", "u", SCHEMA)
    opus = settings_for("openai_compat", "anthropic/Claude-Opus-5-5", base_url="https://api.example/v1",
                        key_env="NEURONS_API_KEY_TEST", response_format="json_schema")
    llm.write_requests(tmp_path, "a", [_req(0, model=MODEL)])
    with pytest.raises(ValueError, match=r"settings \(explainer\): model 'anthropic/Claude-Opus-5-5': Opus is not called"):
        llm.run_batch(tmp_path, "a", opus)
    bare = settings_for("anthropic", "claude-opus-5-5", effort="high")    # the Anthropic API's own id
    llm.write_requests(tmp_path, "b", [_req(0, model="claude-opus-5-5")])  # allowed in a file, for the manual backend
    with pytest.raises(ValueError, match=r"model 'claude-opus-5-5': Opus is not called"):
        llm.run_batch(tmp_path, "b", bare)
    assert sent == [] and not llm.backend_sidecar_path(tmp_path, "b").exists()
    sonnet = settings_for("openai_compat", "anthropic/claude-sonnet-5-5", base_url="https://api.example/v1",
                          key_env="NEURONS_API_KEY_TEST", response_format="json_schema")
    llm.write_requests(tmp_path, "c", [_req(0, model="anthropic/claude-sonnet-5-5")])
    llm.run_batch(tmp_path, "c", sonnet)
    assert len(sent) == 1 and len(llm.collect(tmp_path, "c", "openai_compat")) == 1


def test_a_provider_decline_is_an_empty_answer_and_other_finish_reasons_raise(tmp_path, monkeypatch):
    req = _req(0, model=MODEL)
    for reason in ("content_filter", "refusal"):
        monkeypatch.setattr(llm.urllib.request, "urlopen", lambda http, timeout, r=reason: Reply(
            {"model": MODEL, "usage": {"prompt_tokens": 3, "completion_tokens": 0},
             "choices": [{"finish_reason": r, "message": {"content": None}}]}))
        response, usage = llm.call_openai_compat(deepinfra_like(tmp_path), "k", req)
        assert response["text"] == "" and usage["finish_reason"] == reason
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda http, timeout: Reply(
        {"model": MODEL, "usage": {"prompt_tokens": 3, "completion_tokens": 100},
         "choices": [{"finish_reason": "length", "message": {"content": "{"}}]}))
    with pytest.raises(RuntimeError, match="finish_reason 'length'"):
        llm.call_openai_compat(deepinfra_like(tmp_path), "k", req)
    assert llm.decline_text({"role": "writer", "finish_reason": "content_filter", "reason": "x", "attempts": 3}) == \
        "writer declined (provider content filter, 3 attempts)"


def test_mixed_backend_logs_each_rows_backend_and_refuses_manual_rows_elsewhere(tmp_path):
    reqs = [_req(0), _req(1)]
    llm.write_requests(tmp_path, "b", reqs)
    ok = json.dumps({"answer": "A", "items": [1, 2], "p": 0})
    _respond(tmp_path, "b", [(reqs[0]["id"], ok)])                                   # answered by the API
    llm.backend_sidecar_path(tmp_path, "b").write_text(json.dumps({"backend": "openai_compat"}))
    llm.append_jsonl(llm.responses_path(tmp_path, "b"),
                     [{"id": reqs[1]["id"], "model": "m-1", "text": ok, "utc": "2026-10-21T00:00:00Z", "backend": "manual"}])
    with pytest.raises(ValueError, match="row says backend 'manual'"):            # an API collect refuses the manual row
        llm.collect(tmp_path, "b", "openai_compat")
    out = llm.collect(tmp_path, "b", "mixed")
    assert set(out) == {reqs[0]["id"], reqs[1]["id"]}
    logged = {r["id"]: r["backend"] for r in llm.read_jsonl(tmp_path / "calls.jsonl")}
    assert logged == {reqs[0]["id"]: "openai_compat", reqs[1]["id"]: "manual"}
    # a mixed batch without a sidecar cannot attribute a bare row
    llm.write_requests(tmp_path, "c", [reqs[0]])
    _respond(tmp_path, "c", [(reqs[0]["id"], ok)])
    with pytest.raises(ValueError, match="no backend sidecar"):
        llm.collect(tmp_path, "c", "mixed")
    with pytest.raises(ValueError, match="unknown backend"):
        llm._validate(tmp_path, "c", "nonsense", None)
