"""Phase 8 tests - all mocked, no real API calls. Run from project root: python -m pytest tests"""
import io
import json
import urllib.error
import urllib.request

import pytest

from src.reasoning import llm_client
from src.reasoning.llm_client import (GROQ_URL, LLMAuthError, LLMConfigError,
                                      LLMConnectionError, LLMError, LLMModelUnavailableError,
                                      LLMRateLimitError, LLMRequestError, LLMResponseError,
                                      MissingApiKeyError, call_llm, get_api_key,
                                      load_llm_config, main)

CFG = {"primary_model": "p-model", "backup_model": "b-model",
       "api_key_env_var": "TEST_KEY_VAR", "temperature": 0}
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("real network call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")  # never read a real .env


class FakeResponse:
    def __init__(self, body):
        self._b = body if isinstance(body, bytes) else json.dumps(body).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ok(content="hello"):
    return FakeResponse({"id": "r1", "usage": {"total_tokens": 10},
                         "choices": [{"message": {"role": "assistant", "content": content},
                                      "finish_reason": "stop"}]})


def http_error(status, message="boom", code=None, retry_after=None):
    body = json.dumps({"error": {"message": message, "code": code}}).encode()
    hdrs = {"Retry-After": str(retry_after)} if retry_after is not None else {}
    return urllib.error.HTTPError(GROQ_URL, status, "err", hdrs, io.BytesIO(body))


class FakeOpener:
    def __init__(self, *items):
        self.items, self.requests, self.models = list(items), [], []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        self.models.append(json.loads(request.data)["model"])
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def run(*items, **kw):
    opener = FakeOpener(*items)
    kw.setdefault("sleep", lambda s: None)
    return call_llm(MSGS, config=CFG, api_key="test-key", opener=opener, **kw), opener


# ---- success ----
def test_success_returns_raw_response_and_sends_correct_request():
    out, op = run(ok("raw text"))
    assert out["raw_model_response"] == "raw text" and out["model_used"] == "p-model"
    assert out["fallback_used"] is False and out["attempts"] == 1
    assert out["usage"] == {"total_tokens": 10} and out["response_id"] == "r1"
    assert out["raw_response"]["choices"][0]["finish_reason"] == "stop"
    req = op.requests[0]
    headers = {k.lower(): v for k, v in req.header_items()}
    assert req.full_url == GROQ_URL and req.get_method() == "POST"
    assert headers["authorization"] == "Bearer test-key" and "user-agent" in headers
    assert json.loads(req.data) == {"model": "p-model", "messages": MSGS, "temperature": 0}


def test_accepts_prompt_builder_package():
    op = FakeOpener(ok())
    call_llm({"prompt_version": "0.1", "messages": MSGS}, config=CFG, api_key="k", opener=op)
    assert json.loads(op.requests[0].data)["messages"] == MSGS


def test_explicit_model_has_no_fallback():
    op = FakeOpener(http_error(404, code="model_not_found"))
    with pytest.raises(LLMModelUnavailableError):
        call_llm(MSGS, model="x-model", config=CFG, api_key="k", opener=op)
    assert op.models == ["x-model"]


# ---- API key ----
def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("TEST_KEY_VAR", raising=False)
    with pytest.raises(MissingApiKeyError, match="TEST_KEY_VAR"):
        call_llm(MSGS, config=CFG, opener=FakeOpener())


def test_key_from_env_then_dotenv(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text('# c\nOTHER=1\nTEST_KEY_VAR="from-file"\n', encoding="utf-8")
    monkeypatch.delenv("TEST_KEY_VAR", raising=False)
    assert get_api_key("TEST_KEY_VAR", env) == "from-file"
    monkeypatch.setenv("TEST_KEY_VAR", "from-env")
    assert get_api_key("TEST_KEY_VAR", env) == "from-env"       # env var wins
    monkeypatch.delenv("TEST_KEY_VAR")
    env.write_text("TEST_KEY_VAR=\n", encoding="utf-8")         # blank value = missing
    with pytest.raises(MissingApiKeyError):
        get_api_key("TEST_KEY_VAR", env)


def test_call_uses_env_key(monkeypatch):
    monkeypatch.setenv("TEST_KEY_VAR", "env-key")
    op = FakeOpener(ok())
    call_llm(MSGS, config=CFG, opener=op)
    assert dict(op.requests[0].header_items())["Authorization"] == "Bearer env-key"


# ---- errors ----
def test_auth_error_does_not_leak_key():
    with pytest.raises(LLMAuthError) as e:
        call_llm(MSGS, config=CFG, api_key="SECRET-KEY-123",
                 opener=FakeOpener(http_error(401, "Invalid API Key")))
    assert "SECRET-KEY-123" not in str(e.value) and "401" in str(e.value)


def test_rate_limit_short_wait_retries_then_succeeds():
    waits = []
    out, op = run(http_error(429, "slow down", retry_after=5), ok(), sleep=waits.append)
    assert waits == [5.0] and out["attempts"] == 2 and out["raw_model_response"] == "hello"


def test_rate_limit_long_wait_is_reported_not_slept():
    waits = []
    with pytest.raises(LLMRateLimitError) as e:
        run(http_error(429, "daily limit", retry_after=3600), sleep=waits.append)
    assert waits == [] and e.value.retry_after_seconds == 3600
    assert "3600" in str(e.value) and "limit resets" in str(e.value)


def test_rate_limit_without_retry_header_and_exhausted_retries():
    with pytest.raises(LLMRateLimitError, match="Retry later"):
        run(http_error(429, "limit"))
    with pytest.raises(LLMRateLimitError):
        run(*[http_error(429, "limit", retry_after=1)] * 3, max_retries=2)


def test_backup_model_used_when_primary_unavailable():
    out, op = run(http_error(404, "no such model", code="model_not_found"), ok("from backup"))
    assert out["model_used"] == "b-model" and out["fallback_used"] is True
    assert out["skipped_models"][0]["model"] == "p-model" and op.models == ["p-model", "b-model"]


def test_no_model_available():
    with pytest.raises(LLMModelUnavailableError, match="No configured model"):
        run(http_error(404), http_error(403, code="model_permission_blocked_org"))


def test_other_http_error_has_status():
    with pytest.raises(LLMRequestError) as e:
        run(http_error(500, "server broke"))
    assert e.value.status == 500 and "server broke" in str(e.value)


def test_connection_and_timeout_errors():
    with pytest.raises(LLMConnectionError, match="internet"):
        run(urllib.error.URLError("no route"))
    with pytest.raises(LLMConnectionError):
        run(TimeoutError("timed out"))


@pytest.mark.parametrize("body", [b"not json", {"id": "x"}, {"choices": []},
                                  {"choices": [{"message": {"content": "  "},
                                                "finish_reason": "length"}]}])
def test_unusable_response_bodies(body):
    with pytest.raises(LLMResponseError):
        run(FakeResponse(body))


@pytest.mark.parametrize("bad", [[], None, "text", [{"role": "user"}], [{"content": "x"}]])
def test_invalid_messages(bad):
    with pytest.raises(LLMError, match="messages"):
        call_llm(bad, config=CFG, api_key="k", opener=FakeOpener())


# ---- config ----
def test_real_config_loads():
    cfg = load_llm_config()
    assert cfg["primary_model"] == "openai/gpt-oss-120b"
    assert cfg["backup_model"] == "openai/gpt-oss-20b" and cfg["api_key_env_var"] == "GROQ_API_KEY"


def test_bad_config(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"llm": {"provider": "other"}}), encoding="utf-8")
    with pytest.raises(LLMConfigError, match="groq"):
        load_llm_config(p)
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(LLMConfigError):
        load_llm_config(p)
    with pytest.raises(LLMConfigError):
        load_llm_config(tmp_path / "missing.json")


# ---- CLI (call_llm mocked) ----
SAMPLE = "data/test_cases/sample_transaction.json"


def test_cli_success_and_errors(monkeypatch, capsys):
    pkg_seen = {}

    def fake(package, **kw):
        pkg_seen.update(package)
        return {"model_used": "p-model", "fallback_used": False, "usage": {"x": 1},
                "raw_model_response": "RAW OUTPUT"}
    monkeypatch.setattr(llm_client, "call_llm", fake)
    assert main([SAMPLE]) == 0
    assert "RAW OUTPUT" in capsys.readouterr().out
    assert [m["role"] for m in pkg_seen["messages"]] == ["system", "user"]

    def limited(package, **kw):
        raise LLMRateLimitError("limit hit", 30)
    monkeypatch.setattr(llm_client, "call_llm", limited)
    assert main([SAMPLE]) == 1 and "RATE LIMIT" in capsys.readouterr().err
    assert main([]) == 1
    assert main(["nope.json"]) == 1
