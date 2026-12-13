"""Phase 8 - Groq LLM client (Free plan only). Sends messages, returns the RAW response.

  * API key: environment variable named in config/system_config.json (GROQ_API_KEY).
    If it is not set, a local .env file (KEY=VALUE lines) is checked. Never hardcoded.
  * Models: llm.primary_model; llm.backup_model is tried only if the primary is unavailable.
  * No output parsing, JSON validation or classification here.
  * Standard library only (urllib), so no new dependency.

Send the sample transaction (makes ONE real call; needs your key):
    python src\\reasoning\\llm_client.py data\\test_cases\\sample_transaction.json
Optional: --prompt-version 0.2   (default: version in config, 0.1)
          --out answer.txt       (save the raw model response only)
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = PROJECT_ROOT / "config" / "system_config.json"
ENV_FILE = PROJECT_ROOT / ".env"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_AUTO_WAIT_SECONDS = 60  # longer rate-limit waits are reported, not slept through


# ----------------------------------------------------------------------------
# Errors (all are LLMError, so callers can catch one type)
# ----------------------------------------------------------------------------
class LLMError(Exception):
    """Base class for LLM client problems."""


class LLMConfigError(LLMError):
    """config/system_config.json is missing or incomplete."""


class MissingApiKeyError(LLMError):
    """No API key was found."""


class LLMAuthError(LLMError):
    """Groq rejected the API key."""


class LLMRateLimitError(LLMError):
    """Free-plan rate/quota limit reached. retry_after_seconds may be None."""

    def __init__(self, message, retry_after_seconds=None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class LLMModelUnavailableError(LLMError):
    """The requested model is not available to this account."""


class LLMRequestError(LLMError):
    """Any other HTTP error from Groq."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class LLMConnectionError(LLMError):
    """Could not reach Groq (network, firewall, timeout)."""


class LLMResponseError(LLMError):
    """Groq answered, but the body was not usable."""


# ----------------------------------------------------------------------------
# Config and API key
# ----------------------------------------------------------------------------
def load_llm_config(config_path=CONFIG_PATH):
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)["llm"]
    except (OSError, json.JSONDecodeError, KeyError) as err:
        raise LLMConfigError(f"Cannot read the 'llm' section of {config_path}: {err}")
    if cfg.get("provider") != "groq":
        raise LLMConfigError("config llm.provider must be 'groq'.")
    for key in ("primary_model", "api_key_env_var"):
        if not cfg.get(key):
            raise LLMConfigError(f"config llm.{key} is missing.")
    return {"primary_model": cfg["primary_model"],
            "backup_model": cfg.get("backup_model") or None,
            "api_key_env_var": cfg["api_key_env_var"],
            "temperature": cfg.get("temperature", 0)}


def get_api_key(env_var, env_file=None):
    """Environment variable first, then a local .env file. Never printed or logged."""
    key = os.environ.get(env_var, "").strip()
    if key:
        return key
    path = Path(ENV_FILE if env_file is None else env_file)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == env_var and value.strip().strip("\"'"):
                return value.strip().strip("\"'")
    raise MissingApiKeyError(
        f"No API key found. Set the {env_var} environment variable "
        f"(Windows, current window:  set {env_var}=your_key) or add {env_var}=your_key "
        f"to the .env file in the project root. Use a Groq Free plan key.")


# ----------------------------------------------------------------------------
# One HTTP call
# ----------------------------------------------------------------------------
def _http_error(err, model):
    """Turn an HTTPError into a clear LLMError (the key is never included)."""
    status = err.code
    try:
        info = json.loads(err.read().decode("utf-8", errors="replace")).get("error", {})
    except (ValueError, AttributeError):
        info = {}
    message = str(info.get("message") or err.reason or "")[:300]
    code = str(info.get("code") or "")

    if status == 404 or code.startswith("model_"):
        return LLMModelUnavailableError(
            f"Model '{model}' is not available to this account (HTTP {status}). {message}")
    if status in (401, 403):
        return LLMAuthError(f"Groq rejected the API key (HTTP {status}). "
                            f"Check that the key is correct and active. {message}")
    if status == 429:
        try:
            wait = float(err.headers.get("Retry-After"))
        except (TypeError, ValueError, AttributeError):
            wait = None
        when = (f"Retry after about {int(wait)} seconds, when the limit resets."
                if wait is not None else "Retry later, after the limit resets.")
        return LLMRateLimitError(
            f"Groq rate/quota limit reached for '{model}' (Free plan limits apply). "
            f"{when} Groq said: {message}", retry_after_seconds=wait)
    return LLMRequestError(f"Groq returned HTTP {status}: {message}", status=status)


def _post(model, messages, api_key, temperature, timeout, opener):
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": temperature}).encode("utf-8")
    request = urllib.request.Request(GROQ_URL, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "crid-grounded-audit/0.1",   # Groq may block the default Python agent
    })
    try:
        with opener(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        raise _http_error(err, model)
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise LLMConnectionError(
            f"Could not reach Groq ({err}). Check your internet connection or firewall.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise LLMResponseError("Groq returned a response that is not valid JSON.")


def _extract(data):
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMResponseError("Groq response has no choices[0].message.content.")
    if not isinstance(content, str) or not content.strip():
        raise LLMResponseError(
            f"Groq returned an empty answer (finish_reason={choice.get('finish_reason')}).")
    return content, choice.get("finish_reason")


def _call_model(model, messages, api_key, temperature, timeout, max_retries, sleep, opener):
    """One model, with a short automatic wait-and-retry on rate limits."""
    attempts = 0
    while True:
        attempts += 1
        try:
            return _post(model, messages, api_key, temperature, timeout, opener), attempts
        except LLMRateLimitError as err:
            wait = err.retry_after_seconds
            if attempts > max_retries or wait is None or wait > MAX_AUTO_WAIT_SECONDS:
                raise
            sleep(wait)


# ----------------------------------------------------------------------------
# Public function
# ----------------------------------------------------------------------------
def call_llm(messages, model=None, config=None, api_key=None, env_file=None,
             timeout=60, max_retries=2, sleep=time.sleep, opener=None):
    """Send messages to Groq and return the raw response.

    messages: list of {"role", "content"} dicts, or the dict from build_messages().
    model:    use exactly this model (no backup). Default: primary, then backup if the
              primary is unavailable.
    Raises an LLMError subclass on any problem.
    """
    if isinstance(messages, dict) and "messages" in messages:
        messages = messages["messages"]
    if (not isinstance(messages, list) or not messages
            or not all(isinstance(m, dict) and m.get("role") and str(m.get("content", "")).strip()
                       for m in messages)):
        raise LLMError("messages must be a non-empty list of {role, content} items.")

    cfg = config or load_llm_config()
    api_key = api_key or get_api_key(cfg["api_key_env_var"], env_file)
    opener = opener or urllib.request.urlopen
    models = [model] if model else [m for m in (cfg["primary_model"], cfg["backup_model"]) if m]

    skipped = []
    for name in models:
        started = time.monotonic()
        try:
            data, attempts = _call_model(name, messages, api_key, cfg["temperature"],
                                         timeout, max_retries, sleep, opener)
        except LLMModelUnavailableError as err:
            skipped.append({"model": name, "reason": str(err)})
            continue
        content, finish_reason = _extract(data)
        return {
            "model_requested": models[0],
            "model_used": name,
            "fallback_used": name != models[0],
            "skipped_models": skipped,
            "raw_model_response": content,
            "finish_reason": finish_reason,
            "usage": data.get("usage"),
            "response_id": data.get("id"),
            "attempts": attempts,
            "latency_seconds": round(time.monotonic() - started, 3),
            "raw_response": data,
        }
    raise LLMModelUnavailableError(
        "No configured model is available: " + " | ".join(s["reason"] for s in skipped))


def _take_option(args, flag):
    """Remove '--flag value' from args. Returns (remaining_args, value or None)."""
    if flag not in args:
        return args, None
    i = args.index(flag)
    if i + 1 >= len(args):
        raise ValueError(f"{flag} needs a value")
    return args[:i] + args[i + 2:], args[i + 1]


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = list(sys.argv[1:] if argv is None else argv)
    usage = ("Usage: python src\\reasoning\\llm_client.py <transaction.json> "
             "[--prompt-version 0.2] [--out answer.txt]")
    try:
        args, prompt_version = _take_option(args, "--prompt-version")
        args, out_file = _take_option(args, "--out")
    except ValueError as err:
        print(f"ERROR: {err}\n{usage}", file=sys.stderr)
        return 1
    if len(args) != 1:
        print(usage)
        return 1
    from src.knowledge_selection.direct_mapping import MappingError
    from src.knowledge_selection.select_knowledge import SelectionError, select_context
    from src.reasoning.context_builder import ContextError
    from src.reasoning.prompt_builder import PromptError, build_messages
    from src.reasoning.schemas import TransactionError, load_transaction_file
    try:
        transaction = load_transaction_file(args[0]).to_dict()
        package = build_messages(transaction, select_context(transaction),
                                version=prompt_version)
        result = call_llm(package)
    except LLMRateLimitError as err:
        print(f"RATE LIMIT: {err}", file=sys.stderr)
        return 1
    except (LLMError, TransactionError, MappingError, SelectionError,
            ContextError, PromptError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Model used: {result['model_used']} (fallback: {result['fallback_used']}); "
          f"prompt v{package['prompt_version']}; usage: {result['usage']}")
    print("\n===== RAW MODEL RESPONSE =====")
    print(result["raw_model_response"])
    if out_file:
        try:
            Path(out_file).write_text(result["raw_model_response"], encoding="utf-8")
        except OSError as err:
            print(f"ERROR: could not save {out_file}: {err}", file=sys.stderr)
            return 1
        print(f"\nSaved raw response to {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
