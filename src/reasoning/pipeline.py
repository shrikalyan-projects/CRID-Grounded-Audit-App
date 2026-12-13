"""Phase 10 - end-to-end pipeline: transaction -> CRID selection -> prompt -> Groq ->
validation -> run record (logs/runs.jsonl).

  * ONE Groq call per run. No retries and no automatic repair of invalid output.
  * Defaults to prompt v0.2 (the version with the JSON output instructions).
  * Every run that passes transaction validation is logged: VALID, INVALID or LLM_ERROR.
    An invalid transaction input raises TransactionError and is NOT logged.
  * API keys are redacted from messages and from the log.

Run (project root):
    python src\\reasoning\\pipeline.py data\\test_cases\\sample_transaction.json
    python src\\reasoning\\pipeline.py data\\test_cases\\sample_transaction.json --prompt-version 0.1
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import experiment_logger as logger  # noqa: E402
from src.knowledge_selection.direct_mapping import (  # noqa: E402
    MappingError, load_mapping, load_release)
from src.knowledge_selection.select_knowledge import (  # noqa: E402
    SelectionError, select_context)
from src.reasoning.context_builder import ContextError  # noqa: E402
from src.reasoning.llm_client import (  # noqa: E402
    LLMError, LLMRateLimitError, _take_option, call_llm, get_api_key, load_llm_config)
from src.reasoning.output_validator import (  # noqa: E402
    OutputParseError, parse_json, validate_for_run)
from src.reasoning.prompt_builder import PromptError, build_messages  # noqa: E402
from src.reasoning.schemas import (  # noqa: E402
    TransactionError, load_transaction_file, parse_transaction)

PIPELINE_PROMPT_VERSION = "0.2"


def _known_secrets(cfg):
    """The API key (if one is set), so it can be redacted from messages and the log."""
    var = (cfg or {}).get("api_key_env_var", "GROQ_API_KEY")
    try:
        return [get_api_key(var)]
    except LLMError:
        return []


def run_assessment(transaction, prompt_version=PIPELINE_PROMPT_VERSION, log_path=None,
                   llm=None, release=None, mapping=None, config=None):
    """Run one transaction through the whole pipeline and log it. Returns the run record.

    transaction: dict in the Phase 5 schema.
    llm:         function(package, config=...) -> result; default is the Groq client.
    """
    tx = parse_transaction(transaction).to_dict()        # TransactionError: raised, not logged
    release = release or load_release()
    mapping = mapping if mapping is not None else load_mapping(release=release)
    selection = select_context(tx, release, mapping)
    package = build_messages(tx, selection, version=prompt_version)
    llm = llm or call_llm

    now = datetime.now(timezone.utc)
    result = cfg = validation = llm_error = None
    try:
        cfg = config or load_llm_config()
        result = llm(package, config=cfg)                # the single Groq call
    except LLMError as err:
        llm_error = {"type": type(err).__name__, "message": str(err),
                     "retry_after_seconds": getattr(err, "retry_after_seconds", None)}
    secrets = _known_secrets(cfg)
    if llm_error:
        llm_error["message"] = logger.scrub(llm_error["message"], secrets)

    raw_answer = parsed = None
    if result is not None:
        raw_answer = result["raw_model_response"]
        validation = validate_for_run(raw_answer, tx, selection, release)
        if validation["valid"]:
            parsed = validation["output"]
        else:
            try:
                parsed = parse_json(raw_answer)          # kept for debugging only
            except OutputParseError:
                parsed = None
        status = "VALID" if validation["valid"] else "INVALID"
    else:
        status = "LLM_ERROR"

    record = {
        "run_id": logger.new_run_id(now),
        "timestamp": now.isoformat(timespec="seconds"),
        "transaction_id": tx["transaction_id"],
        "transaction_type": tx["transaction_type"],
        "crid_version": selection["crid_version"],
        "prompt_version": package["prompt_version"],
        "system_prompt_sha256": package["system_prompt_sha256"],
        "model_requested": result["model_requested"] if result else (cfg or {}).get("primary_model"),
        "model_name": result["model_used"] if result else None,
        "model_version_if_available": (result["raw_response"].get("system_fingerprint")
                                       if result else None),
        "fallback_used": result["fallback_used"] if result else None,
        "model_randomness_setting": {"temperature": (cfg or {}).get("temperature")},
        "knowledge_selection_method": selection["selection_method"],
        "retrieval_settings": selection["retrieval_settings"],
        "supplied_crid_ids": selection["crid_ids"],
        "selection_trace": selection["trace"],
        "raw_input": tx,
        "raw_model_response": raw_answer,
        "parsed_response": parsed,
        "validation_status": status,
        "error_code_if_any": validation["error_codes"] if validation else [],
        "issues": validation["issues"] if validation else [],
        "llm_error": llm_error,
        "latency": result["latency_seconds"] if result else None,
        "token_usage": result["usage"] if result else None,
    }
    logger.append_record(record, log_path, secrets)
    return record


def format_summary(record, log_path):
    lines = [f"Run {record['run_id']}"]
    if record["validation_status"] == "LLM_ERROR":
        lines.append("Status: LLM_ERROR")
    elif record["validation_status"] == "VALID":
        out = record["parsed_response"]
        lines.append(f"Status: VALID | Classification: {out['classification']} | "
                     f"CRID: {', '.join(out['relevant_crid']) or 'none'}")
    else:
        lines.append(f"Status: INVALID ({', '.join(record['error_code_if_any'])})")
        lines += [f"  [{i['error_code']}] {i['code']} - {i['field']}: {i['message']}"
                  for i in record["issues"]]
    lines.append(f"Model: {record['model_name'] or record['model_requested']} | "
                 f"CRID v{record['crid_version']} | prompt v{record['prompt_version']}")
    lines.append(f"Logged to {log_path}")
    return lines


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = list(sys.argv[1:] if argv is None else argv)
    usage = "Usage: python src\\reasoning\\pipeline.py <transaction.json> [--prompt-version 0.2]"
    try:
        args, version = _take_option(args, "--prompt-version")
    except ValueError as err:
        print(f"ERROR: {err}\n{usage}", file=sys.stderr)
        return 1
    if len(args) != 1:
        print(usage)
        return 1
    try:
        transaction = load_transaction_file(args[0]).to_dict()
        record = run_assessment(transaction, version or PIPELINE_PROMPT_VERSION)
    except (TransactionError, MappingError, SelectionError, ContextError,
            PromptError, logger.LogError) as err:
        print(f"ERROR: {logger.scrub(str(err))}", file=sys.stderr)
        return 1

    print("\n".join(format_summary(record, logger.DEFAULT_LOG_PATH)))
    if record["validation_status"] == "LLM_ERROR":
        err = record["llm_error"]
        label = "RATE LIMIT" if err["type"] == LLMRateLimitError.__name__ else "ERROR"
        print(f"{label}: {err['message']}", file=sys.stderr)
        return 1
    return 0 if record["validation_status"] == "VALID" else 2


if __name__ == "__main__":
    sys.exit(main())
