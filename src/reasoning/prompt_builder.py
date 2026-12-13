"""Phase 7 - prompt builder: version-controlled system prompt + evidence package.

The prompt file lives in prompts/system_prompt_v<version>.txt. The default version is
"prompt_version" in config/system_config.json.

Preview (project root):
    python src\\reasoning\\prompt_builder.py data\\test_cases\\sample_transaction.json
"""

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.reasoning.context_builder import ContextError, build_context  # noqa: E402

PROMPT_DIR = PROJECT_ROOT / "prompts"
CONFIG_PATH = PROJECT_ROOT / "config" / "system_config.json"


class PromptError(Exception):
    """Prompt file or config problem (message is shown to the user)."""


def default_prompt_version(config_path=CONFIG_PATH):
    try:
        with open(config_path, encoding="utf-8") as f:
            return str(json.load(f)["prompt_version"])
    except (OSError, json.JSONDecodeError, KeyError) as err:
        raise PromptError(f"Cannot read 'prompt_version' from {config_path}: {err}")


def load_system_prompt(version=None, prompt_dir=PROMPT_DIR):
    """Return (prompt_text, version)."""
    version = version or default_prompt_version()
    path = Path(prompt_dir) / f"system_prompt_v{version}.txt"
    if not path.exists():
        raise PromptError(f"System prompt not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise PromptError(f"System prompt is empty: {path}")
    return text, version


def build_messages(transaction, selection, version=None, prompt_dir=PROMPT_DIR):
    """Return the messages for the LLM plus the prompt version and hash (for run logs)."""
    system_text, version = load_system_prompt(version, prompt_dir)
    return {
        "prompt_version": version,
        "system_prompt_sha256": hashlib.sha256(system_text.encode("utf-8")).hexdigest(),
        "messages": [{"role": "system", "content": system_text},
                     {"role": "user", "content": build_context(transaction, selection)}],
    }


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: python src\\reasoning\\prompt_builder.py <transaction.json>")
        return 1
    from src.knowledge_selection.direct_mapping import MappingError
    from src.knowledge_selection.select_knowledge import SelectionError, select_context
    from src.reasoning.schemas import TransactionError, load_transaction_file
    try:
        transaction = load_transaction_file(args[0]).to_dict()
        package = build_messages(transaction, select_context(transaction))
    except (TransactionError, MappingError, SelectionError, ContextError, PromptError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Prompt version: {package['prompt_version']}  "
          f"(sha256 {package['system_prompt_sha256'][:12]}...)")
    for m in package["messages"]:
        print(f"\n===== {m['role'].upper()} =====\n{m['content']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
