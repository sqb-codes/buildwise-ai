import logging
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def get_required_env(variable_name: str) -> str:
    value = os.getenv(variable_name)
    
    if not value:
        raise ValueError(f"Missing environment variable: {variable_name}")
    
    return value


def get_int_env(variable_name: str, default: int, minimum: int = 1) -> int:
    raw_value = os.getenv(variable_name, str(default))

    try:
        value = int(raw_value)
    except ValueError:
        raise ValueError(f"{variable_name} must be an integer, got {raw_value!r}") from None

    if value < minimum:
        raise ValueError(f"{variable_name} must be at least {minimum}, got {value}")

    return value


ANTHROPIC_API_KEY = get_required_env("ANTHROPIC_KEY")
MAX_TOKENS = get_int_env("MAX_TOKENS", 2000)

# Model configurations
CLAUDE_DEFAULT_MODEL = get_required_env("CLAUDE_MODEL")
CLAUDE_HAIKU_MODEL = get_required_env("CLAUDE_HAIKU_MODEL")
CLAUDE_SONNET_MODEL = get_required_env("CLAUDE_SONNET_MODEL")
CLAUDE_OPUS_MODEL = get_required_env("CLAUDE_OPUS_MODEL")

# Optional settings with safe defaults
PROJECT_ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = Path(os.getenv("BUILDWISE_DOCUMENTS_DIR", PROJECT_ROOT / "documents"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "WARNING").upper()
# getLevelName() returns an int only for known level names.
if not isinstance(logging.getLevelName(LOG_LEVEL), int):
    raise ValueError(f"LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL, got {LOG_LEVEL!r}")

# Values below 1 are a configuration error; values above 10 are clamped to 10
# to bound the cost and latency of a single question.
MAX_TOOL_ROUNDS_LIMIT = 10
MAX_TOOL_ROUNDS = min(get_int_env("MAX_TOOL_ROUNDS", 5), MAX_TOOL_ROUNDS_LIMIT)

# Wall-clock seconds and total tokens (input, cached input and output)
# allowed for one question in single mode.
MAX_RUN_SECONDS = get_int_env("MAX_RUN_SECONDS", 120)
MAX_RUN_TOKENS = get_int_env("MAX_RUN_TOKENS", 50000)

# Number of user turns kept in conversation history.
MAX_HISTORY_TURNS = get_int_env("MAX_HISTORY_TURNS", 10)

# "single" runs one agent with the document tools; "supervisor" delegates
# to the specialist agents.
BUILDWISE_MODES = ("single", "supervisor")
BUILDWISE_MODE = os.getenv("BUILDWISE_MODE", "single").strip().lower()
if BUILDWISE_MODE not in BUILDWISE_MODES:
    raise ValueError(f"BUILDWISE_MODE must be one of {', '.join(BUILDWISE_MODES)}, got {BUILDWISE_MODE!r}")

# Messages API calls allowed per question in supervisor mode, counting the
# supervisor and every specialist call.
MAX_API_CALLS_PER_REQUEST = get_int_env("MAX_API_CALLS_PER_REQUEST", 15)
