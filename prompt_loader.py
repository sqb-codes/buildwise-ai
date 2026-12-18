from pathlib import Path

# Resolve the project root from this python file
PROJECT_ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SYSTEM_PROMPT_PATH = PROMPTS_DIR / "system_prompt.txt"


def load_system_prompt() -> str:
    return load_prompt(SYSTEM_PROMPT_PATH)


def load_prompt(prompt_path: Path) -> str:
    """Read a system prompt file, failing clearly if it is missing or empty."""

    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"System prompt not found: {prompt_path}. "
            f"Restore {prompt_path.name} in the project's prompts folder."
        )

    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError(f"System prompt is empty: {prompt_path}")

    return prompt
