from pathlib import Path

# Resolve the project root from this python file
PROJECT_ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.txt"


def load_system_prompt() -> str:
    prompt_path = SYSTEM_PROMPT_PATH

    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"System prompt not found: {prompt_path}. "
            "Restore prompts/system_prompt.txt in the project folder."
        )

    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError(f"System prompt is empty: {prompt_path}")

    return prompt
