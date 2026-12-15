from pathlib import Path

def load_system_prompt():
    # Resolve the project root from this python file
    project_root = Path(__file__).resolve().parent
    prompt_path = project_root / "prompts" / "system_prompt.txt"

    if not prompt_path:
        raise FileNotFoundError(f"System prompt not found: {prompt_path}")

    return prompt_path.read_text(encoding="utf-8")