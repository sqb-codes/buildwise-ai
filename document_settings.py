"""
Document dataset settings that need no Claude API configuration.

Kept apart from config.py, which requires API settings at import, so the
document engine and the MCP server can run without Claude credentials.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def get_documents_dir() -> Path:
    # Read at call time, not import time, so values that config.py loads
    # from .env with load_dotenv() are still picked up by the app.
    return Path(os.getenv("BUILDWISE_DOCUMENTS_DIR", PROJECT_ROOT / "documents"))
