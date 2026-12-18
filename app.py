import logging

from core.buildwise_agent import BuildWiseAgent, RunBudget
from core.supervisor import SupervisorAgent
from document_engine import get_document_store
from prompt_loader import load_system_prompt

EXIT_COMMANDS = {"exit", "quit"}

PROJECT_LOGGERS = ("__main__", "app", "core", "tools", "document_engine", "prompt_loader")

# These can log full request bodies at DEBUG, so they never go below WARNING.
THIRD_PARTY_LOGGERS = ("anthropic", "httpx", "httpx2", "httpcore")

logger = logging.getLogger(__name__)


def configure_logging(level: str):
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    for name in PROJECT_LOGGERS:
        logging.getLogger(name).setLevel(level)

    third_party_level = max(logging.WARNING, logging.getLevelName(level))
    for name in THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(third_party_level)


def main():
    print("===Buildwise AI===")

    try:
        # config raises at import on missing or invalid settings, so it is
        # imported here to report them without a traceback.
        from config import (
            BUILDWISE_MODE,
            LOG_LEVEL,
            MAX_API_CALLS_PER_REQUEST,
            MAX_HISTORY_TURNS,
            MAX_RUN_SECONDS,
            MAX_RUN_TOKENS,
            MAX_TOOL_ROUNDS
        )
        from core.claude_client import ClaudeClient

        configure_logging(LOG_LEVEL)

        # Index the documents up front so a missing or unreadable dataset
        # fails at startup instead of on the first tool call.
        store = get_document_store()
        # load_errors holds only user-safe reasons; the store logs raw details.
        for file_name, error in store.load_errors.items():
            print(f"Warning: {file_name}: {error}")

        if BUILDWISE_MODE == "supervisor":
            agent = SupervisorAgent(
                ClaudeClient(),
                max_tool_rounds=MAX_TOOL_ROUNDS,
                max_history_turns=MAX_HISTORY_TURNS,
                max_api_calls=MAX_API_CALLS_PER_REQUEST
            )
        else:
            agent = BuildWiseAgent(
                ClaudeClient(),
                system_prompt=load_system_prompt(),
                max_history_turns=MAX_HISTORY_TURNS,
                budget=RunBudget(
                    max_rounds=MAX_TOOL_ROUNDS,
                    max_seconds=MAX_RUN_SECONDS,
                    max_total_tokens=MAX_RUN_TOKENS
                )
            )

    except (RuntimeError, ValueError, OSError) as err:
        print(f"Application error: {err}")
        return

    while True:
        try:
            user_task = input("Ask a question to Buildwise AI: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if user_task.lower() in EXIT_COMMANDS:
            break

        if user_task.lower() == "/reset":
            agent.clear_history()
            print("Conversation cleared.")
            continue

        try:
            answer = agent.chat(user_task)
        except RuntimeError as err:
            # The agent leaves history unchanged on failure, so the user can retry.
            print(f"Request failed with wrror: {err}")
            continue
        except KeyboardInterrupt:
            print("\nRequest cancelled.")
            continue
        except Exception:
            # Keep details in the local log; the user only sees a generic message.
            logger.exception("Unexpected error while answering a question")
            print("Request failed: an unexpected error occurred. Please try again.")
            continue

        print("====Executed Buildwise AI====")
        print(answer)


if __name__ == "__main__":
    main()
