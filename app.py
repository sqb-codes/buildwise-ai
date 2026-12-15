import logging

from config import LOG_LEVEL, MAX_TOOL_ROUNDS
from core.buildwise_agent import BuildWiseAgent
from core.claude_client import ClaudeClient
from document_engine import get_document_store
from prompt_loader import load_system_prompt

EXIT_COMMANDS = {"exit", "quit"}


def main():
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    print("===Buildwise AI===")

    try:
        # Index the documents up front so a missing or unreadable dataset
        # fails at startup instead of on the first tool call.
        store = get_document_store()
        for file_name, error in store.load_errors.items():
            print(f"Warning: could not load {file_name}: {error}")

        agent = BuildWiseAgent(
            ClaudeClient(),
            system_prompt=load_system_prompt(),
            max_tool_rounds=MAX_TOOL_ROUNDS
        )

    except (RuntimeError, ValueError, OSError) as err:
        print("Application error: ", err)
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
            print("Request failed: ", err)
            continue
        except KeyboardInterrupt:
            print("\nRequest cancelled.")
            continue

        print("====Buildwise AI====")
        print(answer)

        print("====Conversation message====")
        print(len(agent.get_history()))


if __name__ == "__main__":
    main()
