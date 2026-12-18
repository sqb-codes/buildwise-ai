import asyncio
from dotenv import load_dotenv
from core.sdk_agent import stream_buildwise


async def main():
    load_dotenv()

    question = """
    Explain difference between M25 and M30 concrete.
    Also explain where each grade is commonly used.
    """
    print("Buildwise Agent: ")
    stream = stream_buildwise(question)
    try:
        async for chunk in stream:
            print(chunk, end="", flush=True)
    except RuntimeError as exc:
        print(f"\nError: {exc}")
    print()

    result = stream.result
    if result is not None:
        cost = (
            f"${result.total_cost_usd:.4f}"
            if result.total_cost_usd is not None
            else "n/a"
        )
        usage = result.usage or {}
        print(
            f"[turns={result.num_turns} duration={result.duration_ms}ms cost={cost} "
            f"input_tokens={usage.get('input_tokens', 'n/a')} "
            f"output_tokens={usage.get('output_tokens', 'n/a')}]"
        )


if __name__ == "__main__":
    asyncio.run(main())
