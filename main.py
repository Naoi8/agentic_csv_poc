"""Interactive CLI to run the agent on arbitrary user questions."""

from __future__ import annotations

import sys

from agent import Agent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str]) -> tuple[int, bool]:
    max_steps = 10
    enable_feedback = True
    args = list(argv)
    while args:
        arg = args.pop(0)
        if arg == "--max-steps" and args:
            max_steps = int(args.pop(0))
        elif arg == "--no-feedback":
            enable_feedback = False
        elif arg in ("-h", "--help"):
            print("Usage: python main.py [--max-steps N] [--no-feedback]")
            sys.exit(0)
        else:
            print(f"Unknown argument: {arg}")
            sys.exit(1)
    return max_steps, enable_feedback


def main() -> None:
    max_steps, enable_feedback = parse_args(sys.argv[1:])

    try:
        agent = Agent(max_steps=max_steps, enable_feedback=enable_feedback)
    except RuntimeError as exc:
        print(f"[!] {exc}")
        sys.exit(1)

    print(
        f"Agent ready: model={agent.model} | max_steps={agent.max_steps} | "
        f"feedback={'on' if agent.enable_feedback else 'off'}"
    )
    print("Type your question (or 'exit' / 'quit' / 'q' to leave).")

    while True:
        try:
            question = input("\n>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Bye.")
            break

        result = agent.run(question)
        if result.answer:
            print(f"\nANSWER: {result.answer}")
        print(
            f"[status={result.status} | steps={result.steps} | "
            f"time={result.elapsed_seconds}s | tokens={result.total_tokens}]"
        )


if __name__ == "__main__":
    main()
