"""Command-line interface for the SlimStack Tool-Calling Personal Assistant."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from slimstack import AgentTerminationError, AgentTimeoutError, ModelError

from personal_assistant.approval import TerminalApprovalPolicy
from personal_assistant.assistant import PersonalAssistant
from personal_assistant.config import load_settings

HELP_TEXT = """Available commands:
  /help   Show this help message
  /tools  List registered tools
  /clear  Clear conversation history
  /exit   Exit the assistant"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personal-assistant",
        description="SlimStack Tool-Calling Personal Assistant CLI (Ollama / OpenAI-compatible).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Run a single prompt through the assistant.")
    ask_parser.add_argument("prompt", type=str, help="Prompt or question for the assistant.")
    ask_parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-approve destructive tool calls without prompting.",
    )
    ask_parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )

    chat_parser = subparsers.add_parser("chat", help="Start an interactive assistant session.")
    chat_parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-approve destructive tool calls without prompting.",
    )
    chat_parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )
    return parser


def _print_tools(assistant: PersonalAssistant) -> None:
    print("Registered tools:")
    for t in assistant.registry.list_tools():
        first_line = (t.description or "").splitlines()[0] if t.description else ""
        print(f"  - {t.name}: {first_line}")


async def _run_ask(args: argparse.Namespace) -> int:
    prompt = args.prompt.strip()
    if not prompt:
        print("Error: Prompt must not be empty.", file=sys.stderr)
        return 1

    try:
        settings = load_settings(env_file=args.env_file)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        policy = TerminalApprovalPolicy(auto_approve=args.yes)
        async with PersonalAssistant(settings, approval_policy=policy) as assistant:
            result = await assistant.ask(prompt)
    except (ModelError, AgentTerminationError, AgentTimeoutError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if result.termination_reason == "cancelled":
        print("Operation cancelled.", file=sys.stderr)
        return 130
    print(result.content or "")
    return 0


async def run_chat_loop(
    assistant: PersonalAssistant,
    *,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Run the interactive terminal loop against an initialized PersonalAssistant."""
    print("=========================================")
    print("  SlimStack Tool-Calling Assistant")
    print("=========================================\n")
    print(f"Tools loaded:  {len(assistant.registry)}")
    print(f"Memory window: {assistant.memory_window}\n")
    print("Type /help for commands.")
    print("Type /exit to quit.\n")

    while True:
        try:
            raw_input = input_fn("You: ")
        except EOFError:
            print("\nGoodbye!")
            return 0
        except KeyboardInterrupt:
            print("\nGoodbye!")
            return 130

        text = raw_input.strip()
        if not text:
            continue

        cmd = text.lower()
        if cmd == "/exit":
            print("\nGoodbye!")
            return 0
        if cmd == "/help":
            print(f"\n{HELP_TEXT}\n")
            continue
        if cmd == "/tools":
            print()
            _print_tools(assistant)
            print()
            continue
        if cmd == "/clear":
            await assistant.clear_history()
            print("\nConversation history cleared.\n")
            continue

        try:
            result = await assistant.ask(text)
        except (ModelError, AgentTerminationError, AgentTimeoutError, ValueError) as exc:
            print(f"\nError: {exc}\n", file=sys.stderr)
            continue

        if result.termination_reason == "cancelled":
            print("\nAction cancelled.\n")
            continue
        print(f"\nAssistant: {result.content or ''}\n")


async def _run_chat(args: argparse.Namespace) -> int:
    try:
        settings = load_settings(env_file=args.env_file)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        policy = TerminalApprovalPolicy(auto_approve=args.yes)
        async with PersonalAssistant(settings, approval_policy=policy) as assistant:
            return await run_chat_loop(assistant)
    except (ModelError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "ask":
            return asyncio.run(_run_ask(args))
        if args.command == "chat":
            return asyncio.run(_run_chat(args))
    except KeyboardInterrupt:
        print("\nOperation cancelled.", file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
