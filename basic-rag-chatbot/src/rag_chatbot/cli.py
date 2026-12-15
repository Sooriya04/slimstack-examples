"""Command-line interface for SlimStack Basic RAG Chatbot (ingest, ask, chat)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rag_chatbot.chatbot import RAGChatbot
from rag_chatbot.config import Settings, load_settings
from rag_chatbot.conversation import ConversationError
from rag_chatbot.generation import GenerationError
from rag_chatbot.ingestion import IngestionError, ingest_documents
from rag_chatbot.retrieval import RetrievalServiceError, SourceReference

logger = logging.getLogger(__name__)

HELP_TEXT = """Available commands:
  /help     Show this help message
  /sources  Show sources from the previous answer
  /clear    Clear conversation history
  /exit     Exit the chatbot"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chatbot",
        description="SlimStack Basic RAG Chatbot CLI.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Discover, chunk, embed, and index documents into Chroma.",
    )
    ingest_parser.add_argument(
        "--documents-dir",
        type=Path,
        default=None,
        help="Override DOCUMENTS_DIR from environment/.env.",
    )
    ingest_parser.add_argument(
        "--storage-dir",
        type=Path,
        default=None,
        help="Override CHROMA_PATH from environment/.env.",
    )
    ingest_parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a single question against the indexed Chroma documents.",
    )
    ask_parser.add_argument(
        "question",
        type=str,
        help="Question to ask about the indexed documents.",
    )
    ask_parser.add_argument(
        "--storage-dir",
        type=Path,
        default=None,
        help="Override CHROMA_PATH from environment/.env.",
    )
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override TOP_K retrieval count.",
    )
    ask_parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )

    chat_parser = subparsers.add_parser(
        "chat",
        help="Start an interactive conversational RAG session.",
    )
    chat_parser.add_argument(
        "--storage-dir",
        type=Path,
        default=None,
        help="Override CHROMA_PATH from environment/.env.",
    )
    chat_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override TOP_K retrieval count.",
    )
    chat_parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )
    return parser


def _apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    updates: dict[str, object] = {}
    if getattr(args, "documents_dir", None) is not None:
        updates["documents_dir"] = args.documents_dir
    if getattr(args, "storage_dir", None) is not None:
        updates["storage_dir"] = args.storage_dir
    if getattr(args, "top_k", None) is not None:
        updates["top_k"] = args.top_k
    return settings.model_copy(update=updates) if updates else settings


def _print_sources(sources: Sequence[SourceReference]) -> None:
    if not sources:
        print("No sources from the previous answer.")
        return
    print("Sources:")
    for idx, src in enumerate(sources, start=1):
        print(f"{idx}. {src.format_label()}")


async def _run_ingest(args: argparse.Namespace) -> int:
    print("SlimStack RAG Chatbot")
    print("---------------------\n")

    try:
        settings = load_settings(env_file=args.env_file)
        settings = _apply_overrides(settings, args)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        result = await ingest_documents(settings, on_progress=print)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except IngestionError as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    if not result.files_discovered:
        print(f"No supported documents found in {settings.documents_dir}.")
        return 0

    print("\nIngestion completed.\n")
    print(f"Files processed: {len(result.files_processed)}")
    if result.files_failed:
        print(f"Files failed:    {len(result.files_failed)}")
        for path, err in result.errors.items():
            print(f"  - {path}: {err}", file=sys.stderr)
    print(f"Chunks indexed:  {result.chunks_indexed}")
    print(f"Storage:         {settings.storage_dir}")

    return 1 if result.files_failed and not result.files_processed else 0


async def _run_ask(args: argparse.Namespace) -> int:
    question = args.question.strip()
    if not question:
        print("Error: Question must not be empty.", file=sys.stderr)
        return 1

    print("SlimStack RAG Chatbot\n")
    print(f"Question:\n{question}\n")

    try:
        settings = load_settings(env_file=args.env_file)
        settings = _apply_overrides(settings, args)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        async with RAGChatbot(settings) as chatbot:
            print("Searching documents...\n")
            print("Generating answer...\n")
            result = await chatbot.ask(question)
    except (RetrievalServiceError, GenerationError, ConversationError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Answer:\n{result.answer}\n")
    if result.sources and settings.show_sources:
        _print_sources(result.sources)
    return 0


async def run_chat_loop(
    chatbot: RAGChatbot,
    *,
    show_sources: bool = True,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Run the interactive terminal chat loop against an initialized RAGChatbot."""
    print("================================")
    print("       SlimStack RAG Chatbot")
    print("================================\n")
    indexed = chatbot.indexed_count if chatbot.indexed_count is not None else "unknown"
    print(f"Documents indexed: {indexed}")
    print(f"Memory window: {chatbot.memory_window}\n")
    print("Type /help for commands.")
    print("Type /exit to quit.\n")

    last_sources: list[SourceReference] = []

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
        if cmd == "/sources":
            print()
            _print_sources(last_sources)
            print()
            continue
        if cmd == "/clear":
            try:
                await chatbot.clear_history()
                last_sources = []
                print("\nConversation history cleared.\n")
            except ConversationError as exc:
                print(f"\nError: {exc}\n", file=sys.stderr)
            continue

        try:
            result = await chatbot.ask(text)
        except (RetrievalServiceError, GenerationError, ConversationError, ValueError) as exc:
            print(f"\nError: {exc}\n", file=sys.stderr)
            continue

        last_sources = result.sources
        print(f"\nAssistant: {result.answer}\n")
        if result.sources and show_sources:
            _print_sources(result.sources)
            print()


async def _run_chat(args: argparse.Namespace) -> int:
    try:
        settings = load_settings(env_file=args.env_file)
        settings = _apply_overrides(settings, args)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        async with RAGChatbot(settings) as chatbot:
            return await run_chat_loop(chatbot, show_sources=settings.show_sources)
    except (RetrievalServiceError, GenerationError, ConversationError, ValueError) as exc:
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
        if args.command == "ingest":
            return asyncio.run(_run_ingest(args))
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
