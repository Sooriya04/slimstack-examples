"""Command-line interface for SlimStack Basic RAG Chatbot document ingestion."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_chatbot.config import Settings, load_settings
from rag_chatbot.ingestion import IngestionError, ingest_documents

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chatbot",
        description="SlimStack Basic RAG Chatbot CLI (Phase 2: Document Ingestion).",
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
    return parser


def _apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    updates: dict[str, Path] = {}
    if args.documents_dir is not None:
        updates["documents_dir"] = args.documents_dir
    if args.storage_dir is not None:
        updates["storage_dir"] = args.storage_dir
    return settings.model_copy(update=updates) if updates else settings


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
    except KeyboardInterrupt:
        print("\nIngestion cancelled.", file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
