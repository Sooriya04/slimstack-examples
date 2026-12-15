"""Basic RAG Chatbot package built on SlimStack."""

from rag_chatbot.config import Settings, load_settings
from rag_chatbot.ingestion import IngestionError, IngestionResult, discover_documents, ingest_documents

__all__ = [
    "IngestionError",
    "IngestionResult",
    "Settings",
    "discover_documents",
    "ingest_documents",
    "load_settings",
]
