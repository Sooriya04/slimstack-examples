"""Basic RAG Chatbot package built on SlimStack."""

from rag_chatbot.chatbot import ChatbotAnswer, RAGChatbot
from rag_chatbot.config import Settings, load_settings
from rag_chatbot.conversation import ConversationError, ConversationManager
from rag_chatbot.generation import AnswerGenerator, GenerationError
from rag_chatbot.ingestion import IngestionError, IngestionResult, discover_documents, ingest_documents
from rag_chatbot.retrieval import (
    CollectionNotFoundError,
    EmptyCollectionError,
    RetrievalResult,
    RetrievalService,
    RetrievalServiceError,
    SourceReference,
    StorageNotFoundError,
)

__all__ = [
    "AnswerGenerator",
    "ChatbotAnswer",
    "CollectionNotFoundError",
    "ConversationError",
    "ConversationManager",
    "EmptyCollectionError",
    "GenerationError",
    "IngestionError",
    "IngestionResult",
    "RAGChatbot",
    "RetrievalResult",
    "RetrievalService",
    "RetrievalServiceError",
    "Settings",
    "SourceReference",
    "StorageNotFoundError",
    "discover_documents",
    "ingest_documents",
    "load_settings",
]
