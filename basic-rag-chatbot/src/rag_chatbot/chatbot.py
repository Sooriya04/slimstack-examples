"""RAG orchestration combining retrieval, context building, generation, and memory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from slimstack.types.messages import Message

from rag_chatbot.config import Settings
from rag_chatbot.conversation import ConversationManager
from rag_chatbot.generation import AnswerGenerator, build_context
from rag_chatbot.retrieval import RetrievalService, SourceReference

INSUFFICIENT_CONTEXT_MESSAGE = (
    "I could not find enough relevant information in the indexed documents to answer that question."
)

_FOLLOWUP_MARKERS: frozenset[str] = frozenset(
    {"it", "its", "they", "them", "their", "that", "this", "those", "these", "former", "latter"}
)


def _build_retrieval_query(question: str, history: Sequence[Message]) -> str:
    """Enrich short or anaphoric follow-up questions with the prior user turn for search."""
    if not history:
        return question

    words = {w.strip(".,?!:;\"'()").lower() for w in question.split()}
    needs_context = len(words) <= 8 or bool(words & _FOLLOWUP_MARKERS)
    if not needs_context:
        return question

    for msg in reversed(history):
        if msg.role == "user" and msg.content and msg.content.strip():
            return f"{msg.content.strip()} {question}"
    return question


class ChatbotAnswer(BaseModel):
    """Structured RAG response containing answer text and supporting sources."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    has_sufficient_context: bool


class RAGChatbot:
    """Conversational RAG orchestrator (history -> retrieval -> context -> generation -> save)."""

    def __init__(
        self,
        settings: Settings,
        *,
        retrieval_service: RetrievalService | None = None,
        generator: AnswerGenerator | None = None,
        conversation: ConversationManager | None = None,
    ) -> None:
        self._settings = settings
        self._owns_retrieval = retrieval_service is None
        self._owns_generator = generator is None
        self._retrieval = retrieval_service or RetrievalService(settings)
        self._generator = generator or AnswerGenerator(settings)
        self._conversation = conversation or ConversationManager(
            window_turns=settings.memory_window
        )

    @property
    def indexed_count(self) -> int | None:
        """Number of indexed chunks in the underlying retrieval collection, if known."""
        return self._retrieval.indexed_count

    @property
    def memory_window(self) -> int:
        """Configured conversation memory window in turns."""
        return self._conversation.window_turns

    async def get_history(self) -> list[Message]:
        """Return retained conversation history."""
        return await self._conversation.get_history()

    async def clear_history(self) -> None:
        """Clear retained conversation history."""
        await self._conversation.clear()

    async def ask(self, question: str) -> ChatbotAnswer:
        """Retrieve relevant document chunks, generate a grounded answer, and update memory."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")

        history = await self._conversation.get_history()
        retrieval_query = _build_retrieval_query(cleaned, history)
        retrieval_result = await self._retrieval.search(retrieval_query)
        context = build_context(
            retrieval_result.chunks,
            max_chars=self._settings.max_context_chars,
        )

        if not context.chunks_used:
            return ChatbotAnswer(
                question=cleaned,
                answer=INSUFFICIENT_CONTEXT_MESSAGE,
                sources=[],
                has_sufficient_context=False,
            )

        answer = await self._generator.generate(cleaned, context.text, history=history)
        await self._conversation.save_exchange(cleaned, answer)
        return ChatbotAnswer(
            question=cleaned,
            answer=answer,
            sources=context.sources,
            has_sufficient_context=True,
        )

    async def aclose(self) -> None:
        """Close owned retrieval and generation resources."""
        if self._owns_retrieval:
            await self._retrieval.aclose()
        if self._owns_generator:
            await self._generator.aclose()

    async def __aenter__(self) -> RAGChatbot:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()
