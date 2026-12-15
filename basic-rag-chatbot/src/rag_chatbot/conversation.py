"""Conversation memory management wrapping SlimStack ConversationBufferWindowMemory."""

from __future__ import annotations

from slimstack import ConversationBufferWindowMemory
from slimstack.types.messages import Message


class ConversationError(Exception):
    """Raised when conversation memory operations fail."""


class ConversationManager:
    """Bounded session-scoped conversation history manager."""

    def __init__(self, window_turns: int = 5) -> None:
        if isinstance(window_turns, bool) or not isinstance(window_turns, int) or window_turns <= 0:
            raise ValueError("window_turns must be a positive integer.")
        self._window_turns = window_turns
        self._memory = ConversationBufferWindowMemory(k=window_turns * 2)

    @property
    def window_turns(self) -> int:
        """Maximum number of user-assistant turns retained."""
        return self._window_turns

    async def get_history(self) -> list[Message]:
        """Return retained conversation messages in chronological order."""
        try:
            return await self._memory.get()
        except Exception as exc:
            raise ConversationError(f"Failed to read conversation history: {exc}") from exc

    async def save_exchange(self, question: str, answer: str) -> None:
        """Persist a completed user-assistant exchange."""
        q = question.strip()
        a = answer.strip()
        if not q or not a:
            raise ValueError("Both question and answer must be non-empty to save an exchange.")
        try:
            await self._memory.add(Message(role="user", content=q))
            await self._memory.add(Message(role="assistant", content=a))
        except Exception as exc:
            raise ConversationError(f"Failed to save conversation exchange: {exc}") from exc

    async def clear(self) -> None:
        """Clear all retained conversation history."""
        try:
            await self._memory.clear()
        except Exception as exc:
            raise ConversationError(f"Failed to clear conversation history: {exc}") from exc
