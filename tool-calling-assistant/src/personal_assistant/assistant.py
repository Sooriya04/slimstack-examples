"""SlimStack Agent wrapper for the Tool-Calling Personal Assistant."""

from __future__ import annotations

from typing import Any

from slimstack import (
    Agent,
    AgentResult,
    ApprovalPolicy,
    ConversationBufferWindowMemory,
    Model,
    RetryPolicy,
    ToolRegistry,
)

from personal_assistant.config import Settings
from personal_assistant.tools import ALL_TOOLS

SYSTEM_PROMPT = (
    "You are a concise, helpful personal assistant with access to local tools "
    "(date/time, unit conversion, text statistics, calculator, random number, password generator, "
    "file read/write/edit/delete/search, directory management, and local SQLite CRUD/analyst tools). "
    "Use the appropriate tool whenever the user asks to manage tasks/notes/expenses, inspect or query SQLite, "
    "manage files and directories, or handle time, conversions, text stats, math, random numbers, and passwords. "
    "Before deleting or updating items, check IDs with list_items; before querying tables, inspect schema with "
    "list_tables and describe_table. Return tool results accurately without modifying generated passwords or numbers."
)


class PersonalAssistant:
    """Owns the SlimStack Model, ToolRegistry, Memory, and Agent loop."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: Model | None = None,
        registry: ToolRegistry | None = None,
        approval_policy: ApprovalPolicy | None = None,
    ) -> None:
        self._settings = settings
        self._owns_model = model is None
        self._model = model or Model(
            model_name=settings.chat_model,
            base_url=settings.base_url,
            api_key=settings.openai_api_key,
            retry_policy=RetryPolicy(max_attempts=3),
        )
        self.registry = registry if registry is not None else ToolRegistry(ALL_TOOLS)
        self._memory = ConversationBufferWindowMemory(k=settings.memory_window * 2)
        self._approval_policy = approval_policy
        # Keep agent.approval_policy=None so approve/reject/edit/cancel all go through
        # the explicit resume loop below instead of pausing after a partial evaluation.
        self.agent = Agent(
            model=self._model,
            tools=self.registry,
            system_prompt=SYSTEM_PROMPT,
            memory=self._memory,
            max_iterations=settings.max_iterations,
        )

    @property
    def memory_window(self) -> int:
        return self._settings.memory_window

    async def ask(self, prompt: str) -> AgentResult:
        """Run one tool-calling Agent turn, resolving any HITL approvals via policy."""
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty.")
        result = await self.agent.run(cleaned, temperature=self._settings.temperature)

        while (
            result.awaiting_approval
            and result.pending_approval is not None
            and result.pending_state is not None
            and self._approval_policy is not None
        ):
            decisions = await self._approval_policy.evaluate(result.pending_approval)
            if decisions is None:
                return result
            result = await self.agent.resume(result.pending_state, decisions)

        return result

    async def clear_history(self) -> None:
        """Clear session conversation memory."""
        await self._memory.clear()

    async def aclose(self) -> None:
        """Close the owned Model HTTP client."""
        if self._owns_model and hasattr(self._model, "aclose"):
            await self._model.aclose()

    async def __aenter__(self) -> PersonalAssistant:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()
