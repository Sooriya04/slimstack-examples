"""SlimStack Agent wrapper with HITL approval and SQLite checkpointing."""

from __future__ import annotations

from typing import Any

from slimstack import (
    Agent,
    AgentResult,
    ApprovalPolicy,
    ApprovalRequest,
    CheckpointStatus,
    CheckpointStore,
    CheckpointSummary,
    ConversationBufferWindowMemory,
    Model,
    RetryPolicy,
    SQLiteCheckpointStore,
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
    """Owns the SlimStack Model, ToolRegistry, Memory, CheckpointStore, and Agent loop."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: Model | None = None,
        registry: ToolRegistry | None = None,
        approval_policy: ApprovalPolicy | None = None,
        checkpoint_store: CheckpointStore | None = None,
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
        self._owns_checkpoint_store = checkpoint_store is None
        self._checkpoint_store: CheckpointStore = (
            checkpoint_store
            if checkpoint_store is not None
            else SQLiteCheckpointStore(settings.checkpoint_db_path)
        )
        # Keep agent.approval_policy=None so approve/reject/edit/cancel all go through
        # the explicit resume loop below instead of pausing after a partial evaluation.
        self.agent = Agent(
            model=self._model,
            tools=self.registry,
            system_prompt=SYSTEM_PROMPT,
            memory=self._memory,
            checkpoint_store=self._checkpoint_store,
            max_iterations=settings.max_iterations,
        )

    @property
    def memory_window(self) -> int:
        return self._settings.memory_window

    async def _resolve_approvals(self, result: AgentResult) -> AgentResult:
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

    async def ask(self, prompt: str) -> AgentResult:
        """Run one tool-calling Agent turn, resolving any HITL approvals via policy."""
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty.")
        result = await self.agent.run(cleaned, temperature=self._settings.temperature)
        return await self._resolve_approvals(result)

    async def resume(self, run_id: str) -> AgentResult:
        """Resume a paused HITL approval or interrupted/failed/cancelled run by run_id."""
        cleaned = run_id.strip()
        if not cleaned:
            raise ValueError("run_id must not be empty.")

        hitl_cp = await self._checkpoint_store.load(cleaned)
        if hitl_cp is not None and hitl_cp.status == "awaiting_approval":
            unresolved = tuple(
                pc
                for pc in hitl_cp.pending_calls
                if pc.tool_call.id not in hitl_cp.resolved_decisions
            )
            if not unresolved:
                raise ValueError(f"HITL checkpoint {cleaned!r} has no unresolved tool calls.")
            if self._approval_policy is None:
                raise ValueError(
                    f"Run {cleaned!r} is awaiting approval; configure an approval_policy to resume."
                )
            request = ApprovalRequest(
                run_id=hitl_cp.run_id,
                iteration=hitl_cp.iteration,
                pending_calls=unresolved,
            )
            decisions = await self._approval_policy.evaluate(request)
            if decisions is None:
                raise ValueError(f"Approval for run {cleaned!r} was left unresolved.")
            result = await self.agent.resume_from_checkpoint(cleaned, decisions)
            return await self._resolve_approvals(result)

        result = await self.agent.resume_run(cleaned, temperature=self._settings.temperature)
        return await self._resolve_approvals(result)

    async def list_runs(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int = 20,
    ) -> list[CheckpointSummary]:
        """List stored AgentState checkpoint summaries."""
        if not hasattr(self._checkpoint_store, "list_states"):
            raise ValueError("Configured checkpoint store does not support listing runs.")
        return await self._checkpoint_store.list_states(status=status, limit=limit)

    async def list_pending_approvals(self, *, limit: int = 20) -> list[CheckpointSummary]:
        """List HITL checkpoints currently awaiting approval."""
        if not hasattr(self._checkpoint_store, "list_checkpoints"):
            raise ValueError("Configured checkpoint store does not support listing checkpoints.")
        return await self._checkpoint_store.list_checkpoints(
            status="awaiting_approval",
            limit=limit,
        )

    async def clear_history(self) -> None:
        """Clear session conversation memory."""
        await self._memory.clear()

    async def aclose(self) -> None:
        """Close owned Model HTTP and SQLite checkpoint resources."""
        try:
            if self._owns_model and hasattr(self._model, "aclose"):
                await self._model.aclose()
        finally:
            if self._owns_checkpoint_store and hasattr(self._checkpoint_store, "close"):
                await self._checkpoint_store.close()

    async def __aenter__(self) -> PersonalAssistant:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()
