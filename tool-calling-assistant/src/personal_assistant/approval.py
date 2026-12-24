"""Human-in-the-loop (HITL) approval policies for destructive assistant tools."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from slimstack import ApprovalRequest, ApprovalResponse


class TerminalApprovalPolicy:
    """Prompt the user in the terminal before running approval-required tools.

    Implements SlimStack's ``ApprovalPolicy`` protocol.
    """

    def __init__(
        self,
        *,
        auto_approve: bool = False,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self.auto_approve = auto_approve
        self._input_fn = input_fn
        self._output_fn = output_fn

    async def evaluate(self, request: ApprovalRequest) -> Sequence[ApprovalResponse]:
        """Return approve/reject/cancel decisions for each pending tool call."""
        if self.auto_approve:
            return [
                ApprovalResponse(tool_call_id=pending.tool_call.id, decision="approve")
                for pending in request.pending_calls
            ]

        responses: list[ApprovalResponse] = []
        for pending in request.pending_calls:
            args_preview = json.dumps(pending.arguments, indent=2, ensure_ascii=False)
            self._output_fn(
                f"\n[Approval required] Tool: {pending.tool_name}\nArguments:\n{args_preview}"
            )
            decision = self._prompt_decision()
            if decision == "cancel":
                responses.append(
                    ApprovalResponse(
                        tool_call_id=pending.tool_call.id,
                        decision="cancel",
                        reason="Cancelled by user.",
                    )
                )
                # Fill remaining pending calls cleanly so every ID has a decision.
                for remaining in request.pending_calls[len(responses) :]:
                    responses.append(
                        ApprovalResponse(
                            tool_call_id=remaining.tool_call.id,
                            decision="cancel",
                            reason="Cancelled by user.",
                        )
                    )
                return responses
            if decision == "reject":
                responses.append(
                    ApprovalResponse(
                        tool_call_id=pending.tool_call.id,
                        decision="reject",
                        reason="Denied by user.",
                    )
                )
            else:
                responses.append(
                    ApprovalResponse(
                        tool_call_id=pending.tool_call.id,
                        decision="approve",
                    )
                )
        return responses

    def _prompt_decision(self) -> str:
        while True:
            try:
                raw = self._input_fn("Approve? [y]es / [n]o / [c]ancel: ")
            except EOFError:
                return "reject"
            except KeyboardInterrupt:
                return "cancel"

            choice = raw.strip().lower()
            if choice in {"y", "yes"}:
                return "approve"
            if choice in {"n", "no"}:
                return "reject"
            if choice in {"c", "cancel"}:
                return "cancel"
            self._output_fn("Please enter 'y', 'n', or 'c'.")
