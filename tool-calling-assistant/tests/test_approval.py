"""Tests for Level 4 HITL approval policy and Agent resume loop."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from slimstack import ApprovalPolicy, InMemoryCheckpointStore, Model

from personal_assistant import (
    ALL_TOOLS,
    PersonalAssistant,
    Settings,
    TerminalApprovalPolicy,
    delete_file,
    delete_item,
    edit_file,
    move_file,
)


def _mock_delete_transport(file_path: Path) -> httpx.MockTransport:
    """Simulate an LLM requesting delete_file and then reporting the tool result."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload.get("messages", [])
        if messages and messages[-1].get("role") == "tool":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"Result: {messages[-1].get('content', '')}",
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "del-1",
                                    "type": "function",
                                    "function": {
                                        "name": "delete_file",
                                        "arguments": json.dumps({"path": str(file_path)}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    return httpx.MockTransport(handler)


def test_destructive_tools_require_approval_and_policy_conforms() -> None:
    assert delete_file.requires_approval is True
    assert edit_file.requires_approval is True
    assert move_file.requires_approval is True
    assert delete_item.requires_approval is True
    assert isinstance(TerminalApprovalPolicy(), ApprovalPolicy)

    non_destructive = [
        t for t in ALL_TOOLS if t.name not in {"delete_file", "edit_file", "move_file", "delete_item"}
    ]
    assert all(not t.requires_approval for t in non_destructive)


@pytest.mark.asyncio
async def test_hitl_approve_deletes_file(tmp_path: Path) -> None:
    target = tmp_path / "temp.txt"
    target.write_text("bye", encoding="utf-8")

    outputs: list[str] = []
    inputs: Iterator[str] = iter(["maybe", "y"])
    policy = TerminalApprovalPolicy(
        input_fn=lambda _p: next(inputs),
        output_fn=outputs.append,
    )

    client = httpx.AsyncClient(transport=_mock_delete_transport(target))
    settings = Settings()
    model = Model(
        model_name=settings.chat_model,
        base_url=settings.base_url,
        api_key=settings.openai_api_key,
        client=client,
    )
    try:
        async with PersonalAssistant(
            settings,
            model=model,
            approval_policy=policy,
            checkpoint_store=InMemoryCheckpointStore(),
        ) as bot:
            res = await bot.ask(f"Delete {target}")
    finally:
        await client.aclose()

    assert res.termination_reason == "completed"
    assert not target.exists()
    assert any("[Approval required] Tool: delete_file" in line for line in outputs)
    assert any("Please enter 'y', 'n', or 'c'." in line for line in outputs)


@pytest.mark.asyncio
async def test_hitl_reject_keeps_file_and_reports_rejection(tmp_path: Path) -> None:
    target = tmp_path / "keep.txt"
    target.write_text("stay", encoding="utf-8")

    policy = TerminalApprovalPolicy(input_fn=lambda _p: "n", output_fn=lambda _m: None)
    client = httpx.AsyncClient(transport=_mock_delete_transport(target))
    settings = Settings()
    model = Model(
        model_name=settings.chat_model,
        base_url=settings.base_url,
        api_key=settings.openai_api_key,
        client=client,
    )
    try:
        async with PersonalAssistant(
            settings,
            model=model,
            approval_policy=policy,
            checkpoint_store=InMemoryCheckpointStore(),
        ) as bot:
            res = await bot.ask(f"Delete {target}")
    finally:
        await client.aclose()

    assert res.termination_reason == "completed"
    assert target.exists()
    assert "rejected" in (res.content or "").lower()


@pytest.mark.asyncio
async def test_hitl_cancel_and_auto_approve(tmp_path: Path) -> None:
    target = tmp_path / "cancel.txt"
    target.write_text("keep", encoding="utf-8")

    cancel_policy = TerminalApprovalPolicy(input_fn=lambda _p: "c", output_fn=lambda _m: None)
    client = httpx.AsyncClient(transport=_mock_delete_transport(target))
    settings = Settings()
    model = Model(
        model_name=settings.chat_model,
        base_url=settings.base_url,
        api_key=settings.openai_api_key,
        client=client,
    )
    try:
        async with PersonalAssistant(
            settings,
            model=model,
            approval_policy=cancel_policy,
            checkpoint_store=InMemoryCheckpointStore(),
        ) as bot:
            res = await bot.ask(f"Delete {target}")
        assert res.termination_reason == "cancelled"
        assert target.exists()

        auto_policy = TerminalApprovalPolicy(auto_approve=True)
        async with PersonalAssistant(
            settings,
            model=model,
            approval_policy=auto_policy,
            checkpoint_store=InMemoryCheckpointStore(),
        ) as bot:
            res2 = await bot.ask(f"Delete {target}")
        assert res2.termination_reason == "completed"
        assert not target.exists()
    finally:
        await client.aclose()
