"""Tests for Level 5 SQLiteCheckpointStore persistence and crash/restart resume."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from slimstack import Model, ModelError

from personal_assistant import PersonalAssistant, Settings, TerminalApprovalPolicy
from personal_assistant.cli import main as cli_main


def _mock_delete_transport(file_path: Path) -> httpx.MockTransport:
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
                                "content": f"Done: {messages[-1].get('content', '')}",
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
                                    "id": "del-cp-1",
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


def _mock_flaky_transport(state: dict[str, int]) -> httpx.MockTransport:
    """Fail on the first call after tool execution, then succeed on resume."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload.get("messages", [])
        if messages and messages[-1].get("role") == "tool":
            state["post_tool_calls"] += 1
            if state["post_tool_calls"] == 1:
                return httpx.Response(500, text="simulated crash")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"Resumed: {messages[-1].get('content', '')}",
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
                                    "id": "calc-cp-1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": json.dumps({"expression": "9 * 9"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_resume_paused_hitl_approval_across_restart(tmp_path: Path) -> None:
    target = tmp_path / "restart_delete.txt"
    target.write_text("hello", encoding="utf-8")
    db_path = tmp_path / "checkpoints.db"
    settings = Settings(checkpoint_db_path=db_path)

    client = httpx.AsyncClient(transport=_mock_delete_transport(target))
    model = Model(
        model_name=settings.chat_model,
        base_url=settings.base_url,
        api_key=settings.openai_api_key,
        client=client,
    )
    try:
        # Session 1: no approval policy -> pauses and saves InterruptedRunState to SQLite.
        async with PersonalAssistant(settings, model=model) as bot1:
            paused = await bot1.ask(f"Delete {target}")
            assert paused.awaiting_approval is True
            assert paused.run_id is not None
            run_id = paused.run_id
            assert target.exists()

        # Session 2 (fresh instance simulating CLI restart): list pending and resume.
        approve = TerminalApprovalPolicy(input_fn=lambda _p: "y", output_fn=lambda _m: None)
        async with PersonalAssistant(settings, model=model, approval_policy=approve) as bot2:
            pending = await bot2.list_pending_approvals()
            assert [p.run_id for p in pending] == [run_id]

            resumed = await bot2.resume(run_id)
            assert resumed.termination_reason == "completed"
            assert not target.exists()
            assert "Deleted file:" in (resumed.content or "")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_resume_failed_run_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    settings = Settings(checkpoint_db_path=db_path)
    state = {"post_tool_calls": 0}

    client = httpx.AsyncClient(transport=_mock_flaky_transport(state))
    model = Model(
        model_name=settings.chat_model,
        base_url=settings.base_url,
        api_key=settings.openai_api_key,
        client=client,
    )
    try:
        # Session 1: tool runs, next model call crashes (500).
        async with PersonalAssistant(settings, model=model) as bot1:
            with pytest.raises(ModelError):
                await bot1.ask("What is 9 * 9?")
            failed_runs = await bot1.list_runs(status="failed")
            assert len(failed_runs) == 1
            run_id = failed_runs[0].run_id

        # Session 2: reopen SQLite checkpoint store and resume without re-running calculate.
        async with PersonalAssistant(settings, model=model) as bot2:
            resumed = await bot2.resume(run_id)
            assert resumed.termination_reason == "completed"
            assert "9 * 9 = 81" in (resumed.content or "")
    finally:
        await client.aclose()


def test_cli_runs_and_resume_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"CHECKPOINT_DB_PATH={tmp_path / 'cli_cp.db'}\n", encoding="utf-8")

    assert cli_main(["runs", "--env-file", str(env_file)]) == 0
    assert "No saved runs found." in capsys.readouterr().out

    assert cli_main(["resume", "   ", "--env-file", str(env_file)]) == 1
    assert "run_id must not be empty" in capsys.readouterr().err
