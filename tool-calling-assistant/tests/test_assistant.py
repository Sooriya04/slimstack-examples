"""Integration tests for PersonalAssistant (real Agent + Model + MockTransport) and CLI."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from slimstack import InMemoryCheckpointStore, Model

from personal_assistant.assistant import PersonalAssistant
from personal_assistant.cli import main as cli_main
from personal_assistant.cli import run_chat_loop
from personal_assistant.config import Settings, load_settings


def _mock_ollama_transport(seen_requests: list[dict[str, object]]) -> httpx.MockTransport:
    """Return a MockTransport simulating a tool-calling turn followed by a final reply."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_requests.append(payload)
        messages = payload.get("messages", [])
        last_role = messages[-1].get("role") if messages else None

        if last_role == "tool":
            tool_output = messages[-1].get("content", "")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"Tool result: {tool_output}",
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
                                    "id": "tc-1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": json.dumps({"expression": "6 * 7"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    return httpx.MockTransport(handler)


def test_load_settings_defaults_to_ollama(tmp_path: Path) -> None:
    settings = load_settings(env_file=None, environ={})
    assert settings.openai_api_key == "ollama"
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.chat_model == "phi4-mini"

    env_file = tmp_path / ".env"
    env_file.write_text("SLIMSTACK_CHAT_MODEL=custom-model\nMAX_ITERATIONS=4\n", encoding="utf-8")
    loaded = load_settings(env_file=env_file, environ={})
    assert loaded.chat_model == "custom-model"
    assert loaded.max_iterations == 4


@pytest.mark.asyncio
async def test_agent_executes_tool_and_chat_cli_commands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[dict[str, object]] = []
    client = httpx.AsyncClient(transport=_mock_ollama_transport(seen))
    settings = Settings()
    model = Model(
        model_name=settings.chat_model,
        base_url=settings.base_url,
        api_key=settings.openai_api_key,
        client=client,
    )

    try:
        async with PersonalAssistant(
            settings, model=model, checkpoint_store=InMemoryCheckpointStore()
        ) as assistant:
            res = await assistant.ask("What is 6 * 7?")
            assert "6 * 7 = 42" in (res.content or "")
            assert res.iterations == 2
            assert len(seen) == 2

            inputs: Iterator[str] = iter(["   ", "/help", "/tools", "/clear", "/exit"])
            code = await run_chat_loop(assistant, input_fn=lambda _p: next(inputs))
            assert code == 0
    finally:
        await client.aclose()

    out = capsys.readouterr().out
    assert "SlimStack Tool-Calling Assistant" in out
    assert "Available commands:" in out
    assert "generate_password" in out
    assert "calculate" in out
    assert "Conversation history cleared." in out
    assert "Goodbye!" in out


def test_cli_ask_rejects_empty_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["ask", "   "]) == 1
    assert "Prompt must not be empty" in capsys.readouterr().err
