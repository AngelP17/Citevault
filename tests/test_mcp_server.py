"""Talks to `citevault mcp` the way an agent does: a real MCP client over stdio."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys

import pytest

from .conftest import DEMO

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402


def vault_fingerprint(root):
    files = (path for path in sorted(root.rglob("*")) if path.is_file())
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


async def session_calls(home):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "citevault.cli", "mcp", "--demo"],
        env={"PATH": os.environ.get("PATH", ""), "CITEVAULT_HOME": str(home), "CITEVAULT_MEMORY_CAPTURE": "1"},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        tools = (await session.list_tools()).tools
        answer = await session.call_tool("ask", {"question": "Which breaker feeds the oven?"})
        again = await session.call_tool("ask", {"question": "How often do I feed the starter?"})
        missing = await session.call_tool("ask", {"question": "Who won the 1998 World Cup?"})
        secret = await session.call_tool("ask", {"question": "What is the api key?"})
        found = await session.call_tool("retrieve", {"question": "Which breaker feeds the oven?", "limit": 3})
        return init, tools, answer, again, missing, secret, found


def test_a_real_client_can_ask_and_retrieve_without_writing_to_the_vault(isolated):
    before = vault_fingerprint(DEMO)
    init, tools, answer, again, missing, secret, found = asyncio.run(asyncio.wait_for(session_calls(isolated), 60))

    assert init.serverInfo.name == "citevault"
    assert {tool.name for tool in tools} == {"ask", "retrieve"}
    for tool in tools:
        assert tool.annotations is not None and tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False

    assert not answer.isError
    body = answer.structuredContent
    assert body is not None
    assert "Breaker 14 feeds the oven" in body["answer"]
    assert body["citations"][0]["source"] == "Kitchen/Oven Runbook.md"
    assert "Breaker 14" in body["citations"][0]["quote"]

    assert again.structuredContent["citations"][0]["source"] == "Kitchen/Sourdough Starter.md"
    assert missing.structuredContent["citations"] == []
    assert missing.structuredContent["confidence"] == "insufficient_context"
    assert secret.structuredContent["confidence"] == "refuse_secret"

    notes = found.structuredContent["notes"]
    assert 1 <= len(notes) <= 3 and notes[0]["source"] == "Kitchen/Oven Runbook.md"

    # Capture was asked for in the environment and still nothing was written.
    assert vault_fingerprint(DEMO) == before
    assert any((isolated / "traces").glob("*.jsonl"))
