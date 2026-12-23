"""A read-only MCP server over stdio with two tools: ask and retrieve.

    citevault mcp --vault ~/Notes

It never writes to the vault: memory capture is forced off for this process,
and neither tool can choose another folder. Answers are logged under
CITEVAULT_HOME, which defaults to ~/.citevault here because an MCP client may
start the server from any folder.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from .runtime import ObsidianRuntime

INSTRUCTIONS = (
    "Searches one Obsidian vault on this computer. Use ask for an answer made of quotes from the notes, "
    "each with the note it came from. Use retrieve to see which notes match without an answer. "
    "If the notes do not cover a question, ask says so instead of guessing."
)

_LOCK = threading.Lock()


def ask(vault: Path, question: str) -> dict[str, Any]:
    with _LOCK:
        result = ObsidianRuntime(vault, reuse_index=True).query(question)
    return {
        "answer": result["answer"],
        "citations": [
            {"number": item["number"], "source": item["source"], "heading": item["heading"], "quote": item["quote"]}
            for item in result["citations"]
        ],
        "confidence": result["confidence_behavior"],
        "answer_id": result["answer_id"],
    }


def retrieve(vault: Path, question: str, limit: int = 6) -> dict[str, Any]:
    with _LOCK:
        hits, route = ObsidianRuntime(vault, reuse_index=True).retrieve(question)
    return {
        "domain": route.domain,
        "notes": [{"source": hit.chunk.path, "score": round(hit.score, 4), "reason": hit.reason} for hit in hits[: max(1, limit)]],
    }


def build_server(vault: Path):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP("citevault", instructions=INSTRUCTIONS, log_level="WARNING")
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

    @server.tool(name="ask", title="Ask the vault", annotations=read_only)
    def ask_tool(question: str) -> dict[str, Any]:
        """Answer a question with passages quoted from the notes, each with its source note.

        Returns the answer text, numbered citations (source, heading, quote), and how
        confident the match is: answer, answer_with_caveat, insufficient_context or
        refuse_secret. Questions that ask for keys or passwords are refused.
        """
        return ask(vault, question)

    @server.tool(name="retrieve", title="Find matching notes", annotations=read_only)
    def retrieve_tool(question: str, limit: int = 6) -> dict[str, Any]:
        """List the notes that best match a question, with scores, without writing an answer."""
        return retrieve(vault, question, limit)

    return server


def serve_stdio(vault: Path) -> None:
    os.environ["CITEVAULT_MEMORY_CAPTURE"] = "0"
    os.environ.setdefault("CITEVAULT_HOME", str(Path.home() / ".citevault"))
    build_server(vault.resolve()).run("stdio")
