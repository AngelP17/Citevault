#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from citevault.indexer import IncrementalIndexer
from citevault.vault_sources import ObsidianMCPVaultSource


class Handler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    transient_failures = 0

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        Handler.calls.append(payload)
        if (
            payload.get("method") == "tools/call"
            and payload.get("params", {}).get("name") == "vault_list"
            and Handler.transient_failures == 0
        ):
            Handler.transient_failures += 1
            self.send_response(503)
            self.end_headers()
            return
        if payload["method"] == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}
        elif payload["method"] == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        else:
            params = payload["params"]
            tool = params["name"]
            args = params.get("arguments", {})
            result = self.call_tool(tool, args)

        body = json.dumps({"jsonrpc": "2.0", "id": payload.get("id"), "result": result}).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("mcp-session-id", "fake-session")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def call_tool(tool: str, args: dict) -> object:
        if tool == "vault_list":
            path = args.get("path", "")
            if path == "":
                return {"content": [{"type": "text", "text": json.dumps({"files": ["Agent Skills/", "Credentials & Access/"]})}]}
            elif path == "Agent Skills":
                return {"content": [{"type": "text", "text": json.dumps({"files": ["rag-architect.md"]})}]}
            elif path == "Credentials & Access":
                return {"content": [{"type": "text", "text": json.dumps({"files": ["key.md"]})}]}
            return {"content": [{"type": "text", "text": json.dumps({"files": []})}]}
        if tool == "vault_read":
            if args["path"].startswith("Credentials"):
                return {"content": [{"type": "text", "text": "api_key = sk-secretsecretsecretsecret"}]}
            return {
                "content": [
                    {
                        "type": "text",
                        "text": "---\nsecurity_scope: safe\n---\n# RAG Architect\nHandles Obsidian RAG memory retrieval.",
                    }
                ]
            }
        return {"content": [{"type": "text", "text": ""}]}

    def log_message(self, format: str, *args: object) -> None:
        return


with tempfile.TemporaryDirectory() as tmp:
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    old_env = {key: os.environ.get(key) for key in ("OBSIDIAN_MCP_URL", "OBSIDIAN_MCP_LIST_TOOL", "OBSIDIAN_MCP_READ_TOOL")}
    try:
        os.environ["OBSIDIAN_MCP_URL"] = f"http://127.0.0.1:{server.server_port}/mcp/"
        os.environ["OBSIDIAN_MCP_LIST_TOOL"] = "vault_list"
        os.environ["OBSIDIAN_MCP_READ_TOOL"] = "vault_read"
        source = ObsidianMCPVaultSource(mcporter_bin="/path/that/must/not/run")
        indexed, stats = IncrementalIndexer(Path(tmp), manifest_path=Path(tmp) / "manifest.json", vault_source=source).run()
        assert stats.scanned == 2, stats
        assert stats.skipped_files == 1, stats
        assert len(indexed.chunks) == 1, indexed.chunks
        assert indexed.chunks[0].path == "Agent Skills/rag-architect.md"
        assert source.read_file("Agent Skills/rag-architect.md").startswith("---")
        read_calls = [call for call in Handler.calls if call.get("method") == "tools/call" and call["params"]["name"] == "vault_read"]
        assert len(read_calls) == 2, Handler.calls
        assert Handler.transient_failures == 1
    finally:
        server.shutdown()
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

print("test_http_mcp_source passed")
