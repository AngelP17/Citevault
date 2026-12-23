from __future__ import annotations

import hashlib
import json
import os
import shlex
import ssl
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .schema import normalize_path
from .vault_paths import denied_vault_path, filesystem_skip_parts


@dataclass(frozen=True)
class VaultFile:
    path: str
    text: str
    content_hash: str


class VaultSource(Protocol):
    def list_markdown(self) -> list[VaultFile]: ...

    def read_file(self, path: str) -> str: ...


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_text_safe(path: Path) -> str:
    target = str(path)
    if os.name == "nt":
        resolved = str(path.resolve())
        if not resolved.startswith("\\\\?\\"):
            target = "\\\\?\\" + resolved
    with open(target, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    return max(minimum, value)


def _env_float(name: str, default: float, minimum: float = 0.1) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    return max(minimum, value)


def _apply_source_file_limit(paths: list[str]) -> list[str]:
    raw = os.getenv("OBSIDIAN_SOURCE_MAX_FILES", "").strip()
    if not raw:
        return paths
    limit = _env_int("OBSIDIAN_SOURCE_MAX_FILES", len(paths))
    if len(paths) > limit:
        raise ValueError(
            f"vault source returned {len(paths)} markdown files, exceeding OBSIDIAN_SOURCE_MAX_FILES={limit}; "
            "raise the limit or narrow the source before indexing"
        )
    return paths


class FilesystemVaultSource:
    def __init__(self, root: Path):
        self.root = root
        self._skip_parts = filesystem_skip_parts(root)
        # A note is read again only when its file changes. Kept for as long as
        # this source lives, which in a long-running server is across questions.
        self._seen: dict[Path, tuple[tuple[int, int, int, int], VaultFile]] = {}

    def list_markdown(self) -> list[VaultFile]:
        files: list[VaultFile] = []
        seen: dict[Path, tuple[tuple[int, int, int, int], VaultFile]] = {}
        for path in sorted(self.root.rglob("*.md")):
            relative_parts = path.relative_to(self.root).parts
            if any(part.startswith(".") for part in relative_parts):
                continue
            if any(part in self._skip_parts for part in relative_parts):
                continue
            info = path.stat()
            signature = (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino)
            cached = self._seen.get(path)
            if cached is not None and cached[0] == signature:
                vault_file = cached[1]
            else:
                text = read_text_safe(path)
                vault_file = VaultFile(normalize_path(path, self.root), text, content_hash(text))
            seen[path] = (signature, vault_file)
            files.append(vault_file)
        self._seen = seen
        return files

    def read_file(self, path: str) -> str:
        target = (self.root / path).resolve()
        root = self.root.resolve()
        if root not in target.parents and target != root:
            raise ValueError(f"Refusing to read outside vault root: {path}")
        return read_text_safe(target)


class ObsidianMCPVaultSource:
    """Read vault notes through an Obsidian MCP server via mcporter.

    Supports two modes:

    - a configured mcporter server, using `OBSIDIAN_MCP_SERVER`
    - a native HTTP MCP endpoint, using `OBSIDIAN_MCP_URL`

    The Obsidian Local REST API with MCP plugin exposes `vault_list` and
    `vault_read` at its `/mcp/` endpoint. For that mode, set
    `OBSIDIAN_MCP_URL=https://127.0.0.1:27124/mcp/` and
    `OBSIDIAN_MCP_AUTH_HEADER`, `OBSIDIAN_REST_API_KEY`, or `OBSIDIAN_API_KEY`.

    - OBSIDIAN_MCP_SERVER
    - OBSIDIAN_MCP_URL
    - OBSIDIAN_MCP_LIST_TOOL
    - OBSIDIAN_MCP_READ_TOOL
    - OBSIDIAN_MCP_AUTH_HEADER
    - OBSIDIAN_MCP_VERIFY_TLS
    - OBSIDIAN_REST_API_KEY
    - MCPORTER_BIN
    """

    def __init__(
        self,
        server: str | None = None,
        list_tool: str | None = None,
        read_tool: str | None = None,
        mcporter_bin: str | None = None,
    ):
        self.server: str = server or os.getenv("OBSIDIAN_MCP_SERVER") or "obsidian-mcp-server"
        self.http_url = os.getenv("OBSIDIAN_MCP_URL", "")
        self.list_tool = list_tool or os.getenv("OBSIDIAN_MCP_LIST_TOOL") or ("vault_list" if self.http_url else "obsidian_list_notes")
        self.read_tool = read_tool or os.getenv("OBSIDIAN_MCP_READ_TOOL") or ("vault_read" if self.http_url else "obsidian_get_note")
        self.mcporter_bin: str = mcporter_bin or os.getenv("MCPORTER_BIN") or "mcporter"
        self.auth_header = os.getenv("OBSIDIAN_MCP_AUTH_HEADER", "")
        self.timeout_seconds = _env_float("OBSIDIAN_MCP_TIMEOUT_SECONDS", 20.0)
        self.max_retries = _env_int("OBSIDIAN_MCP_MAX_RETRIES", 2, minimum=0)
        self.retry_base_seconds = _env_float("OBSIDIAN_MCP_RETRY_BASE_SECONDS", 0.5)
        self.verify_tls = os.getenv("OBSIDIAN_MCP_VERIFY_TLS", "").lower() in {"1", "true", "yes"}
        self._request_id = 0
        self._session_id = ""
        self._initialized = False
        self._read_cache: dict[str, str] = {}
        api_key = os.getenv("OBSIDIAN_REST_API_KEY", "") or os.getenv("OBSIDIAN_API_KEY", "")
        if not self.auth_header and api_key:
            self.auth_header = f"Authorization=Bearer {api_key}"

    def list_markdown(self) -> list[VaultFile]:
        paths = _apply_source_file_limit(self._list_markdown_paths())
        files: list[VaultFile] = []
        for path in sorted(path for path in paths if path.endswith(".md") and not denied_vault_path(path)):
            text = self.read_file(path)
            files.append(VaultFile(path=path, text=text, content_hash=content_hash(text)))
        return files

    def read_file(self, path: str) -> str:
        if path in self._read_cache:
            return self._read_cache[path]
        read_payload = self._call(self.read_tool, self._read_args(path))
        text = self._extract_text(read_payload)
        self._read_cache[path] = text
        return text

    def _list_markdown_paths(self) -> list[str]:
        if self.list_tool == "vault_list":
            found: list[str] = []
            pending = [""]
            seen_dirs: set[str] = set()
            while pending:
                directory = pending.pop()
                if directory in seen_dirs:
                    continue
                seen_dirs.add(directory)
                payload = self._call(self.list_tool, self._list_args(directory))
                for entry in self._extract_paths(payload):
                    path = f"{directory.rstrip('/')}/{entry}".strip("/") if directory else entry
                    if denied_vault_path(path):
                        continue
                    if path.endswith("/"):
                        pending.append(path.rstrip("/"))
                    elif path.endswith(".md"):
                        found.append(path)
            return found
        paths_payload = self._call(self.list_tool, self._list_args(""))
        return self._extract_paths(paths_payload)

    def _call(self, tool: str, args: dict) -> object:
        if self.http_url:
            return self._call_http(tool, args)
        command = [self.mcporter_bin] if Path(self.mcporter_bin).exists() else shlex.split(self.mcporter_bin)
        if (
            os.name == "nt"
            and command
            and Path(command[0]).is_file()
            and Path(command[0]).suffix.lower() not in {".exe", ".bat", ".cmd", ".ps1"}
        ):
            command = [sys.executable, *command]
        command += ["call"]
        command += [f"{self.server}.{tool}"]
        command += ["--args", json.dumps(args), "--output", "json"]
        try:
            completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Obsidian MCP tool {tool} timed out after {self.timeout_seconds:g}s") from exc
        stdout = completed.stdout.strip()
        return json.loads(stdout) if stdout else {}

    def _call_http(self, tool: str, args: dict) -> object:
        self._ensure_http_initialized()
        self._request_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }
        body, _ = self._post_http(payload)
        if isinstance(body, dict) and body.get("error"):
            raise RuntimeError(f"Obsidian HTTP MCP tool {tool} failed: {body['error']}")
        return self._unwrap_json_rpc(body)

    def _ensure_http_initialized(self) -> None:
        if self._initialized:
            return
        self._request_id += 1
        initialize = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "citevault", "version": "0.1.0"},
            },
        }
        _, headers = self._post_http(initialize)
        session_id = headers.get("mcp-session-id") or headers.get("Mcp-Session-Id")
        if session_id:
            self._session_id = session_id
        try:
            self._post_http({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        except Exception:
            pass
        self._initialized = True

    def _post_http(self, payload: dict) -> tuple[object, dict[str, str]]:
        for attempt in range(self.max_retries + 1):
            headers = {
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                **self._http_auth_headers(),
            }
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id
            request = Request(self.http_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            try:
                with urlopen(request, context=self._context(), timeout=self.timeout_seconds) as response:
                    raw = response.read().decode("utf-8")
                    content_type = response.headers.get("content-type", "")
                    response_headers = dict(response.headers)
                body = self._parse_http_body(raw, content_type)
                return body, response_headers
            except HTTPError as exc:
                if exc.code < 500 or attempt >= self.max_retries:
                    raise
            except (TimeoutError, URLError):
                if attempt >= self.max_retries:
                    raise
            time.sleep(self.retry_base_seconds * (2**attempt))
        raise RuntimeError("Obsidian MCP retry loop exited unexpectedly")

    def _http_auth_headers(self) -> dict[str, str]:
        if not self.auth_header:
            return {}
        if "=" in self.auth_header and ":" not in self.auth_header.split("=", 1)[0]:
            key, value = self.auth_header.split("=", 1)
            return {key.strip(): value.strip()}
        if ":" in self.auth_header:
            key, value = self.auth_header.split(":", 1)
            return {key.strip(): value.strip()}
        return {"Authorization": self.auth_header.strip()}

    def _context(self) -> ssl.SSLContext | None:
        return None if self.verify_tls else ssl._create_unverified_context()

    @staticmethod
    def _parse_http_body(raw: str, content_type: str) -> object:
        if "text/event-stream" in content_type:
            events = []
            for line in raw.splitlines():
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data and data != "[DONE]":
                        events.append(json.loads(data))
            if not events:
                return {}
            return events[-1]
        return json.loads(raw) if raw.strip() else {}

    @staticmethod
    def _unwrap_json_rpc(payload: object) -> object:
        if isinstance(payload, dict) and "result" in payload and set(payload).intersection({"jsonrpc", "id"}):
            return payload["result"]
        return payload

    def _list_args(self, path: str = "") -> dict:
        if self.list_tool == "vault_list":
            return {"path": path}
        if self.list_tool == "obsidian_list_notes":
            return {"path": "", "depth": 20, "extension": "md"}
        return {}

    def _read_args(self, path: str) -> dict:
        if self.read_tool == "obsidian_get_note":
            return {"path": path, "format": "content"}
        return {"path": path}

    @staticmethod
    def _extract_paths(payload: object) -> list[str]:
        if isinstance(payload, list):
            return [str(item.get("path", item)) if isinstance(item, dict) else str(item) for item in payload]
        if isinstance(payload, dict):
            if isinstance(payload.get("content"), list):
                extracted: list[str] = []
                for item in payload["content"]:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        extracted.extend(ObsidianMCPVaultSource._extract_paths_from_text(item["text"]))
                if extracted:
                    return extracted
            for key in ("files", "paths", "notes", "entries", "items", "result"):
                value = payload.get(key)
                if isinstance(value, list):
                    return ObsidianMCPVaultSource._extract_paths(value)
                if isinstance(value, dict):
                    try:
                        nested = ObsidianMCPVaultSource._extract_paths(value)
                    except ValueError:
                        nested = []
                    if nested:
                        return nested
        raise ValueError(f"Could not extract note paths from Obsidian MCP payload: {payload!r}")

    @staticmethod
    def _extract_paths_from_text(text: str) -> list[str]:
        stripped = text.strip()
        if not stripped:
            return []
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            return [line.strip() for line in stripped.splitlines() if line.strip()]
        return ObsidianMCPVaultSource._extract_paths(decoded)

    @staticmethod
    def _extract_text(payload: object) -> str:
        if isinstance(payload, str):
            return payload
        if isinstance(payload, dict):
            if isinstance(payload.get("content"), list):
                parts = [
                    item.get("text", "") for item in payload["content"] if isinstance(item, dict) and isinstance(item.get("text"), str)
                ]
                if parts:
                    return "\n".join(parts)
            for key in ("content", "text", "markdown", "body", "result"):
                value = payload.get(key)
                if isinstance(value, str):
                    return value
                if isinstance(value, dict):
                    nested = ObsidianMCPVaultSource._extract_text(value)
                    if nested:
                        return nested
        raise ValueError(f"Could not extract note content from Obsidian MCP payload: {payload!r}")

    @staticmethod
    def _is_hidden(path: str) -> bool:
        return any(part.startswith(".") for part in Path(path).parts)


class ObsidianRestVaultSource:
    """Read vault notes through the Obsidian Local REST API plugin."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        verify_tls: bool | None = None,
    ):
        self.base_url = (base_url or os.getenv("OBSIDIAN_REST_URL") or "https://127.0.0.1:27124").rstrip("/")
        self.api_key = api_key or os.getenv("OBSIDIAN_REST_API_KEY", "")
        if not self.api_key:
            raise ValueError("OBSIDIAN_REST_API_KEY is required when OBSIDIAN_REST_ENABLED is set")
        if verify_tls is None:
            verify_tls = os.getenv("OBSIDIAN_REST_VERIFY_TLS", "").lower() in {"1", "true", "yes"}
        self.verify_tls = verify_tls
        self.timeout_seconds = _env_float("OBSIDIAN_REST_TIMEOUT_SECONDS", 20.0)
        self.read_concurrency = _env_int("OBSIDIAN_REST_READ_CONCURRENCY", 8)
        self._read_cache: dict[str, str] = {}

    def list_markdown(self) -> list[VaultFile]:
        found: list[str] = []
        pending = [""]
        seen_dirs: set[str] = set()
        while pending:
            directory = pending.pop()
            if directory in seen_dirs:
                continue
            seen_dirs.add(directory)
            payload = self._get_json(self._vault_url(directory))
            for entry in self._extract_files(payload):
                path = f"{directory.rstrip('/')}/{entry}".strip("/") if directory else entry
                if denied_vault_path(path):
                    continue
                if path.endswith("/"):
                    pending.append(path.rstrip("/"))
                elif path.endswith(".md"):
                    found.append(path)

        paths = sorted(_apply_source_file_limit(found))
        if self.read_concurrency <= 1 or len(paths) <= 1:
            files = [self._read_vault_file(path) for path in paths]
        else:
            with ThreadPoolExecutor(max_workers=min(self.read_concurrency, len(paths))) as executor:
                files = list(executor.map(self._read_vault_file, paths))
        return files

    def read_file(self, path: str) -> str:
        if path not in self._read_cache:
            self._read_cache[path] = self._get_text(self._vault_url(path))
        return self._read_cache[path]

    def _read_vault_file(self, path: str) -> VaultFile:
        text = self.read_file(path)
        return VaultFile(path=path, text=text, content_hash=content_hash(text))

    def _vault_url(self, path: str) -> str:
        if not path:
            return f"{self.base_url}/vault/"
        return f"{self.base_url}/vault/{quote(path)}"

    def _request(self, url: str) -> Request:
        return Request(url, headers={"Authorization": f"Bearer {self.api_key}"})

    def _context(self) -> ssl.SSLContext | None:
        return None if self.verify_tls else ssl._create_unverified_context()

    def _get_json(self, url: str) -> object:
        with urlopen(self._request(url), context=self._context(), timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def _get_text(self, url: str) -> str:
        with urlopen(self._request(url), context=self._context(), timeout=self.timeout_seconds) as response:
            return response.read().decode("utf-8")

    @staticmethod
    def _extract_files(payload: object) -> list[str]:
        if isinstance(payload, dict) and isinstance(payload.get("files"), list):
            return [str(item) for item in payload["files"]]
        if isinstance(payload, list):
            return [str(item) for item in payload]
        raise ValueError(f"Could not extract files from Obsidian REST payload: {payload!r}")

    @staticmethod
    def _is_hidden(path: str) -> bool:
        return any(part.startswith(".") for part in Path(path).parts)


def source_from_env(vault_root: Path | None = None) -> VaultSource:
    rest_enabled = os.getenv("OBSIDIAN_REST_ENABLED", "").lower() in {"1", "true", "yes"}
    if rest_enabled:
        return ObsidianRestVaultSource()
    enabled = os.getenv("OBSIDIAN_MCP_ENABLED", "").lower() in {"1", "true", "yes"}
    if enabled:
        if (
            os.getenv("OBSIDIAN_REST_API_KEY")
            and not os.getenv("OBSIDIAN_MCP_URL")
            and os.getenv("OBSIDIAN_MCP_SERVER", "obsidian-mcp-server") == "obsidian-mcp-server"
        ):
            return ObsidianRestVaultSource()
        return ObsidianMCPVaultSource()
    if vault_root is None:
        raise ValueError("vault_root is required when OBSIDIAN_MCP_ENABLED is not set")
    return FilesystemVaultSource(vault_root)
