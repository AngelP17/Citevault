from __future__ import annotations

import hmac
import json
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .cli import apply_memory_record, json_default
from .config import load_rules
from .documents import load_markdown_text
from .graph import build_graph_manifest, build_link_index
from .indexer import IncrementalIndexer
from .memory import MemoryStore
from .observability import read_traces
from .runtime import ObsidianRuntime, capture_enabled, clear_shared_indexers
from .security import SecretGate
from .state import demo_vault, manifest_path, report_dir
from .vault_sources import source_from_env

DEFAULT_HOSTS = "127.0.0.1,localhost,[::1]"
CONSOLE_CACHE_SECONDS = 15.0


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


def active_vault() -> Path:
    """The vault this server was started with. A request can never choose another one."""
    configured = os.getenv("CITEVAULT_VAULT")
    if configured:
        return Path(configured)
    demo = demo_vault()
    if demo is None:
        raise HTTPException(status_code=503, detail="no vault configured; start with: citevault serve --vault PATH")
    return demo


def console_dir() -> Path | None:
    built = Path(__file__).resolve().parent / "console"
    return built if (built / "index.html").exists() else None


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _jsonable(value: object):
    return json.loads(json.dumps(value, default=json_default))


# No interactive docs: that page loads its scripts from a public CDN.
app = FastAPI(title="Citevault", docs_url=None, redoc_url=None)

# Requests addressed to any other host name are refused. This stops a web page
# from reaching the local server by pointing its own domain at 127.0.0.1.
_hosts = [host.strip() for host in os.getenv("CITEVAULT_ALLOWED_HOSTS", DEFAULT_HOSTS).split(",") if host.strip()]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=_hosts)

# Indexing takes a file lock, so questions are answered one at a time.
_ASK_LOCK = threading.Lock()
_DOCS_LOCK = threading.Lock()
_DOCS_CACHE: dict[str, tuple[float, list]] = {}


@app.middleware("http")
async def require_token(request: Request, call_next):
    token = os.getenv("CITEVAULT_API_TOKEN", "")
    path = request.url.path
    if not token or not path.startswith("/api/") or path == "/api/health":
        return await call_next(request)
    supplied = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not supplied or not hmac.compare_digest(supplied.encode(), token.encode()):
        return Response('{"detail": "authentication required"}', 401, {"WWW-Authenticate": "Bearer"}, "application/json")
    return await call_next(request)


def load_notes() -> list:
    """Every note in the vault, cached briefly because several screens need it at once."""
    vault = active_vault()
    key = str(vault.resolve())
    with _DOCS_LOCK:
        cached = _DOCS_CACHE.get(key)
        if cached and time.monotonic() - cached[0] < CONSOLE_CACHE_SECONDS:
            return cached[1]
        docs = [load_markdown_text(item.text, item.path) for item in source_from_env(vault).list_markdown()]
        _DOCS_CACHE.clear()
        _DOCS_CACHE[key] = (time.monotonic(), docs)
        return docs


def held_back(docs: list) -> list[dict]:
    gate = SecretGate()
    rows = []
    for doc in docs:
        decision = gate.check(doc.path, doc.text, doc.frontmatter)
        if not decision.allowed:
            stage = "folder" if "path fragment" in decision.reason else "content" if "content" in decision.reason else "frontmatter"
            rows.append({"path": doc.path, "reason": decision.reason, "stage": stage})
    return rows


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/status")
def status() -> dict:
    vault = active_vault()
    docs = load_notes()
    demo = demo_vault()
    return {
        "vault": vault.name,
        "is_demo": demo is not None and vault.resolve() == demo.resolve(),
        "notes": len(docs),
        "held_back": len(held_back(docs)),
        "domains": sorted(load_rules(vault).domains),
        "answers": os.getenv("CITEVAULT_LLM_MODEL", "llm")
        if os.getenv("CITEVAULT_LLM_PROVIDER", "quotes") not in {"", "quotes", "none"}
        else "quotes",
        "embeddings": os.getenv("CITEVAULT_EMBEDDING_PROVIDER", "hash"),
        "vector_store": os.getenv("CITEVAULT_VECTOR_STORE", "memory"),
        "memory_capture": capture_enabled(),
    }


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    with _ASK_LOCK:
        result = ObsidianRuntime(active_vault(), reuse_index=True).query(request.query)
    # The trace has the per-stage detail that the console shows.
    trace = next((row for row in read_traces(limit=50) if row["answer_id"] == result["answer_id"]), {})
    return _jsonable({**trace, "index_stats": result["index_stats"], "memory_proposal": result["memory_proposal"]})


@app.get("/api/traces")
def traces(limit: int = 20) -> list[dict]:
    return read_traces(limit=max(1, min(limit, 200)))


@app.get("/api/graph")
def graph() -> dict:
    """Notes and the links between them. Held-back notes are left out."""
    docs = load_notes()
    hidden = {row["path"] for row in held_back(docs)}
    visible = [doc for doc in docs if doc.path not in hidden]
    manifest = build_graph_manifest(visible, load_rules(active_vault()))
    link_index = build_link_index(visible)
    edges = {
        (doc.path, link_index[link]) for doc in visible for link in doc.links_out if link in link_index and link_index[link] != doc.path
    }
    return {
        "nodes": [{"id": path, "title": meta["title"], "domain": meta["domain"]} for path, meta in manifest.items()],
        "edges": [{"source": source, "target": target} for source, target in sorted(edges)],
    }


@app.get("/api/security")
def security() -> dict:
    gate = SecretGate()
    docs = load_notes()
    return {
        "seen": len(docs),
        "held_back": held_back(docs),
        "policy": {
            "path_fragments": gate.denied_path_fragments,
            "security_scopes": sorted(gate.denied_security_scopes),
            "content_patterns": len(gate.patterns),
        },
    }


@app.get("/api/index")
def index_state() -> dict:
    files = _read_json(manifest_path()).get("files", {})
    return {"files": len(files), "chunks": sum(len(item.get("chunk_ids", [])) for item in files.values())}


@app.post("/api/index")
def rebuild_index() -> dict:
    vault = active_vault()
    with _ASK_LOCK:
        clear_shared_indexers()
        _, stats = IncrementalIndexer(vault, vault_source=source_from_env(vault)).run()
    _DOCS_CACHE.clear()
    return _jsonable(stats)


@app.get("/api/evals")
def evals() -> dict:
    """The last evaluation run on this machine, if there was one. See evals/README.md."""
    return {"retrieval": _read_json(report_dir() / "retrieval.json"), "answers": _read_json(report_dir() / "answers.json")}


@app.get("/api/memory")
def memory(status: str | None = None) -> list[dict]:
    return [record.to_dict() for record in MemoryStore(active_vault()).list(status=status)]


@app.post("/api/memory/{memory_id}/{decision}")
def decide_memory(memory_id: str, decision: str) -> dict:
    statuses = {"approve": "approved", "reject": "rejected", "forget": "forgotten"}
    store = MemoryStore(active_vault())
    record = store.get(memory_id)
    if record is None:
        raise HTTPException(status_code=404, detail="memory not found")
    if decision == "apply":
        try:
            return apply_memory_record(active_vault(), record)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if decision not in statuses:
        raise HTTPException(status_code=422, detail="decision must be approve, reject, forget or apply")
    return store.decide(memory_id, statuses[decision]).to_dict()


if (_console := console_dir()) is not None:
    app.mount("/", StaticFiles(directory=_console, html=True), name="console")
