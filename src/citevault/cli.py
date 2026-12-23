from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path

from .config import RulesError, load_rules
from .export.sanitized_vault import export_sanitized_vault
from .indexer import IncrementalIndexer
from .memory import MemoryStore
from .observability import read_traces
from .routing import DomainRouter
from .runtime import ObsidianRuntime
from .security import SecretGate
from .state import demo_vault, state_dir
from .vault_sources import source_from_env

ENV_FILE = ".citevault.env"
MEMORY_STATUSES = ["draft", "approved", "rejected", "forgotten", "superseded"]
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class UsageError(Exception):
    """A problem the person can fix. Printed without a stack trace."""


def json_default(value):
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return str(value)


def emit(payload: object) -> None:
    print(json.dumps(payload, indent=2, default=json_default, sort_keys=True, ensure_ascii=False))


def load_env_file(path: Path) -> dict[str, str]:
    """Read KEY=value lines. Variables that are already set win."""
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_value = stripped.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        try:
            value = shlex.split(raw_value, comments=False, posix=True)[0] if raw_value.strip() else ""
        except ValueError:
            value = raw_value.strip().strip("'\"")
        os.environ[key] = value
        loaded[key] = value
    return loaded


def resolve_vault(args: argparse.Namespace) -> Path:
    """Never fall back to the current folder: indexing the wrong place is worse than an error."""
    if getattr(args, "demo", False):
        demo = demo_vault()
        if demo is None:
            raise UsageError("the demo vault only ships with a source checkout; pass --vault PATH instead")
        return demo
    chosen = getattr(args, "vault", None) or os.getenv("CITEVAULT_VAULT")
    if not chosen:
        raise UsageError("which vault? pass --vault PATH, set CITEVAULT_VAULT, or try --demo")
    vault = Path(chosen).expanduser()
    if not vault.is_dir():
        raise UsageError(f"vault folder not found: {vault}")
    return vault


def cmd_index(args: argparse.Namespace) -> int:
    vault = resolve_vault(args)
    _, stats = IncrementalIndexer(vault, vault_source=source_from_env(vault)).run()
    emit({"vault": str(vault), "stats": stats})
    return 0


def cmd_route(args: argparse.Namespace) -> int:
    emit(DomainRouter(load_rules(resolve_vault(args))).route(args.query))
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    hits, route = ObsidianRuntime(resolve_vault(args)).retrieve(args.query)
    emit({"route": route, "hits": [{"source": hit.chunk.path, "score": round(hit.score, 4), "reason": hit.reason} for hit in hits]})
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    result = ObsidianRuntime(resolve_vault(args)).query(args.query)
    if args.json:
        emit(result)
        return 0
    print(result["answer"])
    if result["citations"]:
        print("\nSources:")
        for item in result["citations"]:
            print(f"  [{item['number']}] {item['source']}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    try:
        stats = export_sanitized_vault(resolve_vault(args), Path(args.out).expanduser())
    except FileExistsError as exc:
        raise UsageError(str(exc)) from exc
    emit({"out": args.out, "copied": stats.copied, "left_out": stats.skipped})
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    vault = resolve_vault(args)
    if args.host not in LOOPBACK and not os.getenv("CITEVAULT_API_TOKEN"):
        raise UsageError(f"refusing to listen on {args.host} without CITEVAULT_API_TOKEN: anyone on the network could read your notes")
    os.environ["CITEVAULT_VAULT"] = str(vault.resolve())
    from .api import app, console_dir

    if console_dir() is None:
        print("The web console is not built, so only the API is available. Build it with: make console", file=sys.stderr)
    print(f"Citevault is reading {vault} at http://{args.host}:{args.port}", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    vault = resolve_vault(args)
    try:
        import mcp  # noqa: F401

        from .mcp_server import serve_stdio
    except ImportError as exc:
        raise UsageError("the MCP server needs the mcp extra: pip install 'citevault[mcp]' or uv sync --extra mcp") from exc
    serve_stdio(vault)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    vault = resolve_vault(args)
    checks: list[tuple[str, bool, str]] = []
    try:
        rules = load_rules(vault)
        checks.append(("rules", True, f"{len(rules.domains)} domains" if rules.domains else "none, every note is searched"))
    except RulesError as exc:
        checks.append(("rules", False, str(exc)))
        rules = None
    gate = SecretGate()
    checks.append(("secret gate", not gate.check("note.md", "api_key: fake_demo_key_123456789", {}).allowed, "blocks a planted key"))
    if rules is not None:
        try:
            _, stats = IncrementalIndexer(
                vault, manifest_path=state_dir() / "doctor.json", vault_source=source_from_env(vault), rules=rules
            ).run()
            checks.append(
                (
                    "index",
                    stats.scanned > stats.skipped_files,
                    f"{stats.scanned} notes read, {stats.skipped_files} held back by the secret gate",
                )
            )
        except Exception as exc:
            checks.append(("index", False, f"{type(exc).__name__}: {exc}"))
    failed = [name for name, ok, _ in checks if not ok]
    print(f"vault: {vault}")
    for name, ok, detail in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    return 1 if failed else 0


def cmd_trace(args: argparse.Namespace) -> int:
    row = next((row for row in read_traces() if row.get("answer_id") == args.answer_id), None)
    if row is None:
        raise UsageError(f"trace not found: {args.answer_id}")
    emit(row)
    return 0


def apply_memory_record(vault_root: Path, record: object) -> dict:
    target_note = getattr(record, "target_note", None)
    if not target_note:
        raise ValueError("record has no target_note; refusing to apply")
    if getattr(record, "status", "") != "approved":
        raise ValueError("record must be approved before it can be applied")
    note_path = (vault_root / target_note).resolve()
    if vault_root.resolve() not in note_path.parents:
        raise ValueError("target_note escapes the vault root")
    if not note_path.exists():
        raise FileNotFoundError(f"target note does not exist: {target_note}")
    applied_at = datetime.now(UTC).isoformat()
    with note_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n\n## Applied memory ({applied_at})\n\n{getattr(record, 'text', '')}\n")
    return {"memory_id": getattr(record, "memory_id", ""), "target_note": target_note, "applied_at": applied_at}


def cmd_memory_list(args: argparse.Namespace) -> int:
    emit([record.to_dict() for record in MemoryStore(resolve_vault(args)).list(status=args.status)])
    return 0


def cmd_memory_decide(args: argparse.Namespace) -> int:
    try:
        emit(MemoryStore(resolve_vault(args)).decide(args.memory_id, args.status).to_dict())
    except KeyError as exc:
        raise UsageError(f"memory not found: {args.memory_id}") from exc
    return 0


def cmd_memory_apply(args: argparse.Namespace) -> int:
    vault = resolve_vault(args)
    record = MemoryStore(vault).get(args.memory_id)
    if record is None:
        raise UsageError(f"memory not found: {args.memory_id}")
    try:
        emit(apply_memory_record(vault, record))
    except (OSError, ValueError) as exc:
        raise UsageError(str(exc)) from exc
    return 0


def build_parser() -> argparse.ArgumentParser:
    # SUPPRESS matters. With a normal default, the subcommand's own --vault would
    # overwrite one given before it, and "citevault --vault X ask" would quietly
    # read a different folder.
    shared = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    shared.add_argument("--vault", help="Folder that holds your notes.")
    shared.add_argument("--demo", action="store_true", help="Use the fictional demo vault.")
    shared.add_argument("--env-file", help=f"Settings file to load (default: {ENV_FILE}).")

    parser = argparse.ArgumentParser(prog="citevault", description="Ask your notes. Get quotes and their sources.", parents=[shared])
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, summary: str, parent=commands) -> argparse.ArgumentParser:
        sub = parent.add_parser(name, help=summary, description=summary, parents=[shared])
        sub.set_defaults(func=handler)
        return sub

    ask = add("ask", cmd_ask, "Answer a question with quotes from your notes.")
    ask.add_argument("query")
    ask.add_argument("--json", action="store_true", help="Print everything, for scripts and agents.")
    add("retrieve", cmd_retrieve, "List the notes that match, without an answer (JSON).").add_argument("query")
    add("route", cmd_route, "Show which domain a question goes to (JSON).").add_argument("query")
    add("index", cmd_index, "Read the vault and report what was indexed or held back.")
    serve = add("serve", cmd_serve, "Run the web console and its API.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    add("mcp", cmd_mcp, "Run a read-only MCP server over stdio, with ask and retrieve tools.")
    add("doctor", cmd_doctor, "Check the vault, its rules and the secret gate.")
    add("export", cmd_export, "Copy the vault without anything the secret gate holds back.").add_argument("--out", required=True)
    add("trace", cmd_trace, "Show how a past answer was found.").add_argument("answer_id")

    memory = commands.add_parser("memory", help="Review what agents asked to remember.").add_subparsers(
        dest="memory_command", required=True
    )
    add("list", cmd_memory_list, "List memories.", memory).add_argument("--status", choices=MEMORY_STATUSES, default=None)
    decide = add("decide", cmd_memory_decide, "Approve, reject or forget a memory.", memory)
    decide.add_argument("memory_id")
    decide.add_argument("status", choices=["approved", "rejected", "forgotten"])
    add("apply", cmd_memory_apply, "Append an approved memory to its target note.", memory).add_argument("memory_id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        load_env_file(Path(getattr(args, "env_file", ENV_FILE)))
        return args.func(args)
    except (UsageError, RulesError) as exc:
        print(f"citevault: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
