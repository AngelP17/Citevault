from __future__ import annotations

from pathlib import Path

# Fixture and tooling dirs excluded when the repo root is used as the live vault.
REPO_ROOT_SKIP_DIRS = frozenset(
    {
        ".data",
        "demo_vault",
        "frontend",
    }
)

ALWAYS_SKIP_DIRS = frozenset(
    {
        ".git",
        ".obsidian",
        ".smart-env",
        ".citevault",
        ".backups",
        ".data",
        "node_modules",
        "dist",
        "build",
        "coverage",
        "logs",
        "reports",
        "__pycache__",
    }
)


def is_repo_root(path: Path) -> bool:
    root = path.resolve()
    return (root / "pyproject.toml").exists() and (root / "src" / "citevault").exists()


def filesystem_skip_parts(root: Path) -> frozenset[str]:
    return ALWAYS_SKIP_DIRS | (REPO_ROOT_SKIP_DIRS if is_repo_root(root) else frozenset())


def denied_vault_path(path: str, root: Path | None = None) -> bool:
    parts = Path(path.replace("\\", "/")).parts
    denied = ALWAYS_SKIP_DIRS | (REPO_ROOT_SKIP_DIRS if root is not None and is_repo_root(root) else frozenset())
    return any(part.startswith(".") or part in denied for part in parts)
