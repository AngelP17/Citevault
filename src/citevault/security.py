from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SECRET_PATTERNS = [
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd|private[_-]?key)\b\s*[:=]\s*['\"]?[^'\"\s]{8,}"),
    re.compile(r"(?i)\bpostgres(?:ql)?://[^\s]+"),
    re.compile(r"(?i)\bmongodb(?:\+srv)?://[^\s]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
]


@dataclass
class GateDecision:
    allowed: bool
    reason: str


@dataclass
class SecretGate:
    denied_path_fragments: list[str] = field(
        default_factory=lambda: [
            "credentials",
            "credentials & access",
            "secrets",
            ".ssh",
            ".env",
            "private",
        ]
    )
    denied_security_scopes: set[str] = field(default_factory=lambda: {"secret", "private", "restricted"})
    patterns: list[re.Pattern[str]] = field(default_factory=lambda: SECRET_PATTERNS)

    def check_path(self, relative_path: str) -> GateDecision:
        lowered = relative_path.lower()
        for fragment in self.denied_path_fragments:
            if fragment in lowered:
                return GateDecision(False, f"denied path fragment: {fragment}")
        return GateDecision(True, "path allowed")

    def check_frontmatter(self, frontmatter: dict) -> GateDecision:
        scope = str(frontmatter.get("security_scope", frontmatter.get("scope", "safe"))).lower()
        if scope in self.denied_security_scopes:
            return GateDecision(False, f"denied security_scope: {scope}")
        if frontmatter.get("agent_exposed") is False:
            return GateDecision(False, "agent_exposed is false")
        return GateDecision(True, "frontmatter allowed")

    def check_content(self, text: str) -> GateDecision:
        for pattern in self.patterns:
            if pattern.search(text):
                return GateDecision(False, "secret-like content")
        return GateDecision(True, "content allowed")

    def check(self, path: Path | str, text: str, frontmatter: dict | None = None) -> GateDecision:
        path_decision = self.check_path(str(path))
        if not path_decision.allowed:
            return path_decision
        fm_decision = self.check_frontmatter(frontmatter or {})
        if not fm_decision.allowed:
            return fm_decision
        return self.check_content(text)
