from __future__ import annotations

import pytest

from citevault.indexer import IncrementalIndexer
from citevault.security import SecretGate

from .conftest import DEMO


@pytest.mark.parametrize(
    "path,text,frontmatter",
    [
        ("Credentials & Access/keys.md", "harmless", {}),
        ("note.md", "api_key = " + "sk-" + "testsecretvalue1234567890", {}),
        ("note.md", "password: thisShouldNeverIndex123", {}),
        ("note.md", "postgres://user:pass@host/db", {}),
        ("note.md", "harmless", {"security_scope": "restricted"}),
        ("note.md", "harmless", {"agent_exposed": False}),
    ],
)
def test_blocks(path, text, frontmatter):
    assert not SecretGate().check(path, text, frontmatter).allowed


def test_reason_does_not_repeat_the_secret():
    assert "thisShouldNeverIndex123" not in SecretGate().check("note.md", "password: thisShouldNeverIndex123").reason


def test_demo_secrets_are_in_no_chunk():
    indexed, stats = IncrementalIndexer(DEMO).run()
    assert stats.skipped_files == 2
    assert not any("fake_demo_key" in chunk.text or chunk.path.startswith("Security/") for chunk in indexed.chunks)
