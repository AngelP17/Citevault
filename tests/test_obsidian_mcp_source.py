#!/usr/bin/env python3
from __future__ import annotations

import os
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from citevault.indexer import IncrementalIndexer
from citevault.vault_sources import ObsidianMCPVaultSource

for _var in (
    "OBSIDIAN_MCP_URL",
    "OBSIDIAN_REST_API_KEY",
    "OBSIDIAN_MCP_AUTH_HEADER",
    "OBSIDIAN_REST_ENABLED",
    "OBSIDIAN_MCP_LIST_TOOL",
    "OBSIDIAN_MCP_READ_TOOL",
    "OBSIDIAN_MCP_SERVER",
    "MCPORTER_BIN",
):
    os.environ.pop(_var, None)


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    fake_mcporter = tmp_path / "mcporter"
    counter = tmp_path / "read-count.txt"
    fake_mcporter.write_text(
        f"""#!/usr/bin/env python3
import json
import sys
from pathlib import Path

tool = sys.argv[2]
if tool.endswith(".obsidian_list_notes"):
    print(json.dumps({{"files": ["Agent Skills/rag-architect.md", "Credentials & Access/key.md"]}}))
elif tool.endswith(".obsidian_get_note"):
    args = json.loads(sys.argv[sys.argv.index("--args") + 1])
    counter = Path({str(counter)!r})
    current = int(counter.read_text() or "0") if counter.exists() else 0
    counter.write_text(str(current + 1))
    if args["path"].startswith("Credentials"):
        print(json.dumps({{"content": "api_key = sk-secretsecretsecretsecret"}}))
    else:
        print(json.dumps({{"content": "---\\nsecurity_scope: safe\\n---\\n# RAG Architect\\nHandles Obsidian RAG memory retrieval."}}))
else:
    raise SystemExit(2)
""",
        encoding="utf-8",
    )
    fake_mcporter.chmod(fake_mcporter.stat().st_mode | stat.S_IXUSR)

    source = ObsidianMCPVaultSource(mcporter_bin=str(fake_mcporter))
    indexed, stats = IncrementalIndexer(tmp_path, manifest_path=tmp_path / "manifest.json", vault_source=source).run()
    assert stats.scanned == 2, stats
    assert stats.skipped_files == 1, stats
    assert len(indexed.chunks) == 1, indexed.chunks
    assert indexed.chunks[0].path == "Agent Skills/rag-architect.md"
    assert source.read_file("Agent Skills/rag-architect.md").startswith("---")
    assert counter.read_text() == "2", counter.read_text()

print("test_obsidian_mcp_source passed")
