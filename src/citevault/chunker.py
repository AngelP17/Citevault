from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .config import VaultRules
from .documents import agent_exposed_for, collection_for_doc_type, infer_doc_type, infer_domain
from .schema import Chunk, Document

HEADING_RE = re.compile(r"(?m)^#{1,6}\s+.+$")
TOKEN_RE = re.compile(r"\S+")
CHUNKER_VERSION = "heading-token-v2"


@dataclass
class Chunker:
    max_tokens: int = 420
    overlap_tokens: int = 48
    rules: VaultRules = field(default_factory=VaultRules)

    def fingerprint(self) -> dict[str, object]:
        return {
            "version": CHUNKER_VERSION,
            "max_tokens": self.max_tokens,
            "overlap_tokens": self.overlap_tokens,
            # Moving a folder to another domain has to rebuild the index.
            "domains": {name: sorted(domain.folders) for name, domain in sorted(self.rules.domains.items())},
        }

    def chunk_document(self, doc: Document) -> list[Chunk]:
        doc_type = infer_doc_type(doc.path, doc.frontmatter)
        domain = infer_domain(doc.path, doc.frontmatter, self.rules)
        collection = collection_for_doc_type(doc_type)
        if len(TOKEN_RE.findall(doc.text)) <= self.max_tokens:
            return [self._make_chunk(doc, doc.text.strip(), 0, "atomic", doc_type, domain, collection)]

        sections = self._split_by_heading(doc.text)
        chunks: list[Chunk] = []
        index = 0
        for section in sections:
            for part in self._window(section):
                chunks.append(self._make_chunk(doc, part, index, "section", doc_type, domain, collection))
                index += 1
        return chunks

    def _split_by_heading(self, text: str) -> list[str]:
        matches = list(HEADING_RE.finditer(text))
        if not matches:
            return [text]
        sections: list[str] = []
        preface = text[: matches[0].start()].strip()
        if preface:
            sections.append(preface)
        for idx, match in enumerate(matches):
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            sections.append(text[match.start() : end].strip())
        return [section for section in sections if section]

    def _window(self, text: str) -> list[str]:
        matches = list(TOKEN_RE.finditer(text))
        if len(matches) <= self.max_tokens:
            return [text.strip()]
        parts: list[str] = []
        start_token = 0
        while start_token < len(matches):
            end_token = min(len(matches), start_token + self.max_tokens)
            char_start = matches[start_token].start()
            char_end = matches[end_token - 1].end()
            parts.append(text[char_start:char_end].strip())
            if end_token == len(matches):
                break
            start_token = max(start_token + 1, end_token - self.overlap_tokens)
        return parts

    def _make_chunk(
        self,
        doc: Document,
        text: str,
        index: int,
        chunk_type: str,
        doc_type: str,
        domain: str,
        collection: str,
    ) -> Chunk:
        chunk_hash = hashlib.sha256(f"{doc.path}:{index}:{text}".encode()).hexdigest()[:20]
        security_scope = str(doc.frontmatter.get("security_scope", "safe"))
        metadata = {
            "chunk_id": chunk_hash,
            "doc_id": doc.doc_id,
            "path": doc.path,
            "title": doc.title,
            "domain": domain,
            "collection": collection,
            "collection_role": doc_type,
            "doc_type": doc_type,
            "chunk_type": chunk_type,
            "security_scope": security_scope,
            "agent_exposed": agent_exposed_for(doc_type, doc.frontmatter),
            "breadcrumb": f"[{domain}] {doc.path.replace('/', ' > ')}",
            "links_out": doc.links_out,
            "links_in": [],
            "updated": doc.updated,
            "source_hash": hashlib.sha256(doc.text.encode("utf-8")).hexdigest(),
            "chunker_version": CHUNKER_VERSION,
        }
        return Chunk(chunk_id=chunk_hash, doc_id=doc.doc_id, path=doc.path, title=doc.title, text=text, metadata=metadata)
