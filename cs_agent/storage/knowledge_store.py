"""Persistent SQLite FTS5 + hashed-embedding hybrid knowledge store.

Persists uploaded Markdown, JSON, and plain-text company policy/product
documents across restarts, chunks them by heading/section, indexes them in
SQLite FTS5, and stores unit-normalized hashed token/trigram vectors for hybrid
BM25 + cosine-similarity search with a strict relevance floor.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from cs_agent.config import Settings, get_settings
from cs_agent.schemas import DocumentFormat, KnowledgeChunkMatch

_VECTOR_DIM = 128
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "you",
        "your",
        "our",
        "can",
        "may",
        "will",
        "all",
        "any",
        "how",
        "what",
        "when",
        "where",
        "who",
        "why",
        "about",
        "into",
        "over",
        "under",
        "does",
        "do",
    }
)


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [tok for tok in tokens if len(tok) >= 2 and tok not in _STOPWORDS]


def _embed_text(text: str) -> list[float]:
    """Build a deterministic L2-normalized hashed feature vector (tokens + char trigrams)."""
    vec = [0.0] * _VECTOR_DIM
    tokens = _tokenize(text)
    if not tokens:
        return vec

    features: list[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 4:
            for idx in range(len(tok) - 2):
                features.append(f"3g:{tok[idx : idx + 3]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest[:2], "big") % _VECTOR_DIM
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    return max(0.0, min(1.0, dot))


def _chunk_markdown(content: str) -> list[tuple[str, str]]:
    """Split Markdown into (section_heading, chunk_text) pairs."""
    chunks: list[tuple[str, str]] = []
    current_section = "Overview"
    buffer: list[str] = []

    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            if buffer:
                text = "\n".join(buffer).strip()
                if text:
                    chunks.append((current_section, text))
                buffer = []
            current_section = stripped.lstrip("#").strip() or "Overview"
            buffer.append(stripped)
        else:
            buffer.append(line)

    if buffer:
        text = "\n".join(buffer).strip()
        if text:
            chunks.append((current_section, text))

    return chunks or [("Overview", content.strip())]


def _chunk_json(content: str) -> list[tuple[str, str]]:
    """Parse JSON and convert top-level entries or array items into searchable chunks."""
    parsed = json.loads(content)
    chunks: list[tuple[str, str]] = []
    if isinstance(parsed, dict):
        for key, value in parsed.items():
            serialized = (
                json.dumps(value, indent=2, ensure_ascii=False)
                if isinstance(value, dict | list)
                else str(value)
            )
            chunks.append((str(key), f"{key}: {serialized}"))
    elif isinstance(parsed, list):
        for idx, item in enumerate(parsed, start=1):
            label = (
                str(item.get("title") or item.get("name") or f"Item {idx}")
                if isinstance(item, dict)
                else f"Item {idx}"
            )
            serialized = (
                json.dumps(item, indent=2, ensure_ascii=False)
                if isinstance(item, dict | list)
                else str(item)
            )
            chunks.append((label, serialized))
    else:
        chunks.append(("Document", str(parsed)))
    return chunks or [("Document", content.strip())]


def _chunk_plain_text(content: str) -> list[tuple[str, str]]:
    """Split plain text by blank-line paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
    if not paragraphs:
        return [("Document", content.strip())]
    return [(f"Paragraph {idx}", para) for idx, para in enumerate(paragraphs, start=1)]


def _chunk_document(content: str, doc_format: DocumentFormat) -> list[tuple[str, str]]:
    if doc_format == DocumentFormat.MARKDOWN:
        return _chunk_markdown(content)
    if doc_format == DocumentFormat.JSON:
        return _chunk_json(content)
    return _chunk_plain_text(content)


def _infer_category(filename: str) -> str:
    lower = filename.lower()
    if "return" in lower or "refund" in lower or "policy" in lower:
        return "policy"
    if "warranty" in lower or "shipping" in lower or "faq" in lower:
        return "faq"
    if "catalog" in lower or "product" in lower:
        return "product"
    return "general"


class KnowledgeStore:
    """SQLite-backed persistent knowledge base with FTS5 + cosine hybrid retrieval."""

    def __init__(
        self,
        db_path: str | Path,
        seed_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed_dir = Path(seed_dir) if seed_dir is not None else None
        self._init_schema()
        if self.seed_dir is not None and self.seed_dir.is_dir():
            self.seed_from_directory(self.seed_dir)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path.as_posix())
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    doc_format TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    section TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES knowledge_documents(document_id)
                        ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    document_id UNINDEXED,
                    title,
                    section,
                    chunk_text,
                    category
                );
                """
            )

    def seed_from_directory(self, directory: Path) -> int:
        """Idempotently ingest all .md, .json, and .txt files in ``directory``."""
        ingested = 0
        format_map = {
            ".md": DocumentFormat.MARKDOWN,
            ".json": DocumentFormat.JSON,
            ".txt": DocumentFormat.TEXT,
        }
        for file_path in sorted(directory.iterdir()):
            if not file_path.is_file():
                continue
            doc_format = format_map.get(file_path.suffix.lower())
            if doc_format is None:
                continue
            raw_content = file_path.read_text(encoding="utf-8")
            title = file_path.stem.replace("_", " ").title()
            for line in raw_content.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
            result = self.ingest_document(
                title=title,
                content=raw_content,
                doc_format=doc_format,
                source_name=file_path.name,
                category=_infer_category(file_path.name),
            )
            if not result["deduplicated"]:
                ingested += 1
        return ingested

    def ingest_document(
        self,
        *,
        title: str,
        content: str,
        doc_format: DocumentFormat,
        source_name: str = "uploaded_document",
        category: str = "general",
    ) -> dict[str, Any]:
        """Persist and index a knowledge document; deduplicates identical content."""
        normalized_content = content.strip()
        content_hash = hashlib.sha256(normalized_content.encode("utf-8")).hexdigest()
        doc_id = f"DOC-{content_hash[:12].upper()}"

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT document_id, title, doc_format, category FROM knowledge_documents "
                "WHERE content_sha256 = ?",
                (content_hash,),
            ).fetchone()
            if existing is not None:
                count_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM knowledge_chunks WHERE document_id = ?",
                    (existing["document_id"],),
                ).fetchone()
                return {
                    "document_id": existing["document_id"],
                    "title": existing["title"],
                    "doc_format": DocumentFormat(existing["doc_format"]),
                    "category": existing["category"],
                    "chunks_indexed": int(count_row["cnt"]) if count_row else 1,
                    "deduplicated": True,
                }

            chunks = _chunk_document(normalized_content, doc_format)
            now_iso = datetime.now(tz=UTC).isoformat()
            conn.execute(
                """
                INSERT INTO knowledge_documents
                    (document_id, title, source_name, doc_format, category, content_sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    title,
                    source_name,
                    doc_format.value,
                    category.lower(),
                    content_hash,
                    now_iso,
                ),
            )

            for section, chunk_text in chunks:
                embed_source = f"{title} {section} {chunk_text}"
                embedding_json = json.dumps(_embed_text(embed_source))
                cur = conn.execute(
                    """
                    INSERT INTO knowledge_chunks
                        (document_id, section, chunk_text, embedding_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (doc_id, section, chunk_text, embedding_json),
                )
                chunk_id = cur.lastrowid
                conn.execute(
                    """
                    INSERT INTO knowledge_chunks_fts
                        (chunk_id, document_id, title, section, chunk_text, category)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (chunk_id, doc_id, title, section, chunk_text, category.lower()),
                )

            return {
                "document_id": doc_id,
                "title": title,
                "doc_format": doc_format,
                "category": category.lower(),
                "chunks_indexed": len(chunks),
                "deduplicated": False,
            }

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        category: str | None = None,
        min_relevance: float = 0.12,
    ) -> list[KnowledgeChunkMatch]:
        """Hybrid FTS5 BM25 + cosine similarity search over persisted chunks."""
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        query_vec = _embed_text(query)
        fts_terms = " OR ".join(f'"{tok}"*' for tok in dict.fromkeys(query_tokens[:12]))

        fts_scores: dict[int, float] = {}
        with self._connect() as conn:
            try:
                if category:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, bm25(knowledge_chunks_fts) AS rank
                        FROM knowledge_chunks_fts
                        WHERE knowledge_chunks_fts MATCH ? AND category = ?
                        ORDER BY rank
                        LIMIT 25
                        """,
                        (fts_terms, category.lower()),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, bm25(knowledge_chunks_fts) AS rank
                        FROM knowledge_chunks_fts
                        WHERE knowledge_chunks_fts MATCH ?
                        ORDER BY rank
                        LIMIT 25
                        """,
                        (fts_terms,),
                    ).fetchall()
                for row in rows:
                    # SQLite bm25() returns negative scores (closer to -inf = better)
                    raw_bm25 = abs(float(row["rank"]))
                    fts_scores[int(row["chunk_id"])] = 1.0 - math.exp(-0.35 * (raw_bm25 + 1.0))
            except sqlite3.OperationalError:
                fts_scores = {}

            if category:
                chunk_rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.document_id, c.section, c.chunk_text, c.embedding_json,
                           d.title, d.source_name, d.category
                    FROM knowledge_chunks c
                    JOIN knowledge_documents d ON d.document_id = c.document_id
                    WHERE d.category = ?
                    """,
                    (category.lower(),),
                ).fetchall()
            else:
                chunk_rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.document_id, c.section, c.chunk_text, c.embedding_json,
                           d.title, d.source_name, d.category
                    FROM knowledge_chunks c
                    JOIN knowledge_documents d ON d.document_id = c.document_id
                    """
                ).fetchall()

        query_token_set = set(query_tokens)
        scored: list[tuple[float, sqlite3.Row]] = []
        for row in chunk_rows:
            chunk_id = int(row["chunk_id"])
            chunk_vec = json.loads(row["embedding_json"])
            cosine = _cosine_similarity(query_vec, chunk_vec)
            fts_score = fts_scores.get(chunk_id, 0.0)
            chunk_tokens = set(_tokenize(f"{row['title']} {row['section']} {row['chunk_text']}"))
            overlap = len(query_token_set & chunk_tokens) / max(1, len(query_token_set))
            weighted_fts = fts_score * (0.25 + 0.75 * overlap)

            combined = (0.45 * weighted_fts) + (0.35 * overlap) + (0.20 * cosine)
            if combined >= min_relevance and (fts_score > 0.0 or overlap > 0.0):
                scored.append((round(min(1.0, combined), 4), row))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        matches: list[KnowledgeChunkMatch] = []
        for score, row in scored[:top_k]:
            excerpt = str(row["chunk_text"]).strip()
            if len(excerpt) > 800:
                excerpt = excerpt[:797].rstrip() + "..."
            matches.append(
                KnowledgeChunkMatch(
                    document_id=str(row["document_id"]),
                    title=str(row["title"]),
                    source_name=str(row["source_name"]),
                    category=str(row["category"]),
                    section=str(row["section"]),
                    excerpt=excerpt,
                    relevance_score=score,
                )
            )
        return matches

    def count_documents(self) -> int:
        """Return the number of persisted documents."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM knowledge_documents").fetchone()
            return int(row["cnt"]) if row else 0


@lru_cache(maxsize=1)
def _default_knowledge_store() -> KnowledgeStore:
    cfg = get_settings()
    return KnowledgeStore(
        db_path=cfg.knowledge_db_path,
        seed_dir=cfg.seed_knowledge_dir,
    )


def get_knowledge_store(settings: Settings | None = None) -> KnowledgeStore:
    """Return a cached default KnowledgeStore, or build one for explicit ``settings``."""
    if settings is None:
        return _default_knowledge_store()
    return KnowledgeStore(
        db_path=settings.knowledge_db_path,
        seed_dir=settings.seed_knowledge_dir,
    )


def reset_knowledge_store_cache() -> None:
    """Clear the cached KnowledgeStore singleton (for test isolation)."""
    _default_knowledge_store.cache_clear()
