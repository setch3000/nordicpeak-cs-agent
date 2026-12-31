"""Knowledge ingestion and search tools backed by persistent SQLite FTS5 + vectors.

Optionally augments local retrieval with ADK's ``VertexAiSearchTool`` when
``VERTEX_SEARCH_DATASTORE_ID`` is configured in the environment.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Literal

from google.adk.tools.tool_context import ToolContext
from google.adk.tools.vertex_ai_search_tool import VertexAiSearchTool
from pydantic import ValidationError

from cs_agent.config import Settings, get_settings
from cs_agent.observability.tracing import trace_span
from cs_agent.schemas import (
    DocumentFormat,
    IngestKnowledgeDocumentInput,
    IngestKnowledgeDocumentResult,
    SearchKnowledgeBaseInput,
    SearchKnowledgeBaseResult,
    ToolErrorResponse,
)
from cs_agent.storage.knowledge_store import get_knowledge_store


def ingest_knowledge_document(
    title: str,
    content: str,
    doc_format: Literal["markdown", "json", "text"] = "markdown",
    source_name: str = "uploaded_document",
    category: str = "general",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Ingests and persistently indexes a company policy or product document.

    Use this tool whenever a user uploads or supplies a new NordicPeak Outdoor
    Gear policy document, FAQ, or product guide in Markdown, JSON, or plain text
    so future customer questions can retrieve and cite it.

    Args:
        title: Human-readable title for the document (2 to 200 characters).
        content: Full textual content of the document (at least 10 characters;
            must be valid JSON when ``doc_format`` is ``"json"``).
        doc_format: Document format; one of ``"markdown"``, ``"json"``, or
            ``"text"``. Defaults to ``"markdown"``.
        source_name: Original filename or source label (e.g., ``"winter_policy.md"``).
        category: High-level knowledge category (e.g., ``"policy"``, ``"faq"``,
            ``"product"``, or ``"general"``).

    Returns:
        A JSON-serializable dict matching ``IngestKnowledgeDocumentResult`` on
        success:
        ``{"status": "success", "document_id": str, "title": str, "doc_format": str,
        "category": str, "chunks_indexed": int, "deduplicated": bool}``.
        On validation or storage errors, returns a guided ``ToolErrorResponse`` dict:
        ``{"status": "error", "error_code": str, "error_message": str,
        "recovery_hint": str}``.
    """
    with trace_span(
        "nordicpeak.tool.ingest_knowledge_document",
        attributes={"doc.format": doc_format, "doc.category": category},
    ) as span:
        try:
            validated = IngestKnowledgeDocumentInput(
                title=title,
                content=content,
                doc_format=DocumentFormat(doc_format),
                source_name=source_name,
                category=category,
            )
            store = get_knowledge_store()
            stored = store.ingest_document(
                title=validated.title,
                content=validated.content,
                doc_format=validated.doc_format,
                source_name=validated.source_name,
                category=validated.category,
            )
            result = IngestKnowledgeDocumentResult(
                document_id=stored["document_id"],
                title=stored["title"],
                doc_format=stored["doc_format"],
                category=stored["category"],
                chunks_indexed=stored["chunks_indexed"],
                deduplicated=stored["deduplicated"],
            )
            span.set_attribute("doc.id", result.document_id)
            span.set_attribute("doc.chunks_indexed", result.chunks_indexed)
            if tool_context is not None:
                tool_context.state["last_ingested_document_id"] = result.document_id
            return result.model_dump(mode="json")
        except json.JSONDecodeError as exc:
            return ToolErrorResponse(
                error_code="INVALID_JSON_DOCUMENT",
                error_message=f"Uploaded JSON content failed to parse: {exc.msg}.",
                recovery_hint=(
                    "Ask the user to supply valid JSON syntax or re-submit the "
                    "document with doc_format='text' or doc_format='markdown'."
                ),
            ).model_dump(mode="json")
        except (ValidationError, ValueError) as exc:
            return ToolErrorResponse(
                error_code="INVALID_DOCUMENT_INPUT",
                error_message=f"Document validation failed: {exc}",
                recovery_hint=(
                    "Ensure title is 2-200 chars, content is at least 10 chars, "
                    "and doc_format is one of 'markdown', 'json', or 'text'."
                ),
            ).model_dump(mode="json")
        except sqlite3.Error as exc:
            return ToolErrorResponse(
                error_code="KNOWLEDGE_STORE_WRITE_FAILED",
                error_message=f"Failed to persist knowledge document: {exc}",
                recovery_hint=(
                    "Inform the user that the knowledge base is temporarily "
                    "unavailable and suggest retrying shortly."
                ),
            ).model_dump(mode="json")


def search_knowledge_base(
    query: str,
    top_k: int = 3,
    category: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Searches the persistent NordicPeak knowledge base for policies, FAQs, and products.

    Use this tool before answering any customer question about return windows,
    refund tiers, warranties, shipping times, Alpine Club perks, product specs,
    or care instructions.

    Args:
        query: Natural-language search query describing the customer's question
            (2 to 500 characters).
        top_k: Maximum number of top-ranked passages to return (1 to 10; default 3).
        category: Optional category filter such as ``"policy"``, ``"faq"``,
            ``"product"``, or ``"general"``. Omit to search across all categories.

    Returns:
        A JSON-serializable dict matching ``SearchKnowledgeBaseResult``:
        ``{"status": "success" | "no_match", "query": str, "match_count": int,
        "matches": [{"document_id", "title", "source_name", "category", "section",
        "excerpt", "relevance_score"}], "guidance": str}``.
        On invalid input or store error, returns ``ToolErrorResponse`` with
        ``status="error"``, ``error_code``, ``error_message``, and ``recovery_hint``.
    """
    with trace_span(
        "nordicpeak.tool.search_knowledge_base",
        attributes={"search.top_k": top_k, "search.category": category or "all"},
    ) as span:
        try:
            validated = SearchKnowledgeBaseInput(
                query=query,
                top_k=top_k,
                category=category,
            )
            store = get_knowledge_store()
            matches = store.search(
                validated.query,
                top_k=validated.top_k,
                category=validated.category,
            )
            span.set_attribute("search.match_count", len(matches))

            if tool_context is not None:
                tool_context.state["last_knowledge_query"] = validated.query

            if not matches:
                return SearchKnowledgeBaseResult(
                    status="no_match",
                    query=validated.query,
                    match_count=0,
                    matches=[],
                    guidance=(
                        "No relevant passages met the relevance threshold. Do NOT "
                        "fabricate policy details; retry with broader keywords or "
                        "inform the customer that the topic is not covered."
                    ),
                ).model_dump(mode="json")

            return SearchKnowledgeBaseResult(
                status="success",
                query=validated.query,
                match_count=len(matches),
                matches=matches,
                guidance=(
                    "Ground your response strictly in the returned excerpts and "
                    "cite the document title and section."
                ),
            ).model_dump(mode="json")
        except (ValidationError, ValueError) as exc:
            return ToolErrorResponse(
                error_code="INVALID_SEARCH_QUERY",
                error_message=f"Search parameters failed validation: {exc}",
                recovery_hint=(
                    "Provide a non-empty search query (at least 2 characters) "
                    "and set top_k between 1 and 10."
                ),
            ).model_dump(mode="json")
        except sqlite3.Error as exc:
            return ToolErrorResponse(
                error_code="KNOWLEDGE_STORE_READ_FAILED",
                error_message=f"Knowledge store query failed: {exc}",
                recovery_hint=(
                    "Apologize for the temporary knowledge lookup issue and offer "
                    "to escalate the question to a NordicPeak support specialist."
                ),
            ).model_dump(mode="json")


def build_knowledge_tools(settings: Settings | None = None) -> list[Any]:
    """Assemble knowledge tools, attaching VertexAiSearchTool when configured."""
    cfg = settings or get_settings()
    tools: list[Any] = [ingest_knowledge_document, search_knowledge_base]
    if cfg.vertex_search_datastore_id:
        tools.append(
            VertexAiSearchTool(
                data_store_id=cfg.vertex_search_datastore_id,
                bypass_multi_tools_limit=True,
            )
        )
    return tools
