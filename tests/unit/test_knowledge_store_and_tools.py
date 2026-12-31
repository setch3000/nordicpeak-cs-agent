"""Unit tests for persistent SQLite FTS5/vector knowledge store and knowledge tools."""

from __future__ import annotations

import json
from pathlib import Path

from google.adk.tools.vertex_ai_search_tool import VertexAiSearchTool

from cs_agent.config import Settings
from cs_agent.storage.knowledge_store import KnowledgeStore, reset_knowledge_store_cache
from cs_agent.tools.knowledge_tools import (
    build_knowledge_tools,
    ingest_knowledge_document,
    search_knowledge_base,
)


def test_seed_knowledge_documents_and_search() -> None:
    res = search_knowledge_base("30 day return window refund cap 500", top_k=3)
    assert res["status"] == "success"
    assert res["match_count"] >= 1
    assert any("Return" in m["title"] or "500" in m["excerpt"] for m in res["matches"])


def test_ingest_markdown_json_text_persists_across_restarts(isolated_env: Path) -> None:
    md_res = ingest_knowledge_document(
        title="Crampon Maintenance Guide",
        content="# Steel Crampon Care\nRinse salt and dry crampons completely after glacier travel to prevent corrosion.",
        doc_format="markdown",
        source_name="crampon_care.md",
        category="product",
    )
    assert md_res["status"] == "success"
    assert md_res["deduplicated"] is False
    assert md_res["chunks_indexed"] >= 1

    # Duplicate content deduplicates cleanly
    dup_res = ingest_knowledge_document(
        title="Crampon Maintenance Guide",
        content="# Steel Crampon Care\nRinse salt and dry crampons completely after glacier travel to prevent corrosion.",
        doc_format="markdown",
    )
    assert dup_res["status"] == "success"
    assert dup_res["deduplicated"] is True
    assert dup_res["document_id"] == md_res["document_id"]

    # JSON ingestion
    json_payload = json.dumps(
        {
            "pro_program": "Certified mountain guides receive a 25% discount on NordicPeak shells.",
            "eligibility": "Valid AMGA or IFMGA certification required.",
        }
    )
    json_res = ingest_knowledge_document(
        title="Mountain Guide Pro Program",
        content=json_payload,
        doc_format="json",
        source_name="pro_program.json",
        category="faq",
    )
    assert json_res["status"] == "success"
    assert json_res["chunks_indexed"] == 2

    # Plain text ingestion
    txt_res = ingest_knowledge_document(
        title="Avalanche Beacon Trade-In",
        content="NordicPeak accepts 5-year-old beacons for a $40 trade-in credit toward new safety kits.",
        doc_format="text",
        source_name="beacon_trade_in.txt",
        category="policy",
    )
    assert txt_res["status"] == "success"

    # Simulate process restart by resetting singleton and reopening SQLite DB
    reset_knowledge_store_cache()
    reopened = KnowledgeStore(db_path=isolated_env / "knowledge.db")
    assert reopened.count_documents() >= 6

    hit = search_knowledge_base("glacier crampons corrosion", top_k=2)
    assert hit["status"] == "success"
    assert hit["matches"][0]["title"] == "Crampon Maintenance Guide"

    guide_hit = search_knowledge_base("AMGA IFMGA mountain guide discount", top_k=2)
    assert guide_hit["status"] == "success"
    assert "Mountain Guide Pro Program" in guide_hit["matches"][0]["title"]


def test_knowledge_tools_guided_errors_and_no_match() -> None:
    bad_json = ingest_knowledge_document(
        title="Broken JSON",
        content="{not valid json!!!}",
        doc_format="json",
    )
    assert bad_json["status"] == "error"
    assert bad_json["error_code"] == "INVALID_JSON_DOCUMENT"
    assert "recovery_hint" in bad_json and len(bad_json["recovery_hint"]) > 10

    bad_query = search_knowledge_base("x")
    assert bad_query["status"] == "error"
    assert bad_query["error_code"] == "INVALID_SEARCH_QUERY"
    assert "recovery_hint" in bad_query

    no_hit = search_knowledge_base("cryptocurrency blockchain mortgage refinancing")
    assert no_hit["status"] == "no_match"
    assert no_hit["match_count"] == 0


def test_build_knowledge_tools_attaches_vertex_ai_search_when_configured() -> None:
    local_only = build_knowledge_tools(Settings(VERTEX_SEARCH_DATASTORE_ID=""))
    assert len(local_only) == 2

    with_vertex = build_knowledge_tools(
        Settings(
            VERTEX_SEARCH_DATASTORE_ID=(
                "projects/demo-proj/locations/global/collections/default_collection/dataStores/np-cs"
            )
        )
    )
    assert len(with_vertex) == 3
    assert isinstance(with_vertex[2], VertexAiSearchTool)
