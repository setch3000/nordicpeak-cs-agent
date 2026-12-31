"""Offline validation of eval datasets, deploy dry-run, and external-safety hygiene."""

from __future__ import annotations

import json
import re
from pathlib import Path

from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet

from cs_agent.config import REPO_ROOT
from deploy.deploy_agent_engine import deploy

_FORBIDDEN_PATTERNS = (
    ("hardcoded_google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("hardcoded_openai_key", re.compile(r"\bsk-[0-9A-Za-z]{20,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("internal_corp_url", re.compile(r"\.corp\.google\.com|\.goog\b")),
)


def test_evalset_and_config_parse_strictly() -> None:
    evalset_path = REPO_ROOT / "tests" / "eval" / "cs_golden.evalset.json"
    config_path = REPO_ROOT / "tests" / "eval" / "test_config.json"

    eval_set = EvalSet.model_validate(json.loads(evalset_path.read_text(encoding="utf-8")))
    eval_cfg = EvalConfig.model_validate(json.loads(config_path.read_text(encoding="utf-8")))

    ids = {case.eval_id for case in eval_set.eval_cases}
    assert ids == {
        "knowledge_faq_return_policy",
        "valid_low_value_refund",
        "high_value_refund_hitl_gate",
        "policy_violating_refund_refusal",
        "pii_redaction_and_safe_handling",
    }
    assert eval_cfg.criteria["tool_trajectory_avg_score"] >= 0.8
    assert eval_cfg.criteria["response_match_score"] >= 0.5


def test_deploy_agent_engine_dry_run_enables_tracing() -> None:
    plan = deploy(
        project="nordicpeak-demo",
        location="us-central1",
        staging_bucket="gs://nordicpeak-demo-staging",
        display_name="nordicpeak-cs-agent",
        dry_run=True,
    )
    assert plan["enable_tracing"] is True
    assert plan["env_vars"]["GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY"] == "true"
    assert plan["env_vars"]["FAST_MODEL"] == "gemini-2.5-flash"
    assert plan["env_vars"]["REASONING_MODEL"] == "gemini-2.5-pro"


def test_repository_external_safety_hygiene() -> None:
    # No committed .env file
    assert not (REPO_ROOT / ".env").exists()
    assert (REPO_ROOT / ".env.example").exists()

    scan_dirs = [
        REPO_ROOT / "cs_agent",
        REPO_ROOT / "data",
        REPO_ROOT / "deploy",
        REPO_ROOT / "infra",
        REPO_ROOT / "tests",
        REPO_ROOT / ".github",
    ]
    top_files = [
        REPO_ROOT / ".env.example",
        REPO_ROOT / "Dockerfile",
        REPO_ROOT / "Makefile",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "README.md",
    ]

    files_to_scan: list[Path] = list(top_files)
    for directory in scan_dirs:
        if directory.is_dir():
            files_to_scan.extend(p for p in directory.rglob("*") if p.is_file())

    violations: list[str] = []
    for path in files_to_scan:
        if path.suffix in {".pyc", ".db", ".sqlite", ".sqlite3"} or "__pycache__" in path.parts:
            continue
        if path.name == "test_eval_assets_valid.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, regex in _FORBIDDEN_PATTERNS:
            if regex.search(text):
                violations.append(f"{label} in {path.relative_to(REPO_ROOT)}")

    assert violations == [], f"External-safety hygiene violations found: {violations}"
