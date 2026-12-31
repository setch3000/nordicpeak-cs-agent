"""Automated ADK evaluation harness using AgentEvaluator.

- Offline CI: validates EvalSet & EvalConfig loading without calling live LLMs.
- Live evaluation: run ``RUN_LIVE_EVAL=1 uv run pytest tests/eval/test_agent_eval.py -v``
  (or ``make eval``) when Gemini / Vertex AI credentials are configured.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet

EVAL_DIR = Path(__file__).resolve().parent
EVALSET_PATH = EVAL_DIR / "cs_golden.evalset.json"
CONFIG_PATH = EVAL_DIR / "test_config.json"


def test_eval_config_discovery_and_schema() -> None:
    """Offline check: AgentEvaluator discovers test_config.json and EvalSet validates."""
    config = AgentEvaluator.find_config_for_test_file(EVALSET_PATH.as_posix())
    assert isinstance(config, EvalConfig)
    assert config.criteria["tool_trajectory_avg_score"] == pytest.approx(0.8)
    assert config.criteria["response_match_score"] == pytest.approx(0.55)

    raw_set = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    eval_set = EvalSet.model_validate(raw_set)
    assert len(eval_set.eval_cases) == 5


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_EVAL", "0") != "1",
    reason="Live LLM evaluation is gated behind RUN_LIVE_EVAL=1 (requires Gemini/Vertex credentials).",
)
async def test_nordicpeak_cs_golden_evalset_live() -> None:
    """Run full end-to-end ADK AgentEvaluator against the golden CS evalset."""
    await AgentEvaluator.evaluate(
        agent_module="cs_agent",
        eval_dataset_file_path_or_dir=EVALSET_PATH.as_posix(),
        num_runs=1,
        print_detailed_results=True,
    )
