# NordicPeak Outdoor Gear — Production ADK Multi-Agent Customer Support System

A production-grade, **100% synthetic and external-safe** Python multi-agent Customer Support (CS) system built with the **Google Agent Development Kit (`google-adk`)** for the fictional e-commerce outdoor brand **NordicPeak Outdoor Gear**.

Users can upload/ingest company policy and product documents (Markdown, JSON, or plain text), ask grounded support questions with citations, check order status, request policy-governed refunds or cancellations (with Human-in-the-Loop approvals and hard dollar caps), and escalate complex cases.

---

## Architecture

```text
cs_triage_coordinator (LlmAgent | gemini-2.5-flash | after_agent: async PII-redacted memory)
├── knowledge_research_agent (LlmAgent | gemini-2.5-flash | output_key: knowledge_research_summary)
│   ├── ingest_knowledge_document  ──► SQLite FTS5 + Vector Store (.data/knowledge.db)
│   ├── search_knowledge_base      ──► Hybrid BM25 + Cosine Retrieval
│   └── VertexAiSearchTool         ──► Enabled automatically when VERTEX_SEARCH_DATASTORE_ID is set
└── order_resolution_pipeline (SequentialAgent)
    ├── order_action_agent (LlmAgent | gemini-2.5-pro | output_key: order_resolution_draft)
    │   ├── get_customer_order_status
    │   ├── issue_order_refund       (HITL FunctionTool >= $50; Hard-Blocked > $500)
    │   ├── cancel_customer_order    (HITL FunctionTool: always requires confirmation)
    │   └── create_escalation_ticket (PII-redacted before persistence)
    └── policy_compliance_critic (LlmAgent | gemini-2.5-flash | NO tools | output_schema=ComplianceAuditResult)
```

Top-level `App(name="cs_agent")` registers:
- `EventsCompactionConfig` (`compaction_interval=6`, `overlap_size=2`, `LlmEventSummarizer` on `gemini-2.5-flash`)
- `ContextCacheConfig` (`min_tokens=2048`, `ttl_seconds=1800`, `cache_intervals=10`)
- `ResumabilityConfig(is_resumable=True)` for HITL confirmation pause/resume
- Plugins: `LoggingPlugin`, `ReflectAndRetryToolPlugin`, and `PolicyGuardrailPlugin`

---

## Quickstart (Local Development)

### 1. Prerequisites
- Python `3.11–3.13`
- [`uv`](https://docs.astral.sh/uv/)
- Optional for live LLM calls: a Gemini Developer API key (`GEMINI_API_KEY`) or Vertex AI ADC (`gcloud auth application-default login`)

### 2. Install Dependencies
```bash
make setup
# or: uv sync --group dev
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env with your GEMINI_API_KEY (never commit .env!)
```

### 4. Run Offline Verification (Zero Credentials Required)
```bash
make lint
make test
```

### 5. Launch Interactive ADK Web UI (with Cloud Trace flag)
```bash
make run-web
# Equivalent: uv run adk web --trace_to_cloud .
```

### 6. Run Automated Evaluation Suite
```bash
# Via ADK CLI
make eval
# Equivalent: uv run adk eval cs_agent tests/eval/cs_golden.evalset.json --config_file_path=tests/eval/test_config.json

# Via pytest AgentEvaluator harness (live LLM run)
make eval-live
# Equivalent: RUN_LIVE_EVAL=1 uv run pytest tests/eval/test_agent_eval.py -v
```

---

## Deployment

### Provision Infrastructure with Terraform
```bash
terraform -chdir=infra/terraform init
terraform -chdir=infra/terraform plan -var="project_id=YOUR_PROJECT_ID"
terraform -chdir=infra/terraform apply -var="project_id=YOUR_PROJECT_ID"
```

Populate Secret Manager versions out-of-band (never commit secrets):
```bash
printf '%s' "postgresql+asyncpg://..." | \
  gcloud secrets versions add nordicpeak-cs-agent-session-db-url --data-file=-
```

### Option A: Deploy to Vertex AI Agent Engine
```bash
# Dry-run inspection (zero API calls)
make deploy-agent-engine-dry-run

# Via ADK CLI with Cloud Trace / OTel enabled
adk deploy agent_engine \
  --project="YOUR_PROJECT_ID" \
  --region="us-central1" \
  --display_name="nordicpeak-cs-agent" \
  --trace_to_cloud \
  --otel_to_cloud \
  cs_agent

# Via Python SDK script (sets enable_tracing=True + OTel telemetry env vars)
uv run python deploy/deploy_agent_engine.py \
  --project="YOUR_PROJECT_ID" \
  --location="us-central1" \
  --staging-bucket="gs://YOUR_PROJECT_ID-nordicpeak-cs-agent-ae-staging-prod"
```

### Option B: Deploy to Cloud Run (via `gcloud` or `google-agents-cli`)
```bash
gcloud builds submit --tag "us-central1-docker.pkg.dev/YOUR_PROJECT_ID/nordicpeak-cs-agent/cs-agent:latest"

make deploy-cloud-run PROJECT_ID=YOUR_PROJECT_ID
```

If using `google-agents-cli`:
```bash
agents-cli deploy --target cloud_run --project YOUR_PROJECT_ID --region us-central1
```

---

## All 19 Production AgentOps Criteria Matrix

| # | Category | Criterion | Implementation & Wiring Location |
|---|---|---|---|
| 1 | Tool Design | Comprehensive Tool Docstrings | [knowledge_tools.py](cs_agent/tools/knowledge_tools.py), [order_tools.py](cs_agent/tools/order_tools.py) |
| 2 | Tool Design | Descriptive `verb_object` Naming | `ingest_knowledge_document`, `search_knowledge_base`, `get_customer_order_status`, `issue_order_refund`, `cancel_customer_order`, `create_escalation_ticket` |
| 3 | Tool Design | Explicit Pydantic v2 Schemas & `output_schema` | [schemas.py](cs_agent/schemas.py) + `policy_compliance_critic` (`output_schema=ComplianceAuditResult`) in [agent.py](cs_agent/agent.py) |
| 4 | Tool Design | Guided Error Handling + `on_tool_error_callback` | `ToolErrorResponse` with `recovery_hint` in all tools + `ReflectAndRetryToolPlugin` + `PolicyGuardrailPlugin.on_tool_error_callback` |
| 5 | Context & Memory | Robust System Constitution Instructions | [prompts.py](cs_agent/prompts.py) with role, refusal boundaries, tool policy, format, `{customer_tier?}` |
| 6 | Context & Memory | History Compaction & Context Caching | `EventsCompactionConfig` + `ContextCacheConfig` on `App` + `output_key` / `include_contents="none"` handoff in [agent.py](cs_agent/agent.py) |
| 7 | Context & Memory | Persistent Session & Knowledge Storage | `DatabaseSessionService` / `VertexAiSessionService` in [runtime.py](cs_agent/runtime.py); SQLite FTS5 + vectors in [knowledge_store.py](cs_agent/storage/knowledge_store.py) + optional `VertexAiSearchTool` |
| 8 | Context & Memory | Async PII-Redacted Memory Consolidation | `after_agent_callback=schedule_memory_consolidation_callback` (`asyncio.create_task`) in [runtime.py](cs_agent/runtime.py) & [agent.py](cs_agent/agent.py) |
| 9 | Orchestration | Multi-Agent Hierarchy | `cs_triage_coordinator` -> `knowledge_research_agent` + `order_resolution_pipeline` (`SequentialAgent`: `order_action_agent` -> `policy_compliance_critic`) |
| 10 | Orchestration | Strategic Model Routing | `FAST_MODEL` (`gemini-2.5-flash`) & `REASONING_MODEL` (`gemini-2.5-pro`) centralized in [config.py](cs_agent/config.py) & wired in [agent.py](cs_agent/agent.py) |
| 11 | Orchestration | Guardrails, Policy Plugins & Model Armor | `PolicyGuardrailPlugin(BasePlugin)` + deduplicated agent callbacks in [guardrail_plugin.py](cs_agent/plugins/guardrail_plugin.py) + Gemini `safety_settings` in [agent.py](cs_agent/agent.py) |
| 12 | Orchestration | Human-in-the-Loop (HITL) Confirmation | `FunctionTool(..., require_confirmation=requires_refund_approval)` (>= $50) & `require_confirmation=True` (cancellations) + `tool_context.request_confirmation` + `ResumabilityConfig(is_resumable=True)` |
| 13 | Observability | Structured JSON Logging (Zero `print()`) | [logging_config.py](cs_agent/observability/logging_config.py) + `LoggingPlugin` on `App` |
| 14 | Observability | Intent vs. Outcome Capture | `event="tool_intent"` (`before_tool_callback`) paired with `event="tool_outcome"` & `latency_ms` (`after_tool_callback`) in [guardrail_plugin.py](cs_agent/plugins/guardrail_plugin.py) |
| 15 | Observability | Distributed Tracing (OpenTelemetry) | [tracing.py](cs_agent/observability/tracing.py) (`CloudTraceSpanExporter` + custom tool spans) + `enable_tracing=True` in [deploy_agent_engine.py](deploy/deploy_agent_engine.py) |
| 16 | Observability | PII Redaction (Cloud DLP + Regex) | [pii_redactor.py](cs_agent/security/pii_redactor.py) wired into logging filter, tool telemetry callbacks, escalation tickets, and async memory consolidation |
| 17 | Infra & CI/CD | Automated Eval Suite & Unit Tests | [cs_golden.evalset.json](tests/eval/cs_golden.evalset.json), [test_config.json](tests/eval/test_config.json), [test_agent_eval.py](tests/eval/test_agent_eval.py), and [tests/unit/](tests/unit/) |
| 18 | Infra & CI/CD | Terraform IaC & GitHub Actions CI | [infra/terraform/](infra/terraform/), [.github/workflows/ci.yml](.github/workflows/ci.yml), [Dockerfile](Dockerfile), [Makefile](Makefile) |
| 19 | Infra & CI/CD | Secure Secret Management | [secrets.py](cs_agent/security/secrets.py) (`SecretManagerServiceClient` + env fallback), Terraform Secret Manager refs, `.env.example`, strict `.gitignore` |

---

## External-Safety Guarantees
- 100% synthetic company (**NordicPeak Outdoor Gear**), synthetic products, and synthetic orders (`NP-2026-1001`–`NP-2026-1008`).
- Zero committed `.env` files, zero hardcoded API keys or credentials, zero real customer PII.
- Uses public Gemini model IDs only (`gemini-2.5-flash`, `gemini-2.5-pro`).
- Lazy GCP client initialization guarantees credential-free imports and offline CI/pytest runs.
