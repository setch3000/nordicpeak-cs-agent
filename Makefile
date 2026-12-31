.PHONY: setup lint test eval eval-live run-web run-server deploy-agent-engine deploy-agent-engine-dry-run deploy-cloud-run tf-validate clean

PROJECT_ID ?= $(GOOGLE_CLOUD_PROJECT)
REGION ?= us-central1
STAGING_BUCKET ?= gs://$(PROJECT_ID)-nordicpeak-cs-agent-ae-staging-prod
SERVICE_NAME ?= nordicpeak-cs-agent-prod
IMAGE_URI ?= $(REGION)-docker.pkg.dev/$(PROJECT_ID)/nordicpeak-cs-agent/cs-agent:latest

setup:
	uv sync --group dev

lint:
	uv run ruff check .

test:
	uv run pytest tests/unit -v

eval:
	uv run adk eval cs_agent tests/eval/cs_golden.evalset.json --config_file_path=tests/eval/test_config.json

eval-live:
	RUN_LIVE_EVAL=1 uv run pytest tests/eval/test_agent_eval.py -v

run-web:
	uv run adk web --trace_to_cloud .

run-server:
	uv run uvicorn cs_agent.server:fastapi_app --host 0.0.0.0 --port 8080 --reload

deploy-agent-engine-dry-run:
	uv run python deploy/deploy_agent_engine.py --dry-run

deploy-agent-engine:
	uv run adk deploy agent_engine \
		--project="$(PROJECT_ID)" \
		--region="$(REGION)" \
		--display_name="nordicpeak-cs-agent" \
		--trace_to_cloud \
		--otel_to_cloud \
		cs_agent

deploy-agent-engine-sdk:
	uv run python deploy/deploy_agent_engine.py \
		--project="$(PROJECT_ID)" \
		--location="$(REGION)" \
		--staging-bucket="$(STAGING_BUCKET)"

deploy-cloud-run:
	gcloud run deploy "$(SERVICE_NAME)" \
		--project="$(PROJECT_ID)" \
		--region="$(REGION)" \
		--image="$(IMAGE_URI)" \
		--service-account="nordicpeak-cs-agent-sa@$(PROJECT_ID).iam.gserviceaccount.com" \
		--set-env-vars="GOOGLE_CLOUD_PROJECT=$(PROJECT_ID),GOOGLE_CLOUD_LOCATION=$(REGION),GOOGLE_GENAI_USE_VERTEXAI=TRUE,FAST_MODEL=gemini-2.5-flash,REASONING_MODEL=gemini-2.5-pro,ENABLE_CLOUD_LOGGING=true,ENABLE_CLOUD_TRACE=true,USE_CLOUD_DLP=true,USE_SECRET_MANAGER=true" \
		--set-secrets="SESSION_DB_URL=nordicpeak-cs-agent-session-db-url:latest" \
		--allow-unauthenticated=false

tf-validate:
	terraform fmt -check -recursive infra/terraform
	terraform -chdir=infra/terraform init -backend=false
	terraform -chdir=infra/terraform validate

clean:
	rm -rf .pytest_cache .ruff_cache .data
