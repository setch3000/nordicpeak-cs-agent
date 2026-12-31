output "cloud_run_service_url" {
  description = "HTTPS endpoint of the deployed NordicPeak CS Agent Cloud Run service."
  value       = google_cloud_run_v2_service.cs_agent.uri
}

output "runtime_service_account_email" {
  description = "Dedicated least-privilege service account email for runtime execution."
  value       = google_service_account.cs_agent_runtime.email
}

output "knowledge_bucket_name" {
  description = "GCS bucket storing uploaded company policy and product knowledge documents."
  value       = google_storage_bucket.knowledge_bucket.name
}

output "agent_engine_staging_bucket_uri" {
  description = "GCS URI for Vertex AI Agent Engine deployment staging."
  value       = "gs://${google_storage_bucket.agent_engine_staging.name}"
}

output "artifact_registry_repository" {
  description = "Artifact Registry Docker repository URL."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.cs_agent_repo.repository_id}"
}

output "cloud_sql_connection_name" {
  description = "Cloud SQL Postgres instance connection name for ADK DatabaseSessionService."
  value       = google_sql_database_instance.session_store.connection_name
}

output "secret_ids" {
  description = "Secret Manager secret IDs provisioned for runtime injection."
  value = {
    gemini_api_key = google_secret_manager_secret.gemini_api_key.secret_id
    session_db_url = google_secret_manager_secret.session_db_url.secret_id
  }
}
