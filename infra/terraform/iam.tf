# Dedicated least-privilege runtime service account and scoped IAM bindings.

resource "google_service_account" "cs_agent_runtime" {
  project      = var.project_id
  account_id   = "${var.service_name}-sa"
  display_name = "NordicPeak CS Agent Runtime (${var.environment})"
  description  = "Least-privilege runtime identity for NordicPeak Outdoor Gear ADK multi-agent CS service."

  depends_on = [google_project_service.required_apis]
}

locals {
  runtime_project_roles = toset([
    "roles/aiplatform.user",
    "roles/cloudsql.client",
    "roles/cloudsql.instanceUser",
    "roles/logging.logWriter",
    "roles/cloudtrace.agent",
    "roles/monitoring.metricWriter",
    "roles/dlp.user",
    "roles/discoveryengine.viewer",
    "roles/modelarmor.user",
  ])
}

resource "google_project_iam_member" "runtime_project_roles" {
  for_each = local.runtime_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.cs_agent_runtime.email}"

  depends_on = [google_project_service.required_apis]
}

# Bucket-scoped access ONLY to the knowledge base and Agent Engine staging buckets
resource "google_storage_bucket_iam_member" "knowledge_bucket_access" {
  bucket = google_storage_bucket.knowledge_bucket.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.cs_agent_runtime.email}"
}

resource "google_storage_bucket_iam_member" "staging_bucket_access" {
  bucket = google_storage_bucket.agent_engine_staging.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.cs_agent_runtime.email}"
}

# Secret-scoped accessor bindings (never project-wide secretAccessor)
resource "google_secret_manager_secret_iam_member" "gemini_api_key_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.gemini_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.cs_agent_runtime.email}"
}

resource "google_secret_manager_secret_iam_member" "session_db_url_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.session_db_url.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.cs_agent_runtime.email}"
}
