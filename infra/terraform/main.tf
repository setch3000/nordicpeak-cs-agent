terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "discoveryengine.googleapis.com",
    "dlp.googleapis.com",
    "iam.googleapis.com",
    "logging.googleapis.com",
    "modelarmor.googleapis.com",
    "monitoring.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "sqladmin.googleapis.com",
    "storage.googleapis.com",
  ])

  common_labels = {
    app         = "nordicpeak-cs-agent"
    environment = var.environment
    managed_by  = "terraform"
  }
}

# 1. Enable required Google Cloud APIs
resource "google_project_service" "required_apis" {
  for_each = local.required_apis

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# 2. GCS bucket for uploaded company policy & product knowledge documents
resource "google_storage_bucket" "knowledge_bucket" {
  name                        = "${var.project_id}-${var.service_name}-knowledge-${var.environment}"
  project                     = var.project_id
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.common_labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      num_newer_versions = 5
    }
    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.required_apis]
}

# 3. GCS staging bucket for Vertex AI Agent Engine deployments
resource "google_storage_bucket" "agent_engine_staging" {
  name                        = "${var.project_id}-${var.service_name}-ae-staging-${var.environment}"
  project                     = var.project_id
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.common_labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.required_apis]
}

# 4. Artifact Registry Docker repository for Cloud Run container images
resource "google_artifact_registry_repository" "cs_agent_repo" {
  project       = var.project_id
  location      = var.region
  repository_id = var.service_name
  description   = "Container images for NordicPeak Outdoor Gear CS Agent."
  format        = "DOCKER"
  labels        = local.common_labels

  depends_on = [google_project_service.required_apis]
}

# 5. Secret Manager secret containers (populate versions out-of-band; never commit secret values)
resource "google_secret_manager_secret" "gemini_api_key" {
  project   = var.project_id
  secret_id = "${var.service_name}-gemini-api-key"
  labels    = local.common_labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.required_apis]
}

resource "google_secret_manager_secret" "session_db_url" {
  project   = var.project_id
  secret_id = "${var.service_name}-session-db-url"
  labels    = local.common_labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.required_apis]
}

# 6. Cloud SQL PostgreSQL instance for persistent ADK DatabaseSessionService
resource "google_sql_database_instance" "session_store" {
  project             = var.project_id
  name                = "${var.service_name}-sessions-${var.environment}"
  region              = var.region
  database_version    = "POSTGRES_16"
  deletion_protection = var.deletion_protection

  settings {
    tier              = var.cloud_sql_tier
    availability_type = var.environment == "prod" ? "REGIONAL" : "ZONAL"
    user_labels       = local.common_labels

    database_flags {
      name  = "cloudsql.iam_authentication"
      value = "on"
    }

    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = var.environment == "prod"
    }

    ip_configuration {
      ipv4_enabled = true
      ssl_mode     = "ENCRYPTED_ONLY"
    }
  }

  depends_on = [google_project_service.required_apis]
}

resource "google_sql_database" "cs_sessions" {
  project  = var.project_id
  name     = "cs_sessions"
  instance = google_sql_database_instance.session_store.name
}

# IAM-authenticated database user (zero hardcoded DB passwords in Terraform state)
resource "google_sql_user" "cs_agent_iam_user" {
  project  = var.project_id
  name     = trimsuffix(google_service_account.cs_agent_runtime.email, ".gserviceaccount.com")
  instance = google_sql_database_instance.session_store.name
  type     = "CLOUD_IAM_SERVICE_ACCOUNT"
}

# 7. Cloud Run v2 Service hosting the FastAPI ADK server
resource "google_cloud_run_v2_service" "cs_agent" {
  project  = var.project_id
  name     = "${var.service_name}-${var.environment}"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"
  labels   = local.common_labels

  template {
    service_account = google_service_account.cs_agent_runtime.email
    timeout         = "300s"

    scaling {
      min_instance_count = var.environment == "prod" ? 1 : 0
      max_instance_count = 10
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.session_store.connection_name]
      }
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      env {
        name  = "ENVIRONMENT"
        value = var.environment
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "TRUE"
      }
      env {
        name  = "FAST_MODEL"
        value = var.fast_model
      }
      env {
        name  = "REASONING_MODEL"
        value = var.reasoning_model
      }
      env {
        name  = "ENABLE_CLOUD_LOGGING"
        value = "true"
      }
      env {
        name  = "ENABLE_CLOUD_TRACE"
        value = "true"
      }
      env {
        name  = "USE_CLOUD_DLP"
        value = "true"
      }
      env {
        name  = "USE_SECRET_MANAGER"
        value = "true"
      }
      env {
        name  = "ENABLE_ADK_WEB_UI"
        value = "false"
      }
      env {
        name  = "VERTEX_SEARCH_DATASTORE_ID"
        value = var.vertex_search_datastore_id
      }
      env {
        name  = "MODEL_ARMOR_TEMPLATE"
        value = var.model_armor_template
      }
      env {
        name = "SESSION_DB_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.session_db_url.secret_id
            version = "latest"
          }
        }
      }

      liveness_probe {
        http_get {
          path = "/healthz"
        }
      }
    }
  }

  depends_on = [
    google_project_service.required_apis,
    google_secret_manager_secret_iam_member.session_db_url_accessor,
    google_sql_user.cs_agent_iam_user,
  ]
}
