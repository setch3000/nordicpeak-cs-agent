variable "project_id" {
  description = "Google Cloud project ID for deploying NordicPeak Outdoor Gear CS Agent."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Cloud Run, Cloud SQL, Artifact Registry, and Agent Engine."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Deployment environment label (dev, staging, prod)."
  type        = string
  default     = "prod"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}

variable "service_name" {
  description = "Base name for Cloud Run service, service account, and related resources."
  type        = string
  default     = "nordicpeak-cs-agent"
}

variable "container_image" {
  description = "Container image URI in Artifact Registry for the Cloud Run service."
  type        = string
  default     = "us-central1-docker.pkg.dev/PROJECT_ID/nordicpeak-cs-agent/cs-agent:latest"
}

variable "fast_model" {
  description = "Public Gemini model ID for fast triage, knowledge lookup, and compliance auditing."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "reasoning_model" {
  description = "Public Gemini model ID for complex order and refund resolution."
  type        = string
  default     = "gemini-2.5-pro"
}

variable "cloud_sql_tier" {
  description = "Cloud SQL PostgreSQL machine tier for persistent ADK sessions."
  type        = string
  default     = "db-f1-micro"
}

variable "vertex_search_datastore_id" {
  description = "Optional Vertex AI Search data store resource path."
  type        = string
  default     = ""
}

variable "model_armor_template" {
  description = "Optional Google Cloud Model Armor template resource name."
  type        = string
  default     = ""
}

variable "deletion_protection" {
  description = "Protect Cloud SQL instance from accidental destruction."
  type        = bool
  default     = true
}
