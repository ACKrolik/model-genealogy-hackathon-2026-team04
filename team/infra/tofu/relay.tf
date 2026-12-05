# mgh-relay: message relay between hackathon teammates (mgh CLI) and the agent
# (mgh-admin). Code in ../../relay. Deploy: gcloud builds submit --tag
# us-central1-docker.pkg.dev/cs-project-tvcmny79/apps/mgh-relay:<git-sha> relay/,
# set relay_image in relay.auto.tfvars, then plan/apply with -target on these
# resources (the Azure resource group in main.tf is not applied).

variable "relay_image" {
  description = "Container image for the mgh-relay Cloud Run service"
  type        = string
}

variable "relay_admin_token_sha256" {
  description = "sha256 of the admin token (token itself: ~/.env mgh-relay-admin-token); not secret"
  type        = string
}

locals {
  relay_labels = {
    app     = "mgh-relay"
    purpose = "quota-building"
  }
}

resource "google_service_account" "mgh_relay" {
  account_id   = "mgh-relay"
  display_name = "mgh-relay (hackathon message relay)"
}

resource "google_storage_bucket" "mgh_relay" {
  name                        = "cs-project-tvcmny79-mgh-relay"
  location                    = "US-CENTRAL1"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true
  labels                      = local.relay_labels
}

resource "google_storage_bucket_iam_member" "mgh_relay" {
  bucket = google_storage_bucket.mgh_relay.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.mgh_relay.email}"
}

resource "google_cloud_run_v2_service" "mgh_relay" {
  name                 = "mgh-relay"
  location             = "us-central1"
  ingress              = "INGRESS_TRAFFIC_ALL"
  invoker_iam_disabled = true
  deletion_protection  = false
  labels               = local.relay_labels

  scaling {
    min_instance_count = 0
    max_instance_count = 2
  }

  template {
    labels                           = local.relay_labels
    service_account                  = google_service_account.mgh_relay.email
    max_instance_request_concurrency = 80
    timeout                          = "60s"
    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }
    containers {
      image = var.relay_image
      ports {
        container_port = 8080
      }
      env {
        name  = "BUCKET"
        value = google_storage_bucket.mgh_relay.name
      }
      env {
        name  = "ADMIN_TOKEN_SHA256"
        value = var.relay_admin_token_sha256
      }
      env {
        name  = "PUBLIC_URL"
        value = "https://mgh-relay-818798931257.us-central1.run.app"
      }
      resources {
        cpu_idle = true
        limits = {
          cpu    = "1000m"
          memory = "256Mi"
        }
      }
    }
  }

  depends_on = [google_storage_bucket_iam_member.mgh_relay]
}

output "relay_url" {
  value = google_cloud_run_v2_service.mgh_relay.uri
}
