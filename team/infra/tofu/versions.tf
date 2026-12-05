terraform {
  required_version = ">= 1.8"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
  }
  # Local state on purpose: this context is separate from the Corrigibility Labs
  # GCP state (gs://cs-project-d9h5zta7-tofu-state). The file is gitignored and
  # backed up by Google Drive with the project folder.
  backend "local" {
    path = "terraform.tfstate"
  }
}

provider "azurerm" {
  features {}
  # Auth: Azure CLI (`az login`); no secrets in this folder.
  subscription_id = var.subscription_id
}

# GCP: the mgh-relay (relay.tf) runs in the Corrigibility Labs prod project.
# Auth: ADC (gcloud auth application-default login).
provider "google" {
  project               = "cs-project-tvcmny79"
  region                = "us-central1"
  billing_project       = "cs-project-d9h5zta7"
  user_project_override = true
}
