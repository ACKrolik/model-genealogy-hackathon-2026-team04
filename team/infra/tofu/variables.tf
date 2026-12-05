variable "subscription_id" {
  description = "Azure subscription used for the hackathon (az account show --query id -o tsv)"
  type        = string
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "westus3"
}

locals {
  prefix = "mgh"
  tags = {
    app     = "model-genealogy-hackathon"
    owner   = "felix"
    managed = "opentofu"
  }
}
