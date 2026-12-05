# Everything for the hackathon lives in this one resource group, so it can be
# torn down in one go afterwards (`tofu destroy`).
resource "azurerm_resource_group" "main" {
  name     = "${local.prefix}-rg"
  location = var.location
  tags     = local.tags
}
