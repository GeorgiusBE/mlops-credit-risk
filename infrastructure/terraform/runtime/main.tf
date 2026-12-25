terraform {
  required_version = ">= 1.6, < 2.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

variable "aws_account_id" {
  description = "AWS account allowed to host the application."
  type        = string
  nullable    = false

  validation {
    condition     = can(regex("^[0-9]{12}$", var.aws_account_id))
    error_message = "Specify the 12-digit AWS account ID."
  }
}

provider "aws" {
  region              = "eu-north-1"
  allowed_account_ids = [var.aws_account_id]

  default_tags {
    tags = {
      Project     = "mlops-credit-risk"
      Environment = terraform.workspace
      ManagedBy   = "Terraform"
    }
  }
}

# The shared configuration owns the repository and its publishing permissions.
data "aws_ecr_repository" "app" {
  name = "credit-risk-app"

  lifecycle {
    precondition {
      condition     = terraform.workspace == "dev"
      error_message = "Only dev is configured. Select the dev workspace in the runtime directory."
    }
  }
}

output "repository_url" {
  description = "Shared source of serving images for this environment."
  value       = data.aws_ecr_repository.app.repository_url
}
