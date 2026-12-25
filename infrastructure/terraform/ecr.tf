resource "aws_ecr_repository" "app" {
  name                 = "credit-risk-app"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = false

  lifecycle {
    precondition {
      condition     = terraform.workspace == "default"
      error_message = "Shared ECR and GitHub access belong in default. Use the runtime directory for application workspaces."
    }
  }

  encryption_configuration {
    encryption_type = "AES256"
  }

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = local.tags
}

output "repository_url" {
  description = "Private ECR URL for tagging and pushing the serving image."
  value       = aws_ecr_repository.app.repository_url
}

output "repository_arn" {
  description = "Repository ARN for scoping IAM permissions."
  value       = aws_ecr_repository.app.arn
}
