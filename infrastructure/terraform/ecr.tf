resource "aws_ecr_repository" "app" {
  name                 = "credit-risk-app"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = false

  encryption_configuration {
    encryption_type = "AES256"
  }

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = {
    Project   = "mlops-credit-risk"
    ManagedBy = "Terraform"
  }
}

output "repository_url" {
  description = "Private ECR URL for tagging and pushing the serving image."
  value       = aws_ecr_repository.app.repository_url
}

output "repository_arn" {
  description = "Repository ARN for scoping IAM permissions."
  value       = aws_ecr_repository.app.arn
}
