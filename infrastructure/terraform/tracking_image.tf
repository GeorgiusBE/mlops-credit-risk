resource "aws_ecr_repository" "tracking" {
  name                 = "credit-risk-mlflow"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = false
  tags                 = local.tags

  image_scanning_configuration {
    scan_on_push = true
  }
}

output "tracking_repository_url" {
  value = aws_ecr_repository.tracking.repository_url
}
