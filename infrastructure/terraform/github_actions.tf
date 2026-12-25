variable "github_subject_prefix" {
  description = "Immutable GitHub OIDC sub_claim_prefix for the trusted repository."
  type        = string
  nullable    = false

  validation {
    condition     = can(regex("^repo:[A-Za-z0-9-]+@[0-9]+/[A-Za-z0-9_.-]+@[0-9]+$", var.github_subject_prefix))
    error_message = "Use GitHub's immutable repo:OWNER@OWNER_ID/REPO@REPO_ID prefix without a ref."
  }
}

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
  tags           = local.tags
}

resource "aws_iam_role" "github_ecr" {
  name        = "github-actions-credit-risk-ecr"
  description = "Publish the tested credit-risk serving image from GitHub Actions on master."
  tags        = local.tags

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRoleWithWebIdentity"
      Principal = { Federated = aws_iam_openid_connect_provider.github.arn }
      Condition = {
        StringEquals = {
          "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
          "token.actions.githubusercontent.com:sub" = "${var.github_subject_prefix}:ref:refs/heads/master"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "publish" {
  name = "publish-credit-risk-app"
  role = aws_iam_role.github_ecr.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "AuthenticateInRepositoryRegion"
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*"
        Condition = {
          StringEquals = { "aws:RequestedRegion" = aws_ecr_repository.app.region }
        }
      },
      {
        Sid    = "PushServingImage"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:BatchGetImage",
          "ecr:CompleteLayerUpload",
          "ecr:InitiateLayerUpload",
          "ecr:PutImage",
          "ecr:UploadLayerPart",
        ]
        Resource = aws_ecr_repository.app.arn
      },
    ]
  })
}

output "github_actions_role_arn" {
  description = "Role ARN for the publishing job's AWS_ROLE_ARN repository variable."
  value       = aws_iam_role.github_ecr.arn
}
