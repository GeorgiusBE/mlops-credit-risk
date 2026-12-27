locals {
  mlflow_namespace       = "mlflow"
  mlflow_service_account = "mlflow"
  mlflow_prefix          = "artifacts"
}

# Scope trust to a single service account even when the role predates the cluster.
resource "aws_iam_role" "mlflow" {
  name = "credit-risk-mlflow"
  tags = local.tags
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "pods.eks.amazonaws.com" }
      Action    = ["sts:AssumeRole", "sts:TagSession"]
      Condition = {
        StringEquals = {
          "aws:RequestTag/eks-cluster-arn"            = "arn:aws:eks:eu-north-1:${var.aws_account_id}:cluster/${local.cluster_name}"
          "aws:RequestTag/kubernetes-namespace"       = local.mlflow_namespace
          "aws:RequestTag/kubernetes-service-account" = local.mlflow_service_account
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "mlflow" {
  name = "mlflow-artifacts-and-database"
  role = aws_iam_role.mlflow.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "ListArtifacts"
        Effect    = "Allow"
        Action    = "s3:ListBucket"
        Resource  = aws_s3_bucket.mlflow.arn
        Condition = { StringLike = { "s3:prefix" = [local.mlflow_prefix, "${local.mlflow_prefix}/*"] } }
      },
      {
        Sid    = "ManageArtifacts"
        Effect = "Allow"
        Action = [
          "s3:GetObject", "s3:PutObject", "s3:DeleteObject",
          "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"
        ]
        Resource = "${aws_s3_bucket.mlflow.arn}/${local.mlflow_prefix}/*"
      },
      {
        Sid      = "ReadApplicationLogin"
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue", "secretsmanager:DescribeSecret"]
        Resource = aws_secretsmanager_secret.mlflow.arn
      }
    ]
  })
}

output "mlflow" {
  description = "Non-secret settings for the MLflow tracking server."
  value = {
    artifacts_destination = "s3://${aws_s3_bucket.mlflow.bucket}/${local.mlflow_prefix}"
    database_host         = aws_db_instance.mlflow.address
    database_port         = aws_db_instance.mlflow.port
    database_name         = aws_db_instance.mlflow.db_name
    application_secret    = aws_secretsmanager_secret.mlflow.arn
    role_arn              = aws_iam_role.mlflow.arn
    namespace             = local.mlflow_namespace
    service_account       = local.mlflow_service_account
  }
}
