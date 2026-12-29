variable "eks_admin" {
  description = "Initial operator's IAM user or role ARN and single IPv4 address for kubectl."
  type = object({
    principal_arn = string
    ipv4          = string
  })
  nullable = false

  validation {
    condition     = can(regex("^arn:aws:iam::[0-9]{12}:(user|role)/[A-Za-z0-9_+=,.@/-]+$", var.eks_admin.principal_arn))
    error_message = "Use a permanent IAM role or user ARN, not a temporary STS session ARN."
  }

  validation {
    condition     = can(cidrnetmask("${var.eks_admin.ipv4}/32"))
    error_message = "Provide a single IPv4 address without a CIDR suffix."
  }
}

variable "compute_enabled" {
  description = "Run the shared EKS cluster, workers and NAT gateway. Set false between lab sessions."
  type        = bool
  nullable    = false
}

module "compute" {
  source = "./compute"
  count  = var.compute_enabled ? 1 : 0

  eks_admin              = var.eks_admin
  airflow_enabled        = var.airflow_enabled
  airflow_secret         = one(aws_secretsmanager_secret.airflow[*].arn)
  dvc_bucket_arn         = aws_s3_bucket.dvc.arn
  aws_account_id         = var.aws_account_id
  cluster_name           = local.cluster_name
  tags                   = local.tags
  private_subnet_ids     = local.private_subnet_ids
  nat_subnet_id          = aws_subnet.public["eu-north-1a"].id
  private_route_table_id = aws_route_table.private.id
  mlflow_namespace       = local.mlflow_namespace
  mlflow_service_account = local.mlflow_service_account
  application_secret_arn = aws_secretsmanager_secret.mlflow.arn
  mlflow_role_arn        = aws_iam_role.mlflow.arn
  database_sg_id         = aws_security_group.mlflow_db.id

  depends_on = [
    aws_route.internet, aws_route_table_association.public,
    aws_route_table_association.private, aws_vpc_endpoint.s3,
    aws_iam_role_policy.mlflow
  ]
}

output "cluster_name" {
  value = one(module.compute[*].cluster_name)
}
