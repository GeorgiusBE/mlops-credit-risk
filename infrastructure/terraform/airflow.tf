variable "airflow_enabled" {
  description = "Keep the Airflow image and secrets, and size compute for ML tasks when enabled."
  type        = bool
  default     = false
}

resource "aws_ecr_repository" "airflow" {
  count                = var.airflow_enabled ? 1 : 0
  name                 = "credit-risk-airflow"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = false
  tags                 = local.tags
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_secretsmanager_secret" "airflow" {
  count = var.airflow_enabled ? 1 : 0
  name  = "credit-risk/airflow/runtime"
  tags  = local.tags
  lifecycle { prevent_destroy = true }
}

ephemeral "aws_secretsmanager_random_password" "airflow" {
  for_each            = var.airflow_enabled ? toset(["password", "fernet", "jwt", "api", "admin"]) : toset([])
  password_length     = each.key == "fernet" ? 32 : 48
  exclude_punctuation = true
}

resource "aws_secretsmanager_secret_version" "airflow" {
  count     = var.airflow_enabled ? 1 : 0
  secret_id = aws_secretsmanager_secret.airflow[0].id
  secret_string_wo = jsonencode({
    username = "airflow"
    password = ephemeral.aws_secretsmanager_random_password.airflow["password"].random_password
    fernet   = base64encode(ephemeral.aws_secretsmanager_random_password.airflow["fernet"].random_password)
    jwt      = ephemeral.aws_secretsmanager_random_password.airflow["jwt"].random_password
    api      = ephemeral.aws_secretsmanager_random_password.airflow["api"].random_password
    admin    = ephemeral.aws_secretsmanager_random_password.airflow["admin"].random_password
  })
  secret_string_wo_version = 1
}

output "airflow" {
  value = var.airflow_enabled ? {
    repository = aws_ecr_repository.airflow[0].repository_url
    secret     = aws_secretsmanager_secret.airflow[0].arn
    host       = aws_db_instance.mlflow.address
  } : null
}

output "training_asg" { value = one(module.compute[*].training_asg) }
