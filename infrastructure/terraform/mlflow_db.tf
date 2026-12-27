# Database subnets have only the VPC-local route, even after NAT is enabled.
resource "aws_subnet" "database" {
  for_each = {
    eu-north-1a = "10.42.48.0/24"
    eu-north-1b = "10.42.49.0/24"
  }
  vpc_id                  = aws_vpc.shared.id
  availability_zone       = each.key
  cidr_block              = each.value
  map_public_ip_on_launch = false
  tags                    = merge(local.tags, { Name = "credit-risk-db-${each.key}" })
}

resource "aws_route_table" "database" {
  vpc_id = aws_vpc.shared.id
  tags   = merge(local.tags, { Name = "credit-risk-db" })
}

resource "aws_route_table_association" "database" {
  for_each       = aws_subnet.database
  subnet_id      = each.value.id
  route_table_id = aws_route_table.database.id
}

resource "aws_db_subnet_group" "mlflow" {
  name       = "credit-risk-mlflow"
  subnet_ids = [for subnet in aws_subnet.database : subnet.id]
  tags       = local.tags
}

resource "aws_security_group" "mlflow_db" {
  name        = "credit-risk-mlflow-db"
  description = "Private PostgreSQL for MLflow"
  vpc_id      = aws_vpc.shared.id
  tags        = local.tags
}

resource "aws_db_instance" "mlflow" {
  identifier                  = "credit-risk-mlflow"
  engine                      = "postgres"
  engine_version              = "17"
  instance_class              = "db.t4g.micro"
  db_name                     = "mlflow"
  username                    = "mlflow_admin"
  manage_master_user_password = true
  multi_az                    = false
  publicly_accessible         = false
  db_subnet_group_name        = aws_db_subnet_group.mlflow.name
  vpc_security_group_ids      = [aws_security_group.mlflow_db.id]
  storage_type                = "gp3"
  allocated_storage           = 20
  storage_encrypted           = true
  auto_minor_version_upgrade  = true
  backup_retention_period     = 7
  deletion_protection         = true
  skip_final_snapshot         = false
  final_snapshot_identifier   = "credit-risk-mlflow-final"
  copy_tags_to_snapshot       = true
  tags                        = local.tags

  depends_on = [aws_route_table_association.database]
}

# Write the application password directly to Secrets Manager without saving it in state.
resource "aws_secretsmanager_secret" "mlflow" {
  name = "credit-risk/mlflow/postgres"
  tags = local.tags
}

ephemeral "aws_secretsmanager_random_password" "mlflow" {
  password_length     = 40
  exclude_punctuation = true
}

resource "aws_secretsmanager_secret_version" "mlflow" {
  secret_id = aws_secretsmanager_secret.mlflow.id
  secret_string_wo = jsonencode({
    username = "mlflow"
    password = ephemeral.aws_secretsmanager_random_password.mlflow.random_password
  })
  secret_string_wo_version = 1
}
