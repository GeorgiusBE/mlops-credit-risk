terraform {
  required_providers {
    aws = { source = "hashicorp/aws" }
  }
}

variable "eks_admin" {
  type = object({ principal_arn = string, ipv4 = string })
}

variable "aws_account_id" { type = string }
variable "cluster_name" { type = string }
variable "tags" { type = map(string) }
variable "private_subnet_ids" { type = list(string) }
variable "nat_subnet_id" { type = string }
variable "private_route_table_id" { type = string }
variable "mlflow_namespace" { type = string }
variable "mlflow_service_account" { type = string }
variable "mlflow_role_arn" { type = string }
variable "application_secret_arn" { type = string }
variable "database_sg_id" { type = string }

locals {
  tags               = var.tags
  cluster_name       = var.cluster_name
  private_subnet_ids = var.private_subnet_ids
}
