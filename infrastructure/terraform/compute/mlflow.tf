resource "aws_eks_pod_identity_association" "mlflow" {
  cluster_name    = aws_eks_cluster.shared.name
  namespace       = var.mlflow_namespace
  service_account = var.mlflow_service_account
  role_arn        = var.mlflow_role_arn
  tags            = local.tags
  depends_on      = [aws_eks_addon.identity]
}

resource "aws_vpc_security_group_ingress_rule" "mlflow_eks" {
  security_group_id            = var.database_sg_id
  referenced_security_group_id = aws_eks_cluster.shared.vpc_config[0].cluster_security_group_id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
  tags                         = local.tags
}
