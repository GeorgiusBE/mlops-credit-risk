resource "aws_iam_role" "airflow_secrets" {
  count = var.airflow_enabled ? 1 : 0
  name  = "credit-risk-airflow-secrets"
  tags  = local.tags
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "pods.eks.amazonaws.com" }
      Action    = ["sts:AssumeRole", "sts:TagSession"]
      Condition = {
        StringEquals = {
          "aws:RequestTag/eks-cluster-arn"            = aws_eks_cluster.shared.arn
          "aws:RequestTag/kubernetes-namespace"       = "airflow"
          "aws:RequestTag/kubernetes-service-account" = "airflow-secrets"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "airflow_secrets" {
  count = var.airflow_enabled ? 1 : 0
  name  = "read-airflow-runtime"
  role  = aws_iam_role.airflow_secrets[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["secretsmanager:GetSecretValue", "secretsmanager:DescribeSecret"]
      Resource = var.airflow_secret
    }]
  })
}

resource "aws_eks_pod_identity_association" "airflow_secrets" {
  count           = var.airflow_enabled ? 1 : 0
  cluster_name    = aws_eks_cluster.shared.name
  namespace       = "airflow"
  service_account = "airflow-secrets"
  role_arn        = aws_iam_role.airflow_secrets[0].arn
  tags            = local.tags
  depends_on      = [aws_eks_addon.identity, aws_iam_role_policy.airflow_secrets]
}
