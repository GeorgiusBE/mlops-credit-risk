resource "aws_iam_role" "alb" {
  name = "credit-risk-alb-controller"
  tags = local.tags
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "pods.eks.amazonaws.com" }
      Action    = ["sts:AssumeRole", "sts:TagSession"]
      Condition = {
        StringEquals = {
          "aws:RequestTag/eks-cluster-arn"            = aws_eks_cluster.shared.arn
          "aws:RequestTag/kubernetes-namespace"       = "kube-system"
          "aws:RequestTag/kubernetes-service-account" = "aws-load-balancer-controller"
        }
      }
    }]
  })
}

# Adapted from kubernetes-sigs/aws-load-balancer-controller v3.8.0
# docs/install/iam_policy.json. Omit WAF, Shield, Cognito and secret creation.
resource "aws_iam_role_policy" "alb" {
  name = "manage-credit-risk-alb"
  role = aws_iam_role.alb.id
  policy = templatefile("${path.module}/alb-policy.json.tftpl", {
    cluster = var.cluster_name
    backend = aws_eks_cluster.shared.vpc_config[0].cluster_security_group_id
    account = var.aws_account_id
  })
}

resource "aws_eks_pod_identity_association" "alb" {
  cluster_name    = aws_eks_cluster.shared.name
  namespace       = "kube-system"
  service_account = "aws-load-balancer-controller"
  role_arn        = aws_iam_role.alb.arn
  tags            = local.tags
  depends_on      = [aws_eks_addon.identity, aws_iam_role_policy.alb]
}
