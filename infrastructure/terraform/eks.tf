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

resource "aws_cloudwatch_log_group" "eks" {
  name              = "/aws/eks/${local.cluster_name}/cluster"
  retention_in_days = 7
  tags              = local.tags
}

resource "aws_eks_cluster" "shared" {
  name                          = local.cluster_name
  role_arn                      = aws_iam_role.cluster.arn
  version                       = "1.37"
  bootstrap_self_managed_addons = false
  enabled_cluster_log_types     = ["api", "audit", "authenticator"]
  tags                          = local.tags

  access_config {
    authentication_mode                         = "API"
    bootstrap_cluster_creator_admin_permissions = false
  }

  upgrade_policy {
    support_type = "STANDARD"
  }

  vpc_config {
    subnet_ids              = local.private_subnet_ids
    endpoint_private_access = true
    endpoint_public_access  = true
    public_access_cidrs     = ["${var.eks_admin.ipv4}/32"]
  }

  lifecycle {
    precondition {
      condition     = startswith(var.eks_admin.principal_arn, "arn:aws:iam::${var.aws_account_id}:")
      error_message = "The EKS operator must belong to the configured AWS account."
    }
  }

  depends_on = [aws_iam_role_policy_attachment.cluster, aws_cloudwatch_log_group.eks]
}

resource "aws_eks_addon" "identity" {
  cluster_name  = aws_eks_cluster.shared.name
  addon_name    = "eks-pod-identity-agent"
  addon_version = "v1.4.1-eksbuild.3"
  tags          = local.tags
}

resource "aws_eks_addon" "cni" {
  cluster_name         = aws_eks_cluster.shared.name
  addon_name           = "vpc-cni"
  addon_version        = "v1.23.3-eksbuild.2"
  configuration_values = jsonencode({ enableNetworkPolicy = "true" })
  tags                 = local.tags

  pod_identity_association {
    role_arn        = aws_iam_role.cni.arn
    service_account = "aws-node"
  }

  depends_on = [aws_eks_addon.identity, aws_iam_role_policy_attachment.cni]
}

resource "aws_eks_addon" "proxy" {
  cluster_name  = aws_eks_cluster.shared.name
  addon_name    = "kube-proxy"
  addon_version = "v1.37.0-eksbuild.45"
  tags          = local.tags
}

resource "aws_launch_template" "worker" {
  name_prefix = "credit-risk-worker-"
  tags        = local.tags

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      encrypted             = true
      volume_type           = "gp3"
      volume_size           = 20
      delete_on_termination = true
    }
  }

  tag_specifications {
    resource_type = "instance"
    tags          = merge(local.tags, { Name = "credit-risk-worker" })
  }
}

resource "aws_eks_node_group" "shared" {
  cluster_name    = aws_eks_cluster.shared.name
  node_group_name = "credit-risk-workers"
  node_role_arn   = aws_iam_role.node.arn
  subnet_ids      = local.private_subnet_ids
  version         = aws_eks_cluster.shared.version
  ami_type        = "AL2023_x86_64_STANDARD"
  instance_types  = ["t3.medium"]
  capacity_type   = "ON_DEMAND"
  tags            = local.tags

  launch_template {
    id      = aws_launch_template.worker.id
    version = aws_launch_template.worker.latest_version
  }

  scaling_config {
    min_size     = 1
    desired_size = 1
    max_size     = 2
  }

  depends_on = [
    aws_iam_role_policy_attachment.node,
    aws_route_table_association.private,
    aws_route.egress,
    aws_vpc_endpoint.s3,
    aws_eks_addon.cni,
    aws_eks_addon.proxy,
  ]
}

resource "aws_eks_addon" "dns" {
  cluster_name  = aws_eks_cluster.shared.name
  addon_name    = "coredns"
  addon_version = "v1.14.7-eksbuild.42"
  tags          = local.tags

  depends_on = [aws_eks_node_group.shared]
}

output "cluster_name" {
  value = aws_eks_cluster.shared.name
}
