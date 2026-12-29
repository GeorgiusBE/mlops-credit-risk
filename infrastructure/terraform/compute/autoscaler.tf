resource "aws_eks_node_group" "training" {
  count           = var.airflow_enabled ? 1 : 0
  cluster_name    = aws_eks_cluster.shared.name
  node_group_name = "credit-risk-training"
  node_role_arn   = aws_iam_role.node.arn
  subnet_ids      = local.private_subnet_ids
  version         = aws_eks_cluster.shared.version
  ami_type        = "AL2023_x86_64_STANDARD"
  instance_types  = ["m7i-flex.large"]
  capacity_type   = "ON_DEMAND"
  tags            = local.tags
  labels          = { workload = "training" }
  taint {
    key    = "workload"
    value  = "training"
    effect = "NO_SCHEDULE"
  }
  launch_template {
    id      = aws_launch_template.worker.id
    version = aws_launch_template.worker.latest_version
  }
  scaling_config {
    min_size     = 0
    desired_size = 0
    max_size     = 1
  }
  lifecycle {
    ignore_changes = [scaling_config[0].desired_size]
  }
  depends_on = [aws_iam_role_policy_attachment.node, aws_route.egress, aws_eks_addon.cni, aws_eks_addon.proxy]
}

locals {
  training_asg = var.airflow_enabled ? aws_eks_node_group.training[0].resources[0].autoscaling_groups[0].name : null
}

resource "aws_autoscaling_group_tag" "training" {
  for_each = var.airflow_enabled ? {
    "label/workload"              = "training"
    "taint/workload"              = "training:NoSchedule"
    "resources/ephemeral-storage" = "40Gi"
  } : {}
  autoscaling_group_name = local.training_asg
  tag {
    key                 = "k8s.io/cluster-autoscaler/node-template/${each.key}"
    value               = each.value
    propagate_at_launch = true
  }
}

resource "aws_iam_role" "autoscaler" {
  count = var.airflow_enabled ? 1 : 0
  name  = "credit-risk-cluster-autoscaler"
  tags  = local.tags
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "pods.eks.amazonaws.com" }
      Action    = ["sts:AssumeRole", "sts:TagSession"]
      Condition = { StringEquals = {
        "aws:RequestTag/eks-cluster-arn"            = aws_eks_cluster.shared.arn
        "aws:RequestTag/kubernetes-namespace"       = "kube-system"
        "aws:RequestTag/kubernetes-service-account" = "cluster-autoscaler"
      } }
    }]
  })
}

resource "aws_iam_role_policy" "autoscaler" {
  count = var.airflow_enabled ? 1 : 0
  name  = "scale-training-only"
  role  = aws_iam_role.autoscaler[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = ["autoscaling:DescribeAutoScalingGroups", "autoscaling:DescribeAutoScalingInstances",
          "autoscaling:DescribeLaunchConfigurations", "autoscaling:DescribeScalingActivities",
          "autoscaling:DescribeTags", "ec2:DescribeImages", "ec2:DescribeInstanceTypes",
          "ec2:DescribeLaunchTemplateVersions", "ec2:GetInstanceTypesFromInstanceRequirements",
        "eks:DescribeNodegroup"]
        Resource = "*"
      },
      {
        Effect   = "Allow"
        Action   = ["autoscaling:SetDesiredCapacity", "autoscaling:TerminateInstanceInAutoScalingGroup"]
        Resource = "arn:aws:autoscaling:eu-north-1:${var.aws_account_id}:autoScalingGroup:*:autoScalingGroupName/${local.training_asg}"
      }
    ]
  })
}

resource "aws_eks_pod_identity_association" "autoscaler" {
  count           = var.airflow_enabled ? 1 : 0
  cluster_name    = aws_eks_cluster.shared.name
  namespace       = "kube-system"
  service_account = "cluster-autoscaler"
  role_arn        = aws_iam_role.autoscaler[0].arn
  tags            = local.tags
  depends_on      = [aws_eks_addon.identity, aws_iam_role_policy.autoscaler]
}

output "training_asg" { value = local.training_asg }
