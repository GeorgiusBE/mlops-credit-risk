variable "airflow_enabled" { type = bool }
variable "airflow_secret" { type = string }
variable "dvc_bucket_arn" { type = string }

resource "aws_iam_role" "dvc" {
  for_each = var.airflow_enabled ? toset(["dvc-reader", "dvc-writer"]) : toset([])
  name     = "credit-risk-${each.key}"
  tags     = var.tags
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "pods.eks.amazonaws.com" }
      Action    = ["sts:AssumeRole", "sts:TagSession"]
      Condition = { StringEquals = {
        "aws:RequestTag/eks-cluster-arn"            = aws_eks_cluster.shared.arn
        "aws:RequestTag/kubernetes-namespace"       = "airflow"
        "aws:RequestTag/kubernetes-service-account" = each.key
      } }
    }]
  })
}

resource "aws_iam_role_policy" "dvc" {
  for_each = aws_iam_role.dvc
  role     = each.value.id
  name     = "dvc-datasets"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["s3:GetBucketLocation"], Resource = var.dvc_bucket_arn },
      { Effect = "Allow", Action = ["s3:ListBucket"], Resource = var.dvc_bucket_arn,
      Condition = { StringLike = { "s3:prefix" = ["datasets", "datasets/*"] } } },
      { Effect = "Allow",
        Action = concat(["s3:GetObject"], each.key == "dvc-writer" ? ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"] : []),
      Resource = "${var.dvc_bucket_arn}/datasets/*" }
    ]
  })
}

resource "aws_eks_pod_identity_association" "dvc" {
  for_each        = aws_iam_role.dvc
  cluster_name    = aws_eks_cluster.shared.name
  namespace       = "airflow"
  service_account = each.key
  role_arn        = each.value.arn
  tags            = var.tags
  depends_on      = [aws_eks_addon.identity, aws_iam_role_policy.dvc]
}
