locals {
  cluster_name = "credit-risk"
  # Keep CIDRs stable if another zone is added later.
  zones = {
    eu-north-1a = { public = "10.42.0.0/24", private = "10.42.16.0/20" }
    eu-north-1b = { public = "10.42.1.0/24", private = "10.42.32.0/20" }
  }
  private_subnet_ids = [for subnet in aws_subnet.private : subnet.id]
}

resource "aws_vpc" "shared" {
  cidr_block           = "10.42.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = merge(local.tags, { Name = local.cluster_name })

  lifecycle {
    precondition {
      condition     = terraform.workspace == "default"
      error_message = "Use the default workspace for the shared credit-risk network and EKS cluster."
    }
  }
}

# Remove the VPC default group's implicit rules. EKS creates its own cluster group.
resource "aws_default_security_group" "shared" {
  vpc_id = aws_vpc.shared.id
  tags   = merge(local.tags, { Name = "credit-risk-default" })
}

resource "aws_subnet" "public" {
  for_each                = local.zones
  vpc_id                  = aws_vpc.shared.id
  availability_zone       = each.key
  cidr_block              = each.value.public
  map_public_ip_on_launch = false
  tags = merge(local.tags, {
    Name                     = "credit-risk-public-${each.key}"
    "kubernetes.io/role/elb" = "1"
  })
}

resource "aws_subnet" "private" {
  for_each                = local.zones
  vpc_id                  = aws_vpc.shared.id
  availability_zone       = each.key
  cidr_block              = each.value.private
  map_public_ip_on_launch = false
  tags = merge(local.tags, {
    Name                              = "credit-risk-private-${each.key}"
    "kubernetes.io/role/internal-elb" = "1"
  })
}

resource "aws_internet_gateway" "shared" {
  vpc_id = aws_vpc.shared.id
  tags   = merge(local.tags, { Name = "credit-risk" })
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.shared.id
  tags   = merge(local.tags, { Name = "credit-risk-public" })
}

resource "aws_route" "internet" {
  route_table_id         = aws_route_table.public.id
  destination_cidr_block = "0.0.0.0/0"
  gateway_id             = aws_internet_gateway.shared.id
}

resource "aws_route_table_association" "public" {
  for_each       = aws_subnet.public
  subnet_id      = each.value.id
  route_table_id = aws_route_table.public.id
}

resource "aws_eip" "nat" {
  domain = "vpc"
  tags   = merge(local.tags, { Name = "credit-risk-nat" })
}

# One zonal NAT keeps the lab's fixed cost down. Both private subnets rely on it.
resource "aws_nat_gateway" "shared" {
  allocation_id = aws_eip.nat.id
  subnet_id     = aws_subnet.public["eu-north-1a"].id
  tags          = merge(local.tags, { Name = "credit-risk" })

  depends_on = [aws_route.internet, aws_route_table_association.public]
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.shared.id
  tags   = merge(local.tags, { Name = "credit-risk-private" })
}

resource "aws_route" "egress" {
  route_table_id         = aws_route_table.private.id
  destination_cidr_block = "0.0.0.0/0"
  nat_gateway_id         = aws_nat_gateway.shared.id
}

resource "aws_route_table_association" "private" {
  for_each       = aws_subnet.private
  subnet_id      = each.value.id
  route_table_id = aws_route_table.private.id
}

# ECR image layers and regional MLflow artifacts can reach S3 without NAT.
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.shared.id
  service_name      = "com.amazonaws.eu-north-1.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.private.id]
  tags              = merge(local.tags, { Name = "credit-risk-s3" })
}

output "vpc_id" {
  value = aws_vpc.shared.id
}

output "private_subnet_ids" {
  value = local.private_subnet_ids
}

output "public_subnet_ids" {
  value = [for subnet in aws_subnet.public : subnet.id]
}
