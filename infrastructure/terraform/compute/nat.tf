resource "aws_eip" "nat" {
  domain = "vpc"
  tags   = merge(local.tags, { Name = "credit-risk-nat" })
}

# One zonal NAT keeps the lab's fixed cost down. Both private subnets rely on it.
resource "aws_nat_gateway" "shared" {
  allocation_id = aws_eip.nat.id
  subnet_id     = var.nat_subnet_id
  tags          = merge(local.tags, { Name = "credit-risk" })
}

resource "aws_route" "egress" {
  route_table_id         = var.private_route_table_id
  destination_cidr_block = "0.0.0.0/0"
  nat_gateway_id         = aws_nat_gateway.shared.id
}
