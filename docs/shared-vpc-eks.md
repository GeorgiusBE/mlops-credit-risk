# Shared VPC and EKS design

The portfolio environment uses one VPC and one EKS cluster in
Stockholm (`eu-north-1`). Terraform manages them alongside ECR and GitHub
OIDC in the existing `default` workspace. See [MLflow storage and access](mlflow-storage.md) for the database, artifact
bucket and service account. Applications and Helm charts are separate.

## Network

```text
VPC 10.42.0.0/16                     Internet gateway
                                             |
                         +-------------------+------------------+
                         |                                      |
                 eu-north-1a                            eu-north-1b
            public 10.42.0.0/24                    public 10.42.1.0/24
                NAT + Elastic IP
                         |
                private default route shared across both zones
                         |
             +-----------+------------------------------+
             |                                          |
     private 10.42.16.0/20                    private 10.42.32.0/20
             |                                          |
             +-------- EKS interfaces and workers ------+
                         |
                  S3 gateway endpoint
```

- Both public subnets route to the internet gateway. They are tagged for
  future internet-facing load balancers. No subnet automatically assigns
  public IPv4 addresses.
- Both private subnets are tagged for internal load balancers. They host
  the EKS network interfaces and the managed node group. Regional S3
  traffic, including ECR image layers, uses a gateway endpoint. Other
  outbound IPv4 traffic uses one zonal NAT gateway.
- One NAT gateway reduces the fixed cost. Traffic from the second zone
  can incur cross-zone charges. A failure in the NAT zone interrupts
  internet egress from both private subnets.
- DNS support and hostnames are enabled for the private Kubernetes API.
  The default VPC security group has no traffic rules. EKS manages its
  own cluster security group.

## Cluster and access

The `credit-risk` cluster uses Kubernetes 1.37 with the standard support
policy. Review upgrades before the end of standard support to avoid an
unplanned automatic version upgrade. Check add-on compatibility whenever
changing Kubernetes versions.

The cluster API is private inside the VPC. Its public endpoint permits a
single operator IPv4 address (`/32`). A separate EKS access entry grants the
specified IAM principal cluster administrator permissions. Automatic cluster
creator access is disabled. The ECR publishing role has no Kubernetes access.
Use a separate deployment identity and a network path to the API before
automating Helm deployments.

The managed group starts with one on-demand x86 `t3.small` worker running
Amazon Linux 2023 with 2 GiB of memory. The node uses IMDSv2 and a 20 GiB encrypted gp3 root disk.
The group allows one to two workers. Increasing the maximum alone does not
enable automatic scaling. One worker is a single point of failure. Measure
capacity before adding MLflow and concurrent application environments.

EKS manages CoreDNS, kube-proxy, the Pod Identity agent and the VPC CNI.
The CNI has a dedicated IAM role scoped to the cluster's `kube-system/aws-node`
service account. Network policy support is enabled. Before hosting dev and
prod together, add namespace RBAC, resource quotas, service accounts and
explicit network policies. Namespaces alone do not isolate traffic.
CloudWatch retains API, audit and authenticator logs for seven days.

## Estimated cost

Approximate USD at 730 hours per month using the AWS Price List for Stockholm
on 2026-12-27. These are incremental costs over the existing registry.

| Item | Rate | Monthly |
| --- | ---: | ---: |
| EKS standard support | $0.10/hour | $73.00 |
| One NAT gateway | $0.046/hour | $33.58 |
| One public IPv4 address | $0.005/hour | $3.65 |
| One Linux t3.small worker | $0.0216/hour | $15.77 |
| 20 GiB gp3 | $0.0836/GB-month | $1.67 |
| **Compute and NAT subtotal** | | **$127.67** |

Add NAT data processing ($0.046/GB), applicable transfer charges, CPU credit
charges, CloudWatch usage and taxes. Add the [persistent storage costs](mlflow-storage.md). Idle clusters and NAT gateways still incur hourly charges. Check
[AWS EKS pricing](https://aws.amazon.com/eks/pricing/) and
[VPC pricing](https://aws.amazon.com/vpc/pricing/) before provisioning.

## Review the plan

Follow the [shared infrastructure setup](../README.md#shared-aws-infrastructure)
first. Verify the account, shared S3 state and any CIDRs used by networks
you intend to connect. Create an ignored `infrastructure/terraform/eks.tfvars`
with the operator's IAM role or user ARN and current outbound IPv4 address.
Replace both example values. An STS session ARN is unsuitable.

```hcl
compute_enabled = true
eks_admin = {
  principal_arn = "arn:aws:iam::123456789012:role/ExampleOperator"
  ipv4          = "192.0.2.10"
}
```

From the repository root, review the workspace, configuration and plan.

```bash
export AWS_PROFILE=credit-risk
tf=infrastructure/terraform
terraform -chdir="$tf" workspace show
terraform -chdir="$tf" fmt -check
terraform -chdir="$tf" validate
terraform -chdir="$tf" plan -var-file=eks.tfvars -out=shared-eks.tfplan
terraform -chdir="$tf" show shared-eks.tfplan
```

With the four existing ECR and GitHub resources in state, expect 62 additions,
zero changes and zero deletions. Review unexpected differences before proceeding.
Keep saved plans, state and local inputs private. Regenerate the plan whenever
the operator IP, account, configuration or state changes. Applying this stack
starts billing. CI only builds and publishes the serving image.

After deployment, verify that the cluster is active, the managed
worker is Ready and all four add-ons are healthy before installing workloads.
Do not destroy the entire Terraform root to remove compute. It also owns the
registry and GitHub authentication resources.

## Shut down and restart the lab

If Streamlit Ingress is enabled, [remove the dev ALB](streamlit-alb.md#shutdown) before disabling compute.

Change `compute_enabled` in the ignored `eks.tfvars` to `false` between
sessions. Keep the operator settings. First export any unsaved Kubernetes
configuration and remove workload-created load balancers and volumes you
no longer need. Cluster deletion loses Kubernetes objects and worker disks.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
tf=infrastructure/terraform
terraform -chdir="$tf" plan -var-file=eks.tfvars -out=session.tfplan
terraform -chdir="$tf" show session.tfplan
```

For shutdown, expect deletions only inside `module.compute[0]`. This removes
EKS, add-ons, the worker, cluster IAM roles, the log group, the database
ingress rule, NAT, its route and its Elastic IP. The VPC, RDS, secrets,
artifact bucket, MLflow role, ECR, GitHub access and remote state persist.
After checking the plan, apply the saved file.

```bash
terraform -chdir="$tf" apply session.tfplan
```

For restart, set `compute_enabled = true`, refresh the operator IP and
repeat the plan, review and apply steps with a fresh plan. Refresh kubeconfig
and [recreate the namespace and service account](mlflow-storage.md#cluster-setup)
even if the cluster name is unchanged. [Redeploy MLflow](mlflow-storage.md#deploy-the-tracking-server) and any other workloads.
