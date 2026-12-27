# MLflow storage and access

Use the [shared Terraform root](shared-vpc-eks.md#review-the-plan) in Stockholm.
Terraform 1.11+ supports the write-only application secret. The persistent
resources survive a [lab shutdown](shared-vpc-eks.md#shut-down-and-restart-the-lab).

| Resource | Purpose |
| --- | --- |
| Private versioned S3 bucket | MLflow artifact files under `artifacts/`, separate from Terraform state |
| PostgreSQL 17 on RDS | Runs, experiments and model registry metadata in database `mlflow` |
| Secrets Manager | RDS-managed administrator login and separate application login |
| EKS Pod Identity | Maps service account `mlflow` in namespace `mlflow` to IAM role `credit-risk-mlflow` |

RDS uses one encrypted 20 GiB gp3 volume on a single-AZ `db.t4g.micro`,
seven days of automated backups and deletion protection. Its subnet group
spans `10.42.48.0/24` and `10.42.49.0/24` with VPC-local routing only.
TCP 5432 accepts connections from the EKS cluster security group while
compute is enabled. This is a cluster-wide network boundary. Database
credentials and Kubernetes permissions control application access.

Budget about $15/month for the running database and two secrets in addition
to the [$143.44/month compute subtotal](shared-vpc-eks.md#estimated-cost)
when enabled. Storage, requests, backup overages, transfers, logs and taxes
vary. Check [RDS pricing](https://aws.amazon.com/rds/postgresql/pricing/)
and [Secrets Manager pricing](https://aws.amazon.com/secrets-manager/pricing/).

## Cluster setup

Run from the repository root with the configured operator after each cluster
creation. Use a dedicated kubeconfig and wait for the worker and add-ons.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
export KUBECONFIG="$(mktemp -d)/config"
aws eks update-kubeconfig --name credit-risk --kubeconfig "$KUBECONFIG"
kubectl wait --for=condition=Ready nodes --all --timeout=180s
kubectl get pods -n kube-system
kubectl apply -f infrastructure/kubernetes/mlflow-access.yaml
terraform -chdir=infrastructure/terraform output -json mlflow
```

Only trusted operators should be able to launch pods in this namespace.
Pods using the service account can list the artifacts prefix, read, upload,
abort multipart uploads and delete current artifacts. S3 keeps older versions.
The role can read only the application secret. The GitHub publisher needs
no database or artifact permissions.

## Initialize PostgreSQL

Run once for a new database with an operator allowed to read both secrets.
Use [uv](https://docs.astral.sh/uv/) to isolate the pinned PostgreSQL driver.

```bash
uv run infrastructure/bootstrap_mlflow.py
```

The script forwards a local port through a temporary pod. The local client
verifies the RDS hostname against the regional CA bundle and sends a SCRAM
verifier for the application password. It grants the application login
CONNECT and schema USAGE and CREATE, then rolls back a test write. The
relay receives no AWS secrets. The database login survives cluster recreation.
To rotate the application password, increment `secret_string_wo_version`,
apply Terraform, rerun the script and restart consumers in a maintenance window.

## Future tracking server

Use the existing service account and a Pod Identity compatible AWS SDK.
Read the application secret at runtime. Connect with a PostgreSQL driver,
`sslmode=verify-full` and the regional RDS CA bundle. Enable artifact proxying
with `--serve-artifacts --artifacts-destination` and the Terraform output
`artifacts_destination`. Include boto3 and the database driver in the server
image. Keep credentials out of Helm values and command arguments. Deploying
the tracking server and migrating local MLflow records are separate steps.
