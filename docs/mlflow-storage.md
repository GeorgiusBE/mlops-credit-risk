# MLflow storage and access

Use the [shared Terraform root](shared-vpc-eks.md#review-the-plan) in Stockholm.
Terraform 1.11+ supports the write-only application secret. The persistent
resources survive a [lab shutdown](shared-vpc-eks.md#shut-down-and-restart-the-lab).

| Resource | Purpose |
| --- | --- |
| Private versioned S3 bucket | MLflow artifact files under `artifacts/`, separate from Terraform state |
| PostgreSQL 17 on RDS | Runs, experiments and model registry metadata in database `mlflow` |
| Secrets Manager | RDS-managed administrator login and separate application login |
| EKS Pod Identity | Separate roles for MLflow artifact access and External Secrets Operator (ESO) credential reads |

RDS uses one encrypted 20 GiB gp3 volume on a single-AZ `db.t4g.micro`,
one day of automated backups and deletion protection. Its subnet group
spans `10.42.48.0/24` and `10.42.49.0/24` with VPC-local routing only.
TCP 5432 accepts connections from the EKS cluster security group while
compute is enabled. This is a cluster-wide network boundary. Database
credentials and Kubernetes permissions control application access.

Budget about $15/month for the running database and two secrets in addition
to the [$127.67/month compute subtotal](shared-vpc-eks.md#estimated-cost)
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
The MLflow role has no Secrets Manager permissions. The GitHub publisher needs
no database or artifact permissions.

## How database credentials reach the pod

The deployment script installs the pinned ESO Helm chart in
`external-secrets` and waits for the CRDs. Its controller runs as
`external-secrets/external-secrets` with a dedicated EKS Pod Identity role.
Terraform creates that association and role with the compute stack. AWS
permissions allow reads of only the application login. The namespaced
`SecretStore` uses the controller's default AWS SDK credentials.

The [ExternalSecret](../infrastructure/tracking/chart/templates/secrets.yaml)
refreshes the username and password hourly into the `mlflow-postgres`
Kubernetes Secret. The Deployment injects these as `PGUSER` and `PGPASSWORD`.
Helm receives only the secret ARN. The administrator login stays outside
Kubernetes. Removing the MLflow release removes its owned secret. The
source in Secrets Manager persists.

The operator's Kubernetes permissions are scoped to `mlflow`. Restrict
access to Secrets, workload creation and ESO resources in this namespace.
The operator can read Secrets there, and anyone who can create pods there
can mount the application login. Review access before extending this to
another namespace. The lab uses a single controller without the optional
admission webhook or certificate controller.

Check synchronization without displaying credentials.

```bash
kubectl -n external-secrets get deployment external-secrets
kubectl -n mlflow get secretstore,externalsecret
kubectl -n mlflow get secret mlflow-postgres
```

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
apply Terraform and rerun the bootstrap script during a maintenance window.
ESO synchronizes the stored login but does not change the database password.
For a running lab, trigger a refresh and verify that the ExternalSecret
refresh time advances and its status is Ready before restarting MLflow.
Existing environment variables update only when the pod is replaced.

```bash
kubectl -n mlflow annotate externalsecret mlflow-postgres force-sync="$(date +%s)" --overwrite
kubectl -n mlflow get externalsecret mlflow-postgres -w
# Once synchronized, stop the watch with Ctrl-C.
kubectl -n mlflow rollout restart deployment/mlflow
kubectl -n mlflow rollout status deployment/mlflow
```

## Deploy the tracking server

The [Helm chart](../infrastructure/tracking/chart) runs MLflow 3.18.0 as one
non-root pod using the existing service account. Use image tag
`3.18.0-6` or a compatible later build. Older images require direct Secrets
Manager access. PostgreSQL connections use
hostname-verified TLS. Clients use the server as an artifact proxy and need
no direct S3 credentials.

After each lab restart, complete [cluster setup](#cluster-setup). The database
login, model registry, artifact bucket and tracking image survive shutdown.
With Helm 4, the AWS CLI, kubectl and the initialized Terraform root, run
these commands from the repository root.

```bash
infrastructure/tracking/deploy.sh
helm status mlflow -n mlflow
kubectl -n mlflow get pods
kubectl -n mlflow port-forward service/mlflow 15000:5000
```

Open [MLflow](http://127.0.0.1:15000) while the forward is running. From
another terminal, select the cloud registry for that shell.

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:15000
make mlflow-status
make serve
```

The local server still uses port 5000 by default. Unset `MLFLOW_TRACKING_URI`
to switch back. Restart port forwarding after replacing the tracking pod.
Stopping the tunnel leaves the lab running.

### Access and capacity

The service uses ClusterIP. Ingress policy allows pod clients in the
`mlflow` namespace only. There is no public ingress or application login.
Restrict pod creation and port-forward permissions to trusted operators.
Before adding other namespaces or users, review authentication, authorization
and TLS for client traffic. On the small lab worker, one server process handles
requests. Background job execution and periodic jobs are disabled. Deployment
uses Recreate to avoid scheduling two servers at once, so upgrades interrupt
access briefly.

### Publish a new tracking image

The dedicated private ECR repository `credit-risk-mlflow` is managed in the
shared Terraform root. Use a fresh immutable tag for each build. The GitHub
publisher continues to handle only the serving image. An operator with ECR
push access can publish and select a tracking release as follows.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
repo=$(terraform -chdir=infrastructure/terraform output -raw tracking_repository_url)
export TRACKING_TAG="3.18.0-$(git rev-parse --short HEAD)"
docker build --platform linux/amd64 --provenance=false -t "$repo:$TRACKING_TAG" infrastructure/tracking/image
aws ecr get-login-password | docker login --username AWS --password-stdin "${repo%/*}"
docker push "$repo:$TRACKING_TAG"
docker logout "${repo%/*}"
infrastructure/tracking/deploy.sh
```

The deployment script resolves the tag to a digest and checks the current
Kubernetes endpoint against Terraform before applying. Record the chosen
tag for subsequent restarts. For rollback select a previously verified tag
compatible with the database schema. Review database migrations and take a
backup before changing MLflow versions. Image rollback does not undo schema
changes or change model aliases.

### Initial migration

The one-time import used a consistent copy of the local SQLite registry
and the matching artifact tree. The destination was an empty MLflow 3.18.0
database initialized by the server with the same schema revision. Only
active source runs and their logged models were selected. Artifact keys
preserve the original `mlflow-artifacts:/` relative paths. The import checked
each S3 object against local bytes, then loaded metadata in one PostgreSQL
transaction with the original IDs, links, version and alias. A second read
verified the committed rows. No import is needed when recreating EKS.

The snapshot contained 62 active runs, 20 logged models and 723 files.
The registered model `credit-risk@champion` resolved to version 1 at import.
Deleted runs and their artifacts were excluded. Later local and remote
changes are independent.
