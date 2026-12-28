# Serving on Kubernetes

For optional HTTPS access from approved client IPs, see [Streamlit ALB](streamlit-alb.md).

Install the [credit-risk chart](../infrastructure/serving/chart) once per
namespace. Each release owns two Deployments, two ClusterIP Services and two
ingress policies. A browser connects to Streamlit through port forwarding.
Streamlit contacts the FastAPI service in its own namespace. FastAPI loads
the registered model and feature metadata through MLflow at startup. Neither
application needs AWS credentials, Secrets Manager access or a database login.

## Deploy dev

Start the [lab](shared-vpc-eks.md#shut-down-and-restart-the-lab), select its
kubeconfig and [deploy MLflow](mlflow-storage.md#deploy-the-tracking-server)
first. Reapply the tracking chart on an existing cluster to allow the dev
API through MLflow's NetworkPolicy. That rule grants network access to
the entire MLflow service, including writes. Only trusted users should be
allowed to create or label pods in these namespaces.

Check out a tested master commit published by CI and run from the repository
root. Both components run the same immutable digest.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
kubectl config current-context
repo=$(terraform -chdir=infrastructure/terraform output -raw repository_url)
# Use a master commit published by CI that includes MODEL_VERSION support.
digest=$(aws ecr describe-images --repository-name credit-risk-app \
  --image-ids "imageTag=$(git rev-parse HEAD)" --query 'imageDetails[0].imageDigest' --output text)
version=1  # Replace with the approved MLflow version for this namespace.
infrastructure/serving/deploy.sh dev "$repo@$digest" --set-string "model.version=$version"
infrastructure/serving/smoke.sh dev
kubectl -n dev port-forward service/credit-risk-ui 8501:8501
```

Open [Streamlit](http://127.0.0.1:8501). The tunnel ends when you stop
kubectl. No load balancer is created. The API only accepts ordinary pod
traffic from this release's UI. The startup and readiness checks use
`/predict/options` after model loading and `/_stcore/health` for Streamlit.
The smoke test sends a synthetic application from the UI pod to FastAPI.

## Releases and promotion

Chart 0.3.0 requires an explicit positive model version. Use a matching
serving image on the first upgrade. Older images ignore `MODEL_VERSION`
and silently follow the alias. Local development still defaults to
`champion` when `MODEL_VERSION` is unset.

Record the image digest, chart version and loaded model URI per namespace
outside EKS before shutdown. Reuse that record when recreating the cluster.
Keep the registered versions and their source artifacts available.

Moving `champion` alone leaves existing and replacement Pods pinned.
For an existing 0.3.0 release, pass the approved version to Helm to promote
or roll back the model while retaining the image and Ingress settings.
A future promotion job can supply this number directly from MLflow.

```bash
version=2  # Example approved version
helm upgrade credit-risk infrastructure/serving/chart -n dev --reuse-values \
  --set-string "model.version=$version" --wait --timeout 8m
infrastructure/serving/verify-model.sh dev
infrastructure/serving/smoke.sh dev
helm history credit-risk -n dev
```

Only the API Pod template changes for a model-only upgrade. The lab uses
Recreate, so scoring pauses while the replacement starts. For a full
rollback to an earlier pinned release, use
`helm rollback credit-risk REVISION -n dev --wait`.

For a future prod release, review node capacity, authentication and MLflow
permissions first. Use a separate tracking endpoint via `trackingUri` or
explicitly extend the tracking chart's `servingNamespaces` list to include
prod. Install the same chart in prod with its own values file and promoted
digest. Helm maintains an independent revision history for each namespace.
Lab shutdown deletes both the releases and their cluster-local history.
