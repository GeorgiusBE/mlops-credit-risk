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

From the repository root select a tested commit published by CI. The example
uses a known serving image. Both components run the same immutable digest.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
kubectl config current-context
repo=$(terraform -chdir=infrastructure/terraform output -raw repository_url)
digest=sha256:b053839839299160d9e1175e9e2b298af0f34fc8899ed81c95344347a59577ff
infrastructure/serving/deploy.sh dev "$repo@$digest"
infrastructure/serving/smoke.sh dev
kubectl -n dev port-forward service/credit-risk-ui 8501:8501
```

Open [Streamlit](http://127.0.0.1:8501). The tunnel ends when you stop
kubectl. No load balancer is created. The API only accepts ordinary pod
traffic from this release's UI. The startup and readiness checks use
`/predict/options` after model loading and `/_stcore/health` for Streamlit.
The smoke test sends a synthetic application from the UI pod to FastAPI.

## Releases and promotion

Save the deployment output with the Helm revision. It lists the running
image and the model version resolved by FastAPI. The default alias is
`credit-risk@champion`. A restarted API resolves that alias again.
For a repeatable release, create and retain a separate MLflow alias for
the selected version and pass `--set-string model.alias=<release-alias>`.
After a deliberate alias change, restart the API and repeat the smoke test.

```bash
helm history credit-risk -n dev
helm package infrastructure/serving/chart --destination /tmp
```

Bump Chart.yaml's version for chart changes. To roll back the Kubernetes
configuration use `helm rollback credit-risk REVISION -n dev --wait`.
If the alias moved, independently restore the desired MLflow version and
restart the API. Recreate updates interrupt service on the small lab worker.

For a future prod release, review node capacity, authentication and MLflow
permissions first. Use a separate tracking endpoint via `trackingUri` or
explicitly extend the tracking chart's `servingNamespaces` list to include
prod. Install the same chart in prod with its own values file and promoted
digest. Helm maintains an independent revision history for each namespace.
Lab shutdown deletes both the releases and their cluster-local history.
