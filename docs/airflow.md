# Airflow on the shared lab

The [DAG definitions](../infrastructure/airflow/dags/credit_risk.py) use
Airflow 3.4.1 with KubernetesExecutor. The scheduler uses one worker Pod per
task, with one task running at a time across the lab. The Airflow image
includes the DAGs and a separate Poetry environment for the existing ML
runners. FastAPI, Streamlit and the MLflow server images stay unchanged.

## Operating the pipelines

DAGs start paused and have no cron schedules. Unpause the training DAG
before approving features if you want its triggered run to execute.
Use the Airflow UI to supply parameters and answer Required Actions.
Only trusted reviewers should have access to the lab. The tracking service
accepts writes from the workflow Pods.

1. **credit_risk_data_preparation** runs manually. Set `validate_only` to
   true to test the S3 reader, the application runtime and MLflow without
   publishing. A normal run uses raw DVC pointers pinned in the image.
   It joins, cleans, engineers and validates in one Pod to keep large
   intermediate tables on ephemeral disk. The publisher pushes the two
   final objects to DVC and records their exact pointers in an MLflow
   `prepared_snapshot` run. Copy its run ID from the prepare task result.
   Existing Git pointers stay unchanged. Publish a new image to change
   the raw input revision.
2. **credit_risk_feature_selection** takes that ID as `snapshot` or uses
   `bundled` for the processed snapshot in Git. Inspect the MLflow study
   ID at each prompt. Select at least two groups after baseline and
   individual ablations, shortlist reduced sets after joint removal, then
   choose one of the temporally evaluated sets or the full baseline.
   The resulting MLflow `approved_features` run stores the ordered inputs.
   This DAG triggers training with the snapshot and approval IDs.
3. **credit_risk_model_training** also supports manual runs. Set
   `snapshot`, `approval` and `trials` (default 30). The bundled approval
   is the existing 17-feature human decision. Training runs sequential
   Optuna trials and refits on development weeks 0–77 in one Pod. A
   separate task evaluates the frozen refit on weeks 78–91. It registers
   an MLflow model version and never uses that historical score to select
   a champion. Use historical test evaluation only for a frozen candidate.

To compare, provide a separate `evaluation_snapshot` from DAG 1, set
`first_week` and `last_week` to a fresh contiguous period beyond both
models' reserved weeks and confirm `mature_labels` only once the outcome
window has elapsed. The current static dataset has no such period.
Missing fresh labels block promotion. Invalid inputs fail the task.
The [lab acceptance thresholds](../orchestration/promotion.json) check
sample support, stability, AUC, Brier score, weekly wins and worst-week
Gini. They are illustrative and require calibration before operational use.
Both models receive the same cases with their own frozen feature metadata.
A passing report requires human approval. The final task rechecks the
champion and records the new alias. It never calls Helm or GitHub.
Initial champion registration is a separate manual decision.

## Build and verify

Run from the repository root. Only DVC pointer files enter the image.
The local smoke test uses synthetic data, a temporary local DVC remote
and an isolated SQLite MLflow registry. No AWS credentials are required.

```bash
make test
PYTHONPATH="$PWD" .env/bin/python infrastructure/airflow/smoke.py
docker build -f infrastructure/airflow/Dockerfile -t credit-risk-airflow:lab .
docker run --rm --entrypoint python -e AIRFLOW__CORE__EXECUTOR=KubernetesExecutor \
  -v "$PWD/infrastructure/airflow/check_dags.py:/check.py:ro" \
  credit-risk-airflow:lab /check.py /opt/airflow/dags
```

## Provision and install

Follow the [shared lab](shared-vpc-eks.md) procedure with
`airflow_enabled = true` and `compute_enabled = true` in the ignored
`eks.tfvars`. Review the Terraform plan before applying. The training ASG
uses a dedicated workload label and taint. Cluster Autoscaler controls
only that group. It can create one on-demand m7i-flex.large when an ML Pod is
pending. The m7i-flex.large general node hosts the control services and human
review tasks. Both node groups use encrypted 50 GiB root disks.
These types are eligible on the current AWS Free plan. Heavy tasks have
a 6 GiB memory limit. Profile full datasets before relying on that budget.
The EKS control plane, NAT, general node, database, images, secrets,
storage and network usage can incur charges even with zero training nodes.

Select the matching cluster context and deploy [MLflow and External
Secrets](mlflow-storage.md) before installing Airflow. The database setup
uses a temporary relay and requires operator access to RDS credentials.
Run it on initial setup and after rotating the application password.
Never store these credentials in Helm values.
Airflow uses a separate namespace-scoped External Secrets controller.
Its Pod Identity role reads the Airflow runtime secret. The MLflow
controller keeps its own role and access to the MLflow secret.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
aws eks update-kubeconfig --name credit-risk
infrastructure/airflow/autoscaler.sh
infrastructure/tracking/deploy.sh
uv run infrastructure/bootstrap_airflow.py
repo=$(terraform -chdir=infrastructure/terraform output -json airflow | python3 -c 'import sys,json;print(json.load(sys.stdin)["repository"])')
aws ecr get-login-password | docker login --username AWS --password-stdin "${repo%/*}"
tag=$(git rev-parse HEAD)
docker tag credit-risk-airflow:lab "$repo:$tag"
docker push --platform linux/amd64 "$repo:$tag"
digest=$(aws ecr describe-images --repository-name credit-risk-airflow --image-ids "imageTag=$tag" --query 'imageDetails[0].imageDigest' --output text)
infrastructure/airflow/deploy.sh "$digest"
kubectl -n airflow port-forward service/airflow-api-server 8080:8080
```

Open [Airflow](http://127.0.0.1:8080) as `admin`. Use the `admin` field
of the AWS Secrets Manager secret `credit-risk/airflow/runtime`.
The UI has no public Ingress. The chart pins the image digest. Keep it
with your release record for cluster recreation.

## Idle capacity and shutdown

Check `kubectl get nodes -L workload` and the training ASG's desired and
actual counts. The autoscaler checks for unused nodes after a three-minute
delay and requires three minutes of unneeded time. Eviction, ASG termination
and startup take additional time. Avoid scheduling unrelated Pods with
the training toleration. Do not shut down during a running task. Task
workspaces, local Optuna databases and local Pod logs are ephemeral.
Keep MLflow results, DVC objects and Airflow metadata externally.

For full lab shutdown follow the shared shutdown guide. Leave
`airflow_enabled = true` and change only `compute_enabled` to false.
The Airflow database, credentials and repository persist alongside
the existing durable resources. On restart reuse the same image, keys
and database. Verify pending approvals before re-enabling DAGs.
