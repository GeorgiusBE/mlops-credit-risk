# Airflow on the shared lab

The [DAG definitions](../infrastructure/airflow/dags/credit_risk.py) use
Airflow 3.4.1 with KubernetesExecutor. The scheduler uses one worker Pod per
task, with one task running at a time across the lab. The Airflow image
includes the DAGs and a separate Poetry environment for the existing ML
runners. FastAPI, Streamlit and the MLflow server images stay unchanged.

## Operating the pipelines

**Start once.** Trigger DAG 1 manually, pass its snapshot ID to DAG 2,
then let DAG 2 start DAG 3. Check DAG 3's **Runs** before triggering it
yourself. The automatic run uses **30 trials**. None of the DAGs has a
cron schedule.

| Goal | Start here |
| --- | --- |
| Check connectivity without publishing data | [DAG 1](#dag-1-prepare-data) with `validate_only` enabled |
| Run the complete pipeline | [DAG 1](#dag-1-prepare-data) with `validate_only` disabled |
| Review features on an existing dataset | [DAG 2](#dag-2-review-features) with its snapshot ID |
| Retrain using already approved features | [DAG 3](#dag-3-train-and-review) with the matching pair of IDs |
| Recover from a stopped run | [Troubleshooting](#troubleshooting) |

### Connect to the lab

If compute is off, [restart the lab](shared-vpc-eks.md#shut-down-and-restart-the-lab)
and [restore the services](#provision-and-install) first. After cluster recreation,
refresh the kubeconfig even if the cluster name stayed the same.

In terminal 1, run the following from the repository root.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
export KUBECONFIG="$HOME/.kube/credit-risk"
aws eks update-kubeconfig --name credit-risk --alias credit-risk --kubeconfig "$KUBECONFIG"
kubectl get nodes -L workload
kubectl -n airflow port-forward svc/airflow-api-server 8080:8080
```

In terminal 2, start the MLflow tunnel.

```bash
export AWS_PROFILE=credit-risk KUBECONFIG="$HOME/.kube/credit-risk"
kubectl -n mlflow port-forward svc/mlflow 5000:5000
```

Keep both terminals open. Sign into [Airflow](http://localhost:8080) as
`admin` using the `admin` field of the `credit-risk/airflow/runtime` secret
in AWS Secrets Manager. In [MLflow](http://localhost:5000), open
**Experiments → credit-risk → Table**. Limit access to trusted reviewers.

In Airflow, check for existing runs and **Required Actions**. On first
installation unpause the three DAGs. In each run use **Graph** to follow
tasks. Select a task to inspect **Logs** and **XCom → return_value**.
Save the Airflow run ID separately from the MLflow IDs below.

### DAG 1. Prepare data

Trigger `credit_risk_data_preparation`. For a connectivity check, set
`validate_only` to true. This fetches a small DVC file and queries MLflow.
It produces no snapshot. For a full run leave it false.

1. `inspect_source` checks the input pointer and connectivity.
2. `prepare` pulls the raw data, processes it and pushes the engineered
   Parquet file and eligibility CSV to DVC storage in S3. Their small
   `.dvc` pointers are logged under the MLflow run's `processed/` artifacts.
3. Copy `snapshot` from the `prepare` return value. This is the **MLflow
   run ID** for the set of pointers. Each pointer contains a file hash.
   To recover the ID, search MLflow for `tags.stage = 'prepared_snapshot'`,
   match the run time and open the run's Overview.

The raw pointers are pinned in the Airflow image. Publish a new image to
change the raw revision. A full run leaves the Git pointers unchanged.

### DAG 2. Review features

Trigger `credit_risk_feature_selection` with the snapshot ID from DAG 1.
Use `bundled` only to restore the processed pointers packaged in the image.

At each **Required Actions** prompt, use the displayed MLflow study ID to
find the corresponding run. Open **Artifacts** before submitting your choice.

| Airflow task | MLflow artifact | Decision |
| --- | --- | --- |
| `review_groups` after `screen` | `ablation_comparison.json` | Choose at least two groups to experiment with removing. Two limits the number of combinations. |
| `review_joint` after `joint` | `combination_comparison.json` | Shortlist one or more configurations for temporal validation. |
| `choose_features` after `temporal` | `confirmation_summary.json` and `confirmation_by_window.json` | Choose one configuration or retain the full baseline with `all_eligible`. |

For temporal review, compare average improvement with worst-window
performance and the number of windows improved. A positive delta means
the configuration scored higher than the baseline on that metric.

**Submitting the last choice starts training.** `save_selection` logs
`approval.json` with the ordered features. Save both `snapshot` and
`approval` from its return value. `start_training` forwards them to DAG 3
without waiting for training to finish. A green DAG 2 confirms the handoff.
Check DAG 3 separately.

### DAG 3. Train and review

Open `credit_risk_model_training` and inspect the automatically created run.
For a manual rerun, first check that no training run is running or queued.
Recover the approval in MLflow with `tags.stage = 'approved_features'`.
Use that run's ID as `approval` and its **snapshot tag** as `snapshot`.
Verify the feature list in `approval.json`. The approval ID identifies
a feature decision, separate from the final model promotion decision.

| Trigger field | Value for a short manual rerun |
| --- | --- |
| `snapshot` | Matching prepared dataset run ID |
| `approval` | Approved features run ID |
| `trials` | `5` for a short run, default `30`, allowed range 1–100 |
| `evaluation_snapshot` | Leave blank |
| `first_week`, `last_week`, `mature_labels` | Leave at 92, 105 and false. Ignored with a blank evaluation snapshot. |
| Run ID and note | Let Airflow generate the ID. Optionally record why you are rerunning. |

Using `bundled` for both IDs selects the packaged dataset and original
17-feature decision. Even a five-trial run trains and registers a real model.

`train` tunes and refits on development weeks 0–77. `evaluate_candidate`
scores the frozen model on weeks 78–91. `register` creates a candidate
version. `compare` scores both registered models before `approval` asks
for a human decision and `promote` records it.

Leave `evaluation_snapshot` empty to score both frozen versions on the same
applications from weeks 78–91 of the candidate snapshot. This is also the
default when feature selection triggers training. Both models must have that
holdout and must finish development before it starts. Keep feature engineering,
threshold selection and tuning on development weeks. Repeatedly adapting
models to the holdout makes its scores optimistic.

For a later period, provide an `evaluation_snapshot` run ID from DAG 1 and
a contiguous range from `first_week` to `last_week` beyond both test windows.
Confirm `mature_labels` only after outcomes have matured. These three fields
apply only when a separate snapshot is supplied.

Open **Required Actions** for the comparison. Differences are candidate minus
champion. Lower Brier score and log loss are better. Higher ROC AUC and Gini
are better. No performance threshold determines eligibility. Missing weeks,
invalid scores or unscorable weekly outcomes fail the comparison before review.
An initial champion must already exist.

**Reject** leaves the alias unchanged. **Approve** moves the MLflow
`champion` alias after rechecking the saved report and current champion.
Find `comparison.json` and the `promotion` decision tag on the MLflow
`promotion_review` run. Neither choice deploys a model.

Verify the result in **MLflow → Models → credit-risk**. The champion alias
should point to the approved version or remain unchanged after rejection.
A successful DAG can represent either decision. Record the candidate and
champion versions, review run ID and decision before [deploying with Helm](serving-helm.md).

### MLflow chart reference

Use scatter charts with both axes from the same type of run.

| Stage | X axis | Y axis |
| --- | --- | --- |
| Individual and joint removal | `validation_roc_auc` | `validation_gini_stability` |
| Temporal summary | `mean_delta_roc_auc` | `mean_delta_gini_stability` |
| Optuna trials | `mean_validation_roc_auc` | `mean_validation_gini_stability` |

Filter temporal results with `tags.stage = 'feature_selection_summary'`.
If a chart is empty, check that each selected run logged both metrics.

### Troubleshooting

- **UI unavailable** — Check the tunnel terminal and restart its command.
  Use the EKS kubeconfig above if the default context points to Minikube.
- **Pending task** — In a separate terminal using the same profile and
  kubeconfig, check `kubectl get nodes -L workload` and
  `kubectl -n airflow get pods`. Allow time for a training node to join.
  For prolonged waits inspect `kubectl -n airflow describe pod POD_NAME`.
- **Waiting for review** — Check Required Actions. The training node can
  scale to zero during review. Submit the decision once.
- **Accidental training run** — Select that specific DAG run and mark it
  failed. Pausing the DAG alone does not stop a running task. Verify the
  training Pod exits and downstream tasks did not run. Check MLflow for
  any already registered version or alias change before retrying.
- **Failed or interrupted task** — Capture logs before the Pod disappears.
  Check DVC publication, registry versions and the current champion before
  replaying tasks with side effects. A new training run starts a new
  Optuna study. If the champion changed during review, compare again
  against the current champion before approving.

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

For full lab shutdown follow the [shared shutdown guide](shared-vpc-eks.md#shut-down-and-restart-the-lab). Leave
`airflow_enabled = true` and change only `compute_enabled` to false.
The Airflow database, credentials and repository persist alongside
the existing durable resources. On restart reuse the same image, keys
and database. Verify pending approvals before re-enabling DAGs.
