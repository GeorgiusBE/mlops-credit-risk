#!/usr/bin/env bash
# Run from the repository root after MLflow and External Secrets are ready.
set -euo pipefail
export AWS_REGION=eu-north-1
tf() { terraform -chdir=infrastructure/terraform output "$@"; }
cluster=$(tf -raw cluster_name)
endpoint=$(aws eks describe-cluster --name "$cluster" --query cluster.endpoint --output text)
[[ "$endpoint" == "$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')" ]] || exit 1
repo=$(tf -json airflow | python3 -c 'import json,sys;print(json.load(sys.stdin)["repository"])')
host=$(tf -json airflow | python3 -c 'import json,sys;print(json.load(sys.stdin)["host"])')
digest=${1:?Pass the published Airflow image digest}
[[ "$digest" =~ ^sha256:[a-f0-9]{64}$ ]]
kubectl create namespace airflow --dry-run=client -o yaml | kubectl apply -f -
sed "s/DATABASE_HOST/$host/g" infrastructure/airflow/resources.yaml | kubectl apply -f -
kubectl -n airflow wait --for=condition=Ready --timeout=150s externalsecret/airflow-runtime
helm upgrade --install airflow airflow --repo https://airflow.apache.org --version 1.22.0 \
  -n airflow -f infrastructure/airflow/values.yaml \
  --set-string "defaultAirflowRepository=$repo" --set-string "defaultAirflowDigest=$digest" \
  --wait --timeout 12m
kubectl -n airflow get secret airflow-runtime -o jsonpath='{.data.admin}' | base64 -d | \
  kubectl -n airflow exec -i deploy/airflow-api-server -c api-server -- bash -ec '
    password=$(cat)
    airflow users create -u admin -f Lab -l Operator -r Admin -e admin@example.invalid -p "$password"
  '
