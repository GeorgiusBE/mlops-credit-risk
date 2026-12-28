#!/usr/bin/env bash
# Run from the repository root with the lab's AWS profile and kubeconfig.
set -euo pipefail
export AWS_REGION=eu-north-1
tf() { terraform -chdir=infrastructure/terraform output "$@"; }
cluster=$(tf -raw cluster_name)
endpoint=$(aws eks describe-cluster --name "$cluster" --query cluster.endpoint --output text)
if [[ "$endpoint" != "$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')" ]]; then
  echo "Select the kubeconfig for the Terraform cluster first." >&2
  exit 1
fi
repo=$(tf -raw tracking_repository_url)
digest=$(aws ecr describe-images --repository-name "${repo##*/}" \
  --image-ids "imageTag=${TRACKING_TAG:-3.18.0-6}" --query 'imageDetails[0].imageDigest' --output text)
[[ "$digest" =~ ^sha256:[a-f0-9]{64}$ ]]
kubectl apply -f infrastructure/kubernetes/mlflow-access.yaml
helm upgrade --install external-secrets external-secrets \
  --repo https://charts.external-secrets.io --version 3.0.0 \
  --namespace external-secrets --create-namespace \
  --values infrastructure/tracking/external-secrets.yaml --wait --timeout 5m
kubectl wait --for=condition=Established --timeout=60s \
  crd/secretstores.external-secrets.io crd/externalsecrets.external-secrets.io
tf -json mlflow | helm upgrade --install mlflow infrastructure/tracking/chart \
  --namespace mlflow --values - --set-string "image=$repo@$digest" --wait --timeout 8m
kubectl -n mlflow wait --for=condition=Ready --timeout=120s \
  secretstore/mlflow-aws externalsecret/mlflow-postgres
