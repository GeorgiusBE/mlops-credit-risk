#!/usr/bin/env bash
# Run from the repository root against the selected Kubernetes context.
set -euo pipefail
namespace=${1:?Usage: deploy.sh dev|prod repository@sha256:digest [helm options]}
image=${2:?Provide the immutable serving image}
shift 2
case "$namespace" in dev|prod) ;; *) echo "Expected dev or prod" >&2; exit 2 ;; esac
kubectl config current-context
helm upgrade --install credit-risk infrastructure/serving/chart \
  --namespace "$namespace" --create-namespace --set-string "image=$image" \
  --wait --timeout 8m "$@"
kubectl -n "$namespace" rollout status deployment/credit-risk-api --timeout=90s
kubectl -n "$namespace" rollout status deployment/credit-risk-ui --timeout=90s
kubectl -n "$namespace" get pods -l app.kubernetes.io/instance=credit-risk \
  -o custom-columns='POD:.metadata.name,IMAGE:.status.containerStatuses[0].imageID'
kubectl -n "$namespace" logs -l app.kubernetes.io/instance=credit-risk,app.kubernetes.io/component=api \
  --prefix --tail=-1 | grep -F 'Loaded ' | grep -F 'models:/'
