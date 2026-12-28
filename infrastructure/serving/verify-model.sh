#!/usr/bin/env bash
# Verify every API replica against the pin in the Deployment's Pod template.
set -euo pipefail
namespace=${1:?Usage: verify-model.sh namespace}
k=(kubectl -n "$namespace")
deployment=deployment/credit-risk-api
"${k[@]}" rollout status "$deployment" --timeout=90s
env_path='.spec.template.spec.containers[0].env'
name=$("${k[@]}" get "$deployment" -o "jsonpath={${env_path}[?(@.name=='MODEL_NAME')].value}")
version=$("${k[@]}" get "$deployment" -o "jsonpath={${env_path}[?(@.name=='MODEL_VERSION')].value}")
[[ -n "$name" && "$version" =~ ^[1-9][0-9]*$ ]] || { echo "Missing model pin" >&2; exit 1; }
pods=$("${k[@]}" get pods -l app.kubernetes.io/instance=credit-risk,app.kubernetes.io/component=api -o name)
[[ -n "$pods" ]] || { echo "No API pods" >&2; exit 1; }
while read -r pod; do
  expected="models:/$name/$version"
  if ! "${k[@]}" logs "$pod" | awk '/Loaded models:\// {uri=$NF} END {exit uri != expected}' expected="$expected"; then
    echo "Could not verify $expected on $pod" >&2
    exit 1
  fi
  echo "$pod loaded $expected"
done <<<"$pods"
