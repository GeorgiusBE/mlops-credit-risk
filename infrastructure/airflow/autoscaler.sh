#!/usr/bin/env bash
# Manage only the 0-1 training ASG, never the general worker group.
set -euo pipefail
export AWS_REGION=eu-north-1
tf() { terraform -chdir=infrastructure/terraform output "$@"; }
endpoint=$(aws eks describe-cluster --name "$(tf -raw cluster_name)" --query cluster.endpoint --output text)
[[ "$endpoint" == "$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')" ]] || exit 1
asg=$(tf -raw training_asg)
[[ "$asg" == eks-credit-risk-training-* ]]
helm upgrade --install cluster-autoscaler cluster-autoscaler \
  --repo https://kubernetes.github.io/autoscaler --version 9.61.0 -n kube-system \
  --set awsRegion=eu-north-1 --set rbac.serviceAccount.name=cluster-autoscaler \
  --set-string "autoscalingGroups[0].name=$asg" \
  --set 'autoscalingGroups[0].minSize=0,autoscalingGroups[0].maxSize=1' \
  --set extraArgs.scale-down-delay-after-add=3m --set extraArgs.scale-down-unneeded-time=3m \
  --wait --timeout 5m
