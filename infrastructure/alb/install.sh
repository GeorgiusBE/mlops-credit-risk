#!/usr/bin/env bash
# Terraform creates the controller role and Pod Identity association.
set -euo pipefail
export AWS_REGION=eu-north-1
tf() { terraform -chdir=infrastructure/terraform output -raw "$1"; }
cluster=$(tf cluster_name)
endpoint=$(aws eks describe-cluster --name "$cluster" --query cluster.endpoint --output text)
if [[ "$endpoint" != "$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')" ]]; then
  echo "Select the current lab cluster first." >&2
  exit 1
fi
helm upgrade --install aws-load-balancer-controller aws-load-balancer-controller \
  --repo https://aws.github.io/eks-charts --version 3.8.0 --namespace kube-system \
  --values infrastructure/alb/controller.yaml --set-string "clusterName=$cluster" \
  --set-string "region=$AWS_REGION" --set-string "vpcId=$(tf vpc_id)" \
  --wait --timeout 5m
kubectl -n kube-system rollout status deployment/aws-load-balancer-controller --timeout=90s
