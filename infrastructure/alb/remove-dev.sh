#!/usr/bin/env bash
# Run before destroying EKS, while the AWS Load Balancer Controller is still active.
set -euo pipefail
export AWS_REGION=eu-north-1
cluster=$(terraform -chdir=infrastructure/terraform output -raw cluster_name)
endpoint=$(aws eks describe-cluster --name "$cluster" --query cluster.endpoint --output text)
[[ "$endpoint" == "$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')" ]] || exit 1
host=$(kubectl get ingress credit-risk-ui -n dev -o jsonpath='{.status.loadBalancer.ingress[0].hostname}')
arn=$(aws elbv2 describe-load-balancers --query "LoadBalancers[?DNSName=='$host'].LoadBalancerArn | [0]" --output text)
helm uninstall credit-risk -n dev --wait --timeout 8m
if [[ -n "$host" && "$arn" != None ]]; then
  aws elbv2 wait load-balancers-deleted --load-balancer-arns "$arn"
fi
echo "Removed the dev serving release. Verify remaining Ingresses before shutting down EKS."
