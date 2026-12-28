# Private lab with an internet-facing Streamlit endpoint

The serving chart defaults to private access. Enabling Ingress creates an
internet-facing ALB in the two public subnets. The controller registers
Streamlit pod IPs on port 8501 and checks `/_stcore/health`. Only HTTPS 443
is exposed. The ALB terminates TLS and forwards HTTP and WebSocket traffic
inside the VPC. Streamlit uses the private FastAPI Service. FastAPI and
MLflow have no Ingress.

The controller manages the frontend security group using the allowed client
addresses. The UI NetworkPolicy allows traffic from the public subnet ranges
on port 8501. Update these ranges if the VPC layout changes. The API policy
continues to allow only UI pods from the same Helm release. No Route 53
hosted zone is required.

## Start the dev endpoint

Use the [shared lab](shared-vpc-eks.md) with compute enabled. Terraform
installs the IAM role, policy and EKS Pod Identity association for the
controller. Refresh kubeconfig, [deploy MLflow](mlflow-storage.md) and run
from the repository root with the matching AWS profile and cluster context.
The controller chart and its adapted IAM policy are pinned to v3.8.0.
Review CRD upgrades before changing the controller version.

```bash
export AWS_PROFILE=credit-risk AWS_REGION=eu-north-1
infrastructure/alb/install.sh
repo=$(terraform -chdir=infrastructure/terraform output -raw repository_url)
# Use a master commit published by CI that includes MODEL_VERSION support.
digest=$(aws ecr describe-images --repository-name credit-risk-app \
  --image-ids "imageTag=$(git rev-parse HEAD)" --query 'imageDetails[0].imageDigest' --output text)
version=1  # Replace with the approved MLflow version for this namespace.
cert=$(infrastructure/alb/dev-certificate.sh)
ip=$(curl -4fsS https://checkip.amazonaws.com)
infrastructure/serving/deploy.sh dev "$repo@$digest" --set-string "model.version=$version" \
  --set ingress.enabled=true --set-string "ingress.certificateArn=$cert" \
  --set-string "ingress.clientCidrs[0]=$ip/32"
kubectl -n dev wait --for=jsonpath='{.status.loadBalancer.ingress[0].hostname}' ingress/credit-risk-ui --timeout=5m
host=$(kubectl -n dev get ingress credit-risk-ui -o jsonpath='{.status.loadBalancer.ingress[0].hostname}')
infrastructure/alb/dev-certificate.sh "$cert"
aws acm get-certificate --certificate-arn "$cert" --query Certificate --output text > /tmp/streamlit-dev.pem
curl --cacert /tmp/streamlit-dev.pem "https://$host/_stcore/health"
infrastructure/serving/smoke.sh dev
```

The first certificate is a placeholder. Once the ALB has a DNS name the
script replaces the certificate at the same ARN with a 30-day self-signed
certificate containing that hostname. Allow time for DNS, certificate
propagation and target health checks. Keep the ARN for renewal. Run the
second certificate command again after a hostname change or before expiry.
The private key exists only in a temporary directory during import.

Use synthetic data only. This setup has no user login. Browsers will warn
about the self-signed certificate. Verify its SHA-256 fingerprint against
the certificate retrieved from ACM. For general use, configure a domain,
trusted certificate and authentication. Specify additional approved IPv4
addresses as separate `ingress.clientCidrs` entries and reapply the release.
Never put private keys in Helm values.

## Shutdown

ALB capacity, public IPv4 and traffic can incur charges. The Ingress is
owned by Helm and the controller, outside Terraform state. Before switching
off compute, run the following with the active lab kubeconfig.

```bash
infrastructure/alb/remove-dev.sh
kubectl get ingress -A
aws elbv2 describe-load-balancers --query 'LoadBalancers[].DNSName'
```

If cleanup fails, keep the controller and its IAM role running until the
ALB is removed. Delete the imported dev certificate with
`aws acm delete-certificate --certificate-arn "$cert"` when no longer used.
Then follow the [shutdown procedure](shared-vpc-eks.md#shut-down-and-restart-the-lab).
