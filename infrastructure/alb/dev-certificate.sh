#!/usr/bin/env bash
# Create an initial dev-only ACM certificate, or reissue it for the assigned ALB hostname.
set -euo pipefail
umask 077
export AWS_REGION=eu-north-1
tmp=$(mktemp -d)
trap 'rm -- "$tmp/key.pem" "$tmp/cert.pem" "$tmp/openssl.log"; rmdir "$tmp"' EXIT
sans=DNS:streamlit.test
args=(--tags Key=Project,Value=mlops-credit-risk Key=Purpose,Value=streamlit-dev)
if [[ $# -gt 0 ]]; then
  arn=$1
  tag=$(aws acm list-tags-for-certificate --certificate-arn "$arn" \
    --query "Tags[?Key=='Purpose'].Value | [0]" --output text)
  [[ "$tag" == streamlit-dev ]] || { echo "Expected a streamlit-dev certificate." >&2; exit 1; }
  host=$(kubectl -n dev get ingress credit-risk-ui -o jsonpath='{.status.loadBalancer.ingress[0].hostname}')
  [[ "$host" =~ ^[a-zA-Z0-9-]+\.eu-north-1\.elb\.amazonaws\.com$ ]] || { echo "Wait for the dev ALB hostname." >&2; exit 1; }
  sans+=",DNS:$host"
  args=(--certificate-arn "$arn")
fi
openssl req -newkey rsa:2048 -nodes -x509 -sha256 -days 30 -subj /CN=streamlit.test \
  -addext "subjectAltName=$sans" -addext basicConstraints=critical,CA:FALSE \
  -addext extendedKeyUsage=serverAuth -addext keyUsage=critical,digitalSignature,keyEncipherment \
  -keyout "$tmp/key.pem" -out "$tmp/cert.pem" 2>"$tmp/openssl.log" || { cat "$tmp/openssl.log" >&2; exit 1; }
aws acm import-certificate --certificate "fileb://$tmp/cert.pem" --private-key "fileb://$tmp/key.pem" \
  "${args[@]}" --query CertificateArn --output text
