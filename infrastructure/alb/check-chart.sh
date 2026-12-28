#!/usr/bin/env bash
# Offline Helm regression checks. Use documentation-only example addresses.
set -euo pipefail
chart=infrastructure/serving/chart
values=(--set-string "image=example.invalid/app@sha256:$(printf '%064d' 0)")
for version in "" 0 -1 champion 1.5; do
  if helm template credit-risk "$chart" "${values[@]}" --set-string "model.version=$version" >/dev/null 2>&1; then
    echo "Unexpectedly accepted model version '$version'." >&2
    exit 1
  fi
done
values+=(--set-string model.version=12)
helm lint "$chart" --strict "${values[@]}"
private=$(helm template credit-risk "$chart" "${values[@]}")
[[ $(grep -c 'name: MODEL_VERSION' <<<"$private") == 1 && "$private" != *MODEL_ALIAS* ]]
grep -A1 'name: MODEL_VERSION' <<<"$private" | grep -q 'value: "12"'
[[ "$private" != *"kind: Ingress"* && "$private" == *"ingress: []"* ]]
values+=(--set ingress.enabled=true --set-string ingress.certificateArn=example)
for cidr in "" "0.0.0.0/0" "192.0.2.0/24"; do
  if helm template credit-risk "$chart" "${values[@]}" --set-string "ingress.clientCidrs[0]=$cidr" >/dev/null 2>&1; then
    echo "Unexpectedly accepted '$cidr'." >&2
    exit 1
  fi
done
values+=(--set-string "ingress.clientCidrs[0]=192.0.2.1/32")
helm lint "$chart" --strict "${values[@]}"
public=$(helm template credit-risk "$chart" "${values[@]}" -s templates/ingress.yaml)
[[ "$public" == *'name: credit-risk-ui'* && "$public" == *'number: 8501'* ]]
[[ "$public" != *"credit-risk-api"* && "$public" == *'"HTTPS":443'* ]]
[[ "$public" == *'inbound-cidrs: "192.0.2.1/32"'* ]]
echo "Ingress checks passed"
