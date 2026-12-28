#!/usr/bin/env bash
# Use the same in-cluster DNS and network path as the Streamlit app.
set -euo pipefail
namespace=${1:?Usage: smoke.sh dev|prod}
kubectl -n "$namespace" exec -i deployment/credit-risk-ui -- python - <<'PY'
import os
import requests

api = os.environ["PREDICTION_API_URL"]
ui = requests.get("http://127.0.0.1:8501/_stcore/health", timeout=5)
ui.raise_for_status()
if ui.text.strip() != "ok":
    raise RuntimeError("Streamlit is unhealthy")
options = requests.get(f"{api}/predict/options", timeout=5)
options.raise_for_status()
response = requests.post(f"{api}/predict", timeout=20, json={
    "decision_date": "2026-10-01",
    "credit_amount": 20000,
    "annuity_amount": None,
    "employment_industry": None,
    "income_type": "EMPLOYED",
    "main_occupation_income": 100000,
    "employment_start_date": None,
})
response.raise_for_status()
probability = response.json()["default_probability"]
if not 0 <= probability <= 1:
    raise ValueError("Invalid default probability")
print(f"Streamlit healthy. FastAPI default probability: {probability:.12f}")
PY
