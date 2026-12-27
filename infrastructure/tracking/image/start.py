"""Resolve the application login with EKS Pod Identity at startup."""

import json
import os
import sys

import boto3

secret = boto3.client("secretsmanager").get_secret_value(
    SecretId=os.environ["DB_SECRET"]
)
login = json.loads(secret["SecretString"])
if login["username"] != "mlflow":
    raise ValueError("Unexpected database user")

# libpq reads the password separately from the SQLAlchemy URL.
os.environ["PGPASSWORD"] = login["password"]
os.environ["MLFLOW_BACKEND_STORE_URI"] = (
    f"postgresql://mlflow@{os.environ['DB_HOST']}:5432/mlflow"
    "?sslmode=verify-full&sslrootcert=/etc/rds.pem"
)
os.execl(
    sys.executable,
    sys.executable,
    "-m",
    "mlflow",
    "server",
    "--host",
    "0.0.0.0",
    "--port",
    "5000",
    "--workers",
    "1",
    "--serve-artifacts",
    "--artifacts-destination",
    os.environ["ARTIFACTS_DESTINATION"],
    "--allowed-hosts",
    "localhost:*,127.0.0.1:*,mlflow:5000,mlflow.mlflow:5000,mlflow.mlflow.svc.cluster.local:5000",
)
