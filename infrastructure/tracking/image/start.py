"""Start MLflow with the PostgreSQL login injected by Kubernetes."""

import os
import sys

if os.environ["PGUSER"] != "mlflow" or not os.environ["PGPASSWORD"]:
    raise ValueError("Invalid MLflow database login")

# libpq reads the password separately from the SQLAlchemy URL.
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
