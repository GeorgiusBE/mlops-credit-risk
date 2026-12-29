# /// script
# requires-python = ">=3.11"
# dependencies = ["psycopg[binary]==3.3.11"]
# ///
"""Initialize the private Airflow database via the same relay as MLflow."""
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import psycopg
from psycopg import sql

from bootstrap_mlflow import CA_URL, aws, login, relay


def bootstrap(connection, admin, app):
    with psycopg.connect(**connection, dbname="postgres", **admin, autocommit=True) as db:
        role = db.execute(
            "SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls "
            "FROM pg_roles WHERE rolname='airflow'"
        ).fetchone()
        if role is None:
            db.execute("CREATE ROLE airflow LOGIN")
        elif any(role):
            raise RuntimeError("Refusing to change a privileged role")
        verifier = db.pgconn.encrypt_password(app["password"].encode(), b"airflow", b"scram-sha-256")
        db.execute(sql.SQL("ALTER ROLE airflow PASSWORD {}").format(sql.Literal(verifier.decode())))
        if not db.execute("SELECT 1 FROM pg_database WHERE datname='airflow'").fetchone():
            db.execute("CREATE DATABASE airflow")
        db.execute("REVOKE ALL ON DATABASE airflow FROM PUBLIC")
        db.execute("GRANT CONNECT, TEMP, CREATE ON DATABASE airflow TO airflow")
    with psycopg.connect(**connection, dbname="airflow", **admin) as db:
        db.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        db.execute("GRANT USAGE, CREATE ON SCHEMA public TO airflow")
    with psycopg.connect(**connection, dbname="airflow", **app) as db:
        db.execute("CREATE TABLE public.bootstrap_probe (id integer)")
        db.rollback()


if __name__ == "__main__":
    settings = json.loads(subprocess.check_output(
        ["terraform", "-chdir=infrastructure/terraform", "output", "-json", "airflow"]
    ))
    instance = aws("rds", "describe-db-instances", "--db-instance-identifier",
                   "credit-risk-mlflow")["DBInstances"][0]
    host = instance["Endpoint"]["Address"]
    if host != settings["host"]:
        raise RuntimeError("Database does not match Terraform")
    with tempfile.TemporaryDirectory() as tmp:
        ca = Path(tmp) / "ca.pem"
        with urllib.request.urlopen(CA_URL, timeout=20) as response:
            ca.write_bytes(response.read())
        with relay(host) as port:
            bootstrap(dict(host=host, hostaddr="127.0.0.1", port=port, sslmode="verify-full",
                           sslrootcert=str(ca), connect_timeout=10),
                      login(instance["MasterUserSecret"]["SecretArn"], "mlflow_admin"),
                      login(settings["secret"], "airflow"))
