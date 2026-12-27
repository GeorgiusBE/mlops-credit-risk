# /// script
# requires-python = ">=3.11"
# dependencies = ["psycopg[binary]==3.3.11"]
# ///
"""Bootstrap the PostgreSQL login through a temporary, loopback-only EKS relay."""

import json
import secrets
import subprocess
import tempfile
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import psycopg
from psycopg import sql

REGION = "eu-north-1"
CA_URL = f"https://truststore.pki.rds.amazonaws.com/{REGION}/{REGION}-bundle.pem"
SOCAT = "alpine/socat@sha256:c20bdf9720e300a0bf4995b28f795e45ff76ad1ad154a659e8e5f4e8e91e9ef6"


def aws(*args):
    return json.loads(
        subprocess.check_output(["aws", "--region", REGION, "--output", "json", *args])
    )


def login(arn, expected):
    value = aws("secretsmanager", "get-secret-value", "--secret-id", arn)
    credentials = json.loads(value["SecretString"])
    if credentials["username"] != expected:
        raise ValueError("Unexpected database username")
    return {"user": expected, "password": credentials["password"]}


@contextmanager
def relay(host):
    pod = "postgres-relay-" + secrets.token_hex(4)
    kubectl = ["kubectl", "-n", "mlflow"]
    overrides = {
        "spec": {"automountServiceAccountToken": False, "activeDeadlineSeconds": 300}
    }
    subprocess.run(
        [
            *kubectl,
            "run",
            pod,
            "--restart=Never",
            "--image",
            SOCAT,
            "--overrides",
            json.dumps(overrides),
            "--",
            "TCP-LISTEN:5432,bind=127.0.0.1,reuseaddr,fork",
            f"TCP:{host}:5432",
        ],
        check=True,
    )
    try:
        subprocess.run(
            [*kubectl, "wait", "--for=condition=Ready", f"pod/{pod}", "--timeout=120s"],
            check=True,
        )
        with subprocess.Popen(
            [*kubectl, "port-forward", pod, "--address=127.0.0.1", ":5432"],
            stdout=subprocess.PIPE,
            text=True,
        ) as forward:
            try:
                line = forward.stdout.readline()
                if not line.startswith("Forwarding from 127.0.0.1:"):
                    raise RuntimeError("Cannot forward the database port")
                yield int(line.split()[2].split(":")[1])
            finally:
                forward.terminate()
    finally:
        subprocess.run([*kubectl, "delete", "pod", pod, "--wait=false"], check=True)


def bootstrap(connection, admin, app):
    with psycopg.connect(**connection, **admin) as db:
        role = db.execute(
            "SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls "
            "FROM pg_roles WHERE rolname='mlflow'"
        ).fetchone()
        if role is None:
            db.execute("CREATE ROLE mlflow LOGIN")
        elif any(role):
            raise RuntimeError("Refusing to configure a privileged role")
        verifier = db.pgconn.encrypt_password(
            app["password"].encode(), b"mlflow", b"scram-sha-256"
        )
        db.execute(
            sql.SQL("ALTER ROLE mlflow PASSWORD {}").format(
                sql.Literal(verifier.decode())
            )
        )
        db.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        db.execute("GRANT CONNECT ON DATABASE mlflow TO mlflow")
        db.execute("GRANT USAGE, CREATE ON SCHEMA public TO mlflow")
    with psycopg.connect(**connection, **app) as db:
        db.execute("CREATE TABLE public.bootstrap_probe (id integer)")
        db.execute("INSERT INTO public.bootstrap_probe VALUES (1)")
        db.rollback()
    print("MLflow login and transactional schema write verified.")


def main():
    settings = json.loads(
        subprocess.check_output(
            [
                "terraform",
                "-chdir=infrastructure/terraform",
                "output",
                "-json",
                "mlflow",
            ]
        )
    )
    instance = aws(
        "rds", "describe-db-instances", "--db-instance-identifier", "credit-risk-mlflow"
    )["DBInstances"][0]
    host = instance["Endpoint"]["Address"]
    if host != settings["database_host"] or instance["DBName"] != "mlflow":
        raise RuntimeError("Database does not match Terraform")
    with tempfile.TemporaryDirectory() as tmp:
        ca = Path(tmp) / "ca.pem"
        with urllib.request.urlopen(CA_URL, timeout=20) as response:
            ca.write_bytes(response.read())
        with relay(host) as port:
            bootstrap(
                {
                    "host": host,
                    "hostaddr": "127.0.0.1",
                    "port": port,
                    "dbname": "mlflow",
                    "sslmode": "verify-full",
                    "sslrootcert": str(ca),
                    "connect_timeout": 10,
                },
                login(instance["MasterUserSecret"]["SecretArn"], "mlflow_admin"),
                login(settings["application_secret"], "mlflow"),
            )


if __name__ == "__main__":
    main()
