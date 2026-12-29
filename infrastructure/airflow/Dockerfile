# syntax=docker/dockerfile:1
FROM python:3.14.4-slim-trixie AS dependencies
WORKDIR /build

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install poetry==2.4.1 && python -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml poetry.lock ./
RUN --mount=type=cache,target=/root/.cache/pypoetry \
    poetry install --only main,data --no-root --no-interaction

FROM apache/airflow:3.4.1-python3.14@sha256:39382c8297b4d34f229f662392fea7714a47b33c380dc78e3f437b50647a716c
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=dependencies /opt/venv /opt/venv
ADD --chmod=0444 --checksum=sha256:8d8dc42958c7b9351846609d552b4b38f3b19c92c9d4816b2f814fd148fe18be https://truststore.pki.rds.amazonaws.com/eu-north-1/eu-north-1-bundle.pem /etc/rds.pem
COPY pyproject.toml poetry.lock /opt/credit-risk/
COPY data_preprocessing/ /opt/credit-risk/data_preprocessing/
COPY feature_selection/ /opt/credit-risk/feature_selection/
COPY hyperparameter_tuning/ /opt/credit-risk/hyperparameter_tuning/
COPY model_evaluation/ /opt/credit-risk/model_evaluation/
COPY .dvc/config /opt/credit-risk/.dvc/config
COPY dataset/ /opt/credit-risk/dataset/
COPY orchestration/ /opt/credit-risk/orchestration/
COPY infrastructure/airflow/dags/ /opt/airflow/dags/
USER airflow
RUN /opt/venv/bin/python -c 'import dvc_s3, lightgbm, mlflow, optuna' && \
    python -c 'from airflow.providers.standard.operators.hitl import request_input; import kubernetes'
