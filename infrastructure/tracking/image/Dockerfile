FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS packages
RUN pip install --only-binary=:all: --no-cache-dir --target /packages \
    mlflow==3.18.0 boto3==1.42.60 'psycopg[binary]==3.3.11'

FROM gcr.io/distroless/python3-debian13:nonroot@sha256:ea9e345788506e3b546f48ac256f461ab4c98bd08360878ae27fb1ec500304f0
COPY --from=packages /packages /packages
ADD --chmod=0444 --checksum=sha256:8d8dc42958c7b9351846609d552b4b38f3b19c92c9d4816b2f814fd148fe18be https://truststore.pki.rds.amazonaws.com/eu-north-1/eu-north-1-bundle.pem /etc/rds.pem
COPY --chmod=0444 start.py /opt/start.py
WORKDIR /tmp
ENV HOME=/tmp PYTHONPATH=/packages PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_TELEMETRY=true
USER 65532:65532
ENTRYPOINT ["/usr/bin/python3", "/opt/start.py"]
