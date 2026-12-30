"""Airflow 3.4 orchestration. No data access or ML imports during DAG parsing."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from airflow.providers.standard.operators.hitl import request_input
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, Param, get_current_context, task
from kubernetes.client import models as k8s

TRAINING = "credit_risk_model_training"
RUN_ID = "^[0-9a-f]{32}$"
SNAPSHOT = "^(bundled|[0-9a-f]{32})$"
COMMON = {"schedule": None, "catchup": False, "max_active_runs": 1, "tags": ["credit-risk"]}


def resources(*, writer=False, memory="2Gi", disk="6Gi"):
    return {"pod_override": k8s.V1Pod(
        metadata=k8s.V1ObjectMeta(labels={"credit-risk-workload": "training"}),
        spec=k8s.V1PodSpec(
            node_selector={"workload": "training"},
            tolerations=[k8s.V1Toleration(key="workload", operator="Equal", value="training", effect="NoSchedule")],
            service_account_name="dvc-writer" if writer else "dvc-reader",
            containers=[k8s.V1Container(name="base", resources=k8s.V1ResourceRequirements(
                requests={"cpu": "500m", "memory": memory, "ephemeral-storage": disk},
                limits={"cpu": "2", "memory": memory, "ephemeral-storage": disk},
            ))],
        ),
    )}


@task(multiple_outputs=False)
def job(operation, inputs):
    params = get_current_context()["params"]
    if operation == "prepare":
        inputs["validate_only"] = params["validate_only"]
    if operation == "train":
        inputs.update(trials=params["trials"])
    if operation == "compare":
        inputs.update(evaluation_snapshot=params["evaluation_snapshot"], first=params["first_week"],
                      last=params["last_week"], mature=params["mature_labels"])
    # The Airflow runtime and locked ML environment have separate dependencies.
    with TemporaryDirectory() as work:
        result = Path(work) / "result.json"
        subprocess.run(
            ["/opt/venv/bin/python", "-m", "orchestration.jobs", operation, str(result)],
            cwd="/opt/credit-risk", input=json.dumps(inputs), text=True, check=True,
            env={**os.environ, "PYTHONPATH": "/opt/credit-risk", "PYTHONNOUSERSITE": "1",
                 "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg"},
        )
        return json.loads(result.read_text())


def run(operation, *, memory="2Gi", disk="6Gi", writer=False, **inputs):
    return job.override(task_id=operation, executor_config=resources(
        memory=memory, disk=disk, writer=writer))(operation, inputs)


@task(multiple_outputs=False)
def review(study, subject, multiple, minimum=1):
    response = request_input(subject=subject, options=study["options"], multiple=multiple,
                             body=f"Review MLflow study {study['study']} before choosing.")
    if len(response["chosen_options"]) < minimum:
        raise ValueError(f"Select at least {minimum} options before continuing")
    return {**study, "choices": response["chosen_options"]}


@task(multiple_outputs=False)
def approval(report):
    lines = [
        f"{report['strategy']} · weeks {report['first']}–{report['last']} · {report['cases']} cases",
        f"Candidate weekly win rate {report['weekly_win_rate']:.1%}",
        f"MLflow review {report['review_id']}",
        "",
        "| Metric | Champion | Candidate | Candidate minus champion |",
        "| --- | ---: | ---: | ---: |",
    ]
    counts = report["feature_counts"]
    lines.append(f"| Features | {counts['champion']} | {counts['candidate']} | "
                 f"{counts['candidate'] - counts['champion']:+d} |")
    for metric, delta in report["delta"].items():
        old = report["metrics"]["champion"][metric]
        new = report["metrics"]["candidate"][metric]
        lines.append(f"| {metric} | {old:.5f} | {new:.5f} | {delta:+.5f} |")
    answer = request_input(
        subject=f"Promote credit-risk version {report['candidate']} over {report['champion']}?",
        options=["Approve", "Reject"], body="\n".join(lines),
    )
    return answer["chosen_options"][0]


with DAG("credit_risk_data_preparation", params={
    "validate_only": Param(False, type="boolean", description="Verify DVC and MLflow access without preprocessing"),
}, **COMMON) as preparation:
    source = run("inspect_source")
    run("prepare", source=source, writer=True, memory="6Gi", disk="24Gi")

with DAG("credit_risk_feature_selection", params={
    "snapshot": Param("bundled", type="string", pattern=SNAPSHOT),
}, **COMMON) as selection:
    screen = run("screen", snapshot="{{ params.snapshot }}", memory="6Gi")
    groups = review.override(task_id="review_groups")(screen, "Select at least two groups for joint removal", True, minimum=2)
    joint = run("joint", review=groups, memory="6Gi")
    shortlist = review.override(task_id="review_joint")(joint, "Select configurations for temporal validation", True)
    temporal = run("temporal", review=shortlist, memory="6Gi")
    chosen = review.override(task_id="choose_features")(temporal, "Choose the approved feature set", False)
    approved = run("save_selection", review=chosen)
    TriggerDagRunOperator(task_id="start_training", trigger_dag_id=TRAINING,
                          conf=approved, wait_for_completion=False)

with DAG(TRAINING, params={
    "snapshot": Param("bundled", type="string", pattern=SNAPSHOT),
    "approval": Param("bundled", type="string", pattern=SNAPSHOT),
    "trials": Param(30, type="integer", minimum=1, maximum=100),
    "evaluation_snapshot": Param(None, type=["null", "string"], pattern=RUN_ID,
                                 description="Leave blank for weeks 78–91. The next three fields apply only to a fresh snapshot."),
    "first_week": Param(92, type="integer", minimum=92),
    "last_week": Param(105, type="integer", minimum=92),
    "mature_labels": Param(False, type="boolean"),
}, **COMMON) as training:
    trained = run("train", snapshot="{{ params.snapshot }}", approval="{{ params.approval }}",
                  memory="6Gi")
    evaluated = run("evaluate_candidate", trained=trained, memory="6Gi")
    registered = run("register", trained=evaluated)
    report = run("compare", candidate=registered, memory="6Gi")
    run("promote", report=report, decision=approval(report))
