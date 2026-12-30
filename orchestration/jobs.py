"""Run one isolated ML task. Only small references cross the Airflow boundary."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import mlflow

from data_preprocessing.__main__ import main as preprocess
from feature_selection import confirm_features, select_features, train_baseline as baseline
from hyperparameter_tuning import tune
from model_evaluation import evaluate_test as scoring
from orchestration.promotion import SHARED_HOLDOUT, compare_versions

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("dataset/processed")
OUTPUTS = ("train_base_engineered.parquet", "model_feature_eligibility.csv")
MODEL = "credit-risk"


def dvc(*args):
    subprocess.run([sys.executable, "-m", "dvc", *args], check=True)


def workspace():
    # Only trusted code supplies paths and S3 configuration.
    Path(".dvc").mkdir()
    shutil.copy(ROOT / ".dvc/config", ".dvc/config")
    dvc("config", "core.no_scm", "true")
    DATA.mkdir(parents=True)


def inspect_source(client):
    """Probe read access and bind preprocessing to the checked input pointer."""
    workspace()
    raw = Path("dataset/raw")
    raw.mkdir()
    meta = raw / "feature_definitions.csv.dvc"
    shutil.copy(ROOT / meta, meta)
    dvc("pull", "-r", "s3", str(meta))
    if not (raw / "feature_definitions.csv").stat().st_size:
        raise ValueError("Empty feature definitions")
    client.search_experiments(max_results=1)
    return baseline.file_sha256(ROOT / raw / "train.dvc")


def prepare(client, source, validate_only=False):
    workspace()
    raw = Path("dataset/raw")
    raw.mkdir()
    for path in (ROOT / raw).glob("*.dvc"):
        shutil.copy(path, raw)
    if baseline.file_sha256(raw / "train.dvc") != source:
        raise ValueError("Raw data changed after validation")
    if validate_only:
        return {"validated": True}
    dvc("pull", "-r", "s3", str(raw / "train.dvc"))
    preprocess(["--raw-dir", str(raw.resolve()), "--processed-dir", str(DATA.resolve())])
    paths = [str(DATA / name) for name in OUTPUTS]
    dvc("add", *paths)
    dvc("push", "-r", "s3", *(p + ".dvc" for p in paths))
    mlflow.set_experiment("credit-risk")
    with mlflow.start_run(tags={"stage": "prepared_snapshot", "train_pointer_sha256": source}) as run:
        for meta in [*raw.glob("*.dvc"), *DATA.glob("*.dvc")]:
            mlflow.log_artifact(str(meta), meta.parent.name)
        return {"snapshot": run.info.run_id}


def require_run(client, run_id, stage):
    if not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("Expected an MLflow run ID")
    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.tags.get("stage") != stage:
        raise ValueError(f"Expected a completed {stage} run")
    return run


def restore(client, snapshot):
    import yaml

    workspace()
    if snapshot != "bundled":
        require_run(client, snapshot, "prepared_snapshot")
    for name in OUTPUTS:
        meta = name + ".dvc"
        path = (ROOT / DATA / meta if snapshot == "bundled" else
                Path(client.download_artifacts(snapshot, "processed/" + meta)))
        # Rebuild the pointer so artifacts cannot inject commands, paths or remotes.
        out, = yaml.safe_load(path.read_text())["outs"]
        if out["path"] != name or not re.fullmatch("[0-9a-f]{32}", out["md5"]):
            raise ValueError("Invalid DVC snapshot")
        (DATA / meta).write_text(yaml.safe_dump({"outs": [{
            "md5": out["md5"], "hash": "md5", "path": name, "size": int(out["size"])
        }]}))
    dvc("pull", "-r", "s3", *(str(DATA / (n + ".dvc")) for n in OUTPUTS))


def screen(client, snapshot):
    restore(client, snapshot)
    config = baseline.load_config(baseline.DEFAULT_CONFIG)
    study = select_features.main(["--processed-dir", str(DATA.resolve())])
    return {"snapshot": snapshot, "study": study["run_id"], "options": list(config["feature_groups"])}


def joint(client, review):
    restore(client, review["snapshot"])
    study = confirm_features.main([
        "--processed-dir", str(DATA.resolve()), "--stage", "joint",
        "--screening-study-id", review["study"], "--candidate-groups", *review["choices"],
    ])
    sets = scoring.read_json(client, study, "available_feature_sets.json")
    return {"snapshot": review["snapshot"], "study": study, "options": [s for s in sets if s != "all_eligible"]}


def temporal(client, review):
    restore(client, review["snapshot"])
    study = confirm_features.main([
        "--processed-dir", str(DATA.resolve()), "--stage", "temporal",
        "--joint-study-id", review["study"], "--candidates", *review["choices"],
    ])
    return {"snapshot": review["snapshot"], "study": study, "options": ["all_eligible", *review["choices"]]}


def save_selection(client, review):
    name, = review["choices"]
    sets = scoring.read_json(client, review["study"], "available_feature_sets.json")
    features = sets[name]["features"]
    decision = {
        "name": name, "selection_method": "human", "source_temporal_run_id": review["study"],
        "decided_on": datetime.now(timezone.utc).isoformat(), "reason": "Airflow feature review",
        "expected_feature_count": len(features),
        "excluded_features": [f for f in sets["all_eligible"]["features"] if f not in features],
    }
    with mlflow.start_run(tags={"stage": "approved_features", "snapshot": review["snapshot"]}) as run:
        mlflow.log_dict({"decision": decision, "features": features}, "approval.json")
        return {"snapshot": review["snapshot"], "approval": run.info.run_id}


def train(client, snapshot, approval, trials):
    restore(client, snapshot)
    config = baseline.load_config(tune.DEFAULT_CONFIG)
    if approval != "bundled":
        require_run(client, approval, "approved_features")
        saved = scoring.read_json(client, approval, "approval.json")
        config["feature_selection"] = saved["decision"]
        if tune.selected_features(config, DATA / OUTPUTS[1]) != saved["features"]:
            raise ValueError("Feature order changed since approval")
    config["dataset_snapshot"] = snapshot
    config["approval_id"] = approval
    result = tune.run_tuning(config, DATA, 2, mlflow.get_tracking_uri(), "credit-risk",
                             "airflow-" + os.urandom(8).hex(), Path("study.db"), trials)
    return {"snapshot": snapshot, "refit": result["run_id"]}


def evaluate_candidate(client, trained):
    restore(client, trained["snapshot"])
    scoring.evaluate_saved_model(trained["refit"], DATA, mlflow.get_tracking_uri(), lock_dir=Path("locks"))
    return trained


def register(client, trained):
    frozen = scoring.frozen_model(client, trained["refit"])
    version = mlflow.register_model(frozen["model_uri"], MODEL)
    if version.run_id != trained["refit"]:
        raise ValueError("Registered model did not retain its source run")
    return {**trained, "candidate": str(version.version)}


def compare(client, candidate, evaluation_snapshot, first, last, mature):
    if evaluation_snapshot is None:
        evaluation_snapshot = candidate["snapshot"]
        first, last = SHARED_HOLDOUT
        strategy = "shared_holdout"
    else:
        if not mature or first <= SHARED_HOLDOUT[1]:
            raise ValueError("Fresh comparisons require mature labels and weeks after 91")
        strategy = "fresh_holdout"
    restore(client, evaluation_snapshot)
    challenger = client.get_model_version(MODEL, candidate["candidate"])
    try:
        champion = client.get_model_version_by_alias(MODEL, "champion")
    except mlflow.exceptions.MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        raise ValueError("Initial champion requires separate bootstrap review") from exc
    report = compare_versions(client, (challenger, champion), DATA, first, last)
    report.update(strategy=strategy, candidate=candidate["candidate"], champion=str(champion.version),
                  evaluation_snapshot=evaluation_snapshot, first=first, last=last)
    with mlflow.start_run(tags={"stage": "promotion_review"}) as run:
        mlflow.log_dict(report, "comparison.json")
        return {**report, "review_id": run.info.run_id}


def promote(client, report, decision):
    if decision not in ("Approve", "Reject"):
        raise ValueError("Explicit reviewer decision required")
    require_run(client, report["review_id"], "promotion_review")
    saved = scoring.read_json(client, report["review_id"], "comparison.json")
    if saved != {k: v for k, v in report.items() if k != "review_id"}:
        raise ValueError("Review differs from the saved report")
    if decision == "Reject":
        client.set_tag(report["review_id"], "promotion", "rejected")
        return {"promoted": False}
    if str(client.get_model_version_by_alias(MODEL, "champion").version) != report["champion"]:
        raise ValueError("Champion changed during review")
    client.set_registered_model_alias(MODEL, "champion", report["candidate"])
    client.set_tag(report["review_id"], "promotion", "approved")
    return {"promoted": True, "model": MODEL, "version": report["candidate"]}


JOBS = {fn.__name__: fn for fn in (inspect_source, prepare, screen, joint, temporal, save_selection, train,
                                   evaluate_candidate, register, compare, promote)}


if __name__ == "__main__":
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    if sys.argv[1] not in ("inspect_source", "prepare"):
        mlflow.set_experiment("credit-risk")
    with TemporaryDirectory() as work:
        os.chdir(work)
        result = JOBS[sys.argv[1]](mlflow.MlflowClient(), **json.load(sys.stdin))
        Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))
