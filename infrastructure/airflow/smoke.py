"""Exercise the actual ML handoffs using a disposable local DVC remote and MLflow registry."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import pandas as pd

from orchestration import jobs

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    os.chdir(root)
    jobs.ROOT = root
    (root / ".dvc").mkdir()
    (root / ".dvc/config").write_text(f"""[core]
    no_scm = true
    analytics = false
    remote = s3
['remote "s3"']
    url = {root}/remote
""")
    path = jobs.DATA
    path.mkdir(parents=True)
    config = jobs.baseline.load_config(jobs.baseline.DEFAULT_CONFIG)
    groups = config["feature_groups"]
    features = [f for cols in groups.values() for f in cols]
    rng = np.random.default_rng(17)
    size = 92 * 48
    frame = pd.DataFrame(rng.normal(size=(size, len(features))), columns=features)
    frame["WEEK_NUM"] = np.arange(size) // 48
    frame["case_id"] = np.arange(size)
    frame["target"] = np.arange(size) % 2
    frame[features[0]] += frame.target
    frame.to_parquet(path / jobs.OUTPUTS[0], index=False)
    pd.DataFrame({"column_name": features, "role": "eligible"}).to_csv(path / jobs.OUTPUTS[1], index=False)
    jobs.dvc("add", *(str(path / n) for n in jobs.OUTPUTS))
    jobs.dvc("push")
    mlflow.set_tracking_uri(f"sqlite:///{root}/test.db")
    mlflow.set_experiment("credit-risk")
    client = mlflow.MlflowClient()

    def execute(operation, **kwargs):
        work = root / "pods" / operation
        work.mkdir(parents=True)
        os.chdir(work)
        print(f"Running {operation}", flush=True)
        return jobs.JOBS[operation](client, **kwargs)

    study = execute("screen", snapshot="bundled")
    study["choices"] = ["deposit_history", "debit_card_history"]
    study = execute("joint", review=study)
    study["choices"] = ["without_deposit_history"]
    study = execute("temporal", review=study)
    study["choices"] = ["without_deposit_history"]
    decision = execute("save_selection", review=study)
    trained = execute("train", **decision, trials=1)
    evaluated = execute("evaluate_candidate", trained=trained)
    registered = execute("register", trained=evaluated)
    client.set_registered_model_alias(jobs.MODEL, "champion", registered["candidate"])
    # Two versions of the same synthetic refit guarantee a tie.
    candidate = jobs.register(client, evaluated)
    report = execute("compare", candidate=candidate, evaluation_snapshot=None, first=92, last=105, mature=False)
    assert report["weekly_win_rate"] == 0 and report["cases"] == 14 * 48
    assert not execute("promote", report=report, decision="Reject")["promoted"]
    assert str(client.get_model_version_by_alias(jobs.MODEL, "champion").version) == registered["candidate"]
    assert client.get_run(report["review_id"]).data.tags["promotion"] == "rejected"
    os.chdir(root / "pods")
    Path("second-review").mkdir()
    os.chdir("second-review")
    report = jobs.compare(client, candidate, None, 92, 105, False)
    assert jobs.promote(client, report, "Approve")["promoted"]
    assert str(client.get_model_version_by_alias(jobs.MODEL, "champion").version) == candidate["candidate"]
    print("Synthetic workflow verified through shared holdout, rejection and approval.")
