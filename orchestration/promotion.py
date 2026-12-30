"""Score two frozen registry versions on exactly the same held-out applications."""

import duckdb
import numpy as np

from feature_selection.train_baseline import evaluate
from model_evaluation import evaluate_test as scoring


SHARED_HOLDOUT = (78, 91)


def compare_scores(frame, candidate, champion):
    if frame.case_id.isna().any() or not frame.case_id.is_unique:
        raise ValueError("Application IDs must be present and unique")
    if frame.target.isna().any() or set(frame.target) != {0, 1}:
        raise ValueError("Require observed binary outcomes")
    if (frame.groupby("WEEK_NUM").target.nunique() != 2).any():
        raise ValueError("Weekly Gini requires both outcomes in every week")
    metrics, weekly = {}, {}
    for label, probabilities in (("candidate", candidate), ("champion", champion)):
        p = np.asarray(probabilities)
        if p.shape != (len(frame),) or not np.all((p >= 0) & (p <= 1)):
            raise ValueError("Invalid predictions")
        scores, weeks = evaluate(frame.WEEK_NUM, frame.target, p)
        scores["brier"] = float(np.mean((frame.target.to_numpy() - p) ** 2))
        weekly[label] = weeks.gini.to_numpy()
        scores["worst_week_gini"] = float(weeks.gini.min())
        if not np.isfinite(list(scores.values())).all():
            raise ValueError("Missing or non-finite comparison metric")
        metrics[label] = scores
    new, old = metrics["candidate"], metrics["champion"]
    wins = float(np.mean(weekly["candidate"] > weekly["champion"]))
    return {"metrics": metrics, "weekly_win_rate": wins, "cases": len(frame),
            "delta": {key: new[key] - old[key] for key in new}}


def compare_versions(client, versions, directory, first, last):
    contracts = []
    for version in versions:
        if version.status != "READY" or not version.run_id:
            raise ValueError("Both registered models must be ready with source runs")
        frozen = scoring.read_model_input_metadata(client, version.run_id)
        scoring.check_scoring_runtime(frozen)
        split = frozen["context"]["configuration"]["split"]
        if first <= split["validation_end"] or last < first:
            raise ValueError("Evaluation must follow both models' development windows")
        if first == SHARED_HOLDOUT[0]:
            if (first, last) != (split["test_start"], split["test_end"]):
                raise ValueError("Both models must share the same historical holdout")
        elif first <= split["test_end"]:
            raise ValueError("Fresh weeks must follow both historical test windows")
        frozen["model_uri"] = f"models:/{version.name}/{version.version}"
        contracts.append(frozen)
    columns = list(dict.fromkeys(["case_id", "WEEK_NUM", "target"] + [
        feature for contract in contracts for feature in contract["features"]
    ]))
    with duckdb.connect(config={"threads": 2}) as db:
        frame = db.read_parquet(str(directory / "train_base_engineered.parquet")).filter(
            f"WEEK_NUM BETWEEN {int(first)} AND {int(last)}"
        ).select(*(duckdb.ColumnExpression(c) for c in columns)).df()
    if sorted(frame.WEEK_NUM.unique()) != list(range(first, last + 1)):
        raise ValueError("Missing evaluation weeks")
    scores = []
    for contract in contracts:
        model = scoring.load_frozen_booster(contract)
        features, _ = scoring.prepare_model_inputs(frame, contract)
        scores.append(scoring.predict_probabilities(model, features, 2))
    report = compare_scores(frame, *scores)
    report["feature_counts"] = {
        label: len(contract["features"])
        for label, contract in zip(("candidate", "champion"), contracts)
    }
    return report
