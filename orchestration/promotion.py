"""Score two frozen registry versions on exactly the same held-out applications."""
import json
from pathlib import Path

import duckdb
import numpy as np

from feature_selection.train_baseline import evaluate
from model_evaluation import evaluate_test as scoring

POLICY = json.loads(Path(__file__).with_name("promotion.json").read_text())


def compare_scores(frame, candidate, champion, policy=POLICY):
    if frame.case_id.isna().any() or not frame.case_id.is_unique:
        raise ValueError("Application IDs must be present and unique")
    if frame.target.isna().any() or set(frame.target) != {0, 1}:
        raise ValueError("Require observed binary outcomes")
    counts = frame.groupby(["WEEK_NUM", "target"]).size().unstack(fill_value=0)
    if len(counts) < policy["minimum_weeks"] or counts.min().min() < policy["minimum_per_class_per_week"]:
        raise ValueError("Insufficient weekly observations for promotion")
    metrics, weekly = {}, {}
    for label, probabilities in (("candidate", candidate), ("champion", champion)):
        p = np.asarray(probabilities)
        if p.shape != (len(frame),) or not np.all((p >= 0) & (p <= 1)):
            raise ValueError("Invalid predictions")
        scores, weeks = evaluate(frame.WEEK_NUM, frame.target, p)
        scores["brier"] = float(np.mean((frame.target.to_numpy() - p) ** 2))
        weekly[label] = weeks.gini.to_numpy()
        metrics[label] = scores
    new, old = metrics["candidate"], metrics["champion"]
    wins = float(np.mean(weekly["candidate"] > weekly["champion"]))
    checks = {
        "stability": new["gini_stability"] - old["gini_stability"] >= policy["minimum_stability_gain"],
        "auc": old["roc_auc"] - new["roc_auc"] <= policy["maximum_auc_loss"],
        "brier": new["brier"] - old["brier"] <= policy["maximum_brier_increase"],
        "weekly_wins": wins >= policy["minimum_weekly_win_rate"],
        "worst_week": float(min(weekly["champion"]) - min(weekly["candidate"])) <= policy["maximum_worst_week_loss"],
    }
    return {"metrics": metrics, "policy": policy, "weekly_win_rate": wins,
            "checks": checks, "passed": all(checks.values()), "cases": len(frame)}


def compare_versions(client, versions, directory, first, last):
    contracts = []
    for version in versions:
        if version.status != "READY" or not version.run_id:
            raise ValueError("Both registered models must be ready with source runs")
        frozen = scoring.read_model_input_metadata(client, version.run_id)
        scoring.check_scoring_runtime(frozen)
        split = frozen["context"]["configuration"]["split"]
        if first <= max(91, split["validation_end"], split["test_end"]) or last < first:
            raise ValueError("Use a fresh period beyond both development and historical test windows")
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
    return compare_scores(frame, *scores)
