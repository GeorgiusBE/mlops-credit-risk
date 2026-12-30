"""Test the orchestration contracts without connecting to AWS or production MLflow."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from orchestration import jobs, promotion


def test_metrics_report_deterioration_without_deciding_promotion():
    frame = pd.DataFrame({"case_id": np.arange(480), "target": [0, 1] * 240,
                          "WEEK_NUM": np.repeat(np.arange(92, 104), 40)})
    good = frame.target.to_numpy() * 0.8 + 0.1
    poor = np.full(len(good), 0.5)
    report = promotion.compare_scores(frame, poor, good)
    assert "passed" not in report and "checks" not in report
    assert report["delta"]["roc_auc"] == -0.5
    assert report["delta"]["brier"] > 0
    assert report["weekly_win_rate"] == 0
    with pytest.raises(ValueError, match="both outcomes"):
        promotion.compare_scores(frame.assign(target=frame.target.where(frame.WEEK_NUM != 92, 0)), good, poor)
    with pytest.raises(ValueError, match="Invalid predictions"):
        promotion.compare_scores(frame, good * np.nan, poor)
    with pytest.raises(ValueError, match="unique"):
        promotion.compare_scores(frame.assign(case_id=1), good, poor)


def test_unconfirmed_labels_never_load_data():
    with pytest.raises(ValueError, match="mature"):
        jobs.compare(None, {}, "a" * 32, 92, 105, False)


@pytest.mark.parametrize("first,last,error", [
    (77, 91, "development"),
    (78, 90, "same historical"),
    (92, 105, "Fresh weeks"),
])
def test_invalid_comparison_windows(monkeypatch, first, last, error):
    split = {"validation_end": 77, "test_start": 78, "test_end": 95}
    contract = {"context": {"configuration": {"split": split}}}
    monkeypatch.setattr(jobs.scoring, "read_model_input_metadata", lambda *args: contract)
    monkeypatch.setattr(jobs.scoring, "check_scoring_runtime", lambda *args: None)
    version = SimpleNamespace(status="READY", run_id="one")
    with pytest.raises(ValueError, match=error):
        promotion.compare_versions(None, [version, version], None, first, last)


def test_promotion_requires_saved_evidence_approval_and_unchanged_champion(monkeypatch):
    client = Mock()
    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"), data=SimpleNamespace(tags={"stage": "promotion_review"})
    )
    evidence = {"candidate": "2", "champion": "1"}
    report = {**evidence, "review_id": "a" * 32}
    monkeypatch.setattr(jobs.scoring, "read_json", lambda *args: evidence)
    assert not jobs.promote(client, report, "Reject")["promoted"]
    client.set_tag.assert_called_once_with(report["review_id"], "promotion", "rejected")
    with pytest.raises(ValueError, match="Explicit"):
        jobs.promote(client, report, None)
    client.get_model_version_by_alias.return_value.version = "3"
    with pytest.raises(ValueError, match="Champion changed"):
        jobs.promote(client, report, "Approve")
    with pytest.raises(ValueError, match="differs"):
        jobs.promote(client, {**report, "candidate": "9"}, "Approve")
    client.set_registered_model_alias.assert_not_called()
    client.get_model_version_by_alias.return_value.version = "1"
    assert jobs.promote(client, report, "Approve")["version"] == "2"
    client.set_registered_model_alias.assert_called_once_with("credit-risk", "champion", "2")


def test_snapshot_requires_completed_preparation():
    client = Mock()
    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(status="RUNNING"), data=SimpleNamespace(tags={"stage": "prepared_snapshot"})
    )
    with pytest.raises(ValueError, match="completed"):
        jobs.require_run(client, "a" * 32, "prepared_snapshot")
