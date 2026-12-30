"""Offline Airflow import, serialization, task dependency and worker identity checks."""
import inspect
import sys
from unittest.mock import patch
from airflow.dag_processing.dagbag import DagBag
from airflow.serialization.serialized_objects import DagSerialization

bag = DagBag(dag_folder=sys.argv[1])
assert not bag.import_errors, bag.import_errors
expected = {
    "credit_risk_data_preparation": ["inspect_source", "prepare"],
    "credit_risk_feature_selection": ["screen", "review_groups", "joint", "review_joint", "temporal",
                                      "choose_features", "save_selection", "start_training"],
    "credit_risk_model_training": ["train", "evaluate_candidate", "register", "compare", "approval", "promote"],
}
assert set(bag.dags) == set(expected), bag.dags
for dag_id, tasks in expected.items():
    dag = bag.dags[dag_id]
    assert set(dag.task_ids) == set(tasks)
    for start, end in zip(tasks, tasks[1:]):
        assert start in dag.get_task(end).upstream_task_ids, (start, end)
    DagSerialization.to_dict(dag)
    for task in dag.tasks:
        pod = task.executor_config.get("pod_override")
        if pod:
            # Airflow injects the entire execution context into **kwargs.
            parameters = inspect.signature(task.python_callable).parameters
            assert list(parameters) == ["operation", "inputs"]
            assert parameters["inputs"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            assert isinstance(task.op_args[1], dict)
            assert pod.spec.service_account_name == ("dvc-writer" if task.task_id == "prepare" else "dvc-reader")
    print(dag_id, len(tasks), "tasks")

# Even a lower AUC must reach a human. Exercise the actual TaskFlow callable.
approval = bag.dags["credit_risk_model_training"].get_task("approval").python_callable
report = {
    "candidate": "2", "champion": "1", "strategy": "shared_holdout",
    "first": 78, "last": 91, "cases": 1000, "weekly_win_rate": 0.25,
    "review_id": "a" * 32, "feature_counts": {"champion": 17, "candidate": 25},
    "metrics": {"champion": {"roc_auc": 0.8}, "candidate": {"roc_auc": 0.7}},
    "delta": {"roc_auc": -0.1},
}
for choice in ("Approve", "Reject"):
    with patch.object(inspect.getmodule(approval), "request_input",
                      return_value={"chosen_options": [choice]}) as prompt:
        assert approval(report) == choice
        assert "-0.10000" in prompt.call_args.kwargs["body"]
