import math

import mlflow
import pytest

from cvit.tracking import NO_TRACKING, Tracker, flatten


def test_flatten_nests_with_dots():
    assert flatten({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {"a": 1, "b.c": 2, "b.d.e": 3}


def test_disabled_tracker_does_nothing(tmp_path):
    with NO_TRACKING.run("x", "y", {"a": 1}) as tracker:
        tracker.log_metrics({"m": 1.0}, step=1)
        tracker.log_artifacts(tmp_path / "missing.txt")


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    yield mlflow.tracking.MlflowClient(uri)
    mlflow.set_tracking_uri(None)


def test_run_logs_params_metrics_and_artifacts(store, tmp_path):
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}")
    tracker = Tracker()
    with tracker.run("test", "run-1", {"train": {"lr": 0.001}}, {"kind": "unit"}):
        tracker.log_metrics({"loss": 0.5, "eval": {"auc": 0.9}}, step=1)
        tracker.log_metrics({"loss": 0.25, "skipped": math.nan, "flag": True}, step=2)
        tracker.log_artifacts(artifact, tmp_path / "missing.txt")

    (run,) = store.search_runs([store.get_experiment_by_name("test").experiment_id])
    assert run.info.run_name == "run-1"
    assert run.info.status == "FINISHED"
    assert run.data.params == {"train.lr": "0.001"}
    assert run.data.tags["kind"] == "unit"
    assert run.data.metrics == {"loss": 0.25, "eval.auc": 0.9}
    assert [m.step for m in store.get_metric_history(run.info.run_id, "loss")] == [1, 2]
    assert [f.path for f in store.list_artifacts(run.info.run_id)] == ["metrics.json"]


def test_failed_run_is_marked_failed(store):
    with pytest.raises(RuntimeError), Tracker().run("test", "run-2", {}):
        raise RuntimeError("boom")
    (run,) = store.search_runs([store.get_experiment_by_name("test").experiment_id])
    assert run.info.status == "FAILED"
