"""Experiment tracking with MLflow.

Every training run is recorded as an MLflow run: the resolved config as parameters, metrics at
every evaluation, and the run's output files as artifacts. Runs go to MLflow's default local
store unless ``MLFLOW_TRACKING_URI`` points elsewhere; browse them with ``mlflow ui``.
Training scripts take ``--no-mlflow`` to skip tracking.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def flatten(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"train": {"lr": 0.1}}`` -> ``{"train.lr": 0.1}``."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


class Tracker:
    """A thin wrapper over MLflow, so training code does not import it directly and a disabled
    tracker costs nothing."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        if enabled:
            import mlflow

            self._mlflow = mlflow

    @contextmanager
    def run(
        self,
        experiment: str,
        run_name: str,
        params: dict[str, Any],
        tags: dict[str, str] | None = None,
    ) -> Iterator[Tracker]:
        """Starts a run, logging ``params`` (nested dicts are flattened). A run that raises is
        marked as failed."""
        if not self.enabled:
            yield self
            return
        self._mlflow.set_experiment(experiment)
        with self._mlflow.start_run(run_name=run_name, tags=tags):
            self._mlflow.log_params(flatten(params))
            yield self

    def log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        """Logs every finite number in ``metrics`` (nested dicts are flattened)."""
        if not self.enabled:
            return
        finite = {
            key: float(value)
            for key, value in flatten(metrics).items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        }
        if finite:
            self._mlflow.log_metrics(finite, step=step)

    def log_artifacts(self, *paths: str | Path) -> None:
        """Copies the given files, where they exist, into the run's artifacts."""
        if not self.enabled:
            return
        for path in paths:
            if Path(path).is_file():
                self._mlflow.log_artifact(str(path))


NO_TRACKING = Tracker(enabled=False)
