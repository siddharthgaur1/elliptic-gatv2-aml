"""The Random Forest baseline: what it trains on, what it is scored on, and what it saves.

No dataset: `load_data` is replaced by a small graph whose features give the label away.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch

from src import baselines
from src.data import ILLICIT


def _graph(seed=0):
    """60 fit, 20 val, 20 test and 20 unlabelled nodes."""
    n = 120
    y = (torch.arange(n) % 2 == 0).long() * ILLICIT
    x = torch.randn(n, 4, generator=torch.Generator().manual_seed(seed)) + y[:, None] * 20
    index = torch.arange(n)
    return SimpleNamespace(
        x=x,
        y=y,
        fit_mask=index < 60,
        val_mask=(index >= 60) & (index < 80),
        test_mask=(index >= 80) & (index < 100),
    )


@pytest.fixture
def graph(monkeypatch):
    data = _graph()
    monkeypatch.setattr(baselines, "load_data", lambda root, seed: (None, data))
    return data


def _train(tmp_path, **kwargs):
    return baselines.train_rf(n_estimators=10, out_dir=tmp_path, verbose=False, **kwargs)


def test_it_trains_on_fit_and_val_nodes_only(graph, tmp_path, monkeypatch):
    seen = {}
    real_fit = baselines.RandomForestClassifier.fit

    def spy(self, x, y):
        seen["x"] = x
        return real_fit(self, x, y)

    monkeypatch.setattr(baselines.RandomForestClassifier, "fit", spy)
    _train(tmp_path)
    np.testing.assert_array_equal(seen["x"], graph.x[:80].numpy())


def test_scores_come_from_the_test_nodes_only(graph, tmp_path):
    """Flip the labels of the test nodes alone: a perfect score must become zero."""
    assert _train(tmp_path)[2]["test_metrics"]["illicit_f1"] == 1.0
    graph.y[graph.test_mask] = 1 - graph.y[graph.test_mask]
    assert _train(tmp_path)[2]["test_metrics"]["illicit_f1"] == 0.0


def test_precision_and_recall_are_those_of_the_illicit_class(graph, tmp_path):
    """Give half of the illicit test nodes the features of a licit one."""
    illicit = torch.nonzero(graph.test_mask & (graph.y == ILLICIT)).flatten()
    licit = torch.nonzero(graph.test_mask & (graph.y != ILLICIT)).flatten()
    graph.x[illicit[: len(illicit) // 2]] = graph.x[licit[0]].clone()
    metrics = _train(tmp_path)[2]["test_metrics"]
    assert metrics["illicit_precision"] == 1.0
    assert metrics["illicit_recall"] == 0.5


def test_the_saved_files_match_what_is_returned(graph, tmp_path):
    clf, _, run_info = _train(tmp_path, seed=3)
    assert json.loads((tmp_path / "rf_run.json").read_text()) == run_info
    assert run_info["seed"] == 3
    saved = joblib.load(tmp_path / "models" / "rf.joblib")
    np.testing.assert_array_equal(saved.predict(graph.x.numpy()), clf.predict(graph.x.numpy()))
