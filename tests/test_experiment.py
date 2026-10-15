import json

import numpy as np
import pandas as pd
import pytest

from fraud.data import COLUMNS, features, snapshot, split
from fraud.metrics import evaluate
from fraud.run import experiment
from fraud.scoring import load_scorer, save_scorer, top_indices
from fraud.train import fit_candidate


def synthetic(n=2000):
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(n, len(COLUMNS))), columns=COLUMNS)
    df.Time = np.arange(n)
    df.Amount = rng.uniform(0, 100, n)
    df.Class = (df.V1 > 1).astype(int)
    return df


def test_ties_and_features():
    df = synthetic(10)
    df.loc[6, "Time"] = 5
    train, val, test = split(df.iloc[::-1])
    assert len(train) == 7
    assert train.Time.max() < val.Time.min() <= val.Time.max() < test.Time.min()
    x = features(train)
    assert x.shape == (7, 29)
    np.testing.assert_array_equal(x, features(train.assign(Time=1, Class=1)))
    np.testing.assert_allclose(x[:, -1], np.log1p(train.Amount))
    with pytest.raises(ValueError):
        split(df.assign(Time=1))


@pytest.mark.parametrize(
    ("col", "value"),
    [("Time", -1.0), ("Time", 1.3), ("V1", np.nan), ("V2", np.inf), ("Class", 3), ("Amount", -1.0)],
)
def test_bad_row(col, value):
    df = synthetic(100).astype(float)
    df.loc[0, col] = value
    with pytest.raises(ValueError):
        split(df)


def test_integrity(tmp_path):
    p = tmp_path / "corrupt.csv"
    p.write_text("invalid")
    with pytest.raises(ValueError, match="checksum"):
        snapshot(p)


def test_budget_and_ties():
    assert top_indices(np.zeros(199)).size == 0
    assert top_indices(np.zeros(200)).tolist() == [0]
    scores = np.zeros(400)
    scores[:3] = [0.8, 0.9, 0.8]
    df = synthetic(400).assign(Class=0)
    df.loc[[0, 2], "Class"] = 1
    metrics, selected = evaluate(df, scores)
    assert metrics == {
        "n": 400,
        "k": 2,
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "recall": 0.5,
        "precision": 0.5,
        "ap": pytest.approx(2 / 3),
    }
    assert np.flatnonzero(selected).tolist() == [0, 1]
    _, reverse = evaluate(df.iloc[::-1], scores[::-1])
    assert np.array_equal(reverse[::-1], selected)
    assert evaluate(df.assign(Class=0), scores)[0]["ap"] is None
    assert evaluate(df.iloc[:100], scores[:100])[0]["precision"] is None


@pytest.mark.parametrize("name", ["LR", "CatBoost balanced"])
def test_exports(name, tmp_path):
    train, val, _ = split(synthetic())
    model = fit_candidate(name, train, {"iterations": 4})
    save_scorer(model, name, tmp_path)
    np.testing.assert_allclose(
        load_scorer(tmp_path)(val), model.predict_proba(features(val))[:, 1], atol=1e-10
    )
    meta = tmp_path / "model.json"
    meta.write_text(json.dumps({"name": name, "sha256": "wrong"}))
    with pytest.raises(ValueError):
        load_scorer(tmp_path)


def test_pipeline(tmp_path):
    reports = tmp_path / "report"
    result = experiment(synthetic(), tmp_path / "artifacts", reports, {"iterations": 5})
    assert result == json.loads((reports / "results.json").read_text())
    assert len(result["validation"]) == 4 and len(result["test"]) == 2
    assert result["winner"] in result["test"]
    assert (reports / "performance.png").stat().st_size > 1000
    for name, row in result["test"].items():
        assert row["tp"] + row["fp"] == 2
        assert row["tp"] + row["fn"] == sum(result["overlap"].values())
        for field in ("n", "tp", "fp", "fn"):
            assert sum(b[field] for b in result["errors"][name]) == row[field]


def test_no_fraud_in_test_period(tmp_path):
    df = synthetic()
    df.loc[df.Time >= 1600, "Class"] = 0
    result = experiment(df, tmp_path / "artifacts", tmp_path / "report", {"iterations": 4})
    for row in result["test"].values():
        assert row["ap"] is None and row["recall"] is None
        assert row["tp"] == 0 and row["precision"] == 0


def test_invalid_manifest(tmp_path):
    (tmp_path / "model.json").write_text("{}")
    with pytest.raises(ValueError, match="metadata"):
        load_scorer(tmp_path)
