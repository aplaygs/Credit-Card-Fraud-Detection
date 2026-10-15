"""Reproduce the fixed protocol from the pinned CSV without notebook state."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool
from threadpoolctl import threadpool_limits

from fraud.data import FEATURES, SEED, SHA256, audit, features, snapshot, split
from fraud.metrics import errors, evaluate, overlap
from fraud.scoring import ARTIFACTS, load_scorer, save_scorer
from fraud.train import select_models


def write_json(path: Path, obj: dict) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def experiment(df: pd.DataFrame, local: Path, reports: Path, params: dict | None = None) -> dict:
    from fraud.plots import plot_results

    train, val, test = split(df)
    local.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    summary = audit(train, val, test)
    validation, models, winner = select_models(train, val, params)
    selection = {"winner": winner, "finalists": list(models), "validation": validation}
    save_scorer(models[winner], winner, local)
    np.testing.assert_allclose(
        load_scorer(local)(val), models[winner].predict_proba(features(val))[:, 1], atol=1e-10
    )
    write_json(local / "selection.json", selection)
    print("Selected on validation:", selection, flush=True)

    # SHAP on a reproducible training sample. Last column is the expected value.
    lr, cb = models
    sample = train.sample(min(2048, len(train)), random_state=SEED)
    values = models[cb].get_feature_importance(
        Pool(features(sample)), type="ShapValues", thread_count=4
    )
    shap = dict(zip(FEATURES, np.abs(values[:, :-1]).mean(axis=0).tolist(), strict=True))

    metrics, breakdown, masks, scores = {}, {}, {}, {}
    for name, model in models.items():
        scores[name] = model.predict_proba(features(test))[:, 1]
        metrics[name], masks[name] = evaluate(test, scores[name])
        breakdown[name] = errors(train, test, masks[name])
    actual = test.Class.to_numpy(dtype=bool)
    np.savez_compressed(
        local / "holdout.npz", y=actual, rows=test.index.to_numpy(), lr=scores[lr], cb=scores[cb]
    )
    report = {
        **selection,
        "test": metrics,
        "errors": breakdown,
        "eda": summary,
        "overlap": overlap(actual, masks[lr], masks[cb]),
        "shap": shap,
    }
    plot_results(reports, actual, scores, metrics, shap)
    write_json(reports / "results.json", report)
    return report


def main() -> None:
    with threadpool_limits(limits=2, user_api="blas"):
        report = experiment(snapshot(), ARTIFACTS, Path("reports"))
    print("Snapshot", SHA256, "Test", report["test"])


if __name__ == "__main__":
    main()
