"""Model selection uses only training and validation periods."""

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud.data import SEED, features
from fraud.metrics import evaluate

CAT_PARAMS = {"depth": 6, "iterations": 300, "learning_rate": 0.08, "l2_leaf_reg": 3.0}


def fit_candidate(name: str, train: pd.DataFrame, params: dict | None = None) -> Any:
    x, y = features(train), train.Class.to_numpy(dtype=int)
    counts = np.bincount(y, minlength=2)
    if not counts.all():
        raise ValueError("Both classes required for training")
    weights = len(y) / (2 * counts) if name.endswith("balanced") else np.ones(2)
    model: Any
    if name.startswith("LR"):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1500, random_state=SEED, class_weight=dict(enumerate(weights))
            ),
        )
    else:
        model = CatBoostClassifier(
            **(CAT_PARAMS | (params or {})),
            loss_function="Logloss",
            class_weights=weights.tolist(),
            random_seed=SEED,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
    model.fit(x, y)
    return model


def key(metrics: dict) -> tuple[float, float]:
    if metrics["recall"] is None or metrics["ap"] is None:
        raise ValueError("Validation must include fraud and a non-empty queue")
    return metrics["recall"], metrics["ap"]


def select_models(
    train: pd.DataFrame, val: pd.DataFrame, params: dict | None = None
) -> tuple[dict, dict, str]:
    results: dict = {}
    finalists = {}
    # max() keeps the first result for a tie: unweighted, then LR across families.
    for family in ("LR", "CatBoost"):
        candidates = {}
        for name in (family, family + " balanced"):
            model = fit_candidate(name, train, params)
            scores = model.predict_proba(features(val))[:, 1]
            results[name], _ = evaluate(val, scores)
            candidates[name] = model
        best = max(candidates, key=lambda n: key(results[n]))
        finalists[best] = candidates[best]
    winner = max(finalists, key=lambda n: key(results[n]))
    return results, finalists, winner
