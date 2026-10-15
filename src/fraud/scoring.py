"""One ranking policy for offline evaluation and local batch scoring."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit

from fraud.data import digest, features

ARTIFACTS = Path("artifacts")


def top_indices(scores: np.ndarray, row_ids: np.ndarray | None = None) -> np.ndarray:
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    tie = np.arange(len(scores)) if row_ids is None else row_ids
    return np.lexsort((tie, -scores))[: len(scores) // 200]


def save_scorer(model: Any, name: str, folder: Path) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    if name.startswith("LR"):
        scaler, lr = model.steps[0][1], model.steps[1][1]
        path = folder / "lr.npz"
        np.savez(
            path, mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_[0], bias=lr.intercept_[0]
        )
    else:
        path = folder / "catboost.cbm"
        model.save_model(str(path))
    (folder / "model.json").write_text(json.dumps({"name": name, "sha256": digest(path)}))


def load_scorer(folder: Path = ARTIFACTS) -> Callable[[pd.DataFrame], np.ndarray]:
    """Only trusted, locally trained artifacts. Hash detects inconsistent exports."""
    metadata = json.loads((folder / "model.json").read_text())
    if (
        not isinstance(metadata, dict)
        or metadata.get("name") not in ("LR", "LR balanced", "CatBoost", "CatBoost balanced")
        or not isinstance(metadata.get("sha256"), str)
    ):
        raise ValueError("Invalid model metadata")
    linear = metadata["name"].startswith("LR")
    path = folder / ("lr.npz" if linear else "catboost.cbm")
    if digest(path) != metadata["sha256"]:
        raise ValueError("Model checksum mismatch")
    if linear:
        with np.load(path, allow_pickle=False) as data:
            mean, scale, coef, bias = (data[key] for key in ["mean", "scale", "coef", "bias"])
        return lambda df: expit(((features(df) - mean) / scale) @ coef + bias)
    model = CatBoostClassifier()
    model.load_model(str(path))
    return lambda df: model.predict_proba(features(df), thread_count=2)[:, 1]
