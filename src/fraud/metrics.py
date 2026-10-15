import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud.scoring import top_indices


def evaluate(df: pd.DataFrame, scores: np.ndarray) -> tuple[dict, np.ndarray]:
    actual = df.Class.to_numpy(dtype=bool)
    selected = np.zeros(len(df), dtype=bool)
    selected[top_indices(scores, df.index.to_numpy())] = True
    k = int(selected.sum())
    tp = int((actual & selected).sum())
    positives = int(actual.sum())
    return {
        "n": len(df),
        "k": k,
        "tp": tp,
        "fp": k - tp,
        "fn": positives - tp,
        "recall": tp / positives if positives and k else None,
        "precision": tp / k if k else None,
        "ap": float(average_precision_score(actual, scores)) if positives else None,
    }, selected


def errors(train: pd.DataFrame, test: pd.DataFrame, selected: np.ndarray) -> list[dict]:
    edges = np.unique(train.Amount.quantile([0.25, 0.5, 0.75, 0.99]).to_numpy())
    actual = test.Class.to_numpy(dtype=bool)
    bins = np.searchsorted(edges, test.Amount, side="left")
    bounds = ["−∞", *[f"{v:.2f}" for v in edges], "∞"]
    groups = []
    for i, (lo, hi) in enumerate(itertools.pairwise(bounds)):
        mask = bins == i
        groups.append(
            {
                "band": f"({lo}, {hi}]" if hi != "∞" else f"({lo}, ∞)",
                "n": int(mask.sum()),
                "tp": int((mask & actual & selected).sum()),
                "fp": int((mask & ~actual & selected).sum()),
                "fn": int((mask & actual & ~selected).sum()),
            }
        )
    return groups


def overlap(actual: np.ndarray, lr: np.ndarray, cb: np.ndarray) -> dict:
    return {
        "both": int((actual & lr & cb).sum()),
        "only_lr": int((actual & lr & ~cb).sum()),
        "only_cb": int((actual & ~lr & cb).sum()),
        "neither": int((actual & ~lr & ~cb).sum()),
    }
