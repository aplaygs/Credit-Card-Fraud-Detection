"""Load a pinned Worldline/ULB snapshot. Time is used only for the split."""

import hashlib
import ssl
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import certifi
import numpy as np
import pandas as pd

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
COLUMNS = ["Time", *FEATURES, "Class"]
SEED = 42


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(path: Path = Path("data/creditcard.csv")) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            source = Path(directory) / "download"
            context = ssl.create_default_context(cafile=certifi.where())
            with (
                urllib.request.urlopen(URL, timeout=90, context=context) as response,
                source.open("wb") as tmp,
            ):
                while chunk := response.read(1024 * 1024):
                    tmp.write(chunk)
                    if tmp.tell() > 151_000_000:
                        raise ValueError("Unexpected download size")
            if digest(source) != SHA256:
                raise ValueError("Download checksum mismatch")
            source.replace(path)
    if digest(path) != SHA256:
        raise ValueError("Unexpected dataset checksum")
    return pd.read_csv(path, dtype="float64")


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if list(df.columns) != COLUMNS or not all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes):
        raise ValueError("Invalid snapshot schema")
    if not np.isfinite(df.to_numpy()).all() or (df.Amount < 0).any():
        raise ValueError("Invalid values")
    if (df.Time < 0).any() or (df.Time % 1 != 0).any() or not df.Class.isin([0, 1]).all():
        raise ValueError("Invalid seconds or labels")
    ordered = df.reset_index(drop=True).sort_values("Time", kind="stable")
    # Integer ceiling avoids rounding a boundary by one observation.
    n = len(ordered)
    if n < 5:
        raise ValueError("Too few rows")
    ends = [ordered.Time.iloc[(n * p + 4) // 5 - 1] for p in (3, 4)]
    a, b = ordered.Time.searchsorted(ends, side="right")
    if a >= b or b >= n:
        raise ValueError("Time ties leave an empty period")
    return ordered.iloc[:a], ordered.iloc[a:b], ordered.iloc[b:]


def features(df: pd.DataFrame) -> np.ndarray:
    x = df[FEATURES].to_numpy(dtype=np.float64, copy=True)
    x[:, -1] = np.log1p(x[:, -1])
    return x


def audit(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    def matches(left, right):
        # Count rows, not joint occurrences in a many-to-many merge.
        return len(left[FEATURES].merge(right[FEATURES].drop_duplicates(), on=FEATURES))

    return {
        "train_fraud": int(train.Class.sum()),
        "train_rate": float(train.Class.mean()),
        "train_amount_quantiles": {
            str(q): float(train.Amount.quantile(q)) for q in (0.0, 0.25, 0.5, 0.75, 0.99, 1.0)
        },
        "train_duplicates": int(train.duplicated().sum()),
        "validation_matching_train": matches(val, train),
        "test_matching_train": matches(test, train),
        "test_matching_validation": matches(test, val),
        "periods": [
            {"n": len(frame), "start": int(frame.Time.min()), "end": int(frame.Time.max())}
            for frame in (train, val, test)
        ],
    }
