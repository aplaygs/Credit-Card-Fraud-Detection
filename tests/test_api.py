import json
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud import api

ROW = {**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 0.0}


@pytest.fixture
def client() -> Iterator[TestClient]:
    def fake_score(frame: pd.DataFrame) -> np.ndarray:
        assert frame.columns.tolist() == list(ROW)
        return frame["Amount"].to_numpy()

    api.app.dependency_overrides[api.get_scorer] = lambda: fake_score
    try:
        with TestClient(api.app) as test_client:
            yield test_client
    finally:
        api.app.dependency_overrides.clear()


def test_health_and_rank(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    rows = [ROW] * 401
    rows[1] = rows[3] = {**ROW, "Amount": 0.5}
    rows[12] = {**ROW, "Amount": 0.8}
    result = client.post("/rank", json=rows)
    assert result.status_code == 200
    assert result.headers["cache-control"] == "no-store"
    assert result.json() == {"indices": [12, 1], "scores": [0.8, 0.5]}


@pytest.mark.parametrize("n", [199, 200, 2000, 2001])
def test_batch_bounds(client: TestClient, n: int) -> None:
    result = client.post("/rank", json=[ROW] * n)
    if 200 <= n <= 2000:
        assert result.json()["indices"] == list(range(n // 200))
    else:
        assert result.status_code == 422


@pytest.mark.parametrize(
    "change",
    [{"Amount": -1}, {"V1": True}, {"Amount": "42"}, {"V3": None}, {"Class": 1}],
)
def test_invalid_row(client: TestClient, change: dict[str, object]) -> None:
    response = client.post("/rank", json=[{**ROW, **change}] + [ROW] * 199)
    assert response.status_code == 422
    assert "Amount" not in response.text


def test_nonfinite_and_missing(client: TestClient) -> None:
    partial = ROW.copy()
    partial.pop("V12")
    assert client.post("/rank", json=[partial] + [ROW] * 199).status_code == 422
    for value in ("NaN", "Infinity", "1e999"):
        request = json.dumps([ROW] * 200).replace("0.0", value, 1)
        response = client.post(
            "/rank", content=request, headers={"content-type": "application/json"}
        )
        assert response.status_code == 422
        assert value not in response.text


def test_size_and_media(client: TestClient) -> None:
    assert client.post("/rank", content=b"[]").status_code == 415
    response = client.post(
        "/rank",
        content=iter([b" " * api.MAX_BYTES, b"[]"]),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413


def test_missing_model(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> None:
        raise FileNotFoundError("sensitive model path")

    monkeypatch.setattr(api, "_load", fail)
    api.app.dependency_overrides.clear()
    response = client.post("/rank", json=[ROW] * 200)
    assert response.status_code == 503
    assert "sensitive" not in response.text


def test_invalid_scores(client: TestClient) -> None:
    api.app.dependency_overrides[api.get_scorer] = lambda: lambda frame: np.full(len(frame), np.nan)
    response = client.post("/rank", json=[ROW] * 200)
    assert response.status_code == 503
