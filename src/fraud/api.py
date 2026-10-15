"""Local, stateless batch ranking. No individual transactions are logged."""

from collections.abc import AsyncGenerator, Callable, Coroutine
from functools import lru_cache
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from fraud.scoring import load_scorer, top_indices

MAX_BYTES = 2 * 1024 * 1024
type Scorer = Callable[[pd.DataFrame], np.ndarray]


class _LimitedRequest(Request):
    async def stream(self) -> AsyncGenerator[bytes, None]:
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_BYTES:
                raise HTTPException(413, "Request exceeds 2 MiB")
            yield chunk


class _BatchRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def limited(request: Request) -> Response:
            media = request.headers.get("content-type", "").split(";")[0].strip().lower()
            if media != "application/json":
                raise HTTPException(415, "Expected application/json")
            # Cap bytes before FastAPI decodes JSON, even for streamed requests.
            return await handle(_LimitedRequest(request.scope, request.receive))

        return limited


class Transaction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(ge=0)


class Ranking(BaseModel):
    indices: list[int]
    scores: list[float]


app = FastAPI(title="Fraud review", version="0.1.0")


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Default validation responses can echo sensitive data or non-JSON NaNs.
    return JSONResponse(status_code=422, content={"detail": "Invalid transaction batch"})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@lru_cache(maxsize=1)
def _load() -> Scorer:
    return load_scorer()


def get_scorer() -> Scorer:
    def score(frame: pd.DataFrame) -> np.ndarray:
        try:
            model = _load()
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, "Model unavailable") from exc
        return model(frame)

    return score


app.router.route_class = _BatchRoute


@app.post("/rank")
def rank(
    batch: Annotated[list[Transaction], Body(min_length=200, max_length=2000)],
    scorer: Annotated[Scorer, Depends(get_scorer)],
    response: Response,
) -> Ranking:
    """Return zero-based batch indices by descending risk and their raw scores."""
    frame = pd.DataFrame.from_records([row.model_dump() for row in batch])
    scores = scorer(frame)
    if scores.shape != (len(batch),) or not np.isfinite(scores).all():
        raise HTTPException(503, "Invalid model output")
    order = top_indices(scores)
    response.headers["Cache-Control"] = "no-store"
    return Ranking(indices=order.tolist(), scores=scores[order].tolist())
