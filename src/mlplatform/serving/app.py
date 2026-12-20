"""FastAPI app that serves the champion model and reports input drift."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mlplatform.config import Settings
from mlplatform.serving.service import ModelNotLoaded, ModelService

logger = logging.getLogger(__name__)

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class PredictRequest(BaseModel):
    instances: list[dict[str, FiniteFloat]] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    malignant_probability: float
    label: int


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    service = ModelService(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not service.load():
            # Start anyway: the pipeline may not have promoted a model yet, and
            # POST /model/reload picks one up later without a restart.
            logger.warning("no champion model for %r, /predict returns 503", settings.model_name)
        yield

    app = FastAPI(title="ml-platform-in-a-box", lifespan=lifespan)

    def not_loaded() -> HTTPException:
        return HTTPException(503, "no champion model is loaded; run the pipeline, then reload")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": service.loaded}

    @app.get("/model")
    def model() -> dict:
        try:
            return service.info()
        except ModelNotLoaded:
            raise not_loaded() from None

    @app.post("/model/reload")
    def reload() -> dict:
        """Load whichever version holds the champion alias now. Clears the drift window."""
        if not service.load():
            raise not_loaded()
        return service.info()

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        try:
            expected = service.feature_names
        except ModelNotLoaded:
            raise not_loaded() from None

        for position, row in enumerate(request.instances):
            missing = sorted(set(expected) - set(row))
            unexpected = sorted(set(row) - set(expected))
            if missing or unexpected:
                raise HTTPException(
                    422,
                    {"instance": position, "missing": missing, "unexpected": unexpected},
                )

        rows = pd.DataFrame(request.instances, columns=expected)
        try:
            version, scores = service.predict(rows)
        except ModelNotLoaded:
            raise not_loaded() from None
        return PredictResponse(
            model_version=version,
            predictions=[
                Prediction(malignant_probability=float(score), label=int(score >= 0.5))
                for score in scores
            ],
        )

    @app.get("/drift")
    def drift() -> dict:
        try:
            return service.drift()
        except ModelNotLoaded:
            raise not_loaded() from None

    return app
