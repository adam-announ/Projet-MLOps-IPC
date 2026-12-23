import os
import json
import secrets
import pandas as pd

from pathlib import Path
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, ConfigDict

from statsmodels.tsa.arima.model import ARIMAResults

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):

    api_key = os.getenv("API_KEY")

    if not api_key:
        raise RuntimeError("API_KEY manquante")

    app.state.api_key = api_key

    app.state.model = ARIMAResults.load(
        ROOT / "models/arima.pkl"
    )

    with open(ROOT / "models/model_info.json") as f:
        app.state.model_info = json.load(f)

    history = pd.read_csv(
        ROOT / "data/processed/ipc_clean.csv",
        parse_dates=["date"]
    )

    app.state.last_date = history["date"].max()

    yield


app = FastAPI(
    title="IPC Maroc Prediction API",
    version="1.0",
    lifespan=lifespan
)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)


# Validation des entrées
class PredictionInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lag_1: float = Field(gt=0, le=1000, allow_inf_nan=False)
    lag_2: float = Field(gt=0, le=1000, allow_inf_nan=False)


# Authentification
def verify_key(
    request: Request,
    key: str = Depends(api_key_header)
):

    if not key or not secrets.compare_digest(
        key.encode(),
        request.app.state.api_key.encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="Clé API invalide",
            headers={"WWW-Authenticate": "APIKey"}
        )


@app.get("/health")
def health():

    return {"status": "healthy"}


@app.get("/v1/model-info")
@limiter.limit("10/minute")
def model_info(
    request: Request,
    auth=Depends(verify_key)
):

    return request.app.state.model_info


@app.get("/v1/forecast")
@limiter.limit("10/minute")
def forecast(
    request: Request,
    auth=Depends(verify_key)
):

    prediction = float(
        request.app.state.model.forecast(steps=1)[0]
    )

    next_date = (
        request.app.state.last_date
        + pd.DateOffset(months=1)
    )

    return {
        "date": next_date.strftime("%Y-%m"),
        "predicted_ipc": round(prediction, 4),
        "unit": "Indice base 100 en 2017"
    }


@app.post("/v1/predict")
@limiter.limit("10/minute")
def predict(
    request: Request,
    data: PredictionInput,
    auth=Depends(verify_key)
):

    phi = float(request.app.state.model.arparams[0])

    prediction = (
        data.lag_1
        + phi * (data.lag_1 - data.lag_2)
    )

    return {
        "predicted_ipc": round(prediction, 4),
        "algorithm": "ARIMA(1,1,0)"
    }