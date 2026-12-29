"""Étape 2 : endpoints de l'API."""
import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .config import METRICS
from .service import BadMonth, UnknownSeries, get_forecaster

router = APIRouter(tags=["scanopera"])


class PredictIn(BaseModel):
    market: str = Field(examples=["Vohipeno"])
    product: str = Field(examples=["Rice (local)"])
    price: float | None = Field(
        None, gt=0, le=1_000_000, description="Remplace le dernier prix relevé, en ariary")
    month: str | None = Field(
        None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$", description="Mois à prévoir (AAAA-MM) ; par défaut, le mois prochain")


class PredictOut(BaseModel):
    market: str
    region: str
    product: str
    unit: str
    current_month: str
    current_price: float
    forecast_month: str
    months_ahead: int
    forecast_price: float
    low: float
    high: float
    change_pct: float


@router.get("/health")
def health() -> dict:
    f = get_forecaster()
    return {"status": "ok", "model": f.name, "series": len(f.latest)}


@router.get("/series")
def series(product: str | None = None) -> dict:
    """Produits disponibles, ou marchés d'un produit."""
    f = get_forecaster()
    if product is None:
        return {"products": f.products()}
    return {"product": product, "markets": f.markets(product)}


@router.get("/model")
def model_card() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))


@router.post("/predict")
def predict(body: PredictIn) -> PredictOut:
    """Prix prévu pour le mois prochain, ou pour le mois demandé."""
    try:
        return PredictOut(**get_forecaster().predict(body.market, body.product, body.price, body.month))
    except UnknownSeries as e:
        raise HTTPException(404, str(e)) from e
    except BadMonth as e:
        raise HTTPException(422, str(e)) from e
