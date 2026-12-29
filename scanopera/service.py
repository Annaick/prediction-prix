"""Étape 2 : charge le modèle et produit les prévisions, pour l'API comme pour l'interface."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import data, features
from .config import MODEL, PARAMS

GROUPS = {
    "Évolution récente du prix": [f"change_{k}m" for k in features.LAGS],
    "Écart avec les autres marchés": ["vs_region", "vs_country"],
    "Tendance du produit dans le pays": ["market_trend"],
}


class UnknownSeries(LookupError):
    """Aucun relevé récent pour ce marché et ce produit."""


class Forecaster:
    def __init__(self, bundle: dict, history: pd.DataFrame):
        self.model, self.name = bundle["model"], bundle["name"]
        self.low, self.high = bundle["interval"]
        latest = bundle["latest"]
        recent = latest["t"] >= latest["t"].max() - PARAMS["serving"]["max_age_months"] + 1
        self.latest = latest[recent].reset_index(drop=True)
        self.past = history

    def products(self) -> list[str]:
        return sorted(self.latest["commodity"].unique())

    def markets(self, product: str) -> list[str]:
        return sorted(self.latest.loc[self.latest["commodity"] == product, "market"].unique())

    def best_market(self, product: str) -> str:
        """Marché le mieux suivi, proposé par défaut."""
        h = self.past[(self.past["commodity"] == product) & self.past["market"].isin(self.markets(product))]
        return h["market"].value_counts().idxmax()

    def _row(self, market: str, product: str) -> pd.DataFrame:
        found = self.latest[(self.latest["market"] == market) & (self.latest["commodity"] == product)]
        if found.empty:
            raise UnknownSeries(f"Pas de relevé récent pour « {product} » à « {market} ».")
        return found.nlargest(1, "t")

    def _change(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict(rows[features.FEATURES])

    def predict(self, market: str, product: str, price: float | None = None) -> dict:
        row = self._row(market, product)
        if price is not None:
            row = features.with_price(row, price)
        change = float(self._change(row)[0])
        current, t = float(row["price"].iloc[0]), int(row["t"].iloc[0])
        return {
            "market": market, "region": row["admin1"].iloc[0], "product": product, "unit": row["unit"].iloc[0],
            "current_month": data.month_label(t), "current_price": round(current, 1),
            "forecast_month": data.month_label(t + 1), "forecast_price": round(current * np.exp(change), 1),
            "low": round(current * np.exp(change + self.low), 1),
            "high": round(current * np.exp(change + self.high), 1),
            "change_pct": round((np.exp(change) - 1) * 100, 2),
        }

    def explain(self, market: str, product: str, price: float | None = None) -> dict[str, float]:
        """Effet de chaque groupe, en points de % : prévision normale moins prévision sans ce signal."""
        row = self._row(market, product)
        if price is not None:
            row = features.with_price(row, price)
        full = np.exp(self._change(row)[0])
        effects = {}
        for label, columns in GROUPS.items():
            effects[label] = (full - np.exp(self._change(row.assign(**dict.fromkeys(columns, 0.0)))[0])) * 100
        angles = 2 * np.pi * np.arange(12) / 12
        year = pd.concat([row.assign(season_sin=np.sin(a), season_cos=np.cos(a)) for a in angles])
        effects["Saison"] = (full - np.exp(self._change(year)).mean()) * 100
        return {k: round(float(v), 2) for k, v in effects.items()}

    def history(self, market: str, product: str) -> pd.DataFrame:
        unit = self._row(market, product)["unit"].iloc[0]
        h = self.past
        h = h[(h["market"] == market) & (h["commodity"] == product) & (h["unit"] == unit)].sort_values("t")
        return h.assign(month=pd.to_datetime([data.month_label(t) for t in h["t"]]))

    def overview(self, product: str) -> pd.DataFrame:
        """Prévision de tous les marchés d'un produit, pour la carte."""
        rows = self.latest[self.latest["commodity"] == product].copy()
        change = np.exp(self._change(rows))
        rows["change_pct"] = (change - 1) * 100
        rows["forecast"] = rows["price"] * change
        rows["month"] = [data.month_label(t) for t in rows["t"]]
        return rows


@lru_cache
def get_forecaster() -> Forecaster:
    if not MODEL.exists():
        raise FileNotFoundError("Modèle absent : lancez `python -m scanopera.data` puis `python -m scanopera.train`.")
    return Forecaster(joblib.load(MODEL), data.load())
