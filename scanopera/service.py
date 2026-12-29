"""Étape 2 : charge le modèle et produit les prévisions, pour l'API comme pour l'interface."""
from datetime import date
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


def next_month() -> int:
    """Mois qui suit la date du jour : c'est le mois prévu par défaut."""
    today = date.today()
    return today.year * 12 + today.month


class BadMonth(ValueError):
    """Mois impossible à prévoir pour cette série."""


class UnknownSeries(LookupError):
    """Aucun relevé récent pour ce marché et ce produit."""


class Forecaster:
    def __init__(self, bundle: dict, history: pd.DataFrame):
        self.model, self.name = bundle["model"], bundle["name"]
        self.interval = bundle["interval"]
        self.max_horizon = int(self.interval.index.max())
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

    def _horizon(self, t: int, month: str | None) -> int:
        """Distance entre le dernier relevé et le mois visé."""
        if month is None:
            return min(max(next_month() - t, 1), self.max_horizon)
        horizon = data.parse_month(month) - t
        if not 1 <= horizon <= self.max_horizon:
            raise BadMonth(f"Mois possible : de {data.month_label(t + 1)} à {data.month_label(t + self.max_horizon)}.")
        return horizon

    def months(self, market: str, product: str) -> list[str]:
        """Mois à venir que l'on peut prévoir pour cette série."""
        t = int(self._row(market, product)["t"].iloc[0])
        last = t + self.max_horizon
        return [data.month_label(m) for m in range(min(max(next_month(), t + 1), last), last + 1)]

    def _aimed(self, market, product, price, month) -> pd.DataFrame:
        row = self._row(market, product)
        if price is not None:
            row = features.with_price(row, price)
        return features.aim(row, self._horizon(int(row["t"].iloc[0]), month))

    def path(self, market: str, product: str, price: float | None = None, month: str | None = None) -> pd.DataFrame:
        """Prévision de chaque mois, du dernier relevé jusqu'au mois visé."""
        row = self._aimed(market, product, price, month)
        steps = np.arange(1, int(row["horizon"].iloc[0]) + 1)
        rows = features.aim(row.loc[row.index.repeat(len(steps))].reset_index(drop=True), steps)
        change, band = self._change(rows), self.interval.loc[steps].to_numpy()
        current = rows["price"].to_numpy()
        return pd.DataFrame({
            "month": [data.month_label(int(t)) for t in rows["t"] + steps], "forecast": current * np.exp(change),
            "low": current * np.exp(change + band[:, 0]), "high": current * np.exp(change + band[:, 1])})

    def predict(self, market: str, product: str, price: float | None = None, month: str | None = None) -> dict:
        row = self._aimed(market, product, price, month)
        end = self.path(market, product, price, month).iloc[-1]
        current = float(row["price"].iloc[0])
        return {
            "market": market, "region": row["admin1"].iloc[0], "product": product, "unit": row["unit"].iloc[0],
            "current_month": data.month_label(int(row["t"].iloc[0])), "current_price": round(current, 1),
            "forecast_month": end["month"], "months_ahead": int(row["horizon"].iloc[0]),
            "forecast_price": round(float(end["forecast"]), 1),
            "low": round(float(end["low"]), 1), "high": round(float(end["high"]), 1),
            "change_pct": round((float(end["forecast"]) / current - 1) * 100, 2),
        }

    def explain(self, market: str, product: str, price: float | None = None, month: str | None = None) -> dict[str, float]:
        """Effet de chaque groupe, en points de % : prévision normale moins prévision sans ce signal."""
        row = self._aimed(market, product, price, month)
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
        rows = features.aim(rows, np.clip(next_month() - rows["t"], 1, self.max_horizon))
        change = np.exp(self._change(rows))
        rows["change_pct"] = (change - 1) * 100
        rows["forecast"] = rows["price"] * change
        rows["month"] = [data.month_label(t) for t in rows["t"]]
        rows["target_month"] = [data.month_label(t) for t in rows["t"] + rows["horizon"]]
        return rows


@lru_cache
def get_forecaster() -> Forecaster:
    if not MODEL.exists():
        raise FileNotFoundError("Modèle absent : lancez `python -m scanopera.data` puis `python -m scanopera.train`.")
    return Forecaster(joblib.load(MODEL), data.load())
