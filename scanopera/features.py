"""Variables du modèle. Le même code sert à l'entraînement et à l'API."""
import numpy as np
import pandas as pd

from .data import KEY

LAGS = (1, 2, 3, 12)
# Variables qui montent d'autant quand le log du prix actuel monte.
PRICE_FEATURES = ["log_price", *[f"change_{k}m" for k in LAGS], "vs_region", "vs_country"]
NUMERIC = PRICE_FEATURES + ["market_trend", "horizon", "origin_sin", "origin_cos", "season_sin", "season_cos",
                            "latitude", "longitude"]
CATEGORICAL = ["commodity", "admin1"]
FEATURES = NUMERIC + CATEGORICAL


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Décrit chaque relevé avec ce qui est connu au mois t, sans rien prendre du futur."""
    out = df.copy()
    out["log_price"] = np.log(out["price"])
    base = out[KEY + ["t", "log_price"]]
    for k in LAGS:
        past = base.assign(t=base["t"] + k).rename(columns={"log_price": "past"})
        out = out.merge(past, on=KEY + ["t"], how="left")
        out[f"change_{k}m"] = out["log_price"] - out.pop("past")
    product = ["commodity", "unit", "t"]
    out["vs_region"] = out["log_price"] - out.groupby(product + ["admin1"])["log_price"].transform("median")
    out["vs_country"] = out["log_price"] - out.groupby(product)["log_price"].transform("median")
    out["market_trend"] = out.groupby(product)["change_1m"].transform("median")
    out["origin_sin"], out["origin_cos"] = _season(out["t"])
    return out


def _season(t):
    angle = 2 * np.pi * (t % 12) / 12
    return np.sin(angle), np.cos(angle)


def aim(feats: pd.DataFrame, horizon) -> pd.DataFrame:
    """Fixe la distance à prévoir, en mois après le relevé, et la saison du mois visé."""
    out = feats.assign(horizon=horizon)
    out["season_sin"], out["season_cos"] = _season(out["t"] + out["horizon"])
    return out


def add_targets(feats: pd.DataFrame, max_horizon: int) -> pd.DataFrame:
    """Associe chaque relevé aux prix observés 1 à `max_horizon` mois plus tard."""
    parts = []
    for h in range(1, max_horizon + 1):
        future = feats[KEY + ["t", "price"]].rename(columns={"price": "future_price"})
        future["t"] = future["t"] - h
        parts.append(aim(feats.merge(future, on=KEY + ["t"], how="inner"), h))
    out = pd.concat(parts, ignore_index=True)
    out["target"] = np.log(out["future_price"] / out["price"])
    return out


def with_price(row: pd.DataFrame, price: float) -> pd.DataFrame:
    """Rejoue une ligne avec un autre prix actuel (les variables de prix sont des écarts de log)."""
    out = row.copy()
    out[PRICE_FEATURES] = out[PRICE_FEATURES] + np.log(price / float(row["price"].iloc[0]))
    out["price"] = price
    return out
