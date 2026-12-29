"""Variables du modèle. Le même code sert à l'entraînement et à l'API."""
import numpy as np
import pandas as pd

from .data import KEY

LAGS = (1, 2, 3, 12)
# Variables qui montent d'autant quand le log du prix actuel monte.
PRICE_FEATURES = ["log_price", *[f"change_{k}m" for k in LAGS], "vs_region", "vs_country"]
NUMERIC = PRICE_FEATURES + ["market_trend", "season_sin", "season_cos", "latitude", "longitude"]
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
    angle = 2 * np.pi * ((out["t"] + 1) % 12) / 12  # saison du mois à prédire
    out["season_sin"], out["season_cos"] = np.sin(angle), np.cos(angle)
    return out


def add_target(feats: pd.DataFrame) -> pd.DataFrame:
    """Ajoute le prix du mois suivant ; retire les relevés sans suite."""
    nxt = feats[KEY + ["t", "price"]].rename(columns={"price": "next_price"})
    nxt["t"] = nxt["t"] - 1
    out = feats.merge(nxt, on=KEY + ["t"], how="inner")
    out["target"] = np.log(out["next_price"] / out["price"])
    return out


def with_price(row: pd.DataFrame, price: float) -> pd.DataFrame:
    """Rejoue une ligne avec un autre prix actuel (les variables de prix sont des écarts de log)."""
    out = row.copy()
    out[PRICE_FEATURES] = out[PRICE_FEATURES] + np.log(price / float(row["price"].iloc[0]))
    out["price"] = price
    return out
