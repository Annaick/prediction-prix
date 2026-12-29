"""Étape 1b : compare plusieurs modèles, garde le meilleur, le mesure sur les mois récents."""
import json
import os
import time

import joblib
import mlflow
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import data, features
from .config import METRICS, MODEL, PARAMS, ROOT

P = PARAMS["train"]


def candidates() -> dict:
    def prep(encoder, numeric):
        return ColumnTransformer([("cat", encoder, features.CATEGORICAL), ("num", numeric, features.NUMERIC)])

    onehot = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    seed = P["seed"]
    return {
        "ridge": make_pipeline(
            prep(onehot, make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler())),
            Ridge(alpha=P["ridge_alpha"])),
        "foret_aleatoire": make_pipeline(
            prep(ordinal, SimpleImputer(strategy="constant", fill_value=0)),
            RandomForestRegressor(random_state=seed, n_jobs=-1, **P["forest"])),
        "boosting": make_pipeline(
            prep(ordinal, "passthrough"),
            HistGradientBoostingRegressor(random_state=seed, categorical_features=[0, 1], **P["boosting"])),
    }


def scores(actual, predicted, current) -> dict:
    """Erreurs en ariary et en %, et sens de variation quand le prix a bougé."""
    actual, predicted, current = map(np.asarray, (actual, predicted, current))
    error = np.abs(predicted - actual)
    moved = actual != current
    return {
        "mae": float(error.mean()),
        "mape": float((error / actual).mean() * 100),
        "rmse": float(np.sqrt((error**2).mean())),
        "direction": float((np.sign(predicted - current) == np.sign(actual - current))[moved].mean() * 100),
    }


def predict(model, df):
    return df["price"].to_numpy() * np.exp(model.predict(df[features.FEATURES]))


def baselines(df) -> dict:
    """Méthodes simples de comparaison."""
    past = [df["price"] * np.exp(-df[f"change_{k}m"]) for k in (1, 2)]
    mean3 = np.nanmean(np.column_stack([df["price"], *past]), axis=1)
    return {"dernier_prix": df["price"].to_numpy(), "moyenne_3_mois": mean3}


def interval_by_horizon(df, model):
    """Fourchette d'erreur par distance : plus on vise loin, plus elle est large."""
    residuals = df["target"] - model.predict(df[features.FEATURES])
    out = residuals.groupby(df["horizon"]).quantile(PARAMS["interval"]).unstack()
    out.columns = ["low", "high"]
    return out


def main() -> None:
    feats = features.build(data.load())
    table = features.add_targets(feats, PARAMS["max_horizon"])
    month = table["t"] + table["horizon"]  # mois prédit
    valid_t, test_t = (data.parse_month(PARAMS["split"][k]) for k in ("valid_start", "test_start"))
    train = table[month < valid_t]
    valid = table[(month >= valid_t) & (month < test_t)]
    test = table[month >= test_t]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("scanopera")

    def score(df, pred):
        return scores(df["future_price"], pred, df["price"])

    validation = {name: score(valid, pred) for name, pred in baselines(valid).items()}
    fitted = {}
    for name, model in candidates().items():
        with mlflow.start_run(run_name=name):
            start = time.time()
            fitted[name] = model.fit(train[features.FEATURES], train["target"])
            validation[name] = score(valid, predict(model, valid))
            mlflow.log_params({
                "modele": name, **PARAMS["split"], "max_horizon": PARAMS["max_horizon"], "n_train": len(train)})
            mlflow.log_metrics({f"valid_{k}": v for k, v in validation[name].items()})
            mlflow.log_metric("duree_s", time.time() - start)

    # Choix et intervalle sur la validation uniquement ; le test ne sert qu'à la mesure finale.
    best = min(fitted, key=lambda n: validation[n]["mae"])
    model = fitted[best]
    interval = interval_by_horizon(valid, model)

    past = table[month < test_t]
    model.fit(past[features.FEATURES], past["target"])
    pred = predict(model, test)
    result = {name: score(test, p) for name, p in baselines(test).items()} | {best: score(test, pred)}
    band = interval.loc[test["horizon"]].to_numpy()
    inside = (test["future_price"] >= pred * np.exp(band[:, 0])) & (test["future_price"] <= pred * np.exp(band[:, 1]))

    sample = test.sample(min(len(test), 10_000), random_state=P["seed"])
    importance = permutation_importance(
        model, sample[features.FEATURES], sample["target"], n_repeats=3,
        scoring="neg_mean_absolute_error", random_state=P["seed"])
    reference = result["dernier_prix"]["mae"]
    by_product = []
    for product, idx in test.groupby("commodity").indices.items():
        if len(idx) >= 50:
            part = test.iloc[idx]
            by_product.append({
                "produit": product, "n": len(idx),
                "mae_modele": score(part, pred[idx])["mae"],
                "mae_dernier_prix": score(part, part["price"])["mae"]})
    by_horizon = []
    for h, idx in test.groupby("horizon").indices.items():
        part = test.iloc[idx]
        by_horizon.append({
            "horizon": int(h), "n": len(idx), **{f"{k}_modele": v for k, v in score(part, pred[idx]).items()},
            "mae_dernier_prix": score(part, part["price"])["mae"]})

    metrics = {
        "modele": best,
        "tailles": {"entrainement": len(train), "validation": len(valid), "test": len(test)},
        "periode_test": [data.month_label(int(f(month[test.index]))) for f in (min, max)],
        "validation": validation,
        "test": result,
        "gain_vs_dernier_prix_pct": (1 - result[best]["mae"] / reference) * 100,
        "couverture_intervalle_pct": float(inside.mean() * 100),
        "importance": dict(sorted(
            zip(features.FEATURES, map(float, importance.importances_mean), strict=False), key=lambda x: -x[1])),
        "par_horizon": by_horizon,
        "par_produit": sorted(by_product, key=lambda r: -r["n"]),
    }
    METRICS.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Fourchette servie : recalée sur les erreurs les plus récentes, avant que le modèle ne voie ces mois.
    interval = interval_by_horizon(test, model)
    # Le modèle servi apprend sur tout l'historique disponible.
    model.fit(table[features.FEATURES], table["target"])
    latest = feats.loc[feats.groupby(data.KEY)["t"].idxmax()].reset_index(drop=True)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": best, "interval": interval, "latest": latest}, MODEL, compress=3)

    with mlflow.start_run(run_name=f"final_{best}"):
        mlflow.log_metrics({f"test_{k}": v for k, v in result[best].items()})
        mlflow.log_metric("gain_vs_dernier_prix_pct", metrics["gain_vs_dernier_prix_pct"])
        mlflow.log_artifact(str(METRICS))
        mlflow.log_artifact(str(MODEL))
    print(json.dumps({k: metrics[k] for k in list(metrics)[:7]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
