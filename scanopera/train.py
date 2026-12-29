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


def main() -> None:
    feats = features.build(data.load())
    table = features.add_target(feats)
    month = table["t"] + 1
    valid_t, test_t = (data.parse_month(PARAMS["split"][k]) for k in ("valid_start", "test_start"))
    train = table[month < valid_t]
    valid = table[(month >= valid_t) & (month < test_t)]
    test = table[month >= test_t]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("scanopera")

    def score(df, pred):
        return scores(df["next_price"], pred, df["price"])

    validation = {name: score(valid, pred) for name, pred in baselines(valid).items()}
    fitted = {}
    for name, model in candidates().items():
        with mlflow.start_run(run_name=name):
            start = time.time()
            fitted[name] = model.fit(train[features.FEATURES], train["target"])
            validation[name] = score(valid, predict(model, valid))
            mlflow.log_params({"modele": name, **PARAMS["split"], "n_train": len(train)})
            mlflow.log_metrics({f"valid_{k}": v for k, v in validation[name].items()})
            mlflow.log_metric("duree_s", time.time() - start)

    # Choix et intervalle sur la validation uniquement ; le test ne sert qu'à la mesure finale.
    best = min(fitted, key=lambda n: validation[n]["mae"])
    model = fitted[best]
    residuals = valid["target"] - model.predict(valid[features.FEATURES])
    low, high = (float(residuals.quantile(q)) for q in PARAMS["interval"])

    past = table[month < test_t]
    model.fit(past[features.FEATURES], past["target"])
    pred = predict(model, test)
    result = {name: score(test, p) for name, p in baselines(test).items()} | {best: score(test, pred)}
    inside = (test["next_price"] >= pred * np.exp(low)) & (test["next_price"] <= pred * np.exp(high))

    importance = permutation_importance(
        model, test[features.FEATURES], test["target"], n_repeats=3,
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

    metrics = {
        "modele": best,
        "tailles": {"entrainement": len(train), "validation": len(valid), "test": len(test)},
        "periode_test": [data.month_label(int(test["t"].min()) + 1), data.month_label(int(test["t"].max()) + 1)],
        "validation": validation,
        "test": result,
        "gain_vs_dernier_prix_pct": (1 - result[best]["mae"] / reference) * 100,
        "couverture_intervalle_pct": float(inside.mean() * 100),
        "importance": dict(sorted(
            zip(features.FEATURES, map(float, importance.importances_mean), strict=False), key=lambda x: -x[1])),
        "par_produit": sorted(by_product, key=lambda r: -r["n"]),
    }
    METRICS.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Le modèle servi apprend sur tout l'historique disponible.
    model.fit(table[features.FEATURES], table["target"])
    latest = feats.loc[feats.groupby(data.KEY)["t"].idxmax()].reset_index(drop=True)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": best, "interval": (low, high), "latest": latest}, MODEL, compress=3)

    with mlflow.start_run(run_name=f"final_{best}"):
        mlflow.log_metrics({f"test_{k}": v for k, v in result[best].items()})
        mlflow.log_metric("gain_vs_dernier_prix_pct", metrics["gain_vs_dernier_prix_pct"])
        mlflow.log_artifact(str(METRICS))
        mlflow.log_artifact(str(MODEL))
    print(json.dumps({k: metrics[k] for k in list(metrics)[:7]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
