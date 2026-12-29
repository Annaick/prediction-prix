"""Étape 6 : compare les mois récents à la période d'entraînement (Evidently)."""
import json

from evidently import Report
from evidently.presets import DataDriftPreset

from . import data, features
from .config import DRIFT_HTML, DRIFT_JSON, PARAMS

SHARE_ALERT = 0.5  # part de variables en dérive à partir de laquelle on conseille de réentraîner
WATCHED = ["price", "change_1m", "change_3m", "vs_region", "vs_country", "market_trend", "commodity", "admin1"]


def main() -> None:
    feats = features.build(data.load())
    last = int(feats["t"].max())
    months = PARAMS["monitor"]["recent_months"]
    test_t = data.parse_month(PARAMS["split"]["test_start"])
    reference = feats[feats["t"] < test_t]
    current = feats[feats["t"] > last - months]
    result = Report([DataDriftPreset(columns=WATCHED)]).run(current[WATCHED], reference[WATCHED])
    DRIFT_HTML.parent.mkdir(exist_ok=True)
    result.save_html(str(DRIFT_HTML))

    columns = []
    for m in result.dict()["metrics"]:
        cfg = m["config"]
        if "column" in cfg:
            # Distance : dérive si >= seuil. p-valeur : dérive si < seuil.
            value, threshold = float(m["value"]), float(cfg["threshold"])
            drift = value < threshold if "p_value" in cfg["method"] else value >= threshold
            columns.append({"variable": cfg["column"], "methode": cfg["method"],
                            "score": round(value, 4), "seuil": threshold, "derive": bool(drift)})
    share = sum(c["derive"] for c in columns) / len(columns)
    summary = {
        "reference": PARAMS["split"]["test_start"],
        "recent": [data.month_label(last - months + 1), data.month_label(last)],
        "lignes": [len(reference), len(current)],
        "part_en_derive": share, "alerte": share >= SHARE_ALERT, "variables": columns,
    }
    DRIFT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    if summary["alerte"]:
        print("Dérive marquée : mettre à jour les données et relancer `dvc repro`.")


if __name__ == "__main__":
    main()
