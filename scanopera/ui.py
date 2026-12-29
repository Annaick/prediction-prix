"""Interface Gradio."""
import json

import gradio as gr
import pandas as pd

from . import labels, plots
from .config import DRIFT_JSON, METRICS
from .service import BadMonth, UnknownSeries, get_forecaster

LABELS = {
    "log_price": "Niveau du prix", "change_1m": "Variation sur 1 mois", "change_2m": "Variation sur 2 mois",
    "change_3m": "Variation sur 3 mois", "change_12m": "Variation sur 12 mois", "vs_region": "Écart avec la région",
    "vs_country": "Écart avec le pays", "market_trend": "Tendance du produit", "season_sin": "Saison (sin)",
    "season_cos": "Saison (cos)", "latitude": "Latitude", "longitude": "Longitude", "commodity": "Produit",
    "admin1": "Région", "price": "Prix", "horizon": "Distance à prévoir",
    "origin_sin": "Mois du relevé (sin)", "origin_cos": "Mois du relevé (cos)"}
MODELS = {"dernier_prix": "Garder le dernier prix relevé (référence)", "moyenne_3_mois": "Moyenne des 3 derniers mois",
          "ridge": "Régression Ridge", "foret_aleatoire": "Forêt aléatoire", "boosting": "Gradient boosting"}
CSS = ".gradio-container{width:100%!important;max-width:1180px!important;margin:auto!important}"
THEME = gr.themes.Soft(primary_hue="teal", secondary_hue="orange", neutral_hue="slate", font=gr.themes.GoogleFont("Inter"))


def number(x: float) -> str:
    return f"{x:,.0f}".replace(",", "\u00a0")


def decimal(x: float, digits: int = 1, sign: bool = False) -> str:
    return f"{x:{'+' if sign else ''}.{digits}f}".replace(".", ",")


def _markets(product):
    f = get_forecaster()
    return gr.Dropdown(choices=f.markets(product), value=f.best_market(product))


def _series(product, market):
    """Dernier prix relevé et mois disponibles pour la série choisie."""
    f = get_forecaster()
    p, months = f.predict(market, product), f.months(market, product)
    return (gr.Number(value=p["current_price"], label=f"Dernier prix relevé, {labels.month(p['current_month'])} (Ar)"),
            gr.Dropdown(choices=[(labels.month(m), m) for m in months], value=months[0]))


def _forecast(product, market, price, month):
    f = get_forecaster()
    if price is not None and price <= 0:
        raise gr.Error("Le prix doit être supérieur à zéro.")
    try:
        p = f.predict(market, product, price, month)
    except (UnknownSeries, BadMonth) as e:
        raise gr.Error(str(e)) from e
    text = (f"## {number(p['forecast_price'])} Ar / {labels.unit(p['unit'])} prévus en {labels.month(p['forecast_month'])}\n"
            f"**{decimal(p['change_pct'], sign=True)} %** par rapport à {number(p['current_price'])} Ar "
            f"en {labels.month(p['current_month'])}, dernier relevé disponible ({p['months_ahead']} mois avant). "
            f"Fourchette à 80 % : {number(p['low'])} à {number(p['high'])} Ar.")
    chart = plots.forecast(f.history(market, product), p, f.path(market, product, price, month))
    return text, chart, plots.effects(f.explain(market, product, price, month))


def _map(product):
    return plots.country_map(get_forecaster().overview(product), product)


def _score_table(block: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "Méthode": MODELS.get(k, k), "Erreur moyenne (Ar)": decimal(v["mae"]), "Erreur (%)": decimal(v["mape"], 2),
        "Bon sens de variation (%)": decimal(v["direction"]) if k != "dernier_prix" else "sans objet"}
        for k, v in block.items()])


def build() -> gr.Blocks:
    f = get_forecaster()
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    drift = json.loads(DRIFT_JSON.read_text(encoding="utf-8")) if DRIFT_JSON.exists() else None
    products = f.products()
    first = "Rice (local)" if "Rice (local)" in products else products[0]
    markets, market0 = f.markets(first), f.best_market(first)
    choices = sorted((labels.product(p), p) for p in products)

    with gr.Blocks(title="Prédiction prix Madagascar") as demo:
        gr.Markdown("# Prédiction prix Madagascar\n"
                    "Prévoir le prix des denrées dans les mois à venir, sur les marchés de Madagascar.")
        with gr.Tab("Prévision"):
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    product = gr.Dropdown(choices, value=first, label="Produit")
                    market = gr.Dropdown(markets, value=market0, label="Marché")
                    month = gr.Dropdown([], label="Mois à prévoir")
                    price = gr.Number(label="Dernier prix relevé (Ar)", info="Modifiez-le pour tester un autre prix.")
                    run = gr.Button("Prévoir", variant="primary")
                    answer = gr.Markdown()
                with gr.Column(scale=2):
                    chart = gr.Plot(show_label=False)
                    why = gr.Plot(show_label=False)
        with gr.Tab("Carte") as map_tab:
            map_product = gr.Dropdown(choices, value=first, label="Produit")
            country = gr.Plot(show_label=False)
        with gr.Tab("Performance"):
            start, end = map(labels.month, m["periode_test"])
            gain = m["gain_vs_dernier_prix_pct"]
            verdict = "de moins" if gain >= 0 else "de plus"
            gr.Markdown(
                f"Modèle retenu : **{MODELS[m['modele']]}**. Sur {number(m['tailles']['test'])} prévisions de test "
                f"({start} à {end}), il fait **{decimal(abs(gain))} % d'erreur {verdict}** "
                f"que la méthode simple « garder le dernier prix relevé », "
                f"pour des prévisions de 1 à {len(m['par_horizon'])} mois. "
                "La fourchette visait 80 % de vrais prix : elle en contenait "
                f"{decimal(m['couverture_intervalle_pct'])} %. "
                "Celle affichée est recalée sur ces erreurs récentes.")
            gr.Markdown("### Test final")
            gr.Dataframe(_score_table(m["test"]), interactive=False)
            gr.Markdown("### Choix du modèle (période de validation)")
            gr.Dataframe(_score_table(m["validation"]), interactive=False)
            gr.Plot(plots.by_horizon(m["par_horizon"]), show_label=False)
            gr.Plot(plots.by_product(m["par_produit"][:12]), show_label=False)
            worse = [labels.product(r["produit"]) for r in m["par_produit"] if r["mae_modele"] > r["mae_dernier_prix"]]
            if worse:
                gr.Markdown(f"⚠️ Le modèle fait moins bien que la méthode simple pour : {', '.join(worse)}.")
            gr.Plot(plots.importance(m["importance"], LABELS), show_label=False)
        with gr.Tab("Surveillance"):
            if drift:
                since, until = map(labels.month, drift["recent"])
                state = "⚠️ Dérive marquée des données récentes." if drift["alerte"] else "✅ Pas de dérive globale."
                gr.Markdown(
                    f"### {state}\nEvidently compare {number(drift['lignes'][1])} relevés récents "
                    f"({since} à {until}) aux relevés d'avant {labels.month(drift['reference'])}. "
                    f"{decimal(drift['part_en_derive'] * 100, 0)} % des variables ont dérivé. "
                    "Le modèle en ligne a déjà appris sur ces mois ; une nouvelle dérive appellera un réentraînement.")
                gr.Dataframe(pd.DataFrame([{
                    "Variable": LABELS.get(c["variable"], c["variable"]), "Score": decimal(c["score"], 3),
                    "Seuil": decimal(c["seuil"], 2), "Dérive": "Oui" if c["derive"] else "Non"}
                    for c in drift["variables"]]), interactive=False)
            else:
                gr.Markdown("Rapport absent : lancez `python -m scanopera.monitor`.")
        with gr.Tab("API et données"):
            gr.Markdown(
                "**API** : documentation interactive sur [`/docs`](/docs). Exemple :\n"
                "```bash\ncurl -X POST <adresse>/predict -H 'Content-Type: application/json' \\\n"
                f"  -d '{{\"market\": \"{market0}\", \"product\": \"{first}\"}}'\n```\n"
                "**Données** : Programme alimentaire mondial (PAM), via "
                "[HDX](https://data.humdata.org/dataset/wfp-food-prices-for-madagascar), licence CC BY-IGO.\n\n"
                "**Limites** : relevés irréguliers selon les marchés, prix souvent agrégés, "
                "aucune prise en compte des cyclones ni des décisions publiques. Projet universitaire : "
                "ne pas utiliser seul pour une décision d'achat ou d'aide.")

        inputs, outputs, series = [product, market, price, month], [answer, chart, why], [price, month]
        # `input` ne réagit qu'à l'utilisateur : pas de calcul en double quand la liste des marchés change.
        product.input(_markets, product, market).then(_series, [product, market], series).then(_forecast, inputs, outputs)
        month.input(_forecast, inputs, outputs)
        market.input(_series, [product, market], series).then(_forecast, inputs, outputs)
        run.click(_forecast, inputs, outputs)
        demo.load(_series, [product, market], series).then(_forecast, inputs, outputs)
        map_tab.select(_map, map_product, country)
        map_product.input(_map, map_product, country)
    return demo
