"""Interface Gradio."""
import json
import urllib.parse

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

# Couleurs de la légende de la carte (mêmes extrémités que l'échelle RdYlGn du graphique).
MAP_DOWN, MAP_UP = "#1a9850", "#d73027"


def _icon(paths: str) -> str:
    """Icône Lucide encodée pour un masque CSS (hérite de la couleur du texte)."""
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
           f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{paths}</svg>")
    return f'url("data:image/svg+xml,{urllib.parse.quote(svg)}")'


ICON_WARN = _icon("<path d='m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z'/>"
                  "<path d='M12 9v4'/><path d='M12 17h.01'/>")
ICON_OK = _icon("<path d='M21.801 10A10 10 0 1 1 17 3.335'/><path d='m9 11 3 3L22 4'/>")
# Icônes du pied de page Gradio (remplacent ses icônes colorées par du monochrome sobre).
ICON_CODE = _icon("<path d='m16 18 6-6-6-6'/><path d='m8 6-6 6 6 6'/>")
ICON_GEAR = _icon(
    "<path d='M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73"
    "l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38"
    "a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18"
    "a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08"
    "a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08"
    "a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z'/><circle cx='12' cy='12' r='3'/>")

# L'interface est conçue en clair : on verrouille le thème clair pour éviter le rendu sombre incohérent
# (Gradio suit sinon le réglage système et mélange fonds sombres et couleurs claires).
FORCE_LIGHT = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}"""

# Rapport institutionnel : fond crème chaud, vert profond (agriculture), neutres chauds, titres en serif.
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.green, secondary_hue=gr.themes.colors.stone, neutral_hue=gr.themes.colors.stone,
    font=(gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont("Spectral"), "ui-sans-serif", "system-ui", "sans-serif"),
    radius_size=gr.themes.sizes.radius_sm, text_size=gr.themes.sizes.text_md,
).set(
    body_background_fill="#f6f3ec", background_fill_primary="#fffdf8", background_fill_secondary="#f6f3ec",
    block_background_fill="#fffdf8", block_border_width="1px", block_border_color="#e7e0d2", block_shadow="none",
    block_label_background_fill="transparent", block_label_text_color="#8a8172",
    block_title_text_color="#403a30", block_title_background_fill="transparent", border_color_primary="#e7e0d2",
    body_text_color="#262019", body_text_color_subdued="#8a8172",
    input_background_fill="#fffdf8", input_border_color="#d9d0bf", input_border_color_focus="#2f6b4f",
    input_shadow="none", input_shadow_focus="0 0 0 3px rgba(47,107,79,0.12)",
    button_primary_background_fill="#2f6b4f", button_primary_background_fill_hover="#255a41",
    button_primary_text_color="#ffffff", button_primary_border_color="#2f6b4f",
    button_secondary_background_fill="#fffdf8", button_secondary_border_color="#d9d0bf",
    button_secondary_text_color="#403a30",
    button_primary_shadow="none", button_primary_shadow_hover="none", button_primary_shadow_active="none",
    button_secondary_shadow="none",
    button_large_radius="8px", button_small_radius="6px",
    link_text_color="#2f6b4f", link_text_color_hover="#255a41",
)

CSS = """
.gradio-container{max-width:1880px!important;width:100%!important;margin:0 auto!important;
  padding:4px 40px 48px!important;background:var(--c-bg)!important;color:var(--c-text);
  font-family:'Inter',ui-sans-serif,system-ui,sans-serif;-webkit-font-smoothing:antialiased;}
.gradio-container{--c-bg:#f6f3ec;--c-panel:#fffdf8;--c-border:#e7e0d2;--c-line:#efe9dd;
  --c-text:#262019;--c-muted:#8a8172;--c-heading:#201b14;--c-primary:#2f6b4f;--c-primary-weak:#eef3ed;
  --c-warn:#8a4b1d;--c-warn-weak:#fbf3e9;--c-warn-border:#ecd9bf;--c-ok:#2f6b4f;
  --c-serif:'Spectral',Georgia,'Times New Roman',serif;}

/* En-tête — rapport institutionnel : surtitre, titre en serif, filet de séparation */
#app-header{border-bottom:1px solid var(--c-border);padding:18px 0 20px!important;margin-bottom:12px!important;}
#app-header .overline{font-size:0.72rem;font-weight:600;letter-spacing:0.14em;text-transform:uppercase;
  color:var(--c-primary);margin:0 0 9px;}
#app-header h1{font-family:var(--c-serif);font-size:2rem;font-weight:600;letter-spacing:-0.005em;
  color:var(--c-heading);margin:0 0 7px;line-height:1.15;}
#app-header .sub{color:var(--c-muted);font-size:0.98rem;margin:0;line-height:1.5;}

/* Onglets : barre discrète avec soulignement actif */
.tab-wrapper{border-bottom:1px solid var(--c-border)!important;gap:2px!important;margin-bottom:14px!important;}
.tab-wrapper button{background:transparent!important;border:none!important;color:var(--c-muted)!important;
  font-weight:500!important;font-size:0.92rem!important;padding:10px 15px!important;border-radius:0!important;
  box-shadow:none!important;border-bottom:2px solid transparent!important;margin-bottom:-1px!important;
  transition:color .15s ease,border-color .15s ease;}
.tab-wrapper button:hover{color:var(--c-text)!important;}
.tab-wrapper button.selected{color:var(--c-primary)!important;border-bottom-color:var(--c-primary)!important;
  background:transparent!important;font-weight:600!important;}

/* Blocs : pas d'ombre */
.block{box-shadow:none!important;}
.panel{background:var(--c-panel)!important;border:1px solid var(--c-border)!important;border-radius:10px!important;
  padding:18px!important;}

/* Boutons */
button.primary{box-shadow:none!important;font-weight:600!important;border-radius:8px!important;}
button.primary:hover{box-shadow:none!important;}

/* Champs : focus net, pas d'ombre superflue */
input,textarea,select{box-shadow:none!important;}

/* Tableaux de données : lisibles et sobres */
.gradio-container table{border-collapse:separate!important;border-spacing:0!important;
  border:1px solid var(--c-border)!important;border-radius:9px!important;overflow:hidden;font-size:0.9rem;}
.gradio-container table thead th{background:#f3eee3!important;color:var(--c-muted)!important;font-weight:600!important;
  font-family:'Inter',sans-serif!important;border-bottom:1px solid var(--c-border)!important;padding:10px 14px!important;
  white-space:normal;}
.gradio-container table td{font-family:'Inter',sans-serif!important;color:var(--c-text)!important;
  border-bottom:1px solid var(--c-line)!important;padding:9px 14px!important;background:var(--c-panel)!important;}
.gradio-container table tbody tr:last-child td{border-bottom:none!important;}
.gradio-container table tbody tr:hover td{background:#f7f3ea!important;}
.gradio-container table th:not(:first-child),.gradio-container table td:not(:first-child){
  text-align:right!important;font-variant-numeric:tabular-nums;}
/* Grille virtualisée Gradio (rendu réel des Dataframe) : police sobre + nombres alignés à droite */
.gradio-container .body-cell,.gradio-container .body-cell .text,.gradio-container .cell-wrap,
.gradio-container .header-cell,.gradio-container .header-cell .text{
  font-family:'Inter',ui-sans-serif,system-ui,sans-serif!important;font-variant-numeric:tabular-nums;}
.gradio-container .body-cell .text{color:var(--c-text)!important;}
.gradio-container .header-cell{background:#f3eee3!important;}
.gradio-container .header-cell .text{color:var(--c-muted)!important;font-weight:600!important;
  white-space:normal!important;line-height:1.25;}
.gradio-container .virtual-row .body-cell:not(:first-child) .cell-wrap,
.gradio-container .header-cell:not(:first-child) .cell-wrap{justify-content:flex-end!important;}
.gradio-container .virtual-row .body-cell:not(:first-child) .text,
.gradio-container .header-cell:not(:first-child) .text{text-align:right!important;width:100%!important;}

/* Graphiques : sans cadre, laissés respirer */
.chart,.chart>.block{border:none!important;background:transparent!important;box-shadow:none!important;padding:0!important;}

/* Encadrés d'information */
.note{display:flex!important;gap:10px;align-items:flex-start;border:1px solid var(--c-border);border-radius:8px;
  padding:12px 14px!important;font-size:0.92rem;color:var(--c-text);background:var(--c-panel);margin:4px 0!important;}
.note p{margin:0!important;}
.note::before{content:'';width:18px;height:18px;flex:0 0 18px;margin-top:1px;background-color:currentColor;
  -webkit-mask:var(--icon) center/contain no-repeat;mask:var(--icon) center/contain no-repeat;}
.note-warn{background:var(--c-warn-weak);border-color:var(--c-warn-border);color:var(--c-warn);--icon:__ICON_WARN__;}

/* Badge d'état (surveillance) */
.status{display:inline-flex;align-items:center;gap:8px;font-weight:600;font-size:1rem;margin:2px 0 6px;}
.status::before{content:'';width:19px;height:19px;background-color:currentColor;
  -webkit-mask:var(--icon) center/contain no-repeat;mask:var(--icon) center/contain no-repeat;}
.status-ok{color:var(--c-ok);--icon:__ICON_OK__;}
.status-warn{color:var(--c-warn);--icon:__ICON_WARN__;}

/* Légende de la carte */
.legend{display:flex;flex-wrap:wrap;gap:18px;align-items:center;font-size:0.9rem;color:var(--c-text);margin:10px 0 2px;}
.legend span{display:inline-flex;align-items:center;gap:7px;}
.legend .muted{color:var(--c-muted);}

/* Carte de résultat (KPI) : masquée tant qu'elle est vide, prix mis en avant + pastille de variation */
.block.result:not(:has(.kpi)){display:none!important;}
.block.result{background:var(--c-panel)!important;border:1px solid var(--c-border)!important;
  border-left:3px solid var(--c-primary)!important;border-radius:10px!important;padding:16px 20px!important;
  margin:0 0 16px!important;}
.kpi-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap;}
.kpi-value{font-family:var(--c-serif);font-size:2.1rem;font-weight:600;color:var(--c-heading);
  line-height:1.05;letter-spacing:-0.01em;}
.kpi-unit{font-family:'Inter',sans-serif;font-size:1rem;font-weight:500;color:var(--c-muted);}
.kpi-pill{font-size:0.86rem;font-weight:600;padding:4px 11px;border-radius:999px;white-space:nowrap;}
.kpi-up{background:#f6e6dd;color:#a3341f;}
.kpi-down{background:#e5efe6;color:#2f6b4f;}
.kpi-label{margin:8px 0 0!important;color:var(--c-text);font-size:0.98rem;font-weight:500;}
.kpi-sub{margin:4px 0 0!important;color:var(--c-muted);font-size:0.86rem;line-height:1.5;}

/* Titres de section — en serif pour le ton « rapport » */
.tabitem h3{font-family:var(--c-serif);color:var(--c-heading);font-size:1.15rem;font-weight:600;
  margin:22px 0 10px;letter-spacing:-0.005em;}
.tabitem h2{font-family:var(--c-serif);color:var(--c-heading);font-weight:600;}

/* Bloc de code (onglet API) — fond sombre chaud */
.gradio-container pre{background:#2a241b!important;color:#f0ebe0!important;border:none!important;border-radius:8px!important;
  padding:14px 16px!important;font-size:0.84rem;}
.gradio-container :not(pre)>code{background:#f3eee3;color:#403a30;padding:1px 6px;border-radius:4px;font-size:0.85em;}

a{color:var(--c-primary)!important;}

/* Pleine largeur maîtrisée : le texte courant garde une largeur de lecture confortable
   (les tableaux et graphiques, eux, occupent tout l'espace) ; les listes isolées ne s'étirent pas. */
.gradio-container .prose{max-width:82ch;}
/* Liste déroulante isolée : wrapper borné et aligné à gauche (sinon Gradio étire le fond et centre le champ). */
.gradio-container .form:has(.field-narrow){max-width:360px!important;}
.field-narrow{max-width:360px!important;margin-left:0!important;margin-right:auto!important;}

/* Interface verrouillée en clair : on masque le sélecteur de thème des Paramètres Gradio */
.banner-wrap:has(.theme-buttons){display:none!important;}

/* Pied de page Gradio : icônes colorées remplacées par du monochrome sobre, typographie unifiée */
footer{gap:4px!important;color:var(--c-muted)!important;font-size:0.84rem!important;}
footer img{display:none!important;}
footer button,footer a.built-with{color:var(--c-muted)!important;font-weight:500!important;
  display:inline-flex;align-items:center;}
footer button:hover,footer a.built-with:hover{color:var(--c-text)!important;}
footer .show-api::after,footer .settings::after{content:'';display:inline-block;width:14px;height:14px;
  margin-left:5px;background-color:currentColor;
  -webkit-mask:var(--icon) center/contain no-repeat;mask:var(--icon) center/contain no-repeat;}
footer .show-api{--icon:__ICON_CODE__;}
footer .settings{--icon:__ICON_GEAR__;}

@media (max-width:1280px){
  .gradio-container{padding:4px 24px 44px!important;}
}
@media (max-width:860px){
  .gradio-container{padding:4px 14px 32px!important;}
  #app-header h1{font-size:1.35rem;}
  .tab-wrapper{overflow-x:auto;flex-wrap:nowrap;}
  .panel{padding:14px!important;}
}
""".replace("__ICON_WARN__", ICON_WARN).replace("__ICON_OK__", ICON_OK).replace(
    "__ICON_CODE__", ICON_CODE).replace("__ICON_GEAR__", ICON_GEAR)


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
    # Carte KPI : prix mis en avant + pastille de variation (vert = baisse, terracotta = hausse, comme la carte).
    up = p["change_pct"] >= 0
    pill, arrow = ("kpi-up", "▲") if up else ("kpi-down", "▼")
    text = (
        '<div class="kpi">'
        f'<div class="kpi-head"><span class="kpi-value">{number(p["forecast_price"])}'
        f'<span class="kpi-unit"> Ar / {labels.unit(p["unit"])}</span></span>'
        f'<span class="kpi-pill {pill}">{arrow} {decimal(abs(p["change_pct"]))} %</span></div>'
        f'<p class="kpi-label">prévu en {labels.month(p["forecast_month"])}</p>'
        f'<p class="kpi-sub">{number(p["current_price"])} Ar en {labels.month(p["current_month"])}'
        f' (dernier relevé, {p["months_ahead"]} mois avant) · fourchette à 80 % :'
        f' {number(p["low"])} – {number(p["high"])} Ar</p></div>')
    chart = plots.forecast(f.history(market, product), p, f.path(market, product, price, month))
    return text, chart, plots.effects(f.explain(market, product, price, month))


def _map(product):
    return plots.country_map(get_forecaster().overview(product), product)


def _score_table(block: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "Méthode": MODELS.get(k, k), "Erreur moyenne (Ar)": decimal(v["mae"]), "Erreur (%)": decimal(v["mape"], 2),
        "Sens correct (%)": decimal(v["direction"]) if k != "dernier_prix" else "sans objet"}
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
        gr.HTML(
            '<p class="overline">Prévision mensuelle · données PAM</p>'
            "<h1>Prédiction prix Madagascar</h1>"
            '<p class="sub">Prévoir le prix des denrées dans les mois à venir, sur les marchés de Madagascar.</p>',
            elem_id="app-header")
        with gr.Tab("Prévision"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=280, elem_classes=["panel"]):
                    product = gr.Dropdown(choices, value=first, label="Produit")
                    market = gr.Dropdown(markets, value=market0, label="Marché")
                    month = gr.Dropdown([], label="Mois à prévoir")
                    price = gr.Number(label="Dernier prix relevé (Ar)", info="Modifiez-le pour tester un autre prix.")
                    run = gr.Button("Prévoir", variant="primary")
                with gr.Column(scale=4):
                    # Résultat (carte KPI) en tête, puis les deux graphiques côte à côte : pleine largeur exploitée.
                    answer = gr.HTML(elem_classes=["result"])
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3, min_width=380):
                            chart = gr.Plot(show_label=False, elem_classes=["chart"])
                        with gr.Column(scale=2, min_width=320):
                            why = gr.Plot(show_label=False, elem_classes=["chart"])
        with gr.Tab("Carte") as map_tab:
            gr.Markdown("Variation de prix prévue d'ici le mois visé, marché par marché. "
                        "Survolez un point pour voir le prix actuel, le prix prévu et le pourcentage.")
            gr.HTML(
                '<div class="legend">'
                f'<span><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="6" fill="{MAP_DOWN}">'
                '</circle></svg>Baisse de prix prévue</span>'
                f'<span><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="6" fill="{MAP_UP}">'
                '</circle></svg>Hausse de prix prévue</span>'
                '<span class="muted">Teinte pâle : variation faible</span></div>')
            map_product = gr.Dropdown(choices, value=first, label="Produit", elem_classes=["field-narrow"])
            country = gr.Plot(show_label=False, elem_classes=["chart"])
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
            # Test et validation côte à côte : comparaison directe, et pleine largeur sur desktop.
            with gr.Row(equal_height=False):
                with gr.Column(min_width=360):
                    gr.Markdown("### Test final")
                    gr.Dataframe(_score_table(m["test"]), interactive=False)
                with gr.Column(min_width=360):
                    gr.Markdown("### Choix du modèle (période de validation)")
                    gr.Dataframe(_score_table(m["validation"]), interactive=False)
            gr.Plot(plots.by_horizon(m["par_horizon"]), show_label=False, elem_classes=["chart"])
            with gr.Row(equal_height=False):
                with gr.Column(min_width=420):
                    gr.Plot(plots.by_product(m["par_produit"][:12]), show_label=False, elem_classes=["chart"])
                with gr.Column(min_width=420):
                    gr.Plot(plots.importance(m["importance"], LABELS), show_label=False, elem_classes=["chart"])
            worse = [labels.product(r["produit"]) for r in m["par_produit"] if r["mae_modele"] > r["mae_dernier_prix"]]
            if worse:
                gr.HTML('<div class="note note-warn"><span>Le modèle fait moins bien que la méthode simple '
                        f'pour : {", ".join(worse)}.</span></div>')
        with gr.Tab("Surveillance"):
            if drift:
                since, until = map(labels.month, drift["recent"])
                ok = not drift["alerte"]
                gr.HTML(f'<div class="status {"status-ok" if ok else "status-warn"}">'
                        f'{"Pas de dérive globale" if ok else "Dérive marquée des données récentes"}</div>')
                gr.Markdown(
                    f"Evidently compare {number(drift['lignes'][1])} relevés récents "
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
