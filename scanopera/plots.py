"""Graphiques interactifs (Plotly)."""
import pandas as pd
import plotly.graph_objects as go

from . import labels

# Vert profond (accent principal), terracotta (prévision / effet à la hausse), sable chaud (référence), brique (réservé).
GREEN, ORANGE, GREY, RED = "#2f6b4f", "#b4531f", "#d9d0bf", "#a3341f"


def _style(fig: go.Figure, height: int = 420, **layout) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10), hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", color="#8a8172"),
        title_font=dict(family="Spectral, Georgia, serif", color="#2b2419", size=16),
        legend=dict(orientation="h", y=-0.15), separators=", ", **layout)
    fig.update_xaxes(gridcolor="rgba(120,113,108,.15)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(120,113,108,.15)", zeroline=False)
    return fig


def forecast(history: pd.DataFrame, p: dict, path: pd.DataFrame) -> go.Figure:
    now = pd.Timestamp(p["current_month"])
    # Un mois sans relevé coupe la ligne au lieu d'être masqué.
    line = history.set_index("month")["price"].asfreq("MS")
    x = [now, *pd.to_datetime(path["month"])]
    low, mid, high = ([p["current_price"], *path[c]] for c in ("low", "forecast", "high"))
    hover = "%{x|%m/%Y} : %{y:,.0f} Ar<extra></extra>"
    fig = go.Figure()
    fig.add_scatter(x=x + x[::-1], y=high + low[::-1], mode="lines", fill="toself", fillcolor="rgba(180,83,31,.13)",
                    line=dict(width=0), hoverinfo="skip", name="Fourchette à 80 %")
    fig.add_scatter(x=line.index, y=line, mode="lines+markers", name="Prix relevé",
                    line=dict(color=GREEN, width=2), marker=dict(size=5), hovertemplate=hover)
    fig.add_scatter(x=x, y=mid, mode="lines+markers", name="Prévision", hovertemplate=hover,
                    line=dict(color=ORANGE, width=2, dash="dot"), marker=dict(size=[0] + [6] * (len(x) - 2) + [12]))
    _style(fig, title=f"{labels.product(p['product'])}, marché de {p['market']}",
           yaxis_title=f"Ariary / {labels.unit(p['unit'])}")
    fig.update_xaxes(range=[max(line.index[0], now - pd.DateOffset(months=30)), x[-1] + pd.DateOffset(months=1)])
    return fig


def effects(values: dict[str, float]) -> go.Figure:
    items = sorted(values.items(), key=lambda x: abs(x[1]))
    fig = go.Figure(go.Bar(
        x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
        marker_color=[ORANGE if v > 0 else GREEN for _, v in items],
        hovertemplate="%{y} : %{x:+.2f} points<extra></extra>"))
    return _style(fig, 280, title="Ce qui pousse la prévision", xaxis_title="Effet sur la variation prévue (points de %)")


def country_map(rows: pd.DataFrame, product: str) -> go.Figure:
    bound = max(1.0, float(rows["change_pct"].abs().quantile(0.95)))
    fig = go.Figure(go.Scattermap(
        lat=rows["latitude"], lon=rows["longitude"], mode="markers",
        marker=dict(size=13, color=rows["change_pct"], cmin=-bound, cmax=bound, colorscale="RdYlGn", reversescale=True,
                    colorbar=dict(title="Variation<br>prévue (%)")),
        text=rows["market"], customdata=rows[["admin1", "price", "forecast", "change_pct", "month", "target_month"]],
        hovertemplate="<b>%{text}</b> (%{customdata[0]})<br>%{customdata[4]} : %{customdata[1]:,.0f} Ar"
                      "<br>%{customdata[5]} : %{customdata[2]:,.0f} Ar (%{customdata[3]:+.1f} %)<extra></extra>"))
    fig.update_layout(map=dict(style="open-street-map", center=dict(lat=-19.5, lon=46.7), zoom=4.3))
    until = labels.month(rows["target_month"].max())
    return _style(fig, 620, title=f"{labels.product(product)} : variation prévue d'ici {until}")


def by_product(rows: list[dict]) -> go.Figure:
    rows = rows[::-1]
    names = [labels.product(r["produit"]) for r in rows]
    fig = go.Figure()
    for key, label, color in (("mae_dernier_prix", "Dernier prix relevé", GREY), ("mae_modele", "Modèle", GREEN)):
        fig.add_bar(y=names, x=[r[key] for r in rows], name=label, orientation="h", marker_color=color,
                    hovertemplate="%{y} : %{x:,.0f} Ar<extra>" + label + "</extra>")
    return _style(fig, 140 + 34 * len(rows), title="Erreur moyenne par produit (test)", xaxis_title="Ariary",
                  barmode="group")


def by_horizon(rows: list[dict]) -> go.Figure:
    fig = go.Figure()
    for key, label, color in (("mae_dernier_prix", "Dernier prix relevé", GREY), ("mae_modele", "Modèle", GREEN)):
        fig.add_scatter(x=[r["horizon"] for r in rows], y=[r[key] for r in rows], name=label, mode="lines+markers",
                        line=dict(color=color, width=2),
                        hovertemplate="%{x} mois : %{y:,.0f} Ar<extra>" + label + "</extra>")
    fig.update_yaxes(rangemode="tozero")
    return _style(fig, 380, title="Erreur selon la distance (test)", xaxis_title="Mois après le dernier relevé",
                  yaxis_title="Erreur moyenne (Ar)")


def importance(values: dict[str, float], names: dict[str, str]) -> go.Figure:
    items = list(values.items())[:8][::-1]
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[names.get(k, k) for k, _ in items],
                           orientation="h", marker_color=GREEN, hovertemplate="%{y} : %{x:.4f}<extra></extra>"))
    return _style(fig, 400, title="Variables les plus utiles", xaxis_title="Hausse de l'erreur si la variable est mélangée")
