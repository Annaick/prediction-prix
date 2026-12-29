---
title: Prédiction prix Madagascar
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Scanopera

Prévision du **prix des denrées le mois suivant** sur les marchés de Madagascar, avec un pipeline MLOps complet.
Projet universitaire de Master 1, cours d'intelligence artificielle.

![Pipeline](docs/pipeline.png)

## Résultats

Test sur 6 505 prix jamais vus (juillet 2025 à août 2026). Le découpage est chronologique : le modèle ne voit jamais le futur.

| Méthode | Erreur moyenne | Erreur en % | Bon sens de variation |
|---|---|---|---|
| Même prix que ce mois-ci (référence) | 505,9 Ar | 12,87 % | sans objet |
| Moyenne des 3 derniers mois | 527,8 Ar | 13,49 % | 43,7 % |
| **Forêt aléatoire (retenue)** | **483,3 Ar** | **12,31 %** | **67,5 %** |

- Le modèle fait **4,5 % d'erreur en moins** que la référence. Le gain est modeste : un quart des prix ne change pas d'un mois à l'autre.
- La fourchette annoncée à 80 % contient le vrai prix dans 78,7 % des cas.
- Il fait **moins bien** que la référence pour les haricots rouges, le manioc sec et, de peu, le manioc frais.

## Analyse

Le modèle bat la référence « même prix » sur **9 des 12 produits** testés, surtout les mieux suivis et les plus standardisés. Les gains les plus nets vont au **niébé blanc** (573,6 contre 637,5 Ar, soit −10 %), au **riz importé** et au **riz local** (environ −5 à −7 %, avec les plus petites erreurs, ~230-240 Ar) et à l'**huile végétale emballée**. Les deux variables les plus utiles sont l'écart de prix au reste du pays (`vs_country`) et à la région (`vs_region`) : le modèle exploite surtout le fait qu'un marché en retard sur les autres tend à rattraper.

À l'inverse, il **échoue** sur les **haricots rouges** (632,3 contre 492,6 Ar, soit +28 % d'erreur), sur le **manioc sec** (216,2 contre 184,2 Ar) et, de très peu, sur le **manioc frais**. Les haricots rouges sont le produit le moins observé du test (163 relevés) : trop peu d'historique pour un signal fiable. Pour le manioc, les prix sont bas et stables, si bien que « garder le prix du mois » est déjà difficile à battre et que le modèle ne fait qu'ajouter du bruit. Le gain d'ensemble reste donc modeste (−4,5 % d'erreur) : environ un quart des prix ne bouge pas d'un mois sur l'autre.

## Étapes

| Étape | Outils | Fichiers |
|---|---|---|
| 1. Entraînement | scikit-learn, DVC, MLflow | `scanopera/data.py`, `features.py`, `train.py`, `dvc.yaml`, `params.yaml` |
| 2. Code | FastAPI, Gradio, Plotly | `app.py`, `scanopera/api.py`, `service.py`, `ui.py`, `plots.py` |
| 3. CI/CD | GitHub Actions | `.github/workflows/ci-cd.yml`, `tests/` |
| 4. Build | Docker | `Dockerfile` |
| 5. Déploiement | Hugging Face Spaces | `deploy.py` |
| 6. Monitoring | Evidently AI | `scanopera/monitor.py`, `reports/` |

## Démarrage

Python 3.12 est nécessaire.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

dvc repro                          # données, entraînement, monitoring
pytest                             # tests
python app.py                      # http://localhost:7860, API sur /docs
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## API

```bash
curl -X POST http://localhost:7860/predict -H "Content-Type: application/json" \
  -d '{"market": "Vohipeno", "product": "Rice (local)"}'
```

| Route | Rôle |
|---|---|
| `POST /predict` | Prix prévu, fourchette et variation. `price` est facultatif. |
| `GET /series` | Produits, ou marchés d'un produit (`?product=`) |
| `GET /model` | Mesures du modèle |
| `GET /health` | État du service |

## Déploiement

La CI déploie à chaque push sur `main` si le dépôt GitHub contient :
- la variable `HF_SPACE` (`utilisateur/scanopera`) ;
- le secret `HF_TOKEN` (jeton Hugging Face avec droit d'écriture).

## Données

[Programme alimentaire mondial (PAM), prix alimentaires à Madagascar](https://data.humdata.org/dataset/wfp-food-prices-for-madagascar),
via Humanitarian Data Exchange, licence CC BY-IGO. Fichier téléchargé le 29 décembre 2026 : 38 632 relevés, de janvier 2004 à août 2026.

## Limites

- Les relevés sont irréguliers et la plupart des prix sont agrégés.
- Le suivi du PAM s'est beaucoup élargi en 2025 : Evidently signale une dérive sur toutes les variables surveillées.
- Ni les cyclones, ni le taux de change, ni les décisions publiques ne sont pris en compte.
- Ne pas utiliser ce modèle seul pour une décision d'achat ou d'aide.
