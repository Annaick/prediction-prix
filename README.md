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

Prévision du **prix des denrées pour les mois à venir** sur les marchés de Madagascar, avec un pipeline MLOps complet.
Projet universitaire de Master 1, cours d'intelligence artificielle.

![Pipeline](docs/pipeline.png)

## Résultats

Le dernier relevé date souvent de plusieurs mois. Le modèle prévoit donc de 1 à 12 mois après ce relevé, et l'application vise
par défaut le mois qui suit la date du jour.

Test sur 39 422 prévisions, pour des prix de juillet 2025 à août 2026. Le découpage est chronologique : le modèle ne voit jamais le futur.

| Méthode | Erreur moyenne | Erreur en % | Bon sens de variation |
|---|---|---|---|
| Garder le dernier prix relevé (référence) | 707,9 Ar | 18,2 % | sans objet |
| Moyenne des 3 derniers mois | 678,7 Ar | 17,5 % | 43,7 % |
| **Gradient boosting (retenu)** | **617,5 Ar** | **16,4 %** | **68,4 %** |

| Distance | Référence | Modèle | Gain |
|---|---|---|---|
| 1 mois | 505,9 Ar | 483,6 Ar | 4,4 % |
| 3 mois | 705,6 Ar | 605,5 Ar | 14,2 % |
| 5 mois | 748,0 Ar | 634,2 Ar | 15,2 % |
| 12 mois | 780,4 Ar | 662,8 Ar | 15,1 % |

- Le modèle fait **12,8 % d'erreur en moins** que la référence. Il est surtout utile à partir de 2 mois.
- Sur le test, la fourchette visée à 80 % ne contenait que 69,9 % des vrais prix : les prix récents bougent plus qu'avant.
  Celle de l'application est recalée sur ces erreurs récentes.
- Il fait **moins bien** que la référence pour les haricots rouges.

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
| `POST /predict` | Prix prévu, fourchette et variation. `month` (AAAA-MM) et `price` sont facultatifs. |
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
