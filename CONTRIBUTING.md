# Contribuer

Chacun travaille depuis son propre compte GitHub, sur sa branche, puis ouvre une pull request.

```bash
git switch -c ma-tache
# modifier, puis vérifier
ruff check . && pytest
git commit -am "Décrire le changement"
git push -u origin ma-tache
```

## Tâches à prendre

| Tâche | Fichier | Fini quand |
|---|---|---|
| A. Tester `GET /model` : la réponse contient `modele` et `test` | `tests/test_api.py` | `pytest` passe |
| B. Tester les noms français : `month("2026-08")` donne « août 2026 », un produit inconnu garde son nom | `tests/test_labels.py` (nouveau) | `pytest` passe |
| C. Ajouter une section « Analyse » : pour quels produits le modèle aide, pour lesquels il échoue, et pourquoi | `README.md`, chiffres dans `metrics.json` | 5 à 10 lignes relues par un autre membre |
| D. Ajouter une aide courte dans l'onglet Carte : que veulent dire le rouge et le vert | `scanopera/ui.py` | Le texte s'affiche dans l'application |
