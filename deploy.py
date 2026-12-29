"""Étape 5 : envoie l'application et le modèle entraîné vers le Space (variables HF_SPACE et HF_TOKEN)."""
import os

from huggingface_hub import HfApi

HfApi().upload_folder(
    repo_id=os.environ["HF_SPACE"], repo_type="space", folder_path=".",
    allow_patterns=["README.md", "app.py", "requirements.txt", "params.yaml", "metrics.json",
                    "scanopera/*.py", "models/model.pkl", "data/processed/*", "reports/*", "docs/pipeline.png"],
    commit_message=f"Déploiement {os.getenv('GITHUB_SHA', 'local')[:7]}")
