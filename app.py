"""Point d'entrée unique : interface Gradio et API FastAPI sur le même port."""
import os

import spaces

from scanopera import ui
from scanopera.api import router


@spaces.GPU(duration=1)
def _zerogpu_marker() -> None:
    """L'offre gratuite de Hugging Face (ZeroGPU) exige une fonction GPU. Le modèle n'utilise que le processeur."""


def launch(**kwargs):
    # prevent_thread_lock rend la main tout de suite : on peut ainsi ajouter nos routes à l'application déjà créée.
    demo = ui.build()
    app, _, _ = demo.launch(
        theme=ui.THEME, css=ui.CSS, js=ui.FORCE_LIGHT, ssr_mode=False, prevent_thread_lock=True,
        app_kwargs={"docs_url": "/docs", "openapi_url": "/openapi.json", "title": "API Prédiction prix Madagascar"},
        **kwargs)
    # Nos routes passent avant celles de Gradio, qui capturent les chemins inconnus.
    count = len(app.router.routes)
    app.include_router(router)
    app.router.routes[:] = app.router.routes[count:] + app.router.routes[:count]
    # Le schéma OpenAPI déjà calculé ignore nos routes : on le vide pour que /docs les affiche.
    app.openapi_schema = None
    return demo


if __name__ == "__main__":
    launch(server_name=os.getenv("GRADIO_SERVER_NAME"), server_port=int(os.getenv("PORT", "7860"))).block_thread()
