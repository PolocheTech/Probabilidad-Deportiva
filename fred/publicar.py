"""Subir los resultados a un conjunto de datos de Hugging Face."""
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def subir_a_hugging_face(carpeta: Path | str, repo_id: str, token: str | None = None) -> None:
    """Sube la carpeta de salidas al conjunto de datos `repo_id` (por ejemplo "usuario/fred-datos").

    El token se toma del argumento o de la variable de entorno HF_TOKEN (nunca escrito en el código).
    """
    from huggingface_hub import HfApi  # se importa aquí para que el resto funcione sin esta librería

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(carpeta), repo_id=repo_id, repo_type="dataset",
                      commit_message="Actualización automática de Fred")
    log.info("Resultados subidos a https://huggingface.co/datasets/%s", repo_id)
