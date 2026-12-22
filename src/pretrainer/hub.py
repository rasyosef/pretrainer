"""Hugging Face Hub helpers. Auth comes from HF_TOKEN or `hf auth login`."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def push_folder_to_hub(
    local_dir: str | Path,
    repo_id: str,
    private: bool = False,
    commit_message: str = "Upload with pretrainer",
) -> str:
    """Create ``repo_id`` (if needed) and upload ``local_dir`` to it. Returns the repo URL."""
    from huggingface_hub import HfApi

    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        raise FileNotFoundError(f"{local_dir} is not a directory")
    api = HfApi()
    url = api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, commit_message=commit_message)
    logger.info("Pushed %s to %s", local_dir, url)
    return str(url)
