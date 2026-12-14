"""Upload a checkpoint directory to the Hugging Face Hub.

``dry_run`` lists the files and does not call the Hub. A real upload requires
``HF_TOKEN`` or an explicit token and ``--push`` on the CLI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def checkpoint_files(directory: str | Path) -> list[str]:
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = sorted(
        str(path.relative_to(folder))
        for path in folder.rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    )
    if not files:
        raise ValueError(f"{folder} has no files to upload")
    return files


def push_checkpoint(
    directory: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    dry_run: bool = True,
    token: str | None = None,
    commit_message: str = "Upload checkpoint",
) -> dict[str, Any]:
    files = checkpoint_files(directory)
    plan: dict[str, Any] = {
        "repo_id": repo_id,
        "private": private,
        "dry_run": dry_run,
        "files": files,
    }
    if dry_run:
        return plan
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")
    api.upload_folder(
        folder_path=str(directory),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    plan["uploaded"] = True
    return plan
