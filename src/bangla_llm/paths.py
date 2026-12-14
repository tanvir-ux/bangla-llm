"""Locate repository files from a source checkout or the working directory."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the directory that contains ``configs/data/sources.yaml``.

    ``paths.py`` lives at ``src/bangla_llm/paths.py``, so the checkout root is
    two parents up. An installed wheel does not ship the configs; the working
    directory is the fallback when commands are run from the clone.
    """
    here = Path(__file__).resolve()
    candidates = [here.parents[2], Path.cwd()]
    for candidate in candidates:
        if (candidate / "configs" / "data" / "sources.yaml").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find configs/data/sources.yaml beside the source tree or in the working directory."
    )
