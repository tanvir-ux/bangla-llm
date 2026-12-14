"""Load documents from local JSONL or a Hugging Face dataset.

``configs/data/sources.yaml`` is the licence catalogue. A pipeline config
selects catalogue entries by id, or describes a local file inline.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bangla_llm.paths import repo_root
from bangla_llm.yaml_util import load_yaml


def catalog_path() -> Path:
    return repo_root() / "configs" / "data" / "sources.yaml"


@dataclass
class Document:
    id: str
    text: str
    source: str
    source_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def load_catalog(path: Path | None = None) -> dict[str, dict[str, Any]]:
    raw = load_yaml(path or catalog_path())
    sources = raw.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("sources catalogue must be a non-empty mapping")
    for name, spec in sources.items():
        if not isinstance(spec, dict):
            raise ValueError(f"source {name} must be a mapping")
        for key in ("license", "dataset_url", "kind"):
            if key not in spec:
                raise ValueError(f"source {name} is missing {key}")
    return sources


def resolve_source(entry: dict[str, Any], catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Merge a pipeline source entry with the catalogue."""
    if "catalog" in entry:
        name = entry["catalog"]
        if name not in catalog:
            raise KeyError(f"unknown catalogue source: {name}")
        spec = dict(catalog[name])
        spec.update({key: value for key, value in entry.items() if key != "catalog"})
        spec.setdefault("name", name)
    else:
        spec = dict(entry)
    spec.setdefault("name", spec.get("kind", "source"))
    if spec.get("license_review_required") and not spec.get("acknowledge_license"):
        raise ValueError(
            f"{spec['name']} requires acknowledge_license: true. "
            "Read the licence notes in configs/data/sources.yaml before enabling it."
        )
    return spec


def _row_text(row: dict[str, Any], field_name: str) -> str:
    value = row.get(field_name, "")
    if value is None:
        return ""
    return str(value)


def iter_local_jsonl(spec: dict[str, Any]) -> Iterator[Document]:
    path = Path(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    text_field = spec.get("text_field", "text")
    id_field = spec.get("id_field", "id")
    max_docs = spec.get("max_docs")
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            doc_id = str(row.get(id_field) or f"{spec['name']}-{line_number}")
            yield Document(
                id=doc_id,
                text=_row_text(row, text_field),
                source=str(spec["name"]),
                source_id=str(row.get(id_field)) if row.get(id_field) is not None else None,
                meta={key: row[key] for key in spec.get("meta_fields", []) if key in row},
            )
            count += 1
            if max_docs is not None and count >= int(max_docs):
                break


def iter_huggingface(spec: dict[str, Any]) -> Iterator[Document]:
    """Stream a Hugging Face dataset. Imports ``datasets`` on use."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {
        "path": spec["hub_id"],
        "split": spec.get("split", "train"),
        "streaming": True,
    }
    if spec.get("subset"):
        kwargs["name"] = spec["subset"]
    if spec.get("data_dir"):
        kwargs["data_dir"] = spec["data_dir"]
    token = spec.get("token")
    if token:
        kwargs["token"] = token
    dataset = load_dataset(**kwargs)
    text_field = spec.get("text_field", "text")
    id_field = spec.get("id_field", "id")
    meta_fields = list(spec.get("meta_fields", []))
    max_docs = spec.get("max_docs")
    for index, row in enumerate(dataset):
        if max_docs is not None and index >= int(max_docs):
            break
        source_id = row.get(id_field)
        doc_id = str(source_id) if source_id not in (None, "") else f"{spec['name']}-{index}"
        meta = {key: row[key] for key in meta_fields if key in row}
        yield Document(
            id=doc_id,
            text=_row_text(row, text_field),
            source=str(spec["name"]),
            source_id=str(source_id) if source_id not in (None, "") else None,
            meta=meta,
        )


def iter_documents(spec: dict[str, Any]) -> Iterator[Document]:
    kind = spec.get("kind")
    if kind == "local":
        yield from iter_local_jsonl(spec)
        return
    if kind == "huggingface":
        yield from iter_huggingface(spec)
        return
    raise ValueError(f"unsupported source kind: {kind}")
