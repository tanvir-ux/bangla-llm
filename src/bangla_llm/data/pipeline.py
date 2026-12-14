"""End-to-end corpus cleaning: ingest, normalize, filter, dedup, shard."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bangla_llm import __version__
from bangla_llm.data.dedup import DedupConfig, exact_key, near_duplicate_indices
from bangla_llm.data.normalize import NormalizeConfig, normalize_text
from bangla_llm.data.quality import LangConfig, QualityConfig, passes_langid, quality_reason
from bangla_llm.data.sources import Document, iter_documents, load_catalog, resolve_source
from bangla_llm.paths import repo_root
from bangla_llm.yaml_util import canonical_sha256


@dataclass
class PipelineConfig:
    output_dir: Path
    dataset_name: str
    dataset_license: str
    sources: list[dict[str, Any]]
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    langid: LangConfig = field(default_factory=LangConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    dedup_enabled: bool = True
    near_dedup_enabled: bool = True
    max_docs_per_shard: int = 100_000
    max_bytes_per_shard: int = 64_000_000
    raw: dict[str, Any] = field(default_factory=dict)


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def pipeline_config_from_dict(data: dict[str, Any]) -> PipelineConfig:
    shards = _section(data, "shards")
    dedup_raw = _section(data, "dedup")
    return PipelineConfig(
        output_dir=Path(data["output_dir"]),
        dataset_name=str(data.get("dataset_name", "bangla-corpus")),
        dataset_license=str(data.get("dataset_license", "other")),
        sources=list(data["sources"]),
        normalize=NormalizeConfig(**_section(data, "normalize")),
        langid=LangConfig(**_section(data, "langid")),
        quality=QualityConfig(**_section(data, "quality")),
        dedup=DedupConfig(
            ngram=int(dedup_raw.get("ngram", 5)),
            num_perm=int(dedup_raw.get("num_perm", 64)),
            threshold=float(dedup_raw.get("threshold", 0.8)),
            seed=int(dedup_raw.get("seed", 17)),
            pairwise_limit=int(dedup_raw.get("pairwise_limit", 5000)),
            lsh_rows=int(dedup_raw.get("lsh_rows", 4)),
        ),
        dedup_enabled=bool(dedup_raw.get("exact", True)),
        near_dedup_enabled=bool(dedup_raw.get("near", True)),
        max_docs_per_shard=int(shards.get("max_docs", 100_000)),
        max_bytes_per_shard=int(shards.get("max_bytes", 64_000_000)),
        raw=data,
    )


@dataclass
class _Kept:
    document: Document
    text: str


def _filter_documents(
    documents: list[Document],
    config: PipelineConfig,
) -> tuple[list[_Kept], dict[str, Any]]:
    kept: list[_Kept] = []
    reasons: Counter[str] = Counter()
    stats: dict[str, Any] = {
        "input_docs": len(documents),
        "dropped_empty": 0,
        "dropped_lang": 0,
        "dropped_quality": 0,
    }
    for document in documents:
        text = normalize_text(document.text, config.normalize)
        if not text:
            stats["dropped_empty"] += 1
            continue
        if not passes_langid(text, config.langid):
            stats["dropped_lang"] += 1
            continue
        reason = quality_reason(text, config.quality)
        if reason:
            stats["dropped_quality"] += 1
            reasons[reason] += 1
            continue
        kept.append(_Kept(document=document, text=text))
    stats["quality_reasons"] = dict(reasons)
    return kept, stats


def _dedup(kept: list[_Kept], config: PipelineConfig, stats: dict[str, Any]) -> list[_Kept]:
    stats["dropped_exact"] = 0
    stats["dropped_near"] = 0
    if config.dedup_enabled:
        seen: set[str] = set()
        unique: list[_Kept] = []
        for item in kept:
            key = exact_key(item.text)
            if key in seen:
                stats["dropped_exact"] += 1
                continue
            seen.add(key)
            unique.append(item)
        kept = unique
    if config.near_dedup_enabled and kept:
        drop = set(near_duplicate_indices([item.text for item in kept], config.dedup))
        stats["dropped_near"] = len(drop)
        kept = [item for index, item in enumerate(kept) if index not in drop]
    stats["output_docs"] = len(kept)
    return kept


def _write_shards(kept: list[_Kept], config: PipelineConfig) -> list[dict[str, Any]]:
    shard_dir = config.output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, Any]] = []
    handle = None
    docs_in_shard = 0
    bytes_in_shard = 0
    shard_index = 0
    path: Path | None = None

    def _open_next() -> None:
        nonlocal handle, docs_in_shard, bytes_in_shard, shard_index, path
        if handle is not None:
            handle.close()
        path = shard_dir / f"shard-{shard_index:05d}.jsonl"
        handle = path.open("w", encoding="utf-8")
        docs_in_shard = 0
        bytes_in_shard = 0
        shard_index += 1

    def _close_current() -> None:
        nonlocal handle
        if handle is None or path is None:
            return
        handle.close()
        shards.append(
            {
                "path": str(path.relative_to(config.output_dir)),
                "docs": docs_in_shard,
                "bytes": bytes_in_shard,
            }
        )
        handle = None

    for item in kept:
        record = {
            "id": item.document.id,
            "text": item.text,
            "source": item.document.source,
            "source_id": item.document.source_id,
        }
        if item.document.meta:
            record["meta"] = item.document.meta
        line = json.dumps(record, ensure_ascii=False) + "\n"
        encoded = line.encode("utf-8")
        if handle is None:
            _open_next()
        assert handle is not None
        if docs_in_shard > 0 and (
            docs_in_shard >= config.max_docs_per_shard
            or bytes_in_shard + len(encoded) > config.max_bytes_per_shard
        ):
            _close_current()
            _open_next()
            assert handle is not None
        handle.write(line)
        docs_in_shard += 1
        bytes_in_shard += len(encoded)
    _close_current()
    return shards


def _sources_table(sources: list[dict[str, Any]]) -> str:
    lines = [
        "| source | kind | licence | url |",
        "| --- | --- | --- | --- |",
    ]
    for spec in sources:
        lines.append(
            "| {name} | {kind} | {license} | {url} |".format(
                name=spec.get("name", ""),
                kind=spec.get("kind", ""),
                license=str(spec.get("license", "")).replace("|", "/"),
                url=spec.get("dataset_url", spec.get("path", "")),
            )
        )
    return "\n".join(lines)


def _write_dataset_card(
    config: PipelineConfig,
    stats: dict[str, Any],
    sources: list[dict[str, Any]],
    config_sha: str,
) -> None:
    template = (repo_root() / "templates" / "dataset_card.md").read_text(encoding="utf-8")
    card = template
    replacements = {
        "dataset_name": config.dataset_name,
        "dataset_license": config.dataset_license,
        "sources_table": _sources_table(sources),
        "digit_mode": config.normalize.digits,
        "threshold": str(config.dedup.threshold),
        "num_perm": str(config.dedup.num_perm),
        "ngram": str(config.dedup.ngram),
        "config_sha256": config_sha,
        "package_version": __version__,
        **{key: str(value) for key, value in stats.items() if not isinstance(value, dict)},
        "quality_reasons": json.dumps(stats.get("quality_reasons", {}), ensure_ascii=False),
    }
    for key, value in replacements.items():
        card = card.replace("${" + key + "}", value)
    (config.output_dir / "dataset_card.md").write_text(card, encoding="utf-8")


def run_pipeline(config: PipelineConfig, catalog: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run the cleaning pipeline and return the manifest."""
    catalogue = catalog if catalog is not None else load_catalog()
    resolved = [resolve_source(entry, catalogue) for entry in config.sources]
    documents: list[Document] = []
    for spec in resolved:
        documents.extend(iter_documents(spec))
    kept, stats = _filter_documents(documents, config)
    kept = _dedup(kept, config, stats)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    shards = _write_shards(kept, config)
    config_sha = canonical_sha256(config.raw)
    manifest = {
        "package_version": __version__,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_name": config.dataset_name,
        "config_sha256": config_sha,
        "stats": stats,
        "shards": shards,
        "sources": [
            {
                "name": spec.get("name"),
                "kind": spec.get("kind"),
                "license": spec.get("license"),
                "dataset_url": spec.get("dataset_url", spec.get("path")),
            }
            for spec in resolved
        ],
    }
    (config.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_dataset_card(config, stats, resolved, config_sha)
    return manifest
