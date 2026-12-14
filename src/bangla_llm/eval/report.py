"""Write per-checkpoint scores as JSON and Markdown.

Measured rows are whatever the caller passed in. Public tasks that were not
executed are written as ``not_run`` with an empty value. The writer does not
substitute a placeholder number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_report(
    checkpoint: str,
    measured: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    note: str,
) -> dict[str, Any]:
    return {
        "checkpoint": checkpoint,
        "note": note,
        "measured": measured,
        "not_run": skipped,
    }


def write_report(report: dict[str, Any], directory: str | Path) -> tuple[Path, Path]:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    json_path = path / "eval_report.json"
    md_path = path / "eval_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Evaluation report: {report['checkpoint']}",
        "",
        report["note"],
        "",
        "## Measured",
        "",
        "| task | metric | value | tokens |",
        "| --- | --- | --- | --- |",
    ]
    if not report["measured"]:
        lines.append("| — | — | — | — |")
    for row in report["measured"]:
        lines.append(
            "| {task} | {metric} | {value} | {tokens} |".format(
                task=row.get("task", ""),
                metric=row.get("metric", ""),
                value=row.get("value", ""),
                tokens=row.get("tokens", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Not run",
            "",
            "| task | dataset | licence | status |",
            "| --- | --- | --- | --- |",
        ]
    )
    if not report["not_run"]:
        lines.append("| — | — | — | — |")
    for row in report["not_run"]:
        lines.append(
            "| {task} | {dataset} | {license} | {status} |".format(
                task=row.get("task", ""),
                dataset=row.get("dataset_path", ""),
                license=row.get("license", ""),
                status=row.get("status", ""),
            )
        )
    lines.append("")
    return "\n".join(lines)
