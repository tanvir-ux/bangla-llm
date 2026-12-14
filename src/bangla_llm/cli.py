"""Command-line entry points. Logic lives in the subpackages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bangla_llm.data.pipeline import pipeline_config_from_dict, run_pipeline
from bangla_llm.yaml_util import load_yaml


def data_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean a Bangla corpus into JSONL shards")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = pipeline_config_from_dict(load_yaml(args.config))
    manifest = run_pipeline(config)
    print(json.dumps(manifest["stats"], ensure_ascii=False, indent=2))
    return 0


def tokenizer_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train or benchmark a Bengali tokenizer extension")
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train", help="Train SentencePiece and merge it into a base tokenizer")
    train_parser.add_argument("--config", required=True)
    bench_parser = sub.add_parser("benchmark", help="Report fertility and compression")
    bench_parser.add_argument("--config", required=True)
    bench_parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    if args.command == "train":
        from bangla_llm.tokenizer.merge import train_and_merge

        extended = train_and_merge(config)
        print(
            json.dumps(
                {
                    "output_dir": config["output_dir"],
                    "base_vocab_size": extended.base_vocab_size,
                    "vocab_size": extended.vocab_size,
                    "added": len(extended.added),
                },
                indent=2,
            )
        )
        return 0
    from bangla_llm.tokenizer.benchmark import benchmark_tokenizers, write_benchmark
    from bangla_llm.tokenizer.merge import BengaliExtendedTokenizer, load_base_tokenizer
    from bangla_llm.tokenizer.train import load_texts

    texts = load_texts(Path(config["benchmark_corpus"]), config.get("text_field", "text"))
    pristine = Path(config["output_dir"]) / "base_original"
    if pristine.is_dir():
        config = {**config, "base_tokenizer_path": str(pristine)}
        config.pop("base_model", None)
        config.pop("base_corpus", None)
    base = load_base_tokenizer(config)
    extended = BengaliExtendedTokenizer.load(config["output_dir"])
    report = benchmark_tokenizers(base, extended, texts, label=str(config.get("label", "sample")))
    write_benchmark(report, Path(args.output))
    print(json.dumps(report, indent=2))
    return 0


def train_main(argv: list[str] | None = None) -> int:
    from bangla_llm.train.trainer import main

    return main(argv)


def eval_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a checkpoint and write JSON/Markdown")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    from bangla_llm.eval.run import run_eval

    report = run_eval(args.config, output_dir=args.output)
    print(json.dumps({"measured": report["measured"]}, indent=2))
    return 0


def plan_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the training-plan tables")
    parser.add_argument("--output", default=None, help="Also write the markdown to this path")
    args = parser.parse_args(argv)
    from bangla_llm.planning.estimate import render_markdown

    text = render_markdown()
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    return 0


def hub_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload a checkpoint directory to the Hugging Face Hub")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--push", action="store_true")
    parser.add_argument("--commit-message", default="Upload checkpoint")
    args = parser.parse_args(argv)
    from bangla_llm.hub import push_checkpoint

    plan = push_checkpoint(
        args.checkpoint,
        args.repo_id,
        private=args.private,
        dry_run=not args.push,
        commit_message=args.commit_message,
    )
    print(json.dumps(plan, indent=2))
    return 0
