import json
from pathlib import Path

import torch
from torch import nn

from bangla_llm.eval.harness import (
    continuation_mean_logprob,
    list_task_files,
    lm_eval_command,
    load_tasks,
    select_choice,
)
from bangla_llm.eval.report import write_report
from bangla_llm.eval.run import run_eval
from bangla_llm.hub import push_checkpoint
from bangla_llm.train.config import load_train_config
from bangla_llm.train.trainer import train
from bangla_llm.yaml_util import load_yaml


class _PreferToken(nn.Module):
    def __init__(self, token: int, vocab: int = 8) -> None:
        super().__init__()
        self.token = token
        self.vocab = vocab
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, labels=None):
        logits = torch.full((*input_ids.shape, self.vocab), -5.0)
        logits[..., self.token] = 4.0
        return logits, None


def test_choice_scorer_picks_the_preferred_continuation():
    model = _PreferToken(3)
    context = [1, 2]
    winner, scores = select_choice(model, context, [[3, 3], [4, 4]], torch.device("cpu"))
    assert winner == 0
    assert scores[0] > scores[1]
    direct = continuation_mean_logprob(model, context, [3], torch.device("cpu"))
    assert direct > continuation_mean_logprob(model, context, [4], torch.device("cpu"))


def test_public_tasks_are_described_and_not_scored():
    tasks = load_tasks()
    names = {task["task"] for task in tasks}
    assert names == {"belebele_bn", "sib200_bn", "indicxnli_bn"}
    licences = {task["task"]: task["metadata"]["license"] for task in tasks}
    assert licences["belebele_bn"] == "CC BY-SA 4.0"
    assert licences["indicxnli_bn"] == "CC BY-NC 4.0"
    command = lm_eval_command("runs/cpt_8b/checkpoint-500", ["belebele_bn"], "results/gpu")
    assert "belebele_bn" in command
    assert "--include_path" in command
    assert list_task_files()


def test_smoke_eval_writes_measured_perplexity_and_skips_public_tasks(tmp_path: Path):
    raw = load_yaml("configs/train/smoke_cpu.yaml")
    raw["output_dir"] = str(tmp_path / "run")
    raw["max_steps"] = 2
    raw["save_every"] = 2
    import yaml

    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    train(load_train_config(cfg_path))
    eval_cfg = {
        "train_config": str(cfg_path),
        "checkpoint": str(tmp_path / "run" / "checkpoint-2"),
        "heldout_path": "data/sample/heldout.txt",
        "seq_len": 32,
        "max_sequences": 2,
        "device": "cpu",
        "output_dir": str(tmp_path / "eval"),
        "note": "unit test smoke",
    }
    eval_path = tmp_path / "eval.yaml"
    eval_path.write_text(yaml.safe_dump(eval_cfg), encoding="utf-8")
    report = run_eval(eval_path)
    assert report["measured"][0]["status"] == "measured"
    assert report["measured"][0]["value"] > 1
    assert report["measured"][0]["tokens"] > 0
    assert {row["status"] for row in report["not_run"]} == {"not_run"}
    assert all(row["value"] if False else "value" not in row for row in report["not_run"])
    text = (tmp_path / "eval" / "eval_report.md").read_text(encoding="utf-8")
    assert "not_run" in text
    payload = json.loads((tmp_path / "eval" / "eval_report.json").read_text(encoding="utf-8"))
    assert payload["measured"][0]["metric"] == "perplexity"
    write_report(payload, tmp_path / "copy")


def test_hub_dry_run_lists_files_and_does_not_upload(tmp_path: Path):
    folder = tmp_path / "checkpoint-1"
    folder.mkdir()
    (folder / "meta.json").write_text("{}", encoding="utf-8")
    plan = push_checkpoint(folder, "example/bangla-llm-test", dry_run=True)
    assert plan["dry_run"] is True
    assert plan["files"] == ["meta.json"]
    assert "uploaded" not in plan
