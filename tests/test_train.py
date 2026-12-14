import json
from pathlib import Path

import torch

from bangla_llm.train.config import learning_rate, load_train_config
from bangla_llm.train.distributed import apply_deepspeed_batch, fsdp_policy_from_file, load_json
from bangla_llm.train.model import TinyCausalLM
from bangla_llm.train.trainer import train
from bangla_llm.yaml_util import load_yaml


def _smoke(tmp_path: Path, **overrides) -> dict:
    raw = load_yaml("configs/train/smoke_cpu.yaml")
    raw["output_dir"] = str(tmp_path)
    raw["max_steps"] = 6
    raw["save_every"] = 3
    raw["log_every"] = 1
    raw.update(overrides)
    path = tmp_path / "config.yaml"
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return raw, load_train_config(path)


def test_learning_rate_warmup_then_decay():
    warmup = learning_rate(0, 1.0, warmup_steps=4, total_steps=10)
    later = learning_rate(3, 1.0, warmup_steps=4, total_steps=10)
    end = learning_rate(9, 1.0, warmup_steps=4, total_steps=10)
    assert warmup < later
    assert end < later


def test_smoke_trains_and_resumes(tmp_path: Path):
    raw, config = _smoke(tmp_path / "full")
    first = train(config)
    assert first["step"] == 6
    assert first["loss"] > 0
    log_path = Path(raw["output_dir"]) / "train_log.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert rows[-1]["loss"] < rows[0]["loss"]

    _, resumed_cfg = _smoke(
        tmp_path / "resume",
        resume_from=str(Path(raw["output_dir"]) / "checkpoint-3"),
        max_steps=6,
    )
    # Fresh directory, same data and seed, continued from step 3.
    resumed = train(resumed_cfg)
    assert resumed["step"] == 6
    full_state = torch.load(
        Path(raw["output_dir"]) / "checkpoint-6" / "model.pt",
        map_location="cpu",
        weights_only=True,
    )
    resume_state = torch.load(
        Path(resumed_cfg.output_dir) / "checkpoint-6" / "model.pt",
        map_location="cpu",
        weights_only=True,
    )
    for key, value in full_state.items():
        assert torch.allclose(value, resume_state[key], atol=1e-5, rtol=1e-5), key


def test_gradient_accumulation_matches_a_single_batch(tmp_path: Path):
    base = load_yaml("configs/train/smoke_cpu.yaml")
    base["max_steps"] = 1
    base["save_every"] = 1
    base["log_every"] = 1
    base["warmup_steps"] = 0
    base["grad_clip"] = 1e9
    import yaml

    single = dict(base)
    single["output_dir"] = str(tmp_path / "single")
    single["micro_batch_size"] = 4
    single["grad_accumulation"] = 1
    (tmp_path / "single.yaml").write_text(yaml.safe_dump(single), encoding="utf-8")
    train(load_train_config(tmp_path / "single.yaml"))

    accum = dict(base)
    accum["output_dir"] = str(tmp_path / "accum")
    accum["micro_batch_size"] = 2
    accum["grad_accumulation"] = 2
    (tmp_path / "accum.yaml").write_text(yaml.safe_dump(accum), encoding="utf-8")
    train(load_train_config(tmp_path / "accum.yaml"))

    left = torch.load(
        tmp_path / "single" / "checkpoint-1" / "model.pt", map_location="cpu", weights_only=True
    )
    right = torch.load(
        tmp_path / "accum" / "checkpoint-1" / "model.pt", map_location="cpu", weights_only=True
    )
    for key, value in left.items():
        assert torch.allclose(value, right[key], atol=1e-5, rtol=1e-5), key


def test_activation_checkpointing_matches_logits():
    torch.manual_seed(0)
    plain = TinyCausalLM(32, 32, 2, 4, 64, activation_checkpointing=False)
    torch.manual_seed(0)
    checked = TinyCausalLM(32, 32, 2, 4, 64, activation_checkpointing=True)
    checked.load_state_dict(plain.state_dict())
    inputs = torch.randint(0, 32, (2, 16))
    plain.eval()
    checked.eval()
    with torch.no_grad():
        left, _ = plain(inputs)
        right, _ = checked(inputs)
    assert torch.allclose(left, right, atol=1e-5, rtol=1e-5)
    checked.train()
    labels = torch.randint(0, 32, (2, 16))
    _, loss = checked(inputs, labels)
    loss.backward()
    assert checked.tok.weight.grad is not None


def test_fsdp_and_deepspeed_configs_parse():
    full = fsdp_policy_from_file("configs/train/fsdp_full_shard.yaml")
    assert full["sharding_strategy"] == "FULL_SHARD"
    grad = fsdp_policy_from_file("configs/train/fsdp_shard_grad_op.yaml")
    assert grad["sharding_strategy"] == "SHARD_GRAD_OP"
    zero2 = load_json("configs/train/ds_zero2.json")
    zero3 = load_json("configs/train/ds_zero3.json")
    assert zero2["zero_optimization"]["stage"] == 2
    assert zero3["zero_optimization"]["stage"] == 3
    filled = apply_deepspeed_batch(zero3, micro_batch=1, grad_accumulation=4, grad_clip=1.0, world_size=8)
    assert filled["train_batch_size"] == 32
    assert filled["train_micro_batch_size_per_gpu"] == 1
    for name in ("cpt_1b.yaml", "cpt_8b.yaml", "cpt_8b_zero3.yaml", "cpt_30b.yaml", "smoke_cpu.yaml"):
        load_train_config(f"configs/train/{name}")


def test_launch_scripts_parse_and_name_the_400_gpu_scale():
    import subprocess

    root = Path("scripts/launch")
    for script in sorted(root.iterdir()):
        subprocess.run(["bash", "-n", str(script)], check=True)
    multinode = (root / "torchrun_multinode.sh").read_text(encoding="utf-8")
    assert "NNODES:-50" in multinode
    assert "nproc_per_node" in multinode
    slurm = (root / "slurm_multinode.sbatch").read_text(encoding="utf-8")
    assert "--nodes=50" in slurm
    assert "--gpus-per-node=8" in slurm
    single = (root / "torchrun_1x8.sh").read_text(encoding="utf-8")
    assert "NPROC_PER_NODE:-8" in single
