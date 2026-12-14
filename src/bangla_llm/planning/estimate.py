"""Planning math for continued pretraining.

Every figure this module returns is computed from the constants below.
None of them is a measured loss, throughput, or benchmark score.

Parameter count is the exact sum for a bias-free SwiGLU / grouped-query
decoder:

    kv = d_model * n_kv_heads / n_heads
    attn = 2 * d_model^2 + 2 * d_model * kv
    mlp = 3 * d_model * d_ff
    layer = attn + mlp + 2 * d_model
    total = vocab * d_model + n_layers * layer + d_model
            + (0 if embeddings are tied else vocab * d_model)

Training FLOPs use the requested convention ``C = 6 * N * D`` with ``N`` the
total parameter count (embeddings included). That over-counts embedding
FLOPs relative to a non-embedding-only estimate, so it is a conservative
planning figure. The non-embedding count is reported beside it.

AdamW in bf16 is counted as 16 bytes per parameter: 2 (weights) + 2
(gradients) + 4 (fp32 master) + 4 (moment 1) + 4 (moment 2).

ZeRO-2 / FSDP ``SHARD_GRAD_OP`` keeps bf16 weights replicated (2 bytes) and
shards gradients plus optimizer state (14 bytes). ZeRO-3 / FSDP
``FULL_SHARD`` shards all 16 bytes. Activation checkpointing is estimated as
one bf16 residual per layer: ``n_layers * batch * seq * d_model * 2``.

Wall-clock uses dense BF16 peak, not the sparse tensor-core figure, because
training does not use 2:4 structured sparsity. Model FLOPs utilization is an
assumption (default 0.35), not a profile.
"""

from __future__ import annotations

from dataclasses import dataclass

MFU = 0.35
USABLE_MEMORY_FRACTION = 0.90
SEQ_LEN = 4096
MICRO_BATCH = 1
GPUS_PER_NODE = 8

# Decimal gigabytes, matching the way the cited product pages print "GB".
_GB = 10**9


@dataclass(frozen=True)
class Architecture:
    key: str
    family: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab: int
    tied_embeddings: bool
    notes: str


@dataclass(frozen=True)
class Accelerator:
    name: str
    memory_gb: float
    bf16_tflops_dense: float
    bf16_tflops_sparse: float
    source: str

    @property
    def dense_flops(self) -> float:
        return self.bf16_tflops_dense * 1e12


ARCHITECTURES: dict[str, Architecture] = {
    "1b": Architecture(
        key="1b",
        family="Llama 3.2 1B shape",
        n_layers=16,
        d_model=2048,
        n_heads=32,
        n_kv_heads=8,
        d_ff=8192,
        vocab=128256,
        tied_embeddings=True,
        notes=(
            "Bias-free SwiGLU and grouped-query attention with tied embeddings. "
            "The formula reproduces 1,235,814,400 parameters for this shape."
        ),
    ),
    "8b": Architecture(
        key="8b",
        family="Llama 3.1 8B shape",
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        d_ff=14336,
        vocab=128256,
        tied_embeddings=False,
        notes=(
            "Untied embeddings. The formula reproduces 8,030,261,248 parameters, "
            "the standard count for the Llama 3.1 8B configuration."
        ),
    ),
    "30b": Architecture(
        key="30b",
        family="30B-class planning shape",
        n_layers=60,
        d_model=5120,
        n_heads=40,
        n_kv_heads=8,
        d_ff=27648,
        vocab=128256,
        tied_embeddings=False,
        notes=(
            "A planning shape in the same SwiGLU / GQA style, sized near 30B. "
            "It is not a claim that a published checkpoint has this exact count."
        ),
    ),
}

# Tokens seen, including repeated epochs of the public Bangla pool.
# These are planning targets, not the output of a scaling-law fit.
# Published pool sizes used as context (not re-measured here):
# CulturaX card, Bangla row: 9.57B tokens; Sangraha card, ben total: about 30.0B tokens.
TOKEN_BUDGETS: dict[str, dict[str, int]] = {
    "1b": {
        "continued_pretraining": 20_000_000_000,
        "high_quality_replay": 4_000_000_000,
        "cooldown": 1_000_000_000,
    },
    "8b": {
        "continued_pretraining": 50_000_000_000,
        "high_quality_replay": 8_000_000_000,
        "cooldown": 2_000_000_000,
    },
    "30b": {
        "continued_pretraining": 80_000_000_000,
        "high_quality_replay": 12_000_000_000,
        "cooldown": 3_000_000_000,
    },
}

ACCELERATORS: dict[str, Accelerator] = {
    "H200": Accelerator(
        name="H200_SXM",
        memory_gb=141,
        bf16_tflops_sparse=1979,
        bf16_tflops_dense=1979 / 2,
        source=(
            "NVIDIA H200 product page, BFLOAT16 Tensor Core 1,979 TFLOPS with the "
            "footnote that the figure is with sparsity. Dense peak used here is half."
        ),
    ),
    "B200": Accelerator(
        name="B200_SXM",
        memory_gb=180,
        bf16_tflops_sparse=4500,
        bf16_tflops_dense=2250,
        source=(
            "NVIDIA HGX platform page: HGX B200 FP16/BF16 Tensor Core 36 PFLOPS per "
            "8 GPUs, specified as sparse, with dense equal to half. Per GPU that is "
            "2,250 TFLOPS dense. Memory is 180 GB, from 1,440 GB on the 8-GPU DGX B200."
        ),
    ),
}

# Cluster-size scenarios. Each node is an 8-GPU HGX.
# T2 matches the torchrun/Slurm templates (50 nodes, 400 GPUs).
TRANCHES: list[dict[str, int | str]] = [
    {"id": "T1", "name": "pilot", "nodes": 8},
    {"id": "T2", "name": "cluster", "nodes": 50},
    {"id": "T3", "name": "regional", "nodes": 128},
    {"id": "T4", "name": "full", "nodes": 400},
]


def parameter_breakdown(arch: Architecture) -> dict[str, int]:
    if arch.d_model % arch.n_heads != 0:
        raise ValueError(f"{arch.key}: d_model is not divisible by n_heads")
    if arch.n_heads % arch.n_kv_heads != 0:
        raise ValueError(f"{arch.key}: n_heads is not divisible by n_kv_heads")
    kv_dim = arch.d_model * arch.n_kv_heads // arch.n_heads
    attention = 2 * arch.d_model * arch.d_model + 2 * arch.d_model * kv_dim
    mlp = 3 * arch.d_model * arch.d_ff
    norms = 2 * arch.d_model
    layer = attention + mlp + norms
    blocks = arch.n_layers * layer
    embedding = arch.vocab * arch.d_model
    lm_head = 0 if arch.tied_embeddings else arch.vocab * arch.d_model
    final_norm = arch.d_model
    total = embedding + blocks + final_norm + lm_head
    return {
        "kv_dim": kv_dim,
        "attention_per_layer": attention,
        "mlp_per_layer": mlp,
        "norm_per_layer": norms,
        "layer": layer,
        "blocks": blocks,
        "embedding": embedding,
        "lm_head": lm_head,
        "final_norm": final_norm,
        "total": total,
        "non_embedding": total - embedding - lm_head,
    }


def training_flops(n_params: int, n_tokens: int) -> int:
    """``6 * N * D``."""
    return 6 * n_params * n_tokens


def adam_bytes(n_params: int) -> int:
    """16 bytes per parameter, bf16 AdamW with an fp32 master copy."""
    return 16 * n_params


def state_bytes_per_gpu(n_params: int, gpus: int, strategy: str) -> float:
    if gpus < 1:
        raise ValueError("gpus must be >= 1")
    if strategy == "replicated":
        return float(adam_bytes(n_params))
    if strategy == "zero2":
        return n_params * (2 + 14 / gpus)
    if strategy == "zero3":
        return adam_bytes(n_params) / gpus
    raise ValueError("strategy must be replicated, zero2, or zero3")


def activation_bytes(n_layers: int, batch: int, seq_len: int, d_model: int) -> int:
    """One bf16 activation per layer boundary, the checkpointed estimate."""
    return n_layers * batch * seq_len * d_model * 2


def tokens_per_gpu_second(n_params: int, dense_flops: float, mfu: float = MFU) -> float:
    """Sustained tokens/s/GPU at ``mfu`` of dense BF16 peak, using 6N FLOPs/token."""
    return (mfu * dense_flops) / (6 * n_params)


def wall_seconds(
    n_tokens: int,
    n_params: int,
    dense_flops: float,
    gpus: int,
    mfu: float = MFU,
) -> float:
    rate = tokens_per_gpu_second(n_params, dense_flops, mfu) * gpus
    return n_tokens / rate


def chinchilla_tokens(n_params: int, tokens_per_param: int = 20) -> int:
    """From-scratch comparison budget, ``tokens_per_param * N``. Not the selected plan."""
    return tokens_per_param * n_params


def budget_total(key: str) -> int:
    return sum(TOKEN_BUDGETS[key].values())


def _fmt_int(value: int | float) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}"
    return f"{value:,}"


def memory_row(
    arch: Architecture,
    accelerator: Accelerator,
    gpus: int = GPUS_PER_NODE,
) -> dict[str, float | int | bool | str]:
    counts = parameter_breakdown(arch)
    acts = activation_bytes(arch.n_layers, MICRO_BATCH, SEQ_LEN, arch.d_model)
    per_gpu = state_bytes_per_gpu(counts["total"], gpus, "zero3") + acts
    usable = accelerator.memory_gb * _GB * USABLE_MEMORY_FRACTION
    return {
        "model": arch.key,
        "accelerator": accelerator.name,
        "params": counts["total"],
        "adam_bytes": adam_bytes(counts["total"]),
        "zero3_state_bytes_per_gpu": state_bytes_per_gpu(counts["total"], gpus, "zero3"),
        "activation_bytes_per_gpu": acts,
        "bytes_per_gpu": per_gpu,
        "usable_bytes": usable,
        "fits_one_node_zero3": per_gpu <= usable,
        "gpus": gpus,
    }


def reference_wallclock() -> list[dict[str, float | int | str]]:
    """8B continued-pretraining budget on each tranche and each GPU."""
    arch = ARCHITECTURES["8b"]
    params = parameter_breakdown(arch)["total"]
    tokens = TOKEN_BUDGETS["8b"]["continued_pretraining"]
    rows: list[dict[str, float | int | str]] = []
    for accelerator in ACCELERATORS.values():
        for tranche in TRANCHES:
            nodes = int(tranche["nodes"])
            gpus = nodes * GPUS_PER_NODE
            seconds = wall_seconds(tokens, params, accelerator.dense_flops, gpus)
            rows.append(
                {
                    "model": "8b",
                    "stage": "continued_pretraining",
                    "tokens": tokens,
                    "accelerator": accelerator.name,
                    "tranche": str(tranche["id"]),
                    "nodes": nodes,
                    "gpus": gpus,
                    "seconds": seconds,
                    "hours": seconds / 3600,
                    "mfu": MFU,
                }
            )
    return rows


def render_markdown() -> str:
    """Tables that ``docs/training_plan.md`` quotes. Regenerated from this module."""
    lines = [
        "# Generated planning tables",
        "",
        f"MFU assumption: {MFU}. Usable HBM fraction: {USABLE_MEMORY_FRACTION}.",
        "",
    ]
    lines.append("## Parameters")
    lines.append("")
    lines.append("| model | total | non-embedding | embedding | lm head |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for arch in ARCHITECTURES.values():
        counts = parameter_breakdown(arch)
        lines.append(
            f"| {arch.key} | {_fmt_int(counts['total'])} | {_fmt_int(counts['non_embedding'])} | "
            f"{_fmt_int(counts['embedding'])} | {_fmt_int(counts['lm_head'])} |"
        )
    lines.append("")
    lines.append("## Token budgets and 6ND FLOPs")
    lines.append("")
    lines.append("| model | stage | tokens | FLOPs (6ND) | from-scratch 20N tokens |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for key, arch in ARCHITECTURES.items():
        params = parameter_breakdown(arch)["total"]
        scratch = chinchilla_tokens(params)
        for stage, tokens in TOKEN_BUDGETS[key].items():
            token_cell = _fmt_int(tokens)
            flop_cell = _fmt_int(training_flops(params, tokens))
            scratch_cell = _fmt_int(scratch)
            lines.append(f"| {key} | {stage} | {token_cell} | {flop_cell} | {scratch_cell} |")
    lines.append("")
    lines.append("## Memory on one 8-GPU node, ZeRO-3, seq 4096, micro-batch 1, activation checkpointing")
    lines.append("")
    lines.append("| model | GPU | GB/GPU (state+act) | usable GB | fits |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for arch in ARCHITECTURES.values():
        for accelerator in ACCELERATORS.values():
            row = memory_row(arch, accelerator)
            gb = float(row["bytes_per_gpu"]) / _GB
            usable_gb = float(row["usable_bytes"]) / _GB
            fits = "yes" if row["fits_one_node_zero3"] else "no"
            lines.append(f"| {arch.key} | {accelerator.name} | {gb:.2f} | {usable_gb:.2f} | {fits} |")
    lines.append("")
    lines.append("## Wall-clock, 8B continued pretraining, 50B tokens, MFU 0.35")
    lines.append("")
    lines.append("| GPU | tranche | nodes | GPUs | hours |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for row in reference_wallclock():
        lines.append(
            "| {gpu} | {tranche} | {nodes} | {gpus} | {hours:.2f} |".format(
                gpu=row["accelerator"],
                tranche=row["tranche"],
                nodes=row["nodes"],
                gpus=row["gpus"],
                hours=float(row["hours"]),
            )
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    print(render_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
