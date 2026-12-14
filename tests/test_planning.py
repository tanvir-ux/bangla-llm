from pathlib import Path

from bangla_llm.planning.estimate import (
    ACCELERATORS,
    ARCHITECTURES,
    GPUS_PER_NODE,
    MFU,
    TOKEN_BUDGETS,
    TRANCHES,
    parameter_breakdown,
    reference_wallclock,
    render_markdown,
    state_bytes_per_gpu,
    training_flops,
    wall_seconds,
)


def test_published_shapes_match_the_closed_form():
    assert parameter_breakdown(ARCHITECTURES["1b"])["total"] == 1_235_814_400
    assert parameter_breakdown(ARCHITECTURES["8b"])["total"] == 8_030_261_248
    thirty = parameter_breakdown(ARCHITECTURES["30b"])["total"]
    assert 28_000_000_000 < thirty < 34_000_000_000


def test_flop_and_wallclock_identities():
    params = parameter_breakdown(ARCHITECTURES["8b"])["total"]
    tokens = TOKEN_BUDGETS["8b"]["continued_pretraining"]
    assert training_flops(params, tokens) == 6 * params * tokens
    h200 = ACCELERATORS["H200"]
    assert h200.bf16_tflops_dense == h200.bf16_tflops_sparse / 2
    b200 = ACCELERATORS["B200"]
    assert b200.bf16_tflops_dense == 2250
    one = wall_seconds(tokens, params, h200.dense_flops, gpus=8)
    many = wall_seconds(tokens, params, h200.dense_flops, gpus=80)
    assert many * 10 == one
    rows = reference_wallclock()
    by_gpus = {(row["accelerator"], row["gpus"]): row["hours"] for row in rows}
    assert by_gpus[("H200_SXM", 64)] > by_gpus[("H200_SXM", 400)]
    assert by_gpus[("B200_SXM", 400)] < by_gpus[("H200_SXM", 400)]
    assert TRANCHES[1]["nodes"] == 50
    assert int(TRANCHES[1]["nodes"]) * GPUS_PER_NODE == 400
    # ZeRO-3 shards the 16-byte Adam state. ZeRO-2 keeps the 2-byte weights.
    assert state_bytes_per_gpu(params, 8, "zero3") * 8 == 16 * params
    assert state_bytes_per_gpu(params, 8, "zero2") > state_bytes_per_gpu(params, 8, "zero3")
    text = render_markdown()
    assert "8,030,261,248" in text
    assert str(MFU) in text
    plan = Path("docs/training_plan.md").read_text(encoding="utf-8")
    for snippet in ("8,030,261,248", "1,235,814,400", "30,569,231,360", "4.83", "6 * N * D"):
        assert snippet in plan
    assert "Md Tanvir Alam" in Path("docs/team.md").read_text(encoding="utf-8")
    assert "hiring" in Path("docs/team.md").read_text(encoding="utf-8").lower()
