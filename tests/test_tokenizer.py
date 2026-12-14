from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from bangla_llm.tokenizer.benchmark import benchmark_tokenizers
from bangla_llm.tokenizer.merge import (
    BengaliExtendedTokenizer,
    split_script_spans,
    train_and_merge,
)
from bangla_llm.tokenizer.resize import resize_embeddings_mean
from bangla_llm.train.model import TinyCausalLM
from bangla_llm.yaml_util import load_yaml


def test_script_spans_keep_spaces_inside_bangla():
    spans = split_script_spans("আমি ভাত খাই। Hello")
    kinds = [kind for kind, _ in spans]
    assert kinds[0] == "bn"
    assert "Hello" in "".join(text for kind, text in spans if kind == "other")
    bangla = "".join(text for kind, text in spans if kind == "bn")
    assert "আমি ভাত" in bangla


def test_train_merge_and_fertility(tmp_path: Path):
    config = load_yaml("configs/tokenizer/sample.yaml")
    config["output_dir"] = str(tmp_path)
    extended = train_and_merge(config)
    assert extended.vocab_size > extended.base_vocab_size
    assert len(extended.added) > 0
    reloaded = BengaliExtendedTokenizer.load(tmp_path)
    text = Path("data/sample/heldout.txt").read_text(encoding="utf-8")
    assert reloaded.encode(text) == extended.encode(text)
    from transformers import AutoTokenizer

    base = AutoTokenizer.from_pretrained(tmp_path / "base_original")
    report = benchmark_tokenizers(base, extended, [text], label="test")
    assert report["extended"]["tokens_per_word"] < report["base"]["tokens_per_word"]
    assert report["extended"]["chars_per_token"] > report["base"]["chars_per_token"]


def _assert_mean_init(model, old_size: int, new_size: int) -> None:
    old_input = model.get_input_embeddings().weight.detach().clone()
    resize_embeddings_mean(model, new_size)
    weight = model.get_input_embeddings().weight
    assert weight.shape[0] == new_size
    assert torch.allclose(weight[:old_size], old_input[:old_size])
    mean = old_input.mean(dim=0)
    assert torch.allclose(weight[old_size:], mean.expand_as(weight[old_size:]))


def test_mean_init_on_tiny_and_llama():
    tiny = TinyCausalLM(vocab_size=32, d_model=16, n_layers=1, n_heads=4, d_ff=32)
    _assert_mean_init(tiny, 32, 40)
    assert tiny.get_input_embeddings().weight.data_ptr() == tiny.get_output_embeddings().weight.data_ptr()

    config = LlamaConfig(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    llama = LlamaForCausalLM(config)
    old_head = llama.get_output_embeddings().weight.detach().clone()
    _assert_mean_init(llama, 48, 60)
    head = llama.get_output_embeddings().weight
    assert torch.allclose(head[:48], old_head[:48])
    assert torch.allclose(head[48:], old_head.mean(dim=0).expand_as(head[48:]))
