import json

import pytest
from typer.testing import CliRunner

from pretrainer.cli import app
from pretrainer.config import ModelInitConfig
from pretrainer.model.init import modernbert_layer_types, padded_vocab_size

runner = CliRunner()

TINY = ["--hidden-size", "32", "--num-layers", "4", "--num-heads", "2", "--intermediate-size", "64",
        "--max-length", "64"]


def test_helpers():
    assert padded_vocab_size(39, 64) == 64
    assert padded_vocab_size(64, 64) == 64
    assert padded_vocab_size(65152, 64) == 65152
    assert modernbert_layer_types(4, 3) == [
        "full_attention", "sliding_attention", "sliding_attention", "full_attention",
    ]


def test_config_defaults_roundtrip(tmp_path):
    cfg = ModelInitConfig()
    assert (cfg.model_type, cfg.model_size, cfg.output_dir) == ("modernbert", "base", "model")
    path = tmp_path / "cfg.json"
    cfg.to_json_file(path)
    assert ModelInitConfig.from_json_file(path) == cfg


@pytest.mark.parametrize("kw", [
    {"model_type": "gpt2"}, {"model_size": "huge"}, {"hidden_size": 0},
    {"hidden_size": 100, "num_attention_heads": 3}, {"push_to_hub": True},
    {"config_overrides": [1]},
])
def test_config_validation(kw):
    with pytest.raises(ValueError):
        ModelInitConfig(**kw)


def test_unknown_key_suggests_fix():
    with pytest.raises(ValueError, match="model_size"):
        ModelInitConfig.from_dict({"model_sizes": "small"})


def test_print_config_applies_overrides(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"model_size": "small", "config_overrides": {"a": 1, "b": 2}}))
    result = runner.invoke(app, [
        "model", "init", "-c", str(cfg_path), "--model-type", "roberta", "--num-layers", "6",
        "--config-override", "hidden_dropout_prob=0.0", "--config-override", "name=x", "--print-config",
    ])
    assert result.exit_code == 0, result.output
    cfg = json.loads(result.output)
    assert cfg["model_type"] == "roberta" and cfg["model_size"] == "small"
    assert cfg["num_hidden_layers"] == 6
    # Replaced whole, not merged; values parsed as JSON, else kept as strings.
    assert cfg["config_overrides"] == {"hidden_dropout_prob": 0.0, "name": "x"}


def test_bad_config_override_flag():
    result = runner.invoke(app, ["model", "init", "--config-override", "novalue", "--print-config"])
    assert result.exit_code != 0


@pytest.mark.parametrize("model_type", ["modernbert", "roberta", "bert"])
def test_init_each_arch(tmp_path, local_tokenizer, model_type):
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

    out = tmp_path / "model"
    result = runner.invoke(app, [
        "model", "init", "--tokenizer", local_tokenizer, "--model-type", model_type, *TINY, "-o", str(out),
    ])
    assert result.exit_code == 0, result.output
    for name in ("config.json", "model.safetensors", "tokenizer.json",
                 "pretrainer_model_config.json", "model_stats.json"):
        assert (out / name).exists(), name

    tok = AutoTokenizer.from_pretrained(local_tokenizer)
    config = AutoConfig.from_pretrained(out)
    assert config.vocab_size == 64 and len(tok) <= 64
    assert config.pad_token_id == tok.pad_token_id
    assert (config.num_hidden_layers, config.hidden_size) == (4, 32)
    stats = json.loads((out / "model_stats.json").read_text(encoding="utf-8"))
    assert stats["max_length"] == 64
    assert stats["special_token_ids"]["cls_token_id"] == tok.cls_token_id
    if model_type == "modernbert":
        assert len(config.layer_types) == 4
        assert config.layer_types[0] == "full_attention" and config.sparse_prediction
        assert config.max_position_embeddings == 64
    elif model_type == "roberta":
        # Positions start at pad_token_id + 1.
        assert config.max_position_embeddings == 64 + tok.pad_token_id + 1
        assert config.type_vocab_size == 1
    else:
        assert config.max_position_embeddings == 64
    model = AutoModelForMaskedLM.from_pretrained(out)
    assert model.num_parameters() == stats["parameters"]


def test_init_from_base_config(tmp_path, local_tokenizer):
    from transformers import AutoConfig, ModernBertConfig

    base = tmp_path / "base"
    ModernBertConfig(hidden_size=64, num_hidden_layers=6, num_attention_heads=4, intermediate_size=96,
                     max_position_embeddings=128).save_pretrained(base)
    out = tmp_path / "model"
    result = runner.invoke(app, [
        "model", "init", "--tokenizer", local_tokenizer, "--base-config", str(base),
        "--num-layers", "2", "-o", str(out),
    ])
    assert result.exit_code == 0, result.output
    config = AutoConfig.from_pretrained(out)
    assert (config.hidden_size, config.num_hidden_layers, config.max_position_embeddings) == (64, 2, 128)
    assert len(config.layer_types) == 2
    assert config.vocab_size == 64


def test_base_config_type_mismatch(tmp_path, local_tokenizer):
    from transformers import BertConfig

    base = tmp_path / "base"
    BertConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2).save_pretrained(base)
    result = runner.invoke(app, [
        "model", "init", "--tokenizer", local_tokenizer, "--base-config", str(base), "-o", str(tmp_path / "m"),
    ])
    assert result.exit_code == 1
    assert "model_type" in result.output
