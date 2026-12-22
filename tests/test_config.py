import pytest

from pretrainer.config import FINEWEB2, TINYSTORIES, DatasetConfig, TokenizerTrainingConfig


def test_json_roundtrip(tmp_path):
    cfg = TokenizerTrainingConfig(vocab_size=32000, dataset=DatasetConfig(subsets=["swh_Latn"]))
    path = tmp_path / "cfg.json"
    cfg.to_json_file(path)
    assert TokenizerTrainingConfig.from_json_file(path) == cfg


def test_json_file_with_byte_order_mark(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text('{"vocab_size": 8192}', encoding="utf-8-sig")
    assert TokenizerTrainingConfig.from_json_file(path).vocab_size == 8192


def test_override_precedence():
    base = TokenizerTrainingConfig.from_dict(
        {"vocab_size": 1000, "dataset": {"subsets": ["a", "b"], "max_docs_per_subset": 10}}
    )
    cfg = base.update({"vocab_size": 2000, "dataset": {"max_docs_per_subset": 5}})
    assert cfg.vocab_size == 2000
    assert cfg.dataset.max_docs_per_subset == 5
    assert cfg.dataset.subsets == ["a", "b"]  # untouched nested values survive


def test_repeat_is_replaced_not_merged():
    base = TokenizerTrainingConfig.from_dict({"dataset": {"subsets": ["a", "b"], "repeat": {"a": 2}}})
    assert base.update({"dataset": {"repeat": {"b": 3}}}).dataset.repeat == {"b": 3}


def test_unknown_key_suggests_fix():
    with pytest.raises(ValueError, match="vocab_size"):
        TokenizerTrainingConfig.from_dict({"vocab_szie": 10})
    with pytest.raises(ValueError, match="max_docs_per_subset"):
        TokenizerTrainingConfig.from_dict({"dataset": {"max_docs_per_subst": 10}})


def test_presets():
    assert TokenizerTrainingConfig().resolved().base_tokenizer == "answerdotai/ModernBERT-base"
    rob = TokenizerTrainingConfig(model_type="roberta").resolved()
    assert (rob.base_tokenizer, rob.model_max_length) == ("FacebookAI/roberta-base", 512)
    bert = TokenizerTrainingConfig(model_type="bert").resolved()
    assert (bert.base_tokenizer, bert.model_max_length) == ("google-bert/bert-base-cased", 512)
    uncased = TokenizerTrainingConfig(model_type="bert-uncased").resolved()
    assert uncased.base_tokenizer == "google-bert/bert-base-uncased"
    custom = TokenizerTrainingConfig(base_tokenizer="x/y", model_max_length=128).resolved()
    assert (custom.base_tokenizer, custom.model_max_length) == ("x/y", 128)
    with pytest.raises(ValueError):
        TokenizerTrainingConfig(model_type="gpt")


def test_validation():
    with pytest.raises(ValueError):
        DatasetConfig(upsample_tiers=[[100]])
    with pytest.raises(ValueError):
        DatasetConfig(repeat={"a": 0})
    with pytest.raises(ValueError):
        TokenizerTrainingConfig(push_to_hub=True)
    with pytest.raises(ValueError, match="subsets"):
        DatasetConfig(path=FINEWEB2).check_ready()  # fineweb-2 without languages
    assert DatasetConfig().path == TINYSTORIES
    DatasetConfig().check_ready()  # the default needs no subsets
    assert DatasetConfig(subsets="a, b").subsets == ["a", "b"]
