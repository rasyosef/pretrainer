import json

import pytest
from typer.testing import CliRunner

from pretrainer.cli import app
from pretrainer.config import DataPrepConfig
from pretrainer.data.pack import pack_ids

runner = CliRunner()


def test_pack_ids():
    assert pack_ids([[1, 2, 3], [4, 5], [6, 7, 8, 9]], 3) == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    # Tail dropped, chunks span document boundaries.
    assert pack_ids([[1, 2], [3, 4, 5]], 4) == [[1, 2, 3, 4]]
    assert pack_ids([[1, 2]], 4) == []
    assert pack_ids([], 4) == []


def test_config_defaults_and_parsing(tmp_path):
    cfg = DataPrepConfig()
    assert cfg.chunk_sizes == [512]
    assert cfg.tokenizer == "tokenizer"
    assert DataPrepConfig(chunk_sizes="1024, 128,128").chunk_sizes == [128, 1024]
    path = tmp_path / "cfg.json"
    cfg.to_json_file(path)
    assert DataPrepConfig.from_json_file(path) == cfg


@pytest.mark.parametrize("kw", [
    {"chunk_sizes": [0]}, {"chunk_sizes": []}, {"chunk_sizes": "x"},
    {"validation_size": 1.0}, {"validation_size": -0.1}, {"push_to_hub": True}, {"batch_size": 0},
])
def test_config_validation(kw):
    with pytest.raises(ValueError):
        DataPrepConfig(**kw)


def test_unknown_key_suggests_fix():
    with pytest.raises(ValueError, match="chunk_sizes"):
        DataPrepConfig.from_dict({"chunk_size": [128]})


def test_print_config_applies_overrides(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"chunk_sizes": [256], "dataset": {"subsets": ["a"]}}))
    result = runner.invoke(
        app, ["data", "prepare", "-c", str(cfg_path), "--chunk-sizes", "1024,128",
              "--download-num-proc", "2", "--num-proc", "4", "--print-config"],
    )
    assert result.exit_code == 0, result.output
    cfg = json.loads(result.output)
    assert cfg["chunk_sizes"] == [128, 1024]
    assert cfg["num_proc"] == 4
    assert cfg["dataset"]["num_proc"] == 2
    assert cfg["dataset"]["subsets"] == ["a"]


def test_prepare_end_to_end(tmp_path, jsonl_corpus, local_tokenizer):
    from datasets import load_from_disk
    from transformers import AutoTokenizer

    out = tmp_path / "data"
    result = runner.invoke(
        app, ["data", "prepare", "--dataset", "json", "--data-files", jsonl_corpus["a"],
              "--tokenizer", local_tokenizer, "--chunk-sizes", "16,8", "--validation-size", "0.2",
              "--batch-size", "7", "-o", str(out)],
    )
    assert result.exit_code == 0, result.output
    stats = json.loads((out / "data_stats.json").read_text(encoding="utf-8"))
    assert (out / "pretrainer_data_config.json").exists()
    assert stats["total_docs"] == 30
    # Each doc: [CLS] + 4 words x 3 + [SEP] = 14 tokens.
    assert stats["total_tokens"] == 30 * 14

    tok = AutoTokenizer.from_pretrained(local_tokenizer)
    for size in (8, 16):
        s = stats["chunk_sizes"][str(size)]
        assert s["packed_tokens"] + s["dropped_tokens"] == stats["total_tokens"]
        dd = load_from_disk(str(out / f"chunk_{size}"))
        assert set(dd) == {"train", "validation"}
        assert len(dd["train"]) == s["chunks"]["train"] and len(dd["validation"]) >= 1
        assert len(dd["train"]) + len(dd["validation"]) == s["packed_tokens"] // size
        rows = list(dd["train"]["input_ids"]) + list(dd["validation"]["input_ids"])
        assert all(len(r) == size for r in rows)
        flat = [t for r in rows for t in r]
        assert tok.cls_token_id in flat and tok.sep_token_id in flat


def test_missing_tokenizer_is_reported(tmp_path, jsonl_corpus):
    result = runner.invoke(
        app, ["data", "prepare", "--dataset", "json", "--data-files", jsonl_corpus["a"],
              "--tokenizer", str(tmp_path / "missing"), "-o", str(tmp_path / "d")],
    )
    assert result.exit_code == 1
    assert "Could not load tokenizer" in result.output


@pytest.mark.network
def test_prepare_from_hub(tmp_path):
    """The default dataset (streamed TinyStories) + Hub tokenizer, no dataset flags."""
    from datasets import load_from_disk
    from transformers import AutoTokenizer

    tok_id = "answerdotai/ModernBERT-base"
    out = tmp_path / "data"
    result = runner.invoke(
        app, ["data", "prepare", "--max-docs", "20", "--tokenizer", tok_id, "--chunk-sizes", "64",
              "-o", str(out)],
    )
    assert result.exit_code == 0, result.output
    stats = json.loads((out / "data_stats.json").read_text(encoding="utf-8"))
    assert stats["subsets"][0]["subset"] == "roneneldan/TinyStories"
    rows = list(load_from_disk(str(out / "chunk_64"))["train"]["input_ids"])
    assert rows and all(len(r) == 64 for r in rows)
    assert AutoTokenizer.from_pretrained(tok_id).cls_token_id in {t for r in rows for t in r}


@pytest.mark.network
def test_prepare_from_fineweb2(tmp_path):
    """FineWeb-2 is opt-in and needs --subsets."""
    from datasets import load_from_disk

    out = tmp_path / "data"
    result = runner.invoke(
        app, ["data", "prepare", "--dataset", "HuggingFaceFW/fineweb-2", "--subsets", "swh_Latn",
              "--max-docs", "20", "--tokenizer", "answerdotai/ModernBERT-base", "--chunk-sizes", "64",
              "-o", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert len(load_from_disk(str(out / "chunk_64"))["train"]) > 0


def test_no_full_chunk_is_an_error(tmp_path, jsonl_corpus, local_tokenizer):
    result = runner.invoke(
        app, ["data", "prepare", "--dataset", "json", "--data-files", jsonl_corpus["b"],
              "--tokenizer", local_tokenizer, "--chunk-sizes", "100000", "-o", str(tmp_path / "d")],
    )
    assert result.exit_code == 1
    assert "No full" in result.output
