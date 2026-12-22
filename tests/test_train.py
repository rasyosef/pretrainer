import json

import pytest
from typer.testing import CliRunner

from pretrainer.cli import app
from pretrainer.config import PretrainConfig
from pretrainer.train.mlm import plan_steps, pretrain_mlm

runner = CliRunner()

TINY = ["--hidden-size", "32", "--num-layers", "4", "--num-heads", "2", "--intermediate-size", "64"]
CPU = ["--no-bf16", "--batch-size", "4", "--logging-steps", "1"]


def _text(result) -> str:
    """CLI output with rich's line wrapping undone."""
    return " ".join(result.output.split())


def _init(tmp_path, tokenizer, model_type="modernbert", max_length=64):
    out = tmp_path / f"init_{model_type}"
    result = runner.invoke(app, [
        "model", "init", "--tokenizer", tokenizer, "--model-type", model_type, *TINY,
        "--max-length", str(max_length), "-o", str(out),
    ])
    assert result.exit_code == 0, result.output
    return out


def _prepare(tmp_path, corpus, tokenizer, sizes="8,16", validation="0.2"):
    out = tmp_path / "data"
    result = runner.invoke(app, [
        "data", "prepare", "--dataset", "json", "--data-files", corpus, "--tokenizer", tokenizer,
        "--chunk-sizes", sizes, "--validation-size", validation, "-o", str(out),
    ])
    assert result.exit_code == 0, result.output
    return out


def test_config_defaults_roundtrip(tmp_path):
    cfg = PretrainConfig()
    assert cfg.num_train_epochs == 1 and cfg.report_to == ["none"]
    path = tmp_path / "cfg.json"
    cfg.to_json_file(path)
    assert PretrainConfig.from_json_file(path) == cfg


@pytest.mark.parametrize("kw", [
    {"mlm_probability": 1.0}, {"num_train_epochs": 0}, {"warmup_ratio": 1.0}, {"max_steps": 0},
    {"per_device_train_batch_size": 0}, {"push_to_hub": True},
    {"training_args": {"learning_rate": 1e-3}}, {"training_args": {"eval_strategy": "no"}},
])
def test_config_validation(kw):
    with pytest.raises(ValueError):
        PretrainConfig(**kw)


def test_check_ready():
    with pytest.raises(ValueError, match="model"):
        PretrainConfig(data="d").check_ready()
    with pytest.raises(ValueError, match="data"):
        PretrainConfig(model="m").check_ready()
    with pytest.raises(ValueError, match="adam_beta2"):
        PretrainConfig(model="m", data="d", training_args={"adam_beta": 0.98}).check_ready()
    PretrainConfig(model="m", data="d", training_args={"adam_beta2": 0.98}).check_ready()


def test_plan_steps():
    cfg = PretrainConfig(per_device_train_batch_size=128, num_train_epochs=10, warmup_steps=5000)
    plan = plan_steps(cfg, 9_025_809)
    # Same eval interval as the AfriModernBERT notebook: len(train) // (batch * 4).
    assert plan.eval_steps == plan.save_steps == 17628
    assert plan.steps_per_epoch == 70515 and plan.total_steps == 705150
    assert plan.warmup_steps == 5000
    cfg = PretrainConfig(per_device_train_batch_size=8, gradient_accumulation_steps=2, max_steps=50,
                         warmup_ratio=0.1)
    plan = plan_steps(cfg, 100, world_size=2)
    assert plan.effective_batch_size == 32 and plan.total_steps == 50 and plan.warmup_steps == 5


def test_print_config_applies_overrides(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"learning_rate": 1e-4, "resume_from_checkpoint": True,
                                    "training_args": {"adam_beta2": 0.98}}))
    result = runner.invoke(app, [
        "train", "mlm", "-c", str(cfg_path), "--model", "m", "--data", "d", "--epochs", "3",
        "--lr", "1.5e-4", "--no-resume", "--report-to", "wandb,tensorboard",
        "--training-arg", "adam_epsilon=1e-6", "--print-config",
    ])
    assert result.exit_code == 0, result.output
    cfg = json.loads(result.output)
    assert cfg["learning_rate"] == 1.5e-4 and cfg["num_train_epochs"] == 3
    assert cfg["resume_from_checkpoint"] is None
    assert cfg["report_to"] == ["wandb", "tensorboard"]
    assert cfg["training_args"] == {"adam_epsilon": 1e-6}


def test_two_phase_short_then_long_context(tmp_path, jsonl_corpus, local_tokenizer):
    """model init -> train on 8-token chunks -> continue on 16-token chunks with a new RoPE theta."""
    from transformers import AutoConfig, AutoModelForMaskedLM

    model_dir = _init(tmp_path, local_tokenizer, max_length=8)
    data = _prepare(tmp_path, jsonl_corpus["a"], local_tokenizer)

    phase1 = tmp_path / "mlm-8"
    result = runner.invoke(app, [
        "train", "mlm", "--model", str(model_dir), "--data", str(data / "chunk_8"), *CPU,
        "--max-steps", "2", "-o", str(phase1),
    ])
    assert result.exit_code == 0, result.output
    stats = json.loads((phase1 / "train_stats.json").read_text(encoding="utf-8"))
    assert stats["context_length"] == 8 and stats["steps"] == 2
    assert stats["mlm_probability"] == 0.3 and stats["eval_split"] == "validation"
    assert stats["eval_loss"] is not None
    for name in ("model.safetensors", "tokenizer.json", "pretrainer_train_config.json"):
        assert (phase1 / name).exists(), name

    phase2 = tmp_path / "mlm-16"
    result = runner.invoke(app, [
        "train", "mlm", "--model", str(phase1), "--data", str(data / "chunk_16"), *CPU,
        "--epochs", "1", "--mlm-probability", "0.15", "--global-rope-theta", "320000",
        "-o", str(phase2),
    ])
    assert result.exit_code == 0, result.output
    stats = json.loads((phase2 / "train_stats.json").read_text(encoding="utf-8"))
    assert stats["context_length"] == 16 and stats["mlm_probability"] == 0.15
    config = AutoConfig.from_pretrained(phase2)
    # RoPE positions grow with the data; the new theta is saved with the model.
    assert config.max_position_embeddings == 16
    assert config.rope_parameters["full_attention"]["rope_theta"] == 320000
    AutoModelForMaskedLM.from_pretrained(phase2)


def test_learned_positions_cannot_grow(tmp_path, jsonl_corpus, local_tokenizer):
    model_dir = _init(tmp_path, local_tokenizer, model_type="bert", max_length=8)
    data = _prepare(tmp_path, jsonl_corpus["a"], local_tokenizer, sizes="16")
    result = runner.invoke(app, [
        "train", "mlm", "--model", str(model_dir), "--data", str(data / "chunk_16"), *CPU,
        "--max-steps", "1", "-o", str(tmp_path / "out"),
    ])
    assert result.exit_code == 1
    assert "at most 8 positions" in _text(result)


def test_roberta_without_eval_split(tmp_path, jsonl_corpus, local_tokenizer):
    model_dir = _init(tmp_path, local_tokenizer, model_type="roberta")
    data = _prepare(tmp_path, jsonl_corpus["a"], local_tokenizer, sizes="16", validation="0")
    out = tmp_path / "out"
    result = runner.invoke(app, [
        "train", "mlm", "--model", str(model_dir), "--data", str(data / "chunk_16"), *CPU,
        "--max-steps", "2", "-o", str(out),
    ])
    assert result.exit_code == 0, result.output
    stats = json.loads((out / "train_stats.json").read_text(encoding="utf-8"))
    assert stats["eval_split"] is None and stats["eval_loss"] is None
    assert stats["mlm_probability"] == 0.15


def test_rope_theta_rejected_for_bert(tmp_path, jsonl_corpus, local_tokenizer):
    model_dir = _init(tmp_path, local_tokenizer, model_type="bert")
    data = _prepare(tmp_path, jsonl_corpus["a"], local_tokenizer, sizes="8")
    result = runner.invoke(app, [
        "train", "mlm", "--model", str(model_dir), "--data", str(data / "chunk_8"), *CPU,
        "--global-rope-theta", "160000", "-o", str(tmp_path / "out"),
    ])
    assert result.exit_code == 1
    assert "ModernBERT" in _text(result)


def test_data_parent_folder_is_reported(tmp_path, jsonl_corpus, local_tokenizer):
    model_dir = _init(tmp_path, local_tokenizer)
    data = _prepare(tmp_path, jsonl_corpus["a"], local_tokenizer, sizes="8")
    result = runner.invoke(app, [
        "train", "mlm", "--model", str(model_dir), "--data", str(data), *CPU, "-o", str(tmp_path / "out"),
    ])
    assert result.exit_code == 1
    assert "chunk folder" in _text(result) and "chunk_8: pick one" in _text(result)


@pytest.mark.parametrize(("own_tokenizer", "expected"), [(False, "abc123"), (True, None)])
def test_model_revision_applies_to_the_models_tokenizer(
    tmp_path, jsonl_corpus, local_tokenizer, monkeypatch, own_tokenizer, expected
):
    import pretrainer.data.pack as pack

    data = _prepare(tmp_path, jsonl_corpus["a"], local_tokenizer)
    model = _init(tmp_path, local_tokenizer)
    calls = []

    def fake_load(name, revision=None):
        calls.append((name, revision))
        raise ValueError("stop here")

    monkeypatch.setattr(pack, "load_tokenizer", fake_load)
    cfg = PretrainConfig(
        model=str(model), model_revision="abc123", data=str(data / "chunk_8"),
        tokenizer=local_tokenizer if own_tokenizer else None, output_dir=str(tmp_path / "out"),
    )
    with pytest.raises(ValueError, match="stop here"):
        pretrain_mlm(cfg)
    assert calls == [(local_tokenizer if own_tokenizer else str(model), expected)]


def test_missing_model_is_reported(tmp_path):
    result = runner.invoke(app, ["train", "mlm", "--data", "d", "-o", str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "No model given" in _text(result)
