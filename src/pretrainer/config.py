"""HF-style JSON configs.

Every config is a dataclass that round-trips through JSON:

    cfg = TokenizerTrainingConfig.from_json_file("cfg.json")
    cfg = cfg.update({"vocab_size": 32768, "dataset": {"max_docs_per_subset": 100000}})
    cfg.to_json_file("out/pretrainer_tokenizer_config.json")
"""

from __future__ import annotations

import copy
import difflib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar

from .presets import ARCH_PRESETS, MODEL_SIZES, PRESETS, get_preset

# Default dataset: English children's stories, one config, `text` column, train/validation splits.
TINYSTORIES = "roneneldan/TinyStories"
# Optional multilingual corpus with one config per language/script; needs `subsets`.
FINEWEB2 = "HuggingFaceFW/fineweb-2"

# Dict-valued fields that are replaced wholesale rather than merged key by key.
_ATOMIC_DICT_FIELDS = {"repeat", "data_files", "config_overrides", "training_args"}


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overrides`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if (
            isinstance(value, dict)
            and isinstance(out.get(key), dict)
            and key not in _ATOMIC_DICT_FIELDS
        ):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class BaseConfig:
    """Mixin giving dataclass configs dict/JSON (de)serialization."""

    # field name -> nested config class
    _nested: ClassVar[dict[str, type[BaseConfig]]] = {}

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        if not isinstance(data, dict):
            raise TypeError(f"{cls.__name__} expects a JSON object, got {type(data).__name__}")
        known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        unknown = [k for k in data if k not in known]
        if unknown:
            hints = []
            for k in unknown:
                close = difflib.get_close_matches(k, known, n=1)
                hints.append(f"{k!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
            raise ValueError(f"Unknown {cls.__name__} key(s): {', '.join(hints)}")
        kwargs = dict(data)
        for name, sub_cls in cls._nested.items():
            if name in kwargs and not isinstance(kwargs[name], BaseConfig):
                kwargs[name] = sub_cls.from_dict(kwargs[name] or {})
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path):
        with open(path, encoding="utf-8-sig") as f:  # also accepts a byte-order mark
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[call-overload]

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def to_json_file(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json_string(), encoding="utf-8")

    def update(self, overrides: dict[str, Any]):
        """Return a new config with ``overrides`` (possibly nested) applied."""
        return type(self).from_dict(deep_merge(self.to_dict(), overrides))


@dataclass
class DatasetConfig(BaseConfig):
    """Where the raw text comes from and how it is sampled."""

    # HF dataset id, or a builder name ("text", "json", "parquet", "csv") used with data_files.
    path: str = TINYSTORIES
    # Dataset configs to combine (e.g. FineWeb-2 languages). None -> the dataset's default config.
    subsets: list[str] | None = None
    # Local/remote files for builder datasets: str, list of str, or {split: files}.
    data_files: str | list[str] | dict[str, Any] | None = None
    split: str = "train"
    text_column: str = "text"
    # Stream instead of downloading the full dataset.
    streaming: bool = True
    # Cap on documents taken from each subset (after shuffling). None -> use everything.
    max_docs_per_subset: int | None = None
    # Explicit integer upsampling per subset, e.g. {"lug_Latn": 3}. Takes precedence over tiers.
    repeat: dict[str, int] = field(default_factory=dict)
    # [[threshold, factor], ...]: a subset with fewer than `threshold` docs is repeated `factor`
    # times. Checked in order, first match wins.
    upsample_tiers: list[list[int]] = field(default_factory=list)
    shuffle_buffer_size: int = 10_000
    # Truncate each document to this many characters. None -> no truncation.
    max_chars_per_doc: int | None = None
    # Worker processes for non-streaming downloads. None -> datasets' default.
    num_proc: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.subsets, str):
            self.subsets = [s.strip() for s in self.subsets.split(",") if s.strip()]
        if not self.subsets:
            self.subsets = None
        if self.max_docs_per_subset is not None and self.max_docs_per_subset <= 0:
            raise ValueError("dataset.max_docs_per_subset must be a positive integer or null")
        if self.max_chars_per_doc is not None and self.max_chars_per_doc <= 0:
            raise ValueError("dataset.max_chars_per_doc must be a positive integer or null")
        if self.shuffle_buffer_size <= 0:
            raise ValueError("dataset.shuffle_buffer_size must be positive")
        for name, k in self.repeat.items():
            if not isinstance(k, int) or k < 1:
                raise ValueError(f"dataset.repeat[{name!r}] must be an integer >= 1, got {k!r}")
        for tier in self.upsample_tiers:
            if len(tier) != 2 or not all(isinstance(x, int) for x in tier) or tier[1] < 1:
                raise ValueError(
                    "dataset.upsample_tiers entries must be [threshold, factor] integers "
                    f"with factor >= 1, got {tier!r}"
                )
        self.upsample_tiers = [list(t) for t in self.upsample_tiers]

    def check_ready(self) -> None:
        """Validation that only matters when actually loading data."""
        if self.path == FINEWEB2 and not self.subsets:
            raise ValueError(
                "fineweb-2 has one subset per language/script; pick at least one with "
                "--subsets (e.g. --subsets swh_Latn,amh_Ethi,hau_Latn). "
                "See https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 for all codes."
            )
        if self.repeat:
            missing = [k for k in self.repeat if k not in (self.subsets or [])]
            if missing:
                raise ValueError(f"dataset.repeat refers to subsets not in dataset.subsets: {missing}")


@dataclass
class TokenizerTrainingConfig(BaseConfig):
    """Config for `pretrainer tokenizer train`."""

    _nested: ClassVar[dict[str, type[BaseConfig]]] = {"dataset": DatasetConfig}

    # Architecture preset: fills base_tokenizer / model_max_length when they are null.
    model_type: str = "modernbert"
    # Tokenizer whose pipeline (normalizer, pre-tokenizer, specials, post-processor) is reused.
    base_tokenizer: str | None = None
    vocab_size: int = 50368
    min_frequency: int = 2
    model_max_length: int | None = None
    # Extra special tokens to add, e.g. ["[unused0]", "[unused1]"].
    new_special_tokens: list[str] = field(default_factory=list)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    # Documents per batch fed to the trainer.
    batch_size: int = 1000
    output_dir: str = "tokenizer"
    push_to_hub: bool = False
    hub_repo_id: str | None = None
    hub_private: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.dataset, dict):
            self.dataset = DatasetConfig.from_dict(self.dataset)
        if self.model_type not in PRESETS and self.base_tokenizer is None:
            raise ValueError(
                f"Unknown model_type {self.model_type!r} (choose {', '.join(PRESETS)}) "
                "or set base_tokenizer explicitly"
            )
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.min_frequency < 0:
            raise ValueError("min_frequency must be >= 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.model_max_length is not None and self.model_max_length <= 0:
            raise ValueError("model_max_length must be positive or null")
        if self.push_to_hub and not self.hub_repo_id:
            raise ValueError("push_to_hub requires hub_repo_id (e.g. --hub-repo-id user/my-tokenizer)")

    def resolved(self) -> TokenizerTrainingConfig:
        """Return a copy with preset defaults filled in."""
        if self.model_type not in PRESETS:
            return replace(self)
        preset = get_preset(self.model_type)
        return replace(
            self,
            base_tokenizer=self.base_tokenizer or preset.base_tokenizer,
            model_max_length=self.model_max_length or preset.model_max_length,
        )


@dataclass
class DataPrepConfig(BaseConfig):
    """Config for `pretrainer data prepare`: tokenize a corpus and pack it into fixed-length chunks."""

    _nested: ClassVar[dict[str, type[BaseConfig]]] = {"dataset": DatasetConfig}

    # Trained tokenizer: local folder or Hub id.
    tokenizer: str = "tokenizer"
    # One packed dataset is written per chunk size (tokens per example).
    chunk_sizes: list[int] = field(default_factory=lambda: [512])
    # Wrap each document in the tokenizer's specials ([CLS] ... [SEP]) before concatenating.
    add_special_tokens: bool = True
    # Fraction of packed chunks held out as a validation split. 0 -> train only.
    validation_size: float = 0.0
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    # Documents per datasets.map batch.
    batch_size: int = 1000
    # Processes for tokenizing/packing. None -> single process.
    num_proc: int | None = None
    output_dir: str = "data"
    # Scratch space for the intermediate (unpacked) Arrow files, deleted afterwards.
    # None -> the system temp dir. Keep the path short on Windows (260-char path limit).
    cache_dir: str | None = None
    push_to_hub: bool = False
    hub_repo_id: str | None = None
    hub_private: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.dataset, dict):
            self.dataset = DatasetConfig.from_dict(self.dataset)
        sizes = self.chunk_sizes
        if isinstance(sizes, (str, int)):
            sizes = [s for s in str(sizes).split(",") if s.strip()]
        try:
            sizes = [int(str(s).strip().replace("_", "")) for s in sizes]
        except ValueError:
            raise ValueError(f"chunk_sizes must be integers, got {self.chunk_sizes!r}") from None
        if not sizes or any(s < 2 for s in sizes):
            raise ValueError(f"chunk_sizes must be a non-empty list of integers >= 2, got {sizes!r}")
        self.chunk_sizes = sorted(set(sizes))
        if not 0 <= self.validation_size < 1:
            raise ValueError("validation_size must be in [0, 1)")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.num_proc is not None and self.num_proc <= 0:
            raise ValueError("num_proc must be positive or null")
        if self.push_to_hub and not self.hub_repo_id:
            raise ValueError("push_to_hub requires hub_repo_id (e.g. --hub-repo-id user/my-dataset)")


def _check_positive(obj: Any, *names: str) -> None:
    for name in names:
        value = getattr(obj, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive or null, got {value!r}")


@dataclass
class ModelInitConfig(BaseConfig):
    """Config for `pretrainer model init`: a randomly initialized masked-LM model."""

    # Trained tokenizer: local folder or Hub id. Sets the vocab size and special-token ids.
    tokenizer: str = "tokenizer"
    # Architecture: modernbert, roberta, bert (bert-uncased is the same architecture as bert).
    model_type: str = "modernbert"
    # Size preset: small, base or large. Ignored when base_config is set.
    model_size: str = "base"
    # Start from this HF config (config.json path, folder or Hub id) instead of a size preset.
    base_config: str | None = None
    hidden_size: int | None = None
    num_hidden_layers: int | None = None
    num_attention_heads: int | None = None
    intermediate_size: int | None = None
    # Longest sequence the model supports. None -> 8192 (modernbert) or 512 (bert/roberta).
    max_position_embeddings: int | None = None
    # Any other HF config key, e.g. {"local_attention": 256, "hidden_dropout_prob": 0.0}.
    config_overrides: dict[str, Any] = field(default_factory=dict)
    # Embedding rows are rounded up to a multiple of this (faster matmuls).
    pad_vocab_to_multiple_of: int = 64
    seed: int = 42
    output_dir: str = "model"
    push_to_hub: bool = False
    hub_repo_id: str | None = None
    hub_private: bool = False

    def __post_init__(self) -> None:
        if self.model_type not in ARCH_PRESETS:
            raise ValueError(
                f"Unknown model_type {self.model_type!r}. Choose one of: {', '.join(ARCH_PRESETS)}"
            )
        if self.model_size not in MODEL_SIZES:
            raise ValueError(
                f"Unknown model_size {self.model_size!r}. Choose one of: {', '.join(MODEL_SIZES)}"
            )
        _check_positive(
            self, "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
            "max_position_embeddings", "pad_vocab_to_multiple_of",
        )
        if not isinstance(self.config_overrides, dict):
            raise ValueError("config_overrides must be a JSON object")
        if self.base_config is None:
            size = ARCH_PRESETS[self.model_type].sizes[self.model_size]
            hidden = self.hidden_size or size["hidden_size"]
            heads = self.num_attention_heads or size["num_attention_heads"]
            if hidden % heads:
                raise ValueError(
                    f"hidden_size ({hidden}) must be divisible by num_attention_heads ({heads})"
                )
        if self.push_to_hub and not self.hub_repo_id:
            raise ValueError("push_to_hub requires hub_repo_id (e.g. --hub-repo-id user/my-model)")


# PretrainConfig field -> TrainingArguments argument it sets. A key in `training_args` must not
# set one of these (use the dedicated field instead).
TRAINING_ARG_FIELDS = {
    "num_train_epochs": "num_train_epochs",
    "max_steps": "max_steps",
    "per_device_train_batch_size": "per_device_train_batch_size",
    "per_device_eval_batch_size": "per_device_eval_batch_size",
    "gradient_accumulation_steps": "gradient_accumulation_steps",
    "learning_rate": "learning_rate",
    "lr_scheduler_type": "lr_scheduler_type",
    "warmup_steps": "warmup_steps",
    "weight_decay": "weight_decay",
    "max_grad_norm": "max_grad_norm",
    "bf16": "bf16",
    "tf32": "tf32",
    "torch_compile": "torch_compile",
    "dataloader_num_workers": "dataloader_num_workers",
    "eval_steps": "eval_steps",
    "save_steps": "save_steps",
    "logging_steps": "logging_steps",
    "save_total_limit": "save_total_limit",
    "report_to": "report_to",
    "seed": "seed",
    "output_dir": "output_dir",
    "push_to_hub": "push_to_hub",
    "hub_repo_id": "hub_model_id",
    "hub_private": "hub_private_repo",
}
# Set by pretrainer itself.
_RESERVED_TRAINING_ARGS = {"eval_strategy", "save_strategy", "logging_strategy", "do_train", "do_eval"}


@dataclass
class PretrainConfig(BaseConfig):
    """Config for `pretrainer train mlm`: masked-language-model pretraining on packed chunks.

    The context length is the length of the packed examples, so the same command runs short-context
    pretraining (e.g. on chunk_512) and context extension (chunk_4096, starting from the first run).
    """

    # Model to train: a `model init` folder, a previous `train mlm` output/checkpoint, or a Hub id.
    model: str | None = None
    model_revision: str | None = None
    # None -> the tokenizer saved with the model.
    tokenizer: str | None = None
    # Packed data: a `data prepare` chunk folder (e.g. data/chunk_512) or a Hub dataset id.
    data: str | None = None
    # Hub dataset config, e.g. chunk_4096 for a repo pushed by `data prepare`.
    data_config_name: str | None = None
    train_split: str = "train"
    # None -> "validation", else "test", else no evaluation.
    eval_split: str | None = None
    max_eval_samples: int | None = None
    # None -> 0.3 for modernbert, 0.15 for bert/roberta.
    mlm_probability: float | None = None
    # ModernBERT only: RoPE base of the global-attention layers (e.g. 160000 for long context).
    global_rope_theta: float | None = None
    # None -> flash_attention_2 for ModernBERT when flash-attn and a GPU are available, else sdpa.
    attn_implementation: str | None = None
    num_train_epochs: float = 1.0
    # Total optimizer steps; overrides num_train_epochs.
    max_steps: int | None = None
    per_device_train_batch_size: int = 32
    # None -> per_device_train_batch_size.
    per_device_eval_batch_size: int | None = None
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-4
    lr_scheduler_type: str = "linear"
    # Warmup in optimizer steps. None -> warmup_ratio of the total steps.
    warmup_steps: int | None = None
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    # None -> on when the GPU supports it.
    bf16: bool | None = None
    tf32: bool | None = None
    torch_compile: bool = False
    dataloader_num_workers: int = 0
    # Evaluate and save this many times per epoch, unless eval_steps / save_steps are set.
    evals_per_epoch: int = 4
    eval_steps: int | None = None
    save_steps: int | None = None
    logging_steps: int = 100
    # Checkpoints kept in output_dir. None -> all.
    save_total_limit: int | None = 3
    report_to: list[str] = field(default_factory=lambda: ["none"])
    # true -> the latest checkpoint in output_dir; or a checkpoint path.
    resume_from_checkpoint: bool | str | None = None
    seed: int = 42
    # Extra transformers.TrainingArguments kwargs, e.g. {"adam_beta2": 0.98}.
    training_args: dict[str, Any] = field(default_factory=dict)
    output_dir: str = "mlm"
    push_to_hub: bool = False
    hub_repo_id: str | None = None
    hub_private: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.report_to, str):
            self.report_to = [s.strip() for s in self.report_to.split(",") if s.strip()]
        if self.mlm_probability is not None and not 0 < self.mlm_probability < 1:
            raise ValueError("mlm_probability must be in (0, 1)")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.num_train_epochs <= 0:
            raise ValueError("num_train_epochs must be positive")
        _check_positive(
            self, "max_steps", "per_device_train_batch_size", "per_device_eval_batch_size",
            "gradient_accumulation_steps", "learning_rate", "evals_per_epoch", "eval_steps",
            "save_steps", "logging_steps", "save_total_limit", "max_eval_samples", "global_rope_theta",
        )
        if self.warmup_steps is not None and self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0 or null")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if self.dataloader_num_workers < 0:
            raise ValueError("dataloader_num_workers must be >= 0")
        if not isinstance(self.training_args, dict):
            raise ValueError("training_args must be a JSON object")
        by_arg = {v: k for k, v in TRAINING_ARG_FIELDS.items()}
        clash = [k for k in self.training_args if k in by_arg]
        if clash:
            raise ValueError(
                "training_args keys with a dedicated setting: "
                + ", ".join(f"{k!r} (use {by_arg[k]!r})" for k in clash)
            )
        reserved = [k for k in self.training_args if k in _RESERVED_TRAINING_ARGS]
        if reserved:
            raise ValueError(f"training_args keys set by pretrainer: {reserved}")
        if self.push_to_hub and not self.hub_repo_id:
            raise ValueError("push_to_hub requires hub_repo_id (e.g. --hub-repo-id user/my-model)")

    def check_ready(self) -> None:
        """Validation that only matters when actually training."""
        if not self.model:
            raise ValueError(
                "No model given: pass --model <folder or Hub id> (create one with `pretrainer model init`)"
            )
        if not self.data:
            raise ValueError(
                "No data given: pass --data <folder or Hub id> (e.g. data/chunk_512 from "
                "`pretrainer data prepare`)"
            )
        import dataclasses

        from transformers import TrainingArguments

        known = {f.name for f in dataclasses.fields(TrainingArguments)}
        unknown = [k for k in self.training_args if k not in known]
        if unknown:
            hints = []
            for k in unknown:
                close = difflib.get_close_matches(k, known, n=1)
                hints.append(f"{k!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
            raise ValueError(f"Unknown TrainingArguments key(s) in training_args: {', '.join(hints)}")
