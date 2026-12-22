"""Per-architecture defaults used when a config leaves a field unset."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPreset:
    base_tokenizer: str
    model_max_length: int
    # Caveat logged as a warning when the preset is used.
    note: str | None = None


PRESETS: dict[str, ModelPreset] = {
    "modernbert": ModelPreset(base_tokenizer="answerdotai/ModernBERT-base", model_max_length=8192),
    "roberta": ModelPreset(base_tokenizer="FacebookAI/roberta-base", model_max_length=512),
    # Cased: keeps case and accents, the safe choice for multilingual / diacritic-heavy text.
    "bert": ModelPreset(base_tokenizer="google-bert/bert-base-cased", model_max_length=512),
    "bert-uncased": ModelPreset(
        base_tokenizer="google-bert/bert-base-uncased",
        model_max_length=512,
        note=(
            "bert-uncased lowercases text AND strips accents/diacritics (e.g. Yoruba tone marks). "
            "Use --model-type bert (cased) if your languages rely on them."
        ),
    ),
}


def get_preset(model_type: str) -> ModelPreset:
    try:
        return PRESETS[model_type]
    except KeyError:
        raise ValueError(
            f"Unknown model_type {model_type!r}. Choose one of: {', '.join(PRESETS)}"
        ) from None


@dataclass(frozen=True)
class ArchPreset:
    """Model-architecture defaults for `model init` / `train mlm`."""

    # Hugging Face `model_type` of the config class.
    hf_model_type: str
    # Size name -> config kwargs.
    sizes: dict[str, dict[str, int]]
    max_position_embeddings: int
    mlm_probability: float
    # Learned absolute positions cannot be extended by changing the config.
    learned_positions: bool


def _modernbert(hidden: int, layers: int, heads: int, ffn: int) -> dict[str, int]:
    return {
        "hidden_size": hidden, "num_hidden_layers": layers, "num_attention_heads": heads,
        "intermediate_size": ffn, "local_attention": 128, "global_attn_every_n_layers": 3,
    }


def _bert(hidden: int, layers: int, heads: int, ffn: int) -> dict[str, int]:
    return {
        "hidden_size": hidden, "num_hidden_layers": layers, "num_attention_heads": heads,
        "intermediate_size": ffn,
    }


_BERT_SIZES = {
    "small": _bert(512, 4, 8, 2048),
    "base": _bert(768, 12, 12, 3072),
    "large": _bert(1024, 24, 16, 4096),
}

ARCH_PRESETS: dict[str, ArchPreset] = {
    "modernbert": ArchPreset(
        hf_model_type="modernbert",
        sizes={
            # The AfriModernBERT-small shape.
            "small": _modernbert(384, 16, 6, 1152),
            "base": _modernbert(768, 22, 12, 1152),
            "large": _modernbert(1024, 28, 16, 2624),
        },
        max_position_embeddings=8192,
        mlm_probability=0.3,
        learned_positions=False,
    ),
    "roberta": ArchPreset(
        hf_model_type="roberta", sizes=_BERT_SIZES, max_position_embeddings=512,
        mlm_probability=0.15, learned_positions=True,
    ),
    "bert": ArchPreset(
        hf_model_type="bert", sizes=_BERT_SIZES, max_position_embeddings=512,
        mlm_probability=0.15, learned_positions=True,
    ),
}
# Same architecture, different tokenizer.
ARCH_PRESETS["bert-uncased"] = ARCH_PRESETS["bert"]

MODEL_SIZES = ("small", "base", "large")


def get_arch_preset(model_type: str) -> ArchPreset:
    try:
        return ARCH_PRESETS[model_type]
    except KeyError:
        raise ValueError(
            f"Unknown model_type {model_type!r}. Choose one of: {', '.join(ARCH_PRESETS)}"
        ) from None


def arch_for_hf_model_type(hf_model_type: str) -> ArchPreset | None:
    """The preset for a loaded model's ``config.model_type`` (None for other architectures)."""
    return next((p for p in ARCH_PRESETS.values() if p.hf_model_type == hf_model_type), None)
