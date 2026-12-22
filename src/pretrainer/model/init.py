"""Build a randomly initialized masked-LM model sized for a trained tokenizer.

The model's vocabulary size (padded to a multiple of 64) and special-token ids come from the
tokenizer; its shape comes from a size preset, explicit overrides, or a custom HF config. The
output folder holds the model and a copy of the tokenizer, ready for `pretrainer train mlm`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ModelInitConfig
from ..presets import get_arch_preset

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "pretrainer_model_config.json"
STATS_FILENAME = "model_stats.json"

_DIMS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size")


@dataclass
class ModelInitResult:
    config: ModelInitConfig
    stats: dict[str, Any] = field(default_factory=dict)
    output_dir: Path | None = None


def modernbert_layer_types(num_layers: int, global_every: int) -> list[str]:
    """Layer i uses global (full) attention when i is a multiple of ``global_every``."""
    return ["full_attention" if i % global_every == 0 else "sliding_attention" for i in range(num_layers)]


def padded_vocab_size(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


def build_model_config(cfg: ModelInitConfig, tokenizer):
    """The HF config for ``cfg``, with vocab size and special ids taken from ``tokenizer``."""
    from transformers import AutoConfig, CONFIG_MAPPING

    preset = get_arch_preset(cfg.model_type)
    if cfg.base_config:
        try:
            hf_config = AutoConfig.from_pretrained(cfg.base_config)
        except OSError as e:
            raise ValueError(f"Could not load base_config {cfg.base_config!r}: {e}") from None
        if hf_config.model_type != preset.hf_model_type:
            raise ValueError(
                f"base_config is a {hf_config.model_type!r} config but model_type is "
                f"{cfg.model_type!r}; set --model-type to match."
            )
        kwargs: dict[str, Any] = {}
    else:
        hf_config = None
        kwargs = dict(preset.sizes[cfg.model_size])
        kwargs["max_position_embeddings"] = preset.max_position_embeddings

    for name in (*_DIMS, "max_position_embeddings"):
        value = getattr(cfg, name)
        if value is not None:
            kwargs[name] = value
    kwargs.update(cfg.config_overrides)

    max_len = kwargs.get("max_position_embeddings")
    specials = {
        "pad_token_id": tokenizer.pad_token_id,
        "cls_token_id": tokenizer.cls_token_id,
        "sep_token_id": tokenizer.sep_token_id,
        "bos_token_id": tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id,
        "eos_token_id": tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id,
    }
    kwargs.update({k: v for k, v in specials.items() if v is not None})
    kwargs["vocab_size"] = padded_vocab_size(len(tokenizer), cfg.pad_vocab_to_multiple_of)

    if preset.hf_model_type == "modernbert":
        kwargs.setdefault("sparse_prediction", True)
        kwargs.setdefault("sparse_pred_ignore_index", -100)
        # Only an init kwarg in recent transformers: turn it into the stored layer_types.
        global_every = kwargs.pop("global_attn_every_n_layers", None)
        if global_every is None and hf_config is not None:
            global_every = getattr(hf_config, "global_attn_every_n_layers", None)
        if "layer_types" not in cfg.config_overrides:
            num_layers = kwargs.get("num_hidden_layers") or hf_config.num_hidden_layers
            old = getattr(hf_config, "layer_types", None) if hf_config is not None else None
            if global_every is not None or not old or len(old) != num_layers:
                kwargs["layer_types"] = modernbert_layer_types(num_layers, global_every or 3)
    elif preset.hf_model_type == "roberta":
        # RoBERTa position ids start at pad_token_id + 1 (2 extra rows with the usual pad id 1).
        if max_len is not None:
            kwargs["max_position_embeddings"] = max_len + roberta_position_offset(kwargs.get("pad_token_id"))
        kwargs.setdefault("type_vocab_size", 1)
    elif preset.hf_model_type == "bert":
        kwargs.setdefault("type_vocab_size", 2)

    if hf_config is None:
        hf_config = CONFIG_MAPPING[preset.hf_model_type](**kwargs)
    else:
        for key, value in kwargs.items():
            setattr(hf_config, key, value)

    heads = hf_config.num_attention_heads
    if hf_config.hidden_size % heads:
        raise ValueError(
            f"hidden_size ({hf_config.hidden_size}) must be divisible by num_attention_heads ({heads})"
        )
    return hf_config


def roberta_position_offset(pad_token_id: int | None) -> int:
    return (pad_token_id or 0) + 1


def context_length(hf_config) -> int:
    """The longest input the model accepts (RoBERTa reserves pad_token_id + 1 position rows)."""
    n = hf_config.max_position_embeddings
    if hf_config.model_type == "roberta":
        return n - roberta_position_offset(hf_config.pad_token_id)
    return n


def model_stats(model, tokenizer) -> dict[str, Any]:
    emb = model.get_input_embeddings().weight.numel()
    total = model.num_parameters()
    hf_config = model.config
    stats: dict[str, Any] = {
        "model_type": hf_config.model_type,
        "parameters": total,
        "embedding_parameters": emb,
        "non_embedding_parameters": total - emb,
        "vocab_size": hf_config.vocab_size,
        "tokenizer_vocab_size": len(tokenizer),
        "hidden_size": hf_config.hidden_size,
        "num_hidden_layers": hf_config.num_hidden_layers,
        "num_attention_heads": hf_config.num_attention_heads,
        "intermediate_size": hf_config.intermediate_size,
        "max_length": context_length(hf_config),
        "special_token_ids": {
            k: getattr(hf_config, k, None)
            for k in ("pad_token_id", "cls_token_id", "sep_token_id", "bos_token_id", "eos_token_id")
        },
    }
    if hf_config.model_type == "modernbert":
        stats["layer_types"] = list(hf_config.layer_types)
    return stats


def init_model(cfg: ModelInitConfig) -> ModelInitResult:
    """Create the model described by ``cfg`` and save it (with the tokenizer) to ``cfg.output_dir``."""
    from transformers import AutoModelForMaskedLM, set_seed

    from ..data.pack import load_tokenizer

    logger.info("Loading tokenizer %s", cfg.tokenizer)
    tokenizer = load_tokenizer(cfg.tokenizer)
    if tokenizer.mask_token_id is None:
        raise ValueError(f"Tokenizer {cfg.tokenizer!r} has no mask token, which MLM needs.")
    if tokenizer.pad_token_id is None:
        raise ValueError(f"Tokenizer {cfg.tokenizer!r} has no pad token.")

    hf_config = build_model_config(cfg, tokenizer)
    set_seed(cfg.seed)
    model = AutoModelForMaskedLM.from_config(hf_config)

    max_len = context_length(hf_config)
    tok_max = getattr(tokenizer, "model_max_length", None)
    if tok_max and tok_max < 10**9 and tok_max > max_len:
        logger.warning(
            "The tokenizer's model_max_length (%d) is larger than the model's maximum length (%d).",
            tok_max, max_len,
        )

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    stats = model_stats(model, tokenizer)
    cfg.to_json_file(out / CONFIG_FILENAME)
    (out / STATS_FILENAME).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved %s model (%.1fM params) to %s", hf_config.model_type, stats["parameters"] / 1e6, out.resolve())

    if cfg.push_to_hub:
        from ..hub import push_folder_to_hub

        push_folder_to_hub(out, cfg.hub_repo_id, private=cfg.hub_private, commit_message="Initialize model")
    return ModelInitResult(config=cfg, stats=stats, output_dir=out)
