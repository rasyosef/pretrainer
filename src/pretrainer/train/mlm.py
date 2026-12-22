"""Masked-language-model pretraining on packed, fixed-length chunks.

The context length is read from the data: every example produced by `pretrainer data prepare` has
exactly ``chunk_size`` tokens. Running this on ``chunk_512`` from a fresh `model init` folder and then
on ``chunk_4096`` from the first run's output gives the short-then-long-context schedule.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import PretrainConfig
from ..presets import arch_for_hf_model_type

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "pretrainer_train_config.json"
STATS_FILENAME = "train_stats.json"

_AUTO_EVAL_SPLITS = ("validation", "test")


@dataclass
class TrainResult:
    config: PretrainConfig
    stats: dict[str, Any] = field(default_factory=dict)
    output_dir: Path | None = None


@dataclass
class TrainPlan:
    """Step counts derived from the data size and batch settings."""

    steps_per_epoch: int
    total_steps: int
    warmup_steps: int
    eval_steps: int
    save_steps: int
    effective_batch_size: int


def plan_steps(cfg: PretrainConfig, num_examples: int, world_size: int = 1) -> TrainPlan:
    per_step = cfg.per_device_train_batch_size * world_size
    batches = math.ceil(num_examples / per_step)
    steps_per_epoch = max(1, batches // cfg.gradient_accumulation_steps)
    total = cfg.max_steps or math.ceil(cfg.num_train_epochs * steps_per_epoch)
    interval = max(1, steps_per_epoch // cfg.evals_per_epoch)
    warmup = cfg.warmup_steps if cfg.warmup_steps is not None else math.ceil(total * cfg.warmup_ratio)
    return TrainPlan(
        steps_per_epoch=steps_per_epoch,
        total_steps=total,
        warmup_steps=int(warmup),
        eval_steps=cfg.eval_steps or interval,
        save_steps=cfg.save_steps or interval,
        effective_batch_size=per_step * cfg.gradient_accumulation_steps,
    )


def load_packed_data(cfg: PretrainConfig):
    """Return ``(train, eval_or_None, eval_split_name)`` from a local folder or a Hub dataset."""
    from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

    if Path(cfg.data).exists():
        try:
            ds = load_from_disk(cfg.data)
        except FileNotFoundError:
            chunks = sorted(p.name for p in Path(cfg.data).glob("chunk_*") if p.is_dir())
            hint = f" It contains {', '.join(chunks)}: pick one." if chunks else ""
            raise ValueError(
                f"{cfg.data!r} is not a saved dataset. Point --data at a chunk folder such as "
                f"data/chunk_512, not its parent.{hint}"
            ) from None
    else:
        try:
            ds = load_dataset(cfg.data, cfg.data_config_name)
        except Exception as e:  # noqa: BLE001 - datasets raises many error types
            raise ValueError(f"Could not load dataset {cfg.data!r}: {e}") from None
    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})
    if cfg.train_split not in ds:
        raise ValueError(f"No {cfg.train_split!r} split in {cfg.data!r} (splits: {list(ds)})")
    train = ds[cfg.train_split]

    if cfg.eval_split:
        if cfg.eval_split not in ds:
            raise ValueError(f"No {cfg.eval_split!r} split in {cfg.data!r} (splits: {list(ds)})")
        eval_name = cfg.eval_split
    else:
        eval_name = next((s for s in _AUTO_EVAL_SPLITS if s in ds and s != cfg.train_split), None)
    eval_ds = ds[eval_name] if eval_name else None
    if eval_ds is not None and cfg.max_eval_samples:
        eval_ds = eval_ds.select(range(min(cfg.max_eval_samples, len(eval_ds))))

    for name, split in (("train", train), ("eval", eval_ds)):
        if split is not None and "input_ids" not in split.column_names:
            raise ValueError(
                f"The {name} split has no input_ids column (columns: {split.column_names}). "
                "Train on the output of `pretrainer data prepare`."
            )
    if len(train) == 0:
        raise ValueError("The train split is empty.")
    return train, eval_ds, eval_name


def set_global_rope_theta(hf_config, theta: float) -> None:
    """Set ModernBERT's global-attention RoPE base, for old and new transformers configs."""
    rope = getattr(hf_config, "rope_parameters", None)
    if isinstance(rope, dict) and "full_attention" in rope:
        rope["full_attention"]["rope_theta"] = float(theta)
    else:
        hf_config.global_rope_theta = float(theta)


def get_global_rope_theta(hf_config) -> float | None:
    rope = getattr(hf_config, "rope_parameters", None)
    if isinstance(rope, dict) and "full_attention" in rope:
        return rope["full_attention"].get("rope_theta")
    return getattr(hf_config, "global_rope_theta", None)


def _auto_precision(cfg: PretrainConfig) -> tuple[bool, bool]:
    import torch

    cuda = torch.cuda.is_available()
    bf16 = cfg.bf16 if cfg.bf16 is not None else bool(cuda and torch.cuda.is_bf16_supported())
    tf32 = cfg.tf32 if cfg.tf32 is not None else bool(cuda and torch.cuda.get_device_capability()[0] >= 8)
    return bf16, tf32


def _auto_attn(cfg: PretrainConfig, hf_model_type: str, bf16: bool) -> str | None:
    if cfg.attn_implementation:
        return cfg.attn_implementation
    if hf_model_type not in ("modernbert", "bert", "roberta"):
        return None
    import torch
    from transformers.utils import is_flash_attn_2_available

    if hf_model_type == "modernbert" and torch.cuda.is_available() and is_flash_attn_2_available():
        if bf16:
            return "flash_attention_2"
        logger.warning("flash-attn is installed but bf16 is off; using sdpa attention instead.")
    return "sdpa"


def pretrain_mlm(cfg: PretrainConfig) -> TrainResult:
    """Run MLM pretraining as described by ``cfg`` and save the final model to ``cfg.output_dir``."""
    cfg.check_ready()
    from transformers import (
        AutoConfig, AutoModelForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments,
    )

    from ..data.pack import load_tokenizer
    from ..model.init import context_length

    train_ds, eval_ds, eval_name = load_packed_data(cfg)
    seq_len = len(train_ds[0]["input_ids"])

    try:
        hf_config = AutoConfig.from_pretrained(cfg.model, revision=cfg.model_revision)
    except OSError as e:
        raise ValueError(
            f"Could not load model {cfg.model!r}: not a model folder or a Hub id you can access. "
            f"Create one with `pretrainer model init`. ({e})"
        ) from None
    arch = arch_for_hf_model_type(hf_config.model_type)
    max_len = context_length(hf_config)
    if seq_len > max_len:
        if arch is not None and not arch.learned_positions:
            logger.info("Raising max_position_embeddings %d -> %d for %d-token chunks", max_len, seq_len, seq_len)
            hf_config.max_position_embeddings = seq_len
        else:
            raise ValueError(
                f"The data has {seq_len}-token examples but this {hf_config.model_type} model supports "
                f"at most {max_len} positions (learned position embeddings). Re-run `model init` with "
                "a larger --max-position-embeddings or prepare shorter chunks."
            )
    if cfg.global_rope_theta is not None:
        if hf_config.model_type != "modernbert":
            raise ValueError("global_rope_theta only applies to ModernBERT models")
        logger.info("Global RoPE theta: %s -> %s", get_global_rope_theta(hf_config), cfg.global_rope_theta)
        set_global_rope_theta(hf_config, cfg.global_rope_theta)

    if cfg.tokenizer:
        tokenizer = load_tokenizer(cfg.tokenizer)
    else:
        tokenizer = load_tokenizer(cfg.model, revision=cfg.model_revision)
    if tokenizer.mask_token_id is None:
        raise ValueError("The tokenizer has no mask token, which MLM needs.")
    if len(tokenizer) > hf_config.vocab_size:
        raise ValueError(
            f"The tokenizer has {len(tokenizer)} tokens but the model's vocab_size is "
            f"{hf_config.vocab_size}; use the tokenizer the model was initialized with."
        )

    bf16, tf32 = _auto_precision(cfg)
    attn = _auto_attn(cfg, hf_config.model_type, bf16)
    load_kwargs: dict[str, Any] = {"config": hf_config, "revision": cfg.model_revision}
    if attn:
        load_kwargs["attn_implementation"] = attn
    model = AutoModelForMaskedLM.from_pretrained(cfg.model, **load_kwargs)

    mlm_probability = cfg.mlm_probability or (arch.mlm_probability if arch else 0.15)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=mlm_probability)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    plan = plan_steps(cfg, len(train_ds), world_size)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.to_json_file(out / CONFIG_FILENAME)

    args = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps or -1,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size or cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_steps=plan.warmup_steps,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        bf16=bf16,
        tf32=tf32 or None,
        torch_compile=cfg.torch_compile,
        dataloader_num_workers=cfg.dataloader_num_workers,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=plan.eval_steps if eval_ds is not None else None,
        save_strategy="steps",
        save_steps=plan.save_steps,
        save_total_limit=cfg.save_total_limit,
        logging_strategy="steps",
        logging_steps=cfg.logging_steps,
        report_to=cfg.report_to,
        seed=cfg.seed,
        push_to_hub=cfg.push_to_hub,
        hub_model_id=cfg.hub_repo_id,
        hub_private_repo=cfg.hub_private if cfg.push_to_hub else None,
        **cfg.training_args,
    )

    n_params = model.num_parameters()
    tokens_per_epoch = len(train_ds) * seq_len
    logger.info(
        "%s, %.1fM params, attention %s | context %d | %s train / %s %s chunks | %.1fM tokens per epoch",
        hf_config.model_type, n_params / 1e6, attn or "default", seq_len, f"{len(train_ds):,}",
        f"{len(eval_ds):,}" if eval_ds is not None else 0, eval_name or "eval", tokens_per_epoch / 1e6,
    )
    logger.info(
        "%d steps (%d per epoch), effective batch %d, warmup %d, eval/save every %d/%d steps, "
        "mlm_probability %s, bf16 %s",
        plan.total_steps, plan.steps_per_epoch, plan.effective_batch_size, plan.warmup_steps,
        plan.eval_steps, plan.save_steps, mlm_probability, bf16,
    )

    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=collator, processing_class=tokenizer,
    )
    start = time.time()
    train_out = trainer.train(resume_from_checkpoint=cfg.resume_from_checkpoint)
    trainer.save_model(str(out))
    eval_metrics = trainer.evaluate() if eval_ds is not None else {}

    eval_loss = eval_metrics.get("eval_loss")
    steps = trainer.state.global_step
    stats = {
        "model": cfg.model,
        "model_type": hf_config.model_type,
        "parameters": n_params,
        "data": cfg.data,
        "context_length": seq_len,
        "max_position_embeddings": model.config.max_position_embeddings,
        "global_rope_theta": get_global_rope_theta(model.config) if hf_config.model_type == "modernbert" else None,
        "mlm_probability": mlm_probability,
        "attn_implementation": attn,
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds) if eval_ds is not None else 0,
        "eval_split": eval_name,
        "steps": steps,
        "effective_batch_size": plan.effective_batch_size,
        "warmup_steps": plan.warmup_steps,
        "tokens_seen": steps * plan.effective_batch_size * seq_len,
        "train_loss": train_out.training_loss,
        "eval_loss": eval_loss,
        "perplexity": math.exp(min(eval_loss, 700)) if eval_loss is not None else None,
        "seconds": round(time.time() - start, 1),
    }
    if trainer.is_world_process_zero():
        (out / STATS_FILENAME).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved model to %s", out.resolve())
    if cfg.push_to_hub:
        trainer.push_to_hub(commit_message="End of training")
    return TrainResult(config=cfg, stats=stats, output_dir=out)
