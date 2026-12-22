"""`pretrainer train ...` commands."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from ..config import PretrainConfig
from ._common import (
    OUT,
    ConfigOpt,
    OutputDirOpt,
    PrintConfigOpt,
    PrivateOpt,
    PushToHubOpt,
    _csv,
    _drop_none,
    _parse_kv,
)

app = typer.Typer(help="Pretrain models.", no_args_is_help=True)
console = Console()

MODEL = "Model"
DATA = "Data"
OPT = "Optimization"
SCHED = "Schedule"
HW = "Precision and speed"


@app.command()
def mlm(
    config: ConfigOpt = None,
    # Model
    model: Annotated[Optional[str], typer.Option(
        help="Model to train: a `model init` folder, a previous `train mlm` output or checkpoint, "
        "or a Hub id.", rich_help_panel=MODEL,
    )] = None,
    model_revision: Annotated[Optional[str], typer.Option(
        help="Hub revision (branch, tag or commit) of --model.", rich_help_panel=MODEL,
    )] = None,
    tokenizer: Annotated[Optional[str], typer.Option(
        help="Tokenizer folder or Hub id. Default: the one saved with the model.", rich_help_panel=MODEL,
    )] = None,
    mlm_probability: Annotated[Optional[float], typer.Option(
        help="Fraction of tokens masked. Default: 0.3 (modernbert), 0.15 (bert/roberta).",
        rich_help_panel=MODEL,
    )] = None,
    global_rope_theta: Annotated[Optional[float], typer.Option(
        help="ModernBERT: RoPE base of the global-attention layers (e.g. 160000). Default: unchanged.",
        rich_help_panel=MODEL,
    )] = None,
    attn_implementation: Annotated[Optional[str], typer.Option(
        help="flash_attention_2, sdpa or eager. Default: flash_attention_2 for ModernBERT on GPU when "
        "flash-attn is installed, else sdpa.", rich_help_panel=MODEL,
    )] = None,
    # Data
    data: Annotated[Optional[str], typer.Option(
        help="Packed data: a `data prepare` chunk folder (e.g. data/chunk_512) or a Hub dataset id. "
        "Its example length is the training context length.", rich_help_panel=DATA,
    )] = None,
    data_config_name: Annotated[Optional[str], typer.Option(
        help="Hub dataset config, e.g. chunk_4096.", rich_help_panel=DATA,
    )] = None,
    train_split: Annotated[Optional[str], typer.Option(help="Default: train.", rich_help_panel=DATA)] = None,
    eval_split: Annotated[Optional[str], typer.Option(
        help="Default: validation, else test, else no evaluation.", rich_help_panel=DATA,
    )] = None,
    max_eval_samples: Annotated[Optional[int], typer.Option(
        help="Evaluate on at most this many chunks.", rich_help_panel=DATA,
    )] = None,
    # Optimization
    learning_rate: Annotated[Optional[float], typer.Option(
        "--learning-rate", "--lr", help="Peak learning rate. Default: 5e-4.", rich_help_panel=OPT,
    )] = None,
    batch_size: Annotated[Optional[int], typer.Option(
        "--batch-size", "--per-device-train-batch-size", help="Per-device train batch. Default: 32.",
        rich_help_panel=OPT,
    )] = None,
    eval_batch_size: Annotated[Optional[int], typer.Option(
        "--eval-batch-size", "--per-device-eval-batch-size", help="Default: the train batch size.",
        rich_help_panel=OPT,
    )] = None,
    gradient_accumulation_steps: Annotated[Optional[int], typer.Option(rich_help_panel=OPT)] = None,
    weight_decay: Annotated[Optional[float], typer.Option(help="Default: 0.01.", rich_help_panel=OPT)] = None,
    max_grad_norm: Annotated[Optional[float], typer.Option(help="Default: 1.0.", rich_help_panel=OPT)] = None,
    training_arg: Annotated[Optional[list[str]], typer.Option(
        help="Any other transformers TrainingArguments setting, as KEY=VALUE (JSON value). Repeatable, "
        "e.g. --training-arg adam_beta2=0.98.", rich_help_panel=OPT,
    )] = None,
    seed: Annotated[Optional[int], typer.Option(help="Default: 42.", rich_help_panel=OPT)] = None,
    # Schedule
    epochs: Annotated[Optional[float], typer.Option(
        "--epochs", "--num-train-epochs", help="Passes over the data. Default: 1.", rich_help_panel=SCHED,
    )] = None,
    max_steps: Annotated[Optional[int], typer.Option(
        help="Total optimizer steps; overrides --epochs.", rich_help_panel=SCHED,
    )] = None,
    lr_scheduler_type: Annotated[Optional[str], typer.Option(
        help="linear, cosine, constant_with_warmup, ... Default: linear.", rich_help_panel=SCHED,
    )] = None,
    warmup_steps: Annotated[Optional[int], typer.Option(
        help="Warmup steps. Default: --warmup-ratio of the total steps.", rich_help_panel=SCHED,
    )] = None,
    warmup_ratio: Annotated[Optional[float], typer.Option(
        help="Warmup as a fraction of the total steps, when --warmup-steps is unset. Default: 0.05.",
        rich_help_panel=SCHED,
    )] = None,
    evals_per_epoch: Annotated[Optional[int], typer.Option(
        help="Evaluate and checkpoint this many times per epoch. Default: 4.", rich_help_panel=SCHED,
    )] = None,
    eval_steps: Annotated[Optional[int], typer.Option(
        help="Evaluate every N steps (overrides --evals-per-epoch).", rich_help_panel=SCHED,
    )] = None,
    save_steps: Annotated[Optional[int], typer.Option(
        help="Checkpoint every N steps (overrides --evals-per-epoch).", rich_help_panel=SCHED,
    )] = None,
    logging_steps: Annotated[Optional[int], typer.Option(help="Default: 100.", rich_help_panel=SCHED)] = None,
    save_total_limit: Annotated[Optional[int], typer.Option(
        help="Checkpoints to keep. Default: 3.", rich_help_panel=SCHED,
    )] = None,
    resume: Annotated[Optional[bool], typer.Option(
        "--resume/--no-resume", help="Resume from the latest checkpoint in the output dir.",
        rich_help_panel=SCHED,
    )] = None,
    resume_from: Annotated[Optional[str], typer.Option(
        help="Resume from this checkpoint folder.", rich_help_panel=SCHED,
    )] = None,
    # Precision and speed
    bf16: Annotated[Optional[bool], typer.Option(
        "--bf16/--no-bf16", help="Default: on when the GPU supports it.", rich_help_panel=HW,
    )] = None,
    tf32: Annotated[Optional[bool], typer.Option(
        "--tf32/--no-tf32", help="Default: on for Ampere or newer GPUs.", rich_help_panel=HW,
    )] = None,
    torch_compile: Annotated[Optional[bool], typer.Option(
        "--torch-compile/--no-torch-compile", help="Compile the model with torch.compile.",
        rich_help_panel=HW,
    )] = None,
    dataloader_num_workers: Annotated[Optional[int], typer.Option(rich_help_panel=HW)] = None,
    # Output
    output_dir: OutputDirOpt = None,
    report_to: Annotated[Optional[str], typer.Option(
        help="Comma-separated loggers: none, wandb, tensorboard, ... Default: none.", rich_help_panel=OUT,
    )] = None,
    push_to_hub: PushToHubOpt = None,
    hub_repo_id: Annotated[Optional[str], typer.Option(
        help="Hub model repo, e.g. user/my-model. Checkpoints are pushed as they are saved.",
        rich_help_panel=OUT,
    )] = None,
    private: PrivateOpt = None,
    print_config: PrintConfigOpt = False,
) -> None:
    """Pretrain with masked language modeling on packed chunks.

    The context length is the length of the packed examples, so run it once per phase:
    pretrainer train mlm --model model --data data/chunk_512 -o mlm-512, then
    pretrainer train mlm --model mlm-512 --data data/chunk_4096 --lr 1.5e-4 -o mlm-4096.
    """
    if resume and resume_from:
        raise typer.BadParameter("use either --resume or --resume-from, not both")
    resume_value = resume_from or (True if resume else None)
    overrides = _drop_none({
        "model": model,
        "model_revision": model_revision,
        "tokenizer": tokenizer,
        "data": data,
        "data_config_name": data_config_name,
        "train_split": train_split,
        "eval_split": eval_split,
        "max_eval_samples": max_eval_samples,
        "mlm_probability": mlm_probability,
        "global_rope_theta": global_rope_theta,
        "attn_implementation": attn_implementation,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": lr_scheduler_type,
        "warmup_steps": warmup_steps,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "max_grad_norm": max_grad_norm,
        "bf16": bf16,
        "tf32": tf32,
        "torch_compile": torch_compile,
        "dataloader_num_workers": dataloader_num_workers,
        "evals_per_epoch": evals_per_epoch,
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "logging_steps": logging_steps,
        "save_total_limit": save_total_limit,
        "report_to": _csv(report_to),
        "resume_from_checkpoint": resume_value,
        "seed": seed,
        "training_args": _parse_kv(training_arg, "--training-arg"),
        "output_dir": output_dir,
        "push_to_hub": push_to_hub,
        "hub_repo_id": hub_repo_id,
        "hub_private": private,
    })
    if resume is False:  # --no-resume clears a resume set in the JSON config
        overrides["resume_from_checkpoint"] = None
    try:
        base = PretrainConfig.from_json_file(config) if config else PretrainConfig()
        cfg = base.update(overrides)
    except (ValueError, TypeError) as e:
        raise typer.BadParameter(str(e)) from None

    if print_config:
        typer.echo(cfg.to_json_string(), nl=False)
        raise typer.Exit()

    from ..train.mlm import pretrain_mlm

    try:
        result = pretrain_mlm(cfg)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1) from None

    s = result.stats
    table = Table(title="Training", show_edge=False)
    table.add_column("metric")
    table.add_column("value", justify="right")
    rows = [
        ("context length", f"{s['context_length']:,}"),
        ("steps", f"{s['steps']:,}"),
        ("tokens seen", f"{s['tokens_seen']:,}"),
        ("train loss", f"{s['train_loss']:.4f}"),
    ]
    if s["eval_loss"] is not None:
        rows += [("eval loss", f"{s['eval_loss']:.4f}"), ("perplexity", f"{s['perplexity']:.2f}")]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)
    console.print(f"\n[bold green]Done[/bold green] in {s['seconds']}s. Saved to [bold]{result.output_dir}[/bold]")
