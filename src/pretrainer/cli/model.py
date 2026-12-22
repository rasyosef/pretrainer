"""`pretrainer model ...` commands."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from ..config import ModelInitConfig
from ._common import (
    OUT,
    ConfigOpt,
    OutputDirOpt,
    PrintConfigOpt,
    PrivateOpt,
    PushToHubOpt,
    _drop_none,
    _parse_kv,
)

app = typer.Typer(help="Create models.", no_args_is_help=True)
console = Console()

ARCH = "Architecture"


@app.command()
def init(
    config: ConfigOpt = None,
    tokenizer: Annotated[Optional[str], typer.Option(
        help="Trained tokenizer: local folder or Hub id. Default: ./tokenizer.", rich_help_panel=ARCH,
    )] = None,
    model_type: Annotated[Optional[str], typer.Option(
        help="modernbert, roberta, bert or bert-uncased. Default: modernbert.", rich_help_panel=ARCH,
    )] = None,
    model_size: Annotated[Optional[str], typer.Option(
        help="Size preset: small, base or large. Default: base.", rich_help_panel=ARCH,
    )] = None,
    base_config: Annotated[Optional[str], typer.Option(
        help="Start from this HF config (config.json, folder or Hub id) instead of a size preset.",
        rich_help_panel=ARCH,
    )] = None,
    hidden_size: Annotated[Optional[int], typer.Option(rich_help_panel=ARCH)] = None,
    num_hidden_layers: Annotated[Optional[int], typer.Option(
        "--num-hidden-layers", "--num-layers", rich_help_panel=ARCH,
    )] = None,
    num_attention_heads: Annotated[Optional[int], typer.Option(
        "--num-attention-heads", "--num-heads", rich_help_panel=ARCH,
    )] = None,
    intermediate_size: Annotated[Optional[int], typer.Option(rich_help_panel=ARCH)] = None,
    max_position_embeddings: Annotated[Optional[int], typer.Option(
        "--max-position-embeddings", "--max-length",
        help="Longest sequence the model supports. Default: 8192 (modernbert), 512 (bert/roberta).",
        rich_help_panel=ARCH,
    )] = None,
    config_override: Annotated[Optional[list[str]], typer.Option(
        help="Any other HF config key, as KEY=VALUE (JSON value). Repeatable, "
        "e.g. --config-override local_attention=256.",
        rich_help_panel=ARCH,
    )] = None,
    pad_vocab_to_multiple_of: Annotated[Optional[int], typer.Option(
        help="Round the embedding rows up to a multiple of this. Default: 64.", rich_help_panel=ARCH,
    )] = None,
    seed: Annotated[Optional[int], typer.Option(help="Initialization seed.", rich_help_panel=ARCH)] = None,
    output_dir: OutputDirOpt = None,
    push_to_hub: PushToHubOpt = None,
    hub_repo_id: Annotated[Optional[str], typer.Option(
        help="Hub model repo, e.g. user/my-model-init.", rich_help_panel=OUT,
    )] = None,
    private: PrivateOpt = None,
    print_config: PrintConfigOpt = False,
) -> None:
    """Create a randomly initialized masked-LM model sized for your tokenizer.

    Example: pretrainer model init --tokenizer ./tokenizer --model-type modernbert --model-size small -o model
    """
    overrides = _drop_none({
        "tokenizer": tokenizer,
        "model_type": model_type,
        "model_size": model_size,
        "base_config": base_config,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": max_position_embeddings,
        "config_overrides": _parse_kv(config_override, "--config-override"),
        "pad_vocab_to_multiple_of": pad_vocab_to_multiple_of,
        "seed": seed,
        "output_dir": output_dir,
        "push_to_hub": push_to_hub,
        "hub_repo_id": hub_repo_id,
        "hub_private": private,
    })
    try:
        base = ModelInitConfig.from_json_file(config) if config else ModelInitConfig()
        cfg = base.update(overrides)
    except (ValueError, TypeError) as e:
        raise typer.BadParameter(str(e)) from None

    if print_config:
        typer.echo(cfg.to_json_string(), nl=False)
        raise typer.Exit()

    from ..model.init import init_model

    try:
        result = init_model(cfg)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1) from None

    s = result.stats
    table = Table(title="Model", show_edge=False)
    table.add_column("setting")
    table.add_column("value", justify="right")
    rows = [
        ("model_type", s["model_type"]),
        ("parameters", f"{s['parameters'] / 1e6:.1f}M"),
        ("embedding / non-embedding", f"{s['embedding_parameters'] / 1e6:.1f}M / {s['non_embedding_parameters'] / 1e6:.1f}M"),
        ("hidden / layers / heads / ffn", f"{s['hidden_size']} / {s['num_hidden_layers']} / {s['num_attention_heads']} / {s['intermediate_size']}"),
        ("vocab (tokenizer)", f"{s['vocab_size']:,} ({s['tokenizer_vocab_size']:,})"),
        ("max length", f"{s['max_length']:,}"),
    ]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)
    console.print(f"\n[bold green]Done[/bold green]. Saved to [bold]{result.output_dir}[/bold]")
