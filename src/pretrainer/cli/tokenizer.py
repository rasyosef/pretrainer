"""`pretrainer tokenizer ...` commands."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ..config import TokenizerTrainingConfig
from ._common import (
    OUT,
    ConfigOpt,
    DataFilesOpt,
    DatasetOpt,
    DownloadProcOpt,
    MaxCharsOpt,
    MaxDocsOpt,
    OutputDirOpt,
    PrintConfigOpt,
    PrivateOpt,
    PushToHubOpt,
    RepeatOpt,
    SeedOpt,
    SplitOpt,
    StreamingOpt,
    SubsetsOpt,
    TextColumnOpt,
    UpsampleTiersOpt,
    _csv,
    _drop_none,
    dataset_overrides,
    subset_table,
)

app = typer.Typer(help="Train and publish tokenizers.", no_args_is_help=True)
console = Console()

TOK = "Tokenizer"


@app.command()
def train(
    config: ConfigOpt = None,
    # Tokenizer
    model_type: Optional[str] = typer.Option(
        None, help="Architecture preset: modernbert | roberta | bert | bert-uncased.", rich_help_panel=TOK
    ),
    base_tokenizer: Optional[str] = typer.Option(
        None, help="Tokenizer (HF id or path) whose pipeline/specials to reuse. Default: from preset.",
        rich_help_panel=TOK,
    ),
    vocab_size: Optional[int] = typer.Option(None, help="Target vocabulary size.", rich_help_panel=TOK),
    min_frequency: Optional[int] = typer.Option(
        None, help="Minimum pair frequency for a merge.", rich_help_panel=TOK
    ),
    model_max_length: Optional[int] = typer.Option(
        None, help="Max sequence length stored in the tokenizer. Default: from preset.",
        rich_help_panel=TOK,
    ),
    special_tokens: Optional[str] = typer.Option(
        None, help="Comma-separated extra special tokens to add.", rich_help_panel=TOK
    ),
    batch_size: Optional[int] = typer.Option(
        None, help="Documents per batch fed to the trainer.", rich_help_panel=TOK
    ),
    # Dataset
    dataset: DatasetOpt = None,
    subsets: SubsetsOpt = None,
    data_files: DataFilesOpt = None,
    split: SplitOpt = None,
    text_column: TextColumnOpt = None,
    max_docs: MaxDocsOpt = None,
    repeat: RepeatOpt = None,
    upsample_tiers: UpsampleTiersOpt = None,
    max_chars_per_doc: MaxCharsOpt = None,
    streaming: StreamingOpt = None,
    num_proc: DownloadProcOpt = None,
    seed: SeedOpt = None,
    # Output
    output_dir: OutputDirOpt = None,
    push_to_hub: PushToHubOpt = None,
    hub_repo_id: Optional[str] = typer.Option(None, help="Hub repo, e.g. user/my-tokenizer.", rich_help_panel=OUT),
    private: PrivateOpt = None,
    print_config: PrintConfigOpt = False,
) -> None:
    """Train a new tokenizer on a (streamed) dataset, TinyStories by default.

    Example: pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 8192 --max-docs 100000
    """
    overrides = _drop_none({
        "model_type": model_type,
        "base_tokenizer": base_tokenizer,
        "vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "model_max_length": model_max_length,
        "new_special_tokens": _csv(special_tokens),
        "batch_size": batch_size,
        "output_dir": output_dir,
        "push_to_hub": push_to_hub,
        "hub_repo_id": hub_repo_id,
        "hub_private": private,
        "dataset": dataset_overrides(
            dataset=dataset, subsets=subsets, data_files=data_files, split=split,
            text_column=text_column, max_docs=max_docs, repeat=repeat,
            upsample_tiers=upsample_tiers, max_chars_per_doc=max_chars_per_doc,
            streaming=streaming, num_proc=num_proc, seed=seed,
        ),
    })
    try:
        base = TokenizerTrainingConfig.from_json_file(config) if config else TokenizerTrainingConfig()
        cfg = base.update(overrides).resolved()
    except (ValueError, TypeError) as e:
        raise typer.BadParameter(str(e)) from None

    if print_config:
        typer.echo(cfg.to_json_string(), nl=False)
        raise typer.Exit()

    from ..tokenizer.train import train_tokenizer

    try:
        result = train_tokenizer(cfg)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1) from None
    _print_summary(result)


@app.command()
def push(
    local_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Saved tokenizer folder."),
    repo_id: str = typer.Argument(..., help="Hub repo, e.g. user/my-tokenizer."),
    private: bool = typer.Option(False, "--private/--public", help="Hub repo visibility."),
) -> None:
    """Upload a trained tokenizer folder to the Hugging Face Hub."""
    from ..hub import push_folder_to_hub

    url = push_folder_to_hub(local_dir, repo_id, private=private)
    console.print(f"[green]Pushed[/green] {local_dir} -> {url}")


def _print_summary(result) -> None:
    stats = result.stats
    console.print(subset_table(stats["subsets"]))

    vocab, padded = stats["vocab_size"], stats["vocab_size_padded_to_64"]
    specials = ", ".join(f"{v['token']}={v['id']}" for v in stats["special_tokens"].values())
    console.print(
        f"\n[bold green]Done[/bold green] in {stats['training_seconds']}s: "
        f"vocab {vocab:,}" + (f" (pads to {padded:,})" if padded != vocab else "")
        + f", max length {stats['model_max_length']}"
    )
    console.print(f"Special tokens: {specials}")
    console.print(f"Sample: {' '.join(stats['sample']['tokens'][:24])}")
    if result.output_dir:
        console.print(f"Saved to [bold]{result.output_dir}[/bold]")
