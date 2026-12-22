"""`pretrainer data ...` commands."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from ..config import DataPrepConfig
from ._common import (
    DATA,
    OUT,
    ConfigOpt,
    DataFilesOpt,
    DatasetOpt,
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

app = typer.Typer(help="Tokenize and pack pretraining data.", no_args_is_help=True)
console = Console()

PACK = "Packing"


@app.command()
def prepare(
    config: ConfigOpt = None,
    # Packing
    tokenizer: Annotated[Optional[str], typer.Option(
        help="Trained tokenizer: local folder or Hub id. Default: ./tokenizer.", rich_help_panel=PACK,
    )] = None,
    chunk_sizes: Annotated[Optional[str], typer.Option(
        help="Comma-separated tokens per example, e.g. 128,512,1024. Default: 512.", rich_help_panel=PACK,
    )] = None,
    add_special_tokens: Annotated[Optional[bool], typer.Option(
        "--add-special-tokens/--no-add-special-tokens",
        help="Wrap each document in the tokenizer's specials ([CLS] ... [SEP]).", rich_help_panel=PACK,
    )] = None,
    validation_size: Annotated[Optional[float], typer.Option(
        help="Fraction of chunks held out as a validation split.", rich_help_panel=PACK,
    )] = None,
    batch_size: Annotated[Optional[int], typer.Option(
        help="Documents per tokenize/pack batch.", rich_help_panel=PACK,
    )] = None,
    num_proc: Annotated[Optional[int], typer.Option(
        help="Processes for tokenizing and packing.", rich_help_panel=PACK,
    )] = None,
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
    download_num_proc: Annotated[Optional[int], typer.Option(
        help="Processes for non-streaming downloads.", rich_help_panel=DATA,
    )] = None,
    seed: SeedOpt = None,
    # Output
    output_dir: OutputDirOpt = None,
    cache_dir: Annotated[Optional[str], typer.Option(
        help="Scratch dir for intermediate files (deleted afterwards). Default: system temp.",
        rich_help_panel=OUT,
    )] = None,
    push_to_hub: PushToHubOpt = None,
    hub_repo_id: Annotated[Optional[str], typer.Option(
        help="Hub dataset repo, e.g. user/my-data. Each chunk size becomes a config.", rich_help_panel=OUT,
    )] = None,
    private: PrivateOpt = None,
    print_config: PrintConfigOpt = False,
) -> None:
    """Tokenize a (streamed) dataset and pack it into fixed-length chunks, one dataset per size.

    Example: pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer --max-docs 100000 --chunk-sizes 128,512
    """
    overrides = _drop_none({
        "tokenizer": tokenizer,
        "chunk_sizes": _csv(chunk_sizes),
        "add_special_tokens": add_special_tokens,
        "validation_size": validation_size,
        "batch_size": batch_size,
        "num_proc": num_proc,
        "output_dir": output_dir,
        "cache_dir": cache_dir,
        "push_to_hub": push_to_hub,
        "hub_repo_id": hub_repo_id,
        "hub_private": private,
        "dataset": dataset_overrides(
            dataset=dataset, subsets=subsets, data_files=data_files, split=split,
            text_column=text_column, max_docs=max_docs, repeat=repeat,
            upsample_tiers=upsample_tiers, max_chars_per_doc=max_chars_per_doc,
            streaming=streaming, num_proc=download_num_proc, seed=seed,
        ),
    })
    try:
        base = DataPrepConfig.from_json_file(config) if config else DataPrepConfig()
        cfg = base.update(overrides)
    except (ValueError, TypeError) as e:
        raise typer.BadParameter(str(e)) from None

    if print_config:
        typer.echo(cfg.to_json_string(), nl=False)
        raise typer.Exit()

    from ..data.pack import prepare_data

    try:
        result = prepare_data(cfg)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1) from None
    _print_summary(result)


def _print_summary(result) -> None:
    stats = result.stats
    console.print(subset_table(stats["subsets"]))

    table = Table(title="Packed", show_edge=False)
    table.add_column("chunk size", justify="right")
    table.add_column("train", justify="right")
    table.add_column("validation", justify="right")
    table.add_column("tokens", justify="right")
    table.add_column("dropped", justify="right")
    table.add_column("path")
    for size, s in stats["chunk_sizes"].items():
        table.add_row(
            size, f"{s['chunks']['train']:,}", f"{s['chunks'].get('validation', 0):,}",
            f"{s['packed_tokens']:,}", f"{s['dropped_tokens']:,}", s["path"],
        )
    console.print(table)
    console.print(
        f"\n[bold green]Done[/bold green] in {stats['seconds']}s: "
        f"{stats['total_docs']:,} docs, {stats['total_tokens']:,} tokens. "
        f"Saved to [bold]{result.output_dir}[/bold]"
    )
