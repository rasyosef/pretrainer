"""Helpers and option types shared by CLI commands."""

from pathlib import Path
from typing import Annotated, Any, Optional

import typer

DATA = "Dataset"
OUT = "Output"


def _csv(value: Optional[str]) -> Optional[list[str]]:
    return None if value is None else [v.strip() for v in value.split(",") if v.strip()]


def _parse_repeat(value: str) -> dict[str, int]:
    out = {}
    for item in _csv(value) or []:
        name, sep, k = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected SUBSET=FACTOR, got {item!r}", param_hint="--repeat")
        out[name.strip()] = int(k)
    return out


def _parse_tiers(value: str) -> list[list[int]]:
    out = []
    for item in _csv(value) or []:
        threshold, sep, factor = item.partition(":")
        if not sep:
            raise typer.BadParameter(
                f"expected THRESHOLD:FACTOR, got {item!r}", param_hint="--upsample-tiers"
            )
        out.append([int(threshold.replace("_", "")), int(factor)])
    return out


def _parse_kv(items: Optional[list[str]], param_hint: str) -> Optional[dict[str, Any]]:
    """Parse repeated KEY=VALUE flags. Values are read as JSON (numbers, true, lists...), else strings."""
    import json

    if not items:
        return None
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise typer.BadParameter(f"expected KEY=VALUE, got {item!r}", param_hint=param_hint)
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def _drop_none(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


# Option types. Every flag defaults to None so an unset flag never overrides the JSON config.
ConfigOpt = Annotated[Optional[Path], typer.Option(
    "--config", "-c", exists=True, dir_okay=False, help="JSON config file. CLI flags override its values.",
)]
PrintConfigOpt = Annotated[bool, typer.Option(
    "--print-config", help="Print the resolved config as JSON and exit.",
)]

# Dataset
DatasetOpt = Annotated[Optional[str], typer.Option(
    help="HF dataset id, or text/json/parquet/csv with --data-files. Default: roneneldan/TinyStories.",
    rich_help_panel=DATA,
)]
SubsetsOpt = Annotated[Optional[str], typer.Option(
    "--subsets", "--languages", help="Comma-separated dataset configs, e.g. FineWeb-2 languages swh_Latn,amh_Ethi.",
    rich_help_panel=DATA,
)]
DataFilesOpt = Annotated[Optional[list[str]], typer.Option(
    help="Data file(s)/glob(s) for builder datasets. Repeatable.", rich_help_panel=DATA,
)]
SplitOpt = Annotated[Optional[str], typer.Option(help="Dataset split.", rich_help_panel=DATA)]
TextColumnOpt = Annotated[Optional[str], typer.Option(help="Column holding the text.", rich_help_panel=DATA)]
MaxDocsOpt = Annotated[Optional[int], typer.Option(
    help="Max documents per subset (randomly sampled).", rich_help_panel=DATA,
)]
RepeatOpt = Annotated[Optional[str], typer.Option(
    help="Upsample subsets: lug_Latn=3,gaz_Latn=2.", rich_help_panel=DATA,
)]
UpsampleTiersOpt = Annotated[Optional[str], typer.Option(
    help="Upsample by size: 50000:3,150000:2 (fewer than 50k docs -> 3x, ...).", rich_help_panel=DATA,
)]
MaxCharsOpt = Annotated[Optional[int], typer.Option(
    help="Truncate documents to this many characters.", rich_help_panel=DATA,
)]
StreamingOpt = Annotated[Optional[bool], typer.Option(
    "--streaming/--no-streaming", help="Stream data instead of downloading it.", rich_help_panel=DATA,
)]
DownloadProcOpt = Annotated[Optional[int], typer.Option(
    "--num-proc", help="Processes for non-streaming downloads.", rich_help_panel=DATA,
)]
SeedOpt = Annotated[Optional[int], typer.Option(help="Shuffle seed.", rich_help_panel=DATA)]

# Output
OutputDirOpt = Annotated[Optional[str], typer.Option("--output-dir", "-o", rich_help_panel=OUT)]
PushToHubOpt = Annotated[Optional[bool], typer.Option(
    "--push-to-hub/--no-push-to-hub", help="Upload the result to the HF Hub.", rich_help_panel=OUT,
)]
PrivateOpt = Annotated[Optional[bool], typer.Option(
    "--private/--public", help="Hub repo visibility.", rich_help_panel=OUT,
)]


def dataset_overrides(
    *, dataset, subsets, data_files, split, text_column, max_docs, repeat, upsample_tiers,
    max_chars_per_doc, streaming, num_proc, seed,
) -> dict[str, Any]:
    """The nested ``"dataset"`` overrides dict built from the shared dataset flags."""
    return _drop_none({
        "path": dataset,
        "subsets": _csv(subsets),
        "data_files": data_files or None,
        "split": split,
        "text_column": text_column,
        "max_docs_per_subset": max_docs,
        "repeat": _parse_repeat(repeat) if repeat is not None else None,
        "upsample_tiers": _parse_tiers(upsample_tiers) if upsample_tiers is not None else None,
        "max_chars_per_doc": max_chars_per_doc,
        "streaming": streaming,
        "num_proc": num_proc,
        "seed": seed,
    })


def subset_table(subsets: list[dict[str, Any]]):
    """Rich table of per-subset corpus stats (docs, repeat, chars)."""
    from rich.table import Table

    table = Table(title="Corpus", show_edge=False)
    table.add_column("subset")
    table.add_column("docs", justify="right")
    table.add_column("repeat", justify="right")
    table.add_column("chars", justify="right")
    for s in subsets:
        table.add_row(s["subset"], f"{s['docs']:,}", f"{s['repeat']}x", f"{s['chars']:,}")
    return table
