"""`pretrainer` command-line entry point."""

import logging

import typer
from rich.logging import RichHandler

from .. import __version__
from .data import app as data_app
from .model import app as model_app
from .tokenizer import app as tokenizer_app
from .train import app as train_app

app = typer.Typer(
    name="pretrainer",
    help="pretrainer: pretrain ModernBERT, RoBERTa or BERT encoders from scratch.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
app.add_typer(tokenizer_app, name="tokenizer")
app.add_typer(data_app, name="data")
app.add_typer(model_app, name="model")
app.add_typer(train_app, name="train")


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show version and exit."
    ),
) -> None:
    # Third-party libraries log at WARNING (DEBUG with -v); our own package at INFO.
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(show_path=False, rich_tracebacks=True)],
        force=True,
    )
    logging.getLogger("pretrainer").setLevel(logging.DEBUG if verbose else logging.INFO)
