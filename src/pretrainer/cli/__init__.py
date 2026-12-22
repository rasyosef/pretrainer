"""`pretrainer` command-line entry point."""

import atexit
import logging
import sys

import typer
from rich.console import Console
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


def _use_utf8_when_redirected() -> None:
    """Files and pipes default to a legacy code page on Windows, which can't encode e.g. BPE's "Ġ"."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")


def _silence_logging_at_exit() -> None:
    """Stop leftover background threads from logging while the interpreter shuts down.

    Streaming downloads can outlive the command, and Python aborts if a thread is writing to
    stdout/stderr at that point. The handler locks are kept on purpose: threads already waiting to
    log then stay blocked.
    """
    logging.disable(logging.CRITICAL)
    loggers = [logging.getLogger(), *logging.Logger.manager.loggerDict.values()]
    for handler in {h for lg in loggers for h in getattr(lg, "handlers", [])}:
        handler.acquire()


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show version and exit."
    ),
) -> None:
    _use_utf8_when_redirected()
    atexit.unregister(_silence_logging_at_exit)  # main() can run more than once (tests)
    atexit.register(_silence_logging_at_exit)
    # Logs go to stderr, so stdout only carries results (e.g. --print-config).
    # Third-party libraries log at WARNING (DEBUG with -v); our own package at INFO.
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=Console(stderr=True), show_path=False, rich_tracebacks=True)],
        force=True,
    )
    logging.getLogger("pretrainer").setLevel(logging.DEBUG if verbose else logging.INFO)
