"""`pretrainer` command-line entry point."""

import atexit
import logging
import os
import sys

import typer
from rich.console import Console
from rich.logging import RichHandler
from typer.core import TyperGroup

from .. import __version__
from .data import app as data_app
from .model import app as model_app
from .tokenizer import app as tokenizer_app
from .train import app as train_app


class _RootGroup(TyperGroup):
    """Keeps wildcards such as ``--data-files "corpus/*.txt"`` intact on Windows.

    Typer expands them there, even when quoted, into one argument per file. ``~`` and environment
    variables are still expanded, because cmd and PowerShell don't do it for every argument.
    """

    def main(self, args=None, **kwargs):
        if args is None and os.name == "nt":
            args = [os.path.expandvars(os.path.expanduser(a)) for a in sys.argv[1:]]
        return super().main(args=args, **kwargs)


app = typer.Typer(
    cls=_RootGroup,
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
