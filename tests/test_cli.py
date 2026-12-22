"""Process-level behaviour of the CLI: output encoding, log stream and clean exit."""

import json
import os
import subprocess
import sys

import pytest

NOISY_EXIT = '''
import atexit, time
atexit.register(time.sleep, 0.3)  # runs after logging.shutdown, like a slow library teardown
import logging, threading
from pretrainer.cli import app
from pretrainer.config import TokenizerTrainingConfig

def spam():
    while True:
        logging.getLogger("noisy").warning("retrying " * 20)

to_json = TokenizerTrainingConfig.to_json_string

def to_json_with_leftover_threads(self):
    for _ in range(4):
        threading.Thread(target=spam, daemon=True).start()
    time.sleep(0.2)
    return to_json(self)

TokenizerTrainingConfig.to_json_string = to_json_with_leftover_threads
app(["tokenizer", "train", "--print-config"], prog_name="pretrainer")
'''


def _run(*args, **env):
    return subprocess.run(
        [sys.executable, *args], capture_output=True, timeout=120, env={**os.environ, **env},
    )


def test_redirected_output_is_utf8():
    result = _run(
        "-m", "pretrainer", "tokenizer", "train", "--special-tokens", "Ġx", "--print-config",
        PYTHONIOENCODING="cp1252",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.decode("utf-8"))["new_special_tokens"] == ["Ġx"]


def test_data_files_glob_is_not_expanded(tmp_path):
    """On Windows, Typer would turn a quoted pattern into one argument per matching file."""
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("hello\n", encoding="utf-8")
    pattern = str(tmp_path / "*.txt")
    result = _run(
        "-m", "pretrainer", "tokenizer", "train", "--dataset", "text", "--data-files", pattern,
        "--print-config",
    )
    assert result.returncode == 0, result.stderr
    assert pattern in json.dumps(json.loads(result.stdout)["dataset"]["data_files"]).replace("\\\\", "\\")


@pytest.mark.skipif(os.name != "nt", reason="other shells expand ~ themselves")
def test_home_dir_is_expanded_on_windows():
    result = _run("-m", "pretrainer", "tokenizer", "train", "-o", "~/out", "--print-config")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["output_dir"] == os.path.expanduser("~/out")


def test_exit_with_threads_still_logging():
    """Leftover download threads must not crash the interpreter; their logs go to stderr."""
    result = _run("-c", NOISY_EXIT)
    assert result.returncode == 0, result.stderr[-2000:]
    assert b"retrying" in result.stderr
    assert json.loads(result.stdout)["model_type"] == "modernbert"
