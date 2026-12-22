# Installation

pretrainer needs **Python 3.10 or newer**.

## Install from GitHub

```bash
pip install git+https://github.com/rasyosef/pretrainer.git
```

Check that it works:

```bash
pretrainer --version
pretrainer --help
```

!!! tip "Use a virtual environment"
    pretrainer depends on `torch`, `datasets`, `transformers`, `accelerate` and `tokenizers`. Installing it into its own environment keeps it from conflicting with other projects:

    === "Linux / macOS"

        ```bash
        python -m venv .venv
        source .venv/bin/activate
        pip install git+https://github.com/rasyosef/pretrainer.git
        ```

    === "Windows (PowerShell)"

        ```powershell
        python -m venv .venv
        .venv\Scripts\Activate.ps1
        pip install git+https://github.com/rasyosef/pretrainer.git
        ```

## GPU training

`pip` installs the default PyTorch build for your platform. For a specific CUDA version, install PyTorch first by following [pytorch.org](https://pytorch.org/get-started/locally/), then install pretrainer.

For ModernBERT, [Flash Attention 2](https://github.com/Dao-AILab/flash-attention) speeds up training and is used automatically when it is installed:

```bash
pip install flash-attn --no-build-isolation
```

## Install for development

Clone the repository and install it in editable mode with the test dependencies:

```bash
git clone https://github.com/rasyosef/pretrainer.git
cd pretrainer
pip install -e ".[dev]"
pytest -m "not network"     # fast, offline tests
pytest                      # all tests (downloads base tokenizers)
```

To work on this documentation, install the `docs` extra and start the live preview:

```bash
pip install -e ".[docs]"
mkdocs serve                # http://127.0.0.1:8000
```

## Log in to the Hugging Face Hub (optional)

You only need to log in to **push** tokenizers, datasets or models, or to read **private or gated** repos. Public datasets such as TinyStories (the default) and FineWeb-2 stream without logging in.

```bash
hf auth login
```

On older `huggingface_hub` versions without the `hf` command, use `huggingface-cli login`.

You can also set the `HF_TOKEN` environment variable instead.

## Shell completion (optional)

```bash
pretrainer --install-completion
```

Next: the [Quickstart](quickstart.md).
