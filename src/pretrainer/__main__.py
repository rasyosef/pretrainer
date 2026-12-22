"""`python -m pretrainer` (also `torchrun -m pretrainer ...` for multi-GPU training)."""

from .cli import app

if __name__ == "__main__":
    app(prog_name="pretrainer")
