# Hugging Face Hub

Log in once with `hf auth login`, or set `HF_TOKEN`. Repos are created if they don't exist yet.

## Tokenizers

Push a tokenizer you already trained:

```bash
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer --private
```

Or push it as part of training:

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 8192 --max-docs 100000 \
    --push-to-hub --hub-repo-id your-name/my-tokenizer --private
```

The whole output folder is uploaded, including `pretrainer_tokenizer_config.json` and `training_stats.json`, so anyone can see how the tokenizer was made. Load it with:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("your-name/my-tokenizer")
```

Hub tokenizers can also be used directly as input to `data prepare`:

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer your-name/my-tokenizer
```

## Datasets

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer \
    --chunk-sizes 128,512 --validation-size 0.01 \
    --push-to-hub --hub-repo-id your-name/my-data
```

All chunk sizes go into **one** dataset repo, with **one config per size**: `chunk_128`, `chunk_512`, and so on. Load them with:

```python
from datasets import load_dataset
ds = load_dataset("your-name/my-data", "chunk_512")
```

!!! note
    Pushing happens at the end of `data prepare`, after everything is saved locally. There is no separate `data push` command yet. To upload a folder you already prepared, use `datasets` directly:

    ```python
    from datasets import load_from_disk
    load_from_disk("data/chunk_512").push_to_hub("your-name/my-data", config_name="chunk_512")
    ```

## Models

```bash
pretrainer model init --tokenizer ./tokenizer --model-size small --push-to-hub --hub-repo-id your-name/my-model-init
pretrainer train mlm --model model --data data/chunk_512 --push-to-hub --hub-repo-id your-name/my-model
```

`model init` uploads the initialized folder. `train mlm` pushes each checkpoint as it is saved and the final model at the end. To upload a model you already trained, without its checkpoints:

```bash
hf upload your-name/my-model mlm-512 . --exclude "checkpoint-*"
```

Train from a Hub model, or from Hub data pushed by `data prepare`:

```bash
pretrainer train mlm --model your-name/my-model --model-revision <commit> \
    --data your-name/my-data --data-config-name chunk_512 -o mlm-512
```

## Visibility

`--private` / `--public` sets the visibility of a new repo. The default is public.
