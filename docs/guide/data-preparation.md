# Preparing pretraining data

```bash
pretrainer data prepare [OPTIONS]
```

`data prepare` turns raw text into the fixed-length `input_ids` blocks that MLM pretraining consumes. It tokenizes the corpus **once** and packs it into one or more chunk sizes, so you get all your context lengths from a single pass.

## How packing works

```mermaid
flowchart LR
    D1["doc 1"] --> T1["[CLS] … [SEP]"]
    D2["doc 2"] --> T2["[CLS] … [SEP]"]
    D3["doc 3"] --> T3["[CLS] … [SEP]"]
    T1 & T2 & T3 --> S["one long token stream"]
    S --> C1["chunk 1<br/>(512 tokens)"]
    S --> C2["chunk 2<br/>(512 tokens)"]
    S --> X["tail < 512<br/>(dropped)"]
```

1. Each document is tokenized and wrapped in the tokenizer's special tokens: `[CLS] … [SEP]` for ModernBERT and BERT, `<s> … </s>` for RoBERTa. Turn this off with `--no-add-special-tokens`.
2. The token streams are concatenated and cut into blocks of exactly `chunk_size` tokens. A block can span document boundaries, and the special tokens mark where one document ends and the next begins.
3. There is **no padding and no attention mask**. Every token is real data.
4. Within each processing batch, the leftover tail (fewer than `chunk_size` tokens) is **dropped**. `data_stats.json` reports how many tokens were dropped. A larger `--batch-size` drops less.
5. Chunks are shuffled with the dataset seed, and a validation split is held out if you asked for one.

## Tokenizer

`--tokenizer` takes a local folder (default `./tokenizer`) or a Hub id:

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer you/my-tokenizer
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer answerdotai/ModernBERT-base
```

For [continued pretraining](pretraining.md#continued-pretraining-of-an-existing-model) of an existing model, pass that model's id, so the token ids match its vocabulary.

## Chunk sizes

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --chunk-sizes 128,512,1024
```

Each size is written to its own folder: `data/chunk_128`, `data/chunk_512`, `data/chunk_1024`. A common recipe is to pretrain mostly on short sequences (128 or 512), then continue on long ones (1024 to 8192). See [Short, then long context](pretraining.md#short-then-long-context). If a chunk size exceeds the tokenizer's `model_max_length`, pretrainer logs a warning, because your model must support that length.

## Validation split

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --validation-size 0.01     # hold out 1% of chunks
```

The split is made at the **chunk** level, separately for each chunk size. The default `0.0` writes only `train`.

!!! warning "Upsampling and validation"
    With [upsampling](datasets.md#upsampling-low-resource-languages), copies of the same document are packed into different chunks. One copy can end up in `train` and another in `validation`, which makes the validation loss look better than it is for upsampled languages.

## Performance

| Flag | What it controls |
|---|---|
| `--num-proc N` | processes for **tokenizing and packing** (default: one process) |
| `--download-num-proc N` | processes for **non-streaming downloads** (`--no-streaming` only) |
| `--batch-size N` | documents per tokenize/pack batch (default 1000) |
| `--cache-dir PATH` | scratch folder for intermediate Arrow files, deleted afterwards (default: system temp) |

!!! note "`--num-proc` differs between commands"
    In `data prepare`, `--num-proc` controls tokenization. In `tokenizer train`, `--num-proc` controls download processes. `data prepare` calls that one `--download-num-proc`.

!!! tip "Windows"
    Intermediate Arrow files have long names. If you hit path-length errors, use a short `--cache-dir`, such as `C:\tmp`.

The corpus is first written to a temporary Arrow dataset, so **make sure you have free disk space** of roughly the size of the raw text plus the tokenized data.

## Output

```text
data/
├── chunk_512/
│   ├── train/
│   └── validation/                # only with --validation-size
├── pretrainer_data_config.json    # resolved config; re-run with -c
└── data_stats.json                # per-subset docs/repeats, total tokens, chunks and dropped tokens per size
```

```python
from datasets import load_from_disk

ds = load_from_disk("data/chunk_512")
ds["train"].features   # {'input_ids': Sequence(Value('int32'))}
```

The summary table printed at the end shows the train and validation chunks, the packed and dropped tokens, and the output path for each size. See [Output files](../reference/outputs.md#data_statsjson) for the stats format.

## Examples

=== "TinyStories, several sizes"

    ```bash
    pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer \
        --chunk-sizes 128,512,1024 --validation-size 0.01 --num-proc 8
    ```

=== "Local JSONL"

    ```bash
    pretrainer data prepare --tokenizer ./tokenizer \
        --dataset json --data-files "data/*.jsonl" --text-column content \
        --chunk-sizes 512
    ```

=== "Push to the Hub"

    ```bash
    pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer --max-docs 100000 \
        --push-to-hub --hub-repo-id you/tinystories-pretraining-data
    ```

Every flag is listed in the [CLI reference](../reference/cli.md#pretrainer-data-prepare).

Next: [initialize a model](model-init.md) and [pretrain it](pretraining.md) on these chunks.
