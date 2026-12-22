# Output files

## Tokenizer folder

Written by `pretrainer tokenizer train` to `output_dir` (default `tokenizer/`).

| File | What it is |
|---|---|
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, … | the tokenizer; load it with `AutoTokenizer.from_pretrained(dir)` |
| `pretrainer_tokenizer_config.json` | the fully resolved config; re-run it with `-c` |
| `training_stats.json` | statistics about the training run (see below) |

### `training_stats.json`

```json
{
  "tokenizer_model": "BPE",
  "vocab_size": 7798,
  "vocab_size_padded_to_64": 7808,
  "special_tokens": {
    "cls_token": {"token": "[CLS]", "id": 3},
    "sep_token": {"token": "[SEP]", "id": 4},
    "...": "..."
  },
  "model_max_length": 8192,
  "total_docs": 2000,
  "subsets": [
    {"subset": "roneneldan/TinyStories", "docs": 2000, "repeat": 1, "chars": 1747185}
  ],
  "training_seconds": 182.7,
  "sample": {"text": "One hot day, Robert and his dad …", "tokens": ["One", "Ġhot", "Ġday", ",", "…"]}
}
```

This comes from a small run: `--vocab-size 8192 --max-docs 2000` on TinyStories. The vocabulary is smaller than requested because 2,000 stories are too few to learn 8,192 tokens. See [Vocabulary size](../guide/tokenizers.md#vocabulary-size).

| Field | Meaning |
|---|---|
| `tokenizer_model` | backend algorithm: `BPE` or `WordPiece` |
| `vocab_size` | final vocabulary size, including special tokens |
| `vocab_size_padded_to_64` | the size rounded up to a multiple of 64, which is the embedding size to use |
| `special_tokens` | each special token and its id |
| `total_docs` | documents seen, counting repeats |
| `subsets[]` | for each subset: unique `docs`, `repeat` factor, and `chars` (including repeats); a dataset read without `subsets` is listed under its path |
| `sample` | the first 300 characters of the corpus and their first 64 tokens |

## Data folder

Written by `pretrainer data prepare` to `output_dir` (default `data/`).

| Path | What it is |
|---|---|
| `chunk_<size>/` | a `DatasetDict` (`train`, plus `validation` if requested) with one column, `input_ids` (int32, length `size`); load it with `datasets.load_from_disk` |
| `pretrainer_data_config.json` | the resolved config; re-run it with `-c` |
| `data_stats.json` | statistics about the run (see below) |

### `data_stats.json`

```json
{
  "tokenizer": "./tokenizer",
  "vocab_size": 7798,
  "add_special_tokens": true,
  "total_docs": 2000,
  "total_tokens": 427724,
  "subsets": [
    {"subset": "roneneldan/TinyStories", "docs": 2000, "repeat": 1, "chars": 1747185}
  ],
  "chunk_sizes": {
    "128": {
      "chunks": {"train": 3308, "validation": 33},
      "packed_tokens": 427648,
      "dropped_tokens": 76,
      "path": "data/chunk_128"
    },
    "512": {
      "chunks": {"train": 826, "validation": 8},
      "packed_tokens": 427008,
      "dropped_tokens": 716,
      "path": "data/chunk_512"
    }
  },
  "seconds": 136.8
}
```

This comes from the same 2,000 stories, prepared with `--chunk-sizes 128,512 --validation-size 0.01`.

| Field | Meaning |
|---|---|
| `total_tokens` | tokens after tokenization, including special tokens, before packing |
| `chunk_sizes.<size>.chunks` | number of examples in each split |
| `chunk_sizes.<size>.packed_tokens` | tokens kept: total chunks × size |
| `chunk_sizes.<size>.dropped_tokens` | tokens lost to the tail of each batch |

## Model folder

Written by `pretrainer model init` to `output_dir` (default `model/`).

| File | What it is |
|---|---|
| `config.json`, `model.safetensors` | the randomly initialized model; load it with `AutoModelForMaskedLM.from_pretrained(dir)` |
| `tokenizer.json`, `tokenizer_config.json`, … | a copy of the tokenizer, so `train mlm --model <dir>` needs nothing else |
| `pretrainer_model_config.json` | the resolved config; re-run it with `-c` |
| `model_stats.json` | parameter counts, shape, vocab size and special-token ids |

### `model_stats.json`

```json
{
  "model_type": "modernbert",
  "parameters": 33837440,
  "embedding_parameters": 2998272,
  "non_embedding_parameters": 30839168,
  "vocab_size": 7808,
  "tokenizer_vocab_size": 7798,
  "hidden_size": 384,
  "num_hidden_layers": 16,
  "num_attention_heads": 6,
  "intermediate_size": 1152,
  "max_length": 512,
  "special_token_ids": {"pad_token_id": 5, "cls_token_id": 3, "sep_token_id": 4, "bos_token_id": 3, "eos_token_id": 4},
  "layer_types": ["full_attention", "sliding_attention", "..."]
}
```

This is a ModernBERT `small` with `--max-length 512`, built for the tokenizer above. `vocab_size` is the embedding size, padded to a multiple of 64. `max_length` is the longest input the model accepts. For RoBERTa this is `max_position_embeddings` minus the reserved position rows.

## Training folder

Written by `pretrainer train mlm` to `output_dir` (default `mlm/`).

| Path | What it is |
|---|---|
| `config.json`, `model.safetensors`, tokenizer files | the final model, ready to pass to another `train mlm --model` or `AutoModelForMaskedLM.from_pretrained` |
| `checkpoint-<step>/` | Trainer checkpoints (model, optimizer, scheduler state); the last `save_total_limit` are kept |
| `pretrainer_train_config.json` | the resolved config; re-run it with `-c` |
| `train_stats.json` | statistics about the run (see below) |

### `train_stats.json`

```json
{
  "model": "out/tinystories-small-init",
  "model_type": "modernbert",
  "parameters": 34034560,
  "data": "out/tinystories-data/chunk_128",
  "context_length": 128,
  "max_position_embeddings": 512,
  "global_rope_theta": 160000.0,
  "mlm_probability": 0.3,
  "attn_implementation": "flash_attention_2",
  "train_examples": 3712000,
  "eval_examples": 37500,
  "eval_split": "validation",
  "steps": 14500,
  "effective_batch_size": 256,
  "warmup_steps": 725,
  "tokens_seen": 475136000,
  "train_loss": 1.92,
  "eval_loss": 1.61,
  "perplexity": 5.0,
  "seconds": 5400.0
}
```

| Field | Meaning |
|---|---|
| `context_length` | tokens per training example, read from the data |
| `tokens_seen` | steps × effective batch size × context length |
| `eval_loss`, `perplexity` | final evaluation; `null` without an eval split |

The numbers above are illustrative (a TinyStories 128-token phase).
