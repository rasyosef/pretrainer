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
  "vocab_size": 8192,
  "vocab_size_padded_to_64": 8192,
  "special_tokens": {
    "cls_token": {"token": "[CLS]", "id": 1},
    "sep_token": {"token": "[SEP]", "id": 2},
    "...": "..."
  },
  "model_max_length": 8192,
  "total_docs": 100000,
  "subsets": [
    {"subset": "roneneldan/TinyStories", "docs": 100000, "repeat": 1, "chars": 88123456}
  ],
  "training_seconds": 312.4,
  "sample": {"text": "…", "tokens": ["…"]}
}
```

The ids and numbers above are illustrative.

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
  "vocab_size": 8192,
  "add_special_tokens": true,
  "total_docs": 100000,
  "total_tokens": 145678901,
  "subsets": [
    {"subset": "roneneldan/TinyStories", "docs": 100000, "repeat": 1, "chars": 88123456}
  ],
  "chunk_sizes": {
    "512": {
      "chunks": {"train": 281682, "validation": 2845},
      "packed_tokens": 145678848,
      "dropped_tokens": 53,
      "path": "data/chunk_512"
    }
  },
  "seconds": 845.2
}
```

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
  "parameters": 34027360,
  "embedding_parameters": 3145728,
  "non_embedding_parameters": 30881632,
  "vocab_size": 8192,
  "tokenizer_vocab_size": 8192,
  "hidden_size": 384,
  "num_hidden_layers": 16,
  "num_attention_heads": 6,
  "intermediate_size": 1152,
  "max_length": 512,
  "special_token_ids": {"pad_token_id": 5, "cls_token_id": 3, "sep_token_id": 4, "bos_token_id": 3, "eos_token_id": 4},
  "layer_types": ["full_attention", "sliding_attention", "..."]
}
```

The numbers above are illustrative. `vocab_size` is the embedding size, padded to a multiple of 64. `max_length` is the longest input the model accepts. For RoBERTa this is `max_position_embeddings` minus the reserved position rows.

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
  "parameters": 34027360,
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
