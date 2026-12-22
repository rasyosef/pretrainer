# Troubleshooting

!!! tip "First steps"
    - Add `-v` **before** the subcommand for debug logging: `pretrainer -v tokenizer train ...`
    - Add `--print-config` to see exactly what a command will run, without loading data.

### "fineweb-2 has one subset per language/script; pick at least one with --subsets"

You passed `--dataset HuggingFaceFW/fineweb-2`, which has no default config. Pass at least one language: `--subsets swh_Latn`. The codes are listed on the [dataset page](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2).

### "Unknown … key(s): 'x' (did you mean 'y'?)"

Your JSON config has a key that doesn't exist. pretrainer rejects unknown keys instead of silently ignoring them. Fix the spelling, or start from `--print-config`.

### "dataset.repeat refers to subsets not in dataset.subsets"

Every subset in `--repeat` must also be listed in `--subsets`.

### "Column 'text' not found …"

Your dataset stores its text under another column name. The error message lists the available columns. Pass `--text-column <name>`.

### "… has no fast (Rust) tokenizer"

`--base-tokenizer` must point to a tokenizer that ships a `tokenizer.json`. Pick another base, or convert the slow tokenizer first.

### "Could not load tokenizer …"

The `--tokenizer` given to `data prepare`, `model init` or `train mlm` is neither an existing local folder nor a Hub repo you can access. Check the path, or run `huggingface-cli login` for private repos. Without `--tokenizer`, `train mlm` loads the tokenizer saved in the `--model` folder.

### "Could not load model …"

The `--model` given to `train mlm` is neither a model folder nor a Hub repo you can access. Create one with `pretrainer model init`, check `--model-revision`, or run `huggingface-cli login` for private repos.

### "No full N-token chunk could be built …"

The corpus is smaller than one chunk. Use more data (raise `--max-docs`), a smaller `--chunk-sizes`, or a larger `--batch-size`.

### Warning: "vocab_size=… is not a multiple of 64"

The tokenizer still works. The warning is there because embedding sizes that are multiples of 64 run faster on GPUs. Choose a size such as 32768, 50368 or 65024.

### Warning: "bert-uncased lowercases text AND strips accents/diacritics"

Use `--model-type bert` (cased) if your languages use tone marks or other diacritics.

### Warning: "chunk size(s) … exceed the tokenizer's model_max_length"

The chunk sizes are longer than the maximum length stored in the tokenizer. That's fine if the model you will train supports that length. Otherwise, lower `--chunk-sizes` or retrain the tokenizer with a higher `--model-max-length`.

### "… is not a saved dataset. Point --data at a chunk folder …"

`train mlm --data` takes one chunk folder, such as `data/chunk_512`, not the `data/` folder that holds them all.

### "The data has N-token examples but this bert model supports at most M positions"

BERT and RoBERTa learn one embedding per position, so they cannot train on sequences longer than the `--max-length` they were initialized with. Re-run `model init` with a larger `--max-length`, or prepare shorter chunks. ModernBERT does not have this limit.

### "Unknown TrainingArguments key(s) in training_args …"

A `--training-arg` key, or a key in `training_args`, is not a `transformers.TrainingArguments` field. Check the spelling against the hint.

### "training_args keys with a dedicated setting …"

Use the dedicated flag or key, for example `--lr` instead of `--training-arg learning_rate=...`.

### Warning: "flash-attn is installed but bf16 is off; using sdpa attention instead"

Flash Attention 2 needs bf16 or fp16. Remove `--no-bf16`, or use a GPU that supports bf16.

### Out of GPU memory during training

Lower `--batch-size` and raise `--gradient-accumulation-steps` to keep the effective batch size the same. Longer phases (e.g. 512 or 4096 tokens) need a smaller per-device batch than 128-token phases.

### Windows: path too long / files in use

- Use a short `--cache-dir` (e.g. `C:\tmp`) for `data prepare`, or enable [long paths](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation).
- Keep output folders out of directories that sync, such as OneDrive, while a run is in progress. Sync clients can lock files.

### Running out of memory or disk

- Memory: lower `--batch-size`, set `--max-chars-per-doc`, or use fewer `--num-proc` processes.
- Disk: `data prepare` writes an intermediate copy of the corpus to `--cache-dir` (system temp by default). Point it at a drive with enough space.

### Streaming is slow or flaky

Streaming depends on your connection to the Hub. For repeated runs on the same data, use `--no-streaming` to download the data once into the Hugging Face cache, and add `--num-proc` (tokenizer) or `--download-num-proc` (data) to parallelize the download.

Still stuck? [Open an issue](https://github.com/rasyosef/pretrainer/issues).
