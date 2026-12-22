# Config files

Every option can be set with a flag or in a JSON config file. Config files make runs reproducible and long commands easier to manage.

## Get a template

`--print-config` prints the fully resolved config and exits without loading anything:

```bash
pretrainer tokenizer train --print-config > tokenizer.json
pretrainer data prepare --print-config > data.json
```

Combine it with other flags to see what they resolve to:

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories --model-type roberta --vocab-size 16384 --print-config
```

## Use a config

```bash
pretrainer tokenizer train -c tokenizer.json
pretrainer tokenizer train -c tokenizer.json --vocab-size 32768    # flags override the file
```

## Precedence

**CLI flags > JSON config > built-in defaults.**

Flags you don't pass never override the file. A config only needs the keys you want to change:

```json
{
  "vocab_size": 8192,
  "dataset": {
    "max_docs_per_subset": 200000,
    "max_chars_per_doc": 4000
  }
}
```

Nested sections such as `dataset` are **merged** key by key, so `--max-docs 1000` keeps the `max_chars_per_doc` from your file. Some fields are replaced **whole** instead of merged: `dataset.repeat`, `dataset.data_files`, `config_overrides` (`model init`) and `training_args` (`train mlm`). A `--repeat` flag replaces the file's entire `repeat` mapping.

## Preset fields

For tokenizers, `base_tokenizer` and `model_max_length` default to `null`, which means "use the [`model_type` preset](tokenizers.md#model-types)". `--print-config` shows the resolved values. The `pretrainer_tokenizer_config.json` saved with a trained tokenizer also contains the resolved values, so it replays the exact run.

## Saved configs

Every run saves its resolved config next to the output:

| Command | Saved as |
|---|---|
| `tokenizer train` | `<output_dir>/pretrainer_tokenizer_config.json` |
| `data prepare` | `<output_dir>/pretrainer_data_config.json` |
| `model init` | `<output_dir>/pretrainer_model_config.json` |
| `train mlm` | `<output_dir>/pretrainer_train_config.json` |

Pass the saved file to `-c` to re-run, or edit it to start a new experiment.

## Validation

Configs are checked strictly. A typo is an error, not a silently ignored key:

```text
Invalid value: Unknown TokenizerTrainingConfig key(s): 'vocab_szie' (did you mean 'vocab_size'?)
```

Values are also checked before any data is loaded. For example: a positive `vocab_size`, `validation_size` in `[0, 1)`, `--repeat` factors of at least 1, and `hub_repo_id` set whenever `push_to_hub` is on.

All keys are listed in the [config reference](../reference/config.md).
