# Config keys

Every key can be set in a JSON config file (`-c`). Most also have a CLI flag. Precedence is **flags > config file > defaults**. See [Config files](../guide/config-files.md).

## `tokenizer train` (`TokenizerTrainingConfig`)

| Key | Flag | Default | Description |
|---|---|---|---|
| `model_type` | `--model-type` | `modernbert` | `modernbert`, `roberta`, `bert` or `bert-uncased` ([presets](../guide/tokenizers.md#model-types)) |
| `base_tokenizer` | `--base-tokenizer` | preset | tokenizer (Hub id or path) whose pipeline and special tokens are reused |
| `vocab_size` | `--vocab-size` | `50368` | target vocabulary size; use a multiple of 64 |
| `min_frequency` | `--min-frequency` | `2` | minimum pair frequency for a merge |
| `model_max_length` | `--model-max-length` | preset | max sequence length stored in the tokenizer |
| `new_special_tokens` | `--special-tokens` | `[]` | extra special tokens (comma-separated on the CLI) |
| `batch_size` | `--batch-size` | `1000` | documents per batch fed to the trainer |
| `dataset` | *see below* | | the [dataset section](#dataset-section) |
| `output_dir` | `-o`, `--output-dir` | `tokenizer` | where to save |
| `push_to_hub` | `--push-to-hub` | `false` | upload after training |
| `hub_repo_id` | `--hub-repo-id` | `null` | e.g. `user/my-tokenizer`; required with `push_to_hub` |
| `hub_private` | `--private` / `--public` | `false` | visibility of a new repo |

## `data prepare` (`DataPrepConfig`)

| Key | Flag | Default | Description |
|---|---|---|---|
| `tokenizer` | `--tokenizer` | `tokenizer` | trained tokenizer folder or Hub id |
| `chunk_sizes` | `--chunk-sizes` | `[512]` | tokens per example; one dataset per size (`"128,512"` is also accepted) |
| `add_special_tokens` | `--add-special-tokens` / `--no-add-special-tokens` | `true` | wrap each document in the tokenizer's special tokens |
| `validation_size` | `--validation-size` | `0.0` | fraction of chunks held out, in `[0, 1)` |
| `dataset` | *see below* | | the [dataset section](#dataset-section) |
| `batch_size` | `--batch-size` | `1000` | documents per tokenize/pack batch |
| `num_proc` | `--num-proc` | `null` | processes for tokenizing and packing |
| `output_dir` | `-o`, `--output-dir` | `data` | where to save |
| `cache_dir` | `--cache-dir` | `null` | scratch folder for intermediate Arrow files (system temp by default) |
| `push_to_hub` | `--push-to-hub` | `false` | upload; one Hub dataset repo with one config `chunk_<size>` per size |
| `hub_repo_id` | `--hub-repo-id` | `null` | e.g. `user/my-data`; required with `push_to_hub` |
| `hub_private` | `--private` / `--public` | `false` | visibility of a new repo |

## `model init` (`ModelInitConfig`)

| Key | Flag | Default | Description |
|---|---|---|---|
| `tokenizer` | `--tokenizer` | `tokenizer` | trained tokenizer folder or Hub id; sets the vocab size and special ids |
| `model_type` | `--model-type` | `modernbert` | `modernbert`, `roberta`, `bert` or `bert-uncased` |
| `model_size` | `--model-size` | `base` | `small`, `base` or `large` ([presets](../guide/model-init.md#architecture-and-size)); ignored with `base_config` |
| `base_config` | `--base-config` | `null` | start from this HF config (`config.json`, folder or Hub id) instead of a preset |
| `hidden_size` | `--hidden-size` | preset | |
| `num_hidden_layers` | `--num-hidden-layers`, `--num-layers` | preset | |
| `num_attention_heads` | `--num-attention-heads`, `--num-heads` | preset | must divide `hidden_size` |
| `intermediate_size` | `--intermediate-size` | preset | feed-forward width |
| `max_position_embeddings` | `--max-position-embeddings`, `--max-length` | `8192` / `512` | longest sequence (ModernBERT / BERT, RoBERTa) |
| `config_overrides` | `--config-override KEY=VALUE` (repeatable) | `{}` | any other HF config key; replaced whole |
| `pad_vocab_to_multiple_of` | `--pad-vocab-to-multiple-of` | `64` | embedding rows are rounded up to a multiple of this |
| `seed` | `--seed` | `42` | initialization seed |
| `output_dir` | `-o`, `--output-dir` | `model` | where to save |
| `push_to_hub` | `--push-to-hub` | `false` | upload the folder |
| `hub_repo_id` | `--hub-repo-id` | `null` | e.g. `user/my-model-init`; required with `push_to_hub` |
| `hub_private` | `--private` / `--public` | `false` | visibility of a new repo |

## `train mlm` (`PretrainConfig`)

| Key | Flag | Default | Description |
|---|---|---|---|
| `model` | `--model` | `null` (required) | `model init` folder, previous `train mlm` output or checkpoint, or Hub id |
| `model_revision` | `--model-revision` | `null` | Hub branch, tag or commit |
| `tokenizer` | `--tokenizer` | `null` | default: the tokenizer saved with the model |
| `data` | `--data` | `null` (required) | a `data prepare` chunk folder (e.g. `data/chunk_512`) or Hub dataset id; its example length is the context length |
| `data_config_name` | `--data-config-name` | `null` | Hub dataset config, e.g. `chunk_512` |
| `train_split` | `--train-split` | `train` | |
| `eval_split` | `--eval-split` | `null` | default: `validation`, else `test`, else no evaluation |
| `max_eval_samples` | `--max-eval-samples` | `null` | cap on evaluation chunks |
| `mlm_probability` | `--mlm-probability` | `null` | default: `0.3` (ModernBERT), `0.15` (BERT, RoBERTa) |
| `global_rope_theta` | `--global-rope-theta` | `null` | ModernBERT only: RoPE base of global-attention layers; default unchanged |
| `attn_implementation` | `--attn-implementation` | `null` | default: `flash_attention_2` for ModernBERT on GPU with flash-attn and bf16, else `sdpa` |
| `num_train_epochs` | `--epochs`, `--num-train-epochs` | `1` | |
| `max_steps` | `--max-steps` | `null` | total optimizer steps; overrides epochs |
| `per_device_train_batch_size` | `--batch-size` | `32` | |
| `per_device_eval_batch_size` | `--eval-batch-size` | `null` | default: the train batch size |
| `gradient_accumulation_steps` | `--gradient-accumulation-steps` | `1` | |
| `learning_rate` | `--lr`, `--learning-rate` | `5e-4` | peak learning rate |
| `lr_scheduler_type` | `--lr-scheduler-type` | `linear` | |
| `warmup_steps` | `--warmup-steps` | `null` | default: `warmup_ratio` of the total steps |
| `warmup_ratio` | `--warmup-ratio` | `0.05` | used when `warmup_steps` is null |
| `weight_decay` | `--weight-decay` | `0.01` | |
| `max_grad_norm` | `--max-grad-norm` | `1.0` | gradient clipping |
| `bf16` | `--bf16` / `--no-bf16` | `null` | default: on if the GPU supports it |
| `tf32` | `--tf32` / `--no-tf32` | `null` | default: on for Ampere or newer GPUs |
| `torch_compile` | `--torch-compile` | `false` | |
| `dataloader_num_workers` | `--dataloader-num-workers` | `0` | |
| `evals_per_epoch` | `--evals-per-epoch` | `4` | evaluate and checkpoint this many times per epoch |
| `eval_steps` | `--eval-steps` | `null` | fixed evaluation interval |
| `save_steps` | `--save-steps` | `null` | fixed checkpoint interval |
| `logging_steps` | `--logging-steps` | `100` | |
| `save_total_limit` | `--save-total-limit` | `3` | checkpoints kept; `null` keeps all |
| `report_to` | `--report-to` | `["none"]` | e.g. `wandb,tensorboard` |
| `resume_from_checkpoint` | `--resume` / `--resume-from PATH` | `null` | `true` resumes from the latest checkpoint in `output_dir` |
| `seed` | `--seed` | `42` | |
| `training_args` | `--training-arg KEY=VALUE` (repeatable) | `{}` | any other `TrainingArguments` setting; replaced whole |
| `output_dir` | `-o`, `--output-dir` | `mlm` | where to save checkpoints and the final model |
| `push_to_hub` | `--push-to-hub` | `false` | push checkpoints as they are saved, and the final model |
| `hub_repo_id` | `--hub-repo-id` | `null` | e.g. `user/my-model`; required with `push_to_hub` |
| `hub_private` | `--private` / `--public` | `false` | visibility of a new repo |

## Dataset section

`tokenizer train` and `data prepare` share the `dataset` section (`DatasetConfig`):

| Key | Flag | Default | Description |
|---|---|---|---|
| `dataset.path` | `--dataset` | `roneneldan/TinyStories` | Hub dataset id (e.g. `HuggingFaceFW/fineweb-2`), or `text` / `json` / `parquet` / `csv` with `data_files` |
| `dataset.subsets` | `--subsets`, `--languages` | `null` | dataset configs (e.g. languages) to mix; `null` uses the dataset's default config; required for FineWeb-2 |
| `dataset.data_files` | `--data-files` (repeatable) | `null` | files or globs for builder datasets; replaced whole, not merged |
| `dataset.split` | `--split` | `train` | |
| `dataset.text_column` | `--text-column` | `text` | |
| `dataset.streaming` | `--streaming` / `--no-streaming` | `true` | stream instead of downloading |
| `dataset.max_docs_per_subset` | `--max-docs` | `null` | sample at most N documents per subset |
| `dataset.repeat` | `--repeat` | `{}` | explicit upsampling, e.g. `{"lug_Latn": 3}` (CLI: `lug_Latn=3`); replaced whole |
| `dataset.upsample_tiers` | `--upsample-tiers` | `[]` | `[[threshold, factor], ...]` (CLI: `50000:3,150000:2`) |
| `dataset.shuffle_buffer_size` | — | `10000` | streaming shuffle buffer, used when capping |
| `dataset.max_chars_per_doc` | `--max-chars-per-doc` | `null` | truncate long documents |
| `dataset.num_proc` | `--num-proc` (tokenizer) / `--download-num-proc` (data) | `null` | processes for non-streaming downloads |
| `dataset.seed` | `--seed` | `42` | shuffle seed |
