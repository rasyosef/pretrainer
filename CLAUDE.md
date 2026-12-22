# CLAUDE.md

`pretrainer` is a Typer CLI for pretraining ModernBERT / RoBERTa / BERT encoders from scratch.

Pipeline status:
1. Tokenizer training (`pretrainer tokenizer train`): done
2. Packed, tokenized data at one or more context lengths (`pretrainer data prepare`): done
3. Model init from a size preset or custom HF config (`pretrainer model init`): done
4. MLM pretraining (`pretrainer train mlm`), one run per context length: done

## Commands

```bash
pip install -e ".[dev]"
pytest                    # all tests
pytest -m "not network"   # skip tests that download base tokenizers
```

## Layout (`src/pretrainer/`)

- `cli/__init__.py`: root Typer app, logging setup (`-v` for debug)
- `cli/_common.py`: shared CLI helpers (`_csv`, `_parse_repeat`, `_parse_tiers`, `_drop_none`), `Annotated` option types for the dataset/output flags, `dataset_overrides(...)`, `subset_table(...)`
- `cli/tokenizer.py`: `train` and `push` commands. Flags build a nested overrides dict, filtered by `_drop_none`, then `TokenizerTrainingConfig.update(overrides).resolved()`.
- `cli/data.py`: `prepare` command, same pattern with `DataPrepConfig`. The download `dataset.num_proc` is `--download-num-proc` here; `--num-proc` is for tokenize/pack.
- `cli/model.py`: `init` command (`ModelInitConfig`). `cli/train.py`: `mlm` command (`PretrainConfig`). `--config-override` / `--training-arg` are repeatable `KEY=VALUE` flags parsed by `_parse_kv` (JSON values).
- `__main__.py`: `python -m pretrainer` (and `torchrun -m pretrainer ...`)
- `config.py`: dataclass configs on `BaseConfig` (`from_dict`, `from_json_file`, `to_json_file`, `update`), plus `deep_merge`
- `presets.py`: `PRESETS`, the per-`model_type` `base_tokenizer` / `model_max_length` defaults; `ARCH_PRESETS`, the per-architecture model sizes (`small`/`base`/`large`), default max positions, default `mlm_probability` and whether positions are learned
- `data/corpus.py`: `Corpus`, which loads subsets (streamed by default), caps, shuffles, upsamples and collects per-subset stats
- `data/pack.py`: `prepare_data`, which materializes the `Corpus` with `Dataset.from_generator` into a temp cache, tokenizes once, then packs (`pack_ids`) and saves one `DatasetDict` per chunk size
- `tokenizer/train.py`: `train_tokenizer`, which reuses a base fast tokenizer's pipeline through `train_new_from_iterator`
- `model/init.py`: `build_model_config` / `init_model`: HF config from a size preset or `base_config`, then dims, then `config_overrides`; vocab padded to 64 and special ids from the tokenizer. Saves the model plus a tokenizer copy.
- `train/mlm.py`: `pretrain_mlm`: loads a chunk folder (`load_from_disk`) or Hub dataset, reads the context length from the first example, then runs `Trainer` with `DataCollatorForLanguageModeling`. `plan_steps` derives warmup/eval/save steps.
- `hub.py`: `push_folder_to_hub`

## Conventions

- Precedence is **CLI flags > JSON config > dataclass defaults**. `resolved()` fills `base_tokenizer` / `model_max_length` from the preset when they are null.
- Unknown config keys raise an error with a "did you mean" hint. Don't silently ignore keys.
- `repeat`, `data_files`, `config_overrides` and `training_args` are replaced whole, not deep-merged (`_ATOMIC_DICT_FIELDS`).
- Validation that needs no I/O goes in `__post_init__`. Validation that only matters when loading data goes in `check_ready()` (`DatasetConfig`, `PretrainConfig`).
- Keep heavy imports (`datasets`, `transformers`) inside functions so the CLI starts fast.
- A new option needs three things: a config field, a CLI flag that defaults to `None`, and an entry in the overrides dict in the command's `cli/*.py` (dataset flags: `cli/_common.py`). Then document it: add it to `docs/reference/config.md` and the relevant `docs/guide/*.md` page, and regenerate `docs/reference/cli.md` (see Docs).
- `_RootGroup` (`cli/__init__.py`) stops Typer expanding `*` in arguments on Windows, so `--data-files` patterns reach `datasets`. Test it through a subprocess: `CliRunner` passes args explicitly and skips that code.
- Upsampling: each subset is iterated once to count docs, then replayed. Explicit `repeat` wins over `upsample_tiers`, and the first matching tier applies.
- BPE tokenizers get `clean_up_tokenization_spaces = False`, because cleanup corrupts decoding.
- `vocab_size` should be a multiple of 64 (a warning is logged otherwise).
- The default dataset is `roneneldan/TinyStories` (`TINYSTORIES` in `config.py`): one config, `text` column, needs no flags. FineWeb-2 (`FINEWEB2`) is opt-in with `--dataset HuggingFaceFW/fineweb-2` and requires `--subsets` (`check_ready`). Doc and CLI-docstring examples always pass `--dataset` explicitly (`--dataset roneneldan/TinyStories`, never relying on the default); upsampling examples use FineWeb-2 because they need several subsets. TinyStories examples train 128 → 512; AfriModernBERT is the 512 → 4096 example.
- `bert-uncased` lowercases and strips diacritics (e.g. Yoruba tone marks). Prefer `bert` (cased) for multilingual data.
- `train mlm` has no context-length flag: it comes from the data (`chunk_<size>`). Context extension = run it again with `--model <previous output>` and longer chunks. ModernBERT's `max_position_embeddings` is raised when the chunks are longer (RoPE); BERT/RoBERTa (learned positions) error instead.
- Continued pretraining: `train mlm --model <Hub id>` works for any model `AutoModelForMaskedLM` loads (not decoders), with data packed by that model's own tokenizer. Docs say "any Hugging Face masked-language model", not "any model".
- ModernBERT (transformers 5): `global_attn_every_n_layers` is only an init kwarg. `layer_types` is the stored field, so `model init` rebuilds it. RoPE theta lives in `rope_parameters["full_attention"]["rope_theta"]` (`set_global_rope_theta` also handles the legacy attribute). `model init` turns on `sparse_prediction`.
- RoBERTa position ids start at `pad_token_id + 1`, so `model init` stores `max_length + pad_token_id + 1` positions.
- Warmup is converted to steps by pretrainer (`warmup_ratio` is gone from `TrainingArguments`). `training_args` must not set keys that have a dedicated field (`TRAINING_ARG_FIELDS`) or that pretrainer sets itself.

## Tokenizer output directory

| file | what |
|---|---|
| `tokenizer.json`, `tokenizer_config.json`, ... | loadable with `AutoTokenizer.from_pretrained(dir)` |
| `pretrainer_tokenizer_config.json` | the fully resolved config; can be re-run with `-c` |
| `training_stats.json` | docs/repeats per subset, final vocab size, special-token ids, sample tokenization |

## Config keys (`TokenizerTrainingConfig`)

| key | default | description |
|---|---|---|
| `model_type` | `modernbert` | `modernbert` (BPE, 8192), `roberta` (BPE, 512), `bert` (WordPiece cased, 512), `bert-uncased` |
| `base_tokenizer` | preset | tokenizer whose pipeline/specials are reused |
| `vocab_size` | `50368` | target vocab size |
| `min_frequency` | `2` | minimum pair frequency for a merge |
| `model_max_length` | preset | max length stored in the tokenizer |
| `new_special_tokens` | `[]` | extra special tokens |
| `batch_size` | `1000` | docs per batch fed to the trainer |
| `output_dir` | `tokenizer` | where to save |
| `push_to_hub` / `hub_repo_id` / `hub_private` | `false` / `null` / `false` | upload after training |
| `dataset.path` | `roneneldan/TinyStories` | HF dataset id (e.g. `HuggingFaceFW/fineweb-2`), or `text`/`json`/`parquet`/`csv` with `data_files` |
| `dataset.subsets` | `null` | dataset configs (languages) to mix; `null` = the default config; required for fineweb-2 |
| `dataset.data_files` | `null` | files for builder datasets |
| `dataset.split` / `dataset.text_column` | `train` / `text` | |
| `dataset.streaming` | `true` | stream instead of downloading |
| `dataset.max_docs_per_subset` | `null` | sample at most N docs per subset |
| `dataset.repeat` | `{}` | explicit upsampling, e.g. `{"lug_Latn": 3}` |
| `dataset.upsample_tiers` | `[]` | `[[threshold, factor], ...]`: fewer than `threshold` docs → repeat `factor`x |
| `dataset.shuffle_buffer_size` | `10000` | streaming shuffle buffer (used when capping) |
| `dataset.max_chars_per_doc` | `null` | truncate long docs |
| `dataset.num_proc` | `null` | processes for non-streaming downloads |
| `dataset.seed` | `42` | shuffle seed |

`examples/afrimodernbert_tokenizer.json` reproduces the AfriModernBERT tokenizer.

## Data preparation (`DataPrepConfig`)

Packing: each doc is tokenized with the tokenizer's specials (`[CLS] … [SEP]` / `<s> … </s>`), docs are concatenated and cut into exact `chunk_size` blocks. No padding and no attention mask; the tail of each `map` batch (< `chunk_size` tokens) is dropped. Chunks are shuffled with `dataset.seed`, and validation is held out at the chunk level (with upsampling, repeated docs can land in both splits).

| key | default | description |
|---|---|---|
| `tokenizer` | `tokenizer` | trained tokenizer folder or Hub id |
| `chunk_sizes` | `[512]` | tokens per example; one dataset per size (`"128,512"` also accepted) |
| `add_special_tokens` | `true` | wrap each doc in the tokenizer's specials |
| `validation_size` | `0.0` | fraction of chunks held out, in `[0, 1)` |
| `dataset` | `DatasetConfig()` | same keys as the tokenizer config |
| `batch_size` | `1000` | docs per tokenize/pack batch |
| `num_proc` | `null` | processes for tokenize/pack |
| `output_dir` | `data` | |
| `cache_dir` | `null` | scratch dir for intermediate Arrow files (system temp by default; keep it short on Windows) |
| `push_to_hub` / `hub_repo_id` / `hub_private` | `false` / `null` / `false` | one Hub dataset repo, one config `chunk_<size>` per size |

Output directory:

| path | what |
|---|---|
| `chunk_<size>/` | `DatasetDict` (`train`, optionally `validation`) with an `input_ids` column (int32); `load_from_disk` |
| `pretrainer_data_config.json` | the resolved config; can be re-run with `-c` |
| `data_stats.json` | per-subset docs/repeats, total tokens, chunks and dropped tokens per size |

## Model init (`ModelInitConfig`)

| key | default | description |
|---|---|---|
| `tokenizer` | `tokenizer` | sets the vocab size (padded) and special ids |
| `model_type` | `modernbert` | `modernbert`, `roberta`, `bert`, `bert-uncased` |
| `model_size` | `base` | `small` / `base` / `large` preset; ignored with `base_config` |
| `base_config` | `null` | HF config path/folder/Hub id to start from |
| `hidden_size` / `num_hidden_layers` / `num_attention_heads` / `intermediate_size` | `null` | override the preset |
| `max_position_embeddings` | `null` | 8192 (modernbert) / 512 (bert, roberta) |
| `config_overrides` | `{}` | any HF config key; atomic |
| `pad_vocab_to_multiple_of` | `64` | |
| `seed` / `output_dir` | `42` / `model` | |
| `push_to_hub` / `hub_repo_id` / `hub_private` | `false` / `null` / `false` | |

Output: the model + tokenizer copy, `pretrainer_model_config.json` and `model_stats.json` (params, shape, vocab, special ids).

## MLM pretraining (`PretrainConfig`)

| key | default | description |
|---|---|---|
| `model` / `model_revision` / `tokenizer` | `null` | model folder/checkpoint/Hub id (required); tokenizer defaults to the model's |
| `data` / `data_config_name` | `null` | chunk folder or Hub dataset (required) + Hub config (`chunk_4096`) |
| `train_split` / `eval_split` / `max_eval_samples` | `train` / auto / `null` | eval auto: `validation`, then `test`, else none |
| `mlm_probability` | `null` | 0.3 modernbert, 0.15 bert/roberta |
| `global_rope_theta` | `null` | ModernBERT only |
| `attn_implementation` | `null` | auto: FA2 for ModernBERT on GPU with flash-attn + bf16, else sdpa |
| `num_train_epochs` / `max_steps` | `1` / `null` | |
| `per_device_train_batch_size` / `per_device_eval_batch_size` / `gradient_accumulation_steps` | `32` / `null` / `1` | |
| `learning_rate` / `lr_scheduler_type` / `warmup_steps` / `warmup_ratio` | `5e-4` / `linear` / `null` / `0.05` | |
| `weight_decay` / `max_grad_norm` | `0.01` / `1.0` | |
| `bf16` / `tf32` / `torch_compile` / `dataloader_num_workers` | auto / auto / `false` / `0` | |
| `evals_per_epoch` / `eval_steps` / `save_steps` / `logging_steps` / `save_total_limit` | `4` / `null` / `null` / `100` / `3` | |
| `report_to` / `resume_from_checkpoint` / `seed` | `["none"]` / `null` / `42` | |
| `training_args` | `{}` | extra `TrainingArguments` kwargs; atomic |
| `output_dir` / `push_to_hub` / `hub_repo_id` / `hub_private` | `mlm` / ... | |

Output: the final model + tokenizer, `checkpoint-*`, `pretrainer_train_config.json` and `train_stats.json` (context length, steps, tokens seen, losses, perplexity).

`examples/afrimodernbert_{tokenizer,data,model,mlm_512,mlm_4096}.json` reproduce AfriModernBERT-small from the notebooks (FineWeb-2, set explicitly). The data config uses the notebook's explicit `repeat` factors; pretrainer has no spam filter and holds out chunks rather than using FineWeb-2's `test` split. `examples/tinystories_{tokenizer,data,model,mlm_128,mlm_512}.json` are the default-dataset example set.

## Docs

Pages: `docs/afrimodernbert.md` (top-level "Reproducing AfriModernBERT", the full FineWeb-2 recipe) and `docs/examples/tinystories.md` (the example configs end to end).

MkDocs Material site in `docs/` (config: `mkdocs.yml`), deployed to https://rasyosef.github.io/pretrainer/ by `.github/workflows/docs.yml` on pushes to `main` (GitHub Pages source: GitHub Actions).

```bash
pip install -e ".[docs]"
mkdocs serve                  # live preview at http://127.0.0.1:8000
typer pretrainer.cli utils docs --name pretrainer --title "CLI reference" --output docs/reference/cli.md
mkdocs build --strict         # what CI runs; broken links fail the build
```

`docs/reference/cli.md` is generated (CI regenerates it before building); don't edit it by hand.

## Testing

- `tests/conftest.py` has a `jsonl_corpus` fixture (tiny local JSONL subsets) and a `local_tokenizer` fixture (offline word-level tokenizer with `[CLS] $A [SEP]`), so no network is needed.
- Mark tests that need internet with `@pytest.mark.network`.
- Model/training tests use tiny models (hidden 32, 2-4 layers) on CPU with `--no-bf16 --max-steps N`. Rich wraps long error lines, so compare CLI output with whitespace collapsed (`_text(result)` in `tests/test_train.py`).
