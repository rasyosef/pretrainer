# CLI reference

pretrainer: pretrain ModernBERT, RoBERTa or BERT encoders from scratch.

**Usage**:

```console
$ pretrainer [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `-v, --verbose`: Debug logging.
* `--version`: Show version and exit.
* `--install-completion`: Install completion for the current shell.
* `--show-completion`: Show completion for the current shell, to copy it or customize the installation.
* `--help`: Show this message and exit.

**Commands**:

* `tokenizer`: Train and publish tokenizers.
* `data`: Tokenize and pack pretraining data.
* `model`: Create models.
* `train`: Pretrain models.

## `pretrainer tokenizer`

Train and publish tokenizers.

**Usage**:

```console
$ pretrainer tokenizer [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `train`: Train a new tokenizer on a (streamed)...
* `push`: Upload a trained tokenizer folder to the...

### `pretrainer tokenizer train`

Train a new tokenizer on a (streamed) dataset, TinyStories by default.

Example: pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 8192 --max-docs 100000

**Usage**:

```console
$ pretrainer tokenizer train [OPTIONS]
```

**Options**:

* `-c, --config <file>`: JSON config file. CLI flags override its values.
* `--model-type <str>`: Architecture preset: modernbert | roberta | bert | bert-uncased.
* `--base-tokenizer <str>`: Tokenizer (HF id or path) whose pipeline/specials to reuse. Default: from preset.
* `--vocab-size <int>`: Target vocabulary size.
* `--min-frequency <int>`: Minimum pair frequency for a merge.
* `--model-max-length <int>`: Max sequence length stored in the tokenizer. Default: from preset.
* `--special-tokens <str>`: Comma-separated extra special tokens to add.
* `--batch-size <int>`: Documents per batch fed to the trainer.
* `--dataset <str>`: HF dataset id, or text/json/parquet/csv with --data-files. Default: roneneldan/TinyStories.
* `--subsets, --languages <str>`: Comma-separated dataset configs, e.g. FineWeb-2 languages swh_Latn,amh_Ethi.
* `--data-files <list[str]>`: Data file(s)/glob(s) for builder datasets. Repeatable.
* `--split <str>`: Dataset split.
* `--text-column <str>`: Column holding the text.
* `--max-docs <int>`: Max documents per subset (randomly sampled).
* `--repeat <str>`: Upsample subsets: lug_Latn=3,gaz_Latn=2.
* `--upsample-tiers <str>`: Upsample by size: 50000:3,150000:2 (fewer than 50k docs -&gt; 3x, ...).
* `--max-chars-per-doc <int>`: Truncate documents to this many characters.
* `--streaming / --no-streaming`: Stream data instead of downloading it.
* `--num-proc <int>`: Processes for non-streaming downloads.
* `--seed <int>`: Shuffle seed.
* `-o, --output-dir <str>`
* `--push-to-hub / --no-push-to-hub`: Upload the result to the HF Hub.
* `--hub-repo-id <str>`: Hub repo, e.g. user/my-tokenizer.
* `--private / --public`: Hub repo visibility.
* `--print-config`: Print the resolved config as JSON and exit.
* `--help`: Show this message and exit.

### `pretrainer tokenizer push`

Upload a trained tokenizer folder to the Hugging Face Hub.

**Usage**:

```console
$ pretrainer tokenizer push [OPTIONS] {local_dir} {repo_id}
```

**Arguments**:

* `local_dir <dir>`: Saved tokenizer folder.  [required]
* `repo_id <str>`: Hub repo, e.g. user/my-tokenizer.  [required]

**Options**:

* `--private / --public`: Hub repo visibility.  [default: public]
* `--help`: Show this message and exit.

## `pretrainer data`

Tokenize and pack pretraining data.

**Usage**:

```console
$ pretrainer data [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `prepare`: Tokenize a (streamed) dataset and pack it...

### `pretrainer data prepare`

Tokenize a (streamed) dataset and pack it into fixed-length chunks, one dataset per size.

Example: pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer --max-docs 100000 --chunk-sizes 128,512

**Usage**:

```console
$ pretrainer data prepare [OPTIONS]
```

**Options**:

* `-c, --config <file>`: JSON config file. CLI flags override its values.
* `--tokenizer <str>`: Trained tokenizer: local folder or Hub id. Default: ./tokenizer.
* `--chunk-sizes <str>`: Comma-separated tokens per example, e.g. 128,512,1024. Default: 512.
* `--add-special-tokens / --no-add-special-tokens`: Wrap each document in the tokenizer&#x27;s specials ([CLS] ... [SEP]).
* `--validation-size <float>`: Fraction of chunks held out as a validation split.
* `--batch-size <int>`: Documents per tokenize/pack batch.
* `--num-proc <int>`: Processes for tokenizing and packing.
* `--dataset <str>`: HF dataset id, or text/json/parquet/csv with --data-files. Default: roneneldan/TinyStories.
* `--subsets, --languages <str>`: Comma-separated dataset configs, e.g. FineWeb-2 languages swh_Latn,amh_Ethi.
* `--data-files <list[str]>`: Data file(s)/glob(s) for builder datasets. Repeatable.
* `--split <str>`: Dataset split.
* `--text-column <str>`: Column holding the text.
* `--max-docs <int>`: Max documents per subset (randomly sampled).
* `--repeat <str>`: Upsample subsets: lug_Latn=3,gaz_Latn=2.
* `--upsample-tiers <str>`: Upsample by size: 50000:3,150000:2 (fewer than 50k docs -&gt; 3x, ...).
* `--max-chars-per-doc <int>`: Truncate documents to this many characters.
* `--streaming / --no-streaming`: Stream data instead of downloading it.
* `--download-num-proc <int>`: Processes for non-streaming downloads.
* `--seed <int>`: Shuffle seed.
* `-o, --output-dir <str>`
* `--cache-dir <str>`: Scratch dir for intermediate files (deleted afterwards). Default: system temp.
* `--push-to-hub / --no-push-to-hub`: Upload the result to the HF Hub.
* `--hub-repo-id <str>`: Hub dataset repo, e.g. user/my-data. Each chunk size becomes a config.
* `--private / --public`: Hub repo visibility.
* `--print-config`: Print the resolved config as JSON and exit.
* `--help`: Show this message and exit.

## `pretrainer model`

Create models.

**Usage**:

```console
$ pretrainer model [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `init`: Create a randomly initialized masked-LM...

### `pretrainer model init`

Create a randomly initialized masked-LM model sized for your tokenizer.

Example: pretrainer model init --tokenizer ./tokenizer --model-type modernbert --model-size small -o model

**Usage**:

```console
$ pretrainer model init [OPTIONS]
```

**Options**:

* `-c, --config <file>`: JSON config file. CLI flags override its values.
* `--tokenizer <str>`: Trained tokenizer: local folder or Hub id. Default: ./tokenizer.
* `--model-type <str>`: modernbert, roberta, bert or bert-uncased. Default: modernbert.
* `--model-size <str>`: Size preset: small, base or large. Default: base.
* `--base-config <str>`: Start from this HF config (config.json, folder or Hub id) instead of a size preset.
* `--hidden-size <int>`
* `--num-hidden-layers, --num-layers <int>`
* `--num-attention-heads, --num-heads <int>`
* `--intermediate-size <int>`
* `--max-position-embeddings, --max-length <int>`: Longest sequence the model supports. Default: 8192 (modernbert), 512 (bert/roberta).
* `--config-override <list[str]>`: Any other HF config key, as KEY=VALUE (JSON value). Repeatable, e.g. --config-override local_attention=256.
* `--pad-vocab-to-multiple-of <int>`: Round the embedding rows up to a multiple of this. Default: 64.
* `--seed <int>`: Initialization seed.
* `-o, --output-dir <str>`
* `--push-to-hub / --no-push-to-hub`: Upload the result to the HF Hub.
* `--hub-repo-id <str>`: Hub model repo, e.g. user/my-model-init.
* `--private / --public`: Hub repo visibility.
* `--print-config`: Print the resolved config as JSON and exit.
* `--help`: Show this message and exit.

## `pretrainer train`

Pretrain models.

**Usage**:

```console
$ pretrainer train [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `mlm`: Pretrain with masked language modeling on...

### `pretrainer train mlm`

Pretrain with masked language modeling on packed chunks.

The context length is the length of the packed examples, so run it once per phase:
pretrainer train mlm --model model --data data/chunk_128 -o mlm-128, then
pretrainer train mlm --model mlm-128 --data data/chunk_512 --lr 2e-4 -o mlm-512.

**Usage**:

```console
$ pretrainer train mlm [OPTIONS]
```

**Options**:

* `-c, --config <file>`: JSON config file. CLI flags override its values.
* `--model <str>`: Model to train: a `model init` folder, a previous `train mlm` output or checkpoint, or a Hub id.
* `--model-revision <str>`: Hub revision (branch, tag or commit) of --model.
* `--tokenizer <str>`: Tokenizer folder or Hub id. Default: the one saved with the model.
* `--mlm-probability <float>`: Fraction of tokens masked. Default: 0.3 (modernbert), 0.15 (bert/roberta).
* `--global-rope-theta <float>`: ModernBERT: RoPE base of the global-attention layers (e.g. 160000). Default: unchanged.
* `--attn-implementation <str>`: flash_attention_2, sdpa or eager. Default: flash_attention_2 for ModernBERT on GPU when flash-attn is installed, else sdpa.
* `--data <str>`: Packed data: a `data prepare` chunk folder (e.g. data/chunk_512) or a Hub dataset id. Its example length is the training context length.
* `--data-config-name <str>`: Hub dataset config, e.g. chunk_512.
* `--train-split <str>`: Default: train.
* `--eval-split <str>`: Default: validation, else test, else no evaluation.
* `--max-eval-samples <int>`: Evaluate on at most this many chunks.
* `--learning-rate, --lr <float>`: Peak learning rate. Default: 5e-4.
* `--batch-size, --per-device-train-batch-size <int>`: Per-device train batch. Default: 32.
* `--eval-batch-size, --per-device-eval-batch-size <int>`: Default: the train batch size.
* `--gradient-accumulation-steps <int>`
* `--weight-decay <float>`: Default: 0.01.
* `--max-grad-norm <float>`: Default: 1.0.
* `--training-arg <list[str]>`: Any other transformers TrainingArguments setting, as KEY=VALUE (JSON value). Repeatable, e.g. --training-arg adam_beta2=0.98.
* `--seed <int>`: Default: 42.
* `--epochs, --num-train-epochs <float>`: Passes over the data. Default: 1.
* `--max-steps <int>`: Total optimizer steps; overrides --epochs.
* `--lr-scheduler-type <str>`: linear, cosine, constant_with_warmup, ... Default: linear.
* `--warmup-steps <int>`: Warmup steps. Default: --warmup-ratio of the total steps.
* `--warmup-ratio <float>`: Warmup as a fraction of the total steps, when --warmup-steps is unset. Default: 0.05.
* `--evals-per-epoch <int>`: Evaluate and checkpoint this many times per epoch. Default: 4.
* `--eval-steps <int>`: Evaluate every N steps (overrides --evals-per-epoch).
* `--save-steps <int>`: Checkpoint every N steps (overrides --evals-per-epoch).
* `--logging-steps <int>`: Default: 100.
* `--save-total-limit <int>`: Checkpoints to keep. Default: 3.
* `--resume / --no-resume`: Resume from the latest checkpoint in the output dir.
* `--resume-from <str>`: Resume from this checkpoint folder.
* `--bf16 / --no-bf16`: Default: on when the GPU supports it.
* `--tf32 / --no-tf32`: Default: on for Ampere or newer GPUs.
* `--torch-compile / --no-torch-compile`: Compile the model with torch.compile.
* `--dataloader-num-workers <int>`
* `-o, --output-dir <str>`
* `--report-to <str>`: Comma-separated loggers: none, wandb, tensorboard, ... Default: none.
* `--push-to-hub / --no-push-to-hub`: Upload the result to the HF Hub.
* `--hub-repo-id <str>`: Hub model repo, e.g. user/my-model. Checkpoints are pushed as they are saved.
* `--private / --public`: Hub repo visibility.
* `--print-config`: Print the resolved config as JSON and exit.
* `--help`: Show this message and exit.
