# MLM pretraining

```bash
pretrainer train mlm [OPTIONS]
```

`train mlm` pretrains a model with masked language modeling on the packed chunks from [`data prepare`](data-preparation.md). It wraps the Hugging Face `Trainer` and `DataCollatorForLanguageModeling`.

```bash
pretrainer train mlm --model model --data data/chunk_128 -o mlm-128
```

## Context length comes from the data

There is no context-length flag. Every example in a `chunk_<size>` folder has exactly `size` tokens, so **the data you pass sets the context length**. One command covers every phase of training. You run it once per phase, each time with a different `--data` and starting from the previous phase's output.

## Short, then long context

BERT-style training spends most of its compute on short sequences and then extends the context length. The usual schedule for BERT and RoBERTa is 128 tokens first, then 512. With TinyStories chunks prepared at both lengths:

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer --chunk-sizes 128,512 --validation-size 0.01
pretrainer model init --tokenizer ./tokenizer --model-size small --max-length 512 -o model
```

**Phase 1: 128 tokens**, from the freshly initialized model:

```bash
pretrainer train mlm --model model --data data/chunk_128 \
    --epochs 1 --batch-size 256 --lr 5e-4 --mlm-probability 0.3 \
    -o mlm-128
```

**Phase 2: 512 tokens**, continuing from phase 1 with a lower learning rate and a lower masking rate:

```bash
pretrainer train mlm --model mlm-128 --data data/chunk_512 \
    --epochs 1 --batch-size 64 --lr 2e-4 --mlm-probability 0.15 \
    -o mlm-512
```

These are the settings of `examples/tinystories_mlm_128.json` and `examples/tinystories_mlm_512.json` ([TinyStories example](../examples/tinystories.md)). The same two commands work for any pair of lengths. [Reproducing AfriModernBERT](../afrimodernbert.md) runs a 512 → 4096 extension on FineWeb-2.

Phase 2 loads the weights saved at the end of phase 1. Its optimizer and learning-rate schedule start fresh. `--model` also accepts a checkpoint folder (`mlm-128/checkpoint-1000`) or a Hub id (with `--model-revision` for a specific commit).

!!! note "Longer than the model's max length"
    ModernBERT uses rotary position embeddings. If the chunks are longer than the model's `max_position_embeddings`, pretrainer raises the limit and logs it. BERT and RoBERTa have learned position embeddings, so training on chunks longer than their limit is an error. Choose `--max-length` at [init](model-init.md#maximum-length) time.

### RoPE theta

ModernBERT's global-attention layers use a rotary base (`theta`) of 160,000 by default. The sliding-window layers use 10,000. pretrainer keeps the model's value unless you pass `--global-rope-theta`, for example when you extend the context of a model that was trained with a smaller base:

```bash
pretrainer train mlm --model mlm-128 --data data/chunk_512 --global-rope-theta 160000 -o mlm-512
```

The new value is saved in the output model's config. The option only applies to ModernBERT.

## Continued pretraining of an existing model

`--model` also accepts any **masked-language model** on the Hugging Face Hub, so you can adapt a published model instead of starting from random weights. There are two common uses:

- **Language adaptation**: train a multilingual model further on a language it handles poorly.
- **Domain adaptation**: train a model further on specialized text, such as legal, medical or scientific documents, before fine-tuning it on a task in that domain.

Both skip `tokenizer train` and `model init`, and take two commands. For example, to adapt XLM-RoBERTa to Swahili:

```bash
# tokenize and pack the new data with the model's own tokenizer
pretrainer data prepare --dataset HuggingFaceFW/fineweb-2 --subsets swh_Latn --max-docs 100000 \
    --tokenizer FacebookAI/xlm-roberta-base --chunk-sizes 512 --validation-size 0.01 -o data-xlmr

# continue pretraining from the published weights
pretrainer train mlm --model FacebookAI/xlm-roberta-base --data data-xlmr/chunk_512 \
    --lr 5e-5 --batch-size 16 -o xlmr-swahili
```

To adapt ModernBERT to a legal domain, using your own JSONL file:

```bash
pretrainer data prepare --dataset json --data-files legal.jsonl --text-column text \
    --tokenizer answerdotai/ModernBERT-base --chunk-sizes 512 --validation-size 0.01 -o data-legal

pretrainer train mlm --model answerdotai/ModernBERT-base --data data-legal/chunk_512 \
    --lr 5e-5 -o modernbert-legal
```

It works with the architectures that `AutoModelForMaskedLM` supports, including BERT, RoBERTa, XLM-RoBERTa, ModernBERT and DistilBERT. Decoder models such as GPT and Llama are not supported.

- **Use the model's own tokenizer.** Pass the same id to `data prepare --tokenizer` and `train mlm --model`. The token ids in the packed data must match the model's vocabulary, so a newly trained tokenizer doesn't fit an existing model. The tokenizer also needs a mask token.
- **Stay within the model's maximum length.** Chunks can't be longer than it, which is 512 tokens for XLM-RoBERTa and most BERT-style models. ModernBERT is the exception: its limit is raised automatically.
- **Lower the learning rate.** The default of 5e-4 is meant for training from scratch. A smaller value, such as 5e-5, helps keep what the model already knows.

## Data

`--data` takes:

- a chunk folder written by `data prepare`, such as `data/chunk_512`. Pass the chunk folder itself, not `data/`.
- a Hub dataset id. For repos pushed by `data prepare`, pick the size with `--data-config-name chunk_512`.

The `train` split is used for training (`--train-split`). Evaluation uses `--eval-split`, which defaults to `validation`, then `test`. If there is no such split, training runs without evaluation. `--max-eval-samples` caps the evaluation set.

## Masking

`--mlm-probability` is the fraction of tokens selected for prediction. The default is 0.3 for ModernBERT, following the ModernBERT recipe, and 0.15 for every other architecture. Of the selected tokens, 80% are replaced by the mask token, 10% by a random token, and 10% are left unchanged.

Masking more tokens makes prediction harder, so only compare losses or perplexities between runs that use the same `--mlm-probability`.

## Schedule

| Flag | Default | |
|---|---|---|
| `--epochs` | `1` | passes over the data (fractions allowed) |
| `--max-steps` | — | total optimizer steps; overrides `--epochs` |
| `--lr` | `5e-4` | peak learning rate |
| `--lr-scheduler-type` | `linear` | any Hugging Face scheduler: `cosine`, `constant_with_warmup`, … |
| `--warmup-steps` | — | warmup steps |
| `--warmup-ratio` | `0.05` | warmup as a fraction of the total steps, used when `--warmup-steps` is not set |
| `--evals-per-epoch` | `4` | evaluate and checkpoint this many times per epoch |
| `--eval-steps` / `--save-steps` | — | fixed intervals instead of `--evals-per-epoch` |
| `--logging-steps` | `100` | |
| `--save-total-limit` | `3` | checkpoints kept in the output folder |

Before training starts, pretrainer logs the number of steps per epoch, the total steps, the effective batch size (per-device batch × devices × gradient accumulation) and the number of tokens per epoch.

### Resuming

```bash
pretrainer train mlm -c mlm-512/pretrainer_train_config.json --resume          # latest checkpoint
pretrainer train mlm -c mlm-512/pretrainer_train_config.json --resume-from mlm-512/checkpoint-1000
```

## Batch size and precision

| Flag | Default | |
|---|---|---|
| `--batch-size` | `32` | per-device train batch |
| `--eval-batch-size` | train batch | |
| `--gradient-accumulation-steps` | `1` | |
| `--bf16` / `--no-bf16` | on if the GPU supports it | |
| `--tf32` / `--no-tf32` | on for Ampere or newer GPUs | |
| `--torch-compile` | off | faster steps after a slow first one |
| `--attn-implementation` | auto | `flash_attention_2`, `sdpa` or `eager` |
| `--dataloader-num-workers` | `0` | |

By default ModernBERT uses **Flash Attention 2** when the `flash-attn` package is installed, a GPU is present and bf16 is on. Otherwise it uses PyTorch SDPA. flash-attn is not installed with pretrainer, because the right wheel depends on your CUDA and PyTorch versions:

```bash
pip install flash-attn --no-build-isolation
```

For several GPUs, launch the same command with `torchrun` or `accelerate launch`:

```bash
torchrun --nproc_per_node 4 -m pretrainer train mlm --model model --data data/chunk_512
```

## Anything else

`--training-arg KEY=VALUE` (repeatable) passes any other [`TrainingArguments`](https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments) setting. Values are parsed as JSON:

```bash
pretrainer train mlm ... --training-arg adam_beta2=0.98 --training-arg adam_epsilon=1e-6
```

In a config file, use `"training_args": {"adam_beta2": 0.98}`. Unknown keys get a "did you mean" hint. Keys that have their own flag, such as `learning_rate`, must be set through that flag.

`--report-to wandb` (or `tensorboard`, comma-separated) turns on experiment tracking. The default is `none`.

## Output

```text
mlm-512/
├── config.json, model.safetensors, tokenizer files   # the final model
├── checkpoint-<step>/                                 # the last --save-total-limit checkpoints
├── pretrainer_train_config.json                       # the resolved config; re-run with -c
└── train_stats.json                                   # context length, steps, tokens, losses, perplexity
```

See [Output files](../reference/outputs.md#training-folder). With `--push-to-hub --hub-repo-id you/my-model`, each checkpoint is pushed as it is saved, and the final model is pushed at the end.
