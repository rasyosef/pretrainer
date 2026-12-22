# Quickstart

This walkthrough trains a tokenizer, turns the same text into packed datasets, and pretrains a small ModernBERT on them, first at 128 tokens and then at 512. It uses the default dataset, [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories): short English stories in simple language. TinyStories is also the default dataset, but the commands name it with `--dataset` so it's clear where the data comes from. Every step streams the data, so nothing large is downloaded up front.

!!! info "Other data"
    Point any step at another Hub dataset with `--dataset`, at local files with `--dataset text --data-files ...`, or at the multilingual FineWeb-2 corpus with `--dataset HuggingFaceFW/fineweb-2 --subsets swh_Latn,amh_Ethi`. See [Choosing your data](../guide/datasets.md).

!!! note "Windows PowerShell"
    The multi-line commands in these docs end lines with `\`, which is for bash. In PowerShell, use a backtick (`` ` ``) instead, or put the command on one line.

## 1. Train a tokenizer

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories \
    --vocab-size 8192 \
    --max-docs 100000
```

This command:

- streams 100,000 randomly sampled stories,
- starts from the **ModernBERT** tokenizer pipeline (the default `--model-type modernbert`) and learns a new 8,192-token vocabulary, which is enough for TinyStories' simple English,
- saves the result to `./tokenizer` and prints a summary of the corpus, vocab size, special tokens and a sample tokenization.

Try it out:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("tokenizer")
print(tok.tokenize("Once upon a time, there was a little girl named Lily."))
```

!!! tip "Do a dry run first"
    Add `--print-config` to any command. It prints the configuration and exits without loading any data. This is a quick way to check your flags.

## 2. Prepare the pretraining data

```bash
pretrainer data prepare --dataset roneneldan/TinyStories \
    --tokenizer ./tokenizer \
    --max-docs 100000 \
    --chunk-sizes 128,512 \
    --validation-size 0.01
```

This command tokenizes every document once, wraps each one in the tokenizer's special tokens, concatenates them, and cuts the stream into exact 128- and 512-token blocks with no padding. It holds out 1% of the blocks for validation.

Result:

```text
data/
├── chunk_128/                     # DatasetDict: train + validation
├── chunk_512/
├── pretrainer_data_config.json    # the resolved config (re-run with -c)
└── data_stats.json                # docs, tokens, chunks and dropped tokens
```

Load it:

```python
from datasets import load_from_disk

ds = load_from_disk("data/chunk_512")
print(ds)                          # train / validation, column: input_ids (int32)
print(len(ds["train"][0]["input_ids"]))   # 512
```

## 3. Initialize a model

```bash
pretrainer model init --tokenizer ./tokenizer --model-type modernbert --model-size small -o model
```

This builds a randomly initialized ModernBERT-small (384 hidden, 16 layers) whose vocabulary size and special-token ids match your tokenizer. It saves the model and a copy of the tokenizer to `./model`. See [Initializing a model](../guide/model-init.md).

## 4. Pretrain, short then long context

```bash
pretrainer train mlm --model model --data data/chunk_128 --epochs 1 -o mlm-128
pretrainer train mlm --model mlm-128 --data data/chunk_512 --epochs 1 --lr 2e-4 -o mlm-512
```

The context length comes from the data. The first run trains on 128-token chunks. The second continues from the first run's output on 512-token chunks. Each run evaluates on the `validation` split four times per epoch, saves checkpoints, and writes `train_stats.json` with the losses and perplexity.

!!! tip "Try it on a CPU first"
    Add `--max-steps 10` to check the whole pipeline in a minute before you start a long GPU run.

Use the result like any Hugging Face model:

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="mlm-512")
print(fill(f"Once upon a time, there was a little {fill.tokenizer.mask_token} named Lily."))
```

See [MLM pretraining](../guide/pretraining.md).

## 5. Change a run from its config file

Every run writes its config next to its output. To change a run, start from that file and pass a new output folder with `-o`:

```bash
pretrainer tokenizer train -c tokenizer/pretrainer_tokenizer_config.json --vocab-size 16384 -o tokenizer-16k
pretrainer data prepare -c data/pretrainer_data_config.json --chunk-sizes 1024 -o data-1024
pretrainer train mlm -c mlm-512/pretrainer_train_config.json --epochs 2 -o mlm-512-2ep
```

!!! warning "Without `-o`, a re-run overwrites the original"
    The saved config includes the original output folder. A new tokenizer also needs new data and a new model, because token ids differ between tokenizers.

Flags always override the file. See [Config files](../guide/config-files.md).

## 6. Share on the Hub (optional)

[Log in](installation.md#log-in-to-the-hugging-face-hub-optional), then upload what you already built. Nothing is re-run.

The tokenizer and the model:

```bash
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer
hf upload your-name/my-model mlm-512 . --exclude "checkpoint-*"
```

The packed data, with one config per chunk size:

```python
from datasets import load_from_disk

for name in ("chunk_128", "chunk_512"):
    load_from_disk(f"data/{name}").push_to_hub("your-name/my-data", config_name=name)
```

To upload as part of a run instead, add `--push-to-hub --hub-repo-id ...` to the command. See [Hugging Face Hub](../guide/hub.md).

## What's next

- **Your own text files** instead of TinyStories: see [Choosing your data](../guide/datasets.md#local-files).
- **Many languages** with FineWeb-2: see [Multilingual: FineWeb-2](../guide/datasets.md#multilingual-fineweb-2).
- **Balance high- and low-resource languages** with `--repeat` or `--upsample-tiers`: see [Upsampling](../guide/datasets.md#upsampling-low-resource-languages).
- **The same pipeline from config files**: see the [TinyStories example](../examples/tinystories.md).
- **RoBERTa or BERT** instead of ModernBERT: see [Model types](../guide/tokenizers.md#model-types).
- **The full AfriModernBERT recipe** (16 languages, 512 then 4096 tokens): see [Reproducing AfriModernBERT](../afrimodernbert.md).
