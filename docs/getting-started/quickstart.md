# Quickstart

This walkthrough trains a tokenizer for Swahili, Amharic and Hausa, turns the same text into packed datasets, and pretrains a small ModernBERT on them, first at 128 tokens and then at 512. Every step streams data from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), so nothing large is downloaded up front.

!!! info "Pick your languages"
    FineWeb-2 has one subset per language and script, named with ISO 639-3 codes, such as `swh_Latn` (Swahili), `amh_Ethi` (Amharic), `hau_Latn` (Hausa) and `yor_Latn` (Yoruba). The full list is on the [dataset page](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2).

## 1. Train a tokenizer

```bash
pretrainer tokenizer train \
    --subsets swh_Latn,amh_Ethi,hau_Latn \
    --vocab-size 32768 \
    --max-docs 100000
```

This command:

- streams up to 100,000 randomly sampled documents from each language,
- starts from the **ModernBERT** tokenizer pipeline (the default `--model-type modernbert`) and learns a new 32,768-token vocabulary,
- saves the result to `./tokenizer` and prints a summary of the corpus, vocab size, special tokens and a sample tokenization.

Try it out:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("tokenizer")
print(tok.tokenize("Habari ya asubuhi, rafiki yangu!"))
```

!!! tip "Do a dry run first"
    Add `--print-config` to any command. It prints the fully resolved configuration and exits without loading any data. This is a quick way to check your flags.

## 2. Prepare the pretraining data

```bash
pretrainer data prepare \
    --tokenizer ./tokenizer \
    --subsets swh_Latn,amh_Ethi,hau_Latn \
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
print(fill(f"Habari ya {fill.tokenizer.mask_token}, rafiki yangu!"))
```

See [MLM pretraining](../guide/pretraining.md).

## 5. Save your setup as a config file

Every run writes its resolved config next to its output. To repeat a run exactly, or to change it, start from that file:

```bash
pretrainer tokenizer train -c tokenizer/pretrainer_tokenizer_config.json --vocab-size 50368
pretrainer data prepare -c data/pretrainer_data_config.json --chunk-sizes 1024
pretrainer train mlm -c mlm-512/pretrainer_train_config.json --epochs 2
```

Flags always override the file. See [Config files](../guide/config-files.md).

## 6. Share on the Hub (optional)

```bash
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer
pretrainer data prepare -c data/pretrainer_data_config.json --push-to-hub --hub-repo-id your-name/my-data
pretrainer train mlm -c mlm-512/pretrainer_train_config.json --push-to-hub --hub-repo-id your-name/my-model
```

## What's next

- **Your own text files** instead of FineWeb-2: see [Choosing your data](../guide/datasets.md#local-files).
- **Balance high- and low-resource languages** with `--repeat` or `--upsample-tiers`: see [Upsampling](../guide/datasets.md#upsampling-low-resource-languages).
- **RoBERTa or BERT** instead of ModernBERT: see [Model types](../guide/tokenizers.md#model-types).
- **The full AfriModernBERT recipe** (512 then 4096 tokens): see the [AfriModernBERT example](../examples/afrimodernbert.md).
