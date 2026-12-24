<div align="center">

# pretrainer

**Pretrain your own ModernBERT, RoBERTa or BERT encoder, in any language, from the command line.**

[![docs](https://github.com/rasyosef/pretrainer/actions/workflows/docs.yml/badge.svg)](https://rasyosef.github.io/pretrainer/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![Models](https://img.shields.io/badge/models-ModernBERT%20%7C%20RoBERTa%20%7C%20BERT-orange)](https://rasyosef.github.io/pretrainer/guide/model-init/)

[Documentation](https://rasyosef.github.io/pretrainer/) · [Quickstart](#quickstart) · [AfriModernBERT](#afrimodernbert) · [CLI reference](https://rasyosef.github.io/pretrainer/reference/cli/)

</div>

Go from raw text to a pretrained encoder with one command per step. Start from scratch, or continue pretraining an existing Hugging Face model on your own data.

## ✨ Why pretrainer?

- 🔤 **Train a tokenizer** on your own corpus, reusing the ModernBERT, RoBERTa or BERT tokenizer pipeline.
- 🏗️ **Pretrain from scratch** with `small` / `base` / `large` presets or a custom config.
- 🔄 **Continue pretraining any Hugging Face masked-language model** (XLM-RoBERTa, BERT, ModernBERT, DistilBERT, ...) on a new language or a specialized domain, such as legal or medical text.
- 📏 **Extend the context length**: pretrain on short chunks first, then on long ones.
- 📚 **Use any text data**: Hub datasets or local files, streamed, with per-language caps and upsampling to balance a mix.
- ♻️ **Reproduce any run** from the JSON config that every step saves.
- 🤗 **Push to the Hugging Face Hub**: tokenizers, packed datasets and models.

## 🗺️ How it works

```mermaid
flowchart LR
    A[Raw text] --> B[Tokenizer]
    A --> C[Packed chunks<br/>128 and 512 tokens]
    B --> C
    B --> D[New model]
    D --> E[Pretrain at<br/>128 tokens]
    C --> E
    E --> F[Extend to<br/>512 tokens]
    C --> F
```

<a id="quickstart"></a>

## 🚀 Quickstart

Install it (Python 3.10+):

```bash
pip install git+https://github.com/rasyosef/pretrainer.git
```

Then run the whole pipeline on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), a dataset of short English stories that needs no setup. A GPU is recommended for the two training steps.

The commands below use `\` to continue lines, which is for bash. In PowerShell, use a backtick (`` ` ``) instead.

**1. Train a tokenizer**

```bash
pretrainer tokenizer train \
    --model-type modernbert \
    --dataset roneneldan/TinyStories \
    --vocab-size 8192 \
    --max-docs 100000
```

**2. Tokenize the text and pack it into 128- and 512-token chunks**

```bash
pretrainer data prepare \
    --dataset roneneldan/TinyStories \
    --tokenizer ./tokenizer \
    --max-docs 100000 \
    --chunk-sizes 128,512 \
    --validation-size 0.01
```

**3. Create a new model that fits the tokenizer**

```bash
pretrainer model init \
    --tokenizer ./tokenizer \
    --model-type modernbert \
    --model-size small \
    -o model
```

**4. Pretrain at 128 tokens**

```bash
pretrainer train mlm \
    --model model \
    --data data/chunk_128 \
    --epochs 1 \
    --batch-size 128 \
    --lr 5e-4 \
    --warmup-steps 100 \
    -o mlm-128
```

**5. Extend the context to 512 tokens**

```bash
pretrainer train mlm \
    --model mlm-128 \
    --data data/chunk_512 \
    --epochs 1 \
    --batch-size 32 \
    --lr 2e-4 \
    --warmup-steps 100 \
    -o mlm-512
```

Ask your new model to fill in a blank:

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="mlm-512")
print(fill(f"Once upon a time, there was a little {fill.tokenizer.mask_token} named Lily."))
```

The [Quickstart guide](https://rasyosef.github.io/pretrainer/getting-started/quickstart/) explains each step.

<a id="afrimodernbert"></a>

## 🌍 Built for AfriModernBERT

pretrainer was built to train **AfriModernBERT-small**: 56M parameters, 16 African languages from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), pretrained at 512 tokens and then extended to 4096.

| Checkpoint | Validation perplexity |
|---|---|
| Random init | 69,783 |
| After pretraining at 512 tokens | 7.79 |
| After extending to 4096 tokens | **4.17** |

The last step masks 15% of tokens instead of 30%, which is an easier task, so part of that final drop comes from the lower masking rate.

Every config is in [`examples/`](examples) (`afrimodernbert_*.json`). Follow the [full recipe](https://rasyosef.github.io/pretrainer/afrimodernbert/) to reproduce it.

## 🧩 Step by step

### 1. Train a tokenizer

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 8192 --max-docs 100000
```

This starts from the ModernBERT tokenizer and saves to `./tokenizer`, ready for `AutoTokenizer.from_pretrained("tokenizer")`. Use `--model-type roberta | bert | bert-uncased` for the other architectures.

Bring your own data, or pick languages from FineWeb-2:

```bash
pretrainer tokenizer train --dataset HuggingFaceFW/fineweb-2 --subsets swh_Latn,amh_Ethi,hau_Latn
pretrainer tokenizer train --dataset text --data-files "corpus/*.txt"
pretrainer tokenizer train --dataset json --data-files data.jsonl --text-column content
```

### 2. Prepare the data

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer --max-docs 100000 \
    --chunk-sizes 128,512 --validation-size 0.01
```

Documents are wrapped in the tokenizer's special tokens, concatenated and cut into exact blocks, with no padding. Each size gets its own folder (`data/chunk_128`, `data/chunk_512`).

<details>
<summary>Loading the result and more options</summary>

```python
from datasets import load_from_disk

ds = load_from_disk("data/chunk_512")   # DatasetDict with train / validation
```

- `--tokenizer` takes a local folder or a Hub id, such as `answerdotai/ModernBERT-base` or a tokenizer you pushed with `pretrainer tokenizer push`.
- The dataset flags are the same as for `tokenizer train` (`--max-docs`, `--repeat`, `--upsample-tiers`, ...).
- `--chunk-sizes` defaults to 512.
- `--push-to-hub --hub-repo-id you/my-data` uploads every size as a config of one dataset repo.

</details>

### 3. Initialize a model

```bash
pretrainer model init --tokenizer ./tokenizer --model-type modernbert --model-size small -o model
```

This creates a random model. Its vocabulary size (padded to a multiple of 64) and special-token ids come from your tokenizer.

<details>
<summary>Customizing the model</summary>

- `--model-size small|base|large` picks a preset.
- `--hidden-size`, `--num-layers`, `--num-heads`, `--intermediate-size` and `--max-length` override single dimensions.
- `--config-override key=value` sets any other Hugging Face config key.
- `--base-config` starts from your own config.

</details>

### 4. Pretrain

The context length comes from the packed data, so the same command runs every phase. Just point it at a different chunk size:

```bash
# phase 1: 128 tokens, from the initialized model
pretrainer train mlm --model model --data data/chunk_128 --epochs 1 --batch-size 128 --lr 5e-4 -o mlm-128

# phase 2: extend to 512 tokens, from phase 1
pretrainer train mlm --model mlm-128 --data data/chunk_512 --epochs 1 --batch-size 32 --lr 2e-4 \
    --mlm-probability 0.15 -o mlm-512
```

<details>
<summary>GPU and advanced options</summary>

- ModernBERT uses Flash Attention 2 automatically when `flash-attn` is installed and a GPU is available.
- `--global-rope-theta` changes ModernBERT's RoPE base for context extension.
- `--training-arg key=value` sets any other `TrainingArguments` option.

</details>

## 🔄 Continue pretraining an existing model

`--model` also takes any masked-language model on the Hugging Face Hub, so you can adapt one to a new language or to specialized text. Skip the tokenizer and init steps, and pack your data with the model's own tokenizer:

```bash
# tokenize and pack the new data with the model's own tokenizer
pretrainer data prepare --dataset HuggingFaceFW/fineweb-2 --subsets swh_Latn --max-docs 100000 \
    --tokenizer FacebookAI/xlm-roberta-base --chunk-sizes 512 --validation-size 0.01 -o data-xlmr

# continue pretraining from the published weights
pretrainer train mlm --model FacebookAI/xlm-roberta-base --data data-xlmr/chunk_512 \
    --lr 5e-5 --batch-size 16 -o xlmr-swahili
```

This works for models that `AutoModelForMaskedLM` can load, not for decoder models such as GPT or Llama. Chunks can't be longer than the model's maximum length (512 tokens for XLM-RoBERTa), except for ModernBERT. See the [continued pretraining guide](https://rasyosef.github.io/pretrainer/guide/pretraining/#continued-pretraining-of-an-existing-model).

## ⚙️ Config files

Every step takes `--print-config` and `-c`, and flags override the file:

```bash
pretrainer tokenizer train --print-config > my.json         # full template
pretrainer tokenizer train -c my.json --vocab-size 50368    # flags override the file
```

From a clone of this repo, you can run the whole TinyStories pipeline from its [example configs](examples):

```bash
pretrainer tokenizer train -c examples/tinystories_tokenizer.json
pretrainer data prepare -c examples/tinystories_data.json
pretrainer model init -c examples/tinystories_model.json
pretrainer train mlm -c examples/tinystories_mlm_128.json
pretrainer train mlm -c examples/tinystories_mlm_512.json
```

Run any command with `--help` to see every option.

## 🤗 Push to the Hub

```bash
hf auth login
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer
pretrainer data prepare ... --push-to-hub --hub-repo-id your-name/my-data       # one config per chunk size
pretrainer model init ... --push-to-hub --hub-repo-id your-name/my-model-init
pretrainer train mlm ... --push-to-hub --hub-repo-id your-name/my-model         # every checkpoint + final model
```

Add `--private` for a private repo. Hub ids also work as inputs: `--model your-name/my-model`, `--data your-name/my-data --data-config-name chunk_512`. See the [Hub guide](https://rasyosef.github.io/pretrainer/guide/hub/).

## 🤝 Contributing

Found a bug or have an idea? [Open an issue](https://github.com/rasyosef/pretrainer/issues). Pull requests are welcome too. To set up a development install:

```bash
git clone https://github.com/rasyosef/pretrainer.git
cd pretrainer
pip install -e ".[dev]"
pytest -m "not network"     # fast, offline tests
```

## 📄 License

[Apache 2.0](LICENSE)
