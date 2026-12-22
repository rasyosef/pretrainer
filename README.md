# pretrainer

[![docs](https://github.com/rasyosef/pretrainer/actions/workflows/docs.yml/badge.svg)](https://rasyosef.github.io/pretrainer/)

Pretrain ModernBERT, RoBERTa or BERT encoders from scratch, or continue pretraining an existing Hugging Face model on your own data.

What you can do:

- **Train a tokenizer** on your own corpus, reusing the ModernBERT, RoBERTa or BERT tokenizer pipeline.
- **Pretrain from scratch**: ModernBERT, RoBERTa or BERT, with `small` / `base` / `large` presets or a custom config.
- **Continue pretraining any Hugging Face masked-language model** (XLM-RoBERTa, BERT, ModernBERT, DistilBERT, ...) on a new language, or on specialized text such as legal or medical documents (domain adaptation).
- **Extend the context length**: pretrain on short chunks first, then on long ones.
- **Use any text data**: Hub datasets or local files, streamed, with per-language caps and upsampling to balance a mix.
- **Reproduce runs** from the JSON config that every step saves.
- **Push to the Hugging Face Hub**: tokenizers, packed datasets and models.

**Documentation: <https://rasyosef.github.io/pretrainer/>** (quickstart, user guide, CLI and config reference).

## Install

Requires Python 3.10+.

```bash
pip install git+https://github.com/rasyosef/pretrainer.git
```

## Train a tokenizer

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 8192 --max-docs 100000
```

By default this streams [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (short English stories, no setup needed) and starts from the ModernBERT tokenizer. Use `--model-type roberta | bert | bert-uncased` for the other architectures. The result goes to `./tokenizer`:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("tokenizer")
```

Other data works too: any Hub dataset, the multilingual [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) by language, or local files:

```bash
pretrainer tokenizer train --dataset HuggingFaceFW/fineweb-2 --subsets swh_Latn,amh_Ethi,hau_Latn
pretrainer tokenizer train --dataset text --data-files "corpus/*.txt"
pretrainer tokenizer train --dataset json --data-files data.jsonl --text-column content
```

## Prepare pretraining data

Tokenize a corpus with your trained tokenizer and pack it into fixed-length chunks (512 tokens by default):

```bash
pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer --max-docs 100000 --chunk-sizes 128,512 --validation-size 0.01
```

Documents are wrapped in the tokenizer's special tokens, concatenated and cut into exact blocks, with no padding. Each size goes to its own folder (`data/chunk_128`, `data/chunk_512`, ...):

```python
from datasets import load_from_disk
ds = load_from_disk("data/chunk_512")   # DatasetDict with train / validation
```

`--tokenizer` takes a local folder or a Hub id (e.g. `answerdotai/ModernBERT-base`, or a tokenizer you pushed with `pretrainer tokenizer push`), and `--dataset` takes any Hub dataset id. It takes the same dataset flags as `tokenizer train` (`--max-docs`, `--repeat`, `--upsample-tiers`, ...). Add `--push-to-hub --hub-repo-id you/my-data` to upload every size as a config of one dataset repo.

## Initialize a model

```bash
pretrainer model init --tokenizer ./tokenizer --model-type modernbert --model-size small -o model
```

This creates a random model whose vocabulary size (padded to a multiple of 64) and special-token ids come from your tokenizer. `--model-size small|base|large` picks a preset. Override single dimensions with `--hidden-size`, `--num-layers`, `--num-heads`, `--intermediate-size` and `--max-length`, set any other HF config key with `--config-override key=value`, or start from your own config with `--base-config`.

## Pretrain with MLM

The context length is the length of the packed examples, so the same command runs every phase. Point it at a different chunk size each time:

```bash
# phase 1: 128 tokens, from the initialized model
pretrainer train mlm --model model --data data/chunk_128 --epochs 1 --batch-size 128 --lr 5e-4 -o mlm-128

# phase 2: context extension to 512 tokens, from phase 1
pretrainer train mlm --model mlm-128 --data data/chunk_512 --epochs 1 --batch-size 32 --lr 2e-4 --mlm-probability 0.15 -o mlm-512
```

ModernBERT uses Flash Attention 2 automatically when `flash-attn` is installed and a GPU is available. Pass `--global-rope-theta` to change the RoPE base for context extension, and `--training-arg key=value` for any other `TrainingArguments` setting.

## Continue pretraining an existing model

`--model` also takes any masked-language model on the Hugging Face Hub, so you can adapt one to a new language (language adaptation) or to specialized text such as legal or medical documents (domain adaptation). Skip the tokenizer and init steps, and pack your data with the model's own tokenizer:

```bash
# tokenize and pack the new data with the model's own tokenizer
pretrainer data prepare --dataset HuggingFaceFW/fineweb-2 --subsets swh_Latn --max-docs 100000 \
    --tokenizer FacebookAI/xlm-roberta-base --chunk-sizes 512 --validation-size 0.01 -o data-xlmr

# continue pretraining from the published weights
pretrainer train mlm --model FacebookAI/xlm-roberta-base --data data-xlmr/chunk_512 \
    --lr 5e-5 --batch-size 16 -o xlmr-swahili
```

This works for models that `AutoModelForMaskedLM` can load, not for decoder models such as GPT or Llama. Chunks can't be longer than the model's maximum length (512 tokens for XLM-RoBERTa), except for ModernBERT. See the [continued pretraining guide](https://rasyosef.github.io/pretrainer/guide/pretraining/#continued-pretraining-of-an-existing-model).

## Config files

```bash
pretrainer tokenizer train --print-config > my.json         # full template
pretrainer tokenizer train -c my.json --vocab-size 50368    # flags override the file
```

The `examples/` folder has a config file for every step, on TinyStories:

```bash
pretrainer tokenizer train -c examples/tinystories_tokenizer.json
pretrainer data prepare -c examples/tinystories_data.json
pretrainer model init -c examples/tinystories_model.json
pretrainer train mlm -c examples/tinystories_mlm_128.json
pretrainer train mlm -c examples/tinystories_mlm_512.json
```

Every command takes `--print-config` / `-c`. Run `pretrainer <command> --help` to see every option.

## Reproducing AfriModernBERT

AfriModernBERT-small (16 African languages from FineWeb-2, 65k vocab, 512 then 4096 tokens) has its own configs (`examples/afrimodernbert_*.json`) and a step-by-step [documentation page](https://rasyosef.github.io/pretrainer/afrimodernbert/).

## Push to the Hugging Face Hub

```bash
hf auth login
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer
pretrainer data prepare ... --push-to-hub --hub-repo-id your-name/my-data       # one config per chunk size
pretrainer model init ... --push-to-hub --hub-repo-id your-name/my-model-init
pretrainer train mlm ... --push-to-hub --hub-repo-id your-name/my-model         # every checkpoint + final model
```

Add `--private` for a private repo. Hub ids also work as inputs: `--model your-name/my-model`, `--data your-name/my-data --data-config-name chunk_512`. See the [Hub guide](https://rasyosef.github.io/pretrainer/guide/hub/).
