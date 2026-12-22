# pretrainer

**pretrainer** is a command-line tool for pretraining **ModernBERT**, **RoBERTa** and **BERT** encoder models from scratch, on any language and any text corpus. It can also [continue pretraining](guide/pretraining.md#continued-pretraining-of-an-existing-model) any Hugging Face masked-language model on your own data. Out of the box it trains on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), so you can run the whole pipeline with no data setup. It was built to train AfriModernBERT on 16 African languages ([reproduce it](afrimodernbert.md)), and it works just as well with your own data.

Each step is one command. You can configure it with flags or a JSON file that you can reproduce later, and it works with the Hugging Face Hub at every stage.

## The pipeline

```mermaid
flowchart LR
    A[Raw text<br/>TinyStories, any Hub dataset or your files] --> B["pretrainer tokenizer train"]
    B --> C[(Tokenizer)]
    C --> D["pretrainer data prepare"]
    A --> D
    D --> E[(Packed datasets<br/>chunk_128, chunk_512)]
    C --> F["pretrainer model init"]
    F --> G[(Random model)]
    G --> H["pretrainer train mlm<br/>chunk_128"]
    E --> H
    H --> I[(Model, 128)]
    I --> J["pretrainer train mlm<br/>chunk_512"]
    E --> J
    J --> K[(Model, 512)]
```

| Step | Command | Status |
|---|---|---|
| 1. Train a tokenizer | [`pretrainer tokenizer train`](guide/tokenizers.md) | :material-check: available |
| 2. Tokenize and pack the training data | [`pretrainer data prepare`](guide/data-preparation.md) | :material-check: available |
| 3. Initialize a model from a config | [`pretrainer model init`](guide/model-init.md) | :material-check: available |
| 4. MLM pretraining, short then long context | [`pretrainer train mlm`](guide/pretraining.md) | :material-check: available |

## Quick start

```bash
pip install git+https://github.com/rasyosef/pretrainer.git

pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 8192 --max-docs 100000

pretrainer data prepare --dataset roneneldan/TinyStories --tokenizer ./tokenizer --max-docs 100000 \
    --chunk-sizes 128,512 --validation-size 0.01

pretrainer model init --tokenizer ./tokenizer --model-size small -o model

pretrainer train mlm --model model --data data/chunk_128 -o mlm-128
pretrainer train mlm --model mlm-128 --data data/chunk_512 --lr 2e-4 -o mlm-512
```

You now have a tokenizer, packed TinyStories datasets at two context lengths, and a model pretrained at 128 tokens and then extended to 512. The [Quickstart](getting-started/quickstart.md) walks through each step.

Already have a model? [Continue pretraining it](guide/pretraining.md#continued-pretraining-of-an-existing-model) with just `data prepare` and `train mlm`.

## Features

- **Three architectures.** Presets for `modernbert` (BPE, 8192 tokens), `roberta` (BPE, 512) and `bert` / `bert-uncased` (WordPiece, 512). Each preset reuses the original model's tokenizer pipeline and special tokens.
- **Any data source.** TinyStories by default, any Hub dataset, multilingual [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) by language, or local `text` / `json` / `parquet` / `csv` files, all streamed without a full download.
- **Balance a mix of languages.** Cap the number of documents per language and upsample low-resource languages by an exact factor or by size tiers.
- **Several context lengths from one pass.** Tokenize once and pack into several chunk sizes, such as 128 and 512, or 512 and 4096.
- **Models sized for your tokenizer.** `small` / `base` / `large` presets, per-dimension overrides or any Hugging Face config. The vocab size and special-token ids come from the tokenizer.
- **Short-to-long context pretraining.** One `train mlm` command, run once per context length. The length comes from the data, and ModernBERT's RoPE limit grows with it.
- **Continued pretraining.** Start from any Hugging Face masked-language model, such as XLM-RoBERTa, and adapt it to a new language or to specialized text (domain adaptation).
- **Reproducible runs.** Every run saves its config, and you can re-run it with `-c`.
- **Hub integration.** Push tokenizers, datasets and models to the Hugging Face Hub with one flag.

## Where to go next

<div class="grid cards" markdown>

- :material-download: **[Installation](getting-started/installation.md)**: install the CLI and log in to the Hub.
- :material-rocket-launch: **[Quickstart](getting-started/quickstart.md)**: go from raw text to a pretrained model.
- :material-book-open-variant: **[User guide](guide/tokenizers.md)**: learn every option and the reasons behind the defaults.
- :material-console: **[CLI reference](reference/cli.md)**: look up every command and flag.

</div>
