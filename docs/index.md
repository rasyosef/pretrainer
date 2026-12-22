# pretrainer

**pretrainer** is a command-line tool for pretraining **ModernBERT**, **RoBERTa** and **BERT** encoder models from scratch, on any language and any text corpus. It was built to train [AfriModernBERT](examples/afrimodernbert.md) on 16 African languages, and it works just as well with your own data.

Each step is one command. You can configure it with flags or a JSON file that you can reproduce later, and it works with the Hugging Face Hub at every stage.

## The pipeline

```mermaid
flowchart LR
    A[Raw text<br/>FineWeb-2 or your files] --> B["pretrainer tokenizer train"]
    B --> C[(Tokenizer)]
    C --> D["pretrainer data prepare"]
    A --> D
    D --> E[(Packed datasets<br/>chunk_128, chunk_512, ...)]
    C --> F["pretrainer model init"]
    F --> G[(Random model)]
    G --> H["pretrainer train mlm<br/>chunk_512"]
    E --> H
    H --> I[(Model, 512)]
    I --> J["pretrainer train mlm<br/>chunk_4096"]
    E --> J
    J --> K[(Model, 4096)]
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

pretrainer tokenizer train --subsets swh_Latn,amh_Ethi,hau_Latn --vocab-size 32768 --max-docs 100000

pretrainer data prepare --tokenizer ./tokenizer --subsets swh_Latn,amh_Ethi,hau_Latn \
    --chunk-sizes 512,4096 --validation-size 0.01

pretrainer model init --tokenizer ./tokenizer --model-size small -o model

pretrainer train mlm --model model --data data/chunk_512 -o mlm-512
pretrainer train mlm --model mlm-512 --data data/chunk_4096 --lr 1.5e-4 --batch-size 8 -o mlm-4096
```

You now have a tokenizer, packed datasets at two context lengths, and a model pretrained at 512 tokens and then extended to 4096. The [Quickstart](getting-started/quickstart.md) walks through each step.

## Features

- **Three architectures.** Presets for `modernbert` (BPE, 8192 tokens), `roberta` (BPE, 512) and `bert` / `bert-uncased` (WordPiece, 512). Each preset reuses the original model's tokenizer pipeline and special tokens.
- **Any data source.** Stream [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) by language without downloading it, use any Hub dataset, or point at local `text` / `json` / `parquet` / `csv` files.
- **Balance a mix of languages.** Cap the number of documents per language and upsample low-resource languages by an exact factor or by size tiers.
- **Several context lengths from one pass.** Tokenize once and pack into several chunk sizes, such as 512 and 4096.
- **Models sized for your tokenizer.** `small` / `base` / `large` presets, per-dimension overrides or any Hugging Face config. The vocab size and special-token ids come from the tokenizer.
- **Short-to-long context pretraining.** One `train mlm` command, run once per context length. The length comes from the data, and ModernBERT's RoPE limit grows with it.
- **Reproducible runs.** Every run saves its fully resolved config, and you can re-run it with `-c`.
- **Hub integration.** Push tokenizers, datasets and models to the Hugging Face Hub with one flag.

## Where to go next

<div class="grid cards" markdown>

- :material-download: **[Installation](getting-started/installation.md)**: install the CLI and log in to the Hub.
- :material-rocket-launch: **[Quickstart](getting-started/quickstart.md)**: go from raw text to a pretrained model.
- :material-book-open-variant: **[User guide](guide/tokenizers.md)**: learn every option and the reasons behind the defaults.
- :material-console: **[CLI reference](reference/cli.md)**: look up every command and flag.

</div>
