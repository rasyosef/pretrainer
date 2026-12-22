# Training a tokenizer

```bash
pretrainer tokenizer train [OPTIONS]
```

pretrainer does not build a tokenizer from nothing. It takes a **base tokenizer**, such as ModernBERT's, and **retrains its vocabulary** on your corpus with `train_new_from_iterator`. The new tokenizer keeps everything about the base except the vocabulary: normalizer, pre-tokenizer, special tokens and post-processor. So it behaves exactly like the original model's tokenizer, only for your languages.

## Model types

`--model-type` picks a preset. A preset supplies the base tokenizer and the maximum sequence length:

| `--model-type` | Algorithm | Base tokenizer | `model_max_length` | Special tokens |
|---|---|---|---|---|
| `modernbert` *(default)* | byte-level BPE | `answerdotai/ModernBERT-base` | 8192 | `[CLS] … [SEP]`, `[MASK]`, `[PAD]` |
| `roberta` | byte-level BPE | `FacebookAI/roberta-base` | 512 | `<s> … </s>`, `<mask>`, `<pad>` |
| `bert` | WordPiece, cased | `google-bert/bert-base-cased` | 512 | `[CLS] … [SEP]`, `[MASK]`, `[PAD]` |
| `bert-uncased` | WordPiece, uncased | `google-bert/bert-base-uncased` | 512 | `[CLS] … [SEP]`, `[MASK]`, `[PAD]` |

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories --model-type roberta --vocab-size 16384
```

!!! warning "`bert-uncased` strips diacritics"
    The uncased BERT normalizer lowercases text **and removes accents**, so Yoruba tone marks, for example, are lost. For multilingual or diacritic-heavy text, use `bert` (cased). pretrainer logs a warning when you pick `bert-uncased`.

### Custom base tokenizer

`--base-tokenizer` overrides the preset with any **fast** tokenizer, given as a Hub id or a local path. The tokenizer must ship a `tokenizer.json`.

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories --base-tokenizer FacebookAI/xlm-roberta-base --vocab-size 16384
```

`--model-max-length` overrides the preset's maximum length. This value is stored in the tokenizer only. A model's limit is set by [`model init --max-length`](model-init.md#maximum-length).

## Vocabulary size

`--vocab-size` sets the size of the vocabulary. The default is `50368`, which is ModernBERT's.

- Use a **multiple of 64**. Embedding matrices whose size is a multiple of 64 run faster on GPUs, and pretrainer logs a warning otherwise. `training_stats.json` records both the real size and `vocab_size_padded_to_64`.
- Rough guide: a simple single-language corpus such as TinyStories needs only about 8k tokens. 32k is a common size for a few languages, and larger multilingual models use 50k to 65k ([AfriModernBERT](../afrimodernbert.md) uses 65,024 for 16 languages).
- The final size can differ from the request:
    - **ModernBERT** tokenizers come out slightly **larger**, because the base tokenizer's extra added tokens are kept. For example, a request for 8,192 can give 8,301.
    - Any tokenizer comes out **smaller** if the corpus is too small to learn that many merges.

    `model init` rounds the real size up to a multiple of 64, so either case is fine.

`--min-frequency` (default `2`) is the minimum number of times a pair must occur before it can become a merge.

## Extra special tokens

```bash
pretrainer tokenizer train --dataset roneneldan/TinyStories --special-tokens "[unused0],[unused1]"
```

The new tokens are added on top of the base tokenizer's own special tokens.

## Data options

The tokenizer reads data the same way `data prepare` does: TinyStories by default, or any Hub dataset (such as multilingual FineWeb-2) or local files, with per-subset caps and upsampling. See [Choosing your data](datasets.md).

!!! tip "How much data?"
    A tokenizer does not need the whole corpus. A few hundred thousand documents per language is usually plenty. Cap each subset with `--max-docs`, and in a multilingual mix, upsample the small languages so they are not drowned out.

`--batch-size` (default `1000`) is the number of documents passed to the trainer at once. Lower it if you run out of memory with very long documents, or use `--max-chars-per-doc`.

## Output

The tokenizer goes to `--output-dir` (default `./tokenizer`):

| File | What it is |
|---|---|
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, … | the tokenizer, loadable with `AutoTokenizer.from_pretrained(dir)` |
| `pretrainer_tokenizer_config.json` | the fully resolved config; re-run it with `-c` |
| `training_stats.json` | docs and repeats per subset, final vocab size, special-token ids, a sample tokenization |

See [Output files](../reference/outputs.md#training_statsjson) for the stats format.

!!! note "BPE decoding"
    For BPE tokenizers (`modernbert`, `roberta`), pretrainer sets `clean_up_tokenization_spaces = False`. The cleanup step removes spaces before punctuation, which corrupts byte-level BPE output, so with it off, `decode(encode(text)) == text`.

## Examples

=== "Small test run"

    ```bash
    pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 8192 --max-docs 5000 -o out/tok-test
    ```

=== "All of TinyStories"

    ```bash
    pretrainer tokenizer train --dataset roneneldan/TinyStories --vocab-size 16384 --no-streaming --num-proc 8
    ```

=== "Local files, RoBERTa"

    ```bash
    pretrainer tokenizer train --model-type roberta \
        --dataset text --data-files "corpus/*.txt" --vocab-size 32000
    ```

=== "Train and push"

    ```bash
    pretrainer tokenizer train --dataset roneneldan/TinyStories --max-docs 500000 --vocab-size 8192 --push-to-hub --hub-repo-id you/tinystories-tokenizer
    ```

Every flag is listed in the [CLI reference](../reference/cli.md#pretrainer-tokenizer-train).
