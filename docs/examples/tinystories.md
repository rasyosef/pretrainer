# TinyStories, end to end

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (`roneneldan/TinyStories`) is pretrainer's default dataset, and every config here names it explicitly. It has about 2.1M short English stories written in simple language, so it is small enough to train a tokenizer and a model quickly while still giving a model that makes sensible predictions.

The `examples/` folder has one config per step. They chain together through `out/`:

```bash
pretrainer tokenizer train -c examples/tinystories_tokenizer.json   # -> out/tinystories-tokenizer
pretrainer data prepare    -c examples/tinystories_data.json        # -> out/tinystories-data/chunk_128, chunk_512
pretrainer model init      -c examples/tinystories_model.json       # -> out/tinystories-small-init
pretrainer train mlm       -c examples/tinystories_mlm_128.json     # -> out/tinystories-small-128
pretrainer train mlm       -c examples/tinystories_mlm_512.json     # -> out/tinystories-small-512
```

## 1. Tokenizer

An 8,192-token ModernBERT BPE vocabulary trained on 500,000 stories. TinyStories uses a small vocabulary, so 8k tokens is plenty.

```json
--8<-- "examples/tinystories_tokenizer.json"
```

## 2. Packed data

All stories, packed into 128- and 512-token chunks with 1% held out for validation. Like the tokenizer config, it names the dataset explicitly with `"path": "roneneldan/TinyStories"`.

```json
--8<-- "examples/tinystories_data.json"
```

## 3. Model

ModernBERT `small` (384 hidden, 16 layers, 6 heads) with a 512-token maximum length.

```json
--8<-- "examples/tinystories_model.json"
```

## 4. Pretraining: 128, then 512 tokens

One epoch at 128 tokens from the initialized model, then one epoch at 512 tokens from that result, with a lower learning rate and 15% masking.

```json
--8<-- "examples/tinystories_mlm_128.json"
```

```json
--8<-- "examples/tinystories_mlm_512.json"
```

Try it:

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="out/tinystories-small-512")
print(fill(f"Once upon a time, there was a little {fill.tokenizer.mask_token} named Lily."))
```

## Make it smaller or bigger

Every value can be overridden from the command line, for example:

```bash
pretrainer tokenizer train -c examples/tinystories_tokenizer.json --max-docs 20000 -o out/tok-test
pretrainer train mlm -c examples/tinystories_mlm_128.json --max-steps 200          # a quick check
pretrainer model init -c examples/tinystories_model.json --model-size base         # a larger model
```

For a full-scale, multilingual recipe, see [Reproducing AfriModernBERT](../afrimodernbert.md).
