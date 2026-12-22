# Initializing a model

```bash
pretrainer model init [OPTIONS]
```

`model init` creates a randomly initialized masked-language model sized for your trained tokenizer and saves it, together with a copy of the tokenizer, to one folder. That folder is the starting point for [`train mlm`](pretraining.md).

```bash
pretrainer model init --tokenizer ./tokenizer --model-type modernbert --model-size small -o model
```

## What comes from the tokenizer

- **Vocabulary size**: `len(tokenizer)` rounded up to a multiple of 64 (`--pad-vocab-to-multiple-of`), so the embedding and output matrices have GPU-friendly shapes. The extra rows are never produced by the tokenizer.
- **Special-token ids**: `pad_token_id`, `cls_token_id`, `sep_token_id`, `bos_token_id` (= CLS) and `eos_token_id` (= SEP) are copied from the tokenizer into the model config.

The tokenizer must have a mask token and a pad token. Every tokenizer that `pretrainer tokenizer train` produces has both.

## Architecture and size

`--model-type` picks the architecture (`modernbert`, `roberta`, `bert`; `bert-uncased` is the same architecture as `bert`). `--model-size` picks a preset:

| `model_type` | `small` | `base` | `large` |
|---|---|---|---|
| `modernbert` | 384 hidden, 16 layers, 6 heads, 1152 FFN | 768, 22, 12, 1152 | 1024, 28, 16, 2624 |
| `roberta`, `bert` | 512 hidden, 4 layers, 8 heads, 2048 FFN | 768, 12, 12, 3072 | 1024, 24, 16, 4096 |

ModernBERT presets also use a 128-token local attention window and global attention in every third layer (layers 0, 3, 6, …). The ModernBERT `small` preset is the [AfriModernBERT](../afrimodernbert.md)-small shape. With a 65k vocabulary it has about 56M parameters, of which 25M are embeddings.

Override any dimension:

```bash
pretrainer model init --model-size base --num-layers 16 --hidden-size 512 --num-heads 8 --intermediate-size 1536
```

`hidden_size` must be divisible by `num_attention_heads`.

### Maximum length

`--max-length` (alias for `--max-position-embeddings`) is the longest sequence the model supports. The defaults are 8192 for ModernBERT and 512 for BERT and RoBERTa.

- **ModernBERT** uses rotary position embeddings, so this is only a stored limit. `train mlm` raises it automatically if you later train on longer chunks.
- **BERT and RoBERTa** learn one embedding per position. Set `--max-length` to the longest context you plan to train on, because it cannot grow later. For RoBERTa, pretrainer adds the extra `pad_token_id + 1` position rows that RoBERTa reserves.

### Any other config key

`--config-override KEY=VALUE` (repeatable) sets any Hugging Face config key. Values are parsed as JSON:

```bash
pretrainer model init --config-override local_attention=256 --config-override global_attn_every_n_layers=2
pretrainer model init --model-type bert --config-override hidden_dropout_prob=0.0
```

In a config file, use `"config_overrides": {"local_attention": 256}`.

### Starting from an existing config

`--base-config` starts from a Hugging Face config instead of a size preset: a `config.json` path, a folder or a Hub id. Its vocabulary size and special ids are still replaced with your tokenizer's.

```bash
pretrainer model init --model-type modernbert --base-config answerdotai/ModernBERT-base --num-layers 16
```

`--model-type` must match the config's architecture.

## ModernBERT details

pretrainer turns on ModernBERT's `sparse_prediction`, which computes the MLM head only on masked tokens. This saves memory and time and gives the same loss. It also rebuilds `layer_types` (the per-layer global/sliding attention pattern) to match `num_hidden_layers`.

## Output

```text
model/
├── config.json, model.safetensors    # AutoModelForMaskedLM.from_pretrained("model")
├── tokenizer.json, tokenizer_config.json, ...
├── pretrainer_model_config.json      # the resolved config; re-run with -c
└── model_stats.json                  # parameters, shape, vocab, special ids
```

See [Output files](../reference/outputs.md#model-folder). Add `--push-to-hub --hub-repo-id you/my-model-init` to upload the folder.
