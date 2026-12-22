# AfriModernBERT

The examples folder holds the full AfriModernBERT recipe: a tokenizer, packed data at 512 and 4096 tokens, a ModernBERT-small model, and two pretraining phases.

## Tokenizer

[`examples/afrimodernbert_tokenizer.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_tokenizer.json) reproduces the AfriModernBERT tokenizer: a 65,024-token ModernBERT BPE vocabulary trained on 16 African languages from FineWeb-2.

```bash
git clone https://github.com/rasyosef/pretrainer.git
cd pretrainer
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json
```

The tokenizer is written to `out/afrimodernbert-tokenizer`.

### The config

```json
--8<-- "examples/afrimodernbert_tokenizer.json"
```

### The choices it makes

**Languages.** 16 subsets in two scripts, Latin (`_Latn`) and Ge'ez (`_Ethi`):

| Code | Language | Code | Language |
|---|---|---|---|
| `amh_Ethi` | Amharic | `sna_Latn` | Shona |
| `gaz_Latn` | Oromo | `som_Latn` | Somali |
| `hau_Latn` | Hausa | `tir_Ethi` | Tigrinya |
| `ibo_Latn` | Igbo | `run_Latn` | Kirundi |
| `kin_Latn` | Kinyarwanda | `nya_Latn` | Chichewa |
| `swh_Latn` | Swahili | `sot_Latn` | Sesotho |
| `xho_Latn` | Xhosa | `lug_Latn` | Luganda |
| `yor_Latn` | Yoruba | `zul_Latn` | Zulu |

**Balancing.** `max_docs_per_subset: 450000` caps the large languages. `upsample_tiers: [[50000, 3], [150000, 2]]` repeats any language with fewer than 50k documents 3× and any with fewer than 150k 2×, so languages such as Luganda still get a fair share of the vocabulary. See [Upsampling](../guide/datasets.md#upsampling-low-resource-languages).

**Vocabulary.** `65024` is a multiple of 64 (1016 × 64), and is larger than ModernBERT's 50,368 to cover two scripts and many languages.

**Length.** `model_max_length: 4096` overrides the ModernBERT preset's 8192.

### Make it your own

Override any field from the command line:

```bash
# fewer languages, smaller vocab, quick test
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json \
    --subsets amh_Ethi,swh_Latn,hau_Latn --vocab-size 32768 --max-docs 20000 -o out/tok-small
```

Then prepare pretraining data with the result:

```bash
pretrainer data prepare --tokenizer out/afrimodernbert-tokenizer \
    --subsets amh_Ethi,gaz_Latn,hau_Latn,ibo_Latn,kin_Latn,swh_Latn,xho_Latn,yor_Latn,zul_Latn,sna_Latn,som_Latn,tir_Ethi,run_Latn,nya_Latn,sot_Latn,lug_Latn \
    --upsample-tiers 50000:3,150000:2 \
    --chunk-sizes 512,4096 --validation-size 0.005 --num-proc 8 \
    -o out/afrimodernbert-data
```

## Model

[`examples/afrimodernbert_model.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_model.json) creates AfriModernBERT-small: 384 hidden, 16 layers, 6 heads, a 1152-wide feed-forward, 128-token local attention and global attention in every third layer. With the 65k vocabulary (padded to 65,152) it has 55.9M parameters, 25.0M of them in the embeddings.

```bash
pretrainer model init -c examples/afrimodernbert_model.json
```

```json
--8<-- "examples/afrimodernbert_model.json"
```

## Pretraining

### Phase 1: 512 tokens

[`examples/afrimodernbert_mlm_512.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_mlm_512.json): 10 epochs on 512-token chunks (about 4.6B tokens per epoch), batch 128, peak learning rate 5e-4 with 5,000 warmup steps and linear decay, 30% masking.

```bash
pretrainer train mlm -c examples/afrimodernbert_mlm_512.json
```

```json
--8<-- "examples/afrimodernbert_mlm_512.json"
```

### Phase 2: context extension to 4096 tokens

[`examples/afrimodernbert_mlm_4096.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_mlm_4096.json) continues from phase 1's output on 4096-token chunks: 3 epochs, batch 32, peak learning rate 1.5e-4 with 500 warmup steps, 15% masking.

```bash
pretrainer train mlm -c examples/afrimodernbert_mlm_4096.json
```

```json
--8<-- "examples/afrimodernbert_mlm_4096.json"
```

The original runs, on a single 96 GB GPU with flash-attn, bf16 and `torch_compile`, reached a validation perplexity of 7.79 after phase 1 and 4.17 after phase 2.

!!! tip "Quick run"
    Both configs train for many epochs. Override from the command line to try the recipe first, for example `pretrainer train mlm -c examples/afrimodernbert_mlm_512.json --epochs 1 --max-steps 1000`.
