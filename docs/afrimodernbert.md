# Reproducing AfriModernBERT

AfriModernBERT-small is a 56M-parameter ModernBERT pretrained on 16 African languages from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2). It was pretrained first at 512 tokens and then extended to 4096. This page reproduces it with pretrainer, one command and one config file per step:

| Step | Command | Config |
|---|---|---|
| 1. Tokenizer | `pretrainer tokenizer train` | [`examples/afrimodernbert_tokenizer.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_tokenizer.json) |
| 2. Packed data, 512 and 4096 tokens | `pretrainer data prepare` | [`examples/afrimodernbert_data.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_data.json) |
| 3. Model | `pretrainer model init` | [`examples/afrimodernbert_model.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_model.json) |
| 4. Pretraining at 512 tokens | `pretrainer train mlm` | [`examples/afrimodernbert_mlm_512.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_mlm_512.json) |
| 5. Context extension to 4096 tokens | `pretrainer train mlm` | [`examples/afrimodernbert_mlm_4096.json`](https://github.com/rasyosef/pretrainer/blob/main/examples/afrimodernbert_mlm_4096.json) |

Every config sets `HuggingFaceFW/fineweb-2` explicitly, so none of them relies on the default dataset (TinyStories). Each step writes to `out/` and reads the previous step's output from there.

```bash
git clone https://github.com/rasyosef/pretrainer.git
cd pretrainer
pip install -e .
pip install flash-attn --no-build-isolation     # recommended on GPU
```

## What you need

- **A GPU with bf16 support.** The original runs used a single 96 GB RTX PRO 6000 with Flash Attention 2, bf16, tf32 and `torch_compile`. On smaller GPUs, lower `--batch-size` and raise `--gradient-accumulation-steps` to keep the effective batch size the same.
- **Disk space.** Step 2 downloads the 16 FineWeb-2 subsets (about 6.6M documents including repeats, over 4.6B tokens) and writes two packed copies of them.
- **Time.** On that GPU, phase 1 (10 epochs at 512 tokens) takes about 21 hours, and phase 2 (3 epochs at 4096 tokens) took 9.6 hours.

## The languages

16 FineWeb-2 subsets in two scripts, Latin (`_Latn`) and Ge'ez (`_Ethi`):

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

## 1. Tokenizer

```bash
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json
```

This trains a 65,024-token ModernBERT BPE vocabulary and writes it to `out/afrimodernbert-tokenizer`.

```json
--8<-- "examples/afrimodernbert_tokenizer.json"
```

- **Balancing.** `max_docs_per_subset: 450000` caps the large languages. `upsample_tiers: [[50000, 3], [150000, 2]]` repeats any language with fewer than 50k documents 3× and any with fewer than 150k 2×, so small languages such as Luganda still get a fair share of the vocabulary. See [Upsampling](guide/datasets.md#upsampling-low-resource-languages).
- **Vocabulary.** `65024` is a multiple of 64 (1016 × 64). It is larger than ModernBERT's 50,368 to cover two scripts and many languages.
- **Length.** `model_max_length: 4096` matches the final context length.

The released tokenizer is [`rasyosef/AfriModernBERT-tokenizer`](https://huggingface.co/rasyosef/AfriModernBERT-tokenizer). To use it instead of training your own, set `"tokenizer": "rasyosef/AfriModernBERT-tokenizer"` in steps 2 and 3, or pass `--tokenizer rasyosef/AfriModernBERT-tokenizer`.

## 2. Packed data

```bash
pretrainer data prepare -c examples/afrimodernbert_data.json
```

This tokenizes every document of the 16 languages once, then packs them into 512- and 4096-token chunks, holding out 0.5% of the chunks for validation. It writes `out/afrimodernbert-data/chunk_512` and `out/afrimodernbert-data/chunk_4096`.

```json
--8<-- "examples/afrimodernbert_data.json"
```

- **All documents, no cap**, downloaded once (`streaming: false`, 8 download processes) instead of streamed.
- **Explicit upsampling** with `repeat`: 2× for ten mid-sized languages and 3× for Oromo, Kirundi and Luganda. Swahili, Hausa and Somali are used once.

!!! note "Differences from the original data"
    The original data notebook also did two things pretrainer doesn't:

    - It **filtered spam and adult content** with a keyword heuristic, which removed under 0.1% of documents.
    - It **used FineWeb-2's own `test` split for validation**. pretrainer holds out a fraction of the packed chunks instead.

    Expect close but not identical token counts and validation losses.

## 3. Model

```bash
pretrainer model init -c examples/afrimodernbert_model.json
```

This builds AfriModernBERT-small and writes it to `out/afrimodernbert-small-init`. The shape is 384 hidden, 16 layers, 6 heads, a 1152-wide feed-forward, 128-token local attention and global attention in every third layer. The trained tokenizer has slightly more than the 65,024 tokens requested, because ModernBERT's [extra added tokens are kept](guide/tokenizers.md#vocabulary-size). With the vocabulary padded to 65,152, it has 55.9M parameters, 25.0M of them in the embeddings.

```json
--8<-- "examples/afrimodernbert_model.json"
```

`max_position_embeddings: 4096` is only a stored limit (ModernBERT uses rotary embeddings). The model trains at 512 tokens first.

## 4. Pretraining at 512 tokens

```bash
pretrainer train mlm -c examples/afrimodernbert_mlm_512.json
```

The recipe is 10 epochs over about 9M chunks (4.6B tokens per epoch), batch 128, peak learning rate 5e-4 with 5,000 warmup steps and linear decay, 30% masking. It evaluates and checkpoints 4 times per epoch. Output: `out/afrimodernbert-small-512`.

```json
--8<-- "examples/afrimodernbert_mlm_512.json"
```

## 5. Context extension to 4096 tokens

```bash
pretrainer train mlm -c examples/afrimodernbert_mlm_4096.json
```

This continues from step 4's output on 4096-token chunks: 3 epochs, batch 32, peak learning rate 1.5e-4 with 500 warmup steps, 15% masking. The context length comes from the data, so the command is the same as in step 4. The global-attention RoPE base stays at the model's 160,000. Output: `out/afrimodernbert-small-4096`.

```json
--8<-- "examples/afrimodernbert_mlm_4096.json"
```

## Results

Validation perplexity of the original runs:

| Checkpoint | Perplexity |
|---|---|
| random init | 69,783 |
| after phase 1 (512 tokens) | 7.79 |
| after phase 2 (4096 tokens) | 4.17 |

Phase 1 masks 30% of tokens and phase 2 masks 15%, which is an easier task. The drop from 7.79 to 4.17 therefore reflects the lower masking rate as well as the longer context and extra training.

Try the final model:

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="out/afrimodernbert-small-4096")
print(fill(f"ባለፉት አምስት ዓመታት የአውሮጳ ሀገራት የጦር{fill.tokenizer.mask_token} ግዢ በእጅጉ ጨምሯል።"))
# top prediction: መሣሪያ ("weapons")
```

## Smaller trial run

The configs are full-scale. Override from the command line to check the whole recipe in minutes first:

```bash
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json \
    --subsets amh_Ethi,swh_Latn,hau_Latn --vocab-size 32768 --max-docs 20000 -o out/tok-small
pretrainer data prepare -c examples/afrimodernbert_data.json --tokenizer out/tok-small \
    --subsets amh_Ethi,swh_Latn,hau_Latn --repeat amh_Ethi=2 --max-docs 20000 --streaming -o out/data-small
pretrainer model init -c examples/afrimodernbert_model.json --tokenizer out/tok-small -o out/model-small
pretrainer train mlm -c examples/afrimodernbert_mlm_512.json --model out/model-small \
    --data out/data-small/chunk_512 --max-steps 1000 --warmup-steps 50 -o out/mlm-small-512
```

`--warmup-steps 50` replaces the config's 5,000 warmup steps, which are longer than this whole run.
