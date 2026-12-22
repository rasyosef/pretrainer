# Roadmap

pretrainer covers the full encoder pretraining pipeline, one command per step.

| Step | Command | Status |
|---|---|---|
| Tokenizer training | [`pretrainer tokenizer train`](guide/tokenizers.md) / `push` | :material-check: available |
| Packed pretraining data, at one or more context lengths | [`pretrainer data prepare`](guide/data-preparation.md) | :material-check: available |
| Model initialization from a size preset or a custom Hugging Face config | [`pretrainer model init`](guide/model-init.md) | :material-check: available |
| Masked-language-model (MLM) pretraining, including short-to-long context schedules | [`pretrainer train mlm`](guide/pretraining.md) | :material-check: available |

## Ideas

- A `data push` command to upload a prepared folder without re-running `data prepare`.
- Context extension for BERT and RoBERTa by resizing learned position embeddings.
- Evaluation on downstream tasks after pretraining.

Follow progress or request features on [GitHub](https://github.com/rasyosef/pretrainer/issues).
