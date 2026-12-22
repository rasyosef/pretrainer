"""Tokenize a corpus once and pack it into fixed-length chunks, one dataset per chunk size.

Each document is tokenized (wrapped in the tokenizer's specials, e.g. ``[CLS] ... [SEP]``), the
token streams are concatenated and cut into exact ``chunk_size`` blocks. There is no padding;
the leftover tail of each ``map`` batch (fewer than ``chunk_size`` tokens) is dropped.
"""

from __future__ import annotations

import gc
import json
import logging
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

from ..config import DataPrepConfig
from .corpus import Corpus

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "pretrainer_data_config.json"
STATS_FILENAME = "data_stats.json"


@dataclass
class DataPrepResult:
    config: DataPrepConfig
    stats: dict[str, Any] = field(default_factory=dict)
    output_dir: Path | None = None
    # chunk size -> saved DatasetDict folder
    paths: dict[int, Path] = field(default_factory=dict)


def chunk_dirname(chunk_size: int) -> str:
    return f"chunk_{chunk_size}"


def pack_ids(seqs: list[list[int]], chunk_size: int) -> list[list[int]]:
    """Concatenate ``seqs`` and split into full ``chunk_size`` blocks, dropping the tail."""
    flat = list(chain.from_iterable(seqs))
    n = len(flat) // chunk_size * chunk_size
    return [flat[i : i + chunk_size] for i in range(0, n, chunk_size)]


def load_tokenizer(name_or_path: str, revision: str | None = None):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name_or_path, **({"revision": revision} if revision else {}))
    except OSError as e:
        raise ValueError(
            f"Could not load tokenizer {name_or_path!r}: not a local folder or a Hub id you can "
            "access. Pass --tokenizer <path or user/repo> (run `hf auth login` for private "
            f"repos). ({e})"
        ) from None


def prepare_data(cfg: DataPrepConfig) -> DataPrepResult:
    """Tokenize the corpus described by ``cfg.dataset`` and save one packed dataset per chunk size."""
    from datasets import Dataset, DatasetDict, Features, Sequence, Value
    from tqdm.auto import tqdm

    corpus = Corpus(cfg.dataset)  # validates the dataset section before any download
    logger.info("Loading tokenizer %s", cfg.tokenizer)
    tokenizer = load_tokenizer(cfg.tokenizer)
    _check_tokenizer(tokenizer, cfg)

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    add_special = cfg.add_special_tokens
    seed = cfg.dataset.seed
    features = Features({"input_ids": Sequence(Value("int32"))})
    start = time.time()

    def gen() -> Iterator[dict[str, str]]:
        for text in tqdm(corpus, total=corpus.estimated_docs(), unit=" docs", desc="Reading corpus"):
            yield {"text": text}

    def tokenize(batch: dict[str, list]) -> dict[str, list]:
        enc = tokenizer(
            batch["text"], add_special_tokens=add_special, return_attention_mask=False,
            return_token_type_ids=False, verbose=False,
        )
        return {"input_ids": enc["input_ids"], "length": [len(x) for x in enc["input_ids"]]}

    sizes: dict[str, Any] = {}
    paths: dict[int, Path] = {}
    # A private cache: datasets' fingerprinting must never hand back a previous run's corpus.
    if cfg.cache_dir:
        Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pt-", dir=cfg.cache_dir, ignore_cleanup_errors=True) as tmp:
        docs = Dataset.from_generator(gen, cache_dir=tmp)
        if len(docs) == 0:
            raise ValueError("The corpus yielded no documents; check the dataset settings.")

        tokenized = docs.map(
            tokenize, batched=True, batch_size=cfg.batch_size, num_proc=cfg.num_proc,
            remove_columns=docs.column_names, desc="Tokenizing",
        )
        total_tokens = int(sum(tokenized["length"]))
        tokenized = tokenized.remove_columns(["length"])
        logger.info("%s docs -> %s tokens", f"{len(docs):,}", f"{total_tokens:,}")

        for size in cfg.chunk_sizes:
            packed = tokenized.map(
                lambda b, size=size: {"input_ids": pack_ids(b["input_ids"], size)},
                batched=True, batch_size=cfg.batch_size, num_proc=cfg.num_proc,
                remove_columns=tokenized.column_names, features=features,
                desc=f"Packing into {size}-token chunks",
            )
            n = len(packed)
            if n == 0:
                raise ValueError(
                    f"No full {size}-token chunk could be built from {total_tokens:,} tokens; "
                    "use a smaller chunk size, more data or a larger batch_size."
                )
            splits = _split(packed.shuffle(seed=seed), cfg.validation_size, seed, size)
            path = out / chunk_dirname(size)
            DatasetDict(splits).save_to_disk(str(path))
            paths[size] = path
            sizes[str(size)] = {
                "chunks": {k: len(v) for k, v in splits.items()},
                "packed_tokens": n * size,
                "dropped_tokens": total_tokens - n * size,
                "path": str(path),
            }
            logger.info("chunk_size %d: %s chunks -> %s", size, f"{n:,}", path)
            del packed, splits
        del docs, tokenized
        gc.collect()  # release memory-mapped Arrow files so the cache can be removed (Windows)

    subsets = [s.to_dict() for s in corpus.stats.values()]
    stats = {
        "tokenizer": cfg.tokenizer,
        "vocab_size": len(tokenizer),
        "add_special_tokens": add_special,
        "total_docs": sum(s["docs"] * s["repeat"] for s in subsets),
        "total_tokens": total_tokens,
        "subsets": subsets,
        "chunk_sizes": sizes,
        "seconds": round(time.time() - start, 1),
    }
    cfg.to_json_file(out / CONFIG_FILENAME)
    (out / STATS_FILENAME).write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Saved packed data to %s", out.resolve())

    if cfg.push_to_hub:
        push_data_to_hub(paths, cfg.hub_repo_id, private=cfg.hub_private)
    return DataPrepResult(config=cfg, stats=stats, output_dir=out, paths=paths)


def push_data_to_hub(paths: dict[int, Path], repo_id: str, private: bool = False) -> None:
    """Upload each chunk size as its own config (``chunk_<size>``) of one Hub dataset repo."""
    from datasets import load_from_disk

    for size, path in paths.items():
        logger.info("Pushing %s to %s (config %s)", path, repo_id, chunk_dirname(size))
        load_from_disk(str(path)).push_to_hub(repo_id, config_name=chunk_dirname(size), private=private)


def _split(ds, validation_size: float, seed: int, size: int) -> dict[str, Any]:
    if not validation_size:
        return {"train": ds}
    n_val = max(1, round(len(ds) * validation_size))
    if n_val >= len(ds):
        raise ValueError(
            f"Only {len(ds)} chunk(s) of {size} tokens: too few for validation_size={validation_size}."
        )
    split = ds.train_test_split(test_size=n_val, seed=seed, shuffle=False)
    return {"train": split["train"], "validation": split["test"]}


def _check_tokenizer(tokenizer, cfg: DataPrepConfig) -> None:
    max_len = getattr(tokenizer, "model_max_length", None)
    too_long = [s for s in cfg.chunk_sizes if max_len and s > max_len]
    if too_long:
        logger.warning(
            "chunk size(s) %s exceed the tokenizer's model_max_length (%d); the model must support "
            "these lengths.", too_long, max_len,
        )
    if cfg.add_special_tokens:
        with_specials = tokenizer("a", add_special_tokens=True)["input_ids"]
        without = tokenizer("a", add_special_tokens=False)["input_ids"]
        if len(with_specials) == len(without):
            logger.warning(
                "The tokenizer adds no special tokens, so documents will be concatenated with no "
                "separator. Check its post-processor."
            )
