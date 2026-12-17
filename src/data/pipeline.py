"""Real-text tokenization, caching, and fixed-length block packing."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


DATASET_IDS = {
    "tinystories": "roneneldan/TinyStories",
    "writingprompts": "euclaise/writingprompts",
    "wikitext": "Salesforce/wikitext",
}
TEXT_KEYS = ("text", "story", "content", "prompt", "article")


def get_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    real_vocab = len(tok)
    tok.add_special_tokens({"mask_token": "<|mask|>"})
    assert tok.mask_token_id == real_vocab, (tok.mask_token_id, real_vocab)
    return tok, real_vocab, tok.mask_token_id


def _text_key(example: dict) -> str:
    for key in TEXT_KEYS:
        if key in example and isinstance(example[key], str):
            return key
    raise KeyError(f"Could not find a text field in keys: {list(example.keys())}")


def resolve_dataset(dataset: str, config: str | None = None):
    from datasets import load_dataset

    if dataset in DATASET_IDS:
        name = DATASET_IDS[dataset]
    else:
        name = dataset
    if dataset == "wikitext":
        config = config or "wikitext-103-raw-v1"
    elif config is None:
        config = "default"
    return name, config


def build_token_cache(
    dataset: str,
    split: str,
    out_path: str | Path,
    max_tokens: int,
    config: str | None = None,
    seed: int = 0,
    shuffle: bool = False,
    flush_docs: int = 256,
):
    """Stream a real Hugging Face dataset and cache a flat uint16 token stream."""
    from datasets import load_dataset

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok, real_vocab, mask_id = get_tokenizer()
    name, ds_config = resolve_dataset(dataset, config)
    ds = load_dataset(name, ds_config, split=split, streaming=True)
    if shuffle:
        ds = ds.shuffle(seed=seed, buffer_size=5000)

    token_chunks: list[np.ndarray] = []
    total = 0
    docs = 0
    buffer: list[str] = []
    eos = tok.eos_token_id

    def flush():
        nonlocal total, docs
        if not buffer:
            return
        enc = tok(buffer, add_special_tokens=False)["input_ids"]
        arr = np.empty(sum(len(x) + 1 for x in enc), dtype=np.uint16)
        pos = 0
        for ids in enc:
            n = len(ids)
            arr[pos:pos + n] = np.asarray(ids, dtype=np.uint16)
            arr[pos + n] = eos
            pos += n + 1
        token_chunks.append(arr)
        total += len(arr)
        docs += len(buffer)
        buffer.clear()

    for example in ds:
        text = example[_text_key(example)]
        if text and text.strip():
            buffer.append(text)
        if len(buffer) >= flush_docs:
            flush()
            print(f"[cache] {dataset}/{split}: {docs} docs, {total:,} tokens", flush=True)
            if total >= max_tokens:
                break
    flush()

    tokens = np.concatenate(token_chunks)[:max_tokens]
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, tokens)
    os.replace(tmp, out_path)
    meta = {
        "dataset": name,
        "config": ds_config,
        "split": split,
        "seed": seed,
        "shuffled": shuffle,
        "documents": docs,
        "tokens": int(len(tokens)),
        "real_vocab_size": real_vocab,
        "mask_token_id": mask_id,
        "eos_token_id": eos,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[cache] wrote {len(tokens):,} tokens from {docs} documents to {out_path}", flush=True)
    return meta


class PackedTokenDataset(Dataset):
    """Fixed 256-token sequences reshaped into [n_blocks, block_size]."""

    def __init__(self, path: str | Path, seq_len: int = 256, block_size: int = 16,
                 max_sequences: int | None = None):
        self.path = str(path)
        self.tokens = np.load(self.path, mmap_mode="r")
        self.seq_len = seq_len
        self.block_size = block_size
        n = len(self.tokens) // seq_len
        if max_sequences is not None:
            n = min(n, max_sequences)
        self.n_sequences = n
        assert seq_len % block_size == 0
        self.n_blocks = seq_len // block_size
        assert len(self.tokens) >= seq_len, f"Cache {self.path} is too small"

    def __len__(self):
        return self.n_sequences

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = np.asarray(self.tokens[start:start + self.seq_len], dtype=np.int64)
        return torch.from_numpy(x).reshape(self.n_blocks, self.block_size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="tinystories")
    p.add_argument("--config", default=None)
    p.add_argument("--split", default="train")
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=5_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle", action="store_true")
    args = p.parse_args()
    build_token_cache(
        args.dataset, args.split, args.out, args.max_tokens,
        config=args.config, seed=args.seed, shuffle=args.shuffle,
    )


if __name__ == "__main__":
    main()
