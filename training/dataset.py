"""PyTorch Dataset, dynamic padding collator, and temperature-balanced bucketed sampler."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import torch
from torch.utils.data import BatchSampler, Dataset

from transformer.tokenizer import CharTokenizer


class TransliterationDataset(Dataset):
    """In-memory multilingual dataset loaded from processed JSONL splits."""

    def __init__(
        self,
        split_dir: Path,
        tokenizer: CharTokenizer,
        max_seq_len: int = 64,
        languages: List[str] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples: List[Tuple[List[int], List[int], str]] = []
        self.lang_counts: Dict[str, int] = {}

        files = sorted(split_dir.glob("*.jsonl"))
        for path in files:
            code = path.stem
            if languages is not None and code not in languages:
                continue
            count = 0
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    src_ids = tokenizer.encode_source(row["source"], code, max_len=max_seq_len)
                    tgt_ids = tokenizer.encode_target(row["target"], code, max_len=max_seq_len)
                    self.samples.append((src_ids, tgt_ids, code))
                    count += 1
            if count > 0:
                self.lang_counts[code] = count

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int], str]:
        return self.samples[idx]

    def build_balanced_bucket_sampler(
        self, batch_size: int, temperature: float = 0.5, seed: int = 42
    ) -> "TemperatureBucketBatchSampler":
        return TemperatureBucketBatchSampler(
            dataset=self, batch_size=batch_size, temperature=temperature, seed=seed
        )


class TemperatureBucketBatchSampler(BatchSampler):
    """Samples indices with temperature balancing and groups similar lengths to minimize padding."""

    def __init__(
        self,
        dataset: TransliterationDataset,
        batch_size: int,
        temperature: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.epoch = 0
        self.seed = seed

        lang_weights = {
            code: (count ** (temperature - 1.0)) for code, count in dataset.lang_counts.items()
        }
        self.weights = torch.tensor(
            [lang_weights[code] for _, _, code in dataset.samples], dtype=torch.double
        )
        self.lengths = [len(s) + len(t) for s, t, _ in dataset.samples]

    def __iter__(self) -> Iterator[List[int]]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        n = len(self.dataset)
        sampled = torch.multinomial(self.weights, num_samples=n, replacement=True, generator=gen).tolist()

        # Sort in mega-batches of size batch_size * 20 by sequence length, then shuffle batches
        mega_size = self.batch_size * 20
        batches: List[List[int]] = []
        for start in range(0, len(sampled), mega_size):
            chunk = sampled[start : start + mega_size]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start : b_start + self.batch_size])

        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def collate_transliteration_batch(
    batch: List[Tuple[List[int], List[int], str]],
    pad_idx: int = 0,
) -> Dict[str, object]:
    """Dynamically pad source and target sequences to the batch max length."""
    max_src = max(len(item[0]) for item in batch)
    max_tgt = max(len(item[1]) for item in batch)

    src_tensor = torch.full((len(batch), max_src), pad_idx, dtype=torch.long)
    tgt_tensor = torch.full((len(batch), max_tgt), pad_idx, dtype=torch.long)
    languages: List[str] = []

    for i, (src_ids, tgt_ids, code) in enumerate(batch):
        src_tensor[i, : len(src_ids)] = torch.tensor(src_ids, dtype=torch.long)
        tgt_tensor[i, : len(tgt_ids)] = torch.tensor(tgt_ids, dtype=torch.long)
        languages.append(code)

    return {
        "src": src_tensor,
        "tgt_input": tgt_tensor[:, :-1],
        "tgt_output": tgt_tensor[:, 1:],
        "languages": languages,
    }
