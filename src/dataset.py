"""PyTorch dataset utilities for token-classification training."""

from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import Dataset

from src.constants import LABEL2ID


def tokenize_and_align_labels(tokens_and_labels: Sequence[tuple[str, str]], tokenizer, max_length: int = 512) -> dict:
    """Tokenize word-level BIO labels and mask continuation subwords with -100."""
    words = [token for token, _ in tokens_and_labels]
    labels = [label for _, label in tokens_and_labels]

    tokenized = tokenizer(
        words,
        is_split_into_words=True,
        max_length=max_length,
        truncation=True,
    )
    word_ids = tokenized.word_ids()

    aligned_labels: list[int] = []
    previous_word_id = None
    for word_id in word_ids:
        if word_id is None:
            aligned_labels.append(-100)
        elif word_id != previous_word_id:
            aligned_labels.append(LABEL2ID[labels[word_id]])
        else:
            aligned_labels.append(-100)
        previous_word_id = word_id

    tokenized["labels"] = aligned_labels
    return tokenized


class ClinicalNERDataset(Dataset):
    """In-memory token-classification dataset."""

    def __init__(self, bio_token_lists: Sequence[Sequence[tuple[str, str]]], tokenizer, max_length: int = 512):
        self.encodings = [
            tokenize_and_align_labels(tokens_and_labels, tokenizer, max_length=max_length)
            for tokens_and_labels in bio_token_lists
        ]

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.encodings[index]
        return {key: torch.tensor(value) for key, value in item.items()}
